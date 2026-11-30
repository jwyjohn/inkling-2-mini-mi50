// Port of lfm3_prefill_attn_v6.hip for Inkling GQA (3 queries per KV
// head), a learned attention sink, learned relative bias and a ring KV cache.
// The fourth register row pads each GQA group for aligned LDS accesses.
namespace flash {
constexpr int KT = 64, ROWS = 64, THREADS = 256, QT = 16, G = 1;
constexpr float LOG2E = 1.4426950408889634f, PSCALE = 4096.f;
typedef _Float16 half2_t __attribute__((ext_vector_type(2)));
typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ half2_t as_h2(uint32_t u) {
  half2_t h;
  __builtin_memcpy(&h, &u, 4);
  return h;
}

__device__ __forceinline__ uint32_t as_u(half2_t h) {
  uint32_t u;
  __builtin_memcpy(&u, &h, 4);
  return u;
}

__device__ __forceinline__ uint32_t i8pair(uint32_t u_biased, uint32_t sel) {
  const half2_t bias = {(_Float16)1152.f, (_Float16)1152.f};
  return as_u(as_h2(__builtin_amdgcn_perm(0x64646464u, u_biased, sel)) - bias);
}

__device__ __forceinline__ float dpp_max16(float v) {
  v = fmaxf(v, __builtin_bit_cast(
                   float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v),
                                                   0xb1, 0xf, 0xf, false)));
  v = fmaxf(v, __builtin_bit_cast(
                   float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v),
                                                   0x4e, 0xf, 0xf, false)));
  v = fmaxf(v, __builtin_bit_cast(
                   float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v),
                                                   0x141, 0xf, 0xf, false)));
  v = fmaxf(v, __builtin_bit_cast(
                   float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v),
                                                   0x140, 0xf, 0xf, false)));
  return v;
}

__device__ __forceinline__ float dpp_sum16(float v) {
  v += __builtin_bit_cast(float,
                          __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v),
                                                   0xb1, 0xf, 0xf, false));
  v += __builtin_bit_cast(float,
                          __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v),
                                                   0x4e, 0xf, 0xf, false));
  v += __builtin_bit_cast(float,
                          __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v),
                                                   0x141, 0xf, 0xf, false));
  v += __builtin_bit_cast(float,
                          __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v),
                                                   0x140, 0xf, 0xf, false));
  return v;
}

// All query blocks in a visit reuse the same packed prefix. These scratch
// records hold INT8 K words and either FP16 V pairs or four V bytes per
// dword. Signed V panels use row 16 for the probability zero-point correction.
template <int ValueRows> struct alignas(16) PreparedKV {
  uint32_t k[32][68];
  float ks[64], vs[64];
  uint32_t v[ValueRows][128];
};
using PackedKV = PreparedKV<32>;
using ByteKV = PreparedKV<17>;
static_assert(sizeof(PackedKV) == 25600 && sizeof(ByteKV) == 17920);
constexpr int key_bytes = offsetof(PackedKV, v);
static_assert(key_bytes == offsetof(ByteKV, v) && key_bytes == 9 * 1024);

// Each head stores its byte-only prefix immediately before its FP16 panels.
// Both records start with the same K words and the same two scale vectors.
__device__ __forceinline__ int head_bytes(int tiles, int prefix) {
  return prefix * sizeof(ByteKV) + (tiles - prefix) * sizeof(PackedKV);
}

struct Shared {
  PackedKV packed;
  alignas(16) uint8_t vraw[KT][D];
  alignas(16) uint32_t qt[D / 4][ROWS];
  alignas(16) uint32_t pt[KT / 2][ROWS + 4];
  alignas(16) float qs[G][ROWS];
};

struct CompactShared {
  PackedKV packed;
  // Four consecutive packed K-depth words per query and head. One LDS
  // vector read supplies a full 16-channel strip for all four key scores.
  u32x4 qt3[8][3][16];
};
static_assert(sizeof(CompactShared) <= 32768);

__device__ __forceinline__ void store_probs(Shared &sm, int k, int tr,
                                            u32x4 v) {
  *(u32x4 *)&sm.pt[k][4 * tr] = v;
}
__device__ __forceinline__ u32x4 read_probs(const Shared &sm, int k, int qr) {
  return *(const u32x4 *)&sm.pt[k][qr];
}
// Sixty-four positions of one KV head occupy the same 16,640 bytes as
// canonical rows. K dwords line up across keys. V stores adjacent key
// pairs for each output channel, ready for conversion to native half2.
struct alignas(16) CompactKV {
  uint32_t k[32][64];
  int8_t v[32][128][2];
  half_t sk[64], sv[64];
};
static_assert(sizeof(CompactKV) == 64 * sizeof(KV));

__device__ __forceinline__ int key_byte(const CompactKV &block, int row,
                                        int col) {
  return (int8_t)(block.k[col / 4][row] >> ((col % 4) * 8));
}

using ByteValues = uint32_t[17][D];

__device__ __forceinline__ void pack_byte_values(uint32_t (*value)[D],
    const CompactKV &src, int byte_mode, int *sums) {
  int tid = threadIdx.x;
  int totals[4] = {};
  for (int i = tid; i < 16 * 32; i += 256) {
    int group = i / 32, ch = (i % 32) * 4;
    u32x2 a = *(const u32x2 *)&src.v[2 * group][ch][0];
    u32x2 b = *(const u32x2 *)&src.v[2 * group + 1][ch][0];
    u32x4 values = {
        __builtin_amdgcn_perm(b.x, a.x, 0x05040100),
        __builtin_amdgcn_perm(b.x, a.x, 0x07060302),
        __builtin_amdgcn_perm(b.y, a.y, 0x05040100),
        __builtin_amdgcn_perm(b.y, a.y, 0x07060302)};
    if (byte_mode == 2) {
#pragma unroll
      for (int j = 0; j < 4; ++j)
        totals[j] = __builtin_amdgcn_sdot4(values[j], 0x01010101, totals[j], false);
    } else {
      values ^= 0x80808080u;
    }
    *(u32x4 *)&value[group][ch] = values;
  }
  if (byte_mode == 2) {
    // The same signed V column serves every query in the chunk. Subtract
    // 128 from each probability byte and put its exact dot correction in
    // the otherwise unused second half of a byte-value panel.
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int v = totals[j] + __shfl_down(totals[j], 32);
      if (!(tid & 32))
        sums[(tid / 64) * D + (tid % 32) * 4 + j] = v;
    }
    __syncthreads();
    if (tid < D) {
      int colsum = (sums[tid] + sums[D + tid]) + (sums[2*D + tid] + sums[3*D + tid]);
      value[16][tid] = colsum * 128;
    }
    __syncthreads();
  }
}

// Complete tiles at least 1024 positions behind the earliest query in a
// block have zero relative-position bias and need no causal mask.
__device__ __forceinline__ int distant_tiles(int position) {
  return max(0, position - 1024 + 1) / KT;
}

__device__ __forceinline__ u32x4 expand_value_pairs(u32x2 pairs) {
  uint32_t a = pairs.x ^ 0x80808080u, b = pairs.y ^ 0x80808080u;
  return {i8pair(a, 0x04010400u), i8pair(a, 0x04030402u),
          i8pair(b, 0x04010400u), i8pair(b, 0x04030402u)};
}

template <int ValueRows>
__device__ __forceinline__ void unpack_tile(PreparedKV<ValueRows> &dst, const CompactKV &src,
                                            int valid, int byte_mode = 0, int *sums = nullptr) {
  int tid = threadIdx.x;
  for (int v = tid; v < 32 * 16; v += 256) {
    int dim = v / 16, group = v % 16;
    *(u32x4 *)&dst.k[dim][group * 4] = *(const u32x4 *)&src.k[dim][group * 4];
  }
  if (ValueRows == 17 || byte_mode) {
    pack_byte_values(dst.v, src, byte_mode, sums);
  } else {
    for (int i = tid; i < 32 * 32; i += 256) {
      int pair = i / 32, channel = i % 32 * 4;
      const u32x2 p = *(const u32x2 *)&src.v[pair][channel][0];
      *(u32x4 *)&dst.v[pair][channel] = expand_value_pairs(p);
    }
  }
  if (tid < 32)
    *(u32x4 *)&dst.k[tid][64] = {0, 0, 0, 0};
  if (tid < 64) {
    dst.ks[tid] =
        tid < valid ? __half2float(src.sk[tid]) * (0.08838834764831845f * LOG2E)
                    : 0.f;
    dst.vs[tid] = tid < valid ? __half2float(src.sv[tid]) * PSCALE : 0.f;
  }
}

__device__ __forceinline__ bool byte_panel(int mode, int context, int tile_start) {
  return !mode && context >= 4096 && tile_start + KT - 1 <= context - 1024;
}

template <bool Compact>
__device__ __noinline__ void prepare(const Inst &u, int tokens, int context, int *sums) {
  int first = u.mode ? max(0, context - 1023) / KT : 0;
  int end = context + tokens, count = (end + KT - 1) / KT - first;
  const KV *cache = (const KV *)u.p[1];
  const auto mode = (uintptr_t)u.p[2];
  const bool dense_prefix = mode == 6 && u.k == KT && !u.mode;
  const bool extra = Compact && (mode == 4 || dense_prefix) && !u.mode && u.k == KT && tokens >= 2048;
  const int byte_mode = mode == 4 || dense_prefix ? 2 : mode == 1 || mode == 2 ? (int)mode : 0;
  const int fixed = distant_tiles(context);
  const int through = distant_tiles(end - 1);
  const int prefix = dense_prefix && (extra || context >= 4096) ? fixed : 0;
  const int pitch = head_bytes(count, prefix);
  auto *base = (uint8_t *)u.p[0];
  auto *secondary = (ByteValues *)(base + size_t(8) * pitch);

  for (int task = blockIdx.x; task < count * 8; task += gridDim.x) {
    int pos0 = (first + task / 8) * KT, head = task % 8;
    // Distant global queries walk consecutive blocks of the same KV head.
    int slot = !u.mode && (extra || context >= 4096) ? head * count + task / 8 : task;
    uint8_t *address;
    if (prefix) {
      uint8_t *head_base = base + size_t(head) * pitch;
      int tile = task / 8;
      if (tile < prefix) {
        auto &dst = ((ByteKV *)head_base)[tile];
        const auto &src = ((const CompactKV *)cache)[task];
        unpack_tile(dst, src, KT, 2, sums);
        continue;
      }
      address = head_base + size_t(prefix) * sizeof(ByteKV)
                + size_t(tile - prefix) * sizeof(PackedKV);
    } else {
      address = base + size_t(slot) * sizeof(PackedKV);
    }
    PackedKV &dst = *(PackedKV *)address;
    if (u.k == KT) {
      int block = u.mode ? (pos0 % u.n) / KT : pos0 / KT;
      const auto &src = ((const CompactKV *)cache)[block * 8 + head];
      bool bytes = extra ? task / 8 < fixed : byte_panel(u.mode, context, pos0);
      unpack_tile(dst, src, end - pos0, bytes ? byte_mode : 0, sums);
      if (extra && task / 8 >= fixed && task / 8 < through)
        pack_byte_values(secondary[head * (through - fixed) + task / 8 - fixed], src, 2, sums);
      continue;
    }
    if (threadIdx.x < 32)
      *(u32x4 *)&dst.k[threadIdx.x][64] = {0, 0, 0, 0};
    for (int j = threadIdx.x; j < 32 * 32; j += 256) {
      int kp = j / 32, d = j % 32;
      int p0 = min(pos0 + kp * 2, end - 1), p1 = min(p0 + 1, end - 1);
      const KV &a = cache[(u.mode ? p0 % u.n : p0) * 8 + head];
      const KV &b = cache[(u.mode ? p1 % u.n : p1) * 8 + head];
      dst.k[d][2 * kp] = ((const uint32_t *)a.k)[d];
      dst.k[d][2 * kp + 1] = ((const uint32_t *)b.k)[d];
      uint32_t x = ((const uint32_t *)a.v)[d] ^ 0x80808080u;
      uint32_t y = ((const uint32_t *)b.v)[d] ^ 0x80808080u;
      uint32_t lo = __builtin_amdgcn_perm(y, x, 0x05010400u);
      uint32_t hi = __builtin_amdgcn_perm(y, x, 0x07030602u);
      if (byte_mode && byte_panel(u.mode, context, pos0)) {
        if (!(kp % 2)) {
          uint32_t z = ((const uint32_t *)cache[(p0 + 2) * 8 + head].v)[d] ^ 0x80808080u;
          uint32_t w = ((const uint32_t *)cache[(p0 + 3) * 8 + head].v)[d] ^ 0x80808080u;
          uint32_t l1 = __builtin_amdgcn_perm(w, z, 0x05010400u);
          uint32_t h1 = __builtin_amdgcn_perm(w, z, 0x07030602u);
          *(u32x4 *)&dst.v[kp / 2][4 * d] = {
              __builtin_amdgcn_perm(l1, lo, 0x05040100u),
              __builtin_amdgcn_perm(l1, lo, 0x07060302u),
              __builtin_amdgcn_perm(h1, hi, 0x05040100u),
              __builtin_amdgcn_perm(h1, hi, 0x07060302u)};
        }
      } else {
        *(u32x4 *)&dst.v[kp][4 * d] = {
            i8pair(lo, 0x04010400u), i8pair(lo, 0x04030402u),
            i8pair(hi, 0x04010400u), i8pair(hi, 0x04030402u)};
      }
      if (!d) {
        dst.ks[2 * kp] = __half2float(a.sk) * (0.08838834764831845f * LOG2E);
        dst.ks[2 * kp + 1] =
            __half2float(b.sk) * (0.08838834764831845f * LOG2E);
        dst.vs[2 * kp] = __half2float(a.sv) * PSCALE;
        dst.vs[2 * kp + 1] = __half2float(b.sv) * PSCALE;
      }
    }
    if (byte_mode == 2 && byte_panel(u.mode, context, pos0)) {
      __syncthreads();
      if (threadIdx.x < D) {
        int sum_v = 0;
#pragma unroll
        for (int g = 0; g < 16; ++g) {
          uint32_t v = dst.v[g][threadIdx.x] ^ 0x80808080u;
          dst.v[g][threadIdx.x] = v;
          sum_v = __builtin_amdgcn_sdot4(v, 0x01010101, sum_v, false);
        }
        dst.v[16][threadIdx.x] = sum_v * 128;
      }
    }
  }
}

// Block barrier that only orders LDS: __syncthreads() also waits for every
// outstanding global load, which would drain the next tile's prefetch issued
// just before it.
__device__ __forceinline__ void lds_barrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

__device__ __forceinline__ void
load_raw(Shared &sm, const KV *kv, const Inst &u, int head, int k0, int kend) {
  if (u.p[9]) {
    int block = (u.mode ? k0 % u.n : k0) / KT;
    unpack_tile(sm.packed, ((const CompactKV *)kv)[block * 8 + head],
                kend - k0);
    __syncthreads();
    return;
  }
  for (int j = threadIdx.x; j < KT * 32; j += THREADS) {
    int key = j / 32, d = j % 32, pos = min(k0 + key, kend - 1);
    const KV &rec = kv[(u.mode ? pos % u.n : pos) * 8 + head];
    sm.packed.k[d][key] = ((const uint32_t *)rec.k)[d];
    ((uint32_t *)sm.vraw[key])[d] = ((const uint32_t *)rec.v)[d];
    if (!d) {
      sm.packed.ks[key] = __half2float(rec.sk) * (0.08838834764831845f * LOG2E);
      sm.packed.vs[key] = __half2float(rec.sv) * PSCALE;
    }
  }
  __syncthreads();
  // V -> fp16 key pairs: item -> key pair item / 32, dims 4 (item % 32) ..
  // +3.
#pragma unroll
  for (int j = 0; j < KT / 2 * (D / 4) / THREADS; ++j) {
    const int item = threadIdx.x + j * THREADS, kp = item >> 5, dc = item & 31;
    const uint32_t x =
        *reinterpret_cast<const uint32_t *>(&sm.vraw[2 * kp][4 * dc]) ^
        0x80808080u;
    const uint32_t y =
        *reinterpret_cast<const uint32_t *>(&sm.vraw[2 * kp + 1][4 * dc]) ^
        0x80808080u;
    const uint32_t i0 = __builtin_amdgcn_perm(y, x, 0x05010400u),
                   i1 = __builtin_amdgcn_perm(y, x, 0x07030602u);
    u32x4 o;
    o.x = i8pair(i0, 0x04010400u);
    o.y = i8pair(i0, 0x04030402u);
    o.z = i8pair(i1, 0x04010400u);
    o.w = i8pair(i1, 0x04030402u);
    *reinterpret_cast<u32x4 *>(&sm.packed.v[kp][4 * dc]) = o;
  }
}

// Alternate global K and V transfers with arithmetic on the other panel.
// The CTA switches ownership of both panels only at an LDS barrier.
template <int Words>
__device__ __forceinline__ void prefetch_panel(BufferDescriptor buf, int offset,
                                               void *dest) {
  fetch_contiguous<Words>(buf, offset, dest);
}

template <class Storage>
__device__ __forceinline__ void prefetch_keys(BufferDescriptor buf,
                                              Storage &sm) {
  prefetch_panel<key_bytes / 4>(buf, 0, sm.packed.k);
}

// Global keys at least 1024 positions behind every query have zero
// learned relative bias. A whole workgroup can process that interval with
// unconditional softmax and omit per-key distance and validity checks.
enum class BiasTile { Distant, Window, Edge };

// A 16-lane row owns four consecutive probabilities per lane. Keeping
// them here leaves the whole LDS key panel available during the PV dot.
struct RowProbabilities {
  u32x4 first, second;
};

template <int Lane>
__device__ __forceinline__ uint32_t row_broadcast(uint32_t v) {
  static_assert(Lane >= 0 && Lane < 16);
  return __builtin_amdgcn_ds_swizzle(v, 16 | (Lane << 5));
}


// A maximum-subtracted score is nonpositive. The native instruction
// handles normal FP32 probabilities directly. Values it flushes to zero
// are below the FP16 PV range even after multiplying by a finite KV scale.
template <class Storage>
__device__ __forceinline__ float probability_exp2(float delta) {
  if constexpr (__is_same(Storage, CompactShared))
    return __builtin_amdgcn_exp2f(delta);
  return exp2f(delta);
}

template <BiasTile Region, class Storage>
__device__ __forceinline__ void
tile_probabilities(const Inst &u, Storage &sm, const float *bias,
                   int tr, int tc, int k0, int kbegin, int qpos,
                   int ntok, float (&s)[3][4], float (&m)[3], float (&lp)[3],
                   float (&acc)[3][8], RowProbabilities &row) {
  float kss[4], vss[4];
  bool valid[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int kpos = k0 + 4 * tc + k;
    kss[k] = sm.packed.ks[4 * tc + k];
    vss[k] = sm.packed.vs[4 * tc + k];
    valid[k] = Region != BiasTile::Edge || (kpos <= qpos && kpos >= kbegin &&
               (!u.mode || kpos > qpos - 1024) && tr < ntok);
  }
  uint32_t p01[3], p23[3];
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    float mx = -INFINITY;
    const int distance0 = qpos - (k0 + 4 * tc);
    // Four consecutive keys read four reversed, dword-aligned distances.
    // The Window classification covers every address in this vector.
    float4 window;
    if constexpr (Region == BiasTile::Window) {
      __builtin_memcpy(&window, bias + i * 1024 + distance0 - 3, sizeof(window));
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float rb = 0.f;
      if constexpr (Region == BiasTile::Window) {
        const float v[4] = {window.w, window.z, window.y, window.x};
        rb = v[k];
      } else if constexpr (Region == BiasTile::Edge) {
        int distance = distance0 - k;
        if (valid[k] && distance < 1024)
          rb = bias[i * 1024 + distance];
      }
      s[i][k] = valid[k] ? fmaf(s[i][k], kss[k], rb * LOG2E) : -INFINITY;
      mx = fmaxf(mx, s[i][k]);
    }
    float mn = m[i], corr = 1.f;
    if constexpr (__is_same(Storage, CompactShared)) {
      // The online numerator already has this reference when all four
      // wave rows stay below their own previous maxima.
      if (__any(mx > mn || mn == -INFINITY)) {
        mn = fmaxf(mn, dpp_max16(mx));
        corr = m[i] == -INFINITY ? 0.f : probability_exp2<Storage>(m[i] - mn);
        m[i] = mn;
#pragma unroll
        for (int e = 0; e < 8; ++e)
          acc[i][e] *= corr;
      }
    } else {
      mn = fmaxf(mn, dpp_max16(mx));
      corr = m[i] == -INFINITY ? 0.f : probability_exp2<Storage>(m[i] - mn);
      m[i] = mn;
#pragma unroll
      for (int e = 0; e < 8; ++e)
        acc[i][e] *= corr;
    }
    float pr[4], ps = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      pr[k] = valid[k] ? probability_exp2<Storage>(s[i][k] - mn) : 0.f;
      ps += pr[k];
    }
    lp[i] = lp[i] * corr + ps;
    p01[i] =
        as_u(half2_t{(_Float16)(pr[0] * vss[0]), (_Float16)(pr[1] * vss[1])});
    p23[i] =
        as_u(half2_t{(_Float16)(pr[2] * vss[2]), (_Float16)(pr[3] * vss[3])});
  }
  u32x4 first = {p01[0], p01[1], p01[2], 0};
  u32x4 second = {p23[0], p23[1], p23[2], 0};
  if constexpr (__is_same(Storage, CompactShared)) {
    row.first = first;
    row.second = second;
  } else {
    store_probs(sm, 2 * tc, tr, first);
    store_probs(sm, 2 * tc + 1, tr, second);
  }
}

struct ResidentQuery {
  uint32_t words[D / 4][3];
  float scale[3];
};

// Prefill reuses each query across multiple key tiles. Pin all three
// heads in VGPRs and unroll the depth loop to keep their indices constant.
template <bool Resident, class Storage>
__device__ __forceinline__ void query_key(const Storage &sm, int query, int key,
                                          const ResidentQuery &resident,
                                          float (&out)[3][4]) {
  int dots[3][4] = {};
  auto strip = [&](int begin) {
    u32x4 q[4], k[4];
    if constexpr (__is_same(Storage, CompactShared)) {
#pragma unroll
      for (int h = 0; h < 3; ++h) {
        u32x4 words = sm.qt3[begin / 4][h][query / 4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          q[j][h] = words[j];
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if constexpr (!__is_same(Storage, CompactShared) && Resident) {
#pragma unroll
        for (int h = 0; h < 3; ++h)
          q[j][h] = resident.words[begin + j][h];
      } else if constexpr (!__is_same(Storage, CompactShared)) {
        q[j] = *(const u32x4 *)&sm.qt[begin + j][query];
      }
      k[j] = *(const u32x4 *)&sm.packed.k[begin + j][key];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int h = 0; h < 3; ++h)
#pragma unroll
        for (int col = 0; col < 4; ++col)
          dots[h][col] = __builtin_amdgcn_sdot4(
              q[j][h], k[j][col], dots[h][col], false);
    __builtin_amdgcn_sched_barrier(0);
  };
  if constexpr (Resident && !__is_same(Storage, CompactShared)) {
#pragma unroll
    for (int begin = 0; begin < D / 4; begin += 4)
      strip(begin);
  } else {
#pragma unroll 1
    for (int begin = 0; begin < D / 4; begin += 4)
      strip(begin);
  }
#pragma unroll
  for (int h = 0; h < 3; ++h) {
    float scale;
    if constexpr (Resident)
      scale = resident.scale[h];
    else
      scale = sm.qs[0][query + h];
#pragma unroll
    for (int col = 0; col < 4; ++col)
      out[h][col] = (float)dots[h][col] * scale;
  }
}

template <class Storage>
__device__ __forceinline__ void probability_value(const Storage &sm, int query,
                                                  int channel,
                                                  float (&acc)[3][8]) {
#pragma unroll 1
  for (int begin = 0; begin < KT / 2; begin += 4) {
    u32x4 prob[4], left[4], right[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      prob[j] = read_probs(sm, begin + j, query);
      left[j] = *(const u32x4 *)&sm.packed.v[begin + j][channel];
      right[j] = *(const u32x4 *)&sm.packed.v[begin + j][64 + channel];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int h = 0; h < 3; ++h)
#pragma unroll
        for (int col = 0; col < 4; ++col) {
          acc[h][col] = __builtin_amdgcn_fdot2(as_h2(prob[j][h]), as_h2(left[j][col]),
                                               acc[h][col], false);
          acc[h][4 + col] = __builtin_amdgcn_fdot2(as_h2(prob[j][h]), as_h2(right[j][col]),
                                                   acc[h][4 + col], false);
        }
    __builtin_amdgcn_sched_barrier(0);
  }
}

template <int Lane>
__device__ __forceinline__ void register_pv(const CompactShared &sm,
                                            const RowProbabilities &row,
                                            int col, float (&acc)[3][8]) {
#pragma unroll
  for (int pair = 0; pair < 2; ++pair) {
    u32x4 lo = *(const u32x4 *)&sm.packed.v[2 * Lane + pair][col];
    u32x4 hi = *(const u32x4 *)&sm.packed.v[2 * Lane + pair][64 + col];
    u32x4 src = pair ? row.second : row.first;
#pragma unroll
    for (int h = 0; h < 3; ++h) {
      half2_t p = as_h2(row_broadcast<Lane>(src[h]));
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        acc[h][c] = __builtin_amdgcn_fdot2(p, as_h2(lo[c]), acc[h][c], false);
        acc[h][4 + c] = __builtin_amdgcn_fdot2(p, as_h2(hi[c]), acc[h][4 + c], false);
      }
    }
  }
  __builtin_amdgcn_sched_barrier(0);
  if constexpr (Lane + 1 < 16)
    register_pv<Lane + 1>(sm, row, col, acc);
}

// The PV scale maps a whole 64-key block to [0,255]. gfx906 can
// round each nonnegative probability straight into its destination byte.
__device__ __forceinline__ uint32_t pack_probability_bytes(const float (&p)[4], float inv) {
  uint32_t word = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    word = __builtin_amdgcn_cvt_pk_u8_f32(p[i] * inv, i, word);
  return word;
}

// One unsigned byte represents P times the per-token V scale. A fresh
// scale for each group of 64 keys uses the full magnitude range even for
// a distant block whose probabilities are all small.
template <bool Centered, bool Bounded = false, class Storage>
__device__ __forceinline__ void
distant_probabilities(Storage &sm, int tr, int tc, float (&s)[3][4],
                      float (&m)[3], float (&den)[3], float (&acc)[3][8],
                      float (&scale)[3], int (&offset)[3], RowProbabilities &row) {
  u32x4 packed = {};
  if constexpr (Bounded) {
    // One wave vote covers all three query heads in the normal range.
    // On an excursion, preserve each head's separate reference and its
    // original four-row wave vote before updating the accumulated values.
    float candidate[3];
    bool exceeds[3];
#pragma unroll
    for (int h = 0; h < 3; ++h) {
      float mx = m[h];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        s[h][k] *= sm.packed.ks[tc * 4 + k];
        mx = fmaxf(mx, s[h][k]);
      }
      candidate[h] = mx;
      exceeds[h] = mx > m[h] + 16.f;
    }
    if (__any(exceeds[0] | exceeds[1] | exceeds[2])) {
#pragma unroll
      for (int h = 0; h < 3; ++h) {
        if (__any(exceeds[h])) {
          float mx = dpp_max16(candidate[h]);
          float corr = __builtin_amdgcn_exp2f(m[h] - mx);
          m[h] = mx;
#pragma unroll
          for (int j = 0; j < 8; ++j)
            acc[h][j] *= corr;
          den[h] *= corr;
        }
      }
    }
  }
#pragma unroll
  for (int h = 0; h < 3; ++h) {
    float mx = m[h], corr = 1.f;
    if constexpr (!Bounded) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        s[h][k] *= sm.packed.ks[tc * 4 + k];
        mx = fmaxf(mx, s[h][k]);
      }
      mx = dpp_max16(mx);
      corr = exp2f(m[h] - mx);
      m[h] = mx;
    }
    float pv[4], ps = 0.f, hi = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float pr = Bounded ? __builtin_amdgcn_exp2f(s[h][k] - mx) : exp2f(s[h][k] - mx);
      ps += pr;
      pv[k] = pr * sm.packed.vs[tc * 4 + k];
      hi = fmaxf(hi, pv[k]);
    }
    if constexpr (Bounded) {
      den[h] += ps;
    } else {
      den[h] = fmaf(den[h], corr, ps);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        acc[h][j] *= corr;
    }
    hi = dpp_max16(hi);
    // Bound the reciprocal when the entire block underflows against the
    // running maximum. Its products are already below binary16 precision.
    float peak = fmaxf(hi, 0x1p-100f);
    float inv = Bounded ? 255.f * __builtin_amdgcn_rcpf(peak) : 255.f / peak;
    scale[h] = hi * (1.f / 255.f);
    const uint32_t word = pack_probability_bytes(pv, inv);
    if constexpr (Centered) {
      packed[h] = word ^ 0x80808080u;
    } else {
      unsigned sum = __builtin_amdgcn_udot4(word, 0x01010101u, 0, false);
      offset[h] = (int)dpp_sum16((float)sum) * 128;
      packed[h] = word;
    }
  }
  if constexpr (__is_same(Storage, CompactShared))
    row.first = packed;
  else
    store_probs(sm, tc, tr, packed);
}

// Each row's sixteen lanes own four adjacent byte probabilities apiece.
// A fixed lane broadcast feeds all eight output channels through the same
// unsigned dot, with no variable-index wave permutation in the inner loop.
template <bool Centered>
__device__ __forceinline__ int byte_pv_dot(uint32_t p, uint32_t v, int acc) {
  if constexpr (Centered)
    return __builtin_amdgcn_sdot4(p, v, acc, false);
  return __builtin_amdgcn_udot4(p, v, acc, false);
}

template <bool Centered, int Lane>
__device__ __forceinline__ void register_byte_pv(const CompactShared &sm,
    const RowProbabilities &row, int col, int (&dots)[3][8]) {
  const u32x4 lo0 = *(const u32x4 *)&sm.packed.v[Lane][col];
  const u32x4 hi0 = *(const u32x4 *)&sm.packed.v[Lane][64 + col];
  const u32x4 lo1 = *(const u32x4 *)&sm.packed.v[Lane + 1][col];
  const u32x4 hi1 = *(const u32x4 *)&sm.packed.v[Lane + 1][64 + col];
#pragma unroll
  for (int h = 0; h < 3; ++h) {
    uint32_t p0 = row_broadcast<Lane>(row.first[h]);
    uint32_t p1 = row_broadcast<Lane + 1>(row.first[h]);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      int a = byte_pv_dot<Centered>(p0, lo0[c], dots[h][c]);
      int b = byte_pv_dot<Centered>(p0, hi0[c], dots[h][4 + c]);
      dots[h][c] = byte_pv_dot<Centered>(p1, lo1[c], a);
      dots[h][4 + c] = byte_pv_dot<Centered>(p1, hi1[c], b);
    }
  }
  __builtin_amdgcn_sched_barrier(0);
  if constexpr (Lane + 2 < 16)
    register_byte_pv<Centered, Lane + 2>(sm, row, col, dots);
}

template <bool Centered, class Storage>
__device__ __forceinline__ void
distant_values(const Storage &sm, int qr, int col, const float (&scale)[3],
               const int (&offset)[3], float (&acc)[3][8], const RowProbabilities &row) {
  int dots[3][8] = {};
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    int bias = Centered ? (int)sm.packed.v[16][col + c / 4 * 64 + c % 4] : 0;
#pragma unroll
    for (int h = 0; h < 3; ++h)
      dots[h][c] = bias;
  }
  if constexpr (__is_same(Storage, CompactShared)) {
    register_byte_pv<Centered, 0>(sm, row, col, dots);
  } else {
#pragma unroll 4
    for (int g = 0; g < 16; ++g) {
      u32x4 p = read_probs(sm, g, qr);
      u32x4 a = *(const u32x4 *)&sm.packed.v[g][col];
      u32x4 b = *(const u32x4 *)&sm.packed.v[g][64 + col];
#pragma unroll
      for (int h = 0; h < 3; ++h)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          dots[h][c] = byte_pv_dot<Centered>(p[h], a[c], dots[h][c]);
          dots[h][4 + c] = byte_pv_dot<Centered>(p[h], b[c], dots[h][4 + c]);
        }
    }
  }
#pragma unroll
  for (int h = 0; h < 3; ++h)
#pragma unroll
    for (int c = 0; c < 8; ++c)
      acc[h][c] = fmaf(Centered ? dots[h][c] : dots[h][c] - offset[h], scale[h], acc[h][c]);
}

// Once the global prefix has a full visible window, all earlier panels
// are signed-byte PV in head-major order. A single scalar resource covers
// that contiguous span and the first FP16 panel after it.
template <bool Secondary = false, int Pitch = sizeof(PackedKV)>
__device__ __forceinline__ void byte_prefix(CompactShared &sm, const uint8_t *panel,
    int tiles, int tr, int tc, const ResidentQuery &q, float (&peak)[3],
    float (&mass)[3], float (&acc)[3][8], const ByteValues *values = nullptr) {
  auto buf = weight_buffer(panel, tiles * Pitch + key_bytes);
  BufferDescriptor vbuf;
  if constexpr (Secondary)
    vbuf = weight_buffer(values, tiles * sizeof(ByteValues));
#pragma unroll 1
  for (int t = 0; t < tiles; ++t) {
    int base = t * Pitch;
    wait_global_to_lds();
    if constexpr (Secondary)
      prefetch_panel<17 * D>(vbuf, t * sizeof(ByteValues), sm.packed.v);
    else
      prefetch_panel<17 * D>(buf, base + offsetof(PackedKV, v), sm.packed.v);
    float scores[3][4], scale[3];
    int offset[3];
    RowProbabilities probs;
    query_key<true>(sm, 4 * tr, 4 * tc, q, scores);
    distant_probabilities<true, true>(sm, tr, tc, scores, peak, mass, acc, scale, offset, probs);
    wait_global_to_lds();
    prefetch_panel<key_bytes / 4>(buf, base + Pitch, sm.packed.k);
    distant_values<true>(sm, 4 * tr, 4 * tc, scale, offset, acc, probs);
  }
}

template <bool Split = false, bool Packed = false, bool Resident = false,
          int BytePV = 0, int Pieces = 1, class Storage = Shared>
__device__ __noinline__ void tile(const Inst &u, Storage &sm, int tokens,
                                  int context, int head, int t0, int part = 0, int bias_first = 0,
                                  int bias_heads = 24, int first_head = 0) {
  // All lanes in the workgroup walk the same packed KV head and bounds.
  // The device-call ABI passes these arguments in VGPRs. Recover their
  // uniformity before the loop so its offsets and limits stay in SGPRs.
  if constexpr (Packed) {
    context = __builtin_amdgcn_readfirstlane(context);
    t0 = __builtin_amdgcn_readfirstlane(t0);
    head = __builtin_amdgcn_readfirstlane(head);
    tokens = __builtin_amdgcn_readfirstlane(tokens);
    bias_first = __builtin_amdgcn_readfirstlane(bias_first);
  }
  int ntok = min(QT, tokens - t0), tr = threadIdx.x / 16, tc = threadIdx.x % 16;
  // An incomplete query tile borrows the final live row for inactive
  // lanes. Those lanes still participate in barriers and never store.
  int qpos = context + t0 + min(tr, ntok - 1), kend = context + t0 + ntok;
  int kbegin = u.mode ? max(0, context + t0 - 1023) : 0;
  int kt_begin = (kbegin / KT) * KT;
  int tile_end = kend;
  // Split only a sampled global suffix. Each CTA owns complete 64-key
  // tiles and uses the same byte or half PV representation as the full scan.
  if constexpr (Pieces > 1) {
    static_assert(!Split && BytePV == 4 && __is_same(Storage, CompactShared));
    int tiles = (kend + KT - 1) / KT;
    kt_begin = (part * tiles / Pieces) * KT;
    tile_end = min(kend, ((part + 1) * tiles / Pieces) * KT);
  }
  if constexpr (Split) {
    const int tiles = (kend - kt_begin + KT - 1) / KT;
    tile_end = min(kend, kt_begin + ((part + 1) * tiles / u.k) * KT);
    kt_begin += (part * tiles / u.k) * KT;
  }
  const int *q = (const int *)u.p[5];
  const float *qs = (const float *)u.p[6];
  const float *sink = (const float *)u.p[4];
  const KV *kv = (const KV *)u.p[2];
  int bias_row = (t0 - bias_first + min(tr, ntok - 1)) * bias_heads + (head - first_head) * 3;
  const float *bias = (const float *)u.p[3] + size_t(bias_row) * 1024;
  ResidentQuery resident;
  if constexpr (__is_same(Storage, CompactShared)) {
    static_assert(Resident && Packed);
    int row = (t0 + min(tr, ntok - 1)) * 24 + head * 3;
    for (int h = 0; h < 3; ++h) {
      if (tc < 8)
        sm.qt3[tc][h][tr] = ((const u32x4 *)q)[(row + h) * 8 + tc];
      resident.scale[h] = qs[row + h];
    }
    __syncthreads();
  } else {
    for (int i = threadIdx.x; i < ROWS * 32; i += THREADS) {
      int r = i % ROWS, c = i / ROWS;
      int row = (t0 + min(r / 4, ntok - 1)) * 24 + head * 3 + min(r % 4, 2);
      sm.qt[c][r] = q[row * 32 + c];
      if (!c)
        sm.qs[0][r] = qs[row];
    }
    __syncthreads();

    if constexpr (Resident) {
#pragma unroll
    for (int p = 0; p < D / 4; ++p)
#pragma unroll
      for (int h = 0; h < 3; ++h)
        resident.words[p][h] = sm.qt[p][4 * tr + h];
#pragma unroll
    for (int h = 0; h < 3; ++h)
      resident.scale[h] = sm.qs[0][4 * tr + h];
    }
  }
  float m[3], lp[3], acc[3][8];
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    m[i] = sink[(t0 + min(tr, ntok - 1)) * 24 + head * 3 + min(i, 2)] * LOG2E;
    if (Split && part)
      m[i] = -1e30f;
    lp[i] = tc == 0 && ((!Split && Pieces == 1) || part == 0) ? 1.f : 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e)
      acc[i][e] = 0.f;
  }

  const int first = u.mode ? max(0, context - 1023) / KT : 0;
  const bool head_major = !u.mode && (context >= 4096 || BytePV == 4);
  // Schedule::attention uses the unused query pointer as a scalar option.
  // Older commands may still supply a real pointer in that field.
  const auto option = (uintptr_t)u.p[1];
  const bool use_bytes = BytePV && Packed && Resident &&
                         (option == BytePV || (BytePV == 2 && option == 4) ||
                          ((BytePV == 2 || BytePV == 4) && option == 6));
  const int panel_stride = head_major ? 1 : 8;
  const int count = (context + tokens + KT - 1) / KT - first;
  const int prefix = Packed && head_major && option == 6 ? distant_tiles(context) : 0;
  const int pitch = head_bytes(count, prefix);
  const auto *prepared = (const uint8_t *)u.p[8];
  const uint8_t *panel = nullptr;
  if constexpr (Packed) {
    int index = kt_begin / KT - first;
    panel = head_major ? prepared + size_t(head) * pitch + head_bytes(index, min(index, prefix))
                       : prepared + size_t(index * 8 + head) * sizeof(PackedKV);
    if (kt_begin < tile_end)
      prefetch_keys(weight_buffer(panel, key_bytes), sm);
  }
  constexpr bool contiguous_prefix = (BytePV == 2 || BytePV == 4) && !Split && Packed && Resident &&
                                     __is_same(Storage, CompactShared);
  if constexpr (contiguous_prefix) {
    if (head_major && use_bytes) {
      const int fixed = distant_tiles(context);
      int byte_tiles = fixed;
      if constexpr (Pieces > 1)
        byte_tiles = max(0, min(fixed, tile_end / KT) - kt_begin / KT);
      if (prefix)
        byte_prefix<false, sizeof(ByteKV)>(sm, panel, byte_tiles, tr, tc, resident, m, lp, acc);
      else
        byte_prefix(sm, panel, byte_tiles, tr, tc, resident, m, lp, acc);
      panel += size_t(byte_tiles) * (prefix ? sizeof(ByteKV) : sizeof(PackedKV));
      kt_begin += byte_tiles * KT;
      if constexpr (BytePV == 4) {
        int first_dynamic = 0;
        int dynamic = distant_tiles(context + t0) - fixed;
        if constexpr (Pieces > 1) {
          first_dynamic = max(0, kt_begin / KT - fixed);
          dynamic = max(0, min(fixed + dynamic, tile_end / KT) - kt_begin / KT);
        }
        if (dynamic) {
          int stride = distant_tiles(context + tokens - 1) - fixed;
          auto *v = (const ByteValues *)(prepared + size_t(8) * pitch);
          byte_prefix<true>(sm, panel, dynamic, tr, tc, resident, m, lp, acc, v + head * stride + first_dynamic);
          panel += size_t(dynamic) * sizeof(PackedKV);
          kt_begin += dynamic * KT;
        }
      }
    }
  }
  for (int k0 = kt_begin; k0 < tile_end; k0 += KT) {
    const bool bytes = !contiguous_prefix && use_bytes && byte_panel(u.mode, context, k0);
    if constexpr (Packed) {
      wait_global_to_lds(); // all waves finished previous PV, this tile's K is
                            // ready
      if (bytes) {
        prefetch_panel<(BytePV == 2 ? 17 : 16) * D>(weight_buffer(panel, sizeof(PackedKV)),
                               offsetof(PackedKV, v), sm.packed.v);
      } else {
        prefetch_panel<sizeof(sm.packed.v) / 4>(
            weight_buffer(panel, sizeof(PackedKV)), offsetof(PackedKV, v),
            sm.packed.v);
      }
    } else {
      __syncthreads();
      load_raw(sm, kv, u, head, k0, kend);
    }
    // QK: 4 rows (token tr) x 4 keys (4 tc .. 4 tc + 3).
    float s[3][4];
    query_key<Resident>(sm, 4 * tr, 4 * tc, resident, s);
    RowProbabilities row;
    // Online softmax (fp32) per row; P' = p * V scale (x PSCALE) -> fp16 key
    // pairs.
    const bool distant = Packed && !u.mode &&
                         k0 + KT - 1 <= context + t0 - 1024;
    float byte_scale[3];
    int byte_offset[3];
    if (bytes)
      distant_probabilities<BytePV == 2>(sm, tr, tc, s, m, lp, acc, byte_scale, byte_offset, row);
    else if (distant)
      tile_probabilities<BiasTile::Distant>(u, sm, bias, tr, tc, k0, kbegin,
                               qpos, ntok, s, m, lp, acc, row);
    else if (Packed && k0 + KT - 1 <= context + t0 &&
             kend - 1 - k0 < 1024)
      tile_probabilities<BiasTile::Window>(u, sm, bias, tr, tc, k0,
                                          kbegin, qpos, ntok, s, m, lp, acc, row);
    else
      tile_probabilities<BiasTile::Edge>(u, sm, bias, tr, tc, k0, kbegin,
                                qpos, ntok, s, m, lp, acc, row);
    if constexpr (Packed) {
      wait_global_to_lds(); // current V is resident, current K has been
                            // consumed
      if (k0 + KT < tile_end) {
        panel += panel_stride * (k0 / KT < prefix ? sizeof(ByteKV) : sizeof(PackedKV));
        prefetch_keys(weight_buffer(panel, sizeof(PackedKV)), sm);
      }
    } else {
      lds_barrier();
    }
    // PV: rows 4 tr .. +3 x dims 4 tc .. +3 and 64 + 4 tc .. +3.
    if (bytes)
      distant_values<BytePV == 2>(sm, 4 * tr, 4 * tc, byte_scale, byte_offset, acc, row);
    else if constexpr (__is_same(Storage, CompactShared))
      register_pv<0>(sm, row, 4 * tc, acc);
    else
      probability_value(sm, 4 * tr, 4 * tc, acc);
  }
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const float l = dpp_sum16(lp[i]);
    if (tr < ntok) {
      const int row = (t0 + tr) * 24 + head * 3 + i;
      float *dst;
      float inv;
      if constexpr (Pieces > 1) {
        int relative_row = (t0 + tr - bias_first) * 24 + head * 3 + i;
        dst = (float *)u.p[7] + (relative_row * Pieces + part) * (D + 2);
        if (!tc) {
          dst[D] = m[i];
          dst[D + 1] = l;
        }
        dst += 4 * tc;
        inv = 1.f;
      } else if constexpr (Split) {
        dst = (float *)u.p[7] + (row * u.k + part) * (D + 2);
        if (!tc) {
          dst[D] = m[i] / LOG2E;
          dst[D + 1] = l;
        }
        dst += 4 * tc;
        inv = 1.f / PSCALE;
      } else {
        dst = (float *)u.p[0] + row * D + 4 * tc;
        inv = l > 0.f ? 1.f / (l * PSCALE) : 0.f;
      }
      for (int e = 0; e < 4; ++e) {
        dst[e] = acc[i][e] * inv;
        dst[64 + e] = acc[i][4 + e] * inv;
      }
    }
  }
  __syncthreads();
}

// One transfer brings the next 64 compact KV records straight into LDS.
// Consume the current block while the memory unit fills the other slot.
struct VerifyStream {
  CompactKV block[2];
};
static_assert(sizeof(VerifyStream) < 65536);

__device__ __forceinline__ void stream_kv(VerifyStream &sm, const Inst &u,
                                          int kt, int head, int slot) {
  // Compact cache capacities are multiples of KT, so a tile never
  // straddles the physical end of the sliding-window ring.
  int physical = u.mode ? kt % (u.n / KT) : kt;
  const auto *src = (const CompactKV *)u.p[2] + physical * 8 + head;
  auto buffer = weight_buffer(src, sizeof(CompactKV));
  prefetch_panel<sizeof(CompactKV) / 4>(buffer, 0, &sm.block[slot]);
}

// Short verification blocks give each query an entire wave (four positions)
// or half a wave (eight positions). Every lane scores one or two adjacent
// keys and owns the matching two or four output channels.
template <int Rows, bool Stream = false, class Storage>
__device__ __noinline__ void verify_tile(const Inst &u, Storage &sm, int tokens,
                                         int context, int head, int part) {
  constexpr int lanes = 256 / Rows, keys = 64 / lanes, dims = 128 / lanes;
  // Four rows assign a full wave to each query; eight assign a half-wave.
  constexpr bool full_wave = Stream && Rows == 4;
  const int tid = threadIdx.x, tr = tid / lanes, tc = tid % lanes;
  int row = min(tr, tokens - 1) * 24 + head * 3;
  int qpos = context + tr, end = context + tokens,
      lo = u.mode ? max(0, context - 1023) : 0;
  int first = lo / 64, count = (end + 63) / 64 - first;
  int begin = first + part * count / u.k,
      stop = first + (part + 1) * count / u.k;
  const int *q = (const int *)u.p[5];
  int query_words[3];
  if constexpr (Stream) {
    // Each (half-)wave owns a query row. Its lanes hold the packed depth
    // words across every KV block in this split.
#pragma unroll
    for (int h = 0; h < 3; ++h)
      query_words[h] = q[(row + h) * 32 + tc % 32];
  } else {
    for (int i = tid; i < Rows * 4 * 32; i += 256) {
      int h = i / 32 % 4, t = i / 128;
      sm.qt[i % 32][4 * t + h] =
          q[((min(t, tokens - 1) * 24 + head * 3 + min(h, 2)) * 32) + i % 32];
    }
  }
  float m[3], den[3], qs[3], acc[3][dims] = {};
#pragma unroll
  for (int h = 0; h < 3; ++h) {
    m[h] = part ? -1e30f : ((const float *)u.p[4])[row + h] * LOG2E;
    den[h] = !part && !tc ? 1.f : 0.f;
    qs[h] = ((const float *)u.p[6])[row + h];
  }
  if constexpr (Stream)
    if (begin < stop)
      stream_kv(sm, u, begin, head, begin % 2);
  for (int kt = begin; kt < stop; ++kt) {
    int slot = kt % 2;
    if constexpr (Stream) {
      wait_global_to_lds();
      if (kt + 1 < stop)
        stream_kv(sm, u, kt + 1, head, slot ^ 1);
    } else {
      __syncthreads();
      load_raw(sm, (const KV *)u.p[2], u, head, kt * 64, end);
    }
    float sk[keys], sv[keys];
#pragma unroll
    for (int k = 0; k < keys; ++k) {
      int c = tc * keys + k;
      if constexpr (Stream) {
        bool live = kt * KT + c < end;
        sk[k] = live ? __half2float(sm.block[slot].sk[c]) * (0.08838834764831845f * LOG2E) : 0.f;
        sv[k] = live ? __half2float(sm.block[slot].sv[c]) * PSCALE : 0.f;
      } else {
        sk[k] = sm.packed.ks[c];
        sv[k] = sm.packed.vs[c];
      }
    }
    int dots[3][keys] = {};
#pragma unroll 8
    for (int p = 0; p < 32; ++p) {
      u32x4 query;
      if constexpr (Stream) {
#pragma unroll
        for (int h = 0; h < 3; ++h) {
          if constexpr (full_wave)
            query[h] = __builtin_amdgcn_readlane(query_words[h], p);
          else
            query[h] = __shfl(query_words[h], p, 32);
        }
      } else
        query = *(const u32x4 *)&sm.qt[p][4 * tr];
#pragma unroll
      for (int k = 0; k < keys; ++k) {
        int w;
        if constexpr (Stream)
          w = sm.block[slot].k[p][tc * keys + k];
        else
          w = sm.packed.k[p][tc * keys + k];
#pragma unroll
        for (int h = 0; h < 3; ++h)
          dots[h][k] = __builtin_amdgcn_sdot4(query[h], w, dots[h][k], false);
      }
    }
    u32x4 pairs = {};
    bool distant = Stream && !u.mode && (kt + 1) * KT <= context - 1023;
#pragma unroll
    for (int h = 0; h < 3; ++h) {
      float scores[keys], mx = m[h];
#pragma unroll
      for (int k = 0; k < keys; ++k) {
        if (distant) {
          scores[k] = (dots[h][k] * qs[h]) * sk[k];
        } else {
          int col = tc * keys + k, dist = qpos - (kt * 64 + col);
          bool valid = dist >= 0 && (!u.mode || dist < 1024) && tr < tokens;
          float bias = valid && dist < 1024
                           ? ((const float *)u.p[3])[(row + h) * 1024 + dist]
                           : 0.f;
          scores[k] =
              valid ? fmaf(dots[h][k] * qs[h], sk[k], bias * LOG2E) : -INFINITY;
        }
        mx = fmaxf(mx, scores[k]);
      }
      float corr = 1.f;
      if (!Stream || __any(mx > m[h])) {
        if constexpr (Stream) {
          for (int d = lanes / 2; d >= 16; d >>= 1)
            mx = fmaxf(mx, __shfl_xor(mx, d, lanes));
          mx = dpp_max16(mx);
        } else {
          for (int d = lanes / 2; d; d >>= 1)
            mx = fmaxf(mx, __shfl_xor(mx, d, lanes));
        }
        corr = exp2f(m[h] - mx);
        m[h] = mx;
      }
      float ps = 0.f;
      float pv[keys];
#pragma unroll
      for (int k = 0; k < keys; ++k) {
        float prob = exp2f(scores[k] - mx);
        ps += prob;
        pv[k] = prob * sv[k];
        // The one-key path narrows a rounded FP32 product. Keep that
        // boundary; the two-key path uses the original mixed FP16 packing.
        if constexpr (full_wave)
          asm("" : "+v"(pv[k]));
      }
      den[h] = den[h] * corr + ps;
#pragma unroll
      for (int d = 0; d < dims; ++d)
        acc[h][d] *= corr;
      if constexpr (Stream) {
        float other;
        if constexpr (full_wave)
          other = __shfl_xor(pv[0], 1);
        else
          other = pv[1];
        pairs[h] = as_u(half2_t{(_Float16)pv[0], (_Float16)other});
      } else if constexpr (keys == 1) {
        float right = __shfl_xor(pv[0], 1);
        if (!(tc % 2))
          sm.pt[tc / 2][4 * tr + h] =
              as_u(half2_t{(_Float16)pv[0], (_Float16)right});
      } else {
        sm.pt[tc][4 * tr + h] = as_u(half2_t{(_Float16)pv[0], (_Float16)pv[1]});
      }
    }
    // The streamed path reads both probabilities and packed V directly.
    if constexpr (!Stream) lds_barrier();
#pragma unroll 4
    for (int p = 0; p < 32; ++p) {
      u32x4 prob;
      if constexpr (full_wave) {
        // Each full wave owns one query row. A scalar lane read feeds both
        // output channels, with no cross-wave probability exchange.
#pragma unroll
        for (int h = 0; h < 3; ++h)
          prob[h] = __builtin_amdgcn_readlane(pairs[h], 2 * p);
      } else if constexpr (Stream) {
        // The low and high half-wave each broadcast within their own query.
#pragma unroll
        for (int h = 0; h < 3; ++h)
          prob[h] = __shfl(pairs[h], p, 32);
      } else
        prob = *(const u32x4 *)&sm.pt[p][4 * tr];
      uint32_t raw_v;
      u32x4 packed_values;
      if constexpr (Stream && !full_wave)
        packed_values = expand_value_pairs(*(const u32x2 *)&sm.block[slot].v[p][tc * 4][0]);
      if constexpr (full_wave)
        raw_v = *(const uint32_t *)&sm.block[slot].v[p][tc * 2][0] ^ 0x80808080u;
#pragma unroll
      for (int d = 0; d < dims; ++d) {
        half2_t v;
        if constexpr (full_wave)
          v = as_h2(i8pair(raw_v, d ? 0x04030402u : 0x04010400u));
        else if constexpr (Stream)
          v = as_h2(packed_values[d]);
        else
          v = as_h2(sm.packed.v[p][tc * dims + d]);
#pragma unroll
        for (int h = 0; h < 3; ++h)
          acc[h][d] =
              __builtin_amdgcn_fdot2(as_h2(prob[h]), v, acc[h][d], false);
      }
    }
  }
  if (tr < tokens) {
#pragma unroll
    for (int h = 0; h < 3; ++h) {
      float *dst = (float *)u.p[7] + ((row + h) * u.k + part) * 130;
      float z = den[h];
      for (int d = lanes / 2; d; d >>= 1)
        z += __shfl_down(z, d, lanes);
      if (!tc) {
        dst[128] = m[h] / LOG2E;
        dst[129] = z;
      }
#pragma unroll
      for (int d = 0; d < dims; ++d)
        dst[tc * dims + d] = acc[h][d] / PSCALE;
    }
  }
  __syncthreads();
}
// All tiles share the prepared KV panels and absolute sequence positions.
// Only the transient relative-bias row index is local to this query slice.
template <int Heads = 8, class Storage>
__device__ __noinline__ void packed_queries(const Inst &u, Storage &sm,
    int tokens, int context, int first, int rows, int first_head = 0) {
  int tiles = (rows + QT - 1) / QT;
  const bool extra = __is_same(Storage, CompactShared) && !u.mode &&
                     ((uintptr_t)u.p[1] == 4 || (uintptr_t)u.p[1] == 6) && tokens >= 2048;
  const bool head_major = !u.mode && (extra || context >= 4096);
  for (int job = blockIdx.x; job < tiles * Heads; job += gridDim.x) {
    int head = first_head + (head_major ? job / tiles : job % Heads);
    int row_tile = head_major ? job % tiles : job / Heads;
    // Pair heads with opposite causal lengths on the compact grid. Adjacent
    // workgroups still read nearby queries from the same head-major KV panel.
    if constexpr (__is_same(Storage, CompactShared)) {
      if (head_major && (head & 1))
        row_tile = tiles - 1 - row_tile;
    }
    int t0 = first + row_tile * QT;
    if constexpr (__is_same(Storage, CompactShared)) {
      if (extra) {
        tile<false, true, true, 4>(u, sm, tokens, context, head, t0, 0, first, Heads * 3, first_head);
        continue;
      }
    }
    if (((uintptr_t)u.p[1] == 2 || (uintptr_t)u.p[1] == 4 || (uintptr_t)u.p[1] == 6) && head_major)
      tile<false, true, true, 2>(u, sm, tokens, context, head, t0, 0, first, Heads * 3, first_head);
    else if ((uintptr_t)u.p[1] == 1 && head_major)
      tile<false, true, true, 1>(u, sm, tokens, context, head, t0, 0, first, Heads * 3, first_head);
    else
      tile<false, true, true>(u, sm, tokens, context, head, t0, 0, first, Heads * 3, first_head);
  }
}

} // namespace flash
