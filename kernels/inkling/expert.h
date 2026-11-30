// One packed tile holds 128 output channels. A row contributes 16 signed
// bytes to each of eight K segments within a quantization group. Both
// resident kernels stream the same copy of the expert weights.
using WeightWords = int __attribute__((ext_vector_type(4)));
using BufferDescriptor = int __attribute__((ext_vector_type(4)));
using LDSPointer = __attribute__((address_space(3))) uint32_t *;
__device__ WeightWords raw_load4(BufferDescriptor, int, int, int) __asm(
    "llvm.amdgcn.raw.buffer.load.v4i32");
__device__ void raw_to_lds(BufferDescriptor, LDSPointer, int, int, int, int,
                           int) __asm("llvm.amdgcn.raw.buffer.load.lds");

struct ExpertPanels {
  alignas(16) int a[2][32][64], b[2][32][128];
};
struct ExpertTile : ExpertPanels {
  int slots[64];
};

__device__ __forceinline__ float expert_activation(float g, float v, float w) {
  return (4 * tanhf(g * .25f)) / (1 + expf(-g)) * (25 * tanhf(v * .04f)) * w;
}

template <bool Act, bool Gated = false>
__device__ __forceinline__ float input_value(const float *x, int off,
                                             float weight, const float *gate = nullptr) {
  if constexpr (Gated)
    return x[off] / (1.f + expf(-gate[off]));
  if constexpr (Act)
    return expert_activation(x[2 * off], x[2 * off + 1], weight);
  else
    return x[off];
}

// Put the four K words consumed by one of the eight partial dots next to
// one another. Each wave writes a complete g128 group once at quantization.
__device__ __forceinline__ void store_expert_words(int *dst, int lane,
                                                  float v, float z, float scale) {
  unsigned lo = (uint8_t)quantize_i8(v / scale);
  unsigned hi = (uint8_t)quantize_i8(z / scale);
  lo |= __shfl_down(lo, 1) << 8;
  hi |= __shfl_down(hi, 1) << 8;
  lo |= __shfl_down(lo, 2) << 16;
  hi |= __shfl_down(hi, 2) << 16;
  if (!(lane % 4)) {
    int pack = lane / 4;
    int dest = (pack % 8) * 4 + pack / 8;
    dst[dest] = (int)lo;
    dst[dest + 2] = (int)hi;
  }
}

// A canonical row and its g128 scale are sufficient for GEMV. GEMM reads
// the same quantized values already transposed into the sorted tile layout.
template <int M, bool Act, bool Gated = false>
__device__ __noinline__ void quantize_packed(const Inst &u, int tokens,
                                             GemmTile &sm) {
  const int groups = u.k / 128, tid = threadIdx.x, lane = tid % 64;
  const float *x = (const float *)u.p[1], *prob = (const float *)u.p[6];
  const float *gate = (const float *)u.p[7];
  if (tokens == 1 || (tokens < 16 && u.n >= 2)) {
    int wave = (blockIdx.x * 256 + tid) / 64;
    for (int j = wave; j < tokens * u.mode * groups; j += gridDim.x * 4) {
      int src = j / groups, off = j * 128 + lane;
      float w = Act ? prob[src] : 1.f;
      float v = input_value<Act, Gated>(x, off, w, gate),
            z = input_value<Act, Gated>(x, off + 64, w, gate);
      float mx = maximum(fmaxf(fabsf(v), fabsf(z))),
            scale = mx > 0 ? mx / 127.f : 1.f;
      if (!lane)
        ((float *)u.p[2])[j] = scale;
      if (u.n == 3 && ((tokens >= 2 && tokens < 16 && u.p[7]) ||
                       (tokens == 1 && (uintptr_t)u.p[7] == 2)))
        store_expert_words((int *)u.p[0] + j * 32, lane, v, z, scale);
      else {
        ((int8_t *)u.p[0])[off] = quantize_i8(v / scale);
        ((int8_t *)u.p[0])[off + 64] = quantize_i8(z / scale);
      }
    }
    return;
  }
  const bool routed = u.n == 3;
  const int *list = (const int *)u.p[4], *table = (const int *)u.p[5];
  const int blocks = routed ? list[0] : (tokens + M - 1) / M;
  for (int task = blockIdx.x; task < blocks * groups; task += gridDim.x) {
    int tile = task / groups, g = task % groups,
        item = routed ? list[1 + tile] : tile, row0 = (item & 65535) * M;
    const int *routes = routed ? expert_routes(table, tokens, item >> 16) : nullptr;
    int valid = routed ? routes[0] : tokens;
    int *dst = (int *)u.p[3] + (size_t)task * 33 * M;
    // Store packed dwords in their LDS transpose, coalescing the final write.
    for (int row = tid / 64; row < M; row += 4) {
      bool inside = row0 + row < valid;
      int src = inside ? (routed ? routes[1 + row0 + row] : row0 + row) : 0;
      float w = Act ? prob[src] : 1.f;
      int off = (src * groups + g) * 128 + lane;
      float v = input_value<Act, Gated>(x, off, w, gate),
            z = input_value<Act, Gated>(x, off + 64, w, gate);
      float mx = maximum(fmaxf(fabsf(v), fabsf(z))),
            scale = mx > 0 ? mx / 127.f : 1.f;
      if (!lane)
        ((float *)(dst + 32 * M))[row] = scale;
      unsigned q = (uint8_t)quantize_i8(v / scale),
               qh = (uint8_t)quantize_i8(z / scale);
      q |= __shfl_down(q, 1) << 8;
      q |= __shfl_down(q, 2) << 16;
      qh |= __shfl_down(qh, 1) << 8;
      qh |= __shfl_down(qh, 2) << 16;
      if (!(lane % 4)) {
        sm.a[lane / 4][row] = q;
        sm.a[16 + lane / 4][row] = qh;
      }
    }
    __syncthreads();
    for (int i = tid; i < 32 * M; i += 256)
      dst[i] = sm.a[i / M][i % M];
    __syncthreads();
  }
}

// Transpose the routed g128 panel inside each wave. A neighboring pair
// of lanes reads two aligned 16-byte pieces for one token. Each half-wave
// then writes a contiguous span of 32 rows for one packed K word.
template <bool Channel = false>
__device__ __noinline__ void pack_expert_wave64(const Inst &u, int tokens, bool direct_rows = false) {
  const int tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
  const int groups = u.k / 128, row_base = (wave % 2) * 32;
  const int from = (lane % 32) * 2 + lane / 32;
  const int *list = (const int *)u.p[3], *table = (const int *)u.p[4];
  constexpr int batch = Channel ? 2 : 1;
  const int batches = (groups + batch - 1) / batch;
  for (int job = blockIdx.x; job < list[0] * batches; job += gridDim.x) {
    int tile = job / batches, group = job % batches * batch;
    int desc = list[1 + tile], expert = desc >> 16;
    const int *routes = expert_routes(table, tokens, expert);
    int first = (desc & 65535) * 64 + row_base;
    if constexpr (Channel) {
      if (first >= routes[0] || (direct_rows && routes[0] - first + row_base <= 4))
        continue;
    }
    int r = first + lane / 2;
    int src = r < routes[0] ? routes[1 + r] / 8 : 0;
#pragma unroll
    for (int i = 0; i < batch; ++i) {
      int g = group + i;
      if constexpr (Channel) {
        if (g >= groups)
          break;
      }
      int task = tile * groups + g;
      const WeightWords *input =
          (const WeightWords *)u.p[1] + ((size_t)src * groups + g) * 8;
      int *dst = (int *)u.p[0] + (size_t)task * 33 * 64;
      if ((!Channel || g == 0) && wave < 2 && !(lane % 2))
        ((float *)dst)[32 * 64 + row_base + lane / 2] =
            ((const float *)u.p[2])[(size_t)src * groups + g];
#pragma unroll
      for (int seg = (wave / 2) * 4; seg < (wave / 2) * 4 + 4; seg += 2) {
        WeightWords v = input[seg + lane % 2];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int word = (seg + lane / 32) * 4 + j;
          dst[word * 64 + row_base + lane % 32] = __shfl(v[j], from);
        }
      }
    }
  }
}

template <int M>
__device__ __noinline__ void pack_expert_a(const Inst &u, int tokens,
                                           GemmTile &sm) {
  const int tid = threadIdx.x, groups = u.k / 128;
  const int *list = (const int *)u.p[3], *table = (const int *)u.p[4];
  const bool routed = u.mode >= 2;
  int blocks = routed ? list[0] : (tokens + M - 1) / M;
  for (int task = blockIdx.x; task < blocks * groups; task += gridDim.x) {
    int tile = task / groups, g = task % groups,
        item = routed ? list[1 + tile] : tile, row0 = (item & 65535) * M;
    const int *routes = routed ? expert_routes(table, tokens, item >> 16) : nullptr;
    int valid = routed ? routes[0] : tokens;
    int *dst = (int *)u.p[0] + (size_t)task * 33 * M;
    for (int i = tid; i < M * 8; i += 256) {
      int r = i / 8, seg = i % 8,
          slot =
              row0 + r < valid ? (routed ? routes[1 + row0 + r] : row0 + r) : 0;
      int src = u.mode == 2 ? slot / 8 : slot;
      WeightWords v =
          ((const WeightWords *)u.p[1])[((size_t)src * groups + g) * 8 + seg];
      for (int z = 0; z < 4; ++z)
        sm.a[4 * seg + z][r] = v[z];
      if (!seg)
        ((float *)(dst + 32 * M))[r] =
            ((const float *)u.p[2])[(size_t)src * groups + g];
    }
    __syncthreads();
    for (int i = tid; i < 32 * M; i += 256)
      dst[i] = sm.a[i / M][i % M];
    __syncthreads();
  }
}
__device__ __forceinline__ BufferDescriptor weight_buffer(const void *p,
                                                          int size) {
  uintptr_t v = reinterpret_cast<uintptr_t>(p);
  // Each workgroup owns one activation/expert tile. Mark all descriptor
  // fields wave-uniform so LLVM can issue a single scalar resource, without
  // generating an EXEC-mask loop for each direct-to-LDS transaction.
  return BufferDescriptor{__builtin_amdgcn_readfirstlane((int)v),
                          __builtin_amdgcn_readfirstlane((int)(v >> 32)),
                          __builtin_amdgcn_readfirstlane(size), 0x00020000};
}

// Each half wave reads 128 consecutive channels as 32 sixteen-byte
// vectors. Eight partial K sums share one output tile per workgroup.
// Narrow dense projections have only 8-24 N128 tiles. Assign a CTA to 32
// channels so enough CUs can issue weight loads during single-token decode.
__device__ __noinline__ void dense_gemv32(const Inst &u, int tokens,
                                          ExpertTile &sm) {
  const int tid = threadIdx.x, lane_col = tid % 8, kpack = tid / 8;
  const int groups = u.k / 128, nt = u.n / 32;
  float *partial = (float *)sm.a;
  for (int task = blockIdx.x; task < tokens * nt; task += gridDim.x) {
    const int token = task / nt, slice = task % nt, tile = slice / 4;
    const int col = (slice % 4) * 32 + lane_col * 4;
    const WeightWords *w = (const WeightWords *)u.p[2] +
                           ((size_t)tile * groups * 32 + kpack) * 32 + col / 4;
    const int *q = (const int *)u.p[1] + token * groups * 32 + kpack;
    const half_t *sw = (const half_t *)u.p[3] + tile * groups * 128 + col;
    const float *sx = (const float *)u.p[4] + token * groups;
    float acc[4] = {};
    for (int g = 0; g < groups; ++g) {
      WeightWords vals = w[g * 1024];
      int x = q[g * 32];
#pragma unroll
      for (int c = 0; c < 4; ++c)
        acc[c] = fmaf(dot4(x, vals[c], 0),
                      __half2float(sw[g * 128 + c]) * sx[g], acc[c]);
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      float v = acc[c];
#pragma unroll
      for (int d = 32; d >= 8; d >>= 1)
        v += __shfl_down(v, d);
      if (!(kpack % 8))
        partial[(tid / 64) * 32 + lane_col * 4 + c] = v;
    }
    __syncthreads();
    if (tid < 32)
      ((float *)u.p[0])[token * u.n + slice * 32 + tid] =
          (partial[tid] + partial[32 + tid]) +
          (partial[64 + tid] + partial[96 + tid]);
    __syncthreads();
  }
}
__device__ __noinline__ void packed_gemv(const Inst &u, int tokens,
                                         ExpertTile &sm) {
  const int tid = threadIdx.x, sub = tid / 32, col = 4 * (tid % 32);
  const int nt = u.n / 128, groups = u.k / 128, routes = u.mode >= 2 ? 8 : 1;
  float *partial = (float *)&sm.a[0][0][0];
  for (int task = blockIdx.x; task < tokens * routes * nt; task += gridDim.x) {
    int slot = task / nt, tile = task % nt,
        src = u.mode == 3 ? slot : slot / routes;
    int expert = routes == 8 ? ((const int *)u.p[5])[slot] : 0;
    size_t base = ((size_t)expert * nt + tile) * groups;
    const WeightWords *w =
        (const WeightWords *)u.p[2] + base * 32 * 32 + tid % 32;
    const int *q = (const int *)u.p[1] + (size_t)src * groups * 32;
    const half_t *sw = (const half_t *)u.p[3] + base * 128 + col;
    const float *sx = (const float *)u.p[4] + (size_t)src * groups;
    float accum[4] = {};
    for (int g = 0; g < groups; ++g) {
      int dot[4] = {};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int i = g * 32 + j * 8 + sub;
        WeightWords v = w[i * 32];
        int x = q[i];
#pragma unroll
        for (int c = 0; c < 4; ++c)
          dot[c] = dot4(x, v[c], dot[c]);
      }
#pragma unroll
      for (int c = 0; c < 4; ++c)
        accum[c] =
            fmaf(dot[c], __half2float(sw[g * 128 + c]) * sx[g], accum[c]);
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      accum[c] += __shfl_down(accum[c], 32);
      if (!(sub % 2))
        partial[(tid / 64) * 128 + col + c] = accum[c];
    }
    __syncthreads();
    if (tid < 128)
      ((float *)u.p[0])[(size_t)slot * u.n + tile * 128 + tid] =
          (partial[tid] + partial[128 + tid]) +
          (partial[256 + tid] + partial[384 + tid]);
    __syncthreads();
  }
}
// Score the eight verification positions together. Four waves partition K
// and share one panel of weights across all positions. The activation tile
// already uses the M16 layout consumed by the larger prefill path.
__device__ __noinline__ void verify_dense(const Inst &u, int tokens,
                                          ExpertTile &sm) {
  constexpr int N = 32, B = 8;
  const int tid = threadIdx.x, col = tid % N, sub = tid / N, gs = u.k / 128;
  const int *a = (const int *)u.p[9];
  float *partial = (float *)sm.a;
  for (int slice = blockIdx.x; slice < u.n / N; slice += gridDim.x) {
    int tile = slice / 4, channel = (slice % 4) * N + col;
    const int *w = (const int *)u.p[2] + (size_t)tile * gs * 4096 + channel;
    const half_t *scale = (const half_t *)u.p[3] + tile * gs * 128 + channel;
    float acc[B] = {};
    for (int g = 0; g < gs; ++g) {
      int dot[B] = {};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int p = j * 8 + sub;
        int v = w[(g * 32 + p) * 128];
        const WeightWords *x = (const WeightWords *)(a + (g * 33 + p) * 16);
#pragma unroll
        for (int t = 0; t < B; ++t)
          dot[t] = __builtin_amdgcn_sdot4(x[t / 4][t % 4], v, dot[t], false);
      }
#pragma unroll
      for (int t = 0; t < B; ++t)
        acc[t] = fmaf((float)dot[t],
                      __half2float(scale[g * 128]) *
                          ((const float *)a)[(g * 33 + 32) * 16 + t],
                      acc[t]);
    }
#pragma unroll
    for (int t = 0; t < B; ++t) {
      float v = acc[t] + __shfl_down(acc[t], 32);
      if (!(sub % 2))
        partial[(t * 4 + sub / 2) * N + col] = v;
    }
    __syncthreads();
    if (sub < tokens) {
      const float *z = partial + sub * 4 * N + col;
      ((float *)u.p[0])[sub * u.n + slice * N + col] =
          (z[0] + z[N]) + (z[2 * N] + z[3 * N]);
    }
    __syncthreads();
  }
}

#ifdef INKLING_CODED_W13
struct CodedGate {
  const uint2 *selectors;
  const uint32_t *ids;
  const uint2 *books;
};
#endif

#ifdef INKLING_CODED_W13
// Each four-bit selector recovers an exact W8 value from its 16-value
// source group's dictionary. Store selectors in native K-stripe order,
// letting groups of four stripes share a four-byte set of table IDs.
__device__ __forceinline__ int unpack_gate_word(uint32_t codes, uint2 book) {
  uint32_t sign = (codes >> 3) & 0x01010101u;
  uint32_t mag = __builtin_amdgcn_perm(book.y, book.x, codes & 0x07070707u);
  return (mag ^ (sign * 255u)) + sign;
}
// Each source dictionary is shared by every row of a routed tile.
// The second A panel is free: short inputs and their partial sums use
// the first A panel (one or two rows) or the B panels (three or four).
__device__ __forceinline__ uint2 *short_expert_books(ExpertTile &sm) {
  static_assert(sizeof(sm.a[1]) >= 256 * sizeof(uint2));
  return (uint2 *)&sm.a[1][0][0];
}

__device__ __forceinline__ void stage_expert_books(const void *matrix, ExpertTile &sm) {
  short_expert_books(sm)[threadIdx.x] = ((const CodedGate *)matrix)->books[threadIdx.x];
  __syncthreads();
}

__device__ __forceinline__ void short_expert_weights(const CodedGate &m, const uint2 *books,
    size_t group, int stripe, int col, WeightWords (&weights)[4]) {
  const auto *src = (const uint4 *)(m.selectors + (group * 8 + stripe) * 128 + col);
  const uint4 a = src[0], b = src[1];
  const uint4 ids = *(const uint4 *)(m.ids + (group * 2 + stripe / 4) * 128 + col);
  uint2 w[4] = {{a.x,a.y}, {a.z,a.w}, {b.x,b.y}, {b.z,b.w}};
  uint32_t keys[4] = {ids.x,ids.y,ids.z,ids.w};
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    uint32_t k = keys[c];
    weights[0][c] = unpack_gate_word(w[c].x, books[k & 255]);
    weights[1][c] = unpack_gate_word(w[c].x >> 4, books[(k >> 8) & 255]);
    weights[2][c] = unpack_gate_word(w[c].y, books[(k >> 16) & 255]);
    weights[3][c] = unpack_gate_word(w[c].y >> 4, books[k >> 24]);
  }
}
#endif

template <int Rows, bool Direct = false, bool Coded = false, bool ChannelScale = false>
__device__ __forceinline__ void
verify_expert_tile(const Inst &u, ExpertTile &sm, size_t base, int tile,
                   const int *slot, const void *matrix, bool second_bank = false) {
  const int tid = threadIdx.x, sub = tid / 32, col = 4 * (tid % 32),
            groups = u.k / 128;
  auto desc = weight_buffer((const int *)matrix + base * 32 * 128,
                            groups * 32 * 128 * sizeof(int));
  const half_t *sw = (const half_t *)u.p[3] + base * 128 + col;
  int *activations = Rows <= 2 ? (int *)sm.a : (int *)sm.b;
  float *sx = (float *)(activations + Rows * groups * 32);
  // Direct dense verification reads its activations from global memory.
  // Alternate the writeback banks so waves can issue the next panel while
  // their neighbors finish reading this panel's four wave sums.
  constexpr bool overlap = Direct && !Coded;
  float *partial = overlap ? (float *)(second_bank ? &sm.b[0][0][0] : &sm.a[0][0][0])
                           : (float *)activations;
  const WeightWords *input_words[Rows];
  const float *input_scales[Rows];
#pragma unroll
  for (int j = 0; j < Rows; ++j) {
    int src = u.mode == 3 ? slot[j] : slot[j] / 8;
    const int *input = (const int *)u.p[1] + (size_t)src * groups * 32;
    const float *scale = (const float *)u.p[4] + src * groups;
    if constexpr (Direct) {
      input_words[j] = (const WeightWords *)input + sub;
      input_scales[j] = scale;
    } else {
      for (int i = tid; i < groups * 32; i += 256) {
        int pack = i % 32;
        activations[j * groups * 32 + (i & ~31) + (pack % 8) * 4 + pack / 8] =
            input[i];
      }
      if (tid < groups)
        sx[j * groups + tid] = scale[tid];
    }
  }
  if constexpr (!Direct)
    __syncthreads();
  // The dense channel-scale pack repeats the first FP16 scale at each
  // K group. Keep the multiply and FMA inside the original group loop.
  static_assert(!ChannelScale || (Direct && !Coded));
  float channel_scale[4];
  if constexpr (ChannelScale) {
#pragma unroll
    for (int c = 0; c < 4; ++c)
      channel_scale[c] = __half2float(sw[c]);
  }
  float acc[Rows][4] = {};
  for (int g = 0; g < groups; ++g) {
    WeightWords weights[4], q[Rows];
#ifdef INKLING_CODED_W13
    if constexpr (Coded) {
      short_expert_weights(*(const CodedGate *)matrix, short_expert_books(sm), base + g, sub, col, weights);
    } else
#endif
    {
      int offset = ((g * 32 + sub) * 128 + col) * 4;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        weights[i] = raw_load4(desc, offset + i * 4096, 0, 0);
    }
#pragma unroll
    for (int j = 0; j < Rows; ++j)
      q[j] = Direct ? input_words[j][g * 8] : *(const WeightWords *)(activations + (j * groups + g) * 32 +
                                    sub * 4);
    int dots[Rows][4] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < Rows; ++j)
#pragma unroll
        for (int c = 0; c < 4; ++c)
          dots[j][c] =
              __builtin_amdgcn_sdot4(q[j][i], weights[i][c], dots[j][c], false);
#pragma unroll
    for (int j = 0; j < Rows; ++j) {
      float act_scale = Direct ? input_scales[j][g] : sx[j * groups + g];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        float weight_scale = ChannelScale ? channel_scale[c] : __half2float(sw[g * 128 + c]);
        acc[j][c] = fmaf(dots[j][c], weight_scale * act_scale, acc[j][c]);
      }
    }
  }
  if constexpr (ChannelScale) {
    // All eight K stripes write their four channels in one aligned LDS
    // transaction. The output lanes reduce in the same FP32 pair order.
    static_assert(sizeof(sm.a) >= Rows * 8 * 128 * sizeof(float));
    static_assert(sizeof(sm.b) >= Rows * 8 * 128 * sizeof(float));
#pragma unroll
    for (int j = 0; j < Rows; ++j) {
      auto *panel = (float4 *)(partial + (j * 8 + sub) * 128);
      panel[tid % 32] = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
    }
    __syncthreads();
    int rn = tid % 128;
#pragma unroll
    for (int j = tid / 128; j < Rows; j += 2) {
      const float *v = partial + j * 1024 + rn;
      const float lo = (v[0] + v[128]) + (v[256] + v[384]);
      const float hi = (v[512] + v[640]) + (v[768] + v[896]);
      ((float *)u.p[0])[(size_t)slot[j] * u.n + tile * 128 + rn] = lo + hi;
    }
    return;
  }
  if constexpr (!Direct)
    __syncthreads(); // The partial sums reuse the staged input storage.
#pragma unroll
  for (int j = 0; j < Rows; ++j)
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      float v = acc[j][c] + __shfl_down(acc[j][c], 32);
      if (!(sub % 2))
        partial[(j * 4 + tid / 64) * 128 + col + c] = v;
    }
  __syncthreads();
  const int rn = tid % 128;
#pragma unroll
  for (int j = tid / 128; j < Rows; j += 2) {
    const float *v = partial + j * 512 + rn;
    ((float *)u.p[0])[(size_t)slot[j] * u.n + tile * 128 + rn] =
        (v[0] + v[128]) + (v[256] + v[384]);
  }
  if constexpr (!overlap) __syncthreads();
}

__device__ __forceinline__ int verify_rows_per_tile(int tokens) {
  return tokens >= 2 && tokens < 16 ? 4 : 2;
}

// One wave groups at most 64 top-eight assignments. Its lanes produce the
// slot order for each expert and the starts of that expert's verification tiles.
__device__ __forceinline__ void write_verify_tiles(int e, int lane, int tokens,
                                                   bool live, int *table,
                                                   int *tiles) {
  uint64_t peers = __ballot(live);
#pragma unroll
  for (int bit = 0; bit < 7; ++bit) {
    bool set = (e >> bit) & 1;
    uint64_t mask = __ballot(set);
    peers &= set ? mask : ~mask;
  }
  uint64_t lower = (1ull << lane) - 1;
  int rank = __popcll(peers & lower), stride = verify_rows_per_tile(tokens);
  int count = __popcll(peers);
  // The two descriptors of a five-to-eight-row expert split its panels
  // evenly across both row groups. Rank their average row count with the
  // single-descriptor experts and keep both descriptors adjacent.
  int cost = (count > stride ? (count + 1) / 2 : count) - 1;
  uint64_t leaders = __ballot(live && !rank);
  uint64_t extra = __ballot(live && !rank && count > stride);
  uint64_t high = __ballot(cost & 2), odd = __ballot(cost & 1);
  uint64_t same_high = cost & 2 ? high : ~high;
  uint64_t before = (cost & 2 ? 0 : high) | (cost & 1 ? 0 : same_high & odd);
  uint64_t same = same_high & (cost & 1 ? odd : ~odd);
  if (live) {
    int *dst = table + e * (tokens + 1);
    dst[rank + 1] = lane;
    if (!rank) {
      dst[0] = count;
      uint64_t prior = leaders & (before | (same & lower));
      int index = 1 + __popcll(prior) + __popcll(prior & extra);
      tiles[index] = e << 16;
      if (count > stride)
        tiles[index + 1] = (e << 16) | 1;
    }
  }
  if (!lane)
    tiles[0] = __popcll(leaders) + __popcll(extra);
}

// A short verification needs at most 64 assignments. Seven wave ballots
// identify the lanes sharing each expert. Emit its rows and work list in
// one phase, including explicit zero counts for unused experts.
__device__ __noinline__ void eight_row_tiles(const int *ids, int *table,
                                          int *tiles) {
  constexpr int tokens = 8;
  if (blockIdx.x != 0)
    return;
  int lane = threadIdx.x;
  if (lane < 128)
    table[lane * (tokens + 1)] = 0;
  __syncthreads();
  if (lane >= 64)
    return;
  write_verify_tiles(ids[lane], lane, tokens, true, table, tiles);
}

// Mirror alternate rounds over the resident CUs. When a row-class boundary
// falls inside a round, consecutive boundaries load opposite ends of the grid.
__device__ __forceinline__ int expert_panel_job(int index, int total, bool reverse) {
  if (!reverse)
    return index;
  int start = index - blockIdx.x;
  return start + min(int(gridDim.x), total - start) - 1 - blockIdx.x;
}

// Up to four positions routed to the same expert share a weight panel.
template <bool Direct = false, bool Coded = false, bool ChannelScale = false>
__device__ __noinline__ void verify_routed_rows(const Inst &u, int tokens,
                                         ExpertTile &sm, const void *matrix) {
#ifdef INKLING_CODED_W13
  if constexpr (Coded) stage_expert_books(matrix, sm);
#endif
  const int nt = u.n / 128;
  const int *list = (const int *)u.p[6];
  const int tiles = list[0];
  int jobs = tiles * nt;
  bool reverse = false;
  for (int index = blockIdx.x; index < jobs; index += gridDim.x, reverse = !reverse) {
    int task = expert_panel_job(index, jobs, reverse);
    int item = list[1 + task / nt], expert = item >> 16, tile = task % nt;
    int first = 4 * (item & 65535);
    const int *r = expert_routes((const int *)u.p[8], tokens, expert);
    if ((item & 1) || first + 4 < r[0]) {
      // Both CTAs read the same channel panel at the same time, each using
      // a separate four-row register tile. The logical output is unchanged.
      int panel_task = (item & 1) * nt + tile;
      first = (first & ~7) + 4 * (panel_task & 1);
      tile = panel_task / 2;
    }
    int count = min(4, r[0] - first);
    int slot[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      slot[i] = r[first + 1 + min(i, count - 1)];
    size_t base = ((size_t)expert * nt + tile) * (u.k / 128);
    switch (count) {
    case 4:
      verify_expert_tile<4, Direct, Coded, ChannelScale>(u, sm, base, tile, slot, matrix, reverse);
      break;
    case 3:
      verify_expert_tile<3, Direct, Coded, ChannelScale>(u, sm, base, tile, slot, matrix, reverse);
      break;
    case 2:
      verify_expert_tile<2, Direct, Coded, ChannelScale>(u, sm, base, tile, slot, matrix, reverse);
      break;
    default:
      verify_expert_tile<1, Direct, Coded, ChannelScale>(u, sm, base, tile, slot, matrix, reverse);
      break;
    }
  }
  if constexpr (Direct && !Coded) __syncthreads();
}

template <bool Coded = false>
__device__ __noinline__ void verify_gemv(const Inst &u, int tokens,
                                         ExpertTile &sm) {
#ifdef INKLING_CODED_W13
  if constexpr (Coded) stage_expert_books(u.p[2], sm);
#endif
  const int nt = u.n / 128;
  const int *list = (const int *)u.p[6];
  const int tiles = tokens == 1 ? 8 : list[0];
  for (int task = blockIdx.x; task < tiles * nt; task += gridDim.x) {
    if (tokens == 1) {
      int slot[2] = {task / nt, task / nt};
      int expert = ((const int *)u.p[5])[slot[0]], tile = task % nt;
      size_t base = ((size_t)expert * nt + tile) * (u.k / 128);
      verify_expert_tile<1, false, Coded>(u, sm, base, tile, slot, u.p[2]);
      continue;
    }
    int item = list[1 + task / nt], expert = item >> 16,
        first = 2 * (item & 65535), tile = task % nt;
    const int *r = expert_routes((const int *)u.p[8], tokens, expert);
    int count = min(2, r[0] - first),
        slot[2] = {r[first + 1], r[first + count]};
    size_t base = ((size_t)expert * nt + tile) * (u.k / 128);
    if (count == 2)
      verify_expert_tile<2, false, Coded>(u, sm, base, tile, slot, u.p[2]);
    else
      verify_expert_tile<1, false, Coded>(u, sm, base, tile, slot, u.p[2]);
  }
}

// On gfx906 the 12-bit instruction offset advances both the source and
// the LDS destination. Four 1 KiB transfers can share M0 and the VGPR offset.
template <int Words>
__device__ __forceinline__ void fetch_contiguous(BufferDescriptor desc, int byte_offset,
                                                 void *dst) {
  constexpr int words_per_page = 1024;
  const unsigned tid = threadIdx.x;
  const unsigned wave_base = __builtin_amdgcn_readfirstlane(
      (uint32_t)(uintptr_t)dst + (tid / 64) * 256);
#pragma unroll
  for (int page = 0; page < Words; page += words_per_page) {
    LDSPointer local = (LDSPointer)(uintptr_t)(wave_base + page * 4);
    int source = byte_offset + (page + tid) * 4;
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      int start = page + pass * 256;
      if (start + 256 <= Words || start + tid < Words)
        raw_to_lds(desc, local, 4, source, 0, pass * 1024, 0);
    }
  }
}
template <int TILE, int HALF>
__device__ __forceinline__ void fetch_half(BufferDescriptor desc, int src,
                                           int *dst) {
  fetch_contiguous<16 * TILE>(desc, src * 4, dst);
}
__device__ __forceinline__ void wait_global_to_lds() {
  asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

template <int M, int HALF, int Pitch>
__device__ __forceinline__ void
expert_product(ExpertPanels &sm, int (&acc)[M / 16][8], int mr, int nc) {
  constexpr int RM = M / 16;
  const int *araw = (const int *)&sm.a[HALF][0][0];
  WeightWords a4 = {}, lo = *(const WeightWords *)&sm.b[HALF][0][nc],
              hi = *(const WeightWords *)&sm.b[HALF][0][64 + nc];
  if constexpr (M == 64)
    a4 = *(const WeightWords *)(araw + mr);
  else if constexpr (M == 48) {
    a4[0] = araw[mr];
    a4[1] = araw[mr + 1];
    a4[2] = araw[mr + 2];
  } else if constexpr (M == 32) {
    a4[0] = araw[mr];
    a4[1] = araw[mr + 1];
  } else
    a4[0] = araw[mr];
#pragma unroll 4
  for (int p = 0; p < 32; ++p) {
    int next = min(p + 1, 31);
    WeightWords an = {}, ln = *(const WeightWords *)&sm.b[HALF][next][nc],
                hn = *(const WeightWords *)&sm.b[HALF][next][64 + nc];
    if constexpr (M == 64)
      an = *(const WeightWords *)(araw + next * Pitch + mr);
    else if constexpr (M == 48) {
      const int *next_row = araw + next * Pitch + mr;
      an[0] = next_row[0];
      an[1] = next_row[1];
      an[2] = next_row[2];
    } else if constexpr (M == 32) {
      an[0] = araw[next * Pitch + mr];
      an[1] = araw[next * Pitch + mr + 1];
    } else
      an[0] = araw[next * Pitch + mr];
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        acc[i][j] = __builtin_amdgcn_sdot4(a4[i], lo[j], acc[i][j], false);
        acc[i][4 + j] =
            __builtin_amdgcn_sdot4(a4[i], hi[j], acc[i][4 + j], false);
      }
    __builtin_amdgcn_sched_barrier(0);
    a4 = an;
    lo = ln;
    hi = hn;
  }
}

template <int Slot, int Pitch>
__device__ __forceinline__ void fetch_expert_group(
    BufferDescriptor ad, BufferDescriptor bd, int group, ExpertPanels &sm) {
  fetch_half<2 * Pitch, Slot>(ad, group * 33 * Pitch, &sm.a[Slot][0][0]);
  fetch_half<256, Slot>(bd, group * 32 * 128, &sm.b[Slot][0][0]);
}

// During a dense or W2 prefill tile every lane uses one immutable command.
// Device calls otherwise lose this fact and fetch its matrix pointers separately.
template <bool Uniform>
__device__ __forceinline__ void *matrix_pointer(const Inst &u, int slot) {
  if constexpr (Uniform) {
    uintptr_t base = (uintptr_t)&u.p[0];
    uint32_t lo = __builtin_amdgcn_readfirstlane((uint32_t)base);
    uint32_t hi = __builtin_amdgcn_readfirstlane((uint32_t)(base >> 32));
    using ConstantAddress = const uintptr_t __attribute__((address_space(4)));
    auto table = (ConstantAddress *)(((uintptr_t)hi << 32) | lo);
    return (void *)table[slot];
  } else {
    return u.p[slot];
  }
}

template <int Slot, int Rows, int Pitch, bool Uniform>
__device__ __forceinline__ void consume_group(
    const Inst &u, const int *av, size_t base, int group, int mr, int nc,
    ExpertPanels &sm, float (&out)[Rows / 16][8]) {
  int acc[Rows / 16][8] = {};
  expert_product<Rows, Slot, Pitch>(sm, acc, mr, nc);
  const half_t *sw = (const half_t *)matrix_pointer<Uniform>(u, 3) + (base + group) * 128 + nc;
#pragma unroll
  for (int i = 0; i < Rows / 16; ++i) {
    float sa = ((const float *)av)[(group * 33 + 32) * Pitch + mr + i];
#pragma unroll
    for (int j = 0; j < 8; ++j)
      out[i][j] = fmaf(acc[i][j], sa * __half2float(sw[(j / 4) * 64 + j % 4]),
                       out[i][j]);
  }
}

template <int Rows, int Pitch, bool Uniform = false>
__device__ __forceinline__ void
packed_product(const Inst &u, const int *av, size_t base, int gs, int mr,
               int nc, ExpertPanels &sm, float (&out)[Rows / 16][8]) {
  constexpr int N = 128;
  auto ad = weight_buffer(av, gs * 33 * Pitch * 4),
       bd = weight_buffer((const int *)matrix_pointer<Uniform>(u, 2) + base * 32 * N, gs * 32 * N * 4);
  fetch_expert_group<0, Pitch>(ad, bd, 0, sm);
  wait_global_to_lds();
#pragma unroll 1
  for (int g = 0; g < gs; g += 2) {
    if (g + 1 < gs)
      fetch_expert_group<1, Pitch>(ad, bd, g + 1, sm);
    consume_group<0, Rows, Pitch, Uniform>(u, av, base, g, mr, nc, sm, out);
    wait_global_to_lds();
    if (g + 1 < gs) {
      if (g + 2 < gs)
        fetch_expert_group<0, Pitch>(ad, bd, g + 2, sm);
      consume_group<1, Rows, Pitch, Uniform>(u, av, base, g + 1, mr, nc, sm, out);
      wait_global_to_lds();
    }
  }
}

template <int Rows, int Pitch>
__device__ __forceinline__ void packed_output(const Inst &u, ExpertTile &sm,
                                              const int *av, size_t base,
                                              int gs, int ch, int valid) {
  constexpr int RM = Rows / 16;
  const int mr = (threadIdx.x / 16) * RM, nc = (threadIdx.x % 16) * 4;
  float out[RM][8] = {};
  packed_product<Rows, Pitch, true>(u, av, base, gs, mr, nc, sm, out);
  for (int i = 0; i < RM; ++i)
    if (mr + i < valid) {
      float *dest =
          (float *)matrix_pointer<true>(u, 0) + (size_t)sm.slots[mr + i] * u.n + ch * 128 + nc;
      for (int j = 0; j < 8; ++j)
        dest[(j / 4) * 64 + j % 4] = out[i][j];
    }
}

template <int M>
__device__ __noinline__ void packed_gemm(const Inst &u, int tokens,
                                         ExpertTile &sm) {
  constexpr int N = 128;
  const int tid = threadIdx.x, nt = u.n / N, gs = u.k / 128;
  const int *list = (const int *)matrix_pointer<true>(u, 6);
  const bool routed = u.mode >= 2;
  int blocks = routed ? list[0] : (tokens + M - 1) / M;
  for (int task = blockIdx.x; task < blocks * nt; task += gridDim.x) {
    int tile = task / nt, ch = task % nt, item = routed ? list[1 + tile] : tile,
        e = item >> 16, row0 = (item & 65535) * M;
    const int *routes =
        routed ? expert_routes((const int *)matrix_pointer<true>(u, 8), tokens, e) : nullptr;
    int valid = routed ? routes[0] : tokens;
    if (tid < M)
      sm.slots[tid] = row0 + tid < valid
                          ? (routed ? routes[1 + row0 + tid] : row0 + tid)
                          : 0;
    const int *av = (const int *)matrix_pointer<true>(u, 9) + (size_t)tile * gs * 33 * M;
    size_t base = ((size_t)e * nt + ch) * gs;
    int live = valid - row0;
    if constexpr (M == 64) {
      if (live <= 16)
        packed_output<16, M>(u, sm, av, base, gs, ch, live);
      else if (live <= 32)
        packed_output<32, M>(u, sm, av, base, gs, ch, live);
      else if (live <= 48)
        packed_output<48, M>(u, sm, av, base, gs, ch, live);
      else
        packed_output<64, M>(u, sm, av, base, gs, ch, live);
    } else
      packed_output<M, M>(u, sm, av, base, gs, ch, live);
    __syncthreads();
  }
}

// A W13 tile has 128 interleaved gate/up channels. Two tiles form one
// complete g128 W2 activation group. Keep the FP32 values on chip until
// their common per-row scale is known and emit the next GEMM's input.
struct ExpertGateTile {
  union {
    ExpertPanels panels;
    struct {
      float second[64][64];
      int words[32][64];
    } output;
  };
  // Keep the first 64 activated channels while the panels are in flight
  // for the other 64. Their g128 scale depends on both halves.
  float first[64][64];
};
static_assert(sizeof(ExpertGateTile) == 65536);

template <int Rows>
__device__ __forceinline__ void gate_rows(const Inst &u, const Inst &quant,
                                          const int *av, size_t first, int gs,
                                          int task, const int *routes,
                                          int row0, ExpertGateTile &sm) {
  constexpr int M = 64;
  const int tid = threadIdx.x, mr = tid / 16 * (Rows / 16), nc = tid % 16 * 4;
  float weights[Rows / 16];
#pragma unroll
  for (int i = 0; i < Rows / 16; ++i) {
    int r = row0 + mr + i;
    int slot = r < routes[0] ? routes[1 + r] : 0;
    weights[i] = ((const float *)quant.p[6])[slot];
  }
#pragma unroll 1
  for (int half = 0; half < 2; ++half) {
    float out[Rows / 16][8] = {};
    packed_product<Rows, M>(u, av, first + half * gs, gs, mr, nc, sm.panels, out);
    float (*values)[64] = half ? sm.output.second : sm.first;
#pragma unroll
    for (int i = 0; i < Rows / 16; ++i) {
#pragma unroll
      for (int j = 0; j < 8; j += 2)
        values[mr + i][(j / 4) * 32 + nc / 2 + (j % 4) / 2] =
            expert_activation(out[i][j], out[i][j + 1], weights[i]);
    }
  }
  __syncthreads();
  int *words = &sm.output.words[0][0];
  int *dst = (int *)quant.p[3] + (size_t)task * 33 * M;
  int lane = tid % 32;
  for (int row = tid / 32; row < Rows; row += 8) {
    const float *values_row = lane < 16 ? sm.first[row] : sm.output.second[row];
    const float4 v = *(const float4 *)(values_row + 4 * (lane % 16));
    float mx =
        fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int d = 16; d; d /= 2)
      mx = fmaxf(mx, __shfl_xor(mx, d, 32));
    float scale = mx > 0.f ? mx / 127.f : 1.f;
    const float values[4] = {v.x, v.y, v.z, v.w};
    unsigned pack = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      pack |= (unsigned)(uint8_t)quantize_i8(values[j] / scale) << (j * 8);
    words[lane * Rows + row] = pack;
    if (!lane)
      ((float *)dst)[32 * M + row] = scale;
  }
  __syncthreads();
  for (int i = tid; i < 32 * Rows; i += 256)
    dst[(i / Rows) * M + i % Rows] = words[i];
  __syncthreads();
}

__device__ __noinline__ void expert_gate_packed(const Inst &u,
                                                const Inst &quant, int tokens,
                                                ExpertGateTile &sm) {
  constexpr int M = 64;
  const int tid = threadIdx.x;
  const int gs = u.k / 128, ng = u.n / 256, *list = (const int *)u.p[6];
  for (int task = blockIdx.x; task < list[0] * ng; task += gridDim.x) {
    const int m = task / ng, g = task % ng, item = list[1 + m];
    const int expert = item >> 16, row0 = (item & 65535) * M;
    const int *routes = expert_routes((const int *)u.p[8], tokens, expert);
    const int *av = (const int *)u.p[9] + (size_t)m * gs * 33 * M;
    size_t first = ((size_t)expert * ng + g) * 2 * gs;
    int rows = routes[0] - row0;
    if (rows <= 16)
      gate_rows<16>(u, quant, av, first, gs, task, routes, row0, sm);
    else if (rows <= 32)
      gate_rows<32>(u, quant, av, first, gs, task, routes, row0, sm);
    else if (rows <= 48)
      gate_rows<48>(u, quant, av, first, gs, task, routes, row0, sm);
    else
      gate_rows<64>(u, quant, av, first, gs, task, routes, row0, sm);
  }
}

// Small verification batches have too few output panels to occupy the GPU.
// Compute complete, exact int32 g128 dots on separate CUs, then apply the
// original scales in K order in a second phase of the same resident grid.
template <int Rows>
__device__ __noinline__ void verification_groups(const Inst &u, int tokens,
                                                 ExpertTile &sm) {
  constexpr int channels = Rows / 2, lanes = 128 / channels;
  const int tid = threadIdx.x, row = tid / lanes, c = (tid % lanes) * channels;
  const int groups = u.k / 128;
  const int *packed = (const int *)u.p[9];
  const int *weights = (const int *)u.p[2];
  const int tasks = u.n / 128 * groups;
  int *banks = (int *)sm.b, *input = (int *)sm.a;
  int slot = 0;
  if (blockIdx.x < tasks) {
    auto first = weight_buffer(weights + (size_t)blockIdx.x * 4096, 16384);
    fetch_half<256,0>(first, 0, banks);
  }
  for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
    int g = task % groups;
    if (tid < Rows * 32)
      input[tid] = packed[(g * 33 + tid / Rows) * 16 + tid % Rows];
    wait_global_to_lds();
    int *weight = banks + slot * 4096;
    slot ^= 1;
    if (task + gridDim.x < tasks) {
      auto next = weight_buffer(weights + (size_t)(task + gridDim.x) * 4096, 16384);
      fetch_half<256,0>(next, 0, banks + slot * 4096);
    }
    int acc[channels] = {};
#pragma unroll 4
    for (int p = 0; p < 32; ++p) {
      int x = input[p * Rows + row];
#pragma unroll
      for (int j = 0; j < channels; ++j)
        acc[j] =
            __builtin_amdgcn_sdot4(x, weight[p * 128 + c + j], acc[j], false);
    }
    if (row < tokens) {
      int *dst = (int *)u.p[7] + (task * tokens + row) * 128 + c;
#pragma unroll
      for (int j = 0; j < channels; ++j)
        dst[j] = acc[j];
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }
}

__device__ __noinline__ void merge_verification_groups(const Inst &u,
                                                       int tokens) {
  const int groups = u.k / 128;
  for (int j = blockIdx.x * 256 + threadIdx.x; j < tokens * u.n;
       j += gridDim.x * 256) {
    int row = j / u.n, col = j % u.n, tile = col / 128;
    const int *dots =
        (const int *)u.p[7] + (tile * groups * tokens + row) * 128 + col % 128;
    const half_t *sw = (const half_t *)u.p[3] + tile * groups * 128 + col % 128;
    const float *sx = (const float *)u.p[9] + 32 * 16 + row;
    float acc = 0.f;
    for (int g = 0; g < groups; ++g)
      acc = fmaf((float)dots[g * tokens * 128],
                 sx[g * 33 * 16] * __half2float(sw[g * 128]), acc);
    ((float *)u.p[0])[j] = acc;
  }
}
