// A normalized FP32 input is represented by a native FP16 value and its
// scaled remainder. The two dot products share the same weight load.
namespace control_product {
using Pair = _Float16 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ Pair to_pair(uint32_t bits) {
  return __builtin_bit_cast(Pair, bits);
}
constexpr int M = 32, N = 64, span = 256, depth = span / 4;
template <int Depth> struct Storage {
  alignas(16) uint32_t hi[2][Depth][M], lo[2][Depth][M], wt[2][Depth][N];
};
using Tile = Storage<depth>;
template <int Depth>
__device__ __noinline__ void pack(const Inst &u, int tokens,
                                  Storage<Depth> &sm) {
  const int tid = threadIdx.x, ttiles = (tokens + M - 1) / M;
  int *a = (int *)u.p[1], *b = (int *)u.p[6];
  // Consecutive lanes load float pairs from the source before transposing.
  // Workgroups stage one 32x32 source panel per job.
  auto sh = (uint32_t *)sm.hi;
  int chunks = u.k / 32, count_a = ttiles * chunks;
  int count = u.op == CachedControlDown ? count_a : count_a + u.n / 32 * chunks;
  for (int work = blockIdx.x; work < count; work += gridDim.x) {
    bool input = work < count_a;
    int index = input ? work : work - count_a, tile = index / chunks,
        kb = index % chunks;
    int half_index = kb / (H / 32);
    const float2 *src = (const float2 *)(input ? u.p[3 + half_index] : u.p[2]);
    for (int i = tid; i < 32 * 16; i += 256) {
      int r = tile * 32 + i / 16, pair = kb * 16 + i % 16;
      int src_row = input ? min(r, tokens - 1) : r;
      float2 v = input ? src[src_row * (H / 2) + pair - half_index * (H / 2)]
                       : src[r * (u.k / 2) + pair];
      if (input) {
        float scale = ((const float *)u.p[5])[2 * src_row + half_index];
        v.x = __fmul_rn(v.x, scale);
        v.y = __fmul_rn(v.y, scale);
      }
      Pair h = {(_Float16)(v.x * (input ? 1.f : 8192.f)),
                (_Float16)(v.y * (input ? 1.f : 8192.f))};
      sh[(i % 16) * 32 + i / 16] = __builtin_bit_cast(uint32_t, h);
      if (input) {
        Pair l = {(_Float16)((v.x - (float)h.x) * 2048.f),
                  (_Float16)((v.y - (float)h.y) * 2048.f)};
        sh[512 + (i % 16) * 32 + i / 16] = __builtin_bit_cast(uint32_t, l);
      }
    }
    __syncthreads();
    for (int i = tid; i < 512; i += 256) {
      if (input) {
        int off = (tile * (u.k / 2) + kb * 16 + i / 32) * 32 + i % 32;
        a[off] = sh[i];
        a[ttiles * (u.k / 2) * 32 + off] = sh[512 + i];
      } else {
        int off = ((tile / 2 * (u.k / 2) + kb * 16 + i / 32) * 64 +
                   (tile % 2) * 32 + i % 32);
        b[off] = sh[i];
      }
    }
    __syncthreads();
  }
}
// Eight rows per CTA, with even and odd elements of each logical 64-lane
// RMS reduction in separate registers. Both FP16 parts are written in the
// controller's K-major layout while its input is still resident.
template <int Depth>
__device__ __noinline__ void normalize_pack(const Inst &u, int tokens,
                                            Storage<Depth> &sm, bool reuse_left, int first_row = 0) {
  constexpr int rows = 8, pairs_per_row = H / 64, stripe = 6;
  static_assert(pairs_per_row % stripe == 0);
  static_assert(sizeof(Storage<Depth>) >= 2 * stripe * 256 * sizeof(uint32_t));
  const int tid = threadIdx.x, lane = tid % 32, local_row = tid / 32;
  const int tiles = (tokens + M - 1) / M, words = tiles * M * (u.k / 2);
  uint32_t *dst = (uint32_t *)u.p[1], *shared = (uint32_t *)&sm;
  const int jobs = tiles * (M / rows) * (reuse_left ? 1 : 2);
  for (int job = blockIdx.x; job < jobs; job += gridDim.x) {
    const int index = reuse_left ? job * 2 + 1 : job;
    int half = index % 2, slice = index / 2 % (M / rows), tile = index / (2 * M / rows);
    int first = tile * M + slice * rows;
    int row = first_row + min(first + local_row, tokens - 1);
    auto *source = (const float2 *)u.p[3 + half] + row * (H / 2);
    float2 values[pairs_per_row];
    float even = 0.f, odd = 0.f;
#pragma unroll
    for (int j = 0; j < pairs_per_row; ++j) {
      float2 v = source[j * 32 + lane];
      values[j] = v;
      even = fmaf(v.x, v.x, even);
      odd = fmaf(v.y, v.y, odd);
    }
    float inv = pair_rms_inverse(even, odd);
    if (!lane && first + local_row < tokens)
      ((float *)u.p[5])[2 * row + half] = inv;

#pragma unroll
    for (int start = 0; start < pairs_per_row; start += stripe) {
#pragma unroll
      for (int j = 0; j < stripe; ++j) {
        float2 v = values[start + j];
        v.x = __fmul_rn(v.x, inv);
        v.y = __fmul_rn(v.y, inv);
        Pair h = {(_Float16)v.x, (_Float16)v.y};
        Pair l = {(_Float16)((v.x - (float)h.x) * 2048.f),
                  (_Float16)((v.y - (float)h.y) * 2048.f)};
        int off = (j * 32 + lane) * rows + local_row;
        shared[off] = __builtin_bit_cast(uint32_t, h);
        shared[stripe * 256 + off] = __builtin_bit_cast(uint32_t, l);
      }
      __syncthreads();
#pragma unroll
      for (int j = 0; j < stripe; ++j) {
        int pair = half * (H / 2) + (start + j) * 32 + tid / rows;
        int off = (tile * (u.k / 2) + pair) * M + slice * rows + tid % rows;
        dst[off] = shared[j * 256 + tid];
        dst[words + off] = shared[(stripe + j) * 256 + tid];
      }
      __syncthreads();
    }
  }
}

template <int Slot, int Depth>
__device__ __forceinline__ void fetch(BufferDescriptor ad, BufferDescriptor bd,
                                      int ap, int bp, int alo,
                                      Storage<Depth> &sm) {
  fetch_half<Depth * M / 16, Slot>(ad, ap, (int *)sm.hi[Slot]);
  fetch_half<Depth * M / 16, Slot>(ad, alo + ap, (int *)sm.lo[Slot]);
  fetch_half<Depth * N / 16, Slot>(bd, bp, (int *)sm.wt[Slot]);
}
template <int Slot, int Depth>
__device__ __forceinline__ void product(Storage<Depth> &sm, float (&hi)[2][4],
                                        float (&lo)[2][4]) {
  int mr = threadIdx.x / 16 * 2, nc = threadIdx.x % 16 * 4;
#pragma unroll 4
  for (int d = 0; d < Depth; ++d) {
    WeightWords w = *(const WeightWords *)&sm.wt[Slot][d][nc];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      Pair h = __builtin_bit_cast(Pair, sm.hi[Slot][d][mr + r]);
      Pair l = __builtin_bit_cast(Pair, sm.lo[Slot][d][mr + r]);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        Pair v = to_pair(w[j]);
        hi[r][j] = __builtin_amdgcn_fdot2(h, v, hi[r][j], false);
        lo[r][j] = __builtin_amdgcn_fdot2(l, v, lo[r][j], false);
      }
    }
  }
}
template <int Depth>
__device__ __noinline__ void multiply(const Inst &u, int tokens,
                                      Storage<Depth> &sm) {
  int stripes = u.k / span, ttiles = (tokens + M - 1) / M, nt = u.n / N,
      pairs = u.k / 2;
  int mr = threadIdx.x / 16 * 2, nc = threadIdx.x % 16 * 4,
      alo = ttiles * M * pairs;
  auto ad = weight_buffer(u.p[1], alo * 8),
       bd = weight_buffer(u.p[6], u.n * pairs * 4);
  for (int job = blockIdx.x; job < ttiles * nt * stripes; job += gridDim.x) {
    int stripe = job % stripes, t = job / stripes / nt, n = job / stripes % nt;
    int ap = (t * pairs + stripe * (span / 2)) * M,
        bp = (n * pairs + stripe * (span / 2)) * N;
    float hi[2][4] = {}, lo[2][4] = {};
    fetch<0>(ad, bd, ap, bp, alo, sm);
    wait_global_to_lds();
#pragma unroll
    for (int p = 0; p < span / 2; p += 2 * Depth) {
      fetch<1>(ad, bd, ap + (p + Depth) * M, bp + (p + Depth) * N, alo, sm);
      product<0>(sm, hi, lo);
      wait_global_to_lds();
      if (p + 2 * Depth < span / 2)
        fetch<0>(ad, bd, ap + (p + 2 * Depth) * M, bp + (p + 2 * Depth) * N,
                 alo, sm);
      product<1>(sm, hi, lo);
      if (p + 2 * Depth < span / 2)
        wait_global_to_lds();
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      if (t * M + mr + r < tokens) {
        Float4 val;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          val[j] = fmaf(lo[r][j], 1.f / 2048.f, hi[r][j]) * (1.f / 8192.f);
        *(Float4 *)((float *)u.p[8] + (stripe * tokens + t * M + mr + r) * u.n +
                    n * N + nc) = val;
      }
    }
  }
}
__device__ __noinline__ void merge(const Inst &u, int tokens, int first_row = 0) {
  int stride = tokens * u.n / 4;
  for (int i = (blockIdx.x * 256 + threadIdx.x); i < stride;
       i += gridDim.x * 256) {
    Float4 a = {};
    for (int g = 0; g < u.k / span; ++g)
      a += ((const Float4 *)u.p[8])[g * stride + i];
    ((Float4 *)u.p[0])[first_row * (u.n / 4) + i] = a;
  }
}
} // namespace control_product
