// Short verification batches use the same hidden width for Q, K, V, the
// relative-position projection and the attention gate. Their output panels
// share one work queue, including when Q/K/V consume different residuals.
namespace projection {
constexpr int groups = H / 128, rows = 8, tiles = 67;
constexpr int input_words = 3 * groups * 33 * rows;

__device__ __forceinline__ int matrix(int tile) {
  return tile < 24 ? 0 : tile < 32 ? 1 : tile < 40 ? 2 : tile < 43 ? 3 : 4;
}
__device__ __forceinline__ int first(int m) {
  return m == 0 ? 0 : m == 1 ? 24 : m == 2 ? 32 : m == 3 ? 40 : 43;
}
__device__ __forceinline__ int width(int m) {
  return m == 0 || m == 4 ? 3072 : m == 3 ? 384 : 1024;
}
__device__ __forceinline__ int input_id(int m, int map) {
  return m == 1 ? (map & 3) : m == 2 ? ((map >> 2) & 3) : 0;
}

__device__ __noinline__ void quantize(const Inst &u, int tokens) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x, lane = tid % 32;
  int *packed = (int *)u.p[8];
  for (int job = tid / 32; job < u.n * groups * tokens;
       job += gridDim.x * blockDim.x / 32) {
    int r = job % tokens, g = job / tokens % groups,
        src = job / (tokens * groups);
    float4 v = ((const float4 *)u.p[5 + src])[(r * groups + g) * 32 + lane];
    float mx =
        fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int d = 16; d; d /= 2)
      mx = fmaxf(mx, __shfl_xor(mx, d, 32));
    float scale = mx > 0.f ? mx / 127.f : 1.f;
    int *block = packed + ((src * groups + g) * 33) * rows;
    uint32_t word = pack_i8(v.x / scale, v.y / scale, v.z / scale, v.w / scale);
    block[lane * rows + r] = word;
    if (!lane)
      ((float *)block)[32 * rows + r] = scale;
  }
}

template <int R>
__device__ __noinline__ void products(const Inst &u, const Inst &weights,
                                      int tokens, ExpertTile &sm) {
  constexpr int wave_groups = 2;
  const int lane = threadIdx.x % 64, sub = lane / 32, c = lane % 32 * 4;
  const int wave = blockIdx.x * 4 + threadIdx.x / 64;
  const int *packed = (const int *)u.p[8];
  int *partial = (int *)u.p[8] + input_words;
  int *act = (int *)sm.a + (threadIdx.x / 64) * wave_groups * 32 * R;
  // Eighteen g128 groups per tile are divisible by two. Keep assigning
  // pairs across tile boundaries, with both halves of every wave active.
  for (int pair = wave; pair < tiles * (groups / wave_groups); pair += gridDim.x * 4) {
    int tile = pair / (groups / wave_groups), m = matrix(tile);
    int g0 = pair % (groups / wave_groups) * wave_groups, g = g0 + sub;
    int src = input_id(m, u.mode);
    const int *block = packed + (src * groups + g0) * 33 * rows;
    for (int i = lane; i < wave_groups * 32 * R; i += 64) {
      int sg = i / (32 * R), p = i / R % 32, r = i % R;
      act[i] = r < tokens ? block[(sg * 33 + p) * rows + r] : 0;
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    const int *w = (const int *)weights.p[2 * m] +
                   (((tile - first(m)) * groups + g) * 32 * 128) + c;
    WeightWords acc[R] = {};
#pragma unroll 4
    for (int p = 0; p < 32; ++p) {
      WeightWords b = *(const WeightWords *)(w + p * 128);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        int a = act[(sub * 32 + p) * R + r];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          acc[r][j] = __builtin_amdgcn_sdot4(a, b[j], acc[r][j], false);
      }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
      if (r < tokens)
        *(WeightWords *)(partial + (((tile * groups + g) * tokens + r) * 128 + c)) =
            acc[r];
  }
}

__device__ __noinline__ void finish(const Inst &u, const Inst &weights,
                                    int tokens) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int *packed = (const int *)u.p[8], *partial = packed + input_words;
  for (int i = tid; i < tiles * tokens * 128; i += gridDim.x * blockDim.x) {
    int tile = i / (tokens * 128), r = i / 128 % tokens, c = i % 128;
    int m = matrix(tile), t = tile - first(m), src = input_id(m, u.mode);
    const half_t *sw =
        (const half_t *)weights.p[2 * m + 1] + t * groups * 128 + c;
    const float *sx =
        (const float *)packed + (src * groups * 33 + 32) * rows + r;
    const int *d = partial + ((tile * groups * tokens + r) * 128 + c);
    float val = 0.f;
#pragma unroll 3
    for (int g = 0; g < groups; ++g)
      val = fmaf((float)d[g * tokens * 128],
                 sx[g * 33 * rows] * __half2float(sw[g * 128]), val);
    ((float *)u.p[m])[r * width(m) + t * 128 + c] = val;
  }
}
} // namespace projection
