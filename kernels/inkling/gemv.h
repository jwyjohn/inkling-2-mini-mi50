// One wave streams four output rows. Sixteen-byte loads let a Vega wave fetch
// 1 KiB per issue, and eight neighboring lanes share the same g128 scale.
using Packed16 = int __attribute__((ext_vector_type(4)));

template <int K> __device__ __noinline__ void small_batch_gemv(const Inst &u, int tokens) {
  constexpr int R = 4, segments = (K + 1023) / 1024;
  const int n = u.n, mode = u.mode, lanes = threadIdx.x % 64;
  const int wave = (blockIdx.x * blockDim.x + threadIdx.x) / 64,
            waves = gridDim.x * blockDim.x / 64;
  const int routes = mode >= 2 ? 8 : 1;
  const int tiles = (n + R - 1) / R;
  for (int task = wave; task < tokens * routes * tiles; task += waves) {
    const int slot = task / tiles, row = (task % tiles) * R;
    int inrow = mode == 3 ? slot : slot / routes;
    size_t base = row;
    if (mode >= 2)
      base += (size_t)((const int *)u.p[5])[slot] * n;
    const auto *x = (const Packed16 *)u.p[1] + (size_t)inrow * (K / 16);
    const auto *w = (const Packed16 *)u.p[2] + base * (K / 16);
    const auto *sx = (const float *)u.p[4] + (size_t)inrow * (K / 128);
    const auto *sw = (const half_t *)u.p[3] + base * (K / 128);
    Packed16 vx[segments], vw[R][segments];
    float scale[R][segments];
#pragma unroll
    for (int s = 0; s < segments; ++s) {
      const int off = 64 * s + lanes;
      bool active = off < K / 16;
      int safe = active ? off : 0;
      vx[s] = x[safe];
      float a = sx[safe / 8];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        int delta = min(r, n - row - 1);
        vw[r][s] = w[delta * (K / 16) + safe];
        scale[r][s] = active ? (a * __half2float(sw[delta * (K / 128) + safe / 8])) : 0.f;
      }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      float v = 0;
#pragma unroll
      for (int s = 0; s < segments; ++s) {
        int acc = 0;
#pragma unroll
        for (int c = 0; c < 4; ++c)
          acc = dot4(vx[s][c], vw[r][s][c], acc);
        v = fmaf(acc, scale[r][s], v);
      }
      v = sum(v);
      if (!lanes && row + r < n)
        ((float *)u.p[0])[(size_t)slot * n + row + r] = v;
    }
  }
}
