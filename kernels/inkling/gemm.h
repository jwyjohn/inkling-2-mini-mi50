// Load one 128-column scale group into transposed LDS. A thread owns four
// neighboring output channels and up to four tokens. Global reads retain
// the checkpoint row order so both phases can use the same weight buffer.
using Words4 = int __attribute__((ext_vector_type(4)));
struct GemmTile {
  alignas(16) int a[32][68], b[32][68];
  float as[64], bs[64];
  int slots[64];
};

template <int M>
__device__ __noinline__ void prefill_gemm(const Inst &u, int tokens, GemmTile &tile) {
  constexpr int N = 64, RM = M / 16;
  int n = u.n, k = u.k, mode = u.mode;
  const int *list = (int *)u.p[6];
  int ng = mode >= 2 ? list[0] : (tokens + M - 1) / M;
  int nt = (n + N - 1) / N;
  int tid = threadIdx.x, mr = (tid / 16) * RM, nc = (tid % 16) * 4;
  for (int task = blockIdx.x; task < ng * nt; task += gridDim.x) {
    int tile_id = task / nt, base_n = (task % nt) * N;
    int e = 0, row0 = tile_id * M, valid = tokens;
    const int *routes = nullptr;
    if (mode >= 2) {
      int item = list[1 + tile_id];
      e = item >> 16;
      row0 = (item & 65535) * M;
      routes = expert_routes((const int *)u.p[8], tokens, e);
      valid = routes[0];
      ++routes;
    }
    if (tid < M) {
      int row = row0 + tid;
      tile.slots[tid] = row < valid ? (routes ? routes[row] : row) : 0;
    }
    __syncthreads();
    float acc[RM][4] = {};
    for (int g = 0; g < k / 128; ++g) {
      for (int i = tid; i < M * 8; i += 256) {
        int r = i / 8, segment = i % 8, slot = tile.slots[r];
        int src = mode == 2 ? slot / 8 : slot;
        const Words4 v = ((const Words4 *)u.p[1])[(size_t)src * (k / 16) + g * 8 + segment];
#pragma unroll
        for (int d = 0; d < 4; ++d)
          tile.a[segment * 4 + d][r] = v[d];
        if (!segment)
          tile.as[r] = ((float *)u.p[4])[(size_t)src * (k / 128) + g];
      }
      for (int i = tid; i < N * 8; i += 256) {
        int r = i / 8, segment = i % 8, dest = base_n + r;
        size_t wr = (size_t)e * n + min(dest, n - 1);
        const Words4 v = ((const Words4 *)u.p[2])[wr * (k / 16) + g * 8 + segment];
#pragma unroll
        for (int d = 0; d < 4; ++d)
          tile.b[segment * 4 + d][r] = v[d];
        if (!segment)
          tile.bs[r] = __half2float(((half_t *)u.p[3])[wr * (k / 128) + g]);
      }
      __syncthreads();
      int dots[RM][4] = {};
#pragma unroll
      for (int p = 0; p < 32; ++p) {
        Words4 b = *(const Words4 *)&tile.b[p][nc];
#pragma unroll
        for (int i = 0; i < RM; ++i) {
          int a = tile.a[p][mr + i];
#pragma unroll
          for (int j = 0; j < 4; ++j)
            dots[i][j] = dot4(a, b[j], dots[i][j]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
#pragma unroll
      for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
          acc[i][j] = fmaf(dots[i][j], tile.as[mr + i] * tile.bs[nc + j], acc[i][j]);
      __syncthreads();
    }
    for (int i = 0; i < RM; ++i) {
      if (row0 + mr + i >= valid)
        continue;
      size_t off = (size_t)tile.slots[mr + i] * n + base_n + nc;
      for (int j = 0; j < 4; ++j)
        if (base_n + nc + j < n)
          ((float *)u.p[0])[off + j] = acc[i][j];
    }
    __syncthreads();
  }
}

using HalfWeights4 = _Float16 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ float4 load_control_weight(const void *p,
                                                      int offset) {
  HalfWeights4 w = ((const HalfWeights4 *)p)[offset];
  return make_float4((float)w.x * (1.f / 8192.f), (float)w.y * (1.f / 8192.f),
                     (float)w.z * (1.f / 8192.f), (float)w.w * (1.f / 8192.f));
}
// Small prefill batches share projection rows and accumulate in FP32.
template <bool Half = false>
__device__ __noinline__ void dense_prefill(const Inst &u, int tokens,
                                           GemmTile &tile) {
  const int n = u.n, k = u.k, nt = (n + 31) / 32, tid = threadIdx.x;
  const int mr = 2 * (tid / 16), nc = 2 * (tid % 16);
  for (int task = blockIdx.x; task < ((tokens + 31) / 32) * nt;
       task += gridDim.x) {
    int row0 = 32 * (task / nt), col0 = 32 * (task % nt);
    float acc[2][2] = {};
    for (int g = 0; g < k; g += 32) {
      int row = tid / 8, segment = tid % 8;
      const float4 va =
          *(const float4 *)((float *)u.p[1] +
                            (size_t)min(row0 + row, tokens - 1) * k + g +
                            4 * segment);
      int offset = ((size_t)min(col0 + row, n - 1) * k + g) / 4 + segment;
      const float4 vb = Half ? load_control_weight(u.p[2], offset)
                             : ((const float4 *)u.p[2])[offset];
      const float aw[4] = {va.x, va.y, va.z, va.w},
                  bw[4] = {vb.x, vb.y, vb.z, vb.w};
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        tile.a[4 * segment + d][row] = __float_as_int(aw[d]);
        tile.b[4 * segment + d][row] = __float_as_int(bw[d]);
      }
      __syncthreads();
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        float a0 = __int_as_float(tile.a[j][mr]), a1 = __int_as_float(tile.a[j][mr + 1]);
        float b0 = __int_as_float(tile.b[j][nc]), b1 = __int_as_float(tile.b[j][nc + 1]);
        acc[0][0] = fmaf(a0, b0, acc[0][0]);
        acc[1][0] = fmaf(a1, b0, acc[1][0]);
        acc[0][1] = fmaf(a0, b1, acc[0][1]);
        acc[1][1] = fmaf(a1, b1, acc[1][1]);
      }
      __syncthreads();
    }
    for (int r = 0; r < 2; ++r)
      for (int c = 0; c < 2; ++c)
        if (row0 + mr + r < tokens && col0 + nc + c < n)
          ((float *)u.p[0])[(size_t)(row0 + mr + r) * n + col0 + nc + c] = acc[r][c];
  }
}

// Controller projections remain FP32. A wave reuses each 32-wide slice
// across 64 output channels; one lane computes four adjacent channels.
template <int M>
__device__ __noinline__ void controller_gemm(const Inst &u, int tokens,
                                             GemmTile &sm) {
  constexpr int RM = M / 16;
  const int tid = threadIdx.x, sub = tid % 8, nc = 4 * (tid % 16),
            mr = RM * (tid / 16), nt = u.n / 64;
  for (int task = blockIdx.x; task < ((tokens + M - 1) / M) * nt;
       task += gridDim.x) {
    const int r0 = task / nt * M, c0 = task % nt * 64;
    float acc[RM][4] = {};
    for (int base = 0; base < u.k; base += 32) {
#pragma unroll
      for (int r = tid / 8; r < M; r += 32) {
        Words4 v = *(const Words4 *)((const float *)u.p[1] +
                                     (size_t)min(r0 + r, tokens - 1) * u.k +
                                     base + 4 * sub);
#pragma unroll
        for (int s = 0; s < 4; ++s)
          sm.a[4 * sub + s][r] = v[s];
      }
#pragma unroll
      for (int r = tid / 8; r < 64; r += 32) {
        Words4 v = *(const Words4 *)((const float *)u.p[2] +
                                     (size_t)(c0 + r) * u.k + base + 4 * sub);
#pragma unroll
        for (int s = 0; s < 4; ++s)
          sm.b[4 * sub + s][r] = v[s];
      }
      __syncthreads();
#pragma unroll 4
      for (int j = 0; j < 32; ++j) {
        Words4 v = *(const Words4 *)&sm.b[j][nc];
#pragma unroll
        for (int r = 0; r < RM; ++r) {
          float a = __int_as_float(sm.a[j][mr + r]);
#pragma unroll
          for (int c = 0; c < 4; ++c)
            acc[r][c] = fmaf(a, __int_as_float(v[c]), acc[r][c]);
        }
      }
      __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < RM; ++r) {
      if (r0 + mr + r < tokens)
        *(float4 *)((float *)u.p[0] + (size_t)(r0 + mr + r) * u.n + c0 + nc) =
            make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
    }
  }
}
