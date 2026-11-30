// A single-stream vocabulary projection has many output tiles and only
// 2-8 input rows. Hold every input group in LDS and stream the large matrix
// once. Finish each g128 dot exactly before applying its original scale.
namespace vocab {
struct Winner {
  float score;
  int id;
};

__device__ __forceinline__ Winner better(Winner a, Winner b) {
  // torch.argmax selects the first NaN, or the lowest index among equal maxima.
  if (isnan(a.score) != isnan(b.score))
    return isnan(a.score) ? a : b;
  if (a.score > b.score)
    return a;
  if (b.score > a.score)
    return b;
  return a.id < b.id ? a : b;
}

template <int Width = 64>
__device__ __forceinline__ Winner wave_best(Winner best) {
#pragma unroll
  for (int off = Width / 2; off; off /= 2)
    best = better(best, {__shfl_down(best.score, off, Width), __shfl_down(best.id, off, Width)});
  return best;
}

constexpr int N = 128, groups = H / 128, stripe = 8;
struct Tile {
  alignas(16) int a[groups][33][8];
  alignas(16) int dots[stripe][8][N];
  alignas(16) half_t scales[groups][N];
};

// Two waves per workgroup contribute one vocabulary maximum per row.
// Keep full logits for vLLM sampling modes that need to transform scores.
__device__ __forceinline__ void verify_score(float value, int col, float *row,
                                             Winner &best) {
  float score = 30.f * tanhf(value / 30.f);
  if (row) row[col] = score;
  best = better(best, {score, col});
}

__device__ __forceinline__ void publish_max(Winner *partial, int rows, int row,
                                            Winner best) {
  best = wave_best(best);
  if (!(threadIdx.x % 64))
    partial[(blockIdx.x * 2 + threadIdx.x / 64 % 2) * rows + row] = best;
}

// A decode wave reuses the 18 input groups over all of its output tiles.
// Each group has eight independent K stripes, matching the FP32 accumulation
// and final reduction order of the generic single-token GEMV.
struct DecodeTile {
  alignas(16) int words[groups][8][4];
  float scales[groups], partial[4][128];
};

// Each half-wave quantizes 128 adjacent FP32 channels. The original g128
// maximum and nearest-even packing feed the same eight K stripes as the GEMV.
__device__ __forceinline__ void pack_hidden(const float *hidden, float *result,
                                            DecodeTile &sm) {
  int lane = threadIdx.x % 32;
  for (int g = threadIdx.x / 32; g < groups; g += 8) {
    int i = 32 * g + lane;
    float4 v = ((const float4 *)hidden)[i];
    float peak = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int d = 16; d; d /= 2)
      peak = fmaxf(peak, __shfl_xor(peak, d, 32));
    float scale = peak > 0.f ? peak / 127.f : 1.f;
    sm.words[g][lane % 8][lane / 8] = pack_scaled_row(v, scale);
    if (!lane)
      sm.scales[g] = scale;
    if (blockIdx.x == g)
      ((float4 *)result)[i] = v;
  }
}

template <bool FromHidden = false, bool SelectOutput = false>
__device__ __noinline__ void decode(const Inst &u, const Inst &head,
                                    DecodeTile &sm, float *result,
                                    Winner *partial, const float *hidden = nullptr) {
  const int tid = threadIdx.x, wave = tid / 64, stripe = tid / 32;
  const int col = tid % 32 * 4;
  if constexpr (FromHidden) {
    pack_hidden(hidden, result, sm);
  } else {
    for (int i = tid; i < groups * 32; i += 256)
      sm.words[i / 32][i % 8][i % 32 / 8] = ((const int *)u.p[1])[i];
    if (tid < groups)
      sm.scales[tid] = ((const float *)u.p[4])[tid];
  }
  __syncthreads();
  Winner best = {-INFINITY, INT_MAX};
  int panels = FromHidden ? (u.n + N - 1) / N : u.n / N;
  for (int panel = blockIdx.x; panel < panels; panel += gridDim.x) {
    auto weights = weight_buffer((const int *)u.p[2] + size_t(panel) * groups * 32 * N,
                                 groups * 32 * N * 4);
    auto *scale = (const half_t *)u.p[3] + panel * groups * N + col;
    float accum[4] = {};
#pragma unroll 1
    for (int g = 0; g < groups; g += 3) {
      WeightWords w[3][4], q[3];
      float sa[3];
      HalfWeights4 sw[3];
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        q[i] = *(const WeightWords *)&sm.words[g + i][stripe][0];
        sa[i] = sm.scales[g + i];
        sw[i] = *(const HalfWeights4 *)(scale + (g + i) * N);
#pragma unroll
        for (int j = 0; j < 4; ++j)
          w[i][j] = raw_load4(weights, (stripe * N + col) * 4,
                              ((g + i) * 32 + j * 8) * N * 4, 0);
      }
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        WeightWords dots = {};
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int c = 0; c < 4; ++c)
            dots[c] = __builtin_amdgcn_sdot4(q[i][j], w[i][j][c], dots[c], false);
#pragma unroll
        for (int c = 0; c < 4; ++c)
          accum[c] = fmaf(dots[c], float(sw[i][c]) * sa[i], accum[c]);
      }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      float value = accum[c] + __shfl_down(accum[c], 32);
      if (!(stripe % 2))
        sm.partial[wave][col + c] = value;
    }
    __syncthreads();
    int token = panel * N + tid;
    if (tid < N && token < head.n) {
      float value = (sm.partial[0][tid] + sm.partial[1][tid]) +
                    (sm.partial[2][tid] + sm.partial[3][tid]);
      verify_score(value, token, SelectOutput && head.mode == 1 ? nullptr : result + H, best);
    }
    __syncthreads();
  }
  if (wave < 2)
    publish_max(partial, 1, 0, best);
}

template <bool SelectOutput = false>
__device__ __forceinline__ void finish_decode(const Inst &head, float *result,
                                               const Winner *partial) {
  if (blockIdx.x || threadIdx.x >= 64)
    return;
  int lane = threadIdx.x;
  Winner best = {-INFINITY, INT_MAX};
  for (int i = lane; i < gridDim.x * 2; i += 64)
    best = better(best, partial[i]);
  best = wave_best(best);
  if (!lane) {
    bool winner_only = SelectOutput && head.mode == 1;
    ((int *)result)[winner_only ? H : H + head.n] = best.id;
    if (head.op == DecodeVocabulary && head.p[4]) {
      *(volatile int *)head.p[4] = best.id;
      __threadfence_system();
    }
  }
}

template <int Rows, bool Verify = false>
__device__ __noinline__ void project(const Inst &u, int tokens, Tile &sm,
                                     const Inst *head = nullptr, float *result = nullptr,
                                     bool selected_only = false) {
  const int tid = threadIdx.x, sub = tid / 32, col = tid % 32 * 4;
  const int *packed = (const int *)u.p[9];
  for (int i = tid; i < groups * 33 * Rows; i += 256) {
    int row = i % Rows, k = i / Rows;
    sm.a[k / 33][k % 33][row] = row < tokens ? packed[k * 16 + row] : 0;
  }
  __syncthreads();
  Winner best[Rows / 2];
  if constexpr (Verify) {
#pragma unroll
    for (int j = 0; j < Rows / 2; ++j)
      best[j] = {-INFINITY, INT_MAX};
  }
  for (int tile = blockIdx.x; tile < u.n / N; tile += gridDim.x) {
    const half_t *sw = (const half_t *)u.p[3] + tile * groups * N;
    for (int i = tid; i < groups * N / 2; i += 256)
      ((uint32_t *)sm.scales)[i] = ((const uint32_t *)sw)[i];
    auto w = weight_buffer((const int *)u.p[2] + (size_t)tile * groups * 32 * N,
                           groups * 32 * N * 4);
    float out[Rows / 2] = {};
#pragma unroll 1
    for (int first = 0; first < groups; first += stripe) {
      int g = first + sub;
      if (g < groups) {
        WeightWords acc[Rows] = {};
#pragma unroll 4
        for (int k = 0; k < 32; ++k) {
          WeightWords b = raw_load4(w, ((g * 32 + k) * N + col) * 4, 0, 0);
#pragma unroll
          for (int r = 0; r < Rows; ++r) {
            int a = sm.a[g][k][r];
#pragma unroll
            for (int j = 0; j < 4; ++j)
              acc[r][j] = __builtin_amdgcn_sdot4(a, b[j], acc[r][j], false);
          }
        }
#pragma unroll
        for (int r = 0; r < Rows; ++r)
          *(WeightWords *)&sm.dots[sub][r][col] = acc[r];
      }
      __syncthreads();
      int lane = tid % N;
#pragma unroll
      for (int j = 0; j < Rows / 2; ++j) {
        int r = j * 2 + tid / N;
#pragma unroll
        for (int z = 0; z < min(stripe, groups - first); ++z) {
          float sa = __builtin_bit_cast(float, sm.a[first + z][32][r]);
          out[j] = fmaf((float)sm.dots[z][r][lane],
                        sa * __half2float(sm.scales[first + z][lane]), out[j]);
        }
      }
      __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < Rows / 2; ++j) {
      int r = 2 * j + tid / N;
      int c = tile * N + tid % N;
      if (r < tokens) {
        if constexpr (Verify) {
          if (c < head->n)
            verify_score(out[j], c, selected_only ? nullptr : result + tokens * H + r * head->n, best[j]);
        } else
          ((float *)u.p[0])[r * u.n + c] = out[j];
      }
    }
  }
  if constexpr (Verify) {
#pragma unroll
    for (int j = 0; j < Rows / 2; ++j) {
      int r = 2 * j + tid / N;
      if (r < tokens)
        publish_max((Winner *)head->p[0], tokens, r, best[j]);
    }
  }
}

// Row-major checkpoints can use the same verification output contract.
__device__ __noinline__ void verify_scores(const Inst &u, int rows, float *result, bool selected_only) {
  const int half = threadIdx.x / N, lane = threadIdx.x % N;
  for (int r = half; r < rows; r += 2) {
    Winner best = {-INFINITY, INT_MAX};
    for (int c = blockIdx.x * N + lane; c < u.n; c += gridDim.x * N)
      verify_score(((const float *)u.p[1])[r * u.k + c], c,
                   selected_only ? nullptr : result + rows * H + r * u.n, best);
    publish_max((Winner *)u.p[0], rows, r, best);
  }
}

__device__ __noinline__ void finish_verify(const Inst &u, int rows,
    const int *input, float *result, int *chosen, int *selected) {
  if (blockIdx.x)
    return;
  const int row = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row < rows) {
    Winner best = {-INFINITY, INT_MAX};
    for (int group = lane; group < 2 * gridDim.x; group += 32)
      best = better(best, ((const Winner *)u.p[0])[group * rows + row]);
    best = wave_best<32>(best);
    if (!lane)
      chosen[row] = best.id;
  }
  __syncthreads();
  int pos = threadIdx.x;
  if (pos < rows) {
    bool accepted = true;
    for (int i = 0; i < pos; ++i)
      accepted &= chosen[i] == input[i + 1];
    int id = accepted ? chosen[pos] : -1;
    int *tokens = (int *)(result + rows * (selected ? H : H + u.n));
    tokens[pos] = id;
    if (selected && selected != tokens) {
      ((volatile int *)selected)[pos] = id;
      __threadfence_system();
    }
  }
}
} // namespace vocab
