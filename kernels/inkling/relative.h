// Pin sixteen basis coefficients per output channel in the wave registers.
// Every query/head row needs the same basis. A wave consumes four rows at a
// time with uniform input addresses and emits contiguous FP32 bias vectors.
template <bool Clip>
__device__ __noinline__ void relative_prefill(const Inst &u, int tokens,
                                             const int64_t *positions,
                                             float *components) {
  constexpr int cols = 256, panel_count = 1024 / cols, batch = 4;
  const int lane = threadIdx.x % 64;
  const int wave = blockIdx.x * 4 + threadIdx.x / 64;
  int col = wave % panel_count * cols + lane * 4;
  const float *basis = (const float *)u.p[2] + col;
  float4 w[16];
#pragma unroll
  for (int k = 0; k < 16; ++k)
    w[k] = *(const float4 *)(basis + k * 1024);
  int rows = tokens * 24;
  for (int first = wave / panel_count * batch; first < rows;
       first += gridDim.x * 4 / panel_count * batch) {
    const float *input = (const float *)u.p[1] + first * 16;
    if constexpr (Clip) {
      // One wave clips each row in the same reduction order as Clip.
      // The four waves then consume all four queries from LDS.
      int r = threadIdx.x / 64, row = first + r;
      float raw = lane < 16 ? input[r * 16 + lane] : 0.f;
      float w = lane < 16 ? ((const float *)u.p[3])[(row % 24) * 16 + lane] : 0.f;
      float v = raw * w;
      float factor = fminf(1.f, 8.f / (sqrtf(sum(v * v)) + 1e-6f));
      if (u.mode)
        factor *= 1.f + .1f * logf(fmaxf(1.f, (positions[row / 24] + 1) / 8192.f));
      if (lane < 16)
        components[r * 16 + lane] = raw * factor * w;
      __syncthreads();
      input = components;
    }
    float4 sums[batch] = {};
#pragma unroll
    for (int k = 0; k < 16; k += 4) {
#pragma unroll
      for (int r = 0; r < batch; ++r) {
        // Each token contributes 24 rows, so every batch is complete.
        const float4 v = ((const float4 *)input)[r * 4 + k / 4];
        const float a[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          sums[r].x = fmaf(a[j], w[k + j].x, sums[r].x);
          sums[r].y = fmaf(a[j], w[k + j].y, sums[r].y);
          sums[r].z = fmaf(a[j], w[k + j].z, sums[r].z);
          sums[r].w = fmaf(a[j], w[k + j].w, sums[r].w);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < batch; ++r)
      *(float4 *)((float *)u.p[0] + (first + r) * 1024 + col) = sums[r];
    if constexpr (Clip)
      __syncthreads();
  }
}

// Each wave owns a 256-distance panel and four query heads. The sixteen
// lanes for each head clip its coefficients, then broadcast each coefficient
// in the same FMA order used by the full distance projection.
template <int heads = 24>
__device__ __noinline__ void causal_relative(const Inst &u, int tokens,
                                            const int64_t *positions, int first_row = 0, int first_head = 0) {
  constexpr int batch = 4;
  const int wave = blockIdx.x * 4 + threadIdx.x / 64, waves = gridDim.x * 4;
  const int lane = threadIdx.x % 64, context = int(positions[0]) + first_row;
  int rows[4], total = 0;
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    rows[p] = max(0, tokens - max(0, p * 256 - context));
    total += rows[p];
  }
  // Give panels workgroups in proportion to the number of visible queries.
  // Reserve one wave per active panel before dividing the remaining waves.
  int nonempty = 1 + (rows[1] > 0) + (rows[2] > 0) + (rows[3] > 0);
  float waves_per_row = float(waves - nonempty) / total;
  int left = 0, sum_rows = 0, panel = 0, right = 0;
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    sum_rows += rows[p];
    int end = p + 1 >= nonempty ? waves : p + 1 + int(waves_per_row * sum_rows);
    if (wave >= right) {
      left = right;
      right = end;
      panel = p;
    }
  }
  int col = panel * 256 + 4 * lane;
  float4 basis[16];
#pragma unroll
  for (int k = 0; k < 16; ++k)
    basis[k] = ((const float4 *)u.p[2])[k * 256 + col / 4];
  int first_token = tokens - rows[panel];
  for (int job = first_token * (heads / batch) + wave - left; job < tokens * (heads / batch);
       job += right - left) {
    int first = job * batch, t = first / heads, head = first_head + first % heads;
    float raw = ((const float *)u.p[1])[((first_row + t) * 24 + head) * 16 + lane];
    float w = ((const float *)u.p[3])[head * 16 + lane];
    // The full-wave reduction first adds zero from lanes 16..63. Keep that
    // rounded square before the first nonzero subwave addition.
    float x = raw * w, ss;
    asm("v_mul_f32 %0, %1, %1" : "=v"(ss) : "v"(x));
#pragma unroll
    for (int delta = 8; delta; delta >>= 1)
      ss += __shfl_down(ss, delta, 16);
    float factor = fminf(1.f, 8.f / (sqrtf(__shfl(ss, 0, 16)) + 1e-6f));
    if (u.mode)
      factor *= 1.f + .1f * logf(fmaxf(1.f, (positions[first_row + t] + 1) / 8192.f));
    float coeff = raw * factor * w;
    float4 sum[batch] = {};
#pragma unroll
    for (int k = 0; k < 16; ++k) {
#pragma unroll
      for (int r = 0; r < batch; ++r) {
        float v = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(coeff), r * 16 + k));
        sum[r].x = fmaf(v, basis[k].x, sum[r].x);
        sum[r].y = fmaf(v, basis[k].y, sum[r].y);
        sum[r].z = fmaf(v, basis[k].z, sum[r].z);
        sum[r].w = fmaf(v, basis[k].w, sum[r].w);
      }
    }
#pragma unroll
    for (int r = 0; r < batch; ++r)
      ((float4 *)u.p[0])[(first + r) * 256 + col / 4] = sum[r];
  }
}

// A verification wave clips one 16-component relative query in registers
// and projects it to 128 adjacent distance buckets.
__device__ __noinline__ void relative_wave(const Inst &u, int tokens,
    const int64_t *positions, int wave, int waves) {
  int lane = threadIdx.x % 64;
  int col = wave % 8 * 128 + lane * 2;
  const float *basis = (const float *)u.p[2] + col;
  float2 weight[16];
#pragma unroll
  for (int k = 0; k < 16; ++k)
    weight[k] = *(const float2 *)(basis + k * 1024);
  for (int row = wave / 8; row < tokens * 24; row += waves / 8) {
    float raw = lane < 16 ? ((const float *)u.p[1])[row * 16 + lane] : 0.f;
    float scale = lane < 16 ? ((const float *)u.p[3])[(row % 24) * 16 + lane] : 0.f;
    float v = raw * scale;
    float f = fminf(1.f, 8.f / (sqrtf(sum(v * v)) + 1e-6f));
    if (u.mode)
      f *= 1.f + .1f * logf(fmaxf(1.f, (positions[row / 24] + 1) / 8192.f));
    v = raw * f * scale;
    float2 result = {};
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      float component = __shfl(v, k);
      result.x = fmaf(component, weight[k].x, result.x);
      result.y = fmaf(component, weight[k].y, result.y);
    }
    *(float2 *)((float *)u.p[0] + row * 1024 + col) = result;
  }
}


__device__ __forceinline__ void relative_verify(const Inst &u, int tokens,
                                               const int64_t *positions,
                                               int first_block = 0) {
  int wave = (blockIdx.x - first_block) * 4 + threadIdx.x / 64;
  relative_wave(u, tokens, positions, wave, (gridDim.x - first_block) * 4);
}
