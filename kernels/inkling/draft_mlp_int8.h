// The block has eight rows. Store one FP32 activation scale per row and
// one FP32 weight scale per output channel. Each dot fits in INT32.
template <int Depth>
__device__ __noinline__ void quantize_mlp(const Half *input, MlpQuantized &q) {
  int row = blockIdx.x, tid = threadIdx.x;
  if (row >= block) return;
  const F4 *src = (const F4 *)(input + row * Depth);
  float peak = 0.f;
  for (int i = tid; i < Depth / 4; i += 256) {
    F4 v = src[i];
#pragma unroll
    for (int j = 0; j < 4; ++j) peak = fmaxf(peak, fabsf(float(v[j])));
  }
  __shared__ float maxima[4];
  peak = ink::maximum(peak);
  if (!(tid % 64)) maxima[tid / 64] = peak;
  __syncthreads();
  peak = fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3]));
  float scale = peak > 0.f ? peak / 127.f : 1.f;
  if (!tid) q.scale[row] = scale;
  float inv = 1.f / scale;
  for (int i = tid; i < Depth / 4; i += 256) {
    F4 v = src[i];
    q.words[row][i] = ink::pack_i8(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
  }
}

template <int Depth, int Columns>
__device__ __noinline__ void mlp_int8(const MlpQuantized &input, const Half *matrix, Half *out) {
  const auto *weights = (const ink::WeightWords *)matrix;
  const float *sw = (const float *)((const char *)matrix + size_t(Depth) * Columns);
  int wave = blockIdx.x * 4 + threadIdx.x / 64, lane = threadIdx.x % 64;
  for (int panel = wave; panel < Columns / 4; panel += gridDim.x * 4) {
    int acc[block][4] = {};
    const auto *w = weights + panel * (Depth / 4);
#pragma unroll 3
    for (int k = lane; k < Depth / 4; k += 64) {
      auto weight = w[k];
#pragma unroll
      for (int r = 0; r < block; ++r) {
        int x = input.words[r][k];
#pragma unroll
        for (int c = 0; c < 4; ++c)
          acc[r][c] = __builtin_amdgcn_sdot4(x, weight[c], acc[r][c], false);
      }
    }
#pragma unroll
    for (int r = 0; r < block; ++r) {
      F4 output;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        int dot = acc[r][c];
#pragma unroll
        for (int shift = 32; shift; shift >>= 1) dot += __shfl_down(dot, shift);
        output[c] = (Half)(float(dot) * (input.scale[r] * sw[4 * panel + c]));
      }
      if (!lane) ((F4 *)out)[r * (Columns / 4) + panel] = output;
    }
  }
}
