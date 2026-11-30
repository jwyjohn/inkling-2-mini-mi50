// The attention output has 24 heads of 128 channels. Quantize each complete
// gated row once so the projection can accumulate all 3072 terms in int32.
namespace output_projection {
constexpr int depth = 3072, words = depth / 4, groups = depth / 128;
constexpr int bands = 8, band_groups = groups / bands;

__device__ __forceinline__ float4 gated(const float4 *x, const float4 *gate, int i) {
  float4 a = x[i], b = gate[i];
  return make_float4(a.x / (1.f + expf(-b.x)), a.y / (1.f + expf(-b.y)),
                     a.z / (1.f + expf(-b.z)), a.w / (1.f + expf(-b.w)));
}

__device__ __forceinline__ float magnitude(float4 v) {
  return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}

__device__ __forceinline__ int pack4(float4 v, float inv) {
  return pack_i8(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
}

__device__ __forceinline__ float quantize_gated_row(const float4 *x,
                                                     const float4 *gate, int *out,
                                                     float *scratch) {
  const int tid = threadIdx.x;
  float4 values[words / 256];
  float peak = 0.f;
#pragma unroll
  for (int j = 0; j < words / 256; ++j) {
    values[j] = gated(x, gate, j * 256 + tid);
    peak = fmaxf(peak, magnitude(values[j]));
  }
  peak = maximum(peak);
  if (!(tid % 64))
    scratch[tid / 64] = peak;
  __syncthreads();
  float mx = fmaxf(fmaxf(scratch[0], scratch[1]), fmaxf(scratch[2], scratch[3]));
  float scale = mx > 0.f ? mx / 127.f : 1.f;
#pragma unroll
  for (int j = 0; j < words / 256; ++j)
    out[j * 256 + tid] = pack4(values[j], 1.f / scale);
  return scale;
}

__device__ __noinline__ void quantize_short(const Inst &u, int tokens, float *scratch) {
  int row = blockIdx.x;
  if (row >= tokens)
    return;
  int *out = (int *)u.p[3];
  const float4 *x = (const float4 *)u.p[1] + row * words;
  const float4 *gate = (const float4 *)u.p[7] + row * words;
  float scale = quantize_gated_row(x, gate, out + row * words, scratch);
  if (!threadIdx.x)
    ((float *)out)[tokens * words + row] = scale;
}

// The local attention merge already gated each channel and published a
// maximum per query head. One half-wave packs the 128 channels of a head.
__device__ __noinline__ void quantize_merged_heads(const Inst &u, int tokens) {
  int lane = threadIdx.x % 32;
  for (int task = blockIdx.x * 8 + threadIdx.x / 32; task < 24 * tokens;
       task += gridDim.x * 8) {
    int row = task / 24;
    float peak = lane < 24 ? ((const float *)u.p[9])[row * 24 + lane] : 0.f;
#pragma unroll
    for (int d = 16; d; d /= 2)
      peak = fmaxf(peak, __shfl_xor(peak, d, 32));
    float scale = peak > 0.f ? peak / 127.f : 1.f;
    int word = task * 32 + lane;
    ((int *)u.p[3])[word] = pack4(((const float4 *)u.p[1])[word], 1.f / scale);
    if (!(task % 24) && !lane) ((float *)u.p[3])[tokens * words + row] = scale;
  }
}

template <int M, bool Gated = true>
__device__ __noinline__ void quantize_tile(const Inst &u, int tokens, int (&panel)[words][4],
                                      int first_row = 0) {
  constexpr int row_words = Gated ? words : H / 4;
  constexpr int row_groups = row_words / 32;
  int tid = threadIdx.x, lane = tid % 64, wave = tid / 64;
  for (int task = first_row / 4 + blockIdx.x; task < (tokens + 3) / 4; task += gridDim.x) {
    int row = min(task * 4 + wave, tokens - 1);
    const float4 *x = (const float4 *)u.p[1] + row * row_words;
    float4 values[row_words / 64];
    float peak = 0.f;
#pragma unroll
    for (int j = 0; j < row_words / 64; ++j) {
      if constexpr (Gated) {
        const float4 *gate = (const float4 *)u.p[7] + row * row_words;
        values[j] = gated(x, gate, j * 64 + lane);
      } else {
        values[j] = x[j * 64 + lane];
      }
      peak = fmaxf(peak, magnitude(values[j]));
    }
    peak = maximum(peak);
    float scale = peak > 0.f ? peak / 127.f : 1.f;
    int *dst = (int *)u.p[3] + ((task * 4) / M) * row_groups * 33 * M + (task * 4) % M;
    double exact_inverse;
    if constexpr (!Gated)
      exact_inverse = 1.0 / double(scale);
    if (lane < row_groups)
      ((float *)dst)[(lane * 33 + 32) * M + wave] = scale;
#pragma unroll
    for (int j = 0; j < row_words / 64; ++j) {
      if constexpr (Gated) {
        panel[j * 64 + lane][wave] = pack4(values[j], 1.f / scale);
      } else {
        // The input projection rounds the quotient, including exact ties.
        float4 v = values[j];
        panel[j * 64 + lane][wave] = pack_i8(row_quotient(v.x, exact_inverse), row_quotient(v.y, exact_inverse), row_quotient(v.z, exact_inverse), row_quotient(v.w, exact_inverse));
      }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < row_words / 64; ++j) {
      int word = j * 64 + tid / 4;
      dst[(word + word / 32) * M + tid % 4] = panel[word][tid % 4];
    }
    __syncthreads();
  }
}
} // namespace output_projection
