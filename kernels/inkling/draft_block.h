#include "draft_attention.h"
// All eight positions of the DFlash2 block share a fixed execution schedule.
// Projection results are FP16, accumulators and rotary angles are FP32.
namespace draft {
using Half = _Float16;
constexpr int hidden = 2304, block = 8, mlp = 6912;
struct Layer {
  const Half *input_norm, *attn_coeff, *attn_base, *qkv;
  const Half *q_norm, *k_norm, *out_proj, *post_norm;
  const Half *mlp_coeff, *mlp_base, *gate_up, *down;
};

struct MlpQuantized {
  alignas(16) int words[block][mlp / 4];
  float scale[block];
};

struct alignas(16) BlockWorkspace {
  float residual[block * hidden];
  Half normed[block * hidden],
      convolved[block * hidden];
  Half coeff[block * 576], combined[block * 6144], prepared[block * 6144];
  Half attended[block * 4096], projected[block * hidden];
  Half gate_up[block * 2 * mlp], active[block * mlp];
  // The MLP starts after the attention merge has finished on every CU.
  union {
    AttentionPart partials[max_parts * 8];
    MlpQuantized mlp_input;
  };
  float cosine[block * 64], sine[block * 64];
};

template <bool Embedding>
__device__ __noinline__ void norm_row(const Half *x, const void *weight, Half *out, int token,
                                     int mask, int t) {
  int tid = threadIdx.x;
  const Half *src = x + (size_t)(Embedding ? (t ? mask : token) : t) * hidden;
  float values[9], sumsq = 0.f;
#pragma unroll
  for (int j = 0; j < 9; ++j) {
    values[j] = src[j * 256 + tid];
    sumsq = fmaf(values[j], values[j], sumsq);
  }
  __shared__ float pair[4];
  sumsq = wave_sum(sumsq);
  if (!(tid % 64))
    pair[tid / 64] = sumsq;
  __syncthreads();
  float inv = rsqrtf(
      ((pair[0] + pair[1]) + (pair[2] + pair[3])) / float(hidden) + 1e-6f);
#pragma unroll
  for (int j = 0; j < 9; ++j) {
    int col = j * 256 + tid;
    float w =
        Embedding ? ((const float *)weight)[col] : ((const Half *)weight)[col];
    out[t * hidden + col] = (Half)((values[j] * inv) * w);
  }
}

template <bool Embedding>
__global__ void norm_rows(const Half *x, const void *weight, Half *out,
                          int token = 0, int mask = 0) {
  norm_row<Embedding>(x, weight, out, token, mask, blockIdx.x);
}

__global__ void phase(const float *freq, int start, float *cs, float *sn) {
  int i = blockIdx.x * 64 + threadIdx.x;
  sincosf(float(start + blockIdx.x) * freq[threadIdx.x], sn + i, cs + i);
}
__device__ __forceinline__ void activate_pair(const Half *gate_up, Half *out, int t, int i) {
  const Half *row = gate_up + t * (2 * mlp);
  float v = row[i];
  Half silu = (Half)(v / (1.f + expf(-v)));
  out[t * mlp + i] = silu * row[mlp + i];
}

__global__ void swiglu(const Half *gate_up, Half *out) {
  activate_pair(gate_up, out, blockIdx.y, blockIdx.x * 256 + threadIdx.x);
}

// The learned convolution can push a few residual channels above 65504.
// Retain the unnormalized stream in FP32 and narrow only after RMSNorm.
template <bool Initial>
__device__ __noinline__ void residual_row(const Half *x, const Half *delta, const Half *base,
    float *residual, const Half *norm, Half *out, int t, int output_row) {
  const int tid = threadIdx.x;
  float values[9], square = 0.f;
#pragma unroll
  for (int j = 0; j < 9; ++j) {
    const int col = j * 256 + tid, i = t * hidden + col;
    float v = (float)x[i];
    if constexpr (!Initial) {
      int c = t * 576 + col / 16;
      v *= (float)base[col] + (float)delta[c];
      if (t)
        v = fmaf((float)base[hidden + col] + (float)delta[c + 144],
                 (float)x[i - hidden], v);
      v += residual[i];
    }
    residual[i] = v;
    values[j] = v;
    square = fmaf(v, v, square);
  }
  __shared__ float sums[4];
  square = wave_sum(square);
  if (!(tid % 64))
    sums[tid / 64] = square;
  __syncthreads();
  float inv = rsqrtf(((sums[0] + sums[1]) + (sums[2] + sums[3])) / hidden +
                     1e-6f);
#pragma unroll
  for (int j = 0; j < 9; ++j) {
    int col = j * 256 + tid;
    out[output_row * hidden + col] = (Half)((values[j] * inv) * (float)norm[col]);
  }
}

template <bool Initial>
__global__ void residual_norm(const Half *x, const Half *delta, const Half *base,
                              float *residual, const Half *norm, Half *out,
                              int first) {
  residual_row<Initial>(x, delta, base, residual, norm, out, blockIdx.x + first, blockIdx.x);
}

// Phase preparation, RMSNorm, the two convolutions and SwiGLU run directly
// on the caller's stream. Reuse the same storage at all five layers.
int run_block(const Layer *layers, BlockWorkspace *s, Half *out,
              const Half *embedding, const float *embedding_norm,
              const Half *norm, const float *freq, const F2 *cache, int token,
              int mask, int start, hipStream_t stream) {
  hipLaunchKernelGGL(phase, dim3(block), dim3(64), 0, stream, freq, start,
                     s->cosine, s->sine);
  hipLaunchKernelGGL((norm_rows<true>), dim3(block), dim3(256), 0, stream,
                     embedding, embedding_norm, s->normed, token, mask);
  hipLaunchKernelGGL((residual_norm<true>), dim3(block), dim3(256), 0, stream,
                     s->normed, nullptr, nullptr, s->residual,
                     layers[0].input_norm, s->normed, 0);
  for (int i = 0; i < 5; ++i) {
    const Layer &w = layers[i];
    launch_small<8>(s->normed, w.attn_coeff, s->coeff, 8, 576, hidden, stream);
    hipLaunchKernelGGL(convolve, dim3(9, 8), dim3(256), 0, stream, s->normed,
                       s->coeff, w.attn_base, nullptr, s->convolved);
    launch_small<8>(s->convolved, w.qkv, s->combined, 8, 6144, hidden, stream);
    hipLaunchKernelGGL(prepare_qkv, dim3(96), dim3(256), 0, stream, s->combined,
                       w.q_norm, w.k_norm, s->cosine, s->sine, s->prepared);
    const F2 *kv = cache + (size_t)i * 2 * 2048 * 8 * 64;
    if (start >= 512) {
      shared_attention((const F2 *)s->prepared, kv, kv + 2048 * 8 * 64,
                       (const F2 *)(s->prepared + 8 * 4096),
                       (const F2 *)(s->prepared + 8 * 5120), s->attended,
                       s->partials, start, stream);
    } else {
      hipLaunchKernelGGL(
          attention, dim3(256), dim3(256), 0, stream, (const F2 *)s->prepared,
          kv, kv + 2048 * 8 * 64, (const F2 *)(s->prepared + 8 * 4096),
          (const F2 *)(s->prepared + 8 * 5120), s->attended, start);
    }
    launch_small<8>(s->attended, w.out_proj, s->projected, 8, hidden, 4096,
                    stream);
    hipLaunchKernelGGL((residual_norm<false>), dim3(block), dim3(256), 0,
                       stream, s->projected, s->coeff + 288,
                       w.attn_base + 2 * hidden, s->residual, w.post_norm,
                       s->normed, 0);
    launch_small<8>(s->normed, w.mlp_coeff, s->coeff, 8, 576, hidden, stream);
    hipLaunchKernelGGL(convolve, dim3(9, 8), dim3(256), 0, stream, s->normed,
                       s->coeff, w.mlp_base, nullptr, s->convolved);
    launch_small<8>(s->convolved, w.gate_up, s->gate_up, 8, 2 * mlp, hidden,
                    stream);
    hipLaunchKernelGGL(swiglu, dim3(mlp / 256, block), dim3(256), 0, stream,
                       s->gate_up, s->active);
    launch_small<8>(s->active, w.down, s->projected, 8, hidden, mlp, stream);
    bool last = i == 4;
    hipLaunchKernelGGL((residual_norm<false>), dim3(block - int(last)),
                       dim3(256), 0, stream, s->projected, s->coeff + 288,
                       w.mlp_base + 2 * hidden, s->residual,
                       last ? norm : layers[i + 1].input_norm,
                       last ? out : s->normed, int(last));
  }
  return hipGetLastError();
}
} // namespace draft

extern "C" size_t ink_draft_workspace_bytes() {
  return sizeof(draft::BlockWorkspace);
}
extern "C" int ink_draft_block(const draft::Layer *layers,
                               draft::BlockWorkspace *s, draft::Half *out,
                               const draft::Half *embed,
                               const float *embed_norm, const draft::Half *norm,
                               const float *freq, const draft::F2 *kv,
                               int token, int mask, int start,
                               hipStream_t stream) {
  return draft::run_block(layers, s, out, embed, embed_norm, norm, freq, kv,
                          token, mask, start, stream);
}
extern "C" int ink_draft_normalize(const draft::Half *x,
                                   const draft::Half *weight, draft::Half *out,
                                   int rows, hipStream_t stream) {
  hipLaunchKernelGGL((draft::norm_rows<false>), dim3(rows), dim3(256), 0,
                     stream, x, weight, out, 0, 0);
  return hipGetLastError();
}
extern "C" int ink_draft_phase(const float *freq, int start, int rows,
                               float *cs, float *sn, hipStream_t stream) {
  hipLaunchKernelGGL(draft::phase, dim3(rows), dim3(64), 0, stream, freq, start,
                     cs, sn);
  return hipGetLastError();
}

#include "draft_resident.h"
