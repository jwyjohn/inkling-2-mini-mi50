// One resident grid runs all five DFlash2 layers for one sequence. The
// pointer table and all per-request buffers belong to the caller's stream.
namespace draft {
constexpr int resident_groups = 120;
using Half8 = Half __attribute__((ext_vector_type(8)));

#include "draft_mlp_int8.h"

// Each lane loads its four consecutive K coefficients for two output
// channels in one 16-byte transaction. Both dot chains match draft::small.
__device__ __noinline__ void block_linear(const Half *x, const Half *weight,
    Half *out, int columns, int depth) {
  int wave = blockIdx.x * 4 + threadIdx.x / 64, lane = threadIdx.x % 64;
  for (int pair = wave; pair < columns / 2; pair += gridDim.x * 4) {
    float acc[8][2] = {};
    const Half8 *w = (const Half8 *)weight + pair * (depth / 4) + lane;
#pragma unroll 3
    for (int i = lane; i < depth / 4; i += 64) {
      Half8 v = w[i - lane];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        F4 q = ((const F4 *)x)[r * (depth / 4) + i];
        acc[r][0] = dot(q.xy, v.s01, acc[r][0]);
        acc[r][0] = dot(q.zw, v.s23, acc[r][0]);
        acc[r][1] = dot(q.xy, v.s45, acc[r][1]);
        acc[r][1] = dot(q.zw, v.s67, acc[r][1]);
      }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      float a = wave_sum(acc[r][0]), b = wave_sum(acc[r][1]);
      if (!lane) ((F2 *)out)[r * (columns / 2) + pair] = {(Half)a, (Half)b};
    }
  }
}

__device__ __noinline__ void block_conv(const Half *x, const Half *delta,
    const Half *base, Half *out) {
  for (int job = blockIdx.x; job < 9 * block; job += gridDim.x)
    convolve_column(x, delta, base, nullptr, out, job / 9, job % 9 * 256 + threadIdx.x);
}

template <bool Int8 = false>
__global__ __launch_bounds__(256, 2) void resident_block(const Layer *layers,
    BlockWorkspace *s, Half *out, const Half *embed, const float *embed_norm,
    const Half *norm, const float *freq, const F2 *cache, int token, int mask,
    int anchor, uint32_t *barrier) {
  const int group = blockIdx.x, tid = threadIdx.x, wave = tid / 64;
  uint32_t epoch = 0;
  if (group < block) {
    if (tid < 64) {
      int i = group * 64 + tid;
      sincosf(float(anchor + group) * freq[tid], s->sine + i, s->cosine + i);
    }
    norm_row<true>(embed, embed_norm, s->normed, token, mask, group);
    __syncthreads();
    residual_row<true>(s->normed, nullptr, nullptr, s->residual, layers[0].input_norm,
                       s->normed, group, group);
  }
  ink::flag_sync<true>(barrier, epoch, block);
  for (int i = 0; i < 5; ++i) {
    const Layer &w = layers[i];
    block_linear(s->normed, w.attn_coeff, s->coeff, 576, hidden);
    ink::flag_sync<true>(barrier, epoch, gridDim.x);
    block_conv(s->normed, s->coeff, w.attn_base, s->convolved);
    ink::flag_sync<true>(barrier, epoch, gridDim.x);
    block_linear(s->convolved, w.qkv, s->combined, 6144, hidden);
    ink::flag_sync<true>(barrier, epoch, gridDim.x);
    for (int job = group * 4 + wave; job < block * 48; job += gridDim.x * 4)
      prepare_head(s->combined, w.q_norm, w.k_norm, s->cosine, s->sine,
                   s->prepared, job / 48, job % 48);
    ink::flag_sync<true>(barrier, epoch, gridDim.x);
    const F2 *q = (const F2 *)s->prepared, *bk = q + block * 4096 / 2;
    const F2 *bv = q + block * 5120 / 2;
    const F2 *ck = cache + (size_t)i * 2 * 2048 * 8 * 64, *cv = ck + 2048 * 8 * 64;
    if (anchor >= 512) {
      int parts = (min(anchor, 2047) + 8 + key_tile - 1) / key_tile;
      for (int job = group; job < parts * 8; job += gridDim.x) {
        attention_part(q, ck, cv, bk, bv, s->partials, anchor, job % 8, job / 8);
        __syncthreads();
      }
      ink::flag_sync<true>(barrier, epoch, min(int(gridDim.x), parts * 8));
      __shared__ float scales[4][max_parts + 1];
      for (int job = group * 4 + wave; job < block * 32; job += gridDim.x * 4) {
        merge_attention_part(s->partials, s->attended, parts, job, scales[wave],
                             &scales[wave][max_parts]);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
      }
    } else {
      for (int job = group; job < block * 32; job += gridDim.x) {
        attention_row(q, ck, cv, bk, bv, s->attended, anchor, job);
        __syncthreads();
      }
    }
    ink::flag_sync<true>(barrier, epoch, gridDim.x);
    block_linear(s->attended, w.out_proj, s->projected, hidden, 4096);
    ink::flag_sync<true>(barrier, epoch, gridDim.x);
    if (group < block)
      residual_row<false>(s->projected, s->coeff + 288, w.attn_base + 2 * hidden,
                          s->residual, w.post_norm, s->normed, group, group);
    ink::flag_sync<true>(barrier, epoch, block);
    block_linear(s->normed, w.mlp_coeff, s->coeff, 576, hidden);
    ink::flag_sync<true>(barrier, epoch, gridDim.x);
    block_conv(s->normed, s->coeff, w.mlp_base, s->convolved);
    ink::flag_sync<true>(barrier, epoch, gridDim.x);
    // The short-lived quantized input fits in the old attention partials.
    static_assert(sizeof(s->partials) >= sizeof(MlpQuantized));
    auto &packed_input = s->mlp_input;
    if constexpr (Int8) {
      quantize_mlp<hidden>(s->convolved, packed_input);
      ink::flag_sync<true>(barrier, epoch, block);
      mlp_int8<hidden, 2 * mlp>(packed_input, w.gate_up, s->gate_up);
    } else {
      block_linear(s->convolved, w.gate_up, s->gate_up, 2 * mlp, hidden);
    }
    ink::flag_sync<true>(barrier, epoch, gridDim.x);
    for (int job = group; job < block * (mlp / 256); job += gridDim.x)
      activate_pair(s->gate_up, s->active, job / (mlp / 256), job % (mlp / 256) * 256 + tid);
    ink::flag_sync<true>(barrier, epoch, gridDim.x);
    if constexpr (Int8) {
      quantize_mlp<mlp>(s->active, packed_input);
      ink::flag_sync<true>(barrier, epoch, block);
      mlp_int8<mlp, hidden>(packed_input, w.down, s->projected);
    } else {
      block_linear(s->active, w.down, s->projected, hidden, mlp);
    }
    ink::flag_sync<true>(barrier, epoch, gridDim.x);
    bool last = i == 4;
    if (group < block - int(last))
      residual_row<false>(s->projected, s->coeff + 288, w.mlp_base + 2 * hidden,
                          s->residual, last ? norm : layers[i + 1].input_norm,
                          last ? out : s->normed, group + int(last), group);
    if (!last) ink::flag_sync<true>(barrier, epoch, block);
  }
}
template <bool Int8>
int block_grid() {
  int active = 0, device = 0, cus = 0;
  if (hipGetDevice(&device) != hipSuccess ||
      hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, device) != hipSuccess ||
      cus != 60 || hipOccupancyMaxActiveBlocksPerMultiprocessor(&active, resident_block<Int8>,
                                                               256, 0) != hipSuccess)
    return 0;
  return min(2, active) * cus;
}

template <bool Int8>
int run_resident(const Layer *layers, BlockWorkspace *workspace, Half *out, const Half *embed,
    const float *embed_norm, const Half *norm, const float *freq, const F2 *kv, int token,
    int mask, int start, uint32_t *flags, int groups, hipStream_t stream) {
  if (groups != 60 && groups != resident_groups) return hipErrorInvalidValue;
  hipError_t err = hipMemsetAsync(flags, 0, groups * sizeof(*flags), stream);
  if (err != hipSuccess) return err;
  hipLaunchKernelGGL(resident_block<Int8>, dim3(groups), dim3(256), 0, stream,
                     layers, workspace, out, embed, embed_norm, norm, freq, kv,
                     token, mask, start, flags);
  return hipGetLastError();
}
} // namespace draft

extern "C" int ink_draft_resident_grid() { return draft::block_grid<false>(); }
extern "C" int ink_draft_mlp_int8_grid() { return draft::block_grid<true>(); }

extern "C" int ink_draft_block_resident(const draft::Layer *layers, draft::BlockWorkspace *workspace,
    draft::Half *out, const draft::Half *embed, const float *embed_norm, const draft::Half *norm,
    const float *freq, const draft::F2 *kv, int token, int mask, int start, uint32_t *flags,
    int groups, hipStream_t stream) {
  return draft::run_resident<false>(layers, workspace, out, embed, embed_norm, norm, freq, kv,
                                    token, mask, start, flags, groups, stream);
}

extern "C" int ink_draft_block_mlp_int8(const draft::Layer *layers, draft::BlockWorkspace *workspace,
    draft::Half *out, const draft::Half *embed, const float *embed_norm, const draft::Half *norm,
    const float *freq, const draft::F2 *kv, int token, int mask, int start, uint32_t *flags,
    int groups, hipStream_t stream) {
  return draft::run_resident<true>(layers, workspace, out, embed, embed_norm, norm, freq, kv,
                                    token, mask, start, flags, groups, stream);
}
