// A tile serves eight noncausal positions and four GQA heads with one read
// of the context K/V. Independent key tiles keep all compute units busy.
namespace draft {
constexpr int key_tile = 64, query_rows = 32, partial_stride = 132;
constexpr int max_parts = (2047 + 8 + key_tile - 1) / key_tile;
struct AttentionPart {
  float rows[query_rows][partial_stride];
};

__device__ __noinline__ void attention_part(const F2 *q, const F2 *context_k,
    const F2 *context_v, const F2 *block_k, const F2 *block_v, AttentionPart *partial,
    int anchor, int head, int part) {
  // The QK and PV phases consume disjoint lifetimes in LDS. This layout
  // leaves space for a second persistent workgroup on the same CU.
  __shared__ union {
    struct { F2 key[64][68], query[32][64]; } qk;
    struct { F2 value[64][64]; float prob[32][64]; } pv;
  } tile;
  auto &key = tile.qk.key;
  auto &query = tile.qk.query;
  auto &value = tile.pv.value;
  auto &prob = tile.pv.prob;
  const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64;
  const int first = max(0, anchor - 2047) + part * key_tile;
  for (int i = tid; i < 64 * 64; i += 256) {
    int s = min(first + i / 64, anchor + 7), c = i % 64;
    bool context = s < anchor;
    int row = context ? s % 2048 : s - anchor;
    int offset = (row * 8 + head) * 64 + c;
    key[c][i / 64] = (context ? context_k : block_k)[offset];
  }
  for (int i = tid; i < query_rows * 64; i += 256) {
    int r = i / 64;
    query[r][lane] = q[(r / 4 * 32 + head * 4 + r % 4) * 64 + lane];
  }
  __syncthreads();
  float score[8] = {};
#pragma unroll 4
  for (int d = 0; d < 64; ++d) {
    F2 k = key[d][lane];
#pragma unroll
    for (int j = 0; j < 8; ++j)
      score[j] = dot(k, query[wave * 8 + j][d], score[j]);
  }
  __syncthreads();
  for (int i = tid; i < 64 * 64; i += 256) {
    int s = min(first + i / 64, anchor + 7);
    bool context = s < anchor;
    int row = context ? s % 2048 : s - anchor;
    value[i / 64][i % 64] = (context ? context_v : block_v)[(row * 8 + head) * 64 + i % 64];
  }
  AttentionPart &out = partial[part * 8 + head];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    int r = wave * 8 + j, s = first + lane;
    bool valid = s < anchor + 8 && s >= anchor + r / 4 - 2047;
    float val = valid ? score[j] * 0.08838834764831845f : -1e30f;
    float peak = val;
#pragma unroll
    for (int d = 32; d; d /= 2)
      peak = fmaxf(peak, __shfl_xor(peak, d));
    float p = valid ? expf(val - peak) : 0.f;
    prob[r][lane] = p;
    float den = wave_sum(p);
    if (!lane) {
      out.rows[r][128] = peak;
      out.rows[r][129] = den;
    }
  }
  __syncthreads();
  float2 acc[8] = {};
#pragma unroll 4
  for (int k = 0; k < 64; ++k) {
    F2 v = value[k][lane];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float p = prob[wave * 8 + j][k];
      acc[j].x = fmaf(p, (float)v.x, acc[j].x);
      acc[j].y = fmaf(p, (float)v.y, acc[j].y);
    }
  }
#pragma unroll
  for (int j = 0; j < 8; ++j)
    ((float2 *)out.rows[wave * 8 + j])[lane] = acc[j];
}

__global__ __launch_bounds__(256) void block_attention_parts(
    const F2 *q, const F2 *context_k, const F2 *context_v, const F2 *block_k,
    const F2 *block_v, AttentionPart *partial, int anchor) {
  attention_part(q, context_k, context_v, block_k, block_v, partial, anchor, blockIdx.x, blockIdx.y);
}

__device__ __forceinline__ void merge_attention_part(const AttentionPart *partial, _Float16 *out,
    int parts, int job, float *correction, float *inverse) {
  const int lane = threadIdx.x % 64, t = job / 32, h = job % 32;
  const int r = t * 4 + h % 4;
  const AttentionPart *begin = partial + h / 4;
  const float *src = lane < parts ? begin[lane * 8].rows[r] : nullptr;
  float peak = src ? src[128] : -1e30f;
  float max_score = peak;
#pragma unroll
  for (int d = 32; d; d /= 2)
    max_score = fmaxf(max_score, __shfl_xor(max_score, d));
  float f = src ? expf(peak - max_score) : 0.f;
  if (src)
    correction[lane] = f;
  float z = wave_sum(src ? f * src[129] : 0.f);
  if (!lane)
    *inverse = 1.f / z;
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  float2 result = {};
#pragma unroll 1
  for (int i = 0; i < parts; ++i) {
    float2 v = ((const float2 *)begin[i * 8].rows[r])[lane];
    result.x = fmaf(v.x, correction[i], result.x);
    result.y = fmaf(v.y, correction[i], result.y);
  }
  float inv = *inverse;
  ((F2 *)out)[job * 64 + lane] = {(_Float16)(result.x * inv), (_Float16)(result.y * inv)};
}

__global__ void block_attention_merge(const AttentionPart *partial,
                                      _Float16 *out, int parts) {
  __shared__ float correction[max_parts], inverse;
  merge_attention_part(partial, out, parts, blockIdx.x, correction, &inverse);
}

void shared_attention(const F2 *q, const F2 *ck, const F2 *cv, const F2 *bk,
                      const F2 *bv, _Float16 *out, AttentionPart *scratch,
                      int anchor, hipStream_t stream) {
  int parts = (min(anchor, 2047) + 8 + key_tile - 1) / key_tile;
  hipLaunchKernelGGL(block_attention_parts, dim3(8, parts), dim3(256), 0,
                     stream, q, ck, cv, bk, bv, scratch, anchor);
  hipLaunchKernelGGL(block_attention_merge, dim3(256), dim3(64), 0, stream,
                     scratch, out, parts);
}
} // namespace draft
