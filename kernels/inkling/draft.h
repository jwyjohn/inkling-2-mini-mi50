// FP16 operations for the optional eight-token DFlash2 block on gfx906.
namespace draft {
using F2 = _Float16 __attribute__((ext_vector_type(2)));
using F4 = _Float16 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float wave_sum(float v) {
  for (int d = 32; d; d >>= 1)
    v += __shfl_down(v, d);
  return __shfl(v, 0);
}
__device__ __forceinline__ float dot(F2 q, F2 w, float v) {
  return __builtin_amdgcn_fdot2(q, w, v, false);
}

template <int B>
__device__ __forceinline__ void small_rows(const F4 *x, const F4 *w, _Float16 *out,
                                           int m, int n, int k, int row) {
  int lane = threadIdx.x % 64;
  if (row >= n)
    return;
  float acc[B][2] = {};
  for (int i = lane; i < k / 4; i += 64) {
    F4 a = w[(size_t)row * (k / 4) + i],
       b = w[(size_t)min(row + 1, n - 1) * (k / 4) + i];
#pragma unroll
    for (int t = 0; t < B; ++t) {
      F4 q = x[(size_t)min(t, m - 1) * (k / 4) + i];
      acc[t][0] = dot(q.xy, a.xy, acc[t][0]);
      acc[t][0] = dot(q.zw, a.zw, acc[t][0]);
      acc[t][1] = dot(q.xy, b.xy, acc[t][1]);
      acc[t][1] = dot(q.zw, b.zw, acc[t][1]);
    }
  }
#pragma unroll
  for (int t = 0; t < B; ++t)
    for (int r = 0; r < 2; ++r) {
      float v = wave_sum(acc[t][r]);
      if (!lane && t < m && row + r < n)
        out[(size_t)t * n + row + r] = (_Float16)v;
    }
}

template <int B>
__global__ void small(const F4 *x, const F4 *w, _Float16 *out, int m, int n,
                      int k) {
  small_rows<B>(x, w, out, m, n, k, (blockIdx.x * 4 + threadIdx.x / 64) * 2);
}

__global__ void tiled(const F2 *x, const F2 *w, _Float16 *out, int m, int n,
                      int k) {
  __shared__ F2 a[32][20], b[32][68];
  int tid = threadIdx.x, mr = tid / 16, nc = (tid % 16) * 4,
      base_m = blockIdx.y * 16, base_n = blockIdx.x * 64;
  float acc[4] = {};
  for (int start = 0; start < k / 2; start += 32) {
    for (int i = tid; i < 16 * 32; i += 256) {
      int r = i / 32, p = i % 32;
      a[p][r] = x[(size_t)min(base_m + r, m - 1) * (k / 2) + start + p];
    }
    for (int i = tid; i < 64 * 32; i += 256) {
      int r = i / 32, p = i % 32;
      b[p][r] = w[(size_t)min(base_n + r, n - 1) * (k / 2) + start + p];
    }
    __syncthreads();
#pragma unroll 8
    for (int p = 0; p < 32; ++p)
#pragma unroll
      for (int j = 0; j < 4; ++j)
        acc[j] = dot(a[p][mr], b[p][nc + j], acc[j]);
    __syncthreads();
  }
  if (base_m + mr < m)
    for (int j = 0; j < 4; ++j)
      if (base_n + nc + j < n)
        out[(size_t)(base_m + mr) * n + base_n + nc + j] = (_Float16)acc[j];
}

// A long DFlash context installation projects up to 256 target feature
// rows at once. Share each 32-coefficient weight strip across 64 rows and
// each activation across 128 output channels. Both row-major and paired FP16 weights feed the same compute tile.
using ContextVector = _Float16 __attribute__((ext_vector_type(8)));
struct ContextTile {
  alignas(16) F2 a[16][68], b[16][132];
};
struct ContextOperands {
  ContextVector a, b[2];
};
template <bool Paired>
__device__ __forceinline__ ContextOperands context_load(const ContextVector *x,
    const ContextVector *weight, int rows, int depth, int strip, int channel) {
  int tid = threadIdx.x, r = tid / 4, k = 4 * strip + tid % 4;
  int position = min(int(blockIdx.y) * 64 + r, rows - 1);
  ContextOperands v;
  v.a = x[(size_t)position * (depth / 8) + k];
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    if constexpr (Paired) {
      int pair = (channel + 64 * side) / 2 + tid / 8;
      v.b[side] = weight[(size_t)pair * (depth / 4) + 8 * strip + tid % 8];
    } else {
      v.b[side] = weight[(size_t)(channel + 64 * side + r) * (depth / 8) + k];
    }
  }
  return v;
}
template <bool Paired>
__device__ __forceinline__ void context_stage(const ContextOperands &v, ContextTile &s) {
  int row = threadIdx.x / 4, p = threadIdx.x % 4 * 4;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    s.a[p + i][row] = {v.a[2*i], v.a[2*i+1]};
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      if constexpr (Paired) {
        int pair_col = (threadIdx.x / 8) * 2 + 64 * side;
        int pair_k = (threadIdx.x % 8) * 2;
        s.b[pair_k + i % 2][pair_col + i / 2] = {v.b[side][2*i], v.b[side][2*i+1]};
      } else {
        s.b[p + i][64 * side + row] = {v.b[side][2*i], v.b[side][2*i+1]};
      }
    }
  }
}
template <bool Paired>
__device__ __forceinline__ void context_product(const ContextVector *x,
    const ContextVector *w, _Float16 *out, int rows, int columns, int depth, int channel) {
  __shared__ ContextTile panels[2];
  const int r0 = threadIdx.x / 16 * 4, c0 = threadIdx.x % 16 * 4;
  float acc[4][8] = {};
  context_stage<Paired>(context_load<Paired>(x, w, rows, depth, 0, channel), panels[0]);
  __syncthreads();
  for (int strip = 0; strip < depth / 32; ++strip) {
    ContextOperands next;
    if (strip + 1 < depth / 32)
      next = context_load<Paired>(x, w, rows, depth, strip + 1, channel);
    const ContextTile &sm = panels[strip & 1];
#pragma unroll 4
    for (int k = 0; k < 16; ++k) {
      F2 a[4], b[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        a[i] = sm.a[k][r0 + i];
        b[i] = sm.b[k][c0 + i];
        b[4 + i] = sm.b[k][64 + c0 + i];
      }
#pragma unroll
      for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c)
          acc[r][c] = dot(a[r], b[c], acc[r][c]);
    }
    if (strip + 1 < depth / 32) {
      context_stage<Paired>(next, panels[(strip + 1) & 1]);
      __syncthreads();
    }
  }
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    int row = blockIdx.y * 64 + r0 + r;
    if (row < rows) {
      auto *dst = (F4 *)(out + (size_t)row * columns + blockIdx.x * 128 + c0);
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const float *v = acc[r] + 4*c;
        dst[16*c] = {(_Float16)v[0], (_Float16)v[1], (_Float16)v[2], (_Float16)v[3]};
      }
    }
  }
}

__global__ __launch_bounds__(256, 2) void context_gemm(const ContextVector *x,
    const ContextVector *w, _Float16 *out, int rows, int columns, int depth) {
  context_product<false>(x, w, out, rows, columns, depth, blockIdx.x * 128);
}

// One block owns one query/head. Sixty-four independent online softmax
// accumulators stream the context ring and the noncausal eight-token block.
__device__ __noinline__ void attention_row(const F2 *q, const F2 *context_k, const F2 *context_v,
    const F2 *block_k, const F2 *block_v, _Float16 *out, int anchor, int job) {
  __shared__ float partial[4][130];
  int t = job / 32, head = job % 32, h = head / 4,
      tid = threadIdx.x;
  int lane = tid % 64, sub = tid % 4, group = tid / 4,
      begin = max(0, anchor + t - 2047), end = anchor + 8;
  F2 query[16];
#pragma unroll
  for (int d = 0; d < 16; ++d)
    query[d] = q[job * 64 + sub * 16 + d];
  float hi = -1e30f, den = 0.f, acc[32] = {};
  for (int first = begin; first < end; first += 64) {
    int s = first + group;
    const bool context = s < anchor;
    int slot = context ? s % 2048 : min(s - anchor, 7);
    const F2 *key =
        (context ? context_k : block_k) + (slot * 8 + h) * 64 + sub * 16;
    const F2 *val =
        (context ? context_v : block_v) + (slot * 8 + h) * 64 + sub * 16;
    float score = 0.f;
#pragma unroll
    for (int d = 0; d < 16; ++d)
      score = dot(query[d], key[d], score);
    score += __shfl_xor(score, 1);
    score += __shfl_xor(score, 2);
    if (s < end) {
      score *= 0.08838834764831845f;
      float mx = fmaxf(hi, score), old = expf(hi - mx), p = expf(score - mx);
      hi = mx;
      den = den * old + p;
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        F2 v = val[d];
        acc[2 * d] = acc[2 * d] * old + p * (float)v.x;
        acc[2 * d + 1] = acc[2 * d + 1] * old + p * (float)v.y;
      }
    }
  }
  float mx = hi;
  for (int d = 32; d; d >>= 1)
    mx = fmaxf(mx, __shfl_xor(mx, d));
  float corr = expf(hi - mx);
  den *= corr;
  for (int d = 32; d >= 4; d >>= 1)
    den += __shfl_down(den, d);
  if (!lane) {
    partial[tid / 64][128] = mx;
    partial[tid / 64][129] = den;
  }
#pragma unroll
  for (int c = 0; c < 32; ++c) {
    float v = acc[c] * corr;
    for (int d = 32; d >= 4; d >>= 1)
      v += __shfl_down(v, d);
    if (lane < 4)
      partial[tid / 64][sub * 32 + c] = v;
  }
  __syncthreads();
  if (tid < 128) {
    float global = -1e30f, num = 0.f, z = 0.f;
    for (int i = 0; i < 4; ++i)
      global = fmaxf(global, partial[i][128]);
    for (int i = 0; i < 4; ++i) {
      float s = expf(partial[i][128] - global);
      num += s * partial[i][tid];
      z += s * partial[i][129];
    }
    out[job * 128 + tid] = (_Float16)(num / z);
  }
}

__global__ void attention(const F2 *q, const F2 *context_k, const F2 *context_v,
                          const F2 *block_k, const F2 *block_v, _Float16 *out,
                          int anchor) {
  attention_row(q, context_k, context_v, block_k, block_v, out, anchor, blockIdx.x);
}

// Projected context rows contain all five layers. Normalize and rotate each
// key and install its value in the sliding cache in the same pass.
__device__ __forceinline__ void install_context_head(const _Float16 *kv, const _Float16 *norm,
    const float *cs, const float *sn, _Float16 *cache, int start, int group) {
  int lane = threadIdx.x % 64, h = group % 8, layer = group / 8 % 5,
      t = group / 40;
  const _Float16 *key = kv + ((t * 5 + layer) * 16 + h) * 128;
  float a = key[lane], b = key[64 + lane];
  float f = rsqrtf(wave_sum(a * a + b * b) / 128.f + 1e-6f);
  a = (_Float16)((a * f) * norm[layer * 128 + lane]);
  b = (_Float16)((b * f) * norm[layer * 128 + 64 + lane]);
  float c = cs[t * 64 + lane], s = sn[t * 64 + lane];
  _Float16 *dst =
      cache + ((layer * 2 * 2048 + (start + t) % 2048) * 8 + h) * 128;
  dst[lane] = (_Float16)(a * c - b * s);
  dst[64 + lane] = (_Float16)(b * c + a * s);
  dst[2048 * 8 * 128 + lane] = key[8 * 128 + lane];
  dst[2048 * 8 * 128 + 64 + lane] = key[8 * 128 + 64 + lane];
}

__global__ void install_context(const _Float16 *kv, const _Float16 *norm,
                                const float *cs, const float *sn,
                                _Float16 *cache, int start, int rows) {
  int group = blockIdx.x * 4 + threadIdx.x / 64;
  if (group < rows * 5 * 8)
    install_context_head(kv, norm, cs, sn, cache, start, group);
}

__device__ __forceinline__ void convolve_column(const _Float16 *x, const _Float16 *delta,
    const _Float16 *base, const _Float16 *residual, _Float16 *out, int t, int col) {
  int i = t * 2304 + col;
  int c = t * (4 * 144) + col / 16;
  float w0 = (float)base[col] + (float)delta[c];
  float v = w0 * (float)x[i];
  if (t)
    v += ((float)base[2304 + col] + (float)delta[c + 144]) * (float)x[i - 2304];
  _Float16 h = (_Float16)v;
  out[i] = residual ? (_Float16)(h + residual[i]) : h;
}

__global__ void convolve(const _Float16 *x, const _Float16 *delta,
                         const _Float16 *base, const _Float16 *residual,
                         _Float16 *out) {
  convolve_column(x, delta, base, residual, out, blockIdx.y, blockIdx.x * 256 + threadIdx.x);
}

// Each wave handles one head in the complete QKV projection. Keep the
// FP16 rounding boundary between head normalization and rotary embedding.
__device__ __forceinline__ void prepare_head(const _Float16 *qkv, const _Float16 *qw,
    const _Float16 *kw, const float *cs, const float *sn, _Float16 *out, int t, int head) {
  int lane = threadIdx.x % 64;
  const _Float16 *src = qkv + (t * 48 + head) * 128;
  if (head >= 40) {
    _Float16 *v = out + (8 * 40 + t * 8 + head - 40) * 128;
    v[lane] = src[lane];
    v[64 + lane] = src[64 + lane];
    return;
  }
  const _Float16 *norm = head < 32 ? qw : kw;
  _Float16 *dst =
      out + (head < 32 ? t * 32 + head : 8 * 32 + t * 8 + head - 32) * 128;
  float a = src[lane], b = src[64 + lane];
  float f = rsqrtf(wave_sum(a * a + b * b) / 128.f + 1e-6f);
  a = (_Float16)((a * f) * norm[lane]);
  b = (_Float16)((b * f) * norm[64 + lane]);
  float c = cs[t * 64 + lane], z = sn[t * 64 + lane];
  dst[lane] = (_Float16)(a * c - b * z);
  dst[64 + lane] = (_Float16)(b * c + a * z);
}

__global__ void prepare_qkv(const _Float16 *qkv, const _Float16 *qw,
                            const _Float16 *kw, const float *cs,
                            const float *sn, _Float16 *out) {
  prepare_head(qkv, qw, kw, cs, sn, out, blockIdx.x / 12, blockIdx.x % 12 * 4 + threadIdx.x / 64);
}

// An edge earns one accepted token and the suffix value only if it matches.
// Each 16-lane group chooses one predecessor's outgoing edge at this depth.
template <bool SharedAnchor = false>
__device__ __forceinline__ void finish_expected_prefix(const int64_t *ids, const float *probabilities,
                                int rows, int *table) {
  const int prev = threadIdx.x / 16, candidate = threadIdx.x % 16;
  __shared__ float suffix[2][16];
  __shared__ int winners[7][16];
  if (!candidate)
    suffix[rows & 1][prev] = 0.f;
  for (int t = rows - 1; t >= 0; --t) {
    __syncthreads();
    int predecessor = SharedAnchor && !t ? 0 : prev;
    float p = probabilities[(t * 16 + predecessor) * 16 + candidate];
    float value = p * (1.f + suffix[(t + 1) & 1][candidate]);
    float best = value;
    for (int d = 8; d; d >>= 1)
      best = fmaxf(best, __shfl_xor(best, d, 16));
    unsigned long long ballot = __ballot(value == best);
    int rank = __ffs((unsigned)(ballot >> (threadIdx.x & 48))) - 1;
    if (candidate == rank) {
      suffix[t & 1][prev] = best;
      int code = (int(ids[t * 16 + prev]) << 4) | rank | (int(rintf(255.f * p)) << 22);
      if constexpr (SharedAnchor)
        winners[t][prev] = code;
      else
        table[t * 16 + prev] = code;
    }
  }
  if constexpr (SharedAnchor) {
    // Pack the sparse winning lanes into aligned wave writes to the host slot.
    __syncthreads();
    if (threadIdx.x < rows * 16)
      table[threadIdx.x] = winners[prev][candidate];
  }
}

// One wave scores a 256-component predecessor/successor edge. The first
// product rounds to FP16 as in the reference selector, then sums in FP32.
template <bool ExportLattice = false, bool Confidence = false, bool ExportProbabilities = false,
          bool Finish = false>
__global__ void selector_edges(const int64_t *ids, const float *unary,
                               const F4 *pred, const F4 *succ, const F4 *proj,
                               int anchor_id, float cap, int *next,
                               float *probabilities = nullptr, unsigned *completed = nullptr) {
  const int t = blockIdx.y, prev = blockIdx.x;
  // All first-row predecessors are the same anchor token.
  if constexpr (Finish)
    if (!t && prev) return;
  const int candidate = threadIdx.x / 16, lane = threadIdx.x % 16;
  int pre = t ? ids[(t - 1) * 16 + prev] : anchor_id;
  int post = ids[t * 16 + candidate];
  float total = 0.f;
#pragma unroll
  for (int i = lane; i < 64; i += 16) {
    F4 h = pred[pre * 64 + i] * proj[t * 64 + i], v = succ[post * 64 + i];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      total += (float)h[j] * (float)v[j];
  }
  for (int d = 8; d; d >>= 1)
    total += __shfl_down(total, d, 16);
  __shared__ float scores[16];
  if (!lane)
    scores[candidate] = cap * tanhf((unary[t * 16 + candidate] + total) / cap);
  __syncthreads();
  if constexpr (ExportProbabilities) {
    if (threadIdx.x < 16) {
      float s = scores[threadIdx.x], peak = s;
      for (int d = 8; d; d >>= 1)
        peak = fmaxf(peak, __shfl_xor(peak, d, 16));
      float weight = expf(s - peak), mass = weight;
      for (int d = 8; d; d >>= 1)
        mass += __shfl_xor(mass, d, 16);
      probabilities[(t * 16 + prev) * 16 + threadIdx.x] = weight / mass;
    }
    if constexpr (Finish) {
      // Publish every probability row before the last workgroup reduces the
      // lattice. No other workgroup waits for work that has yet to run.
      __syncthreads();
      __shared__ bool last;
      if (!threadIdx.x) {
        unsigned expected = (gridDim.y - 1) * 16 + 1;
        last = __hip_atomic_fetch_add(completed, 1u, __ATOMIC_ACQ_REL,
                                      __HIP_MEMORY_SCOPE_AGENT) + 1 == expected;
        if (last)
          __hip_atomic_store(completed, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
      __syncthreads();
      if (last) {
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        finish_expected_prefix<true>(ids, probabilities, gridDim.y, next);
      }
    }
  } else if (!threadIdx.x) {
    int best = 0;
    for (int j = 1; j < 16; ++j)
      if (scores[j] > scores[best])
        best = j;
    if constexpr (ExportLattice) {
      int edge = (int(ids[t * 16 + prev]) << 4) | best;
      if constexpr (Confidence) {
        float mass = 0.f;
        for (int j = 0; j < 16; ++j)
          mass += expf(scores[j] - scores[best]);
        edge |= ((int)rintf(255.f / mass)) << 22;
      }
      next[t * 16 + prev] = edge;
    } else
      next[t * 16 + prev] = best;
  }
}

__global__ void expected_prefix(const int64_t *ids, const float *probabilities,
                                int rows, int *table) {
  finish_expected_prefix(ids, probabilities, rows, table);
}

__global__ void selector_path(const int64_t *ids, const int *next, int *out) {
  int j = 0;
  for (int t = 0; t < 7; ++t) {
    j = next[t * 16 + j];
    out[t] = ids[t * 16 + j];
  }
}
template <int Rows>
void launch_small(const void *x, const void *w, void *out, int m, int n, int k,
                  hipStream_t stream) {
  hipLaunchKernelGGL((small<Rows>), dim3((n + 7) / 8), dim3(256), 0, stream,
                     (const F4 *)x, (const F4 *)w, (_Float16 *)out, m, n, k);
}
} // namespace draft

extern "C" int ink_draft_linear(const void *x, const void *w, void *out, int m,
                                int n, int k, hipStream_t stream) {
  if (m < 1 || n < 1 || k % 64)
    return hipErrorInvalidValue;
  if (m == 1)
    draft::launch_small<1>(x, w, out, m, n, k, stream);
  else if (m == 2)
    draft::launch_small<2>(x, w, out, m, n, k, stream);
  else if (m <= 4)
    draft::launch_small<4>(x, w, out, m, n, k, stream);
  else if (m <= 8)
    draft::launch_small<8>(x, w, out, m, n, k, stream);
  else if (m >= 64 && n % 128 == 0)
    hipLaunchKernelGGL(draft::context_gemm, dim3(n / 128, (m + 63) / 64), dim3(256), 0,
                       stream, (const draft::ContextVector *)x, (const draft::ContextVector *)w,
                       (_Float16 *)out, m, n, k);
  else
    hipLaunchKernelGGL(draft::tiled, dim3((n + 63) / 64, (m + 15) / 16),
                       dim3(256), 0, stream, (const draft::F2 *)x,
                       (const draft::F2 *)w, (_Float16 *)out, m, n, k);
  return hipGetLastError();
}
extern "C" int ink_draft_attention(const void *q, const void *ck,
                                   const void *cv, const void *k, const void *v,
                                   void *out, int anchor, hipStream_t stream) {
  hipLaunchKernelGGL(draft::attention, dim3(8 * 32), dim3(256), 0, stream,
                     (const draft::F2 *)q, (const draft::F2 *)ck,
                     (const draft::F2 *)cv, (const draft::F2 *)k,
                     (const draft::F2 *)v, (_Float16 *)out, anchor);
  return hipGetLastError();
}

extern "C" int ink_draft_context(const void *kv, const void *norm,
                                 const void *cs, const void *sn, void *cache,
                                 int start, int rows, hipStream_t stream) {
  hipLaunchKernelGGL(draft::install_context, dim3(rows * 10), dim3(256), 0,
                     stream, (const _Float16 *)kv, (const _Float16 *)norm,
                     (const float *)cs, (const float *)sn, (_Float16 *)cache,
                     start, rows);
  return hipGetLastError();
}

extern "C" int ink_draft_conv(const void *x, const void *delta,
                              const void *base, const void *residual, void *out,
                              hipStream_t stream) {
  hipLaunchKernelGGL(draft::convolve, dim3(9, 8), dim3(256), 0, stream,
                     (const _Float16 *)x, (const _Float16 *)delta,
                     (const _Float16 *)base, (const _Float16 *)residual,
                     (_Float16 *)out);
  return hipGetLastError();
}

extern "C" int ink_draft_qkv(const void *qkv, const void *qw, const void *kw,
                             const void *cs, const void *sn, void *out,
                             hipStream_t stream) {
  hipLaunchKernelGGL(draft::prepare_qkv, dim3(8 * 12), dim3(256), 0, stream,
                     (const _Float16 *)qkv, (const _Float16 *)qw,
                     (const _Float16 *)kw, (const float *)cs, (const float *)sn,
                     (_Float16 *)out);
  return hipGetLastError();
}

extern "C" int ink_draft_select(const int64_t *ids, const float *scores,
                                const void *pred, const void *succ,
                                const void *projection, int anchor, float cap,
                                int *next, int *tokens, hipStream_t stream) {
  hipLaunchKernelGGL((draft::selector_edges<false>), dim3(16, 7), dim3(256), 0,
                     stream, ids, scores, (const draft::F4 *)pred,
                     (const draft::F4 *)succ, (const draft::F4 *)projection,
                     anchor, cap, next);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    return err;
  hipLaunchKernelGGL(draft::selector_path, dim3(1), dim3(1), 0, stream, ids,
                     next, tokens);
  return hipGetLastError();
}

extern "C" int ink_draft_lattice(const int64_t *ids, const float *scores,
                                 const void *pred, const void *succ,
                                 const void *projection, int anchor, float cap,
                                 int *table, hipStream_t stream) {
  hipLaunchKernelGGL((draft::selector_edges<true>), dim3(16, 7), dim3(256), 0,
                     stream, ids, scores, (const draft::F4 *)pred,
                     (const draft::F4 *)succ, (const draft::F4 *)projection,
                     anchor, cap, table);
  return hipGetLastError();
}

extern "C" int ink_draft_confidence(const int64_t *ids, const float *scores,
                                 const void *pred, const void *succ,
                                 const void *projection, int anchor, float cap,
                                 int *table, hipStream_t stream) {
  hipLaunchKernelGGL((draft::selector_edges<true, true>), dim3(16, 7), dim3(256), 0,
                     stream, ids, scores, (const draft::F4 *)pred,
                     (const draft::F4 *)succ, (const draft::F4 *)projection,
                     anchor, cap, table);
  return hipGetLastError();
}

extern "C" int ink_draft_expected_prefix(const int64_t *ids, const float *scores,
                                  const void *pred, const void *succ,
                                  const void *projection, int anchor, float cap,
                                  int rows, float *probabilities, int *table, hipStream_t stream) {
  if (rows < 1 || rows > 7)
    return hipErrorInvalidValue;
  hipLaunchKernelGGL((draft::selector_edges<false, false, true>), dim3(16, rows), dim3(256), 0,
                     stream, ids, scores, (const draft::F4 *)pred,
                     (const draft::F4 *)succ, (const draft::F4 *)projection,
                     anchor, cap, nullptr, probabilities);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    return err;
  hipLaunchKernelGGL(draft::expected_prefix, dim3(1), dim3(256), 0, stream,
                     ids, probabilities, rows, table);
  return hipGetLastError();
}

// One zero-initialized completion counter per stream. The last workgroup
// recycles it and publishes all rank/confidence records, including rank ties.
extern "C" int ink_draft_select_lattice(const int64_t *ids, const float *scores,
    const void *pred, const void *succ, const void *projection, int anchor, float cap,
    int rows, float *probabilities, int *table, unsigned *completed, hipStream_t stream) {
  if (rows < 1 || rows > 7 || !completed) return hipErrorInvalidValue;
  hipLaunchKernelGGL((draft::selector_edges<false, false, true, true>), dim3(16, rows),
                     dim3(256), 0, stream, ids, scores, (const draft::F4 *)pred,
                     (const draft::F4 *)succ, (const draft::F4 *)projection,
                     anchor, cap, table, probabilities, completed);
  return hipGetLastError();
}

#include "draft_block.h"
