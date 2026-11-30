// Fixed-width RMSNorm keeps an entire row in registers across the reduction.
// preserve the lane-wise accumulation order used by the generic Norm phase.
__device__ __noinline__ void norm_hidden(float *dst, const float *src,
                                         const float *weight, int lane) {
  float row[H / 64], ss = 0.f;
#pragma unroll
  for (int j = 0; j < H / 64; ++j) {
    float v = src[j * 64 + lane];
    row[j] = v;
    ss = fmaf(v, v, ss);
  }
  const float scale = rsqrtf(sum(ss) / H + 1e-6f);
#pragma unroll
  for (int j = 0; j < H / 64; ++j) {
    int i = j * 64 + lane;
    dst[i] = (row[j] * scale) * (weight ? weight[i] : 1.f);
  }
}

// Each half-wave owns one row and reads adjacent channel pairs. Its two
// square sums have the same FMA chains as adjacent lanes of norm_hidden.
__device__ __forceinline__ float pair_rms_inverse(float even, float odd) {
#pragma unroll
  for (int d = 16; d; d >>= 1) {
    even += __shfl_down(even, d, 32);
    odd += __shfl_down(odd, d, 32);
  }
  return rsqrtf(__shfl(even + odd, 0, 32) / H + 1e-6f);
}

template <bool Weighted>
__device__ __noinline__ void norm_paired_columns(float *dst, const float *input,
                                                 const float *weight, int rows) {
  const int wave = blockIdx.x * 4 + threadIdx.x / 64;
  const int half = (threadIdx.x % 64) / 32, lane = threadIdx.x % 32;
  for (int first = 2 * wave; first < rows; first += gridDim.x * 8) {
    const int row = min(first + half, rows - 1);
    const float2 *src = (const float2 *)(input + row * H) + lane;
    float2 values[H / 64];
    float even = 0.f, odd = 0.f;
#pragma unroll
    for (int j = 0; j < H / 64; ++j) {
      float2 v = src[j * 32];
      values[j] = v;
      even = fmaf(v.x, v.x, even);
      odd = fmaf(v.y, v.y, odd);
    }
    float scale = pair_rms_inverse(even, odd);
    if (first + half >= rows)
      continue;
    float2 *out = (float2 *)(dst + row * H) + lane;
#pragma unroll
    for (int j = 0; j < H / 64; ++j) {
      float2 v = values[j];
      v.x *= scale;
      v.y *= scale;
      if constexpr (Weighted) {
        float2 w = ((const float2 *)weight)[32 * j + lane];
        v.x *= w.x;
        v.y *= w.y;
      }
      out[32 * j] = v;
    }
  }
}

// One half-wave normalizes one row. Neighboring lanes form the four INT8
// coefficients of a dot-product word. Eight rows transpose together before
// the coalesced write into the same M64 layout as the input projection.
__device__ __noinline__ void norm_projection_panel(const Inst &u, int rows,
    int (&panel)[H / 4][8]) {
  const int tid = threadIdx.x, row_lane = tid % 32, r = tid / 32;
  const auto *weight = (const float2 *)u.p[2];
  for (int base = blockIdx.x * 8; base < rows; base += gridDim.x * 8) {
    int row = min(base + r, rows - 1);
    const auto *input = (const float2 *)u.p[1] + row * (H / 2);
    float2 values[H / 64];
    float even = 0.f, odd = 0.f;
#pragma unroll
    for (int j = 0; j < H / 64; ++j) {
      float2 v = input[32 * j + row_lane];
      values[j] = v;
      even = fmaf(v.x, v.x, even);
      odd = fmaf(v.y, v.y, odd);
    }
    float inverse = pair_rms_inverse(even, odd), peak = 0.f;
#pragma unroll
    for (int j = 0; j < H / 64; ++j) {
      float2 w = weight[32 * j + row_lane];
      float2 v = values[j];
      v.x = (v.x * inverse) * w.x;
      v.y = (v.y * inverse) * w.y;
      values[j] = v;
      peak = fmaxf(peak, fmaxf(fabsf(v.x), fabsf(v.y)));
    }
#pragma unroll
    for (int delta = 16; delta; delta >>= 1)
      peak = fmaxf(peak, __shfl_xor(peak, delta, 32));
    float scale = peak > 0.f ? peak / 127.f : 1.f;
    double reciprocal = 1.0 / double(scale);
    int *dst = (int *)u.p[4] + (base / 64) * (H / 128) * 33 * 64 + base % 64;
    if (row_lane < H / 128)
      ((float *)dst)[(row_lane * 33 + 32) * 64 + r] = scale;
#pragma unroll
    for (int j = 0; j < H / 64; ++j) {
      float2 v = values[j];
      unsigned pair = uint8_t(quantize_i8(row_quotient(v.x, reciprocal))) |
                      (unsigned(uint8_t(quantize_i8(row_quotient(v.y, reciprocal)))) << 8);
      unsigned next = __shfl_down(pair, 1, 32);
      if (!(row_lane & 1))
        panel[j * 16 + row_lane / 2][r] = pair | (next << 16);
    }
    __syncthreads();
    for (int i = tid; i < H / 4 * 8; i += 256) {
      int word = i / 8;
      dst[(word + word / 32) * 64 + i % 8] = panel[word][i % 8];
    }
    __syncthreads();
  }
}

// At decode batch sizes a single wave per row leaves the other waves idle.
// Cover all 2304 channels with nine aligned reads per thread and one CTA sum.
template <bool Pack = false>
__device__ __noinline__ void norm_short(float *dst, const float *src,
                                        const float *weight, float *partial,
                                        int *packed = nullptr) {
  const int tid = threadIdx.x;
  float row[9], ss = 0.f;
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    row[i] = src[i * 256 + tid];
    ss = fmaf(row[i], row[i], ss);
  }
  ss = sum(ss);
  if (!(tid % 64))
    partial[tid / 64] = ss;
  __syncthreads();
  const float scale = rsqrtf(
      ((partial[0] + partial[1]) + (partial[2] + partial[3])) / H + 1e-6f);
  float peak = 0.f;
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    const int col = i * 256 + tid;
    row[i] = (row[i] * scale) * (weight ? weight[col] : 1.f);
    dst[col] = row[i];
    if constexpr (Pack)
      peak = fmaxf(peak, fabsf(row[i]));
  }
  if constexpr (Pack) {
    peak = maximum(peak);
    if (!(tid % 64))
      partial[4 + tid / 64] = peak;
    __syncthreads();
    peak = fmaxf(fmaxf(partial[4], partial[5]), fmaxf(partial[6], partial[7]));
    float step = peak > 0.f ? peak / 127.f : 1.f;
    if (!tid)
      ((float *)packed)[H / 4] = step;
#pragma unroll
    for (int i = 0; i < 9; ++i)
      ((int8_t *)packed)[i * 256 + tid] = quantize_i8(row[i] / step);
  }
  __syncthreads();
}

// Four cross-pass queries share the same two normalized residual streams.
// Each wave keeps its query's two scores and writes one output message.
template <bool Single = false>
__device__ __noinline__ void bank_mix(const Inst &u, int tokens,
                                      float *streams, int first = 0) {
  const int tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
  const float *q = (const float *)u.p[6 + wave];
  for (int t = Single ? first : blockIdx.x; t < tokens; t += gridDim.x) {
    for (int i = tid; i < H; i += 256) {
      streams[i] = ((const float *)u.p[4])[t * H + i];
      streams[H + i] = ((const float *)u.p[5])[t * H + i];
    }
    __syncthreads();
    float a = 0.f, b = 0.f;
#pragma unroll 4
    for (int i = lane; i < H; i += 64) {
      float query = q[i];
      a = fmaf(streams[i], query, a);
      b = fmaf(streams[H + i], query, b);
    }
    a = sum(a) / 48.f;
    b = sum(b) / 48.f;
    float hi = fmaxf(a, b), pa = expf(a - hi), pb = expf(b - hi);
    float *dst = (float *)u.p[wave] + t * H;
#pragma unroll 4
    for (int i = lane; i < H; i += 64)
      dst[i] = fmaf(pb, streams[H + i], pa * streams[i]) / (pa + pb);
    __syncthreads();
  }
}

using Float4 = float __attribute__((ext_vector_type(4)));

// Stage whole cache lines and use the same scalar lane-order reduction as
// BankMix. Each wave then writes four adjacent output channels per lane.
__device__ __noinline__ void bank_mix_prefill(const Inst &u, int tokens, float *streams) {
  const int tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
  Float4 *left = (Float4 *)streams, *right = (Float4 *)(streams + H);
  const Float4 *x = (const Float4 *)u.p[4], *y = (const Float4 *)u.p[5];
  const float *q = (const float *)u.p[6 + wave];
  float query[H / 64];
#pragma unroll
  for (int j = 0; j < H / 64; ++j)
    query[j] = q[j * 64 + lane];
  for (int t = blockIdx.x; t < tokens; t += gridDim.x) {
    int offset = t * (H / 4);
    for (int i = tid; i < H / 4; i += 256) {
      left[i] = x[offset + i];
      right[i] = y[offset + i];
    }
    __syncthreads();
    float a = 0.f, b = 0.f;
#pragma unroll
    for (int j = 0; j < H / 64; ++j) {
      a = fmaf(streams[j * 64 + lane], query[j], a);
      b = fmaf(streams[H + j * 64 + lane], query[j], b);
    }
    a = sum(a) / 48.f;
    b = sum(b) / 48.f;
    float hi = fmaxf(a, b), pa = expf(a - hi), pb = expf(b - hi);
    Float4 *dst = (Float4 *)u.p[wave] + offset;
#pragma unroll
    for (int j = 0; j < H / 256; ++j) {
      int i = j * 64 + lane;
      Float4 x = left[i], y = right[i], v;
#pragma unroll
      for (int c = 0; c < 4; ++c)
        v[c] = fmaf(pb, y[c], pa * x[c]) / (pa + pb);
      dst[i] = v;
    }
    __syncthreads();
  }
}

template <int Kept> struct MixStorage {
  alignas(16) float stream[Kept][H];
  float scores[5];
};

using MixTile = MixStorage<5>;

// Preserve each wave's original FP32 dot-product order. The same normalized
// streams are needed again after softmax, so keep them on chip for that pass.
template <int Count, int Kept>
__device__ __noinline__ void mix_prefill(const Inst &u, int tokens,
                                         MixStorage<Kept> &sm, int first = 0) {
  const int tid = threadIdx.x, lane = tid % 64;
  const float *q = (const float *)u.p[1];
  for (int t = first + blockIdx.x; t < tokens; t += gridDim.x) {
    for (int i = tid; i < min(Count, Kept) * (H / 4); i += 256) {
      int z = i / (H / 4), col = i % (H / 4);
      ((Float4 *)sm.stream[z])[col] =
          ((const Float4 *)u.p[2 + z])[t * (H / 4) + col];
    }
    __syncthreads();
    for (int z = tid / 64; z < Count; z += 4) {
      float score = 0.f;
#pragma unroll 4
      for (int i = lane; i < H; i += 64)
        score = fmaf(z < Kept ? sm.stream[z][i]
                              : ((const float *)u.p[2 + z])[t * H + i],
                     q[i], score);
      score = sum(score) / 48.f;
      if (!lane)
        sm.scores[z] = score;
    }
    __syncthreads();
    float hi = sm.scores[0], prob[Count], den = 0.f;
#pragma unroll
    for (int z = 1; z < Count; ++z)
      hi = fmaxf(hi, sm.scores[z]);
#pragma unroll
    for (int z = 0; z < Count; ++z) {
      prob[z] = expf(sm.scores[z] - hi);
      den += prob[z];
    }
    const bool fused = u.op == MixNorm;
    Float4 *dst = (Float4 *)u.p[0] + t * (H / 4);
    Float4 *mixed = fused ? (Float4 *)sm.stream[0] : dst;
    for (int i = tid; i < H / 4; i += 256) {
      Float4 values = {};
#pragma unroll
      for (int z = 0; z < Count; ++z)
        values += prob[z] *
                  (z < Kept ? ((const Float4 *)sm.stream[z])[i]
                            : ((const Float4 *)u.p[2 + z])[t * (H / 4) + i]);
      mixed[i] = values / den;
    }
    if (fused) {
      // Reuse the first stream after mixing its final element. Wave zero
      // follows norm_hidden's 36 FMAs and wave reduction in the same order.
      __syncthreads();
      if (tid < 64) {
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < H / 64; ++j) {
          float v = sm.stream[0][64 * j + lane];
          ss = fmaf(v, v, ss);
        }
        float scale = rsqrtf(sum(ss) / H + 1e-6f);
        if (!tid)
          sm.scores[0] = scale;
      }
      __syncthreads();
      const Float4 *weight = (const Float4 *)u.p[Count + 2];
      for (int i = tid; i < H / 4; i += 256) {
        Float4 v = mixed[i] * sm.scores[0];
        dst[i] = weight ? v * weight[i] : v;
      }
    }
    __syncthreads();
  }
}

// Verification rows stage their normalized residual streams once. Each wave
// scores one stream in the original lane order. Keep the mixed row in VGPRs
// when the next operation is RMSNorm, using its original four-wave reduction.
template <int Count, bool Single = false>
__device__ __noinline__ void mix_short(const Inst &u, int tokens, MixTile &sm, int first = 0) {
  const int tid = threadIdx.x, lane = tid % 64;
  const float *query = (const float *)u.p[1];
  const float *weight = u.op == MixNorm ? (const float *)u.p[Count + 2] : nullptr;
  for (int t = Single ? first : blockIdx.x; t < tokens; t += gridDim.x) {
    if constexpr (!Single) {
      for (int i = tid; i < Count * (H / 4); i += 256) {
        int z = i / (H / 4), offset = i % (H / 4);
        ((Float4 *)sm.stream[z])[offset] =
            ((const Float4 *)u.p[2 + z])[t * (H / 4) + offset];
      }
      __syncthreads();
    }
    for (int z = tid / 64; z < Count; z += 4) {
      float score = 0.f;
#pragma unroll
      for (int j = 0; j < H / 64; ++j) {
        int col = j * 64 + lane;
        float v;
        if constexpr (Single) {
          // The wave scoring this stream also stages it for the weighted sum.
          v = ((const float *)u.p[2 + z])[t * H + col];
          sm.stream[z][col] = v;
        } else {
          v = sm.stream[z][col];
        }
        score = fmaf(v, query[col], score);
      }
      score = sum(score) / 48.f;
      if (!lane)
        sm.scores[z] = score;
    }
    __syncthreads();
    float hi = sm.scores[0], prob[Count], den = 0.f;
#pragma unroll
    for (int z = 1; z < Count; ++z)
      hi = fmaxf(hi, sm.scores[z]);
#pragma unroll
    for (int z = 0; z < Count; ++z) {
      prob[z] = expf(sm.scores[z] - hi);
      den += prob[z];
    }
    float row[H / 256], ss = 0.f;
#pragma unroll
    for (int j = 0; j < H / 256; ++j) {
      float mixed = 0.f;
#pragma unroll
      for (int z = 0; z < Count; ++z)
        mixed = fmaf(prob[z], sm.stream[z][j * 256 + tid], mixed);
      row[j] = mixed / den;
      ss = fmaf(row[j], row[j], ss);
    }
    float scale = 1.f;
    if (u.op == MixNorm) {
      float *partial = sm.stream[0];
      // The other waves are still consuming the source vectors.
      __syncthreads();
      ss = sum(ss);
      if (!lane)
        partial[tid / 64] = ss;
      __syncthreads();
      scale = rsqrtf(((partial[0] + partial[1]) + (partial[2] + partial[3])) /
                         H + 1e-6f);
    }
#pragma unroll
    for (int j = 0; j < H / 256; ++j) {
      int col = j * 256 + tid;
      ((float *)u.p[0])[t * H + col] =
          (row[j] * scale) * (weight ? weight[col] : 1.f);
    }
    __syncthreads();
  }
}

// Preserve the rounding boundary between convolution scaling and residual add.
__device__ __forceinline__ float conv_result(float acc, float scale,
                                             const float *residual, int offset) {
  float value = __fmul_rn(acc, scale);
  return residual ? value + residual[offset] : value;
}

// Keep three preceding input rows in registers as the four-tap causal
// convolution advances. A time tile reads its channel weights once.
template <bool Dynamic>
__device__ __noinline__ void
conv_prefill(const Inst &u, int tokens, const int64_t *positions, bool commit,
             int first_row = 0) {
  constexpr int span = 16;
  const int n = u.n, tiles = (n + 255) / 256;
  const float *x = (const float *)u.p[1], *w = (const float *)u.p[2];
  const float *ring = (const float *)u.p[3], *delta = (const float *)u.p[4];
  for (int task = blockIdx.x; task < ((tokens - first_row + span - 1) / span) * tiles;
       task += gridDim.x) {
    int t0 = first_row + (task / tiles) * span, c = (task % tiles) * 256 + threadIdx.x;
    if (c >= n)
      continue;
    float taps[4], prev[3];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      taps[j] = Dynamic ? w[j * n + c] : w[4 * c + 3 - j];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      int t = t0 - j - 1;
      prev[j] = t >= 0               ? x[t * n + c]
                : positions[0] >= -t ? ring[((positions[0] + t) % u.k) * n + c]
                                     : 0.f;
    }
    for (int t = t0; t < min(t0 + span, tokens); ++t) {
      float current = x[t * n + c], acc = current;
      float weight[4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        weight[j] =
            Dynamic ? taps[j] + delta[t * 32 + c / 128 * 4 + j] : taps[j];
      acc = fmaf(current, weight[0], acc);
#pragma unroll
      for (int j = 0; j < 3; ++j)
        acc = fmaf(prev[j], weight[j + 1], acc);
      ((float *)u.p[0])[t * n + c] =
          conv_result(acc, Dynamic ? 1.f / 3.f : 0.4472135955f,
                      (const float *)u.p[5], t * n + c);
      prev[2] = prev[1];
      prev[1] = prev[0];
      prev[0] = current;
    }
    // Only the first time tile reads history for this channel. Let its
    // owner write the tail after consuming the old ring, including on wrap.
    if (commit && t0 == first_row) {
      for (int t = max(0, tokens - u.k); t < tokens; ++t)
        ((float *)u.p[3])[(positions[t] % u.k) * n + c] = x[t * n + c];
    }
  }
}
