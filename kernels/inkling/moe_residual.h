// All eight expert outputs belong to this token. Keep the route order of
// Combine and the four FMAs of the causal convolution.
__device__ __forceinline__ float combine_channel(const float *x, int row, int c, int pitch = H) {
  const float *src = x + (size_t)row * 8 * pitch + c;
  float v = 0.f;
#pragma unroll
  for (int z = 0; z < 8; ++z)
    v += src[z * pitch];
  return v;
}

__device__ __forceinline__ float moe_residual_value(
    float current, float prev1, float prev2, float prev3, float4 taps, float residual) {
  float v = fmaf(current, taps.w, current);
  v = fmaf(prev1, taps.z, v);
  v = fmaf(prev2, taps.y, v);
  v = fmaf(prev3, taps.x, v);
  // ConvState rounds its FP32 output before Add consumes it. Force the same
  // instruction boundary even when the two operations now share registers.
  float scaled;
  asm("v_mul_f32 %0, %1, %2" : "=v"(scaled) : "v"(v), "s"(0.4472135955f));
  return residual + scaled;
}

// Sampled compact prefill needs the last result and the three ring entries
// that the following token will read. All four taps lie inside this chunk.
__device__ __noinline__ void moe_residual_last(const Inst &u, int rows, const int64_t *pos,
                                              int start = 0, int channels = H) {
  int channel = blockIdx.x * blockDim.x + threadIdx.x;
  if (channel >= channels) return;
  channel += start;
  const int last = rows - 1;
  const float *experts = (const float *)u.p[1];
  float sums[4];
#pragma unroll
  for (int lag = 0; lag < 4; ++lag) {
    sums[lag] = combine_channel(experts, last - lag, channel - start, channels);
    if (lag < 3)
      ((float *)u.p[3])[(pos[last - lag] % 3) * H + channel] = sums[lag];
  }
  int offset = last * H + channel;
  ((float *)u.p[0])[offset] = moe_residual_value(sums[0], sums[1], sums[2], sums[3],
      ((const float4 *)u.p[2])[channel], ((const float *)u.p[4])[offset]);
}

// A discarded prompt chunk exports only the three unconvolved expert sums.
__device__ __noinline__ void moe_commit_history(const Inst &u, int rows, const int64_t *positions,
                                                int start = 0, int channels = H) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= channels) return;
#pragma unroll
  for (int lag = 1; lag <= 3; ++lag) {
    int row = rows - lag;
    float value = combine_channel((const float *)u.p[1], row, col, channels);
    ((float *)u.p[3])[(positions[row] % 3) * H + start + col] = value;
  }
}

struct MoeHistory {
  float current[8][32], prefix[3][32];
};

// In a single-token step each output channel owns its convolution ring.
__device__ __noinline__ void moe_residual_decode(const Inst &u, int position) {
  if (blockIdx.x >= H / 64 || threadIdx.x >= 64)
    return;
  int c = blockIdx.x * 64 + threadIdx.x;
  float *ring = (float *)u.p[3];
  float prev[3];
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    int p = position - j - 1;
    prev[j] = p >= 0 ? ring[(p % u.k) * H + c] : 0.f;
  }
  float v = combine_channel((const float *)u.p[1], 0, c);
  ((float *)u.p[0])[c] = moe_residual_value(v, prev[0], prev[1], prev[2],
      ((const float4 *)u.p[2])[c], ((const float *)u.p[4])[c]);
  ring[(position % u.k) * H + c] = v;
}

__device__ __noinline__ void moe_residual_short(
    const Inst &u, int tokens, const int64_t *pos, MoeHistory &sm) {
  int slot = threadIdx.x / 32, lane = threadIdx.x % 32;
  const float *x = (const float *)u.p[1], *res = (const float *)u.p[4];
  float *ring = (float *)u.p[3];
  for (int group = blockIdx.x; group < H / 32; group += gridDim.x) {
    int c = group * 32 + lane;
    if (slot < 3) {
      int p = pos[0] - slot - 1;
      sm.prefix[slot][lane] = p >= 0 ? ring[(p % u.k) * H + c] : 0.f;
    }
    if (slot < tokens)
      sm.current[slot][lane] = combine_channel(x, slot, c);
    __syncthreads();
    if (slot < tokens) {
      float prev[3];
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        int i = slot - j - 1;
        prev[j] = i >= 0 ? sm.current[i][lane] : sm.prefix[-i - 1][lane];
      }
      float v = sm.current[slot][lane];
      ((float *)u.p[0])[slot * H + c] = moe_residual_value(
          v, prev[0], prev[1], prev[2], ((const float4 *)u.p[2])[c], res[slot * H + c]);
      if (slot >= tokens - u.k)
        ring[(pos[slot] % u.k) * H + c] = v;
    }
    __syncthreads();
  }
}

__device__ __noinline__ void moe_residual_prefill(
    const Inst &u, int tokens, const int64_t *pos) {
  constexpr int span = 16, groups = H / 256;
  const float *x = (const float *)u.p[1], *res = (const float *)u.p[4];
  float *ring = (float *)u.p[3];
  for (int task = blockIdx.x; task < (tokens + span - 1) / span * groups;
       task += gridDim.x) {
    int t0 = task / groups * span, c = task % groups * 256 + threadIdx.x;
    float prev[3];
    float4 taps = ((const float4 *)u.p[2])[c];
#pragma unroll
    for (int lag = 0; lag < 3; ++lag) {
      int r = t0 - lag - 1;
      prev[lag] = r >= 0 ? combine_channel(x, r, c) :
          pos[0] + r >= 0 ? ring[((pos[0] + r) % u.k) * H + c] : 0.f;
    }
    for (int t = t0; t < min(tokens, t0 + span); ++t) {
      float cur = combine_channel(x, t, c);
      ((float *)u.p[0])[t * H + c] =
          moe_residual_value(cur, prev[0], prev[1], prev[2], taps, res[t * H + c]);
      prev[2] = prev[1];
      prev[1] = prev[0];
      prev[0] = cur;
      if (!t0 && t >= tokens - u.k)
        ring[(pos[t] % u.k) * H + c] = cur;
    }
    // The first time tile owns the history read and all writes to this ring.
    if (!t0)
      for (int t = max(span, tokens - u.k); t < tokens; ++t)
        ring[(pos[t] % u.k) * H + c] = combine_channel(x, t, c);
  }
}

// Each 16-lane group reads 64 neighboring channels of a single token.
// Preserve the route additions in FP32. Thirty-two consecutive token sums
// share one LDS tile so the four convolution operands need no repeated HBM
// reads inside the tile.
using MoeFour = float __attribute__((ext_vector_type(4)));
struct PrefillMoeHistory {
  MoeFour row[35][16];
};
__device__ __forceinline__ MoeFour combine_four(const MoeFour *src, int row, int group, int pitch) {
  MoeFour value = {};
#pragma unroll
  for (int route = 0; route < 8; ++route)
    value += src[((size_t)row * 8 + route) * (pitch / 4) + group];
  return value;
}
__device__ __noinline__ void moe_residual_tiled(const Inst &u, int tokens,
    const int64_t *pos, PrefillMoeHistory &sm, int first_row, int start = 0, int channels = H) {
  constexpr int span = 32, width = 64;
  const int tid = threadIdx.x, time_lane = tid / 16, channel_lane = tid % 16;
  const auto *x = (const MoeFour *)u.p[1], *res = (const MoeFour *)u.p[4];
  auto *out = (MoeFour *)u.p[0], *ring = (MoeFour *)u.p[3];
  for (int task = blockIdx.x; task < ((tokens - first_row + span - 1) / span) * (channels / width);
       task += gridDim.x) {
    int first = first_row + task / (channels / width) * span;
    int group = task % (channels / width) * 16 + channel_lane, c = start / 4 + group;
    if (time_lane < 3) {
      int t = first + time_lane - 3;
      int position = (int)pos[0] + t;
      sm.row[time_lane][channel_lane] = t >= 0 ? combine_four(x, t, group, channels)
          : position >= 0 ? ring[(position % u.k) * (H / 4) + c] : MoeFour{};
    }
#pragma unroll
    for (int r = 0; r < span; r += 16) {
      int t = first + r + time_lane;
      if (t < tokens)
        sm.row[3 + r + time_lane][channel_lane] = combine_four(x, t, group, channels);
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < span; r += 16) {
      int t = first + r + time_lane;
      if (t < tokens) {
        int local = 3 + r + time_lane;
        MoeFour current = sm.row[local][channel_lane], result;
        MoeFour p1 = sm.row[local - 1][channel_lane], p2 = sm.row[local - 2][channel_lane];
        MoeFour p3 = sm.row[local - 3][channel_lane], residual = res[t * (H / 4) + c];
#pragma unroll
        for (int i = 0; i < 4; ++i)
          result[i] = moe_residual_value(current[i], p1[i], p2[i], p3[i],
              ((const float4 *)u.p[2])[4 * c + i], residual[i]);
        out[t * (H / 4) + c] = result;
      }
    }
    // Only the first time tile reads the old ring. It also owns the writes,
    // including when a later block wraps over those same physical entries.
    if (first == first_row)
      for (int t = max(0, tokens - u.k) + time_lane; t < tokens; t += 16)
        ring[(pos[t] % u.k) * (H / 4) + c] = t >= first && t < first + span ? sm.row[t - first + 3][channel_lane] : combine_four(x, t, group, channels);
    __syncthreads();
  }
}
