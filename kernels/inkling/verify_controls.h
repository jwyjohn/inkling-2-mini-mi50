// Adjacent verification positions use the same 4608 input weights. Keep
// both original FP32 accumulator chains and reduce the four waves in order.
template <bool Grouped = false>
__device__ __noinline__ void
verify_control_down(const Inst &u, int tokens, float *partial,
                    const Inst *weights = nullptr) {
  const int tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
  const int pairs = (tokens + 1) / 2;
  for (int task = blockIdx.x; task < (Grouped ? 3 : 1) * pairs * 64;
       task += gridDim.x) {
    int matrix = Grouped ? task / (64 * pairs) : 0;
    int t = (task / 64 % pairs) * 2, output = task % 64;
    const void *weight;
    const float4 *input;
    float *result;
    if constexpr (Grouped) {
      input = (const float4 *)u.p[9] + matrix * tokens * 1152;
      weight = weights->p[matrix];
      result = (float *)u.p[9] + (3 * tokens * 2 * H + matrix * tokens * 64);
    } else {
      input = (const float4 *)u.p[1];
      weight = u.p[2];
      result = (float *)u.p[0];
    }
    const float4 *x = input + t * 1152;
    const float4 *x1 = input + min(t + 1, tokens - 1) * 1152;
    float a = 0.f, b = 0.f;
    for (int i = tid; i < 1152; i += 256) {
      float4 w = load_control_weight(weight, output * 1152 + i);
      float4 v = x[i], z = x1[i];
      a = fmaf(v.x, w.x, a); b = fmaf(z.x, w.x, b);
      a = fmaf(v.y, w.y, a); b = fmaf(z.y, w.y, b);
      a = fmaf(v.z, w.z, a); b = fmaf(z.z, w.z, b);
      a = fmaf(v.w, w.w, a); b = fmaf(z.w, w.w, b);
    }
    a = sum(a); b = sum(b);
    if (!lane) {
      partial[wave] = a;
      partial[4 + wave] = b;
    }
    __syncthreads();
    if (!tid) {
      result[t * 64 + output] =
          (partial[0] + partial[1]) + (partial[2] + partial[3]);
      if (t + 1 < tokens)
        result[(t + 1) * 64 + output] =
            (partial[4] + partial[5]) + (partial[6] + partial[7]);
    }
    __syncthreads();
  }
}

struct DecodeControlTile {
  alignas(16) float rows[2][H], partial[4][4];
  alignas(16) GateWords gates[8][256];
};

// Keep both normalized inputs local to the owner of the projection. A
// 256-thread reduction uses precisely the four waves used by norm_short.
__device__ __forceinline__ void prepare_decode_control(const float *x, const float *y,
                                                        DecodeControlTile &sm) {
  int tid = threadIdx.x;
  float v[H / 256], z[H / 256], sx = 0.f, sy = 0.f;
#pragma unroll
  for (int j = 0; j < H / 256; ++j) {
    v[j] = x[j * 256 + tid];
    z[j] = y[j * 256 + tid];
    sx = fmaf(v[j], v[j], sx);
    sy = fmaf(z[j], z[j], sy);
  }
  sx = sum(sx);
  sy = sum(sy);
  if (!(tid % 64)) {
    sm.partial[0][tid / 64] = sx;
    sm.partial[1][tid / 64] = sy;
  }
  __syncthreads();
  const float *a = sm.partial[0], *b = sm.partial[1];
  float ax = rsqrtf(((a[0] + a[1]) + (a[2] + a[3])) / H + 1e-6f);
  float ay = rsqrtf(((b[0] + b[1]) + (b[2] + b[3])) / H + 1e-6f);
#pragma unroll
  for (int j = 0; j < H / 256; ++j) {
    sm.rows[0][j * 256 + tid] = v[j] * ax;
    sm.rows[1][j * 256 + tid] = z[j] * ay;
  }
  __syncthreads();
}

template <int Channels>
__device__ __forceinline__ void control_outputs(const void *weight, float *output,
                                                 int first, DecodeControlTile &sm) {
  int tid = threadIdx.x;
  float acc[Channels] = {};
#pragma unroll
  for (int step = 0; step < (2 * H / 4 + 255) / 256; ++step) {
    int i = step * 256 + tid;
    if (i < 2 * H / 4) {
      float4 v = ((const float4 *)sm.rows)[i];
#pragma unroll
      for (int c = 0; c < Channels; ++c) {
        float4 w = load_control_weight(weight, (first + c) * (2 * H / 4) + i);
        acc[c] = fmaf(v.x, w.x, acc[c]);
        acc[c] = fmaf(v.y, w.y, acc[c]);
        acc[c] = fmaf(v.z, w.z, acc[c]);
        acc[c] = fmaf(v.w, w.w, acc[c]);
      }
    }
  }
#pragma unroll
  for (int c = 0; c < Channels; ++c) {
    float v = sum(acc[c]);
    if (!(tid % 64))
      sm.partial[c][tid / 64] = v;
  }
  __syncthreads();
  if (tid < Channels) {
    const float *p = sm.partial[tid];
    output[first + tid] = (p[0] + p[1]) + (p[2] + p[3]);
  }
}

template <bool Parallel, bool StageGates = false>
__device__ __noinline__ void decode_control_down(const Inst &u, const Inst *weights,
                                                 DecodeControlTile &sm, const Inst *blend = nullptr) {
  constexpr int matrices = Parallel ? 3 : 1, owners = 60 / matrices;
  constexpr int width = 64 / owners, extra = 64 % owners;
  // Interleave matrix owners so every complete CU round covers all three.
  for (int job = blockIdx.x; job < 60; job += gridDim.x) {
    int m = job % matrices, owner = job / matrices;
    auto *x = (const float *)u.p[Parallel ? 3 + m : 1];
    auto *y = (const float *)u.p[Parallel ? 6 + m : 3];
    const void *w = Parallel ? weights->p[m] : u.p[2];
    float *out = Parallel ? (float *)u.p[9] + 6 * H + m * 64 : (float *)u.p[0];
    prepare_decode_control(x, y, sm);
    if constexpr (StageGates) {
      constexpr int tiles = (H / 16) / owners;
      int first_tile = first_gate_tile<owners>(owner);
      auto *gates = (const GateWords *)(Parallel ? weights->p[3 + m] : blend->p[2]);
      bool extra_tile = owner >= owners - ((H / 16) % owners);
      auto buf = weight_buffer(gates + first_tile * 256, (tiles + int(extra_tile)) * 4096);
      fetch_contiguous<tiles * 1024>(buf, 0, sm.gates);
      if (extra_tile)
        fetch_contiguous<1024>(buf, tiles * 4096, sm.gates[tiles]);
    }
    int first = owner * width + min(owner, extra);
    if (owner < extra)
      control_outputs<width + 1>(w, out, first, sm);
    else
      control_outputs<width>(w, out, first, sm);
    if (job + gridDim.x < 60)
      __syncthreads();
  }
}
