// Each decode workgroup completes the full-depth INT32 dots for its output
// channels. The quantized input row is shared by its four waves.
namespace decode_projection {
struct Tile {
  alignas(16) int input[output_projection::words];
  int partial[4][128];
  float maxima[4];
};

__device__ __forceinline__ float quantize_input(const float4 *src, Tile &sm) {
  constexpr int words = H / 4, visits = (words + 255) / 256;
  int tid = threadIdx.x;
  float4 v[visits];
  float peak = 0.f;
#pragma unroll
  for (int s = 0; s < visits; ++s) {
    int i = s * 256 + tid;
    v[s] = i < words ? src[i] : make_float4(0,0,0,0);
    peak = fmaxf(peak, output_projection::magnitude(v[s]));
  }
  peak = maximum(peak);
  if (!(tid % 64))
    sm.maxima[tid / 64] = peak;
  __syncthreads();
  float mx = fmaxf(fmaxf(sm.maxima[0],sm.maxima[1]),fmaxf(sm.maxima[2],sm.maxima[3]));
  float scale = mx > 0.f ? mx / 127.f : 1.f;
#pragma unroll
  for (int s = 0; s < visits; ++s) {
    int i = s * 256 + tid;
    if (i < words) {
      float4 a = v[s];
      sm.input[i] = pack_i8(a.x / scale, a.y / scale, a.z / scale, a.w / scale);
    }
  }
  __syncthreads();
  return scale;
}

// Cover the first sixty N128 panels once, then divide the remaining seven
// panels across fifty-six workgroups. Both sizes reduce the full INT32 dot
// before applying the activation and weight scales.
template <int Columns, bool LocalOutput = false>
__device__ __forceinline__ void project_panel(const Inst &u, const Inst &weights,
    int panel, int start, Tile &sm, float &scale, int &previous_src) {
  constexpr int lanes = Columns / 4, stripes = 256 / lanes;
  constexpr int words = H / 4, steps = words / stripes;
  constexpr int burst = Columns == 128 ? 6 : 9;
  static_assert(words % stripes == 0 && steps % burst == 0);
  int tid = threadIdx.x, stripe = tid / lanes, col = (tid % lanes) * 4;
  int matrix = projection::matrix(panel), tile = panel - projection::first(matrix);
  int src = projection::input_id(matrix, u.mode);
  if (src != previous_src) {
    if ((uintptr_t)u.p[9] & (1u << src)) {
      const int *packed = (const int *)u.p[5 + src];
      scale = ((const float *)packed)[H / 4];
      if (tid < H / 16)
        ((WeightWords *)sm.input)[tid] = ((const WeightWords *)packed)[tid];
      __syncthreads();
    } else {
      scale = quantize_input((const float4 *)u.p[5 + src], sm);
    }
    previous_src = src;
  }
  const int *w = (const int *)weights.p[2 * matrix] + tile * words * 128;
  auto descriptor = weight_buffer(w, words * 128 * 4);
  int offset = (stripe * 128 + start + col) * 4;
  WeightWords acc = {};
#pragma unroll 1
  for (int base = 0; base < steps; base += burst) {
    WeightWords v[burst];
    int q[burst];
#pragma unroll
    for (int j = 0; j < burst; ++j) {
      v[j] = raw_load4(descriptor, offset, (base + j) * stripes * 128 * 4, 0);
      q[j] = sm.input[(base + j) * stripes + stripe];
    }
#pragma unroll
    for (int j = 0; j < burst; ++j)
#pragma unroll
      for (int c = 0; c < 4; ++c)
        acc[c] = __builtin_amdgcn_sdot4(q[j], v[j][c], acc[c], false);
  }
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    int v = acc[c];
#pragma unroll
    for (int d = 32; d >= lanes; d /= 2)
      v += __shfl_down(v, d);
    if (tid % 64 < lanes)
      sm.partial[tid / 64][col + c] = v;
  }
  __syncthreads();
  if (tid < Columns) {
    int channel = tile * 128 + start + tid;
    int v = (sm.partial[0][tid] + sm.partial[1][tid]) +
            (sm.partial[2][tid] + sm.partial[3][tid]);
    const half_t *sw = (const half_t *)weights.p[2 * matrix + 1];
    float value = float(v) * (scale * __half2float(sw[channel]));
    if constexpr (LocalOutput)
      sm.partial[0][tid] = __float_as_int(value);
    else
      ((float *)u.p[matrix])[channel] = value;
  }
  __syncthreads();
}

__device__ __noinline__ void project(const Inst &u, const Inst &weights, Tile &sm) {
  static_assert(projection::tiles == 67);
  float scale = 1.f;
  int previous_src = -1;
  for (int panel = blockIdx.x; panel < 60; panel += gridDim.x)
    project_panel<128>(u, weights, panel, 0, sm, scale, previous_src);
  for (int job = blockIdx.x; job < 7 * 8; job += gridDim.x)
    project_panel<16>(u, weights, 60 + job / 8, (job % 8) * 16, sm, scale, previous_src);
}
// The gate is first consumed after attention. Its last seven panels can
// proceed independently of KV cache writes, query clipping and relative bias.
__device__ __noinline__ void project_final_gate(const Inst &u, const Inst &weights, Tile &sm) {
  float scale = 1.f;
  int source = -1, job = blockIdx.x - 32;
  project_panel<32>(u, weights, 60 + job / 4, (job % 4) * 32, sm, scale, source);
}
using Triple = int __attribute__((ext_vector_type(3)));
__device__ Triple raw_load3(BufferDescriptor, int, int, int)
    __asm("llvm.amdgcn.raw.buffer.load.v3i32");

// The owner of an output channel also owns its convolution history.
__device__ __forceinline__ void store_output(const Inst &u, int position,
                                             int channel, float value) {
  auto *ring = (float *)u.p[5];
  const float4 taps = ((const float4 *)u.p[4])[channel];
  int span = u.mode, slot = position % span, prev = slot;
  float x[3];
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    prev = prev ? prev - 1 : span - 1;
    x[i] = position > i ? ring[prev * H + channel] : 0.f;
  }
  float sum = fmaf(value, taps.w, value);
  sum = fmaf(x[0], taps.z, sum);
  sum = fmaf(x[1], taps.y, sum);
  sum = fmaf(x[2], taps.x, sum);
  ((float *)u.p[0])[channel] = conv_result(sum, 0.4472135955f,
                                           (const float *)u.p[6], channel);
  ring[slot * H + channel] = value;
}

// Each half head has already published its maximum after applying the gate.
__device__ __forceinline__ float pack_merged_row(const Inst &u, Tile &sm) {
  int lane = threadIdx.x % 64;
  float peak = maximum(lane < 48 ? ((const float *)u.p[8])[lane] : 0.f);
  float scale = peak > 0.f ? peak / 127.f : 1.f;
  const float4 *input = (const float4 *)u.p[1];
#pragma unroll
  for (int j = 0; j < output_projection::words / 256; ++j) {
    int i = j * 256 + threadIdx.x;
    sm.input[i] = output_projection::pack4(input[i], 1.f / scale);
  }
  return scale;
}

template <int Width>
__device__ __forceinline__ void output_channels(const Inst &u, int position,
                                               int tile, int start, Tile &sm) {
  constexpr int groups = output_projection::groups;
  constexpr int cols = 16 * Width;
  using Values = int __attribute__((ext_vector_type(Width)));
  const int tid = threadIdx.x, lane = tid % 64, stripe = tid / 16;
  const int col = tid % 16 * Width;

  auto weights = weight_buffer((const int *)u.p[2] + tile * groups * 4096,
                               groups * 16384);
  float scale = u.p[8] ? pack_merged_row(u, sm) : output_projection::quantize_gated_row(
      (const float4 *)u.p[1], (const float4 *)u.p[7], sm.input, sm.maxima);
  __syncthreads();
  Values dot = {};
#pragma unroll 1
  for (int first = 0; first < groups; first += 3) {
    Values ws[3][2];
    int xs[3][2];
#pragma unroll
    for (int g = 0; g < 3; ++g) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        int k = (first + g) * 32 + j * 16 + stripe;
        xs[g][j] = sm.input[k];
        int offset = (k * 128 + start + col) * 4;
        if constexpr (Width == 3)
          ws[g][j] = raw_load3(weights, offset, 0, 0);
        else
          ws[g][j] = raw_load2(weights, offset, 0, 0);
      }
    }
#pragma unroll
    for (int g = 0; g < 3; ++g)
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int c = 0; c < Width; ++c)
          dot[c] = __builtin_amdgcn_sdot4(xs[g][j], ws[g][j][c], dot[c], false);
  }
#pragma unroll
  for (int c = 0; c < Width; ++c) {
    int v = dot[c] + __shfl_down(dot[c], 32);
    v += __shfl_down(v, 16);
    if (lane < 16)
      sm.partial[tid / 64][col + c] = v;
  }
  __syncthreads();
  if (tid < cols) {
    int v = (sm.partial[0][tid] + sm.partial[1][tid]) +
            (sm.partial[2][tid] + sm.partial[3][tid]);
    float w = __half2float(((const half_t *)u.p[3])[tile * groups * 128 + start + tid]);
    store_output(u, position, tile * 128 + start + tid, float(v) * (scale * w));
  }
}

__device__ __noinline__ void output_conv(const Inst &u, int position, Tile &sm) {
  // Twelve N128 panels use 48+48+32 channels and six use 4x32.
  // All sixty resident workgroups complete their own full-depth dot.
  static_assert(H == 18 * 128 && output_projection::groups == 24);
  for (int job = blockIdx.x; job < 60; job += gridDim.x) {
    int tile = job < 36 ? job / 3 : 12 + (job - 36) / 4;
    int start = job < 36 ? job % 3 * 48 : (job - 36) % 4 * 32;
    if (job < 36 && start < 96)
      output_channels<3>(u, position, tile, start, sm);
    else
      output_channels<2>(u, position, tile, start, sm);
    if (job + gridDim.x < 60)
      __syncthreads();
  }
}
} // namespace decode_projection
