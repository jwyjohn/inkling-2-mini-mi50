// A short update can cross both the input feature ring and the output KV ring.
// The draft block and this context update share scratch on one HIP stream.
namespace draft {
constexpr int context_columns = 5 * 2048;

template <int Rows>
__device__ __noinline__ void project_context_kv(const Half *input, const Layer *layers, Half *output) {
  int lane = threadIdx.x % 64;
  for (int pair = blockIdx.x * 4 + threadIdx.x / 64; pair < context_columns / 2; pair += gridDim.x * 4) {
    // Skip the 4096 Q rows in each layer's paired QKV matrix.
    int local = 2048 + pair % 1024;
    const Half8 *w = (const Half8 *)layers[pair / 1024].qkv + local * (hidden / 4);
    float sum[Rows][2] = {};
#pragma unroll 3
    for (int i = lane; i < hidden / 4; i += 64) {
      Half8 v = w[i];
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
        F4 x = ((const F4 *)input)[r * (hidden / 4) + i];
        sum[r][0] = dot(x.xy, v.s01, sum[r][0]);
        sum[r][0] = dot(x.zw, v.s23, sum[r][0]);
        sum[r][1] = dot(x.xy, v.s45, sum[r][1]);
        sum[r][1] = dot(x.zw, v.s67, sum[r][1]);
      }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      float a = wave_sum(sum[r][0]), b = wave_sum(sum[r][1]);
      if (!lane)
        ((F2 *)output)[r * (context_columns / 2) + pair] = {(Half)a, (Half)b};
    }
  }
}

template <int Rows>
__global__ __launch_bounds__(256, 2) void update_context(const Half *features, const F4 *fc,
    const Half *hidden_norm, const Layer *layers, const Half *key_norm, const float *freq,
    BlockWorkspace *work, Half *cache, int start, int ring_rows, uint32_t *barrier) {
  uint32_t epoch = __hip_atomic_load(barrier + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  int wave = blockIdx.x * 4 + threadIdx.x / 64;
  int first = start % ring_rows;
  const F4 *input = (const F4 *)features + first * hidden;
  if (first + Rows > ring_rows) {
    // The K/V output buffer is free until both FC and normalization finish.
    F4 *staged = (F4 *)work->gate_up;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < Rows * hidden; i += gridDim.x * 256) {
      int row = first + i / hidden;
      if (row >= ring_rows) row -= ring_rows;
      staged[i] = ((const F4 *)features)[row * hidden + i % hidden];
    }
    ink::counter_sync(barrier, epoch);
    input = staged;
  }
  for (int col = 2 * wave; col < hidden; col += gridDim.x * 8)
    small_rows<Rows>(input, fc, work->normed, Rows, hidden, 4 * hidden, col);
  ink::counter_sync(barrier, epoch);
  if (blockIdx.x < Rows) {
    int r = blockIdx.x;
    if (threadIdx.x < 64) {
      int lane = threadIdx.x;
      sincosf(float(start + r) * freq[lane], work->sine + r * 64 + lane,
              work->cosine + r * 64 + lane);
    }
    norm_row<false>(work->normed, hidden_norm, work->normed, 0, 0, r);
  }
  ink::counter_sync(barrier, epoch);
  project_context_kv<Rows>(work->normed, layers, work->gate_up);
  ink::counter_sync(barrier, epoch);
  for (int group = wave; group < Rows * 40; group += gridDim.x * 4)
    install_context_head(work->gate_up, key_norm, work->cosine, work->sine, cache, start, group);
}
__global__ __launch_bounds__(256, 2) void packed_context_kv(const ContextVector *x,
    const Layer *layers, Half *out, int rows) {
  int channel = blockIdx.x * 128;
  const ContextVector *weight = (const ContextVector *)layers[channel / 2048].qkv;
  context_product<true>(x, weight, out, rows, context_columns, hidden, 4096 + channel % 2048);
}

__global__ void context_norm_phase(Half *ctx, const Half *norm, const float *freq,
                                   float *phase, int start, int rows) {
  if (threadIdx.x < 64) {
    int index = blockIdx.x * 64 + threadIdx.x;
    sincosf(float(start + blockIdx.x) * freq[threadIdx.x], phase + rows * 64 + index, phase + index);
  }
  norm_row<false>(ctx, norm, ctx, 0, 0, blockIdx.x);
}
} // namespace draft

extern "C" int ink_draft_context_step_grid() {
  int device = 0, units = 0, capacity = 6;
  if (hipGetDevice(&device) != hipSuccess ||
      hipDeviceGetAttribute(&units, hipDeviceAttributeMultiprocessorCount, device) != hipSuccess ||
      units != 60) return 0;
  auto occupancy = [&](auto kernel) {
    int active = 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, 256, 0) != hipSuccess)
      active = 0;
    capacity = min(capacity, active);
  };
  occupancy(draft::update_context<1>);
  occupancy(draft::update_context<2>);
  occupancy(draft::update_context<3>);
  occupancy(draft::update_context<4>);
  occupancy(draft::update_context<5>);
  occupancy(draft::update_context<6>);
  occupancy(draft::update_context<7>);
  occupancy(draft::update_context<8>);
  return units * capacity;
}

extern "C" int ink_draft_context_step(const draft::Half *features, const draft::F4 *fc,
    const draft::Half *hidden_norm, const draft::Layer *layers, const draft::Half *key_norm,
    const float *freq, draft::BlockWorkspace *work, draft::Half *cache,
    int start, int rows, int ring_rows, uint32_t *barrier, int groups, hipStream_t stream) {
  if (rows < 1 || rows > 8 || ring_rows < rows || start < 0 || (groups < 60 || groups > 360 || groups % 60))
    return hipErrorInvalidValue;
  auto launch = [&](auto batch) {
    hipLaunchKernelGGL((draft::update_context<decltype(batch)::value>), dim3(groups), dim3(256), 0,
                       stream, features, fc, hidden_norm, layers, key_norm, freq, work,
                       cache, start, ring_rows, barrier);
  };
  switch (rows) {
  case 1: launch(std::integral_constant<int, 1>{}); break;
  case 2: launch(std::integral_constant<int, 2>{}); break;
  case 3: launch(std::integral_constant<int, 3>{}); break;
  case 4: launch(std::integral_constant<int, 4>{}); break;
  case 5: launch(std::integral_constant<int, 5>{}); break;
  case 6: launch(std::integral_constant<int, 6>{}); break;
  case 7: launch(std::integral_constant<int, 7>{}); break;
  case 8: launch(std::integral_constant<int, 8>{}); break;
  }
  return hipGetLastError();
}

extern "C" int ink_draft_context_batch(const draft::ContextVector *feature, const draft::ContextVector *fc,
    const draft::Half *norm, const draft::Layer *layers, const draft::Half *key_norm,
    const float *freq, draft::Half *scratch, draft::Half *cache,
    int start, int rows, hipStream_t stream) {
  using namespace draft;
  if (rows < 9 || rows > 256 || start < 0) return hipErrorInvalidValue;
  Half *kv = scratch + rows * hidden;
  float *phase = (float *)(kv + rows * context_columns);
  hipLaunchKernelGGL(context_gemm, dim3(hidden / 128, (rows + 63) / 64), dim3(256), 0,
      stream, feature, fc, scratch, rows, hidden, 4 * hidden);
  hipLaunchKernelGGL(context_norm_phase, dim3(rows), dim3(256), 0, stream, scratch, norm, freq,
      phase, start, rows);
  hipLaunchKernelGGL(packed_context_kv, dim3(context_columns / 128, (rows + 63) / 64),
      dim3(256), 0, stream, (const ContextVector *)scratch, layers, kv, rows);
  hipLaunchKernelGGL(install_context, dim3(rows * 10), dim3(256), 0, stream, kv, key_norm, phase,
      phase + rows * 64, cache, start, rows);
  return hipGetLastError();
}

extern "C" size_t ink_draft_context_batch_bytes() {
  return 256 * ((draft::hidden + draft::context_columns) * sizeof(draft::Half) + 128 * sizeof(float));
}
