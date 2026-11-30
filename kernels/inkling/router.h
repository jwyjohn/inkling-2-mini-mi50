// Both operands have K-major 64-column panels. The input is packed once per
// projection and the weight once per model load. Stream 48 K components at
// a time, leaving the next panel's transfer in flight during the FP32 FMAs.
namespace router {
constexpr int width = 64, depth = 48;
template <int Depth> struct Storage {
  alignas(16) int a[2][Depth][width], b[2][Depth][width];
};
using Shared = Storage<depth>;
template <int Depth>
__device__ __noinline__ void pack(const Inst &u, int rows, Storage<Depth> &sm) {
  constexpr int chunks = H / 32;
  const auto *x = (const Float4 *)u.p[1];
  auto *dst = (float *)u.p[3], *local = (float *)sm.a;
  for (int job = blockIdx.x; job < (rows + 63) / 64 * chunks;
       job += gridDim.x) {
    for (int d = 0; d < 2; ++d) {
      int mr = d * 32 + threadIdx.x / 8,
          r = min(job / chunks * 64 + mr, rows - 1);
      int c = job % chunks * 32 + (threadIdx.x % 8) * 4;
      Float4 v = x[(r * H + c) / 4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        local[(c % 32 + j) * 64 + mr] = v[j];
    }
    __syncthreads();
#pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 256)
      dst[job * 2048 + i] = local[i];
    __syncthreads();
  }
}
template <int Slot, int Depth>
__device__ __forceinline__ void fetch(BufferDescriptor a, BufferDescriptor b,
                                      int base, Storage<Depth> &sm) {
  fetch_half<Depth * width / 16, Slot>(a, base, &sm.a[Slot][0][0]);
  fetch_half<Depth * width / 16, Slot>(b, base, &sm.b[Slot][0][0]);
}
template <int Slot, int Depth>
__device__ __forceinline__ void product(Storage<Depth> &sm, int mr, int nc,
                                        float (&acc)[4][4]) {
#pragma unroll 4
  for (int k = 0; k < Depth; ++k) {
    Float4 a = *(const Float4 *)&sm.a[Slot][k][mr],
           b = *(const Float4 *)&sm.b[Slot][k][nc];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
      for (int c = 0; c < 4; ++c)
        acc[r][c] = fmaf(a[r], b[c], acc[r][c]);
    __builtin_amdgcn_sched_barrier(0);
  }
}
template <int Depth>
__device__ __noinline__ void project(const Inst &u, int rows,
                                     Storage<Depth> &sm) {
  constexpr int span = H * width;
  constexpr int panel = Depth * width;
  const int nt = (u.n + 63) / 64, mr = threadIdx.x / 16 * 4,
            nc = threadIdx.x % 16 * 4;
  for (int job = blockIdx.x; job < (rows + 63) / 64 * nt; job += gridDim.x) {
    int rt = job / nt, ct = job % nt;
    auto a = weight_buffer((const float *)u.p[3] + rt * span, span * 4);
    auto b = weight_buffer((const float *)u.p[4] + ct * span, span * 4);
    float out[4][4] = {};
    fetch<0>(a, b, 0, sm);
    wait_global_to_lds();
#pragma unroll 1
    for (int chunk = 0; chunk < H / Depth; chunk += 2) {
      fetch<1>(a, b, (chunk + 1) * panel, sm);
      product<0>(sm, mr, nc, out);
      wait_global_to_lds();
      if (chunk + 2 < H / Depth)
        fetch<0>(a, b, (chunk + 2) * panel, sm);
      product<1>(sm, mr, nc, out);
      wait_global_to_lds();
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int r = rt * 64 + mr + j, c = ct * 64 + nc;
      if (r < rows && c < u.n)
        *(float4 *)((float *)u.p[0] + r * u.n + c) =
            make_float4(out[j][0], out[j][1], out[j][2], out[j][3]);
    }
  }
}
#ifdef INKLING_COMPACT_PREFILL
// The sampled tail has four rows. Each CTA streams two expert weight
// rows and shares the four inputs. Preserve the dense router's sequential
// FP32 FMA chain across all 2304 components for every score.
struct TailRows {
  float4 panel[6][64];
};
__device__ __noinline__ void sampled_router(const Inst &u, int first, TailRows &sm) {
  int expert = 2 * blockIdx.x, tid = threadIdx.x, row = tid / 64, lane = tid % 64;
  if (expert >= 128) return;
  const auto *x = (const float4 *)u.p[1] + first * (H / 4);
  const auto *w = (const float4 *)u.p[2] + expert * (H / 4);
  float acc = 0.f;
#pragma unroll 1
  for (int start = 0; start < H / 4; start += 64) {
    sm.panel[row][lane] = x[row * (H / 4) + start + lane];
    if (row < 2)
      sm.panel[4 + row][lane] = w[row * (H / 4) + start + lane];
    __syncthreads();
    if (lane < 2) {
#pragma unroll 4
      for (int i = 0; i < 64; ++i) {
        float4 a = sm.panel[row][i], b = sm.panel[4 + lane][i];
        acc = fmaf(a.x, b.x, acc);
        acc = fmaf(a.y, b.y, acc);
        acc = fmaf(a.z, b.z, acc);
        acc = fmaf(a.w, b.w, acc);
      }
    }
    __syncthreads();
  }
  if (lane < 2)
    ((float *)u.p[0])[(first + row) * 128 + expert + lane] = acc;
}

// One CTA streams contiguous pieces of the original input rows and a fixed
// expert panel. The LDS transpose stays private to the multiplication.
struct DirectPanels {
  alignas(16) float a[2][32][64], b[2][32][64];
};
struct DirectLoads {
  Float4 a[2], b[2];
};

__device__ __forceinline__ DirectLoads read_direct(const float *x, const float *w,
    int first, int last, int k) {
  DirectLoads data;
  int tid = threadIdx.x;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    int row = min(first + j * 32 + tid / 8, last);
    data.a[j] = *(const Float4 *)(x + row * H + k + 4 * (tid % 8));
    data.b[j] = ((const Float4 *)(w + k * 64))[j * 256 + tid];
  }
  return data;
}

__device__ __forceinline__ void publish_direct(DirectPanels &sm, int slot,
                                               const DirectLoads &data) {
  int tid = threadIdx.x, k = (tid % 8) * 4;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    int row = (j * 32 + tid / 8) ^ k;
#pragma unroll
    for (int c = 0; c < 4; ++c)
      sm.a[slot][k + c][row] = data.a[j][c];
    ((Float4 *)&sm.b[slot][0][0])[j * 256 + tid] = data.b[j];
  }
}

__device__ __noinline__ void project_direct(const Inst &u, int tokens, DirectPanels &sm) {
  int mr = threadIdx.x / 16 * 4, nc = threadIdx.x % 16 * 4;
  const float *x = (const float *)u.p[1];
  for (int job = blockIdx.x; job < (tokens + 63) / 64 * 2; job += gridDim.x) {
    int first = job / 2 * 64, col = job % 2 * 64;
    const float *w = (const float *)u.p[4] + col * H;
    Float4 acc[4] = {};
    auto data = read_direct(x, w, first, tokens - 1, 0);
    publish_direct(sm, 0, data);
    __syncthreads();
    for (int base = 0; base < H; base += 32) {
      int slot = (base / 32) & 1;
      if (base + 32 < H)
        data = read_direct(x, w, first, tokens - 1, base + 32);
#pragma unroll 4
      for (int k = 0; k < 32; ++k) {
        Float4 a = *(const Float4 *)&sm.a[slot][k][mr ^ (k & ~3)];
        Float4 b = *(const Float4 *)&sm.b[slot][k][nc];
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
          for (int c = 0; c < 4; ++c)
            acc[r][c] = fmaf(a[r], b[c], acc[r][c]);
        __builtin_amdgcn_sched_barrier(0);
      }
      if (base + 32 < H) {
        publish_direct(sm, slot ^ 1, data);
        __syncthreads();
      }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r)
      if (first + mr + r < tokens)
        *(Float4 *)((float *)u.p[0] + (first + mr + r) * 128 + col + nc) = acc[r];
    __syncthreads();
  }
}
#endif
} // namespace router

// The short verifier reuses each FP32 router row across four adjacent
// tokens. The 64 lanes accumulate the same depth slices as generic GEMV.
template <int Rows>
__device__ __noinline__ void verify_router(const Inst &u, int tokens) {
  const int lane = threadIdx.x % 64;
  const int wave = (blockIdx.x * blockDim.x + threadIdx.x) / 64;
  const int waves = gridDim.x * blockDim.x / 64;
  const float *x = (const float *)u.p[1];
  const float *weights = (const float *)u.p[2];
  for (int task = wave; task < ((tokens + Rows - 1) / Rows) * 128; task += waves) {
    int channel = task % 128, first = task / 128 * Rows;
    float value[Rows] = {};
#pragma unroll 4
    for (int k = lane; k < H; k += 64) {
      float w = weights[channel * H + k];
#pragma unroll
      for (int j = 0; j < Rows; ++j)
        value[j] = fmaf(x[min(tokens - 1, first + j) * H + k], w, value[j]);
    }
#pragma unroll
    for (int j = 0; j < Rows; ++j) {
      float v = sum(value[j]);
      if (!lane && first + j < tokens)
        ((float *)u.p[0])[(first + j) * 128 + channel] = v;
    }
  }
}

// Sink and dynamic convolution projections have only 24 or 32 channels.
// Keep one wave per (position, channel) and fetch four independent depth
// slices together while preserving the original FP32 FMA sequence.
__device__ __forceinline__ float narrow_dot(const float *x, const float *w) {
  float value = 0.f;
#pragma unroll 1
  for (int first = 0; first < H; first += 256) {
    float activation[4], weight[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      activation[i] = x[first + i * 64];
      weight[i] = w[first + i * 64];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
      value = fmaf(activation[i], weight[i], value);
  }
#pragma unroll
  for (int d = 32; d; d /= 2)
    value += __shfl_down(value, d);
  return value;
}

template <int Channels>
__device__ __noinline__ void verify_narrow(const Inst &u, int tokens) {
  const int lane = threadIdx.x % 64;
  const int wave = blockIdx.x * 4 + threadIdx.x / 64;
  const float *input = (const float *)u.p[1];
  const float *weights = (const float *)u.p[2];
  for (int j = wave; j < tokens * Channels; j += gridDim.x * 4) {
    const float *x = input + (j / Channels) * H + lane;
    const float *w = weights + (j % Channels) * H + lane;
    float value = narrow_dot(x, w);
    if (!lane)
      ((float *)u.p[0])[j] = value;
  }
}

#ifdef INKLING_COMPACT_PREFILL
// One wave computes eight positions by eight output channels. Independent
// waves share static weights through cache. No LDS rendezvous is required.
__device__ __noinline__ void sink_prefill(const Inst &u, int tokens, int first = 0) {
  constexpr int panels = 3;
  const int lane = threadIdx.x % 64;
  const int wave = blockIdx.x * 4 + threadIdx.x / 64;
  for (int task = first / 8 * panels + wave; task < ((tokens + 7) / 8) * panels; task += gridDim.x * 4) {
    int panel = task % panels;
    int row = task / panels * 8 + lane / 8;
    const auto *x = (const float4 *)u.p[1] + min(row, tokens - 1) * (H / 4);
    const auto *weights = (const float4 *)u.p[3] + panel * (H / 4) * 8 + lane % 8;
    float v = 0.f;
#pragma unroll 1
    for (int k = 0; k < H / 4; k += 8) {
      float4 input[8], w[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        input[j] = x[k + j];
        w[j] = weights[(k + j) * 8];
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        v = fmaf(input[j].x, w[j].x, v);
        v = fmaf(input[j].y, w[j].y, v);
        v = fmaf(input[j].z, w[j].z, v);
        v = fmaf(input[j].w, w[j].w, v);
      }
    }
    if (row < tokens)
      ((float *)u.p[0])[row * 24 + panel * 8 + lane % 8] = v;
  }
}
#endif
