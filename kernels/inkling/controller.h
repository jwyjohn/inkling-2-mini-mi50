// The final low-rank projection produces two gates for the same channel.
// Keep both FP32 sums in registers until they mix the two residual streams.
template <int Width> struct ControllerStorage {
  alignas(16) float input[64][Width + 4], forget[64][Width + 4],
      gain[64][Width + 4];
};

using ControllerTile = ControllerStorage<64>;
__device__ __forceinline__ float blend_channel(float local, float message,
                                               float forget, float gain) {
  return (1.f - tanhf(forget)) * local + tanhf(gain) * message;
}

// A pair contains the upper words of the original FP32 forget/gain
// coefficients. Both original low words were checked for zero at load time.
using GateWords = unsigned __attribute__((ext_vector_type(4)));
__device__ __forceinline__ void unpack_gates(GateWords pair, Float4 &f, Float4 &g) {
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    f[c] = __uint_as_float(pair[c] & 0xffff0000u);
    g[c] = __uint_as_float(pair[c] << 16);
  }
}

__device__ __forceinline__ void load_gates(const void *forget, const void *gain,
                                           int index, bool paired, Float4 &f, Float4 &g) {
  if (paired) {
    unpack_gates(((const GateWords *)forget)[index], f, g);
  } else {
    f = ((const Float4 *)forget)[index];
    g = ((const Float4 *)gain)[index];
  }
}

// Pair two position sums at the current depth of the 16-lane reduction.
// The low half finishes the first position and the high half the second.
template <int Distance>
__device__ __forceinline__ float split_gate_sum(float a, float b, int lane) {
  const bool high = lane & Distance;
  float local = high ? b : a;
  float remote = high ? a : b;
  return local + __shfl_xor(remote, Distance, 16);
}

// Reduce the original 16 depth lanes in order 8, 4, 2, 1. As each
// pair collapses, the freed lane retains one of the different positions.
template <int Rows>
__device__ __forceinline__ float gate_rows(const Float4 (&input)[Rows], Float4 weight, int lane) {
  float v[Rows];
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    Float4 x = input[r];
    float part = fmaf(x.w, weight.w, fmaf(x.z, weight.z,
                 fmaf(x.y, weight.y, x.x * weight.x)));
    part += row_left<8>(part);
    if constexpr (Rows == 4) part += row_left<4>(part);
    v[r] = part;
  }
  if constexpr (Rows == 8) {
#pragma unroll
    for (int r = 0; r < 4; ++r)
      v[r] = split_gate_sum<4>(v[r], v[r + 4], lane);
  }
  float even = split_gate_sum<2>(v[0], v[2], lane);
  float odd = split_gate_sum<2>(v[1], v[3], lane);
  return split_gate_sum<1>(even, odd, lane);
}

template <int Rows>
__device__ __forceinline__ void blend_gate_rows(const Float4 *inner, Float4 wf, Float4 wg,
    const float *local, const float *message, float *out, int c, int lane) {
  Float4 x[Rows];
#pragma unroll
  for (int r = 0; r < Rows; ++r) x[r] = inner[r * 16 + lane];
  float f = gate_rows(x, wf, lane), g = gate_rows(x, wg, lane);
  if (lane < Rows) {
    int off = lane * H + c;
    out[off] = blend_channel(local[off], message[off], f, g);
  }
}

template <bool Grouped = false>
__device__ __noinline__ void blend_short(const Inst &u, int tokens,
                                         const Inst *weights = nullptr) {
  const int tid = threadIdx.x, lane = tid % 16;
  constexpr int tiles = H / 16;
  for (int group = blockIdx.x; group < tiles * (Grouped ? 3 : 1);
       group += gridDim.x) {
    int matrix = Grouped ? group / tiles : 0;
    int c = (group % tiles) * 16 + tid / 16;
    const Float4 *inner, *wf_base, *wg_base;
    const float *local, *message;
    float *out;
    if constexpr (Grouped) {
      inner = (const Float4 *)u.p[9] +
              (3 * tokens * 2 * H + matrix * tokens * 64) / 4;
      wf_base = (const Float4 *)weights->p[3 + matrix];
      wg_base = (const Float4 *)weights->p[6 + matrix];
      local = (const float *)u.p[3 + matrix];
      message = (const float *)u.p[6 + matrix];
      out = (float *)u.p[matrix];
    } else {
      inner = (const Float4 *)u.p[1];
      wf_base = (const Float4 *)u.p[2];
      wg_base = (const Float4 *)u.p[3];
      local = (const float *)u.p[4];
      message = (const float *)u.p[5];
      out = (float *)u.p[0];
    }
    Float4 wf, wg;
    bool paired = Grouped ? (weights->mode & (1 << matrix)) : u.mode;
    load_gates(wf_base, wg_base, c * 16 + lane, paired, wf, wg);
#ifndef INKLING_COMPACT_PREFILL
    if (tokens == 8) {
      blend_gate_rows<8>(inner, wf, wg, local, message, out, c, lane);
      continue;
    }
    if (tokens == 4) {
      blend_gate_rows<4>(inner, wf, wg, local, message, out, c, lane);
      continue;
    }
#endif
    for (int t = 0; t < tokens; ++t) {
      Float4 x = inner[t * 16 + lane];
      float f = fmaf(x.w, wf.w, fmaf(x.z, wf.z, fmaf(x.y, wf.y, x.x * wf.x)));
      float g = fmaf(x.w, wg.w, fmaf(x.z, wg.z, fmaf(x.y, wg.y, x.x * wg.x)));
      f = sum_row16(f);
      g = sum_row16(g);
      if (!lane) {
        int off = t * H + c;
        out[off] = blend_channel(local[off], message[off], f, g);
      }
    }
  }
}

template <int Rows, int Width>
__device__ __noinline__ void blend_prefill(const Inst &u, int tokens,
                                           ControllerStorage<Width> &sm) {
  constexpr int N = Width, RM = Rows / (256 / (N / 4)), run = 4;
  const int tid = threadIdx.x, mr = tid / (N / 4) * RM, nc = tid % (N / 4) * 4,
            tiles = (tokens + Rows - 1) / Rows;
  for (int job = blockIdx.x; job < ((tiles + run - 1) / run) * (H / N);
       job += gridDim.x) {
    int c0 = (job % (H / N)) * N, first = job / (H / N) * run;
    for (int i = tid; i < N * 16; i += 256) {
      int row = i / 16, col = (i % 16) * 4;
      Float4 f, g;
      load_gates(u.p[2], u.p[3], (c0 + row) * 16 + i % 16, u.mode, f, g);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        sm.forget[col + j][row] = f[j];
        sm.gain[col + j][row] = g[j];
      }
    }
    for (int block = first; block < min(first + run, tiles); ++block) {
      int t0 = block * Rows;
      for (int i = tid; i < Rows * 16; i += 256) {
        int r = i / 16, c = i % 16 * 4;
        Float4 x =
            ((const Float4 *)u.p[1])[min(t0 + r, tokens - 1) * 16 + i % 16];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          sm.input[c + j][r] = x[j];
      }
      __syncthreads();
      Float4 f[RM] = {}, g[RM] = {};
#pragma unroll 4
      for (int k = 0; k < 64; ++k) {
        Float4 wf = *(const Float4 *)&sm.forget[k][nc];
        Float4 wg = *(const Float4 *)&sm.gain[k][nc];
#pragma unroll
        for (int r = 0; r < RM; ++r) {
          float x = sm.input[k][mr + r];
          f[r] += x * wf;
          g[r] += x * wg;
        }
      }
#pragma unroll
      for (int r = 0; r < RM; ++r) {
        int t = t0 + mr + r;
        if (t < tokens) {
          int off = (t * H + c0 + nc) / 4;
          Float4 local = ((const Float4 *)u.p[4])[off],
                 message = ((const Float4 *)u.p[5])[off], value;
#pragma unroll
          for (int j = 0; j < 4; ++j)
            value[j] = blend_channel(local[j], message[j], f[r][j], g[r][j]);
          ((Float4 *)u.p[0])[off] = value;
        }
      }
      __syncthreads();
    }
  }
}

struct BlendPanels {
  alignas(16) unsigned gates[64][64];
  alignas(16) float input[64][64];
};

__device__ __noinline__ void blend_packed(const Inst &u, int tokens,
                                          BlendPanels &sm) {
  constexpr int width = 64, cols = H / width;
  int tid = threadIdx.x, mr = tid / 16 * 4, nc = tid % 16 * 4;
  int tiles = (tokens + width - 1) / width;
  int run = tiles >= 32 ? 4 : 1;
  for (int job = blockIdx.x; job < ((tiles + run - 1) / run) * cols;
       job += gridDim.x) {
    int col = job % cols * width;
    auto gates = weight_buffer((const unsigned *)u.p[3] + col * 64, sizeof(sm.gates));
    fetch_contiguous<4096>(gates, 0, sm.gates);
    for (int block = job / cols * run; block < min(job / cols * run + run, tiles); ++block) {
      int first = block * width;
#pragma unroll
      for (int i = tid; i < width * 16; i += 256) {
        int r = i / 16, k = i % 16 * 4;
        Float4 x = ((const Float4 *)u.p[1])[min(first + r, tokens - 1) * 16 + i % 16];
        int dest = r ^ ((i % 8) * 4);
#pragma unroll
        for (int j = 0; j < 4; ++j)
          sm.input[k + j][dest] = x[j];
      }
      wait_global_to_lds();
      Float4 f[4] = {}, g[4] = {};
#pragma unroll 4
      for (int k = 0; k < 64; ++k) {
        Float4 x = *(const Float4 *)&sm.input[k][mr ^ ((k / 4 % 8) * 4)];
        Float4 wf, wg;
        unpack_gates(*(const GateWords *)&sm.gates[k][nc], wf, wg);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          f[r] += x[r] * wf;
          g[r] += x[r] * wg;
        }
        __builtin_amdgcn_sched_barrier(0);
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        int t = first + mr + r;
        if (t < tokens) {
          int off = (t * H + col + nc) / 4;
          Float4 local = ((const Float4 *)u.p[4])[off];
          Float4 message = ((const Float4 *)u.p[5])[off], value;
#pragma unroll
          for (int j = 0; j < 4; ++j)
            value[j] = blend_channel(local[j], message[j], f[r][j], g[r][j]);
          ((Float4 *)u.p[0])[off] = value;
        }
      }
      __syncthreads();
    }
  }
}

// Give the last owners the extra gate tiles. The first owners already handle
// the remainder of the down projection.
template <int Owners>
__device__ __forceinline__ int first_gate_tile(int owner) {
  constexpr int tiles = H / 16;
  return owner * (tiles / Owners) + max(0, owner - (Owners - tiles % Owners));
}

// Single-position controllers reuse one inner vector across every output
// tile on the CU. Issue several independent weight reads before the dot
// products so each wave has more than one HBM transaction outstanding.
template <bool Grouped, bool Staged = false>
__device__ __noinline__ void blend_decode_paired(const Inst &u, const Inst *weights = nullptr,
                                                 const GateWords *staged = nullptr) {
  constexpr int matrices = Grouped ? 3 : 1;
  constexpr int batch = Staged ? 1 : (Grouped ? 4 : 3);
  const int matrix = blockIdx.x % matrices;
  const int tid = threadIdx.x, lane = tid % 16;
  const Float4 *inner;
  const GateWords *gates;
  const float *local, *message;
  float *out;
  if constexpr (Grouped) {
    inner = (const Float4 *)u.p[9] + (6 * H + matrix * 64) / 4;
    gates = (const GateWords *)weights->p[3 + matrix];
    local = (const float *)u.p[3 + matrix];
    message = (const float *)u.p[6 + matrix];
    out = (float *)u.p[matrix];
  } else {
    inner = (const Float4 *)u.p[1];
    gates = (const GateWords *)u.p[2];
    local = (const float *)u.p[4];
    message = (const float *)u.p[5];
    out = (float *)u.p[0];
  }
  Float4 x = inner[lane];
  int owner = blockIdx.x / matrices;
  int start = owner * 16, stop = H, step = gridDim.x / matrices * 16;
  if constexpr (Staged) {
    start = first_gate_tile<60 / matrices>(owner) * 16;
    stop = first_gate_tile<60 / matrices>(owner + 1) * 16;
    step = 16;
    gates = staged;
  }
  for (int base = start; base < stop; base += batch * step) {
    GateWords words[batch];
    float from_local[batch], from_message[batch];
#pragma unroll
    for (int s = 0; s < batch; ++s) {
      int c = min(base + s * step, H - 16) + tid / 16;
      words[s] = gates[(c - (Staged ? start : 0)) * 16 + lane];
      if (!lane) {
        from_local[s] = local[c];
        from_message[s] = message[c];
      }
    }
#pragma unroll
    for (int s = 0; s < batch; ++s) {
      int c = base + s * step + tid / 16;
      Float4 wf, wg;
      unpack_gates(words[s], wf, wg);
      float f = fmaf(x.w, wf.w, fmaf(x.z, wf.z, fmaf(x.y, wf.y, x.x * wf.x)));
      float g = fmaf(x.w, wg.w, fmaf(x.z, wg.z, fmaf(x.y, wg.y, x.x * wg.x)));
      f = sum_row16(f);
      g = sum_row16(g);
      if (!lane && c < H)
        out[c] = blend_channel(from_local[s], from_message[s], f, g);
    }
  }
}
