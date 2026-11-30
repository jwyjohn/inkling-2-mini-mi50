// The short verifier shares each packed residual across Q, K, V, the
// relative-position projection and gate. One W8 scale per output channel
// and one A8 scale per row permit accumulation over the full hidden width.
namespace projection {
constexpr int bands = 3, band_groups = groups / bands;
constexpr int channel_input_words = 3 * (H / 4 + 1) * rows;

__device__ __noinline__ void quantize_rows(const Inst &u, int tokens) {
  int wave = blockIdx.x * 4 + threadIdx.x / 64, lane = threadIdx.x % 64;
  for (int job = wave; job < u.n * tokens; job += gridDim.x * 4) {
    int src = job / tokens, r = job % tokens;
    const float4 *v = (const float4 *)u.p[5 + src] + r * (H / 4);
    float4 input[H / 256];
    float peak = 0.f;
#pragma unroll
    for (int j = 0; j < H / 256; ++j) {
      float4 x = v[j * 64 + lane];
      input[j] = x;
      peak = fmaxf(peak, fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)),
                               fmaxf(fabsf(x.z), fabsf(x.w))));
    }
    float mx = maximum(peak);
    float scale = mx > 0.f ? mx / 127.f : 1.f;
    int *out = (int *)u.p[8] + src * (H / 4 + 1) * rows;
    if (!lane)
      ((float *)out)[H / 4 * rows + r] = scale;
#pragma unroll
    for (int j = 0; j < H / 256; ++j) {
      float4 x = input[j];
      unsigned word = pack_i8(x.x / scale, x.y / scale, x.z / scale, x.w / scale);
      out[(64 * j + lane) * rows + r] = word;
    }
  }
}

template <int R, bool Output = false>
__device__ __noinline__ void channel_bands(const Inst &u, const Inst &weights,
                                           int tokens, ExpertTile &sm) {
  int tid = threadIdx.x, wave = tid / 64, sub = tid / 32, col = tid % 32 * 4;
  int *input = (int *)sm.a, *partial = (int *)sm.b;
  constexpr int parts = Output ? output_projection::bands : bands;
  constexpr int span = Output ? output_projection::band_groups : band_groups;
  constexpr int tile_count = Output ? H / 128 : tiles;
  const int *packed = (const int *)u.p[Output ? 9 : 8];
  int *output = Output ? (int *)u.p[7] : (int *)u.p[8] + channel_input_words;
  for (int task = blockIdx.x; task < tile_count * parts; task += gridDim.x) {
    int tile = task / parts, band = task % parts;
    int m = Output ? 0 : matrix(tile);
    if constexpr (Output) {
      for (int i = tid; i < span * 32 * R; i += 256)
        input[i] = packed[min(i % R, tokens - 1) * output_projection::words +
                          band * span * 32 + i / R];
    } else {
      int src = input_id(m, u.mode);
      const int *values = packed + src * (H / 4 + 1) * rows + band * span * 32 * rows;
      for (int i = tid; i < span * 32 * R; i += 256)
        input[i] = values[i / R * rows + min(i % R, tokens - 1)];
    }
    __syncthreads();
    const int *matrix_ptr = Output ? (const int *)u.p[2] : (const int *)weights.p[2 * m];
    int group = Output ? tile * output_projection::groups + band * span
                       : (tile - first(m)) * groups + band * span;
    auto w = weight_buffer(matrix_ptr + group * 4096, span * 16384);
    WeightWords acc[R] = {};
#pragma unroll 3
    for (int g = 0; g < span; ++g) {
      WeightWords ws[4];
#pragma unroll
      for (int p = 0; p < 4; ++p)
        ws[p] = raw_load4(w, ((g * 32 + p * 8 + sub) * 128 + col) * 4, 0, 0);
#pragma unroll
      for (int p = 0; p < 4; ++p)
#pragma unroll
        for (int r = 0; r < R; ++r) {
          int a = input[(g * 32 + p * 8 + sub) * R + r];
#pragma unroll
          for (int j = 0; j < 4; ++j)
            acc[r][j] = __builtin_amdgcn_sdot4(a, ws[p][j], acc[r][j], false);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int v = acc[r][j] + __shfl_down(acc[r][j], 32);
        if (!(sub % 2))
          partial[(r * 4 + wave) * 128 + col + j] = v;
      }
    __syncthreads();
    for (int i = tid; i < tokens * 128; i += 256) {
      const int *p = partial + (i / 128) * 512 + i % 128;
      output[task * tokens * 128 + i] = (p[0] + p[128]) + (p[256] + p[384]);
    }
    __syncthreads();
  }
}

// A short verifier workgroup owns all K stripes for its output channels.
// Reuse the quantized rows in LDS when the next panel reads the same input.
template <int Rows, bool Output = false>
__device__ __noinline__ void project_channels(const Inst &u, const Inst &weights, ExpertTile &sm) {
  constexpr int columns = Output ? 32 : 64;
  constexpr int slices = 128 / columns, lanes = columns / 4, stripes = 256 / lanes;
  constexpr int depth = Output ? output_projection::words : H / 4;
  constexpr int panels = Output ? H / 128 : tiles;
  constexpr int steps = depth / stripes, burst = 6;
  static_assert(steps % burst == 0 && Rows >= 2 && Rows <= 8);
  static_assert(depth * Rows * sizeof(int) <= sizeof(sm.b));
  static_assert(4 * columns * Rows * sizeof(int) <= sizeof(sm.a));
  const int tid = threadIdx.x, stripe = tid / lanes, col = tid % lanes * 4;
  int *input = (int *)sm.b, *partial = (int *)sm.a;
  const int *packed = (const int *)u.p[Output ? 9 : 8];
  int previous_source = -1;
  for (int task = blockIdx.x; task < panels * slices; task += gridDim.x) {
    int panel = task / slices, begin = task % slices * columns;
    int m = Output ? 0 : matrix(panel), tile = Output ? panel : panel - first(m);
    int src = Output ? 0 : input_id(m, u.mode);
    if (src != previous_source) {
      for (int i = tid; i < depth * Rows; i += 256) {
        int r = i % Rows, k = i / Rows;
        input[i] = Output ? packed[r * depth + k] : packed[(src * (depth + 1) + k) * rows + r];
      }
      previous_source = src;
      __syncthreads();
    }
    const int *matrix_ptr = Output ? (const int *)u.p[2] : (const int *)weights.p[2 * m];
    auto w = weight_buffer(matrix_ptr + tile * depth * 128, depth * 512);
    WeightWords acc[Rows] = {};
    const int offset = (stripe * 128 + begin + col) * 4;
#pragma unroll 1
    for (int start = 0; start < steps; start += burst) {
      WeightWords ws[burst];
#pragma unroll
      for (int j = 0; j < burst; ++j)
        ws[j] = raw_load4(w, offset, (start + j) * stripes * 512, 0);
#pragma unroll
      for (int j = 0; j < burst; ++j)
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
          int x = input[((start + j) * stripes + stripe) * Rows + r];
#pragma unroll
          for (int c = 0; c < 4; ++c)
            acc[r][c] = __builtin_amdgcn_sdot4(x, ws[j][c], acc[r][c], false);
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r)
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        int v = acc[r][c];
#pragma unroll
        for (int delta = 32; delta >= lanes; delta /= 2)
          v += __shfl_down(v, delta);
        if (tid % 64 < lanes)
          partial[(r * 4 + tid / 64) * columns + col + c] = v;
      }
    __syncthreads();
    const half_t *scales = Output ? (const half_t *)u.p[3] : (const half_t *)weights.p[2 * m + 1];
    float *dest = (float *)u.p[Output ? 0 : m];
    for (int i = tid; i < Rows * columns; i += 256) {
      int r = i / columns, c = i % columns;
      const int *p = partial + r * 4 * columns + c;
      int sum = (p[0] + p[columns]) + (p[2 * columns] + p[3 * columns]);
      int channel = tile * 128 + begin + c;
      int scale_index = Output ? tile * output_projection::groups * 128 + begin + c : channel;
      float sx = Output ? ((const float *)packed)[Rows * depth + r]
                        : ((const float *)packed)[(src * (depth + 1) + depth) * rows + r];
      dest[r * (Output ? H : width(m)) + channel] = float(sum) * (sx * __half2float(scales[scale_index]));
    }
    __syncthreads();
  }
}

__device__ __noinline__ void merge_channel_bands(const Inst &u, const Inst &weights,
                                                 int tokens) {
  const int *packed = (const int *)u.p[8], *partial = packed + channel_input_words;
  for (int i = blockIdx.x * 256 + threadIdx.x; i < tiles * tokens * 128;
       i += gridDim.x * 256) {
    int r = i / 128 % tokens, tile = i / (tokens * 128), c = i % 128, m = matrix(tile);
    int ch = (tile - first(m)) * 128 + c, src = input_id(m, u.mode);
    const int *p = partial + (tile * bands * tokens + r) * 128 + c;
    int dot = p[0] + p[tokens * 128] + p[2 * tokens * 128];
    float a = ((const float *)packed)[(src * (H / 4 + 1) + H / 4) * rows + r];
    float w = __half2float(((const half_t *)weights.p[2 * m + 1])[ch]);
    ((float *)u.p[m])[r * width(m) + ch] = dot * (a * w);
  }
}
__device__ __noinline__ void merge_output_bands(const Inst &u, int tokens) {
  constexpr int parts = output_projection::bands;
  const int *packed = (const int *)u.p[9], *partial = (const int *)u.p[7];
  for (int i = blockIdx.x * 256 + threadIdx.x; i < H * tokens; i += gridDim.x * 256) {
    int r = i / 128 % tokens, tile = i / (tokens * 128), c = i % 128;
    const int *p = partial + (tile * parts * tokens + r) * 128 + c;
    int dot = 0;
#pragma unroll
    for (int b = 0; b < parts; ++b)
      dot += p[b * tokens * 128];
    float a = ((const float *)packed)[tokens * output_projection::words + r];
    float w = __half2float(((const half_t *)u.p[3])[tile * output_projection::groups * 128 + c]);
    ((float *)u.p[0])[r * H + tile * 128 + c] = dot * (a * w);
  }
}
} // namespace projection
