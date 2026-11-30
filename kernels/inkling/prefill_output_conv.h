// The output projection and the four-tap convolution share an LDS tile.
// Only the last three raw rows of each tile need their own global storage.
namespace prefill_output_conv {
constexpr int groups = 3072 / 128, panels = H / 128;

template <int Rows>
__device__ __forceinline__ void publish(float (&v)[Rows / 16][8],
                                        float (*tile)[128]) {
  int first = threadIdx.x / 16 * (Rows / 16), col = threadIdx.x % 16 * 4;
#pragma unroll
  for (int r = 0; r < Rows / 16; ++r) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      Float4 four;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        four[j] = v[r][half * 4 + j];
      *(Float4 *)&tile[first + r][col + half * 64] = four;
    }
  }
}

template <int Rows>
__device__ __forceinline__ void project_tile(const Inst &u, const int *input, int ch,
                                              CompactGateTile &sm) {
  float values[Rows / 16][8];
  compact_channel_product<Rows, true>(u, input, ch * groups, groups,
      threadIdx.x / 16 * (Rows / 16), threadIdx.x % 16 * 4, sm.panels, values);
  publish<Rows>(values, sm.projection);
}

__device__ __forceinline__ float convolve(float x, float prev1, float prev2, float prev3,
                                          float4 taps, const float *residual, int index) {
  float acc = fmaf(x, taps.w, x);
  acc = fmaf(prev1, taps.z, acc);
  acc = fmaf(prev2, taps.y, acc);
  acc = fmaf(prev3, taps.x, acc);
  return conv_result(acc, 0.4472135955f, residual, index);
}

// Only the last four convolved rows reach the sampled expert tail. Keep
// their seven raw projections on this CTA, even across two packed M64 panels.
__device__ __noinline__ void suffix(const Inst &u, const Inst &conv, int tokens,
                                    const int64_t *pos, CompactGateTile &sm) {
  const int first = (tokens - 7) / 16 * 16, tid = threadIdx.x;
  const auto *packed = (const int *)matrix_pointer<true>(u, 9);
  const auto *residual = (const float *)matrix_pointer<true>(conv, 5);
  for (int ch = blockIdx.x; ch < panels; ch += gridDim.x) {
    float values[1][8], next[1][8];
    const int *src = packed + size_t(first / 64) * groups * 33 * 64 + first % 64;
    compact_channel_product<16, true>(u, src, ch * groups, groups,
                                      tid / 16, tid % 16 * 4, sm.panels, values);
    if (first + 16 < tokens) {
      int row = first + 16;
      src = packed + size_t(row / 64) * groups * 33 * 64 + row % 64;
      compact_channel_product<16, true>(u, src, ch * groups, groups,
                                        tid / 16, tid % 16 * 4, sm.panels, next);
      publish<16>(next, sm.projection + 16);
    }
    publish<16>(values, sm.projection);
    __syncthreads();
    int c = tid % 128, col = ch * 128 + c;
    float4 taps = ((const float4 *)conv.p[2])[col];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      int row = tokens - 4 + tid / 128 + j * 2, i = row - first, index = row * H + col;
      float x = sm.projection[i][c];
      ((float *)conv.p[0])[index] = convolve(x, sm.projection[i - 1][c], sm.projection[i - 2][c],
                                            sm.projection[i - 3][c], taps, residual, index);
      if (row >= tokens - 3)
        ((float *)conv.p[3])[(pos[row] % 3) * H + col] = x;
    }
    __syncthreads();
  }
}

// Each time tile exports its boundary rows separately. Append the older
// raw rows needed for speculative rollback once at the end of this chunk.
__device__ __forceinline__ void save_rewind(const float projection[][128], float *tails,
    int span, int tokens, int tile, int col, int pitch, int edges) {
  int begin = max(tile * 64, tokens - span);
  int end = min((tile + 1) * 64, tokens - 3);
  if (span <= 3 || begin >= end) return;
  tails += ((tokens + 63) / 64 * edges) * pitch + col;
  for (int i = threadIdx.x; i < (end - begin) * 128; i += 256) {
    int t = begin + i / 128, c = i % 128;
    tails[(t - (tokens - span)) * pitch + c] = projection[t - tile * 64][c];
  }
}

__device__ __noinline__ void project(const Inst &u, const Inst &conv, int tokens,
                                     CompactGateTile &sm) {
  const int tid = threadIdx.x, c = tid % 128;
  const auto *packed = (const int *)matrix_pointer<true>(u, 9);
  const auto *weights = (const float *)matrix_pointer<true>(conv, 2);
  const auto *residual = (const float *)matrix_pointer<true>(conv, 5);
  auto *tails = (float *)matrix_pointer<true>(u, 0);
  auto *out = (float *)matrix_pointer<true>(conv, 0);
  for (int job = blockIdx.x; job < (tokens + 63) / 64 * panels; job += gridDim.x) {
    int tile = job / panels, ch = job % panels, live = min(64, tokens - tile * 64);
    const int *src = packed + size_t(tile) * groups * 33 * 64;
    if (live > 48)
      project_tile<64>(u, src, ch, sm);
    else if (live > 32)
      project_tile<48>(u, src, ch, sm);
    else if (live > 16)
      project_tile<32>(u, src, ch, sm);
    else
      project_tile<16>(u, src, ch, sm);
    __syncthreads();
    save_rewind(sm.projection, tails, conv.k, tokens, tile, ch * 128, H, 3);
    int col = ch * 128 + c, start = tid / 128 * 32, first = max(3, start);
    if (first < live) {
      float4 taps = ((const float4 *)weights)[col];
      float prev1 = sm.projection[first - 1][c], prev2 = sm.projection[first - 2][c];
      float prev3 = sm.projection[first - 3][c];
      for (int row = first; row < min(live, start + 32); ++row) {
        float x = sm.projection[row][c];
        int index = (tile * 64 + row) * H + col;
        out[index] = convolve(x, prev1, prev2, prev3, taps, residual, index);
        prev3 = prev2;
        prev2 = prev1;
        prev1 = x;
      }
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      if (tid < 128) {
        if (j < live)
          out[(tile * 64 + j) * H + col] = sm.projection[j][c];
      } else {
        int row = live - 3 + j;
        if (row >= 0)
          tails[(tile * 3 + j) * H + col] = sm.projection[row][c];
      }
    }
    __syncthreads();
  }
}

__device__ __noinline__ void boundary(const Inst &conv, int tokens, const int64_t *pos) {
  constexpr int strip = 256;
  const auto *tails = (const float *)conv.p[1];
  auto *out = (float *)conv.p[0];
  auto *ring = (float *)conv.p[3];
  const int tiles = (tokens + 63) / 64;
  for (int job = blockIdx.x; job < tiles * (H / strip); job += gridDim.x) {
    int tile = job / (H / strip), col = job % (H / strip) * strip + threadIdx.x;
    float4 taps = ((const float4 *)conv.p[2])[col];
    float prev[3];
#pragma unroll
    for (int j = 0; j < 3; ++j)
      prev[j] = tile ? tails[(tile * 3 - 1 - j) * H + col] :
                pos[0] > j ? ring[((pos[0] - 1 - j) % conv.k) * H + col] : 0.f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      int row = tile * 64 + j;
      if (row >= tokens)
        break;
      int index = row * H + col;
      float x = out[index];
      out[index] = convolve(x, prev[0], prev[1], prev[2], taps, (const float *)conv.p[5], index);
      prev[2] = prev[1];
      prev[1] = prev[0];
      prev[0] = x;
    }
    if (!tile) {
      const float *rewind = tails + tiles * 3 * H + col;
      for (int r = 0; r < conv.k - 3; ++r)
        ring[(pos[tokens - conv.k + r] % conv.k) * H + col] = rewind[r * H];
#pragma unroll
      for (int row = tokens - 3; row < tokens; ++row) {
        int block = row / 64, end = min(tokens, (block + 1) * 64);
        ring[(pos[row] % conv.k) * H + col] = tails[(block * 3 + 3 + row - end) * H + col];
      }
    }
  }
}
} // namespace prefill_output_conv
