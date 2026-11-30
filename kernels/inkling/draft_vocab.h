// The seven DFlash2 mask positions share the target's packed W8 vocabulary.
// The best token in each 64-token bin bounds every other score in that bin.
#include <rocprim/block/block_radix_sort.hpp>

namespace draft_vocab {
constexpr int rows = 7, groups = ink::H / 128, vocab = 200058, width = 128;
constexpr int panels = (vocab + width - 1) / width, bins = 2 * panels, keep = 16;
using Key = uint64_t;

struct Workspace {
  alignas(16) int input[groups][33][8];
  float logits[rows][bins][64];
  Key maxima[rows][bins];
};

__global__ void pack(const _Float16 *hidden, Workspace *ws) {
  int g = blockIdx.x / 2, row = (blockIdx.x % 2) * 4 + threadIdx.x / 64;
  int lane = threadIdx.x % 64;
  if (row == rows) {
    if (lane < 33) ws->input[g][lane][row] = 0;
    return;
  }
  int offset = row * ink::H + g * 128 + lane;
  float x = float(hidden[offset]), y = float(hidden[offset + 64]);
  float peak = ink::maximum(fmaxf(fabsf(x), fabsf(y)));
  float scale = peak > 0.f ? peak / 127.f : 1.f;
  uint32_t lo = uint8_t(ink::quantize_i8(x / scale));
  uint32_t hi = uint8_t(ink::quantize_i8(y / scale));
  lo |= __shfl_down(lo, 1) << 8;
  hi |= __shfl_down(hi, 1) << 8;
  lo |= __shfl_down(lo, 2) << 16;
  hi |= __shfl_down(hi, 2) << 16;
  if (!(lane % 4)) {
    ws->input[g][lane / 4][row] = lo;
    ws->input[g][16 + lane / 4][row] = hi;
  }
  if (!lane) ws->input[g][32][row] = __float_as_int(scale);
}

// Float order followed by ascending token ID gives a total order across
// bins. The six padding columns use a key below every valid score.
__device__ __forceinline__ Key rank_key(float value, int id) {
  uint32_t bits = isnan(value) ? 0x7fc00000u : __float_as_uint(value);
  if (!(bits << 1)) bits = 0;
  uint32_t order = bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
  return (Key(order) << 32) | ~uint32_t(id);
}
__device__ __forceinline__ float score(Key key) {
  uint32_t order = key >> 32;
  return __uint_as_float(order & 0x80000000u ? order ^ 0x80000000u : ~order);
}

__global__ __launch_bounds__(192, 2) void project(const int *weights, const _Float16 *scales,
                                                 Workspace *ws) {
  constexpr int span = 6, threads = span * 32;
  const int tid = threadIdx.x, sub = tid / 32, col = (tid % 32) * 4;
  __shared__ int input[span][33][8];
  __shared__ int partial[span][rows][width];
  __shared__ _Float16 sw[span][width];
  const int tile = blockIdx.x;
  auto w = ink::weight_buffer(weights + size_t(tile) * groups * 32 * width, groups * 32 * width * 4);
  float out[(rows * width + threads - 1) / threads] = {};
#pragma unroll 1
  for (int first = 0; first < groups; first += span) {
    for (int i = tid; i < span * 33 * 8 / 4; i += threads)
      ((int4 *)input)[i] = ((const int4 *)ws->input[first])[i];
    for (int i = tid; i < span * width / 2; i += threads)
      ((uint32_t *)sw)[i] = ((const uint32_t *)(scales + (tile * groups + first) * width))[i];
    __syncthreads();
    ink::WeightWords dots[rows] = {};
#pragma unroll 4
    for (int k = 0; k < 32; ++k) {
      auto b = ink::raw_load4(w, ((sub * 32 + k) * width + col) * 4, first * 16384, 0);
#pragma unroll
      for (int r = 0; r < rows; ++r) {
        int a = input[sub][k][r];
#pragma unroll
        for (int c = 0; c < 4; ++c)
          dots[r][c] = __builtin_amdgcn_sdot4(a, b[c], dots[r][c], false);
      }
    }
#pragma unroll
    for (int r = 0; r < rows; ++r)
      *(ink::WeightWords *)&partial[sub][r][col] = dots[r];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < (rows * width + threads - 1) / threads; ++j) {
      int index = j * threads + tid, r = index / width, c = index % width;
      if (r < rows) {
#pragma unroll
        for (int g = 0; g < span; ++g)
          out[j] = fmaf(float(partial[g][r][c]), __int_as_float(input[g][32][r]) * float(sw[g][c]), out[j]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int j = 0; j < (rows * width + threads - 1) / threads; ++j) {
    int index = j * threads + tid, r = index / width, c = index % width;
    if (r < rows) {
      int id = tile * width + c, lane = tid % 64;
      int bin = id / 64;
      ws->logits[r][bin][lane] = out[j];
      uint32_t peak = id < vocab ? uint32_t(rank_key(out[j], id) >> 32) : 0;
#pragma unroll
      for (int distance = 32; distance; distance >>= 1)
        peak = max(peak, __shfl_xor(peak, distance));
      // On equal maxima every token in the earlier bin has a smaller ID.
      if (!lane) ws->maxima[r][bin] = (Key(peak) << 32) | ~uint32_t(bin);
    }
  }
}

// A discarded bin already has at least sixteen other tokens ahead of its
// maximum. Only the leading sixteen bins can contribute to the final answer.
__global__ void select(const Workspace *ws, float *scores, int64_t *ids,
                       const draft::F4 *hidden, const draft::F4 *weight, _Float16 *projection) {
  if (blockIdx.x >= rows) {
    const int first = ((blockIdx.x - rows) * 4 + threadIdx.x / 64) * 2;
    draft::small_rows<rows>(hidden, weight, projection, rows, 256, ink::H, first);
    return;
  }
  using BinSort = rocprim::block_radix_sort<Key, 256, (bins + 255) / 256>;
  using TokenSort = rocprim::block_radix_sort<Key, 256, 4>;
  __shared__ union {
    typename BinSort::storage_type buckets;
    typename TokenSort::storage_type tokens;
  } storage;
  __shared__ int best_bins[keep];
  int row = blockIdx.x, tid = threadIdx.x;
  constexpr int per_lane = (bins + 255) / 256;
  Key maxima[per_lane];
#pragma unroll
  for (int j = 0; j < per_lane; ++j) {
    int bin = 256 * j + tid;
    maxima[j] = bin < bins ? ws->maxima[row][bin] : 0;
  }
  BinSort().sort_desc(maxima, storage.buckets);
  if (tid * per_lane < keep) {
#pragma unroll
    for (int j = 0; j < per_lane; ++j)
      if (tid * per_lane + j < keep)
        best_bins[tid * per_lane + j] = int(~uint32_t(maxima[j]));
  }
  __syncthreads();
  Key candidate[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int bin = best_bins[4 * j + tid / 64], lane = tid % 64, id = bin * 64 + lane;
    candidate[j] = id < vocab ? rank_key(ws->logits[row][bin][lane], id) : 0;
  }
  TokenSort().sort_desc(candidate, storage.tokens);
  if (tid < keep / 4) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      scores[row * keep + 4 * tid + j] = score(candidate[j]);
      ids[row * keep + 4 * tid + j] = ~uint32_t(candidate[j]);
    }
  }
}
} // namespace draft_vocab

extern "C" size_t ink_draft_vocab_workspace_bytes() { return sizeof(draft_vocab::Workspace); }

static int draft_shortlist(const void *hidden, const int *weights, const void *scales,
    void *workspace, float *scores, int64_t *ids, const void *selector_weight,
    void *projected, hipStream_t stream) {
  using namespace draft_vocab;
  auto *ws = (Workspace *)workspace;
  hipLaunchKernelGGL(pack, dim3(2 * groups), dim3(256), 0, stream, (const _Float16 *)hidden, ws);
  if (hipError_t err = hipGetLastError()) return err;
  hipLaunchKernelGGL(project, dim3(panels), dim3(192), 0, stream, weights, (const _Float16 *)scales, ws);
  if (hipError_t err = hipGetLastError()) return err;
  hipLaunchKernelGGL(select, dim3(rows + (projected ? 32 : 0)), dim3(256), 0, stream, ws, scores, ids,
                     (const draft::F4 *)hidden, (const draft::F4 *)selector_weight, (_Float16 *)projected);
  return hipGetLastError();
}

extern "C" int ink_draft_vocab_top16(const void *hidden, const int *weights, const void *scales,
    void *workspace, float *scores, int64_t *ids, hipStream_t stream) {
  return draft_shortlist(hidden, weights, scales, workspace, scores, ids, nullptr, nullptr, stream);
}

// The final vocabulary reduction uses only seven workgroups. Share its launch
// with the 32 independent workgroups of the selector's hidden projection.
extern "C" int ink_draft_vocab_project(const void *hidden, const int *weights, const void *scales,
    void *workspace, float *scores, int64_t *ids, const void *selector_weight,
    void *projected, hipStream_t stream) {
  if (!selector_weight || !projected) return hipErrorInvalidValue;
  return draft_shortlist(hidden, weights, scales, workspace, scores, ids, selector_weight, projected, stream);
}
