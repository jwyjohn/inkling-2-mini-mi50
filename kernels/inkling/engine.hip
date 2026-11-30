// A single resident gfx906 grid interprets a model-specific schedule. The host
// constructs it once. Each instruction is a data-parallel phase of the same
// launch.
#include "engine.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>

namespace ink {
constexpr int H = 2304, D = 128, threads = 256;
using half_t = __half;
template <int Distance>
__device__ __forceinline__ float row_left(float value) {
  int bits = __builtin_amdgcn_mov_dpp(__float_as_int(value), 0x100 + Distance,
                                      0xf, 0xf, false);
  return __int_as_float(bits);
}

__device__ __forceinline__ float sum_row16(float v) {
  v += row_left<8>(v);
  v += row_left<4>(v);
  v += row_left<2>(v);
  return v + row_left<1>(v);
}

__device__ float sum(float a) {
  for (int d = 32; d; d >>= 1)
    a += __shfl_down(a, d);
  return __shfl(a, 0);
}
__device__ float maximum(float a) {
  for (int d = 32; d; d >>= 1)
    a = fmaxf(a, __shfl_down(a, d));
  return __shfl(a, 0);
}
__device__ void counter_sync(uint32_t *b, uint32_t &epoch) {
  __syncthreads();
  if (!threadIdx.x) {
    if (__hip_atomic_fetch_add(b, 1u, __ATOMIC_ACQ_REL,
                               __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1) {
      __hip_atomic_store(b, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      __hip_atomic_store(b + 1, epoch + 1, __ATOMIC_RELEASE,
                         __HIP_MEMORY_SCOPE_AGENT);
    } else
      while (__hip_atomic_load(b + 1, __ATOMIC_ACQUIRE,
                               __HIP_MEMORY_SCOPE_AGENT) == epoch)
        __builtin_amdgcn_s_sleep(1);
  }
  ++epoch;
  __syncthreads();
  __atomic_thread_fence(__ATOMIC_ACQUIRE);
}
// Each resident workgroup publishes its own sequence number. One wave
// checks the sixty releases together, without serializing atomic increments
// from all CUs through one word. Faster CUs may already be one epoch ahead.
template <bool TwoSets = false>
__device__ void flag_sync(uint32_t *flags, uint32_t &epoch, int active) {
  __syncthreads();
  ++epoch;
  if (threadIdx.x < 64) {
    int lane = threadIdx.x;
    if (!lane && blockIdx.x < active)
      __hip_atomic_store(flags + blockIdx.x, epoch, __ATOMIC_RELEASE,
                         __HIP_MEMORY_SCOPE_AGENT);
    for (;;) {
      uint32_t seen = lane < active ?
          __hip_atomic_load(flags + lane, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) : epoch;
      if constexpr (TwoSets) {
        if (lane + 64 < active) {
          uint32_t high = __hip_atomic_load(flags + lane + 64, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
          seen = min(seen, high);
        }
      }
      if (__all(seen >= epoch))
        break;
      __builtin_amdgcn_s_sleep(1);
    }
  }
  __syncthreads();
  __atomic_thread_fence(__ATOMIC_ACQUIRE);
}
template <bool Distributed>
__device__ void sync(uint32_t *barrier, uint32_t &epoch, int active = gridDim.x) {
  if constexpr (Distributed)
    flag_sync(barrier, epoch, active);
  else
    counter_sync(barrier, epoch);
}
__device__ int dot4(int a, int b, int v) {
  asm("v_dot4_i32_i8 %0, %1, %2, %0" : "+v"(v) : "v"(a), "v"(b));
  return v;
}
// The caller has already scaled the symmetric INT8 range to [-127,127].
// At 1.5 * 2^23 adjacent FP32 values are one unit apart, and the low byte
// of the constant is zero. A nearest-even addition places the signed
// result directly in that byte. Keep it separate from the scale multiply
// so inputs that rounded to an exact half retain their original tie.
__device__ __forceinline__ int8_t quantize_i8(float scaled) {
  float biased;
  asm("v_add_f32 %0, %1, %2" : "=v"(biased) : "s"(0x1.8p23f), "v"(scaled));
  return static_cast<int8_t>(__float_as_uint(biased));
}

__device__ __forceinline__ uint32_t pack_i8(float x, float y, float z, float w) {
  return uint8_t(quantize_i8(x)) | (uint32_t(uint8_t(quantize_i8(y))) << 8) |
         (uint32_t(uint8_t(quantize_i8(z))) << 16) | (uint32_t(uint8_t(quantize_i8(w))) << 24);
}

// Reuse one double reciprocal for the 2304 scalar coefficients of a row.
// For normal binary32 a/b, the 24-bit significand of b puts a quotient
// at least 2^-49 (relative) from a binary32 rounding midpoint. A dyadic
// quotient has at most 24 significant bits and is representable itself.
// The two binary64 roundings stay within that gap. Tiny quotients round
// to the same zero INT8 coefficient. The caller keeps the FP32 scale.
__device__ __forceinline__ float row_quotient(float value, double inverse) {
  return float(double(value) * inverse);
}

// Decode quantizes four channels at a time against one g128 scale. Keep
// the rounded FP32 quotient used by the byte packer for each channel.
__device__ __forceinline__ uint32_t pack_scaled_row(float4 v, float scale) {
  double inverse = 1.0 / double(scale);
  return pack_i8(row_quotient(v.x, inverse), row_quotient(v.y, inverse),
                 row_quotient(v.z, inverse), row_quotient(v.w, inverse));
}

// clang-format off
// A negative first header entry identifies the compact route table. Legacy
// programs and short batches retain the original per-expert row stride.
__device__ __forceinline__ const int *expert_routes(const int *table, int tokens, int expert) {
  if (tokens >= compact_prefill_min_rows && table[0] < 0)
    return table - table[expert];
  return table + expert * (tokens + 1);
}

#include "gemm.h"
#include "gemv.h"
#include "expert.h"
#include "decode_expert.h"
#include "compact_expert.h"
#include "projection.h"
#include "output_quant.h"
#ifndef INKLING_COMPACT_PREFILL
#include "channel_projection.h"
#endif
#include "vocab.h"
#include "norm.h"
#ifdef INKLING_COMPACT_PREFILL
#include "prefill_output_conv.h"
#endif
#ifndef INKLING_COMPACT_PREFILL
#include "decode_projection.h"
#endif
#include "moe_residual.h"
#include "router.h"
#include "decode_mix.h"
#include "controller.h"
#include "control_product.h"
// clang-format on
struct KV {
  int8_t k[D], v[D];
  half_t sk, sv;
};

#include "attention.h"
#include "decode_attention.h"
#include "relative.h"
#include "decode_setup.h"
#include "prefill_cache.h"
#ifdef INKLING_COMPACT_PREFILL
#include "projected_local_kv.h"
#endif
#include "verify_controls.h"
template <bool WaveMax = false>
__device__ __forceinline__ void select_experts(const float *x, const float *a,
                                               int *ids, float *weights, int t,
                                               int lane) {
  float p0 = 1.f / (1.f + expf(-x[t * 128 + lane]));
  float p1 = 1.f / (1.f + expf(-x[t * 128 + 64 + lane]));
  float s0 = p0 + a[lane], s1 = p1 + a[lane + 64];
  float den = 0.f, weight = 0.f;
  int id = 0;
  for (int z = 0; z < 8; ++z) {
    float hi = fmaxf(s0, s1);
    if constexpr (WaveMax) {
      hi = flash::dpp_max16(hi);
      hi = fmaxf(hi, __shfl_xor(hi, 16));
      hi = fmaxf(hi, __shfl_xor(hi, 32));
    } else {
      hi = maximum(hi);
    }
    unsigned long long low_mask = __ballot(s0 == hi),
                       high_mask = __ballot(s1 == hi);
    int best = low_mask ? (__ffsll(low_mask) - 1) : (63 + __ffsll(high_mask));
    float prob = __shfl(best < 64 ? p0 : p1, best % 64);
    if (z == lane) {
      id = best;
      weight = prob;
    }
    den += prob;
    if (lane == best)
      s0 = -INFINITY;
    if (lane + 64 == best)
      s1 = -INFINITY;
  }
  if (lane < 8) {
    ids[t * 8 + lane] = id;
    weights[t * 8 + lane] = 8 * weight / den;
  }
}

// Higher corrected scores rank first. Equal scores keep the smaller
// expert ID, including scores whose only bit difference is signed zero.
__device__ __forceinline__ uint64_t route_key(float score, int expert) {
  uint32_t bits = score == 0.f ? 0 : __float_as_uint(score);
  uint32_t ordered = bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
  return (uint64_t(ordered) << 32) | uint32_t(127 - expert);
}

template <int Delta>
__device__ __forceinline__ uint64_t route_peer(uint64_t key) {
  auto permute = [](uint32_t v) -> uint32_t {
    if constexpr (Delta < 32)
      return __builtin_amdgcn_ds_swizzle(v, (Delta << 10) | 31);
    return __shfl_xor(v, Delta);
  };
  return (uint64_t(permute(key >> 32)) << 32) | permute(uint32_t(key));
}

template <int Delta>
__device__ __forceinline__ uint64_t route_exchange(uint64_t key, bool descending) {
  uint64_t other = route_peer<Delta>(key);
  return ((key > other) == descending) ? key : other;
}

__device__ __forceinline__ uint64_t sort_eight_routes(uint64_t k, int lane) {
  k = route_exchange<1>(k, ((lane ^ (lane >> 1)) & 1) == 0);
  k = route_exchange<2>(k, ((lane ^ (lane >> 1)) & 2) == 0);
  k = route_exchange<1>(k, ((lane ^ (lane >> 2)) & 1) == 0);
  k = route_exchange<4>(k, !(lane & 4));
  k = route_exchange<2>(k, !(lane & 2));
  return route_exchange<1>(k, !(lane & 1));
}

__device__ __forceinline__ uint64_t merge_eight_routes(uint64_t k, uint64_t mirror, int lane) {
  k = k > mirror ? k : mirror;
  k = route_exchange<4>(k, !(lane & 4));
  k = route_exchange<2>(k, !(lane & 2));
  return route_exchange<1>(k, !(lane & 1));
}

// Eight lanes retain a sorted list of their eight best experts. Merge
// two lists by comparing mirrored ranks and sorting their eight winners.
__device__ __noinline__ void select_decode_routes(const float *raw, const float *bias,
    int *ids, float *weights, int lane) {
  float p0 = 1.f / (1.f + expf(-raw[lane]));
  float p1 = 1.f / (1.f + expf(-raw[64 + lane]));
  float s0 = p0 + bias[lane], s1 = p1 + bias[64 + lane];
  if (__any(!isfinite(s0) || !isfinite(s1))) {
    select_experts<true>(raw, bias, ids, weights, 0, lane);
    return;
  }
  uint64_t a = sort_eight_routes(route_key(s0, lane), lane);
  uint64_t b = sort_eight_routes(route_key(s1, 64 + lane), lane);
  uint64_t k = merge_eight_routes(a, route_peer<7>(b), lane);
  k = merge_eight_routes(k, route_peer<15>(k), lane);
  k = merge_eight_routes(k, route_peer<23>(k), lane);
  k = merge_eight_routes(k, route_peer<39>(k), lane);
  int id = 127 - int(uint32_t(k));
  float low = __shfl(p0, id & 63), high = __shfl(p1, id & 63);
  float prob = id < 64 ? low : high, den = 0.f;
#pragma unroll
  for (int z = 0; z < 8; ++z)
    den += __shfl(prob, z);
  if (lane < 8) {
    ids[lane] = id;
    weights[lane] = 8 * prob / den;
  }
}

#ifdef INKLING_COMPACT_PREFILL
// A stripe contains 32 tokens. An expert selected once per token needs
// one bit per token for its count and stable slot rank.
__device__ __noinline__ void select_route_stripes(const Inst &route, int rows,
    unsigned (&mask)[8][128], int first_row) {
  int tid = threadIdx.x, lane = tid % 64, wave = tid / 64;
  int *rank = (int *)route.p[4], *counts = rank + rows * 8;
  auto *ids = (int *)route.p[0];
  int *selected = (int *)&mask + 256;
  for (int stripe = first_row / 32 + blockIdx.x; stripe < (rows + 31) / 32; stripe += gridDim.x) {
    if (tid < 128) mask[0][tid] = 0;
    if (!tid) mask[1][0] = 0;
    int first = stripe * 32;
    for (int r = wave; r < min(32, rows - first); r += 4) {
      int t = first + r;
      select_decode_routes((const float *)route.p[1] + t * 128, (const float *)route.p[2],
                           selected + r * 8, (float *)route.p[3] + t * 8, lane);
    }
    __syncthreads();
    int slot = first * 8 + tid;
    bool live = slot < rows * 8;
    int expert = live ? selected[tid] : 0;
    unsigned bit = 1u << (tid / 8), prior = 0;
    if (live) {
      ids[slot] = expert;
      prior = atomicOr(&mask[0][expert], bit);
    }
    if (prior & bit) atomicOr(&mask[1][0], 1u);
    __syncthreads();
    // Save the branch decision before the fallback reuses the flag row.
    bool repeated = __builtin_amdgcn_readfirstlane(mask[1][0]) != 0;
    __syncthreads();
    if (!repeated) {
      if (live)
        rank[slot] = __popc(mask[0][expert] & (bit - 1));
      if (tid < 128)
        counts[stripe * 128 + tid] = __popc(mask[0][tid]);
    } else {
      // Preserve slot ordering for duplicate IDs from exceptional router scores.
      for (int i = tid; i < 8 * 128; i += 256) mask[i / 128][i % 128] = 0;
      __syncthreads();
      bit = 1u << (tid % 32);
      if (live) atomicOr(&mask[tid / 32][expert], bit);
      __syncthreads();
      if (live) {
        int before = __popc(mask[tid / 32][expert] & (bit - 1));
        for (int w = 0; w < tid / 32; ++w) before += __popc(mask[w][expert]);
        rank[slot] = before;
      }
      if (tid < 128) {
        int n = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) n += __popc(mask[w][tid]);
        counts[stripe * 128 + tid] = n;
      }
    }
    __syncthreads();
  }
}
#endif

// One CTA computes all routing rows. Its first wave groups the selected
// slots while the rest of the grid quantizes the independent expert input.
__device__ __noinline__ void verify_moe_input(const Inst &u, int tokens,
                                              int *local_ids) {
  int tid = threadIdx.x, lane = tid % 64;
  if (blockIdx.x) {
    for (int j = (blockIdx.x - 1) * 4 + tid / 64; j < tokens * (H / 128);
         j += (gridDim.x - 1) * 4) {
      int off = j * 128 + lane;
      const float *src = (const float *)u.p[7] + off;
      float lo = src[0], hi = src[64],
            mx = maximum(fmaxf(fabsf(lo), fabsf(hi)));
      float scale = mx > 0 ? mx / 127.f : 1.f;
      if (!lane)
        ((float *)u.p[8])[j] = scale;
      if ((tokens >= 2 && tokens <= 8) || (tokens == 1 && u.mode))
        store_expert_words((int *)u.p[6] + 32 * j, lane, lo, hi, scale);
      else {
        ((int8_t *)u.p[6])[off] = quantize_i8(lo / scale);
        ((int8_t *)u.p[6])[off + 64] = quantize_i8(hi / scale);
      }
    }
    return;
  }
  if (tokens == 1 && u.mode) {
    if (tid < 64)
      select_experts<true>((const float *)u.p[1], (const float *)u.p[2],
                           (int *)u.p[0], (float *)u.p[3], 0, lane);
    return;
  }
  int *table = (int *)u.p[4], *tiles = (int *)u.p[5];
  if (tid < 128)
    table[tid * (tokens + 1)] = 0;
  for (int t = tid / 64; t < tokens; t += 4)
    select_experts<true>((const float *)u.p[1], (const float *)u.p[2],
                         local_ids, (float *)u.p[3], t, lane);
  __syncthreads();
  if (tid >= 64)
    return;
  bool live = lane < tokens * 8;
  int e = live ? local_ids[lane] : 0;
  if (live)
    ((int *)u.p[0])[lane] = e;
  write_verify_tiles(e, lane, tokens, live, table, tiles);
}
union TilesLDS {
  DecodeRouterRows router_rows;
  DecodeControlTile control_row;
  DecodeExpertTile expert_row;
#ifndef INKLING_COMPACT_PREFILL
  decode_projection::Tile single_projection;
#endif
  int output_words[output_projection::words][4];
  float bank[2 * H];
  MixTile mix;
  MoeHistory moe_history;
  ControllerTile controller;
  control_product::Tile control_product;
  GemmTile gemm;
  ExpertTile expert;
  vocab::Tile vocab;
  vocab::DecodeTile vocab_row;
  router::Shared router;
  ExpertGateTile gate;
  flash::Shared attention;
  flash::VerifyStream stream;
  DecodePartials decode_partials;
  DecodeMergeTile decode_merge;
};

union CompactTiles {
  vocab::DecodeTile vocab_row;
  PrefillMoeHistory expert_history;
  PrefillCacheRows cache_rows;
  unsigned route_mask[8][128];
  int norm_words[H / 4][8];
  int output_words[output_projection::words][4];
  float bank[2 * H];
  MixStorage<3> mix;
  MoeHistory moe_history;
  ControllerStorage<32> controller;
  BlendPanels blend;
  control_product::Storage<32> control_product;
  GemmTile gemm;
  router::Storage<32> router;
#ifdef INKLING_COMPACT_PREFILL
  router::DirectPanels direct_router;
  router::TailRows tail_router;
#endif
  CompactGateTile gate;
  flash::CompactShared attention;
};
static_assert(sizeof(CompactTiles) == 32768);

__device__ __noinline__ void short_rows(const Inst *children, int mask,
                                         TilesLDS &tile, int row) {
  while (mask) {
    int i = __builtin_ctz(mask);
    mask &= mask - 1;
    const Inst &u = children[i];
    if (u.op == Norm) {
      float *dst = (float *)u.p[0] + row * H;
      const float *src = (const float *)u.p[1] + row * H;
      if (u.p[3])
        norm_short<true>(dst, src, (const float *)u.p[2], tile.gemm.as, (int *)u.p[3]);
      else
        norm_short(dst, src, (const float *)u.p[2], tile.gemm.as);
    } else if (u.op == BankMix)
      bank_mix<true>(u, row + 1, tile.bank, row);
    else if (u.n == 2)
      mix_short<2, true>(u, row + 1, tile.mix, row);
    else if (u.n == 3)
      mix_short<3, true>(u, row + 1, tile.mix, row);
    else if (u.n == 4)
      mix_short<4, true>(u, row + 1, tile.mix, row);
    else
      mix_short<5, true>(u, row + 1, tile.mix, row);
  }
}

// Top-level operations of a packed single-token schedule. Child instructions
// are consumed by their owning operation. The generic grid still interprets
// other weight layouts, ungrouped operations and older instruction streams.
__host__ __device__ __forceinline__ bool native_decode_op(int op) {
  switch (op) {
  case Embed:
  case Norm:
  case DecodeRows:
  case DecodeResidualMix:
  case DecodeAttentionSetup:
  case AttentionProjections:
  case Attention:
  case MergeAttention:
  case DecodeOutputConv:
  case DecodeRouterInput:
  case DecodeGateActivation:
  case DecodeDownActivation:
  case MoeResidual:
  case ParallelControllers:
  case DecodeControlDown:
  case ControllerBlend:
  case DecodeVocabulary:
    return true;
  default:
    return false;
  }
}

// W13 may send its output directly to W2's activation pack when their
// routing lists, output buffer and intermediate dimensions all match.
__device__ __forceinline__ bool paired_expert_gate(const Inst &gate, const Inst &pack) {
  return pack.op == QuantizePacked && pack.p[1] == gate.p[0] && pack.p[6] &&
         pack.p[4] == gate.p[6] && pack.p[5] == gate.p[8] && pack.k * 2 == gate.n;
}

// The final two convolutions consume at most 22 tile-aligned attention
// rows. Their existing short-verify scratch holds 15 rows times 64 splits.
template <int Heads, bool Distributed, class Storage>
__device__ __forceinline__ void prefill_queries(const Inst &u, Storage &sm, int tokens,
    int context, int first, int rows, int head0, bool sampled_suffix,
    uint32_t *barrier, uint32_t &epoch) {
  constexpr int pieces = 15;
  static_assert(22 * pieces <= 15 * 64);
  if constexpr (__is_same(Storage, flash::CompactShared)) {
    if (sampled_suffix && first > 0 && rows <= 22 && tokens >= 2048 && context >= 4096 &&
        !u.mode && (uintptr_t)u.p[1] == 6 && u.p[7]) {
      int tiles = (rows + flash::QT - 1) / flash::QT;
      for (int j = blockIdx.x; j < tiles * Heads * pieces; j += gridDim.x) {
        int head = head0 + j / pieces % Heads;
        int t0 = first + (j / (pieces * Heads)) * flash::QT;
        flash::tile<false, true, true, 4, pieces>(u, sm, tokens, context, head, t0,
            j % pieces, first, Heads * 3, head0);
      }
      sync<Distributed>(barrier, epoch);
      const int wave = (blockIdx.x * blockDim.x + threadIdx.x) / 64;
      const int lane = threadIdx.x % 64;
      for (int j = wave; j < rows * Heads * 3; j += gridDim.x * (blockDim.x / 64)) {
        int row = j / (Heads * 3), h = head0 * 3 + j % (Heads * 3);
        const float *parts = (const float *)u.p[7] + (row * 24 + h) * pieces * (D + 2);
        const float *mine = parts + (lane % pieces) * (D + 2);
        float peak = mine[D], mass = mine[D + 1];
        float scale = __builtin_amdgcn_exp2f(peak - maximum(peak));
        float lo = 0.f, hi = 0.f, den = 0.f;
#pragma unroll
        for (int i = 0; i < pieces; ++i) {
          float w = __shfl(scale, i);
          const float *v = parts + i * (D + 2) + lane;
          lo = fmaf(w, v[0], lo);
          hi = fmaf(w, v[64], hi);
          den = fmaf(w, __shfl(mass, i), den);
        }
        float *dst = (float *)u.p[0] + ((first + row) * 24 + h) * D + lane;
        float inv = den > 0.f ? 1.f / (den * flash::PSCALE) : 0.f;
        dst[0] = lo * inv;
        dst[64] = hi * inv;
      }
      return;
    }
  }
  flash::packed_queries<Heads>(u, sm, tokens, context, first, rows, head0);
}

// The host limits each private relative-bias buffer to this many FP32 query
// rows. Both grids retire all readers before the next slice overwrites it.
constexpr int relative_scratch_rows = 4096;

template <bool Decode, int Batch = 0, bool Distributed = false,
          bool Compact = false, bool NativeDecode = false, bool CaptureFeatures = false>
__global__ __launch_bounds__(threads, Compact ? 2 : 1) void engine(
    const Inst *code, int count, int rows, const int *ids,
    const int64_t *positions, float *result, uint32_t *barrier,
    uint64_t *trace, uint32_t *next_flags = nullptr,
    const Inst *sample_head = nullptr, vocab::Winner *sample_max = nullptr,
    int *verified_tokens = nullptr) {
  if constexpr (Distributed) {
    if (next_flags && !threadIdx.x)
      next_flags[blockIdx.x] = 0;
  }
  const int tid = blockIdx.x * threads + threadIdx.x,
            step = gridDim.x * threads;
  const int wave = tid / 64, lane = tid % 64, waves = step / 64;
  using Storage =
      typename std::conditional<Compact, CompactTiles, TilesLDS>::type;
  __shared__ Storage tile;
  if constexpr (Compact)
    __builtin_assume(rows >= compact_prefill_min_rows);
  // On a single stream the final arrival leaves the count at zero and
  // publishes the completed epoch. No CTA can advance the new launch's
  // first barrier until every CTA has taken its initial epoch.
  uint32_t epoch = Compact ? __hip_atomic_load(barrier + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : 0;
  int first_attention_row = 0, first_expert_row = 0, first_captured_row = 0;
  bool route_ranks_ready = false;
#ifdef INKLING_CODED_W13
  const void *coded_matrix = nullptr;
#endif
  // The short verifier has no prefill GEMM or flash-prefill phases. Keep
  // their scratch/register requirements out of the resident decode grid.
  if constexpr (Batch == -1)
    __builtin_assume(rows >= 2 && rows < 8);
  const int T = Decode ? 1 : (Batch > 0 ? Batch : rows);
  if (trace && !tid)
    trace[0] = __builtin_amdgcn_s_memrealtime();
  // Compact prefill always uses M64 activation panels. The general
  // interpreter switches to the same packing at 512 rows.
  // Capturing the final draft feature consumes every retained hidden row.
  // Only the ordinary sampled program can trim computation to its last row.
  const bool trim_sample = Compact && sample_head && count >= 2 && code[count - 2].op != Capture;
  // Only ink_prefill_history supplies a validated head with no winner buffer.
  // Keep count intact for the suffix fusions while omitting the final Norm,
  // MixNorm and vocabulary projection once the last convolution ring is durable.
  const bool history_only = Compact && sample_head && !sample_max;
  const int end = history_only ? count - 3 : count;
  const bool wide_panels = Compact || T >= 512;
  const bool packed_prefill = !Decode && (Compact || T >= 128);
  for (int pc = 0; pc < end; ++pc) {
    const Inst &u = code[pc];
    const int n = u.n, k = u.k, m = u.mode;
    float *y = (float *)u.p[0];
    const float *x = (float *)u.p[1], *a = (float *)u.p[2],
                *b = (float *)u.p[3], *c = (float *)u.p[4];
    // Single-position decode reads its eight routes directly. Flash finishes
    // the attention reduction within its own phase.
#ifdef INKLING_CODED_W13
    if constexpr (!Decode && !Compact && Batch == 0) {
      if (T > 8 && T < 16 && u.op == RestoreExpertGate && u.mode) {
        // The next routed W13 reads the W8 dictionaries directly.
        coded_matrix = u.p[1];
        if (trace && !tid)
          trace[pc + 1] = __builtin_amdgcn_s_memrealtime();
        continue;
      }
    }
#endif
    if ((!packed_prefill && u.op == PrepareAttention && !u.p[3]) ||
        (Decode && (u.op == Group || u.op == Tiles)) ||
        (u.op == PackExpertInput && (Decode || (T < 16 && m >= 2))) ||
        (T >= 16 && u.op == MergeAttention)) {
      if (trace && !tid)
        trace[pc + 1] = __builtin_amdgcn_s_memrealtime();
      continue;
    }
    // Every workgroup waits. Row-only stages publish flags only from the
    // contiguous prefix of workgroups that actually read or wrote operands.
    int active = gridDim.x;
    switch (u.op) {
    case DecodeRouterInput:
    case DecodeRouter:
      if constexpr (Decode) {
        int children = u.op == DecodeRouterInput ? n : 0;
        const Inst &router = code[pc + (children ? children + 1 : 0)];
        const float *input = (const float *)router.p[1];
        const bool staged = children && gridDim.x == 60;
        const int producers = staged ? 60 : (128 + H / 128 + 3) / 4;
        if (staged)
          prefetch_router_weights(router, tile.router_rows);
        if (children) {
          float *row = staged ? tile.router_rows.input : tile.bank;
          const Inst &norm = code[pc + 1];
          if (children == 2) {
            const Inst &mix = code[pc + 2];
            decode_mix_scores(norm, mix, y, row);
            sync<Distributed>(barrier, epoch, mix.n);
            if (blockIdx.x < producers) {
              if (mix.n == 2)
                decode_mix_output<2,true>(mix, y, row + H, row);
              else if (mix.n == 3)
                decode_mix_output<3,true>(mix, y, row + H, row);
              else if (mix.n == 4)
                decode_mix_output<4,true>(mix, y, row + H, row);
              else
                decode_mix_output<5,true>(mix, y, row + H, row);
              __syncthreads();
            }
          } else if (blockIdx.x < producers) {
            norm_short(row, (const float *)norm.p[1],
                       (const float *)norm.p[2], row + H);
          }
          input = row;
          if (trace && !tid) {
            uint64_t end = __builtin_amdgcn_s_memrealtime();
            for (int i = 0; i <= children; ++i) trace[pc + 1 + i] = end;
          }
          pc += children + 1;
        }
        if (staged) {
          wait_global_to_lds();
          decode_router_inputs<true>(router, input, &tile.router_rows.weights[0][0]);
        } else {
          decode_router_inputs(router, input);
        }
        sync<Distributed>(barrier, epoch, producers);
        if (router.mode == 1 && pc + 1 < count) {
          const Inst &gu = code[pc + 1];
          if ((gu.op == DecodeGateUp || gu.op == DecodeGateActivation) && gu.p[5] == router.p[0] &&
              gu.p[1] == router.p[5] && gu.p[4] == router.p[6] &&
              (gu.op != DecodeGateActivation || gu.p[6] == router.p[4])) {
            // The global route list becomes visible at the W13 barrier.
            // Each CTA can start W13 immediately with its own selection.
            int *ids = tile.expert_row.ids;
            float *weights = tile.expert_row.probabilities;
            if (threadIdx.x < 64)
              select_decode_routes((const float *)router.p[7], (const float *)router.p[3],
                                   ids, weights, lane);
            else if (gu.op == DecodeGateActivation && gu.p[7])
              load_gate_input(gu, tile.expert_row);
            __syncthreads();
            if (!blockIdx.x && threadIdx.x < 8) {
              ((int *)router.p[0])[lane] = ids[lane];
              ((float *)router.p[4])[lane] = weights[lane];
            }
            if (trace && !tid)
              trace[pc + 1] = __builtin_amdgcn_s_memrealtime();
            dispatch_expert_row<H / 128>(gu, tile.expert_row, ids, weights);
            ++pc;
            break;
          }
        }
        active = 1;
        if (!wave)
          select_decode_routes((const float *)router.p[7], (const float *)router.p[3],
                               (int *)router.p[0], (float *)router.p[4], lane);
      }
      break;
    case DecodeOutputConv:
#ifndef INKLING_COMPACT_PREFILL
      if constexpr (Decode)
        decode_projection::output_conv(u, positions[0], tile.single_projection);
#endif
      break;
    case DecodeGateActivation:
    case DecodeGateUp:
      if constexpr (Decode)
        dispatch_expert_row<H / 128>(u, tile.expert_row);
      break;
    case DecodeDownActivation:
    case DecodeExpertDown:
      if constexpr (Decode)
        dispatch_expert_row<9>(u, tile.expert_row);
      break;
    case VerifyAttentionSetup:
      if constexpr (NativeDecode) break;
      if constexpr (!Decode && !Compact) {
        if (T >= 2 && T <= 8) {
          if (m)
            setup_verify_attention<true>(code + pc + 1, T, positions, tile.gemm.as, k != 0);
          else
            setup_verify_attention<false>(code + pc + 1, T, positions, tile.gemm.as, k != 0);
          sync<Distributed>(barrier, epoch);
          if (trace && !tid) {
            uint64_t end = __builtin_amdgcn_s_memrealtime();
            for (int i = 0; i <= n; ++i) trace[pc + i + 1] = end;
          }
          pc += n;
          continue;
        }
      }
      if (trace && !tid) trace[pc + 1] = __builtin_amdgcn_s_memrealtime();
      continue;
    case DecodeRows:
      if constexpr (!Compact) {
        if (T <= 8) {
          // A chain and all of its dependencies stay on the same CU per row.
          if constexpr (Decode) {
            if (blockIdx.x < k)
              short_rows(code + pc + 1, (uintptr_t)u.p[blockIdx.x], tile, 0);
          } else {
            for (int job = blockIdx.x; job < T * k; job += gridDim.x)
              short_rows(code + pc + 1, (uintptr_t)u.p[job % k], tile, job / k);
          }
          sync<Distributed>(barrier, epoch, min(int(gridDim.x), T * k));
          if (trace && !tid) {
            uint64_t end = __builtin_amdgcn_s_memrealtime();
            for (int i = 0; i <= n; ++i) trace[pc + i + 1] = end;
          }
          pc += n;
          continue;
        }
      }
      if (trace && !tid) trace[pc + 1] = __builtin_amdgcn_s_memrealtime();
      continue;
    case DecodeResidualMix:
    case DecodeAttentionSetup:
      if constexpr (!Decode && !Compact) {
        if (u.op == DecodeResidualMix && T >= 2 && T <= 8) {
          const Inst &mix = code[pc + 2];
          int sources = T * k;
          if (blockIdx.x < sources)
            decode_mix_scores<true>(code[pc + 1], mix, y, tile.bank, blockIdx.x / k, blockIdx.x % k);
          sync<Distributed>(barrier, epoch, sources);
          int pieces = mix.op == MixNorm ? 1 : H / 256;
          for (int job = blockIdx.x; job < T * pieces; job += gridDim.x) {
            int row = job / pieces, piece = job % pieces;
            if (k == 2) decode_mix_output<2, false, true>(mix, y, tile.bank, nullptr, row, piece);
            else if (k == 3) decode_mix_output<3, false, true>(mix, y, tile.bank, nullptr, row, piece);
            else if (k == 4) decode_mix_output<4, false, true>(mix, y, tile.bank, nullptr, row, piece);
            else decode_mix_output<5, false, true>(mix, y, tile.bank, nullptr, row, piece);
          }
          sync<Distributed>(barrier, epoch, min(int(gridDim.x), T * pieces));
          if (trace && !tid) {
            uint64_t end = __builtin_amdgcn_s_memrealtime();
            for (int i = 0; i <= n; ++i) trace[pc + 1 + i] = end;
          }
          pc += n;
          continue;
        }
      }
      if constexpr (Decode && !Compact) {
        if (u.op == DecodeAttentionSetup) {
          if (m)
            setup_decode_attention<true>(code + pc + 1, positions, tile.gemm.as);
          else
            setup_decode_attention<false>(code + pc + 1, positions, tile.gemm.as);
        } else if (u.op == DecodeResidualMix) {
          const Inst &mix = code[pc + 2];
          decode_mix_scores(code[pc + 1], mix, y, tile.bank);
          sync<Distributed>(barrier, epoch, mix.n);
          active = mix.op == MixNorm ? 1 : H / 256;
          if (mix.n == 2)
            decode_mix_output<2>(mix, y, tile.bank);
          else if (mix.n == 3)
            decode_mix_output<3>(mix, y, tile.bank);
          else if (mix.n == 4)
            decode_mix_output<4>(mix, y, tile.bank);
          else
            decode_mix_output<5>(mix, y, tile.bank);
        }
        sync<Distributed>(barrier, epoch, active);
        if (trace && !tid) {
          uint64_t end = __builtin_amdgcn_s_memrealtime();
          for (int i = 0; i <= n; ++i)
            trace[pc + i + 1] = end;
        }
        pc += n;
        continue;
      }
      break;
    case Capture:
      if constexpr (NativeDecode && !CaptureFeatures) break;
      if constexpr (Decode) active = (H + threads - 1) / threads;
      for (int j = tid; j < min(T, n) * H; j += step) {
        int t = T - min(T, n) + j / H, col = j % H;
        size_t dst = ((size_t)(positions[t] % n) * 4 + m) * H + col;
        ((half_t *)y)[dst] = __float2half(x[t * H + col]);
      }
      break;
    case Output:
      if constexpr (NativeDecode) break;
      if constexpr (Compact) {
        // For a single unpadded request the sample index is the last row.
        // Its normalized hidden vector is already visible after the prior phase.
        if (sample_head) {
          vocab::decode<true>(*sample_head, *sample_head, tile.vocab_row, result,
                              sample_max, x + (T - 1) * H);
          sync<Distributed>(barrier, epoch);
          vocab::finish_decode(*sample_head, result, sample_max);
          if (trace && !tid)
            trace[count] = __builtin_amdgcn_s_memrealtime();
          return;
        }
      }
      for (int j = tid; j < T * n; j += step)
        result[j] = x[k > n ? (j / n) * k + j % n : j];
      break;
    case Input:
      if constexpr (NativeDecode) break;
      for (int j = tid; j < T * n; j += step)
        y[j] = ((const float *)ids)[j];
      break;
    case VerifyRelative:
      if constexpr (NativeDecode) break;
      if constexpr (Compact) {
        if (sample_head && !trim_sample && u.p[4]) {
          // Retain the complete M32 routing stripe and the three earlier
          // attention rows that feed its four-tap output convolution.
          int retained = (uintptr_t)u.p[4];
          int expert_begin = max(0, T - retained - 3) / 32 * 32;
          first_attention_row = max(0, expert_begin - 3) / 64 * 64;
        }
      }
      if constexpr (!Decode) {
        if (u.k == 4 && T > relative_scratch_rows / 2 && pc + 1 < count &&
            code[pc + 1].op == Attention && code[pc + 1].p[3] == u.p[0] && code[pc + 1].p[8]) {
          const Inst &attention = code[pc + 1];
          int begin = first_attention_row;
          if (trim_sample && u.p[4]) {
            begin = first_attention_row = (T - 7) / flash::QT * flash::QT;
            if ((uintptr_t)u.p[4] == 2 && gridDim.x >= 64)
              first_expert_row = T - 4;
          }
          for (int first = begin; first < T; first += relative_scratch_rows) {
            int live = min(relative_scratch_rows, T - first);
            for (int head = 0; head < 8; head += 4) {
              causal_relative<12>(u, live, positions, first, head * 3);
              sync<Distributed>(barrier, epoch);
              prefill_queries<4, Distributed>(attention, tile.attention, T, positions[0], first,
                  live, head, trim_sample && begin > 0, barrier, epoch);
              if (head == 0 || first + live < T)
                sync<Distributed>(barrier, epoch);
            }
          }
          if (trace && !tid) trace[pc + 1] = trace[pc];
          ++pc;
          break;
        }
      }
      if constexpr (Compact) {
        if (trim_sample && u.p[4]) {
          // Two four-tap convolutions need seven original attention outputs.
          // Align to the query tile so its per-wave softmax votes stay identical.
          first_attention_row = (T - 7) / flash::QT * flash::QT;
          if ((uintptr_t)u.p[4] == 2 && gridDim.x >= 64)
            first_expert_row = T - 4;
          causal_relative(u, T - first_attention_row, positions, first_attention_row);
          break;
        }
      }
      if constexpr (!Decode) {
        if (u.k == 3 && T > relative_scratch_rows && pc + 1 < count) {
          const Inst &attention = code[pc + 1];
          if (attention.op == Attention && attention.p[3] == u.p[0] && attention.p[8]) {
            constexpr int rows = relative_scratch_rows;
            static_assert(rows % flash::QT == 0);
            for (int first = first_attention_row; first < T; first += rows) {
              int live = min(rows, T - first);
              causal_relative(u, live, positions, first);
              sync<Distributed>(barrier, epoch);
              flash::packed_queries(attention, tile.attention, T, positions[0], first, live);
              if (first + live < T)
                sync<Distributed>(barrier, epoch);
            }
            // The following timestamp covers both producers and consumers.
            if (trace && !tid)
              trace[pc + 1] = trace[pc];
            ++pc;
            break;
          }
        }
      }
      if constexpr (Compact) {
        if (u.k == 1 || u.k == 3 || u.k == 4) {
          causal_relative(u, T - first_attention_row, positions, first_attention_row);
          break;
        }
      }
      if (!Decode && T >= 16)
        relative_prefill<true>(u, T, positions, tile.gemm.as);
      else
        relative_verify(u, T, positions);
      break;
    case Relative:
      if constexpr (NativeDecode) break;
      if (!Decode && T >= 16) {
        relative_prefill<false>(u, T, positions, nullptr);
        break;
      }
      for (int j = tid; j < T * 24 * 1024; j += step) {
        float v = 0;
        for (int d = 0; d < 16; ++d)
          v += x[(j / 1024) * 16 + d] * a[d * 1024 + j % 1024];
        y[j] = v;
      }
      break;
    case Embed:
      if constexpr (Decode) active = H / 256;
      for (int j = tid; j < T * H; j += step)
        y[j] = __half2float(((half_t *)x)[(size_t)ids[j / H] * H + j % H]);
      break;
    case Group: {
      if constexpr (NativeDecode) break;
      // The checked sample suffix begins here. Keep original slot numbers
      // so routed weights, probabilities and W2 writeback use their full strides.
      bool tail = trim_sample && pc + 11 == count;
      if constexpr (Compact) {
        if (u.p[2] && !tail) {
          int *rank = (int *)u.p[2], *counts = rank + T * 8;
          int begin = first_captured_row ? first_expert_row : 0;
          const int *ids = (const int *)x + 8 * begin;
          rank += 8 * begin;
          counts += 128 * (begin / 32);
          if (!route_ranks_ready) {
            route_stripes(ids, T - begin, rank, counts, tile.route_mask);
            sync<Distributed>(barrier, epoch);
          }
          route_ranks_ready = false;
          bool fused = u.p[3] && pc + 1 < count && code[pc + 1].op == Tiles &&
                       code[pc + 1].p[1] == u.p[0] && code[pc + 1].p[0] == u.p[3];
          int *tiles = fused ? (int *)u.p[3] : nullptr;
          route_prefix(T - begin, counts, (int *)y, tiles, tile.route_mask, m == 1);
          sync<Distributed>(barrier, epoch);
          if (fused && !wave)
            cost_ordered_tiles(tiles, 1, tiles, lane);
          unsigned *offsets = m == 1 ? tile.route_mask[0] : nullptr;
          if (offsets) route_offsets((int *)y, offsets);
          route_scatter(ids, T - begin, rank, counts, (int *)y, offsets, 8 * begin);
          if (fused) {
            if (trace && !tid)
              trace[pc + 1] = __builtin_amdgcn_s_memrealtime();
            ++pc;
          }
          break;
        }
      }
      if (!Decode && m == 1 && T >= compact_prefill_min_rows) {
        int begin = tail ? (T - (history_only ? 3 : 4)) * 8 : 0;
        group_route_range((const int *)x, begin, T * 8, (int *)y, wave, waves, lane);
        break;
      }
      if (!Decode && T == 8 && pc + 1 < count && code[pc + 1].op == Tiles &&
          code[pc + 1].p[1] == u.p[0]) {
        eight_row_tiles((const int *)x, (int *)y, (int *)code[pc + 1].p[0]);
        if (trace && !tid)
          trace[pc + 1] = __builtin_amdgcn_s_memrealtime();
        ++pc;
        break;
      }
      if (!Decode) {
        for (int e = wave; e < 128; e += waves) {
          int *table = (int *)y + e * (T + 1);
          int used = 0;
          for (int j = tail ? (T - (history_only ? 3 : 4)) * 8 : 0; j < T * 8; j += 64) {
            const int slot = j + lane;
            const bool match = slot < T * 8 && ((const int *)x)[slot] == e;
            const uint64_t mask = __ballot(match);
            if (match)
              table[1 + used + __popcll(mask & ((1ull << lane) - 1))] = slot;
            used += __popcll(mask);
          }
          if (!lane)
            table[0] = used;
        }
      }
      break;
    }
    case Tiles:
      if constexpr (NativeDecode) break;
      if (!Decode && wave == 0) {
        int stride = wide_panels ? 64 : (T >= 16 ? 16 : verify_rows_per_tile(T));
        const int *counts = (const int *)x;
        bool packed = T >= compact_prefill_min_rows && counts[0] < 0;
        if constexpr (Compact)
          cost_ordered_tiles(packed ? counts + 128 : counts, packed ? 1 : T + 1, (int *)y, lane);
        else
          write_expert_tiles(counts, T + 1, stride, (int *)y, lane);
      }
      break;
    case QuantizeGated:
      if constexpr (NativeDecode) break;
      if (reinterpret_cast<uintptr_t>(u.p[8]) == dense_channel_scale) {
#ifndef INKLING_COMPACT_PREFILL
        if constexpr (Batch >= 2 && Batch <= 8) {
          if (u.p[9]) {
            output_projection::quantize_merged_heads(u, T);
            active = min(int(gridDim.x), 3 * T);
            break;
          }
        }
#endif
        if constexpr (Decode) active = 1;
        if (T <= 8)
          output_projection::quantize_short(u, T, tile.gemm.as);
        else if (wide_panels)
          output_projection::quantize_tile<64>(u, T, tile.output_words, first_attention_row);
        else
          output_projection::quantize_tile<16>(u, T, tile.output_words);
        break;
      }
      if (!Decode && wide_panels)
        quantize_packed<64, false, true>(u, T, tile.gemm);
      else
        quantize_packed<16, false, true>(u, T, tile.gemm);
      break;
    case QuantizePacked:
      if constexpr (NativeDecode) break;
      if constexpr (Decode) active = min(int(gridDim.x), (m * (k / 128) + 3) / 4);
      if (u.p[6]) {
        if (!Decode && wide_panels)
          quantize_packed<64, true>(u, T, tile.gemm);
        else
          quantize_packed<16, true>(u, T, tile.gemm);
      } else {
        if (!Decode && wide_panels)
          quantize_packed<64, false>(u, T, tile.gemm);
        else
          quantize_packed<16, false>(u, T, tile.gemm);
      }
      break;
    case PackExpertInput:
      if constexpr (NativeDecode) break;
      if (!Decode && (T >= 16 || m < 2)) {
        if (wide_panels && m == 2) {
          if constexpr (Compact) {
            // Channel-scaled W13 needs one activation scale per route.
            // A shared g128 input retains every group scale.
            if (pc + 2 < count && code[pc + 1].op == ExpertGateUp &&
                (uintptr_t)code[pc + 1].p[7] == expert_channel_scale &&
                code[pc + 1].p[9] == u.p[0] && code[pc + 2].p[8] &&
                paired_expert_gate(code[pc + 1], code[pc + 2])) {
              pack_expert_wave64<true>(u, T, code[pc + 2].p[9] != nullptr);
              break;
            }
          }
          pack_expert_wave64(u, T);
        } else if (wide_panels)
          pack_expert_a<64>(u, T, tile.gemm);
        else
          pack_expert_a<16>(u, T, tile.gemm);
      }
      break;
#ifdef INKLING_CODED_W13
    case RestoreExpertGate:
      if constexpr (!NativeDecode) {
        // A null destination denotes an immutable, already expanded matrix.
        // Short main-program tails have already consumed their descriptor.
        if (!u.p[0]) {
          if (trace && !tid) trace[pc + 1] = __builtin_amdgcn_s_memrealtime();
          continue;
        }
        int minimum_rows = 0;
        if constexpr (Compact) {
          if (u.p[4]) {
            coded_matrix = u.p[1];
            minimum_rows = coded_prefill_direct_rows;
          }
        }
        if (k == 1152)
          restore_gate_matrix<9>(u, T, (uint2 *)tile.gemm.a, (int *)tile.gemm.b, minimum_rows);
        else
          restore_gate_matrix<H / 128>(u, T, (uint2 *)tile.gemm.a, (int *)tile.gemm.b, minimum_rows);
      }
      break;
#endif
    case ExpertGateUp:
      if constexpr (NativeDecode) break;
      // The schedule marks the W13 result disposable. Fuse only when its
      // sole consumer immediately packs activated rows for the matching W2.
      if (!Decode && wide_panels && pc + 1 < count) {
        const Inst &q = code[pc + 1];
        if (paired_expert_gate(u, q)) {
          if constexpr (Compact) {
            if (q.p[8]) {
#ifdef INKLING_CODED_W13
              if (coded_matrix) {
                compact_gate<true, true, true>(u, q, T, tile.gate, coded_matrix);
                coded_matrix = nullptr;
              } else
#endif
                compact_gate<true, true>(u, q, T, tile.gate);
              sync<Distributed>(barrier, epoch);
              pack_down_channel(q, T, tile.gate);
            } else if (reinterpret_cast<uintptr_t>(u.p[7]) == expert_channel_scale)
              compact_gate<true>(u, q, T, tile.gate);
            else
              compact_gate(u, q, T, tile.gate);
          } else
            expert_gate_packed(u, q, T, tile.gate);
          if (trace && !tid)
            trace[pc + 1] = __builtin_amdgcn_s_memrealtime();
          ++pc;
          break;
        }
      }
      [[fallthrough]];
    case CachedControlDown:
    case ControlDown:
      if constexpr (NativeDecode) break;
      if ((u.op == ControlDown || (u.op == CachedControlDown && u.p[6])) &&
          packed_prefill) {
        control_product::pack(u, T, tile.control_product);
        sync<Distributed>(barrier, epoch);
        control_product::multiply(u, T, tile.control_product);
        sync<Distributed>(barrier, epoch);
        control_product::merge(u, T);
        break;
      }
      [[fallthrough]];
    case RouterProjection:
      if constexpr (NativeDecode) break;
#ifdef INKLING_COMPACT_PREFILL
      if constexpr (Compact) {
        if (u.op == RouterProjection && T >= 2048 && n == 128 && k == H && u.p[4]) {
          router::project_direct(u, T, tile.direct_router);
          break;
        }
      }
#endif
      if (u.op == RouterProjection && !Decode && T >= 2048) {
        router::pack(u, T, tile.router);
        sync<Distributed>(barrier, epoch);
        router::project(u, T, tile.router);
        break;
      }
      [[fallthrough]];
    case PrefillQueryProjection:
      if constexpr (NativeDecode) break;
      if constexpr (Compact) {
        if (u.op == PrefillQueryProjection && n == 3072 && k == H && m == 1 &&
            (uintptr_t)u.p[5] == dense_channel_scale && u.p[9] && pc + 1 < count) {
          const Inst &clip = code[pc + 1];
          if (clip.op == ClipQuery && clip.n == 24 && clip.k == D && clip.p[1] == u.p[0]) {
            project_queries(u, clip, T, positions, tile.gate.panels, first_attention_row);
            if (trace && !tid)
              trace[pc + 1] = __builtin_amdgcn_s_memrealtime();
            ++pc;
            break;
          }
        }
      }
      [[fallthrough]];
    case Linear: {
#ifdef INKLING_COMPACT_PREFILL
      if constexpr (Compact) {
        if (u.op == Linear && n == 1024 && k == H && T >= 1024 && pc + 5 < count
            && code[pc + 2].op == PrefillKVConv && code[pc + 2].p[7]) {
          const Inst *pair = code + pc;
          if (positions[0] || T % 64) {
            prepare_local_prefix(pair[4], (flash::PackedKV *)pair[2].p[6], positions[0], T);
            sync<Distributed>(barrier, epoch);
          }
          projected_kv::interiors(pair, T, positions[0], tile.gate);
          sync<Distributed>(barrier, epoch);
          projected_kv::boundaries(pair, T, positions[0]);
          if (trace && !tid) {
            uint64_t end = __builtin_amdgcn_s_memrealtime();
            for (int i = 1; i <= 5; ++i) trace[pc + i] = end;
          }
          pc += 5;
          break;
        }
      }
#endif
      if constexpr (NativeDecode) break;
#ifdef INKLING_COMPACT_PREFILL
      if (first_attention_row && !m && n == 24 && k == H && u.p[3]) {
        sink_prefill(u, T, first_attention_row);
        // The following K/V branch feeds the persistent cache at every row.
        first_attention_row = 0;
        break;
      }
      // Eight rows and eight sink channels per wave. Use one resident
      // round when all three channel panels fit concurrently.
      if (!m && k == H && n == 24 && u.p[3] && ((T + 7) / 8) * 3 <= gridDim.x * 4) {
        sink_prefill(u, T);
        break;
      }
#endif
      if (!Decode && T <= 8 && !m && !u.p[7] && !u.p[9] && n == 128 && k == H) {
        verify_router<4>(u, T);
        break;
      }
      if (T <= 8 && !m && !u.p[7] && !u.p[9] && k == H && (n == 24 || n == 32)) {
        if (n == 24)
          verify_narrow<24>(u, T);
        else
          verify_narrow<32>(u, T);
        break;
      }
      if (u.p[9]) {
        if constexpr (Compact) {
          const bool direct_rows = m == 3 && pc && code[pc - 1].op == QuantizePacked &&
                                   code[pc - 1].p[9];
          if (m == 3 && pc + 1 < count && code[pc + 1].op == MoeResidual &&
              (uintptr_t)code[pc + 1].p[5] == expert_output_band) {
            const Inst &residual = code[pc + 1];
            for (int start = 0; start < H; start += expert_output_band) {
#ifdef INKLING_CODED_W13
              if (coded_matrix)
                compact_gemm<true, true>(u, T, tile.gate.panels, 0, start / 128, expert_output_band / 128, coded_matrix);
              else
#endif
                compact_gemm<true>(u, T, tile.gate.panels, 0,
                                   start / 128, expert_output_band / 128, nullptr, direct_rows);
              sync<Distributed>(barrier, epoch);
              if (history_only && pc + 5 == count)
                moe_commit_history(residual, T, positions, start, expert_output_band);
              else if (trim_sample && pc + 5 == count)
                moe_residual_last(residual, T, positions, start, expert_output_band);
              else
                moe_residual_tiled(residual, T, positions, tile.expert_history, first_captured_row, start, expert_output_band);
              if (start + expert_output_band < H)
                sync<Distributed>(barrier, epoch);
            }
#ifdef INKLING_CODED_W13
            coded_matrix = nullptr;
#endif
            if (trace && !tid)
              trace[pc + 1] = __builtin_amdgcn_s_memrealtime();
            ++pc;
            break;
          }
#ifdef INKLING_COMPACT_PREFILL
          if (m == 1 && n == H && k == 3072
              && pc + 1 < count && code[pc + 1].op == ConvState && code[pc + 1].p[6]) {
            const Inst &conv = code[pc + 1];
            if (first_attention_row) {
              prefill_output_conv::suffix(u, conv, T, positions, tile.gate);
              if (trace && !tid)
                trace[pc + 1] = __builtin_amdgcn_s_memrealtime();
              ++pc;
              break;
            }
            prefill_output_conv::project(u, conv, T, tile.gate);
            sync<Distributed>(barrier, epoch);
            if (trace && !tid)
              trace[pc + 1] = __builtin_amdgcn_s_memrealtime();
            prefill_output_conv::boundary(conv, T, positions);
            ++pc;
            break;
          }
#endif
          int pack_pc = pc - 1;
#ifdef INKLING_CODED_W13
          if (coded_matrix) {
            compact_gemm<true, true>(u, T, tile.gate.panels, 0, 0, 0, coded_matrix);
            coded_matrix = nullptr;
            break;
          }
          if (m == 3 && pack_pc >= 0 && code[pack_pc].op == RestoreExpertGate)
            --pack_pc;
#endif
          if ((m == 1 && reinterpret_cast<uintptr_t>(u.p[5]) == dense_channel_scale) ||
              (m == 3 && pack_pc >= 0 && code[pack_pc].op == QuantizePacked && code[pack_pc].p[8]))
            compact_gemm<true>(u, T, tile.gate.panels, first_attention_row, 0, 0, nullptr, direct_rows);
          else
            compact_gemm(u, T, tile.gate.panels);
        } else {
#ifndef INKLING_COMPACT_PREFILL
          if (T <= 8 && m == 1 && k == output_projection::depth &&
              reinterpret_cast<uintptr_t>(u.p[5]) == dense_channel_scale) {
            if constexpr (Batch >= 2 && Batch <= 8) {
              projection::project_channels<Batch, true>(u, u, tile.expert);
            } else {
              if (T == 1)
                projection::channel_bands<1, true>(u, u, T, tile.expert);
              else if (T <= 4)
                projection::channel_bands<4, true>(u, u, T, tile.expert);
              else
                projection::channel_bands<8, true>(u, u, T, tile.expert);
              sync<Distributed>(barrier, epoch);
              projection::merge_output_bands(u, T);
            }
            break;
          }
#endif
          if constexpr (Decode) {
            if (m == 1 && k == H && n >= 65536 && pc + 1 < count) {
              const Inst &head = code[pc + 1];
              if (head.op == DecodeLogits && head.mode == 1 && head.p[1] == u.p[0] &&
                  n == (head.n + 127) / 128 * 128) {
                auto *winners = (vocab::Winner *)head.p[0];
                vocab::decode(u, head, tile.vocab_row, result, winners);
                sync<Distributed>(barrier, epoch);
                if (trace && !tid)
                  trace[pc + 1] = __builtin_amdgcn_s_memrealtime();
                vocab::finish_decode(head, result, winners);
                active = 1;
                ++pc;
                break;
              }
            }
          }
          if (Decode && m == 1 && n <= 4608)
            dense_gemv32(u, T, tile.expert);
          else if (Decode && m == 1)
            packed_gemv(u, T, tile.expert);
          else if (T <= 8 && m == 1 && k == H && n >= 65536) {
            if (pc + 1 < count) {
              const Inst &head = code[pc + 1];
              if (head.op == VerifyLogits && head.p[1] == u.p[0] && head.k == n) {
                if (T <= 4)
                  vocab::project<4, true>(u, T, tile.vocab, &head, result, verified_tokens != nullptr);
                else
                  vocab::project<8, true>(u, T, tile.vocab, &head, result, verified_tokens != nullptr);
                sync<Distributed>(barrier, epoch);
                if (trace && !tid)
                  trace[pc + 1] = __builtin_amdgcn_s_memrealtime();
                vocab::finish_verify(head, T, ids, result, (int *)tile.gemm.as, verified_tokens);
                active = 1;
                ++pc;
                break;
              }
            }
            if (T <= 4)
              vocab::project<4>(u, T, tile.vocab);
            else
              vocab::project<8>(u, T, tile.vocab);
          } else if (T <= 8 && m == 1 && u.p[7]) {
            if (T <= 4)
              verification_groups<4>(u, T, tile.expert);
            else
              verification_groups<8>(u, T, tile.expert);
            sync<Distributed>(barrier, epoch);
            merge_verification_groups(u, T);
          } else if (T <= 8 && m == 1 && n == 384)
            verify_dense(u, T, tile.expert);
          else if (!Decode && T >= 2 && T < 16 && m >= 2) {
#ifdef INKLING_CODED_W13
            if (coded_matrix || (uintptr_t)u.p[7] == coded_gate_scale) {
              verify_routed_rows<true, true>(u, T, tile.expert, coded_matrix ? coded_matrix : u.p[2]);
              coded_matrix = nullptr;
            }
            else
#endif
            if (T <= 8 && (uintptr_t)u.p[7] == expert_channel_scale)
              verify_routed_rows<true, false, true>(u, T, tile.expert, u.p[2]);
            else if (u.p[7])
              verify_routed_rows<true>(u, T, tile.expert, u.p[2]);
            else
              verify_routed_rows(u, T, tile.expert, u.p[2]);
          } else if (T < 16 && m >= 2) {
#ifdef INKLING_CODED_W13
            if ((uintptr_t)u.p[7] == coded_gate_scale)
              verify_gemv<true>(u, T, tile.expert);
            else
#endif
              verify_gemv(u, T, tile.expert);
          } else if (T >= 512)
            packed_gemm<64>(u, T, tile.expert);
          else
            packed_gemm<16>(u, T, tile.expert);
        }
        break;
      }
      if (!Decode && T >= 16 && !u.p[7]) {
        if (!m) {
          if (u.op == CachedControlDown) {
            dense_prefill<true>(u, T, tile.gemm);
          } else if (packed_prefill && n % 64 == 0 && k % 32 == 0) {
            if (n <= 128)
              controller_gemm<32>(u, T, tile.gemm);
            else
              controller_gemm<64>(u, T, tile.gemm);
          } else {
            dense_prefill(u, T, tile.gemm);
          }
          break;
        }
        if (T >= 512)
          prefill_gemm<64>(u, T, tile.gemm);
        else
          prefill_gemm<16>(u, T, tile.gemm);
        break;
      }
      if (m && !u.p[7]) {
        if (k == 2304) {
          small_batch_gemv<2304>(u, T);
          break;
        }
        if (k == 1152) {
          small_batch_gemv<1152>(u, T);
          break;
        }
        if (k == 3072) {
          small_batch_gemv<3072>(u, T);
          break;
        }
      }
      if (!m && k == 64) {
        // Four FP32 controller outputs per wave, coalesced 16-byte reads.
        for (int j = wave * 4 + lane / 16; j < T * n; j += waves * 4) {
          float4 q =
              *(const float4 *)(x + (size_t)(j / n) * 64 + 4 * (lane % 16));
          float4 w =
              *(const float4 *)(a + (size_t)(j % n) * 64 + 4 * (lane % 16));
          float v = fmaf(q.w, w.w, fmaf(q.z, w.z, fmaf(q.y, w.y, q.x * w.x)));
          for (int d = 8; d; d >>= 1)
            v += __shfl_down(v, d, 16);
          if (!(lane % 16))
            y[j] = v;
        }
        break;
      }
      if (!Decode && T <= 8 && u.op == CachedControlDown && k == 4608 && n == 64) {
        verify_control_down(u, T, tile.gemm.as);
        break;
      }
      if (!m && k == 4608 && n == 64) {
        // One complete CU handles each low-rank output instead of a single
        // wave.
        float *partial = tile.gemm.as;
        for (int j = blockIdx.x; j < T * n; j += gridDim.x) {
          const float4 *q = (const float4 *)(x + (size_t)(j / n) * 4608);
          const float4 *w = (const float4 *)(a + (size_t)(j % n) * 4608);
          float v = 0.f;
          for (int i = threadIdx.x; i < 1152; i += 256) {
            float4 z = u.op == CachedControlDown
                           ? load_control_weight(a, (j % n) * 1152 + i)
                           : w[i];
            float4 u = q[i];
            v = fmaf(u.x, z.x, v);
            v = fmaf(u.y, z.y, v);
            v = fmaf(u.z, z.z, v);
            v = fmaf(u.w, z.w, v);
          }
          v = sum(v);
          if (!lane)
            partial[threadIdx.x / 64] = v;
          __syncthreads();
          if (!threadIdx.x)
            y[j] = (partial[0] + partial[1]) + (partial[2] + partial[3]);
          __syncthreads();
        }
        break;
      }
      // mode 0 = fp32, 1 = g128 W8A8, 2/3 = selected W13/W2.
      const int groups = m >= 2 ? 8 : 1;
      const int actual = u.p[7] ? 1 : T;
      for (int j = wave; j < actual * groups * n; j += waves) {
        int row = j % n, route = j / n, token = route / groups;
        int inrow = m == 3 ? route : token;
        if (u.p[7])
          inrow = T - 1;
        size_t wr = row;
        if (m >= 2)
          wr += (size_t)((int *)u.p[5])[route] * n;
        float v = 0;
        if (m) {
          const int *q = (int *)x + (size_t)inrow * (k / 4);
          const int *w = (int *)a + wr * (k / 4);
          const half_t *sw = (half_t *)b + wr * (k / 128);
          const float *sx = c + (size_t)inrow * (k / 128);
          for (int g = lane / 32; g < k / 128; g += 2) {
            int off = g * 32 + (lane % 32);
            v += dot4(q[off], w[off], 0) * (__half2float(sw[g]) * sx[g]);
          }
        } else {
          for (int i = lane; i < k; i += 64)
            v = fmaf(x[(size_t)inrow * k + i], a[wr * k + i], v);
        }
        v = sum(v);
        if (!lane)
          y[j] = v;
      }
      break;
    }
    case ClipQuery:
      if constexpr (NativeDecode) break;
      for (int j = wave; j < T * 24; j += waves)
        clip_query_head(u, j, positions[j / 24], lane);
      break;
    case Quantize:
      if constexpr (NativeDecode) break;
      if constexpr (Compact) {
        if (k == H && m == 1 && n == dense_channel_scale && u.p[3] && pc + 1 < count) {
          const Inst &pack = code[pc + 1];
          if (pack.op == PackExpertInput && !pack.mode && pack.k == H &&
              pack.p[0] == u.p[3] && pack.p[1] == u.p[0] && pack.p[2] == u.p[2]) {
            if (trim_sample && u.p[4])
              first_attention_row = (T - 7) / flash::QT * flash::QT;
            if (u.p[5]) {
              if (trace && !tid)
                trace[pc + 2] = trace[pc + 1] = __builtin_amdgcn_s_memrealtime();
              ++pc;
              continue;
            }
            output_projection::quantize_tile<64, false>(u, T, tile.output_words, first_attention_row);
            if (trace && !tid)
              trace[pc + 1] = __builtin_amdgcn_s_memrealtime();
            ++pc;
            break;
          }
        }
      }
      if (k == H && m == 1 &&
          (n == dense_channel_scale || (Compact && n == expert_channel_scale))) {
        quantize_channel_input(u, T, wave, waves, lane, first_expert_row);
        first_expert_row = 0;
        break;
      }
      for (int j = wave; j < T * m * (k / 128); j += waves) {
        int off = j * 128 + lane;
        float v = x[off], z = x[off + 64],
              mx = maximum(fmaxf(fabsf(v), fabsf(z)));
        float s = mx > 0 ? mx / 127.f : 1.f;
        if (!lane)
          ((float *)a)[j] = s;
        if (n && T >= 2 && T < 16) {
          store_expert_words((int *)y + j * 32, lane, v, z, s);
        } else {
          ((int8_t *)y)[off] = quantize_i8(v / s);
          ((int8_t *)y)[off + 64] = quantize_i8(z / s);
        }
      }
      break;
    case AttentionProjections: {
      if constexpr (NativeDecode)
        __builtin_assume(u.k == H);
      if constexpr (!Compact) {
        const Inst &weights = code[pc + 1];
#ifndef INKLING_COMPACT_PREFILL
        if constexpr (NativeDecode) {
          if (pc + 2 < count && code[pc + 2].op == DecodeAttentionSetup && code[pc + 2].k == 1) {
            const Inst &setup = code[pc + 2];
            project_attention_rows(u, weights, &setup + 1, setup.mode, positions[0], tile.single_projection);
            sync<Distributed>(barrier, epoch);
            if (trace && !tid)
              trace[pc+2] = trace[pc+1] = __builtin_amdgcn_s_memrealtime();
            if (blockIdx.x >= 32)
              decode_projection::project_final_gate(u, weights, tile.single_projection);
            else if (setup.mode)
              setup_decode_attention<true, 88, true>(&setup + 1, positions, tile.gemm.as);
            else
              finish_local_attention_rows(&setup + 1, positions);
            sync<Distributed>(barrier, epoch);
            if (trace && !tid) {
              uint64_t end = __builtin_amdgcn_s_memrealtime();
              for (int j = 0; j <= setup.n; ++j)
                trace[pc + 3 + j] = end;
            }
            pc += 2 + setup.n;
            continue;
          }
        }
        if (Decode && u.k == H) {
          decode_projection::project(u, weights, tile.single_projection);
        } else if (u.k == H) {
          projection::quantize_rows(u, T);
          if (T >= 2 && pc + 2 < count && code[pc + 2].op == VerifyAttentionSetup && code[pc + 2].k)
            project_setup_rows(code + pc + 3, T, code[pc + 2].mode, u.n * T);
          sync<Distributed>(barrier, epoch);
          if constexpr (Batch >= 2 && Batch <= 8) {
            projection::project_channels<Batch>(u, weights, tile.expert);
          } else {
            if (T == 1)
              projection::channel_bands<1>(u, weights, T, tile.expert);
            else if (T <= 4)
              projection::channel_bands<4>(u, weights, T, tile.expert);
            else
              projection::channel_bands<8>(u, weights, T, tile.expert);
            sync<Distributed>(barrier, epoch);
            projection::merge_channel_bands(u, weights, T);
          }
        } else
#endif
        {
          projection::quantize(u, T);
          sync<Distributed>(barrier, epoch);
          if (T <= 4)
            projection::products<4>(u, weights, T, tile.expert);
          else
            projection::products<8>(u, weights, T, tile.expert);
          sync<Distributed>(barrier, epoch);
          projection::finish(u, weights, T);
        }
        if (trace && !tid)
          trace[pc + 1] = __builtin_amdgcn_s_memrealtime();
        ++pc;
      }
      break;
    }
    case ProjectionWeights:
      if constexpr (NativeDecode) break;
      break;
    case ParallelControllers: {
      if constexpr (!Compact) {
        const Inst &weights = code[pc + 1];
        if constexpr (NativeDecode) {
          if (weights.mode == 7 && gridDim.x == 60) {
            decode_control_down<true, true>(u, &weights, tile.control_row);
            sync<Distributed>(barrier, epoch);
            blend_decode_paired<true, true>(u, &weights, tile.control_row.gates[0]);
            if (trace && !tid)
              trace[pc + 1] = __builtin_amdgcn_s_memrealtime();
            ++pc;
            break;
          }
        }
        if constexpr (Decode) {
          decode_control_down<true>(u, &weights, tile.control_row);
        } else {
          for (int job = blockIdx.x; job < 3 * T * 2; job += gridDim.x) {
            int token = (job / 2) % T, matrix = job / (2 * T), stream = job % 2;
            const float *src =
                (const float *)u.p[(stream ? 6 : 3) + matrix] + token * H;
            norm_short((float *)u.p[9] + job * H, src, nullptr, tile.gemm.as);
          }
          sync<Distributed>(barrier, epoch, Decode ? 6 : int(gridDim.x));
          verify_control_down<true>(u, T, tile.gemm.as, &weights);
        }
        sync<Distributed>(barrier, epoch);
        if (Decode && weights.mode == 7 && gridDim.x % 3 == 0)
          blend_decode_paired<true>(u, &weights);
        else
          blend_short<true>(u, T, &weights);
        if (trace && !tid)
          trace[pc + 1] = __builtin_amdgcn_s_memrealtime();
        ++pc;
      }
      break;
    }
    case DecodeControlDown:
      if constexpr (NativeDecode) {
        if (gridDim.x == 60 && pc + 1 < count) {
          const Inst &blend = code[pc + 1];
          if (blend.op == ControllerBlend && blend.mode == 1 && blend.p[1] == u.p[0]) {
            decode_control_down<false, true>(u, nullptr, tile.control_row, &blend);
            sync<Distributed>(barrier, epoch);
            if (trace && !tid)
              trace[pc + 1] = __builtin_amdgcn_s_memrealtime();
            blend_decode_paired<false, true>(blend, nullptr, tile.control_row.gates[0]);
            ++pc;
            break;
          }
        }
      }
      if constexpr (Decode && !Compact)
        decode_control_down<false>(u, nullptr, tile.control_row);
      break;
    case ControllerWeights:
      if constexpr (NativeDecode) break;
      break;
    case ControllerBlend:
      if constexpr (NativeDecode)
        __builtin_assume(m == 1);
      if constexpr (Compact) {
        if (m)
          blend_packed(u, T, tile.blend);
        else
          blend_prefill<32>(u, T, tile.controller);
      } else if (Decode && m)
        blend_decode_paired<false>(u);
      else if (T < 16)
        blend_short(u, T);
      else if (T < 128)
        blend_prefill<16>(u, T, tile.controller);
      else
        blend_prefill<64>(u, T, tile.controller);
      break;
    case BankMix:
      if constexpr (NativeDecode) break;
      if constexpr (Decode) active = 1;
      if constexpr (Compact)
        bank_mix_prefill(u, T, tile.bank);
      else
        bank_mix(u, T, tile.bank);
      break;
    case PairNorm:
      if constexpr (NativeDecode) break;
      if (m && packed_prefill && pc + 1 < count) {
        const Inst &next = code[pc + 1];
        if (next.op == CachedControlDown && next.p[6] && next.p[1] == u.p[0] &&
            next.p[3] == u.p[1] && next.p[4] == u.p[2] && next.p[5] == u.p[3]) {
          // A private controller pair can reuse its high/low input panels and
          // its split-K partials once the output rows of a slice are durable.
          if (m == 1 && (uintptr_t)next.p[9] == 4096 && T > 4096) {
            for (int first = 0; first < T; first += 4096) {
              int live = min(4096, T - first);
              control_product::normalize_pack(next, live, tile.control_product, false, first);
              sync<Distributed>(barrier, epoch);
              control_product::multiply(next, live, tile.control_product);
              sync<Distributed>(barrier, epoch);
              control_product::merge(next, live, first);
              if (first + live < T) sync<Distributed>(barrier, epoch);
            }
            if (trace && !tid) trace[pc + 1] = trace[pc];
            ++pc;
            break;
          }
          control_product::normalize_pack(next, T, tile.control_product, m == 2);
          sync<Distributed>(barrier, epoch);
          if (trace && !tid)
            trace[pc + 1] = __builtin_amdgcn_s_memrealtime();
          control_product::multiply(next, T, tile.control_product);
          sync<Distributed>(barrier, epoch);
          control_product::merge(next, T);
          ++pc;
          break;
        }
      }
      if (m && packed_prefill) {
        for (int j = wave; j < T * 2; j += waves) {
          const float *row = (j % 2 ? a : x) + (j / 2) * H;
          float v = 0.f;
#pragma unroll 4
          for (int i = lane; i < H; i += 64)
            v = fmaf(row[i], row[i], v);
          float inv = rsqrtf(sum(v) / H + 1e-6f);
          if (!lane)
            ((float *)u.p[3])[j] = inv;
        }
        break;
      }
      if (T < 16) {
        for (int j = blockIdx.x; j < T * 2; j += gridDim.x)
          norm_short(y + j * H, (j % 2 ? a : x) + (j / 2) * H, nullptr,
                     tile.gemm.as);
        break;
      }
      for (int j = wave; j < T * 2; j += waves)
        norm_hidden(y + j * H, (j % 2 ? a : x) + (j / 2) * H, nullptr, lane);
      break;
    case Norm:
    case Clip:
      if constexpr (NativeDecode)
        __builtin_assume(u.op == Norm && n == 1 && k == H);
      if (u.op == Norm && k == H) {
        if constexpr (Decode) {
          if (n == 1 && u.p[3]) {
            if (!blockIdx.x)
              norm_short<true>(y, x, a, tile.gemm.as, (int *)u.p[3]);
            active = 1;
            break;
          }
        }
        if constexpr (Compact) {
          if (n == 1) {
            if (u.p[4]) {
              norm_projection_panel(u, T, tile.norm_words);
              break;
            }
            bool last = trim_sample && pc + 3 == count;
            int rows = last ? 1 : first_attention_row ? 4 : T - first_captured_row;
            int offset = (T - rows) * H;
            if (a)
              norm_paired_columns<true>(y + offset, x + offset, a, rows);
            else
              norm_paired_columns<false>(y + offset, x + offset, nullptr, rows);
            break;
          }
        }
        if (T < 16) {
          for (int j = blockIdx.x; j < T * n; j += gridDim.x)
            norm_short(y + j * H, x + j * H, a ? a + (j % n) * H : nullptr,
                       tile.gemm.as);
          break;
        }
        for (int j = wave; j < T * n; j += waves)
          norm_hidden(y + j * H, x + j * H, a ? a + (j % n) * H : nullptr,
                      lane);
        break;
      }
      for (int j = wave; j < T * n; j += waves) {
        float v = 0;
        int off = j * k;
        for (int i = lane; i < k; i += 64) {
          float t = x[off + i];
          if (u.op == Clip && a)
            t *= a[(j % n) * k + i];
          v += t * t;
        }
        v = sum(v);
        float s = u.op == Norm ? rsqrtf(v / k + 1e-6f)
                               : fminf(1.f, (k == 16 ? 8.f : 22.627416998f) /
                                                (sqrtf(v) + 1e-6f));
        if (u.op == Clip && m)
          s *= 1.f + .1f * logf(fmaxf(1.f, (positions[j / n] + 1) / 8192.f));
        for (int i = lane; i < k; i += 64)
          y[off + i] = x[off + i] * s * (a ? a[(j % n) * k + i] : 1.f);
      }
      break;
    case MixNorm:
    case Mix:
      if constexpr (NativeDecode) break;
      if constexpr (Compact) {
        if (first_attention_row) {
          if (!first_expert_row) {
            Float4 *dest = (Float4 *)y;
            for (int j = tid; j < (T - 4) * (H / 4); j += step)
              dest[j] = Float4{};
          }
          mix_prefill<5>(u, T, tile.mix, T - 4);
#ifdef INKLING_COMPACT_PREFILL
          if (first_expert_row) {
            sync<Distributed>(barrier, epoch);
            if (trace && !tid)
              trace[pc + 1] = __builtin_amdgcn_s_memrealtime();
            router::sampled_router(code[++pc], first_expert_row, tile.tail_router);
          }
#endif
          first_attention_row = 0;
          break;
        }
      }
      if constexpr (!Compact) {
        if (T < 16 && n >= 2 && n <= 5) {
          if (n == 2)
            mix_short<2>(u, T, tile.mix);
          else if (n == 3)
            mix_short<3>(u, T, tile.mix);
          else if (n == 4)
            mix_short<4>(u, T, tile.mix);
          else
            mix_short<5>(u, T, tile.mix);
          break;
        }
      }
      if (!Decode && T >= 16 && n >= 2 && n <= 5) {
        if (n == 2)
          mix_prefill<2>(u, T, tile.mix);
        else if (n == 3)
          mix_prefill<3>(u, T, tile.mix);
        else if (n == 4)
          mix_prefill<4>(u, T, tile.mix);
        else
          mix_prefill<5>(u, T, tile.mix, trim_sample && pc + 2 == count ? T - 1 :
                         trim_sample && u.p[8] ? (T - 7) / flash::QT * flash::QT : first_captured_row);
        break;
      }
      // Each wave scores one independently normalized block. Preserve the
      // original channel reduction and the order of mixing the scores.
      for (int t = blockIdx.x; t < T; t += gridDim.x) {
        float *scores = tile.gemm.as;
        for (int z = threadIdx.x / 64; z < n; z += threads / 64) {
          const float *src = (const float *)u.p[2 + z] + t * H;
          float v = 0;
          for (int i = lane; i < H; i += 64)
            v += src[i] * x[i];
          float score = sum(v) / 48.f;
          if (!lane)
            scores[z] = score;
        }
        __syncthreads();
        float prob[5], hi = -INFINITY, den = 0;
        for (int z = 0; z < n; ++z)
          hi = fmaxf(hi, scores[z]);
        for (int z = 0; z < n; ++z) {
          prob[z] = expf(scores[z] - hi);
          den += prob[z];
        }
        for (int i = threadIdx.x; i < H; i += threads) {
          float v = 0;
          for (int z = 0; z < n; ++z)
            v += prob[z] * ((const float *)u.p[2 + z])[t * H + i];
          y[t * H + i] = v / den;
        }
        __syncthreads();
      }
      break;
    case Add:
    case Pair:
    case Blend:
    case Gate:
    case Softcap:
      if constexpr (NativeDecode) break;
      for (int j = tid; j < (u.op == Softcap && !m ? 1 : T) * n; j += step) {
        if (u.op == Add)
          y[j] = x[j] + a[j];
        if (u.op == Pair)
          y[j] = (j % n < k ? x : a)[(j / n) * k + (j % n) % k];
        if (u.op == Blend) {
          int i = m ? (j / n) * 2 * n + j % n : j;
          y[j] = (1.f - tanhf(b[i])) * x[j] + tanhf(m ? b[i + n] : c[j]) * a[j];
        }
        if (u.op == Gate)
          y[j] = x[j] / (1.f + expf(-a[j]));
        if (u.op == Softcap)
          result[j] = 30.f * tanhf(x[k > n ? (j / n) * k + j % n : j] / 30.f);
      }
      break;
    case VerifyLogits:
      if constexpr (NativeDecode) break;
      if constexpr (!Decode && !Compact) {
        vocab::verify_scores(u, T, result, verified_tokens != nullptr);
        sync<Distributed>(barrier, epoch);
        vocab::finish_verify(u, T, ids, result, (int *)tile.gemm.as, verified_tokens);
        active = 1;
      }
      break;
    case DecodeVocabulary:
#ifndef INKLING_COMPACT_PREFILL
      if constexpr (Decode) {
        auto *winners = (vocab::Winner *)u.p[0];
        vocab::decode<true, NativeDecode>(u, u, tile.vocab_row, result, winners, x);
        sync<Distributed>(barrier, epoch);
        vocab::finish_decode<NativeDecode>(u, result, winners);
        if (pc + 1 == count) {
          if (trace && !tid)
            trace[count] = __builtin_amdgcn_s_memrealtime();
          return;
        }
        active = 1;
      }
#endif
      break;
    case DecodeLogits:
      if constexpr (NativeDecode) break;
      if constexpr (Decode) active = 1;
      if constexpr (Decode && !Compact) {
        auto *winners = (vocab::Winner *)y;
        vocab::Winner best = {-INFINITY, INT_MAX};
        for (int j = tid; j < n; j += step) {
          float score = 30.f * tanhf(x[j] / 30.f);
          result[H + j] = score;
          best = vocab::better(best, {score, j});
        }
        best = vocab::wave_best(best);
        if (!lane)
          winners[wave] = best;
        sync<Distributed>(barrier, epoch);
        if (!wave) {
          best = {-INFINITY, INT_MAX};
          for (int w = lane; w < waves; w += 64)
            best = vocab::better(best, winners[w]);
          best = vocab::wave_best(best);
          if (!lane)
            ((int *)result)[H + n] = best.id;
        }
      }
      break;
    case PrefillKVConv:
      if constexpr (NativeDecode) break;
      if constexpr (Compact) {
        const Inst &value = code[pc + 1], &cache = code[pc + 2];
        if (u.p[6] && T >= 1024) {
          if (positions[0] > 0 || T % 64) {
            prepare_local_prefix(cache, (flash::PackedKV *)u.p[6], positions[0], T);
            sync<Distributed>(barrier, epoch);
          }
          prefill_conv_cache<false, true>(u, value, cache, T, positions, tile.cache_rows);
          if (trace && !tid) {
            uint64_t end = __builtin_amdgcn_s_memrealtime();
            trace[pc + 1] = trace[pc + 2] = trace[pc + 3] = end;
          }
          pc += 3;
          break;
        }
        if (cache.p[3] && positions[0] > 0) {
          transfer_local_window<true>(cache, positions[0], T);
          sync<Distributed>(barrier, epoch);
        }
        if (m)
          prefill_conv_cache<true>(u, value, cache, T, positions, tile.cache_rows);
        else
          prefill_conv_cache<false>(u, value, cache, T, positions, tile.cache_rows);
        if (trace && !tid)
          trace[pc + 2] = trace[pc + 1] = __builtin_amdgcn_s_memrealtime();
        pc += 2;
        break;
      }
      [[fallthrough]];
    case Conv:
    case ConvState: {
      if constexpr (NativeDecode) break;
      if constexpr (Decode) active = min(int(gridDim.x), (n + 255) / 256);
      bool commit = u.op != Conv;
      // A single position owns its channel's history. Across several
      // positions, parallel stores are safe when the old three taps and the
      // new writes occupy disjoint slots. Shorter rings use the time tile.
      if (!Decode && (T >= 16 || (commit && k < T + 3))) {
        if (m)
          conv_prefill<true>(u, T, positions, commit);
        else if (Compact && first_attention_row && !trim_sample) {
          // Subsequent rowwise normalization and routing may read the whole
          // matrix. Give skipped rows finite values before the live suffix.
          int first = first_attention_row + 3;
          for (int i = tid; i < first * (H / 4); i += step)
            ((Float4 *)y)[i] = Float4{};
          conv_prefill<false>(u, T, positions, commit, first);
          first_attention_row = 0;
        } else
          conv_prefill<false>(u, T, positions, commit, first_attention_row ? T - 4 : 0);
        break;
      }
      for (int j = tid; j < T * n; j += step) {
        int t = j / n, i = j % n;
        float acc = x[j];
        for (int lag = 0; lag < 4; ++lag) {
          float v = t >= lag ? x[(t - lag) * n + i]
                    : positions[t] >= lag
                        ? b[((positions[t] - lag) % k) * n + i]
                        : 0.f;
          float w = m ? a[lag * n + i] + c[t * 32 + (i / 128) * 4 + lag]
                      : a[i * 4 + 3 - lag];
          acc += v * w;
        }
        y[j] = conv_result(acc, m ? 1.f / 3.f : 0.4472135955f,
                           (const float *)u.p[5], j);
        if (commit)
          ((float *)u.p[3])[(positions[t] % k) * n + i] = x[j];
      }
      break;
    }
    case SaveConv:
      if constexpr (NativeDecode) break;
      for (int j = tid; j < min(k, T) * n; j += step) {
        int t = T - 1 - j / n, i = j % n;
        y[(positions[t] % k) * n + i] = x[t * n + i];
      }
      break;
    case NormalizeCache:
    case Cache:
      if constexpr (NativeDecode) break;
      if (u.op == NormalizeCache && u.p[3] && positions[0] > 0) {
        transfer_local_window<true>(u, positions[0], T);
        sync<Distributed>(barrier, epoch);
      }
      for (int j = wave; j < T * 8; j += waves) {
        int off = j * D + lane;
        cache_head(u, positions[j / 8] % n, j % 8, lane, x[off], x[off + 64],
                   a[off], a[off + 64]);
      }
      break;
    case PrepareAttention:
      if constexpr (NativeDecode) break;
      if (u.p[3])
        transfer_local_window<false>(u, positions[0], T);
      if (packed_prefill)
        flash::prepare<Compact>(u, T, positions[0], (int *)tile.gemm.a);
      break;
    case Attention:
      if constexpr (NativeDecode) {
        if constexpr (!CaptureFeatures) __builtin_assume((uintptr_t)u.p[9] == 3);
        __builtin_assume(k == (m ? 8 : 64));
      }
      if constexpr (Decode && !Compact) {
        if ((uintptr_t)u.p[9] == 3 && positions[0] >= 128 && (m || positions[0] < 16384)) {
          if (m)
            wave_decode_splits<true>(u, positions[0]);
          else
            wave_decode_splits<false>(u, positions[0]);
          break;
        }
        if ((uintptr_t)u.p[9] == 3 && !m && positions[0] >= 16384) {
          long_decode_splits(u, positions[0], tile.decode_partials);
          break;
        }
        if ((uintptr_t)u.p[9] == 2 && positions[0] >= 128) {
          tiled_decode(u, positions[0], tile.decode_partials);
          break;
        }
      }
      if (Decode && m && k == 8 && positions[0] >= 512) {
        if (u.p[9])
          local_decode<true>(u, positions[0], wave, waves, lane);
        else
          local_decode<false>(u, positions[0], wave, waves, lane);
        break;
      }
      if (packed_prefill && u.p[8]) {
        prefill_queries<8, Distributed>(u, tile.attention, T, positions[0], first_attention_row,
            T - first_attention_row, 0, first_attention_row > 0, barrier, epoch);
        break;
      }
      if constexpr (!Compact) {
        if (!Decode && T >= 16) {
          for (int task = blockIdx.x; task < ((T + 15) / 16) * 8;
               task += gridDim.x)
            flash::tile(u, tile.attention, T, positions[0], task % 8,
                        (task / 8) * 16);
          break;
        }
        if (!Decode && T <= 8 && u.p[9] && positions[0] >= 512) {
          for (int task = blockIdx.x; task < 8 * k; task += gridDim.x) {
            if (T <= 4)
              flash::verify_tile<4, true>(u, tile.stream, T, positions[0],
                                          task / k, task % k);
            else
              flash::verify_tile<8, true>(u, tile.stream, T, positions[0],
                                          task / k, task % k);
          }
          break;
        }
        if (!Decode && (T >= 4 || u.p[9]) && positions[0] >= 512) {
          for (int task = blockIdx.x; task < 8 * k; task += gridDim.x) {
            if (T <= 4)
              flash::verify_tile<4>(u, tile.attention, T, positions[0],
                                    task / k, task % k);
            else if (T <= 8)
              flash::verify_tile<8>(u, tile.attention, T, positions[0],
                                    task / k, task % k);
            else
              flash::tile<true>(u, tile.attention, T, positions[0], task / k, 0,
                                task % k);
          }
          break;
        }
      }
      if (!m && positions[0] >= 2048) {
        if (u.p[9])
          decode_attention<true>(u, T, positions, wave, waves, lane);
        else
          decode_attention<false>(u, T, positions, wave, waves, lane);
        break;
      }
      for (int work = wave; work < T * 24 * k; work += waves) {
        int j = work / k, part = work % k, t = j / 24, h = j % 24,
            pos = positions[t];
        const int8_t *qq = (const int8_t *)u.p[5] + j * D;
        float qs = ((float *)u.p[6])[j];
        float q0 = qs * qq[lane], q1 = qs * qq[lane + 64], v0 = 0, v1 = 0;
        float hi = part ? -1e30f : c[j], den = part ? 0.f : 1.f;
        int lo = m ? max(0, pos - 1023) : 0;
        int span = (pos - lo + k) / k,
            end = min(pos + 1, lo + (part + 1) * span);
        for (int s = lo + part * span; s < end; ++s) {
          const KV &rec = ((KV *)a)[(s % n) * 8 + h / 3];
          int row = s % n % 64;
          const auto &compact =
              ((const flash::CompactKV *)a)[(s % n / 64) * 8 + h / 3];
          int k0 = u.p[9] ? flash::key_byte(compact, row, lane) : rec.k[lane];
          int k1 = u.p[9] ? flash::key_byte(compact, row, lane + 64)
                          : rec.k[lane + 64];
          float score = sum(q0 * k0 + q1 * k1) *
                        __half2float(u.p[9] ? compact.sk[row] : rec.sk) *
                        0.08838834765f;
          if (pos - s < 1024)
            score += b[j * 1024 + pos - s];
          float mx = fmaxf(hi, score), old = expf(hi - mx),
                p = expf(score - mx);
          den = den * old + p;
          hi = mx;
          float pv = p * __half2float(u.p[9] ? compact.sv[row] : rec.sv);
          v0 = v0 * old +
               pv * (u.p[9] ? compact.v[row / 2][lane][row % 2] : rec.v[lane]);
          v1 = v1 * old + pv * (u.p[9] ? compact.v[row / 2][lane + 64][row % 2]
                                       : rec.v[lane + 64]);
        }
        float *scratch = (float *)u.p[7] + work * (D + 2);
        scratch[lane] = v0;
        scratch[lane + 64] = v1;
        if (!lane) {
          scratch[D] = hi;
          scratch[D + 1] = den;
        }
      }
      break;
    case MergeAttention:
      if constexpr (NativeDecode) {
        __builtin_assume(u.p[3] != nullptr);
        __builtin_assume(k == 8 || k == 64);
      }
#ifndef INKLING_COMPACT_PREFILL
      if constexpr (Batch >= 2 && Batch <= 8) {
        if (k == 8 && u.p[5]) {
          merge_local_verify_gates(u, T);
          active = min(int(gridDim.x), 6 * T);
          break;
        }
      }
#endif
      if constexpr (Decode) active = 6;
      if (!Decode && T >= 16)
        break;
      if constexpr (Decode && !Compact) {
        if (u.p[3] && (k == 8 || k == 64)) {
          active = 48;
          if (k == 8)
            merge_local_decode(u);
          else {
            int pos = positions[0];
            int used = m && pos >= 128 && pos < 4032 ? pos / 64 + 2 : 64;
            merge_decode_tiles<64, true>(u, tile.decode_merge, used);
          }
          break;
        }
        if (k == 64 && positions[0] >= 4096) {
          active = 48;
          merge_decode_tiles(u, tile.decode_merge);
          break;
        }
      }
      if (k == 64) {
        if (Decode && m && positions[0] >= 128 && positions[0] < 4032)
          merge_global_attention<true>(u, T, wave, waves, lane, positions[0] / 64 + 2);
        else
          merge_global_attention(u, T, wave, waves, lane);
        break;
      }
      for (int j = wave; j < T * 24; j += waves) {
        const float *partial = x + j * k * (D + 2);
        float mx = -1e30f, den = 0, lo = 0, hi = 0;
        for (int z = 0; z < k; ++z)
          mx = fmaxf(mx, partial[z * (D + 2) + D]);
        for (int z = 0; z < k; ++z) {
          const float *r = partial + z * (D + 2);
          float weight = expf(r[D] - mx);
          lo += r[lane] * weight;
          hi += r[lane + 64] * weight;
          den += r[D + 1] * weight;
        }
        y[j * D + lane] = lo / den;
        y[j * D + lane + 64] = hi / den;
      }
      break;
    case VerifyMoeInput:
      if constexpr (NativeDecode) break;
      verify_moe_input(u, T, tile.gemm.slots);
      break;
    case Route:
      if constexpr (NativeDecode) break;
#ifdef INKLING_COMPACT_PREFILL
      if constexpr (Compact) {
        if (sample_head && pc + 13 == count && code[pc + 1].op == Group && code[pc + 1].p[4]) {
          int retained = (uintptr_t)code[pc + 1].p[4];
          if (T >= retained + 35) {
            first_captured_row = T - retained;
            first_expert_row = (first_captured_row - 3) / 32 * 32;
          }
        }
        if (T >= 32 * gridDim.x && u.p[4] && pc + 1 < count && code[pc + 1].op == Group &&
            code[pc + 1].p[1] == u.p[0] && code[pc + 1].p[2] == u.p[4] &&
            (!first_expert_row || first_captured_row) && !(trim_sample && pc + 12 == count)) {
          select_route_stripes(u, T, tile.route_mask, first_expert_row);
          route_ranks_ready = true;
          break;
        }
      }
#endif
      for (int t = first_expert_row + wave; t < T; t += waves)
        select_experts(x, a, (int *)y, (float *)b, t, lane);
      break;
    case SwiGLU:
      if constexpr (NativeDecode) break;
      for (int j = tid; j < T * 8 * 1152; j += step) {
        float g = x[2 * j], v = x[2 * j + 1];
        y[j] = (4 * tanhf(g * .25f)) / (1 + expf(-g)) * (25 * tanhf(v * .04f)) *
               a[j / 1152];
      }
      break;
    case MoeResidual:
      if constexpr (Decode) {
        active = H / 64;
        moe_residual_decode(u, positions[0]);
      } else if constexpr (Compact) {
        if (history_only && pc + 4 == count)
          moe_commit_history(u, T, positions);
        else if (trim_sample && pc + 4 == count)
          moe_residual_last(u, T, positions);
        else
          moe_residual_tiled(u, T, positions, tile.expert_history, first_captured_row);
      } else if (T <= 8)
        moe_residual_short(u, T, positions, tile.moe_history);
      else
        moe_residual_prefill(u, T, positions);
      break;
    case Combine:
      if constexpr (NativeDecode) break;
      for (int j = tid; j < T * (H / 4); j += step) {
        int token = j / (H / 4), col = j % (H / 4);
        const Float4 *src = (const Float4 *)x + token * 8 * (H / 4) + col;
        Float4 total = {};
#pragma unroll
        for (int z = 0; z < 8; ++z)
          total += src[z * (H / 4)];
        ((Float4 *)y)[j] = total;
      }
      break;
    }
    sync<Distributed>(barrier, epoch, active);
    if (trace && !tid)
      trace[pc + 1] = __builtin_amdgcn_s_memrealtime();
  }
  if (history_only && trace && !tid)
    for (int i = end + 1; i <= count; ++i)
      trace[i] = trace[end];
}
} // namespace ink

#ifdef INKLING_COMPACT_PREFILL
// The compact kernel must be compiled in its own device translation unit.
// Other entry points can otherwise raise the register budget of shared callees.
extern "C" int ink_prefill_projected_local_kv() { return 1; }
extern "C" int ink_prefill_projection_rewind() { return 1; }

extern "C" int ink_prefill_controller_slice_rows() { return 4096; }

extern "C" int ink_prefill_grid() {
  int blocks = 0, device, units;
  if (hipGetDevice(&device) != hipSuccess ||
      hipDeviceGetAttribute(&units, hipDeviceAttributeMultiprocessorCount,
                            device) != hipSuccess ||
      hipOccupancyMaxActiveBlocksPerMultiprocessor(
          &blocks, ink::engine<false, 0, false, true>, ink::threads, 0) !=
          hipSuccess)
    return 0;
  return blocks >= 2 ? 2 * units : 0;
}

static int prefill_forward(const ink::Inst *ops, int count, int rows,
                                   const int *ids, const int64_t *positions,
                                   float *output, uint32_t *barrier,
                                   hipStream_t stream, int barrier_words,
                                   uint64_t *trace, int grid, const ink::Inst *head, ink::vocab::Winner *winners,
                                   bool clear = true) {
  if (rows < ink::compact_prefill_min_rows || count <= 0 || barrier_words < 2 || grid <= 0)
    return hipErrorInvalidValue;
  if (clear) {
    auto err = hipMemsetAsync(barrier, 0, 2 * sizeof(*barrier), stream);
    if (err != hipSuccess)
      return err;
  }
  hipLaunchKernelGGL((ink::engine<false, 0, false, true>), dim3(grid),
                     dim3(ink::threads), 0, stream, ops, count, rows, ids,
                     positions, output, barrier, trace, nullptr, head, winners);
  return hipGetLastError();
}
// The caller owns a zero-initialized two-word counter for the lifetime
// of its stream. Existing entry points still accept uninitialized scratch.
extern "C" int ink_prefill_resident(const ink::Inst *ops, int count, int rows,
    const int *ids, const int64_t *positions, float *output, uint32_t *counter,
    hipStream_t stream, int words, uint64_t *trace, int grid,
    const ink::Inst *head, ink::vocab::Winner *winners) {
  if (!counter || bool(head) != bool(winners))
    return hipErrorInvalidValue;
  return prefill_forward(ops, count, rows, ids, positions, output, counter, stream,
                         words, trace, grid, head, winners, false);
}

// Same ordinary sampled program and lifetime counter as ink_prefill_resident.
extern "C" int ink_prefill_history(const ink::Inst *ops, int count, int rows,
    const int *ids, const int64_t *positions, float *output, uint32_t *counter,
    hipStream_t stream, int words, uint64_t *trace, int grid, const ink::Inst *head) {
  if (!counter || !head || output || count < 11)
    return hipErrorInvalidValue;
  return prefill_forward(ops, count, rows, ids, positions, nullptr, counter, stream,
                         words, trace, grid, head, nullptr, false);
}

extern "C" int ink_prefill_forward(const ink::Inst *ops, int count, int rows,
                                   const int *ids, const int64_t *positions,
                                   float *output, uint32_t *barrier,
                                   hipStream_t stream, int barrier_words,
                                   uint64_t *trace, int grid) {
  return prefill_forward(ops, count, rows, ids, positions, output, barrier, stream,
                         barrier_words, trace, grid, nullptr, nullptr);
}

extern "C" int ink_prefill_sample(const ink::Inst *ops, int count, int rows,
                                   const int *ids, const int64_t *positions,
                                   float *output, uint32_t *barrier,
                                   hipStream_t stream, int barrier_words,
                                   uint64_t *trace, int grid, const ink::Inst *head,
                                  void *winners) {
  if (!head || !winners)
    return hipErrorInvalidValue;
  return prefill_forward(ops, count, rows, ids, positions, output, barrier, stream,
                         barrier_words, trace, grid, head, (ink::vocab::Winner *)winners);
}
#else
extern "C" int ink_forward_profile(const ink::Inst *ops, int count, int rows,
                                   const int *ids, const int64_t *positions,
                                   float *logits, uint32_t *barrier,
                                   hipStream_t stream, uint64_t *trace) {
  if (count <= 0 || rows <= 0)
    return hipErrorInvalidValue;
  auto err = hipMemsetAsync(barrier, 0, 8, stream);
  if (err != hipSuccess)
    return err;
  if (rows == 1)
    hipLaunchKernelGGL(ink::engine<true>, dim3(60), dim3(256), 0, stream, ops,
                       count, rows, ids, positions, logits, barrier, trace);
  else if (rows < 8)
    hipLaunchKernelGGL((ink::engine<false, -1>), dim3(60), dim3(256), 0, stream,
                       ops, count, rows, ids, positions, logits, barrier, trace);
  else if (rows == 8)
    hipLaunchKernelGGL((ink::engine<false, 8>), dim3(60), dim3(256), 0, stream,
                       ops, count, rows, ids, positions, logits, barrier, trace);
  else
    hipLaunchKernelGGL(ink::engine<false>, dim3(60), dim3(256), 0, stream, ops,
                       count, rows, ids, positions, logits, barrier, trace);
  return hipGetLastError();
}

extern "C" int ink_forward(const ink::Inst *ops, int count, int rows,
                           const int *ids, const int64_t *positions,
                           float *logits, uint32_t *barrier,
                           hipStream_t stream) {
  return ink_forward_profile(ops, count, rows, ids, positions, logits, barrier,
                             stream, nullptr);
}

// Inspect the uploaded schedule's CPU copy at model construction. Only the
// top-level program counter matters: e.g. DecodeRows owns its mix children.
static int native_schedule(const ink::Inst *code, int count, bool capture_features) {
  using namespace ink;
  if (!code || count <= 0 || code[count - 1].op != DecodeVocabulary)
    return 0;
  for (int pc = 0; pc < count; ++pc) {
    const Inst &u = code[pc];
    if (capture_features && u.op == Capture) {
      if (u.n <= 0 || (unsigned)u.mode >= 4 || !u.p[0] || !u.p[1])
        return 0;
      continue;
    }
    if (!native_decode_op(u.op))
      return 0;
    switch (u.op) {
    case DecodeRows:
    case DecodeAttentionSetup:
    case DecodeResidualMix:
      if (u.n < 1 || u.n >= count - pc)
        return 0;
      pc += u.n;
      break;
    case DecodeRouterInput:
      if ((u.n != 1 && u.n != 2) || u.n + 1 >= count - pc ||
          code[pc + u.n + 1].op != DecodeRouter)
        return 0;
      pc += u.n + 1;
      break;
    case ParallelControllers:
    case AttentionProjections:
      if (pc + 1 >= count ||
          code[pc + 1].op != (u.op == ParallelControllers ? ControllerWeights : ProjectionWeights) ||
          (u.op == AttentionProjections && u.k != H))
        return 0;
      ++pc;
      break;
    case Norm:
      if (u.n != 1 || u.k != H) return 0;
      break;
    case Attention:
      // Older feature programs select the scalar softmax with layout 1.
      if ((uintptr_t)u.p[9] != 3 && !(capture_features && (uintptr_t)u.p[9] == 1)) return 0;
      if (u.k != (u.mode ? 8 : 64)) return 0;
      break;
    case MergeAttention:
      if (!u.p[3] || (u.k != 8 && u.k != 64)) return 0;
      break;
    case ControllerBlend:
      if (u.mode != 1) return 0;
      break;
    }
  }
  return 1;
}

extern "C" int ink_native_decode_schedule(const ink::Inst *code, int count) {
  return native_schedule(code, count, false);
}

extern "C" int ink_native_feature_schedule(const ink::Inst *code, int count) {
  return native_schedule(code, count, true);
}

// Mode 1 on the final DecodeVocabulary emits the hidden row and one int32
// winner while all four draft features are captured by the usual program.
extern "C" int ink_feature_winner_width() { return ink::H + 1; }

template <bool CaptureFeatures>
static int launch_decode(const ink::Inst *ops, int count,
                                  const int *ids, const int64_t *positions,
                                  float *output, uint32_t *flags, int bank,
                                  hipStream_t stream, uint64_t *trace) {
  if (count <= 0 || !flags || (bank != 0 && bank != 1))
    return hipErrorInvalidValue;
  constexpr int groups = 60;
  hipLaunchKernelGGL((ink::engine<true, 0, true, false, true, CaptureFeatures>), dim3(groups), dim3(256), 0,
                     stream, ops, count, 1, ids, positions, output, flags + bank * groups,
                     trace, flags + (1 - bank) * groups);
  return hipGetLastError();
}

extern "C" int ink_decode_forward(const ink::Inst *ops, int count,
                                  const int *ids, const int64_t *positions,
                                  float *output, uint32_t *flags, int bank,
                                  hipStream_t stream, uint64_t *trace) {
  return launch_decode<false>(ops, count, ids, positions, output, flags, bank, stream, trace);
}

extern "C" int ink_feature_decode_forward(const ink::Inst *ops, int count,
                                  const int *ids, const int64_t *positions,
                                  float *output, uint32_t *flags, int bank,
                                  hipStream_t stream, uint64_t *trace) {
  return launch_decode<true>(ops, count, ids, positions, output, flags, bank, stream, trace);
}

static int launch_short(const ink::Inst *ops, int count, int rows,
                        const int *ids, const int64_t *positions, float *output,
                        uint32_t *barrier, hipStream_t stream, uint64_t *trace,
                        uint32_t *next_flags, int *verified_tokens = nullptr) {
  constexpr int groups = 60;
  auto launch = [&](auto batch) {
    constexpr int rows_per_block = decltype(batch)::value;
    hipLaunchKernelGGL((ink::engine<false, rows_per_block, true>), dim3(groups),
                       dim3(256), 0, stream, ops, count, rows, ids, positions,
                       output, barrier, trace, next_flags, nullptr, nullptr, verified_tokens);
  };
  switch (rows) {
  case 1:
    hipLaunchKernelGGL((ink::engine<true, 0, true>), dim3(groups), dim3(256), 0,
                       stream, ops, count, rows, ids, positions, output, barrier, trace, next_flags);
    break;
  case 2:
    launch(std::integral_constant<int, 2>{});
    break;
  case 3:
    launch(std::integral_constant<int, 3>{});
    break;
  case 4:
    launch(std::integral_constant<int, 4>{});
    break;
  case 5:
    launch(std::integral_constant<int, 5>{});
    break;
  case 6:
    launch(std::integral_constant<int, 6>{});
    break;
  case 7:
    launch(std::integral_constant<int, 7>{});
    break;
  case 8:
    launch(std::integral_constant<int, 8>{});
    break;
  }
  return hipGetLastError();
}

extern "C" int ink_short_forward(const ink::Inst *ops, int count, int rows,
                                 const int *ids, const int64_t *positions, float *output,
                                 uint32_t *flags, int bank, hipStream_t stream, uint64_t *trace) {
  if (count <= 0 || rows < 1 || rows > 8 || !flags || (bank != 0 && bank != 1))
    return hipErrorInvalidValue;
  return launch_short(ops, count, rows, ids, positions, output, flags + bank * 60,
                      stream, trace, flags + (1 - bank) * 60);
}

extern "C" int ink_short_verify_selected(const ink::Inst *ops, int count, int rows,
    const int *ids, const int64_t *positions, float *output, uint32_t *flags,
    int bank, hipStream_t stream, uint64_t *trace, int *selected) {
  if (count <= 0 || rows < 2 || rows > 8 || !flags || !selected || (bank != 0 && bank != 1))
    return hipErrorInvalidValue;
  return launch_short(ops, count, rows, ids, positions, output, flags + bank * 60,
                      stream, trace, flags + (1 - bank) * 60, selected);
}

// Decode and short verification use one release word per resident workgroup.
extern "C" int ink_forward_ex(const ink::Inst *ops, int count, int rows,
                              const int *ids, const int64_t *positions,
                              float *output, uint32_t *barrier,
                              hipStream_t stream, int barrier_words,
                              uint64_t *trace) {
  if (barrier_words < 2 || count <= 0 || rows <= 0)
    return hipErrorInvalidValue;
  constexpr int groups = 60;
  if (rows > 8 || barrier_words < groups)
    return ink_forward_profile(ops, count, rows, ids, positions, output,
                               barrier, stream, trace);
  auto err = hipMemsetAsync(barrier, 0, groups * sizeof(*barrier), stream);
  if (err != hipSuccess)
    return err;
  return launch_short(ops, count, rows, ids, positions, output, barrier, stream, trace, nullptr);
}

#include "draft.h"
#include "draft_vocab.h"
#include "draft_context_step.h"
#endif
