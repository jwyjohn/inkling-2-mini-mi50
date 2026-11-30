// Splitting each N128 panel between two CTAs gives 288 jobs for eight
// routed experts. The eight K stripes and their sum order are unchanged.
using WeightPair = int __attribute__((ext_vector_type(2)));
__device__ WeightPair raw_load2(BufferDescriptor, int, int, int) __asm(
    "llvm.amdgcn.raw.buffer.load.v2i32");
struct DecodeExpertTile {
  float partial[4 * 256];
  int ids[8];
  float probabilities[8];
  alignas(16) int words[(H / 128) * 32];
  float scales[H / 128];
#ifdef INKLING_CODED_W13
  uint2 books[256];
#endif
};

// Waves 1–3 bring the entire W13 input into LDS while wave 0 chooses
// the experts. The same packed K stripes serve every panel this CTA owns.
__device__ __forceinline__ void load_gate_input(const Inst &u, DecodeExpertTile &sm) {
  int i = int(threadIdx.x) - 64;
#ifdef INKLING_CODED_W13
  if (i >= 0 && (uintptr_t)u.p[7] == coded_gate_scale) {
    const auto *book = ((const CodedGate *)u.p[2])->books;
    sm.books[i] = book[i];
    if (i + 192 < 256) sm.books[i + 192] = book[i + 192];
  }
#endif
  if (i >= 0 && i < (H / 128) * 8)
    ((WeightWords *)sm.words)[i] = ((const WeightWords *)u.p[1])[i];
  else if (i >= (H / 128) * 8 && i < (H / 128) * 9) {
    int g = i - (H / 128) * 8;
    sm.scales[g] = ((const float *)u.p[4])[g];
  }
}

// A whole N128 gate panel produces 64 activations. The tail N64 panels
// produce 32, so every producer can publish complete 32-value maxima.
template <int Columns>
__device__ __forceinline__ void store_gate_activation(const Inst &u, const float *partial,
    const float *probabilities, int slot, int channel) {
  int lane = threadIdx.x;
  if (lane >= Columns / 2)
    return;
  float2 v[4];
#pragma unroll
  for (int w = 0; w < 4; ++w)
    v[w] = ((const float2 *)(partial + w * Columns))[lane];
  float g = (v[0].x + v[1].x) + (v[2].x + v[3].x);
  float up = (v[0].y + v[1].y) + (v[2].y + v[3].y);
  int offset = slot * 1152 + channel / 2 + lane;
  float act = expert_activation(g, up, probabilities[slot]);
  ((float *)u.p[0])[offset] = act;
  float peak = fabsf(act);
#pragma unroll
  for (int d = 16; d; d /= 2)
    peak = fmaxf(peak, __shfl_xor(peak, d, 32));
  if (!(lane % 32))
    ((float *)u.p[8])[offset / 32] = peak;
}

// The eight K stripes reuse the packed row and its nine scales in LDS.
__device__ __forceinline__ void pack_down_activation(const Inst &u, int slot,
                                                     DecodeExpertTile &sm) {
  const float4 *src = (const float4 *)u.p[1] + slot * (1152 / 4);
  const float4 *maxima = (const float4 *)u.p[4] + slot * 9;
  for (int i = threadIdx.x; i < 9 * 32; i += 256) {
    int g = i / 32, word = i % 32;
    float4 m = maxima[g], v = src[i];
    float peak = fmaxf(fmaxf(m.x, m.y), fmaxf(m.z, m.w));
    float scale = peak > 0.f ? peak / 127.f : 1.f;
    sm.words[g * 32 + word % 8 * 4 + word / 8] =
        pack_scaled_row(v, scale);
    if (!word)
      sm.scales[g] = scale;
  }
  __syncthreads();
}

// Complete grid rounds own N128 panels. Divide the last incomplete round
// into N64 panels so an idle CU can perform half of a remaining projection.
template <int Groups, int Columns, bool ChannelScale, bool Activated>
__device__ __noinline__ void decode_expert_panels(const Inst &u, DecodeExpertTile &sm,
    const int *ids, const float *probabilities, int first, int jobs) {
  constexpr int width = Columns / 32;
  using Words = int __attribute__((ext_vector_type(width)));
  const int tid = threadIdx.x, sub = tid / 32, col = tid % 32 * width;
  float *partial = sm.partial;
  int nt = u.n / 128;
  for (int job = blockIdx.x; job < jobs; job += gridDim.x) {
    int panel = first + job / (128 / Columns);
    int slot = panel / nt, tile = panel % nt;
    int begin = Columns == 64 ? (job & 1) * 64 : 0;
    size_t base = ((size_t)ids[slot] * nt + tile) * Groups;
    const int src = Groups == H / 128 ? 0 : slot;
    const WeightWords *input = (const WeightWords *)u.p[1] + src * Groups * 8 + sub;
    const float *scale = (const float *)u.p[4] + src * Groups;
    if constexpr (Activated && Groups == 9) {
      pack_down_activation(u, slot, sm);
      input = (const WeightWords *)sm.words + sub;
      scale = sm.scales;
    }
    if constexpr (Groups == H / 128 && ChannelScale && Activated) {
      input = (const WeightWords *)sm.words + sub;
      scale = sm.scales;
    }
    const half_t *sw = (const half_t *)u.p[3] + base * 128 + begin + col;
    auto weights = weight_buffer((const int *)u.p[2] + base * 4096, Groups * 16384);
    // Only the stripe and channel vary by lane. Keep the K-group walk
    // in the scalar offset of each read of these single-use weights.
    int lane_offset = (sub * 128 + begin + col) * 4;
    float result[width] = {}, channel[width];
    if constexpr (ChannelScale) {
#pragma unroll
      for (int c = 0; c < width; ++c)
        channel[c] = __half2float(sw[c]);
    }
#pragma unroll 1
    for (int g0 = 0; g0 < Groups; g0 += 3) {
      Words w[3][4];
      WeightWords q[3];
      float sx[3];
#pragma unroll
      for (int s = 0; s < 3; ++s) {
        int g = g0 + s;
        q[s] = input[g * 8];
        sx[s] = scale[g];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int depth_offset = (g * 32 + 8 * j) * 128 * 4;
          if constexpr (width == 4)
            w[s][j] = raw_load4(weights, lane_offset, depth_offset, 1);
          else
            w[s][j] = raw_load2(weights, lane_offset, depth_offset, 1);
        }
      }
#pragma unroll
      for (int s = 0; s < 3; ++s) {
        Words dot = {};
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int c = 0; c < width; ++c)
            dot[c] = __builtin_amdgcn_sdot4(q[s][j], w[s][j][c], dot[c], false);
#pragma unroll
        for (int c = 0; c < width; ++c) {
          float weight = ChannelScale ? channel[c] : __half2float(sw[(g0+s)*128+c]);
          result[c] = fmaf(dot[c], sx[s] * weight, result[c]);
        }
      }
    }
#pragma unroll
    for (int c = 0; c < width; ++c) {
      float val = result[c] + __shfl_down(result[c], 32);
      if (!(sub % 2))
        partial[(tid / 64) * Columns + col + c] = val;
    }
    __syncthreads();
    if constexpr (Activated && Groups == H / 128) {
      store_gate_activation<Columns>(u, partial, probabilities, slot, tile * 128 + begin);
    } else if (tid < Columns) {
      ((float *)u.p[0])[slot * u.n + tile * 128 + begin + tid] =
          (partial[tid] + partial[Columns+tid]) +
          (partial[2*Columns+tid] + partial[3*Columns+tid]);
    }
    __syncthreads();
  }
}

// The two half-waves own different adjacent output panels. Both consume
// the same pair of K stripes, so the activation words have one address per
// wave. Keep separate FP32 sums for the stripes until the original merge.
__device__ __noinline__ void decode_down_pair(const Inst &u, DecodeExpertTile &sm,
    const int *ids, int panel) {
  constexpr int groups = 9;
  int tid = threadIdx.x, lane = tid % 64, wave = tid / 64, col = lane % 32 * 4;
  int panels = u.n / 128, slot = panel / panels, tile = panel % panels;
  size_t first = (size_t(ids[slot]) * panels + tile) * groups;
  auto buffer = weight_buffer((const int *)u.p[2] + first * 4096, 2 * groups * 16384);
  int side = lane / 32;
  auto sw = *(const HalfWeights4 *)((const half_t *)u.p[3] + first * 128 + side * groups * 128 + col);
  pack_down_activation(u, slot, sm);
  const auto *input = (const WeightWords *)sm.words;
  int pair = __builtin_amdgcn_readfirstlane(wave) * 2;
  int offset = ((side * groups * 32 + pair) * 128 + col) * 4;
  float sums[2][4] = {};
#pragma unroll 1
  for (int g = 0; g < groups; g += 3) {
    WeightWords w[3][2][4], q[3][2];
    float sx[3];
#pragma unroll
    for (int s = 0; s < 3; ++s) {
      sx[s] = sm.scales[g + s];
#pragma unroll
      for (int part = 0; part < 2; ++part) {
        q[s][part] = input[(g + s) * 8 + pair + part];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          w[s][part][j] = raw_load4(buffer, offset, ((g + s) * 32 + 8 * j + part) * 512, 1);
      }
    }
#pragma unroll
    for (int s = 0; s < 3; ++s) {
#pragma unroll
      for (int part = 0; part < 2; ++part) {
        WeightWords dot = {};
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int c = 0; c < 4; ++c)
            dot[c] = __builtin_amdgcn_sdot4(q[s][part][j], w[s][part][j][c], dot[c], false);
#pragma unroll
        for (int c = 0; c < 4; ++c)
          sums[part][c] = fmaf(dot[c], sx[s] * float(sw[c]), sums[part][c]);
      }
    }
  }
#pragma unroll
  for (int c = 0; c < 4; ++c)
    sm.partial[wave * 256 + side * 128 + col + c] = sums[0][c] + sums[1][c];
  __syncthreads();
  ((float *)u.p[0])[slot * u.n + tile * 128 + tid] =
      (sm.partial[tid] + sm.partial[256 + tid]) + (sm.partial[512 + tid] + sm.partial[768 + tid]);
  __syncthreads();
}

#ifdef INKLING_CODED_W13
// Expand one W13 into the shared dense workspace for its prefill or
// verifier visit. A short visit touches only its distinct routed experts.
template <int Groups>
__device__ __noinline__ void restore_gate_matrix(const Inst &u, int tokens,
    uint2 *books, int *experts, int minimum_rows = 0) {
  const auto &m = *(const CodedGate *)u.p[1];
  const int tid = threadIdx.x;
  books[tid] = m.books[tid];
  bool sparse = tokens <= 8 && u.p[2];
  if (sparse && tid < 64) {
    int count = tokens * 8;
    int id = tid < count ? ((const int *)u.p[2])[tid] : -1;
    bool first = tid < count;
    for (int i = 0; i < tid && first; ++i)
      first = ((const int *)u.p[2])[i] != id;
    uint64_t mask = __ballot(first);
    if (first) experts[1 + __popcll(mask & ((uint64_t(1) << tid) - 1))] = id;
    if (!tid) experts[0] = __popcll(mask);
  }
  const bool grouped = tokens > 8 && u.p[3];
  if (grouped && tid < 64) {
    // Group has already materialized one count per expert. Keep the list
    // sorted, and bypass the indirection when all experts occur.
    const int *routes = (const int *)u.p[3];
    bool lo = expert_routes(routes, tokens, tid)[0] > minimum_rows;
    bool hi = expert_routes(routes, tokens, tid + 64)[0] > minimum_rows;
    uint64_t m0 = __ballot(lo), m1 = __ballot(hi);
    uint64_t prior = (uint64_t(1) << tid) - 1;
    int low_count = __popcll(m0);
    if (lo) experts[1 + __popcll(m0 & prior)] = tid;
    if (hi) experts[1 + low_count + __popcll(m1 & prior)] = tid + 64;
    if (!tid) experts[0] = low_count + __popcll(m1);
  }
  __syncthreads();
  const int count = sparse || grouped ? __builtin_amdgcn_readfirstlane(experts[0]) : 128;
  constexpr int groups_per_expert = Groups * (H / 128);
  // One wave expands a K128/N128 group. Each half-wave owns four
  // K stripes, so it looks up their shared books just once. Consecutive
  // lanes read and write adjacent four-channel vectors.
  const int col = (tid % 32) * 4, half = (tid / 32) % 2;
  for (int job = 4 * blockIdx.x + tid / 64; job < count * groups_per_expert;
       job += 4 * gridDim.x) {
    int slot = job / groups_per_expert;
    int group = count != 128 ? experts[1 + slot] * groups_per_expert + job % groups_per_expert : job;
    const uint4 ids = *(const uint4 *)(m.ids + (group * 2 + half) * 128 + col);
    const uint32_t keys[4] = {ids.x, ids.y, ids.z, ids.w};
    uint2 table[4][4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
      for (int j = 0; j < 4; ++j)
        table[c][j] = books[(keys[c] >> (8 * j)) & 255];
    }
#pragma unroll 1
    for (int stripe = 4 * half; stripe < 4 * half + 4; ++stripe) {
      const int i = stripe * 128 + col;
      const uint4 *src = (const uint4 *)(m.selectors + group * 1024 + i);
      uint4 lo = src[0], hi = src[1];
      uint2 w[4] = {{lo.x, lo.y}, {lo.z, lo.w}, {hi.x, hi.y}, {hi.z, hi.w}};
      auto *dst = (WeightWords *)((int *)u.p[0] + group * 4096 + i);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        WeightWords out;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          uint32_t selector = j < 2 ? w[c].x : w[c].y;
          out[c] = unpack_gate_word(selector >> ((j % 2) * 4), table[c][j]);
        }
        dst[j * 256] = out;
      }
    }
  }
}

template <int Columns, int Groups>
__device__ __noinline__ void coded_expert_panels(const Inst &u, const CodedGate &coded,
    DecodeExpertTile &sm, const int *ids, const float *prob, int begin, int jobs) {
  // Four consecutive depth stripes use the same four signed-magnitude
  // tables. A lane owns one column and keeps those tables across its stripes.
  constexpr int stripes = Columns / 32;
  const int tid = threadIdx.x, col = tid % Columns;
  const int stripe = (tid / Columns) * stripes, nt = H / 128;
  for (int job = blockIdx.x; job < jobs; job += gridDim.x) {
    int panel = begin + job / (128 / Columns), slot = panel / nt, tile = panel % nt;
    int start = Columns == 64 ? (job & 1) * 64 : 0, i = start + col;
    if constexpr (Groups == 9)
      pack_down_activation(u, slot, sm);
    int base = (ids[slot] * nt + tile) * Groups;
    float weight = float(((const half_t *)u.p[3])[base * 128 + i]);
    auto selectors = weight_buffer(coded.selectors + base * 8 * 128, Groups * 8192);
    const uint32_t *table = coded.ids + base * 256 + (stripe / 4) * 128 + i;
    int lane_offset = (stripe * 128 + i) * 8;
    float total[stripes] = {};
#pragma unroll 1
    for (int first = 0; first < Groups; first += 3) {
      WeightPair data[3][stripes];
      uint32_t keys[3];
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        keys[j] = table[(first + j) * 256];
#pragma unroll
        for (int part = 0; part < stripes; ++part)
          data[j][part] = raw_load2(selectors, lane_offset, (first + j) * 8192 + part * 1024, 1);
      }
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        uint32_t k = keys[j];
        uint2 book[4] = {sm.books[k & 255], sm.books[(k >> 8) & 255],
                         sm.books[(k >> 16) & 255], sm.books[k >> 24]};
        float scale = sm.scales[first + j] * weight;
#pragma unroll
        for (int part = 0; part < stripes; ++part) {
          WeightWords a = ((const WeightWords *)sm.words)[(first + j) * 8 + stripe + part];
          WeightPair w = data[j][part];
          int dot = __builtin_amdgcn_sdot4(a[0], unpack_gate_word(w[0], book[0]), 0, false);
          dot = __builtin_amdgcn_sdot4(a[1], unpack_gate_word(uint32_t(w[0]) >> 4, book[1]), dot, false);
          dot = __builtin_amdgcn_sdot4(a[2], unpack_gate_word(w[1], book[2]), dot, false);
          dot = __builtin_amdgcn_sdot4(a[3], unpack_gate_word(uint32_t(w[1]) >> 4, book[3]), dot, false);
          total[part] = fmaf(float(dot), scale, total[part]);
        }
      }
    }
#pragma unroll
    for (int part = 0; part < stripes; part += 2)
      sm.partial[((stripe + part) / 2) * Columns + col] = total[part] + total[part + 1];
    __syncthreads();
    if constexpr (Groups == H / 128) {
      store_gate_activation<Columns>(u, sm.partial, prob, slot, tile * 128 + start);
    } else if (tid < Columns) {
      ((float *)u.p[0])[slot * u.n + tile * 128 + start + tid] =
          (sm.partial[tid] + sm.partial[Columns + tid]) +
          (sm.partial[2 * Columns + tid] + sm.partial[3 * Columns + tid]);
    }
    __syncthreads();
  }
}

#endif

template <int Groups, bool ChannelScale, bool Activated = false>
__device__ __forceinline__ void decode_experts(const Inst &u, DecodeExpertTile &sm,
    const int *local_ids = nullptr, const float *local_weights = nullptr) {
  const int *ids = local_ids ? local_ids : (const int *)u.p[5];
  const float *weights = local_weights ? local_weights : (const float *)u.p[6];
  if constexpr (Groups == H / 128 && ChannelScale && Activated) {
    if (!local_ids) {
      load_gate_input(u, sm);
      __syncthreads();
    }
  }
#ifdef INKLING_CODED_W13
  if constexpr (ChannelScale && Activated) {
    if ((uintptr_t)u.p[7] == coded_gate_scale && u.n == H) {
      const auto &coded = *(const CodedGate *)u.p[2];
      if constexpr (Groups == 9) {
        // Each CTA stages one catalog for both its full and tail panels.
        sm.books[threadIdx.x] = coded.books[threadIdx.x];
        __syncthreads();
      }
      const int panels = 8 * (H / 128), tail = panels % gridDim.x;
      const int full = tail * 2 <= gridDim.x ? panels - tail : panels;
      coded_expert_panels<128, Groups>(u, coded, sm, ids, weights, 0, full);
      if (full < panels)
        coded_expert_panels<64, Groups>(u, coded, sm, ids, weights, full, 2 * tail);
      return;
    }
  }
#endif
  int panels = 8 * (u.n / 128);
  int tail = panels % gridDim.x;
  int full = tail * 2 <= gridDim.x ? panels - tail : panels;
  if constexpr (Groups == 9 && ChannelScale && Activated) {
    if (u.n == H && gridDim.x == 60 && full == 120)
      decode_down_pair(u, sm, ids, 2 * blockIdx.x);
    else
      decode_expert_panels<Groups, 128, ChannelScale, Activated>(u, sm, ids, weights, 0, full);
  } else {
    decode_expert_panels<Groups, 128, ChannelScale, Activated>(u, sm, ids, weights, 0, full);
  }
  if (full < panels)
    decode_expert_panels<Groups, 64, ChannelScale, Activated>(u, sm, ids, weights, full, 2 * tail);
}

template <int Groups>
__device__ __forceinline__ void dispatch_expert_row(const Inst &u, DecodeExpertTile &sm,
    const int *ids = nullptr, const float *weights = nullptr) {
  constexpr Op activated_op = Groups == H / 128 ? DecodeGateActivation : DecodeDownActivation;
  if (u.op == activated_op) {
    if (u.p[7])
      decode_experts<Groups, true, true>(u, sm, ids, weights);
    else
      decode_experts<Groups, false, true>(u, sm, ids, weights);
  } else if (u.p[7]) {
    decode_experts<Groups, true>(u, sm, ids);
  } else {
    decode_experts<Groups, false>(u, sm, ids);
  }
}

// Two router rows per CU and one additional row on CUs 0..7 cover all
// 128 experts. Their contiguous high words arrive while the same CTA
// builds the normalized input. Wave 3 of the first 18 CTAs packs W13.
struct DecodeRouterRows {
  float input[2 * H];
  alignas(16) uint2 weights[3][H / 4];
};

__device__ __forceinline__ int first_router_expert(int block) {
  return 2 * block + min(block, 8);
}

__device__ __forceinline__ void prefetch_router_weights(const Inst &u, DecodeRouterRows &sm) {
  int first = first_router_expert(blockIdx.x);
  auto buf = weight_buffer((const uint2 *)u.p[2] + first * (H / 4), (2 + (blockIdx.x < 8)) * H * 2);
  if (blockIdx.x < 8)
    fetch_contiguous<3 * H / 2>(buf, 0, sm.weights);
  else
    fetch_contiguous<2 * H / 2>(buf, 0, sm.weights);
}

// Four adjacent coefficients are the four consecutive FMAs of one lane.
// Expanding the stored high words reconstructs the exact FP32 operands.
template <bool Staged = false>
__device__ __noinline__ void decode_router_inputs(const Inst &u, const float *input,
                                                   const uint2 *weights = nullptr) {
  const int wave = blockIdx.x * 4 + threadIdx.x / 64, lane = threadIdx.x % 64;
  const int local = threadIdx.x / 64;
  const int expert = Staged ? first_router_expert(blockIdx.x) + local : wave;
  const bool score = Staged ? local < 2 + (blockIdx.x < 8) : wave < 128;
  if (score) {
    const uint2 *packed = (Staged ? weights + local * (H / 4) : (const uint2 *)u.p[2] + expert * (H / 4)) + lane;
    float acc = 0.f;
#pragma unroll 3
    for (int group = 0; group < H / 256; ++group) {
      uint2 w = packed[64 * group];
      const float *x = input + group * 256 + lane;
      acc = fmaf(x[0], __uint_as_float(w.x << 16), acc);
      acc = fmaf(x[64], __uint_as_float(w.x & 0xffff0000u), acc);
      acc = fmaf(x[128], __uint_as_float(w.y << 16), acc);
      acc = fmaf(x[192], __uint_as_float(w.y & 0xffff0000u), acc);
    }
    acc = sum(acc);
    if (!lane)
      ((float *)u.p[7])[expert] = acc;
  } else if (Staged ? local == 3 && blockIdx.x < H / 128 : wave < 128 + H / 128) {
    int group = Staged ? int(blockIdx.x) : wave - 128;
    float lo = input[128 * group + lane], hi = input[128 * group + lane + 64];
    float peak = maximum(fmaxf(fabsf(lo), fabsf(hi)));
    float scale = peak > 0.f ? peak / 127.f : 1.f;
    if (!lane)
      ((float *)u.p[6])[group] = scale;
    store_expert_words((int *)u.p[5] + group * 32, lane, lo, hi, scale);
  }
}
