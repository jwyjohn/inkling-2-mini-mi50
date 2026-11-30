// Move complete 64-position compact KV panels. Both ring capacities are
// multiples of 64. A partial boundary panel also carries the prefix rows
// that the next call must keep when appending at an unaligned position.
template <bool Restore>
__device__ __noinline__ void transfer_local_window(const Inst &u, int context, int tokens) {
  constexpr int words = sizeof(flash::CompactKV) / sizeof(flash::u32x4);
  int end = Restore ? context : context + tokens;
  // The short verifier may restart inside the last speculative block.
  // Export its preceding window as well as the accepted-token window.
  int rewind = (uintptr_t)u.p[5];
  int start = Restore ? max(0, context - 1023) : max(context, end - 1024 - rewind);
  int first = start / 64, stop = (end + 63) / 64;
  int retained = (uintptr_t)u.p[4] / 64, workspace = u.n / 64;
  auto *history = (flash::u32x4 *)u.p[3];
  auto *working = (flash::u32x4 *)u.p[Restore ? 0 : 1];
  for (int job = blockIdx.x; job < (stop - first) * 8; job += gridDim.x) {
    int block = first + job / 8, head = job % 8;
    auto *short_panel = history + ((block % retained) * 8 + head) * words;
    auto *long_panel = working + ((block % workspace) * 8 + head) * words;
    for (int i = threadIdx.x; i < words; i += blockDim.x) {
      if constexpr (Restore)
        long_panel[i] = short_panel[i];
      else
        short_panel[i] = long_panel[i];
    }
  }
}

// Sixteen consecutive positions of one KV head. For aligned spans, store
// full vectors across key positions and adjacent pairs of value rows.
struct PrefillCacheRows {
  alignas(16) unsigned k[32][16];
  alignas(16) int8_t v[8][128][2];
  half_t sk[16], sv[16];
};

struct ConvChannel {
  float4 taps;
  float prev[3];
};

template <bool Dynamic>
__device__ __forceinline__ ConvChannel prefill_conv_channel(const Inst &u,
    int start, int context, int channel) {
  auto w = (const float *)u.p[2] + channel;
  ConvChannel c;
  if constexpr (Dynamic)
    c.taps = make_float4(w[0], w[1024], w[2048], w[3072]);
  else {
    float4 t = ((const float4 *)u.p[2])[channel];
    c.taps = make_float4(t.w, t.z, t.y, t.x);
  }
#pragma unroll
  for (int lag = 0; lag < 3; ++lag) {
    int t = start - lag - 1;
    c.prev[lag] = t >= 0 ? ((const float *)u.p[1])[t * 1024 + channel]
                : context + t >= 0 ? ((const float *)u.p[3])[((context + t) % u.k) * 1024 + channel]
                                   : 0.f;
  }
  return c;
}

template <bool Dynamic>
__device__ __forceinline__ float advance_conv(ConvChannel &c, float current,
                                             float4 delta) {
  float4 w = c.taps;
  if constexpr (Dynamic) {
    w.x += delta.x;
    w.y += delta.y;
    w.z += delta.z;
    w.w += delta.w;
  }
  float v = fmaf(current, w.x, current);
  v = fmaf(c.prev[0], w.y, v);
  v = fmaf(c.prev[1], w.z, v);
  v = fmaf(c.prev[2], w.w, v);
  c.prev[2] = c.prev[1];
  c.prev[1] = c.prev[0];
  c.prev[0] = current;
  return conv_result(v, Dynamic ? 1.f / 3.f : 0.4472135955f, nullptr, 0);
}

__device__ __forceinline__ void commit_cache_history(const Inst &u,
    int tokens, int context, int channel) {
  for (int t = max(0, tokens - u.k); t < tokens; ++t) {
    int dst = ((context + t) % u.k) * 1024 + channel;
    ((float *)u.p[3])[dst] = ((const float *)u.p[1])[t * 1024 + channel];
  }
}

// Local attention consumes position-major prepared panels. All earlier
// positions must be unpacked before the new suffix overwrites the small ring.
__device__ __noinline__ void prepare_local_prefix(const Inst &cache,
    flash::PackedKV *panels, int context, int tokens) {
  int first = max(0, context - 1023) / 64;
  int retained = (uintptr_t)cache.p[4] / 64;
  auto *ring = (const flash::CompactKV *)cache.p[3];
  int prefix = (context + 63) / 64 - first;
  int end = context + tokens;
  for (int job = blockIdx.x; job < prefix * 8; job += gridDim.x) {
    int absolute = first + job / 8, tile = absolute % retained;
    flash::unpack_tile(panels[job], ring[tile * 8 + job % 8], min(64, context - absolute * 64));
  }
  if ((end % 64) && blockIdx.x < 8) {
    // Masked lanes still participate in packed half dot products. Initialize
    // the incomplete last panel before the writers install its live rows.
    auto *last = (flash::u32x4 *)(panels + (end / 64 - first) * 8 + blockIdx.x);
    for (int i = threadIdx.x; i < sizeof(*panels) / sizeof(*last); i += 256)
      last[i] = {};
  }
}

__device__ __forceinline__ void store_local_attention_rows(flash::PackedKV &dst,
    const PrefillCacheRows &sm, int row) {
  int tid = threadIdx.x;
  if (tid < 128)
    ((flash::u32x4 *)&dst.k[tid / 4][row])[tid % 4] = ((const flash::u32x4 *)sm.k)[tid];
  if (!row && tid < 32)
    *(flash::u32x4 *)&dst.k[tid][64] = {0, 0, 0, 0};
  int pair = tid / 32, channel = tid % 32 * 4;
  flash::u32x2 bytes = *(const flash::u32x2 *)&sm.v[pair][channel][0];
  *(flash::u32x4 *)&dst.v[row / 2 + pair][channel] = flash::expand_value_pairs(bytes);
  if (tid < 16) {
    dst.ks[row + tid] = __half2float(sm.sk[tid]) * (0.08838834764831845f * flash::LOG2E);
    dst.vs[row + tid] = __half2float(sm.sv[tid]) * flash::PSCALE;
  }
}

// Boundary rows can occupy either half of a value pair. Store that half
// individually so an adjacent producer can own the other position.
__device__ __forceinline__ void store_local_boundary(const Inst &cache, flash::PackedKV *panels,
    const PrefillCacheRows &sm, int position, int count, int head, int first, int retain) {
  int tid = threadIdx.x, capacity = (uintptr_t)cache.p[4] / 64;
  auto *history = (flash::CompactKV *)cache.p[3];
  for (int i = tid; i < count * D; i += 256) {
    int r = i / D, c = i % D, t = position + r, tile = t / 64, row = t % 64;
    auto &out = panels[(tile - first) * 8 + head];
    auto &kv = history[(tile % capacity) * 8 + head];
    int8_t value = sm.v[r / 2][c][r % 2];
    ((_Float16 *)&out.v[row / 2][c])[row % 2] = (_Float16)value;
    if (tile >= retain) kv.v[row / 2][c][row % 2] = value;
    if (c < 32) {
      uint32_t k = sm.k[c][r];
      out.k[c][row] = k;
      if (tile >= retain) kv.k[c][row] = k;
    }
    if (!c) {
      out.ks[row] = __half2float(sm.sk[r]) * (0.08838834764831845f * flash::LOG2E);
      out.vs[row] = __half2float(sm.sv[r]) * flash::PSCALE;
      if (tile >= retain) {
        kv.sk[row] = sm.sk[r];
        kv.sv[row] = sm.sv[r];
      }
    }
  }
}

template <bool Dynamic, bool Direct = false>
__device__ __noinline__ void prefill_conv_cache(const Inst &k, const Inst &v,
    const Inst &cache, int tokens, const int64_t *positions, PrefillCacheRows &sm) {
  int tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
  int context = positions[0];
  auto blocks = (flash::CompactKV *)cache.p[0];
  int leading = Direct ? (-context & 15) : 0;
  // A subsequent workgroup can start at row three or later without reading
  // the previous convolution ring. Only the first wave may commit that ring.
  if (Direct && leading && leading < 3) leading += 16;
  int leading_tiles = (leading + 15) / 16;
  int tiles = leading_tiles + (tokens - leading + 15) / 16;
  for (int job = blockIdx.x; job < tiles * 8; job += gridDim.x) {
    int head = job % 8, tile = job / 8;
    int base = tile < leading_tiles ? tile * 16 : leading + (tile - leading_tiles) * 16;
    int stop = min(base + 16, tile < leading_tiles ? leading : tokens);
    int start = base + wave * 4;
    int col = head * D + lane;
    bool aligned = !((context + base) % 16) && stop == base + 16;
    if (start < stop) {
      auto k0 = prefill_conv_channel<Dynamic>(k, start, context, col);
      auto k1 = prefill_conv_channel<Dynamic>(k, start, context, col + 64);
      auto v0 = prefill_conv_channel<Dynamic>(v, start, context, col);
      auto v1 = prefill_conv_channel<Dynamic>(v, start, context, col + 64);
      for (int t = start; t < min(start + 4, stop); ++t) {
        float4 kd = {}, vd = {};
        if constexpr (Dynamic) {
          kd = ((const float4 *)k.p[4])[t * 8 + head];
          vd = ((const float4 *)v.p[4])[t * 8 + head];
        }
        const float *x = (const float *)k.p[1] + t * 1024 + col;
        const float *y = (const float *)v.p[1] + t * 1024 + col;
        float a = advance_conv<Dynamic>(k0, x[0], kd);
        float b = advance_conv<Dynamic>(k1, x[64], kd);
        float c = advance_conv<Dynamic>(v0, y[0], vd);
        float d = advance_conv<Dynamic>(v1, y[64], vd);
        float sk, sv;
        cache_scales(true, a, b, c, d, sk, sv);
        if (Direct || aligned)
          write_compact_head(sm, t - base, lane, a, b, c, d, sk, sv);
        else {
          int pos = (context + t) % cache.n;
          write_compact_head(blocks[pos / 64 * 8 + head], pos % 64, lane, a, b, c, d, sk, sv);
        }
      }
    }
    if (Direct || aligned) {
      __syncthreads();
      int position = context + base;
      if constexpr (Direct) {
        int first = max(0, context - 1023) / 64;
        auto *panels = (flash::PackedKV *)k.p[6];
        if (aligned)
          store_local_attention_rows(panels[(position / 64 - first) * 8 + head], sm, position % 64);
        else
          store_local_boundary(cache, panels, sm, position, stop - base, head, first,
                               max(context, context + tokens - 1024 - int((uintptr_t)cache.p[5])) / 64);
      }
      int retain = Direct ? max(context, context + tokens - 1024 - int((uintptr_t)cache.p[5])) / 64 : 0;
      if (!Direct || (aligned && position / 64 >= retain)) {
        int capacity = Direct ? (uintptr_t)cache.p[4] : cache.n;
        auto *target = Direct ? (flash::CompactKV *)cache.p[3] : blocks;
        int pos = position % capacity, row = pos % 64;
        auto &dst = target[pos / 64 * 8 + head];
        if (tid < 128) {
          ((flash::u32x4 *)&dst.k[tid / 4][row])[tid % 4] = ((const flash::u32x4 *)sm.k)[tid];
          ((flash::u32x4 *)&dst.v[row / 2])[tid] = ((const flash::u32x4 *)sm.v)[tid];
        }
        if (tid < 16) {
          dst.sk[row + tid] = sm.sk[tid];
          dst.sv[row + tid] = sm.sv[tid];
        }
      }
      __syncthreads();
    }
    // Only wave zero of the first tile can read this channel's old ring.
    if (!base && !wave) {
      commit_cache_history(k, tokens, context, col);
      commit_cache_history(k, tokens, context, col + 64);
      commit_cache_history(v, tokens, context, col);
      commit_cache_history(v, tokens, context, col + 64);
    }
  }
}

// Two candidate rows share the learned sink or convolution-tap weight.
// Keep the same depth and lane reduction order as the scalar projection.
__device__ __forceinline__ void project_verify_pairs(const Inst &u, int channel,
    int tokens, int lane, float *out, int stride) {
  const float *w = (const float *)u.p[2] + channel * H + lane;
  const float *x = (const float *)u.p[1] + lane;
  for (int t = 0; t < tokens; t += 2) {
    const float *a = x + t * H, *b = x + min(t + 1, tokens - 1) * H;
    float va = 0.f, vb = 0.f;
#pragma unroll 4
    for (int k = 0; k < H; k += 64) {
      float weight = w[k];
      va = fmaf(a[k], weight, va);
      vb = fmaf(b[k], weight, vb);
    }
    va = sum(va);
    vb = sum(vb);
    if (!lane) {
      out[t * stride] = va;
      if (t + 1 < tokens) out[(t + 1) * stride] = vb;
    }
  }
}

// Input quantization uses at most 24 of the grid's 240 waves. Use the
// others for the sink and both dynamic tap projections before the dense
// product starts. All three read the original FP32 residual streams.
__device__ __noinline__ void project_setup_rows(const Inst *ops, int tokens,
    bool dynamic, int quant_waves) {
  int wave = blockIdx.x * 4 + threadIdx.x / 64, lane = threadIdx.x % 64;
  if (wave < quant_waves) return;
  int stride = gridDim.x * 4 - quant_waves;
  for (int job = wave - quant_waves; job < tokens * (dynamic ? 88 : 24); job += stride) {
    int t = job % tokens, ch = job / tokens;
    const Inst &proj = ops[ch < 24 ? 2 : ch < 56 ? 3 : 5];
    int output = ch < 24 ? ch : (ch - 24) % 32;
    float v = narrow_dot((const float *)proj.p[1] + t * H + lane,
                         (const float *)proj.p[2] + output * H + lane);
    if (!lane) ((float *)proj.p[0])[t * proj.n + output] = v;
  }
}

template <bool Dynamic>
__device__ __noinline__ void setup_verify_attention(const Inst *ops, int tokens,
    const int64_t *positions, float *delta, bool projected) {
  int block = blockIdx.x, wave = threadIdx.x / 64, lane = threadIdx.x % 64;
  if (block < 16) {
    constexpr int ki = Dynamic ? 4 : 3, vi = Dynamic ? 6 : 4;
    int head = block % 8, col = head * D + lane, start = wave * 2;
    bool key = block < 8;
    const Inst *conv = ops + (key ? ki : vi);
    const Inst &cache = ops[vi + 1];
    if constexpr (Dynamic) {
      if (!projected) {
        project_verify_pairs(conv[-1], head * 4 + wave, tokens, lane, delta + wave, 4);
        __syncthreads();
      }
    }
    if (start < tokens) {
      auto lo = prefill_conv_channel<Dynamic>(*conv, start, positions[0], col);
      auto hi = prefill_conv_channel<Dynamic>(*conv, start, positions[0], col + 64);
      for (int t = start; t < min(start + 2, tokens); ++t) {
        float4 mod = {};
        if constexpr (Dynamic)
          mod = projected ? ((const float4 *)conv->p[4])[t * 8 + head] : ((const float4 *)delta)[t];
        const float *x = (const float *)conv->p[1] + t * 1024 + col;
        float a = advance_conv<Dynamic>(lo, x[0], mod);
        float b = advance_conv<Dynamic>(hi, x[64], mod);
        int phys = positions[t] % cache.n;
        if (key) append_decode_stream<true>(cache, phys, head, lane, a, b);
        else append_decode_stream<false>(cache, phys, head, lane, a, b);
      }
    }
    // An earlier wave may still read one of the previous three ring slots.
    __syncthreads();
    if (!wave) {
      commit_cache_history(*conv, tokens, positions[0], col);
      commit_cache_history(*conv, tokens, positions[0], col + 64);
    }
  } else if (projected) {
    int job = (block - 16) * 4 + wave, waves = (gridDim.x - 16) * 4;
    for (int j = job; j < tokens * 24; j += waves)
      clip_query_head(ops[0], j, positions[j / 24], lane);
    relative_wave(ops[1], tokens, positions, job, waves);
  } else if (block < 22) {
    int head = (block - 16) * 4 + wave;
    for (int t = 0; t < tokens; ++t)
      clip_query_head(ops[0], t * 24 + head, positions[t], lane);
    const Inst &sink = ops[2];
    project_verify_pairs(sink, head, tokens, lane, (float *)sink.p[0] + head, 24);
  } else {
    relative_wave(ops[1], tokens, positions, (block - 22) * 4 + wave,
                  (gridDim.x - 22) * 4);
  }
}
