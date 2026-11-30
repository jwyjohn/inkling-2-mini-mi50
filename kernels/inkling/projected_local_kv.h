// One resident CTA owns a complete local K or V head for 64 prompt rows.
// Keep the projection on chip and export only the rows spanning a tile edge.
namespace projected_kv {
constexpr int heads = 8, width = heads * D, groups = H / 128, edges = 7;

__device__ __forceinline__ uint32_t pack_key(int8_t x) {
  uint32_t word = (uint8_t)x;
  word |= __shfl_down(word, 1) << 8;
  return word | (__shfl_down(word, 2) << 16);
}

template <bool Key>
__device__ __forceinline__ void publish_four(const Inst *pair, int position, int count,
    int head, int first, int retain, float (&lo)[4], float (&hi)[4]) {
  int lane = threadIdx.x % 64, row = position % 64, block = position / 64;
  auto *panels = (flash::PackedKV *)pair[2].p[6];
  const Inst &cache = pair[4];
  auto *history = (flash::CompactKV *)cache.p[3];
  int capacity = (uintptr_t)cache.p[4] / 64;
  int8_t x[4], y[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    float squared = sum(fmaf(hi[r], hi[r], lo[r] * lo[r]));
    float factor = Key ? fminf(1.f, 22.627416998f / (sqrtf(squared) + 1e-6f))
                       : rsqrtf(squared / D + 1e-6f);
    float a = lo[r] * factor, b = hi[r] * factor;
    float step = maximum(fmaxf(fabsf(a), fabsf(b))) / 127.f;
    if (step == 0.f) step = 1.f;
    x[r] = quantize_i8(a / step);
    y[r] = quantize_i8(b / step);
    if (r < count) {
      int t = position + r, tile = t / 64, offset = t % 64;
      auto &dst = panels[(tile - first) * heads + head];
      auto &hist = history[(tile % capacity) * heads + head];
      if (!lane) {
        half_t scale = __float2half(step);
        if constexpr (Key)
          dst.ks[offset] = __half2float(scale) * (0.08838834764831845f * flash::LOG2E);
        else
          dst.vs[offset] = __half2float(scale) * flash::PSCALE;
        if (tile >= retain) (Key ? hist.sk : hist.sv)[offset] = scale;
      }
      if constexpr (Key) {
        if (!offset && lane < 32) *(flash::u32x4 *)&dst.k[lane][64] = {};
      }
      // A group can straddle two panels or share its last half pair with
      // another wave when the scheduler resumes at an arbitrary position.
      if ((row % 4) || count != 4) {
        if constexpr (Key) {
          auto k0 = pack_key(x[r]), k1 = pack_key(y[r]);
          if (!(lane % 4)) {
            dst.k[lane / 4][offset] = k0;
            dst.k[16 + lane / 4][offset] = k1;
            if (tile >= retain) {
              hist.k[lane / 4][offset] = k0;
              hist.k[16 + lane / 4][offset] = k1;
            }
          }
        } else {
          ((_Float16 *)&dst.v[offset / 2][lane])[offset % 2] = (_Float16)x[r];
          ((_Float16 *)&dst.v[offset / 2][64 + lane])[offset % 2] = (_Float16)y[r];
          if (tile >= retain) {
            hist.v[offset / 2][lane][offset % 2] = x[r];
            hist.v[offset / 2][64 + lane][offset % 2] = y[r];
          }
        }
      }
    }
  }
  if ((row % 4) || count != 4) return;
  auto &dst = panels[(block - first) * heads + head];
  auto &hist = history[(block % capacity) * heads + head];
  if constexpr (Key) {
    flash::u32x4 a, b;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      a[r] = pack_key(x[r]);
      b[r] = pack_key(y[r]);
    }
    if (!(lane % 4)) {
      *(flash::u32x4 *)&dst.k[lane / 4][row] = a;
      *(flash::u32x4 *)&dst.k[16 + lane / 4][row] = b;
      if (block >= retain) {
        *(flash::u32x4 *)&hist.k[lane / 4][row] = a;
        *(flash::u32x4 *)&hist.k[16 + lane / 4][row] = b;
      }
    }
  } else {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      int t = 2 * j, group = row / 2 + j;
      dst.v[group][lane] = flash::as_u(flash::half2_t{(_Float16)x[t], (_Float16)x[t + 1]});
      dst.v[group][64 + lane] = flash::as_u(flash::half2_t{(_Float16)y[t], (_Float16)y[t + 1]});
      if (block >= retain) {
        *(uint16_t *)&hist.v[group][lane][0] = (uint8_t)x[t] | ((uint16_t)(uint8_t)x[t + 1] << 8);
        *(uint16_t *)&hist.v[group][64 + lane][0] = (uint8_t)y[t] | ((uint16_t)(uint8_t)y[t + 1] << 8);
      }
    }
  }
}

template <bool Key>
__device__ __noinline__ void project(const Inst *pair, int tile, int head, int position, int live,
    int first, int retain, int tokens, CompactGateTile &sm) {
  const Inst &u = pair[Key ? 0 : 1], &conv = pair[Key ? 2 : 3];
  int tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
  const int *input = (const int *)matrix_pointer<true>(u, 9) + (size_t)tile * groups * 33 * 64;
  float out[4][8];
  compact_channel_product<64, true>(u, input, head * groups, groups, tid / 16 * 4, tid % 16 * 4,
                                    sm.panels, out);
  prefill_output_conv::publish<64>(out, sm.projection);
  __syncthreads();
  auto *strip = (float *)u.p[0] + tile * edges * width + head * D;
  for (int i = tid; i < edges * D; i += 256) {
    int r = i / D, c = i % D;
    int source = r < 4 ? r : live - edges + r;
    strip[r * width + c] = source >= 0 && source < live ? sm.projection[source][c] : 0.f;
  }
  prefill_output_conv::save_rewind(sm.projection, (float *)u.p[0], conv.k, tokens, tile,
                                  head * D, width, edges);
  int col = head * D + lane;
  float4 w0 = ((const float4 *)conv.p[2])[col], w1 = ((const float4 *)conv.p[2])[col + 64];
  for (int r = 4 + wave * 4; r < live; r += 16) {
    float a[4], b[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int j = r + i;
      a[i] = prefill_output_conv::convolve(sm.projection[j][lane], sm.projection[j - 1][lane],
          sm.projection[j - 2][lane], sm.projection[j - 3][lane], w0, nullptr, 0);
      b[i] = prefill_output_conv::convolve(sm.projection[j][64 + lane], sm.projection[j - 1][64 + lane],
          sm.projection[j - 2][64 + lane], sm.projection[j - 3][64 + lane], w1, nullptr, 0);
    }
    publish_four<Key>(pair, position + r, min(live - r, 4), head, first, retain, a, b);
  }
  __syncthreads();
}

__device__ __noinline__ void interiors(const Inst *pair, int tokens, int context, CompactGateTile &sm) {
  int first = max(0, context - 1023) / 64;
  int retain = max(context, context + tokens - 1024 - int((uintptr_t)pair[4].p[5])) / 64;
  for (int job = blockIdx.x; job < ((tokens + 63) / 64) * heads * 2; job += gridDim.x) {
    int tile = job / (2 * heads), head = job % heads;
    int position = context + 64 * tile, live = min(tokens - tile * 64, 64);
    if ((job / heads) % 2) project<false>(pair, tile, head, position, live, first, retain, tokens, sm);
    else project<true>(pair, tile, head, position, live, first, retain, tokens, sm);
  }
}

template <bool Key>
__device__ __forceinline__ void edge(const Inst *pair, int tile, int head, int tokens, int context) {
  const Inst &conv = pair[Key ? 2 : 3];
  const float *strips = (const float *)conv.p[1];
  float *ring = (float *)conv.p[3];
  int lane = threadIdx.x % 64, col = head * D + lane;
  float lo[4], hi[4];
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    int c = col + side * 64;
    float4 taps = ((const float4 *)conv.p[2])[c];
    float h[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      h[j] = tile ? strips[(tile * edges - 1 - j) * width + c]
                  : context > j ? ring[((context - 1 - j) % conv.k) * width + c] : 0.f;
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      float v = strips[(tile * edges + r) * width + c];
      (side ? hi : lo)[r] = prefill_output_conv::convolve(v, h[0], h[1], h[2], taps, nullptr, 0);
      h[2] = h[1];
      h[1] = h[0];
      h[0] = v;
    }
    if (!tile) {
      const float *tail = strips + ((tokens + 63) / 64 * edges) * width;
      for (int j = 0; j < conv.k - 3; ++j)
        ring[((context + tokens - conv.k + j) % conv.k) * width + c] = tail[j * width + c];
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        int t = tokens - 3 + j, src_tile = t / 64;
        int live = min(tokens - src_tile * 64, 64);
        int slot = 4 + t % 64 - (live - 3);
        ring[((context + t) % conv.k) * width + c] = strips[(src_tile * edges + slot) * width + c];
      }
    }
  }
  int first = max(0, context - 1023) / 64;
  int retain = max(context, context + tokens - 1024 - int((uintptr_t)pair[4].p[5])) / 64;
  publish_four<Key>(pair, context + tile * 64, min(4, tokens - tile * 64), head, first, retain, lo, hi);
}
__device__ __noinline__ void boundaries(const Inst *pair, int tokens, int context) {
  for (int job = blockIdx.x * 4 + threadIdx.x / 64; job < ((tokens + 63) / 64) * heads * 2; job += gridDim.x * 4) {
    int tile = job / (heads * 2), head = job % heads;
    if ((job / heads) % 2) edge<false>(pair, tile, head, tokens, context);
    else edge<true>(pair, tile, head, tokens, context);
  }
}
} // namespace projected_kv
