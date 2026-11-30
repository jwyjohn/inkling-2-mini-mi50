__device__ __forceinline__ void clip_query_values(const Inst &u, int j, int pos, int lane,
                                                  float x0, float x1) {
  const float *w = (const float *)u.p[3] + (j % 24) * D;
  int i = j * D + lane;
  float w0 = w[lane], w1 = w[lane + 64];
  float t0 = x0 * w0, t1 = x1 * w1;
  float ss = sum(fmaf(t1, t1, t0 * t0));
  float clip = fminf(1.f, 22.627416998f / (sqrtf(ss) + 1e-6f));
  if (u.mode)
    clip *=
        1.f + .1f * logf(fmaxf(1.f, (pos + 1) / 8192.f));
  float v = (x0 * clip) * w0, z = (x1 * clip) * w1;
  float mx = maximum(fmaxf(fabsf(v), fabsf(z)));
  float scale = mx > 0.f ? mx / 127.f : 1.f;
  if (!lane)
    ((float *)u.p[2])[j] = scale;
  ((int8_t *)u.p[0])[i] = quantize_i8(v / scale);
  ((int8_t *)u.p[0])[i + 64] = quantize_i8(z / scale);
}

__device__ __forceinline__ void clip_query_head(const Inst &u, int j, int pos, int lane) {
  const float *x = (const float *)u.p[1] + j * D + lane;
  clip_query_values(u, j, pos, lane, x[0], x[64]);
}

template <class Tile>
__device__ __forceinline__ void write_compact_head(Tile &dest, int row, int lane,
    float k0, float k1, float v0, float v1, float sk, float sv) {
  unsigned lo = (uint8_t)quantize_i8(k0 / sk),
           hi = (uint8_t)quantize_i8(k1 / sk);
  lo |= __shfl_down(lo, 1) << 8;
  lo |= __shfl_down(lo, 2) << 16;
  hi |= __shfl_down(hi, 1) << 8;
  hi |= __shfl_down(hi, 2) << 16;
  if (!(lane % 4)) {
    dest.k[lane / 4][row] = lo;
    dest.k[16 + lane / 4][row] = hi;
  }
  dest.v[row / 2][lane][row % 2] = quantize_i8(v0 / sv);
  dest.v[row / 2][64 + lane][row % 2] = quantize_i8(v1 / sv);
  if (!lane) {
    dest.sk[row] = __float2half(sk);
    dest.sv[row] = __float2half(sv);
  }
}

__device__ __forceinline__ void cache_scales(bool normalize, float &k0,
    float &k1, float &v0, float &v1, float &sk, float &sv) {
  if (normalize) {
    float kn = sum(fmaf(k1, k1, k0 * k0));
    float vn = sum(fmaf(v1, v1, v0 * v0));
    float clip = fminf(1.f, 22.627416998f / (sqrtf(kn) + 1e-6f));
    float rms = rsqrtf(vn / D + 1e-6f);
    k0 *= clip;
    k1 *= clip;
    v0 *= rms;
    v1 *= rms;
  }
  sk = maximum(fmaxf(fabsf(k0), fabsf(k1))) / 127.f;
  sv = maximum(fmaxf(fabsf(v0), fabsf(v1))) / 127.f;
  if (sk == 0)
    sk = 1;
  if (sv == 0)
    sv = 1;
}

__device__ __forceinline__ void cache_head(const Inst &u, int phys, int head, int lane,
                                          float k0, float k1, float v0, float v1) {
  float sk, sv;
  cache_scales(u.op == NormalizeCache, k0, k1, v0, v1, sk, sv);
  if (u.k == 64) {
    int row = phys % 64;
    auto &dest = ((flash::CompactKV *)u.p[0])[(phys / 64) * 8 + head];
    write_compact_head(dest, row, lane, k0, k1, v0, v1, sk, sv);
    return;
  }
  KV &rec = ((KV *)u.p[0])[phys * 8 + head];
  if (!lane) {
    rec.sk = __float2half(sk);
    rec.sv = __float2half(sv);
  }
  rec.k[lane] = quantize_i8(k0 / sk);
  rec.k[lane + 64] = quantize_i8(k1 / sk);
  rec.v[lane] = quantize_i8(v0 / sv);
  rec.v[lane + 64] = quantize_i8(v1 / sv);
}

// A wave owns the full K or V head and its independent convolution
// history. Read all three old slots before replacing the current one.
template <bool Dynamic>
__device__ __forceinline__ float convolve_decode_value(const Inst &u, int pos,
    int c, const float *delta, float current) {
  const float *weight = (const float *)u.p[2];
  float *ring = (float *)u.p[3];
  int slot = pos % u.k, at = slot;
  float prev[3];
#pragma unroll
  for (int lag = 0; lag < 3; ++lag) {
    at = at ? at - 1 : u.k - 1;
    prev[lag] = pos > lag ? ring[at * 1024 + c] : 0.f;
  }
  float4 taps;
  if constexpr (Dynamic) {
    taps = make_float4(weight[c] + delta[0], weight[1024 + c] + delta[1],
                       weight[2048 + c] + delta[2], weight[3072 + c] + delta[3]);
  } else {
    float4 f = ((const float4 *)weight)[c];
    taps = make_float4(f.w, f.z, f.y, f.x);
  }
  float v = fmaf(current, taps.x, current);
  v = fmaf(prev[0], taps.y, v);
  v = fmaf(prev[1], taps.z, v);
  v = fmaf(prev[2], taps.w, v);
  ring[slot * 1024 + c] = current;
  return conv_result(v, Dynamic ? 1.f / 3.f : 0.4472135955f, nullptr, 0);
}

template <bool Dynamic>
__device__ __forceinline__ float decode_convolution(const Inst &u, int pos, int c, const float *delta) {
  return convolve_decode_value<Dynamic>(u, pos, c, delta, ((const float *)u.p[1])[c]);
}

template <bool Key>
__device__ __forceinline__ void append_decode_stream(const Inst &u, int phys,
    int head, int lane, float a, float b) {
  if (u.op == NormalizeCache) {
    float ss = sum(fmaf(b, b, a * a));
    float mul = Key ? fminf(1.f, 22.627416998f / (sqrtf(ss) + 1e-6f)) :
                      rsqrtf(ss / D + 1e-6f);
    a *= mul;
    b *= mul;
  }
  float scale = maximum(fmaxf(fabsf(a), fabsf(b))) / 127.f;
  if (scale == 0.f) scale = 1.f;
  int8_t qa = quantize_i8(a / scale), qb = quantize_i8(b / scale);
  if (u.k == 64) {
    int row = phys % 64;
    auto &dst = ((flash::CompactKV *)u.p[0])[phys / 64 * 8 + head];
    if constexpr (Key) {
      unsigned lo = (uint8_t)qa, hi = (uint8_t)qb;
      lo |= __shfl_down(lo, 1) << 8;
      lo |= __shfl_down(lo, 2) << 16;
      hi |= __shfl_down(hi, 1) << 8;
      hi |= __shfl_down(hi, 2) << 16;
      if (!(lane % 4)) {
        dst.k[lane / 4][row] = lo;
        dst.k[16 + lane / 4][row] = hi;
      }
      if (!lane) dst.sk[row] = __float2half(scale);
    } else {
      dst.v[row / 2][lane][row % 2] = qa;
      dst.v[row / 2][64 + lane][row % 2] = qb;
      if (!lane) dst.sv[row] = __float2half(scale);
    }
  } else {
    KV &dst = ((KV *)u.p[0])[phys * 8 + head];
    int8_t *bytes = Key ? dst.k : dst.v;
    bytes[lane] = qa;
    bytes[64 + lane] = qb;
    if (!lane) (Key ? dst.sk : dst.sv) = __float2half(scale);
  }
}

#ifndef INKLING_COMPACT_PREFILL
// Q, and each static K/V convolution, consume exactly one N128 output.
// Finish them in the owning CTA before the projection reduction leaves LDS.
__device__ __noinline__ void project_attention_rows(const Inst &u, const Inst &weights,
    const Inst *ops, bool dynamic, int pos, decode_projection::Tile &sm) {
  int panel = blockIdx.x, tid = threadIdx.x;
  float scale = 1.f;
  int source = -1;
  if (panel < 24 || (!dynamic && panel < 40)) {
    decode_projection::project_panel<128, true>(u, weights, panel, 0, sm, scale, source);
    if (tid < 64) {
      float a = __int_as_float(sm.partial[0][tid]);
      float b = __int_as_float(sm.partial[0][tid + 64]);
      if (panel < 24) {
        clip_query_values(ops[0], panel, pos, tid, a, b);
      } else {
        int head = (panel - 24) % 8, c = head * D + tid;
        bool key = panel < 32;
        const Inst &conv = ops[key ? 3 : 4], &cache = ops[5];
        a = convolve_decode_value<false>(conv, pos, c, nullptr, a);
        b = convolve_decode_value<false>(conv, pos, c + 64, nullptr, b);
        if (key)
          append_decode_stream<true>(cache, pos % cache.n, head, tid, a, b);
        else
          append_decode_stream<false>(cache, pos % cache.n, head, tid, a, b);
      }
    }
  } else {
    decode_projection::project_panel<128>(u, weights, panel, 0, sm, scale, source);
  }
}

__device__ __noinline__ void finish_local_attention_rows(const Inst *ops, const int64_t *positions) {
  int job = blockIdx.x * 4 + threadIdx.x / 64, lane = threadIdx.x % 64;
  if (job < 24) {
    const Inst &sink = ops[2];
    float v = narrow_dot((const float *)sink.p[1] + lane, (const float *)sink.p[2] + job * H + lane);
    if (!lane) ((float *)sink.p[0])[job] = v;
  } else {
    relative_wave(ops[1], 1, positions, job - 24, 104);
  }
}
#endif

// One CU per stream and KV head. Global K and V deltas run concurrently.
// The remaining waves cover 24 query/sink heads and 192 bias tiles once.
template <bool Dynamic, int RelativeWaves = 192, bool QueryReady = false>
__device__ __noinline__ void setup_decode_attention(const Inst *ops,
    const int64_t *positions, float *delta) {
  int lane = threadIdx.x % 64, wave = threadIdx.x / 64, block = blockIdx.x;
  int pos = positions[0];
  if (block < 16) {
    constexpr int ki = Dynamic ? 4 : 3, vi = Dynamic ? 6 : 4;
    int head = block % 8;
    bool key = block < 8;
    const Inst *conv = ops + (key ? ki : vi);
    if constexpr (Dynamic) {
      const Inst &proj = conv[-1];
      float v = narrow_dot((const float *)proj.p[1] + lane,
                           (const float *)proj.p[2] + (head * 4 + wave) * H + lane);
      if (!lane) delta[wave] = v;
      __syncthreads();
    }
    if (!wave) {
      const Inst &cache = ops[vi + 1];
      int c = head * D + lane, phys = pos % cache.n;
      float a = decode_convolution<Dynamic>(*conv, pos, c, delta);
      float b = decode_convolution<Dynamic>(*conv, pos, c + 64, delta);
      if (key) append_decode_stream<true>(cache, phys, head, lane, a, b);
      else append_decode_stream<false>(cache, phys, head, lane, a, b);
    } else if (key) {
      int row = head * 3 + wave - 1;
      if constexpr (!QueryReady) clip_query_head(ops[0], row, pos, lane);
      const Inst &sink = ops[2];
      float v = narrow_dot((const float *)sink.p[1] + lane,
                           (const float *)sink.p[2] + row * H + lane);
      if (!lane) ((float *)sink.p[0])[row] = v;
    } else {
      relative_wave(ops[1], 1, positions, head * 3 + wave - 1, RelativeWaves);
    }
  } else {
    int job = 24 + (block - 16) * 4 + wave;
    if (job < RelativeWaves)
      relative_wave(ops[1], 1, positions, job, RelativeWaves);
  }
}
