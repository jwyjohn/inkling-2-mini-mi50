// A workgroup scans one split for the three queries sharing a KV head.
// Each wave reads its own tile. Every lane scores one key and accumulates
// two output channels, exchanging probabilities within the wave.
struct DecodePartials {
  float value[4][3][130];
};

__device__ __forceinline__ void store_decode_split(const DecodePartials &sm,
    const Inst &u, int head, int part, int query, int lane) {
  float peak0 = -1e30f, z = 0.f, a = 0.f, b = 0.f;
#pragma unroll
  for (int w = 0; w < 4; ++w)
    peak0 = fmaxf(peak0, sm.value[w][query][128]);
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const float *partial = sm.value[w][query];
    float factor = exp2f(partial[128] - peak0);
    a = fmaf(partial[lane * 2], factor, a);
    b = fmaf(partial[lane * 2 + 1], factor, b);
    z = fmaf(partial[129], factor, z);
  }
  float *dst = (float *)u.p[7] + (head * u.k + part) * 130;
  dst[lane * 2] = a;
  dst[lane * 2 + 1] = b;
  if (!lane) {
    dst[128] = peak0 / flash::LOG2E;
    dst[129] = z;
  }
}

__device__ __noinline__ void tiled_decode(const Inst &u, int pos,
                                          DecodePartials &sm) {
  int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
  int lo = u.mode ? max(0, pos - 1023) : 0;
  int first = lo / 64, tiles = pos / 64 + 1 - first;
  for (int task = blockIdx.x; task < 8 * u.k; task += gridDim.x) {
    int kv = task / u.k, part = task % u.k;
    int row = kv * 3, begin = first + part * tiles / u.k;
    int end = first + (part + 1) * tiles / u.k;
    float peak[3], denom[3], acc[3][2] = {}, qs[3];
#pragma unroll
    for (int h = 0; h < 3; ++h) {
      bool sink = part == 0 && wave == 0;
      peak[h] = sink ? ((const float *)u.p[4])[row + h] * flash::LOG2E : -1e30f;
      denom[h] = sink && lane == 0 ? 1.f : 0.f;
      qs[h] = ((const float *)u.p[6])[row + h] * (0.08838834765f * flash::LOG2E);
    }
    for (int t = begin + wave; t < end; t += 4) {
      int physical = u.mode ? t % (u.n / 64) : t;
      const auto &block = ((const flash::CompactKV *)u.p[2])[physical * 8 + kv];
      int dist = pos - (t * 64 + lane);
      bool live = dist >= 0 && (!u.mode || dist < 1024);
      float sk = live ? __half2float(block.sk[lane]) : 0.f;
      float sv = live ? __half2float(block.sv[lane]) * flash::PSCALE : 0.f;
      int dots[3] = {};
#pragma unroll 8
      for (int d = 0; d < 32; ++d) {
        int word = block.k[d][lane];
#pragma unroll
        for (int h = 0; h < 3; ++h)
          dots[h] = __builtin_amdgcn_sdot4(
              ((const int *)u.p[5])[(row + h) * 32 + d], word, dots[h], false);
      }
      uint32_t pairs[3];
#pragma unroll
      for (int h = 0; h < 3; ++h) {
        float bias = live && dist < 1024 ? ((const float *)u.p[3])[(row + h) * 1024 + dist] : 0.f;
        float score = live ? fmaf(float(dots[h]) * qs[h], sk, bias * flash::LOG2E) : -INFINITY;
        float mx = flash::dpp_max16(fmaxf(peak[h], score));
        mx = fmaxf(mx, __shfl_xor(mx, 16));
        mx = fmaxf(mx, __shfl_xor(mx, 32));
        float corr = exp2f(peak[h] - mx), p = exp2f(score - mx);
        peak[h] = mx;
        denom[h] = fmaf(denom[h], corr, p);
        acc[h][0] *= corr;
        acc[h][1] *= corr;
        float pv = p * sv;
        pairs[h] = flash::as_u(flash::half2_t{(_Float16)pv, (_Float16)__shfl_xor(pv, 1)});
      }
#pragma unroll
      for (int p = 0; p < 32; ++p) {
        uint32_t v = *(const uint32_t *)&block.v[p][lane * 2][0] ^ 0x80808080u;
        auto a = flash::as_h2(flash::i8pair(v, 0x04010400u));
        auto b = flash::as_h2(flash::i8pair(v, 0x04030402u));
#pragma unroll
        for (int h = 0; h < 3; ++h) {
          auto prob = flash::as_h2(__builtin_amdgcn_readlane(pairs[h], 2 * p));
          acc[h][0] = __builtin_amdgcn_fdot2(prob, a, acc[h][0], false);
          acc[h][1] = __builtin_amdgcn_fdot2(prob, b, acc[h][1], false);
        }
      }
    }
#pragma unroll
    for (int h = 0; h < 3; ++h) {
      float *partial = sm.value[wave][h];
      partial[lane * 2] = acc[h][0] / flash::PSCALE;
      partial[lane * 2 + 1] = acc[h][1] / flash::PSCALE;
      float z = sum(denom[h]);
      if (!lane) {
        partial[128] = peak[h];
        partial[129] = z;
      }
    }
    __syncthreads();
    if (wave < 3)
      store_decode_split(sm, u, row + wave, part, wave, lane);
    __syncthreads();
  }
}

// Decode consumes exactly four signed bytes from V as two half2 operands.
// The gfx906 typed-buffer unit performs this exact integer-to-half conversion.
using DecodeHalf4 = _Float16 __attribute__((ext_vector_type(4)));
__device__ DecodeHalf4 load_decode_values(BufferDescriptor, int, int, int, int)
    __asm("llvm.amdgcn.raw.tbuffer.load.v4f16");

__device__ __forceinline__ BufferDescriptor decode_value_buffer(const flash::CompactKV &kv) {
  auto desc = weight_buffer(kv.v, sizeof(kv.v));
  desc[3] |= 0xfac; // X, Y, Z, W component selectors.
  return desc;
}

__device__ __forceinline__ flash::u32x2 decode_value_pair(BufferDescriptor values,
                                                          int offset) {
  // BUF_DATA_FORMAT_8_8_8_8 | (BUF_NUM_FORMAT_SSCALED << 4).
  return __builtin_bit_cast(flash::u32x2, load_decode_values(values, offset, 0, 58, 0));
}

template <int Word>
__device__ __forceinline__ void decode_query_keys(const flash::CompactKV &kv,
    int index, int q0, int q1, WeightWords &dots) {
  int q = flash::row_broadcast<Word % 16>(Word < 16 ? q0 : q1);
  WeightWords k = *(const WeightWords *)&kv.k[Word][4 * index];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    dots[j] = __builtin_amdgcn_sdot4(q, k[j], dots[j], false);
  if constexpr (Word < 31)
    decode_query_keys<Word + 1>(kv, index, q0, q1, dots);
}

__device__ __noinline__ void long_decode_splits(const Inst &u, int pos,
                                                 DecodePartials &sm) {
  const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
  const int query = lane / 16, index = lane % 16;
  const int tiles = pos / 64 + 1;
  for (int task = blockIdx.x; task < 8 * 64; task += gridDim.x) {
    int kv = task % 8, part = task / 8;
    int begin = part * tiles / 64, end = (part + 1) * tiles / 64;
    int head = kv * 3 + min(query, 2);
    const int *q = (const int *)u.p[5] + head * 32;
    int q0 = q[index], q1 = q[16 + index];
    float qs = ((const float *)u.p[6])[head] * (0.08838834765f * flash::LOG2E);
    bool sink = !part && !wave;
    float peak = sink ? ((const float *)u.p[4])[head] * flash::LOG2E : -1e30f;
    float mass[4] = {float(sink && !index), 0.f, 0.f, 0.f}, acc[3][2] = {};
    for (int t = begin + wave; t < end; t += 4) {
      const auto &block = ((const flash::CompactKV *)u.p[2])[t * 8 + kv];
      int dist = pos - (t * 64 + 4 * index);
      const float *relative = (const float *)u.p[3] + head * 1024;
      WeightWords dots = {};
      decode_query_keys<0>(block, index, q0, q1, dots);
      float scores[4], sv[4], next = peak;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        bool live = dist >= c;
        int at = 4 * index + c;
        float sk = live ? __half2float(block.sk[at]) : 0.f;
        sv[c] = live ? __half2float(block.sv[at]) * flash::PSCALE : 0.f;
        float bias = live && dist - c < 1024 ? relative[dist - c] : 0.f;
        scores[c] = live ? fmaf(float(dots[c]) * qs, sk, bias * flash::LOG2E) : -INFINITY;
        next = fmaxf(next, scores[c]);
      }
      next = flash::dpp_max16(next);
      float corr = exp2f(peak - next);
      peak = next;
#pragma unroll
      for (int h = 0; h < 3; ++h) {
        float factor = __shfl(corr, 16 * h);
        acc[h][0] *= factor;
        acc[h][1] *= factor;
      }
      unsigned pairs[2];
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        float a = exp2f(scores[2 * p] - peak), b = exp2f(scores[2 * p + 1] - peak);
        mass[2 * p] = fmaf(mass[2 * p], corr, a);
        mass[2 * p + 1] = fmaf(mass[2 * p + 1], corr, b);
        pairs[p] = flash::as_u(flash::half2_t{
            (_Float16)(a * sv[2 * p]), (_Float16)(b * sv[2 * p + 1])});
      }
      auto values = decode_value_buffer(block);
#pragma unroll
      for (int p = 0; p < 32; ++p) {
        auto v = decode_value_pair(values, p * 256 + lane * 4);
#pragma unroll
        for (int h = 0; h < 3; ++h) {
          auto prob = flash::as_h2(__builtin_amdgcn_readlane(pairs[p % 2], h * 16 + p / 2));
          acc[h][0] = __builtin_amdgcn_fdot2(prob, flash::as_h2(v.x), acc[h][0], false);
          acc[h][1] = __builtin_amdgcn_fdot2(prob, flash::as_h2(v.y), acc[h][1], false);
        }
      }
    }
#pragma unroll
    for (int h = 0; h < 3; ++h) {
      sm.value[wave][h][2 * lane] = acc[h][0] / flash::PSCALE;
      sm.value[wave][h][2 * lane + 1] = acc[h][1] / flash::PSCALE;
    }
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
      for (int delta = 8; delta; delta /= 2)
        mass[c] += __shfl_down(mass[c], delta, 16);
    if (!index && query < 3) {
      sm.value[wave][query][D] = peak;
      sm.value[wave][query][D + 1] = (mass[0] + mass[2]) + (mass[1] + mass[3]);
    }
    __syncthreads();
    if (wave < 3)
      store_decode_split(sm, u, kv * 3 + wave, part, wave, lane);
    __syncthreads();
  }
}

// For splits of at most four 64-key blocks, a wave owns one query head
// and finishes the original four-way softmax reduction in registers.
struct BlockValue {
  float peak, mass, even, odd;
};

__device__ __forceinline__ BlockValue decode_key_block(
    const flash::CompactKV &kv, const int *q, float qs, const float *relative,
    int dist, int lane, float sink, bool with_sink, bool local) {
  bool valid = dist >= 0 && (!local || dist < 1024);
  int dot = 0;
#pragma unroll
  for (int g = 0; g < D / 16; ++g) {
    WeightWords words = ((const WeightWords *)q)[g];
#pragma unroll
    for (int w = 0; w < 4; ++w)
      dot = __builtin_amdgcn_sdot4(words[w], kv.k[4 * g + w][lane], dot, false);
  }
  float sk = valid ? __half2float(kv.sk[lane]) : 0.f;
  float sv = valid ? __half2float(kv.sv[lane]) * flash::PSCALE : 0.f;
  float bias = valid && dist < 1024 ? relative[dist] : 0.f;
  float score = valid ? fmaf(float(dot) * qs, sk, bias * flash::LOG2E) : -INFINITY;
  float start = with_sink ? sink : -1e30f;
  float peak = flash::dpp_max16(fmaxf(start, score));
  peak = fmaxf(peak, __shfl_xor(peak, 16));
  peak = fmaxf(peak, __shfl_xor(peak, 32));
  float prob = exp2f(score - peak);
  float mass = fmaf(float(with_sink && !lane), exp2f(start - peak), prob);
  float value = prob * sv;
  uint32_t pair = flash::as_u(flash::half2_t{
      (_Float16)value, (_Float16)__shfl_xor(value, 1)});
  float even = 0.f, odd = 0.f;
  const auto descriptor = decode_value_buffer(kv);
#pragma unroll
  for (int base = 0; base < 32; base += 8) {
    flash::u32x2 values[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
      values[j] = __builtin_bit_cast(flash::u32x2,
          load_decode_values(descriptor, lane * 4, (base + j) * D * 2, 58, 0));
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      auto pv = flash::as_h2(__builtin_amdgcn_readlane(pair, 2 * (base + j)));
      even = __builtin_amdgcn_fdot2(pv, flash::as_h2(values[j][0]), even, false);
      odd = __builtin_amdgcn_fdot2(pv, flash::as_h2(values[j][1]), odd, false);
    }
  }
  return {peak, sum(mass), even / flash::PSCALE, odd / flash::PSCALE};
}

template <bool Local>
__device__ __noinline__ void wave_decode_splits(const Inst &u, int pos) {
  constexpr int splits = Local ? 8 : 64, limit = Local ? 3 : 4;
  const int wave = blockIdx.x * 4 + threadIdx.x / 64, lane = threadIdx.x % 64;
  const int first = Local ? max(0, pos - 1023) / 64 : 0;
  const int tiles = pos / 64 + 1 - first;
  // If some original splits were empty, retain the sink-only first split
  // followed by the live splits in the same order as the final FP32 sum.
  const bool compact = !Local && tiles < splits;
  const int count = compact ? tiles + 1 : splits;
  for (int task = wave; task < 24 * count; task += gridDim.x * 4) {
    int group = task / 3, kvhead = group / count, part = group % count;
    int head = kvhead * 3 + task % 3;
    int begin = compact ? max(0, part - 1) : part * tiles / splits;
    int end = compact ? part : (part + 1) * tiles / splits;
    const int *q = (const int *)u.p[5] + head * (D / 4);
    float qs = ((const float *)u.p[6])[head] * (0.08838834765f * flash::LOG2E);
    float sink = ((const float *)u.p[4])[head] * flash::LOG2E;
    const float *relative = (const float *)u.p[3] + head * 1024;
    BlockValue values[limit];
    float peak = -1e30f;
#pragma unroll
    for (int w = 0; w < limit; ++w) {
      bool with_sink = !part && !w;
      BlockValue v = {with_sink ? sink : -1e30f, with_sink ? 1.f : 0.f, 0.f, 0.f};
      if (begin + w < end) {
        int t = first + begin + w;
        int physical = Local ? t % (u.n / 64) : t;
        const auto &block = ((const flash::CompactKV *)u.p[2])[physical * 8 + kvhead];
        v = decode_key_block(block, q, qs, relative, pos - t * 64 - lane,
                             lane, sink, with_sink, Local);
      }
      values[w] = v;
      peak = fmaxf(peak, v.peak);
    }
    float even = 0.f, odd = 0.f, mass = 0.f;
#pragma unroll
    for (int w = 0; w < limit; ++w) {
      float scale = exp2f(values[w].peak - peak);
      even = fmaf(values[w].even, scale, even);
      odd = fmaf(values[w].odd, scale, odd);
      mass = fmaf(values[w].mass, scale, mass);
    }
    float *dst = (float *)u.p[7] + (head * splits + part) * (D + 2);
    dst[2 * lane] = even;
    dst[2 * lane + 1] = odd;
    if (!lane) {
      dst[D] = peak / flash::LOG2E;
      dst[D + 1] = mass;
    }
  }
}

// Each wave owns a local head/split. Read eight independent KV records
// ahead of the online softmax, preserving the per-key FP32 recurrence.
template <bool Compact>
__device__ __noinline__ void local_decode(const Inst &u, int pos,
                                         int wave, int waves, int lane) {
  constexpr int parts = 8, ahead = 8;
  const int lo = max(0, pos - 1023), span = (pos + 1 - lo + parts - 1) / parts;
  for (int work = wave; work < 24 * parts; work += waves) {
    int h = work / parts, part = work % parts, kv = h / 3;
    int begin = lo + part * span, end = min(pos + 1, begin + span);
    const int8_t *q = (const int8_t *)u.p[5] + h * D;
    float qs = ((const float *)u.p[6])[h];
    float q0 = qs * q[lane], q1 = qs * q[lane + 64];
    float hi = part ? -1e30f : ((const float *)u.p[4])[h], den = part ? 0.f : 1.f;
    float v0 = 0.f, v1 = 0.f;
    for (int start = begin; start < end; start += ahead) {
      float dots[ahead], sk[ahead], sv[ahead], bias[ahead];
      int val0[ahead], val1[ahead];
      int first = start % u.n;
#pragma unroll
      for (int i = 0; i < ahead; ++i) {
        int s = min(i, end - start - 1), phys = first + s;
        if (phys >= u.n)
          phys -= u.n;
        int r = phys % 64;
        const auto &rec = ((const KV *)u.p[2])[phys * 8 + kv];
        const auto &block = ((const flash::CompactKV *)u.p[2])[(phys / 64) * 8 + kv];
        int k0 = Compact ? flash::key_byte(block, r, lane) : rec.k[lane];
        int k1 = Compact ? flash::key_byte(block, r, lane + 64) : rec.k[lane + 64];
        dots[i] = q0 * k0 + q1 * k1;
        sk[i] = __half2float(Compact ? block.sk[r] : rec.sk);
        sv[i] = __half2float(Compact ? block.sv[r] : rec.sv);
        bias[i] = ((const float *)u.p[3])[h * 1024 + pos - start - s];
        val0[i] = Compact ? block.v[r / 2][lane][r % 2] : rec.v[lane];
        val1[i] = Compact ? block.v[r / 2][lane + 64][r % 2] : rec.v[lane + 64];
      }
#pragma unroll
      for (int i = 0; i < ahead; ++i) {
        // Only the final broadcast crosses all 64 lanes. The FP32 sums
        // use the same 32,16,8,4,2,1 tree as the canonical attention.
        float v = dots[i] + __shfl_xor(dots[i], 32);
        v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v),
                                                         (16 << 10) | 31));
        v = sum_row16(v);
        float dot = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(v)));
        float score = dot * sk[i] * 0.08838834765f;
        // The unfused path rounds QK before its conditional bias add. Keep
        // that rounding even after the window mask becomes compile-time true.
        asm("" : "+v"(score));
        score += bias[i];
        if (start + i < end) {
          float mx = fmaxf(hi, score), old = expf(hi - mx), p = expf(score - mx);
          den = den * old + p;
          hi = mx;
          float pv = p * sv[i];
          v0 = v0 * old + pv * val0[i];
          v1 = v1 * old + pv * val1[i];
        }
      }
    }
    float *dst = (float *)u.p[7] + work * (D + 2);
    dst[lane] = v0;
    dst[lane + 64] = v1;
    if (!lane) {
      dst[D] = hi;
      dst[D + 1] = den;
    }
  }
}

// One wave owns the three query heads that read the same KV head.
// Preserve the original 16 independent softmax streams per head and their
// final reduction. Adjacent cache rows interleave their V bytes by channel.
template <bool Compact>
__device__ __noinline__ void decode_attention(
    const Inst &u, int tokens, const int64_t *positions, int wave, int waves,
    int lane) {
  const int group = lane / 4, col = (lane % 4) * 32;
  for (int work = wave; work < tokens * 8 * u.k; work += waves) {
    int kvhead = (work / u.k) % 8, t = work / (8 * u.k), part = work % u.k;
    int row = t * 24 + kvhead * 3, pos = positions[t];
    int span = (pos + u.k) / u.k, begin = part * span;
    int end = min(pos + 1, begin + span);
    int query[3][8];
    float qs[3], hi[3], den[3], acc[3][32] = {};
#pragma unroll
    for (int h = 0; h < 3; ++h) {
      int j = row + h;
      qs[h] = ((const float *)u.p[6])[j] * 0.08838834764831845f;
      hi[h] = !part && !group ? ((const float *)u.p[4])[j] : -1e30f;
      den[h] = !part && !group ? 1.f : 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        query[h][i] = ((const int *)u.p[5])[j * 32 + col / 4 + i];
    }
    for (int start = begin; start < end; start += 16) {
      int s = start + group, phys = min(s, end - 1), r = phys % 64;
      const auto &block = ((const flash::CompactKV *)u.p[2])[(phys / 64) * 8 + kvhead];
      const auto &rec = ((const KV *)u.p[2])[phys * 8 + kvhead];
      int dots[3] = {};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        int k = Compact ? block.k[col / 4 + i][r] : ((const int *)rec.k)[col / 4 + i];
#pragma unroll
        for (int h = 0; h < 3; ++h)
          dots[h] = dot4(query[h][i], k, dots[h]);
      }
#pragma unroll
      for (int h = 0; h < 3; ++h) {
        dots[h] += __shfl_xor(dots[h], 1);
        dots[h] += __shfl_xor(dots[h], 2);
      }
      if (s >= end)
        continue;
      float sk = __half2float(Compact ? block.sk[r] : rec.sk);
      float sv = __half2float(Compact ? block.sv[r] : rec.sv);
      float old[3], pv[3];
#pragma unroll
      for (int h = 0; h < 3; ++h) {
        float score = dots[h] * (qs[h] * sk);
        if (pos - s < 1024)
          score += ((const float *)u.p[3])[(row + h) * 1024 + pos - s];
        float mx = fmaxf(hi[h], score);
        old[h] = expf(hi[h] - mx);
        float p = expf(score - mx);
        hi[h] = mx;
        den[h] = den[h] * old[h] + p;
        pv[h] = p * sv;
      }
#pragma unroll
      for (int i = 0; i < 32; i += 8) {
        flash::u32x4 pairs;
        uint32_t canonical[2];
        if constexpr (Compact)
          pairs = *(const flash::u32x4 *)&block.v[r / 2][col + i][0];
        else
          __builtin_memcpy(canonical, rec.v + col + i, sizeof(canonical));
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int8_t v;
          if constexpr (Compact)
            v = (int8_t)(pairs[j / 2] >> ((r % 2) * 8 + (j % 2) * 16));
          else
            v = (int8_t)(canonical[j / 4] >> ((j % 4) * 8));
#pragma unroll
          for (int h = 0; h < 3; ++h)
            acc[h][i + j] = acc[h][i + j] * old[h] + pv[h] * v;
        }
      }
    }
#pragma unroll
    for (int h = 0; h < 3; ++h) {
      float mx = maximum(hi[h]), weight = expf(hi[h] - mx);
      float *dst = (float *)u.p[7] + ((row + h) * u.k + part) * 130;
      float z = den[h] * weight;
      for (int d = 32; d >= 4; d >>= 1)
        z += __shfl_down(z, d);
      if (!lane) {
        dst[128] = mx;
        dst[129] = z;
      }
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        float v = acc[h][i] * weight;
        for (int d = 32; d >= 4; d >>= 1)
          v += __shfl_down(v, d);
        if (!group)
          dst[col + i] = v;
      }
    }
  }
}

// One lane computes the maximum and rescaling factor for one KV split.
// Broadcast those factors while reducing each channel in the original order.
template <bool Limited = false>
__device__ __noinline__ void merge_global_attention(const Inst &u, int tokens,
                                             int wave, int waves, int lane, int active = 64) {
  constexpr int Parts = 64;
  for (int j = wave; j < tokens * 24; j += waves) {
    const float *part = (const float *)u.p[1] + j * Parts * (D + 2);
    int split = lane % Parts;
    float hi = (!Limited || split < active) ? part[split * (D + 2) + D] : -1e30f;
    float divisor = (!Limited || split < active) ? part[split * (D + 2) + D + 1] : 0.f;
    float weight = expf(hi - maximum(hi));
    float low = 0.f, high = 0.f, den = 0.f;
#pragma unroll 4
    for (int z = 0; z < (Limited ? active : Parts); ++z) {
      float w = __shfl(weight, z);
      const float *values = part + z * (D + 2) + lane;
      low = fmaf(values[0], w, low);
      high = fmaf(values[64], w, high);
      den = fmaf(__shfl(divisor, z), w, den);
    }
    float *dst = (float *)u.p[0] + j * D + lane;
    dst[0] = low / den;
    dst[64] = high / den;
  }
}

// A verifier wave owns a complete local query head. Its eight split
// metadata pairs are broadcast once, while both channel halves stay live.
__device__ __noinline__ void merge_local_verify_gates(const Inst &u, int tokens) {
  const int lane = threadIdx.x % 64, wave = blockIdx.x * 4 + threadIdx.x / 64;
  for (int head = wave; head < tokens * 24; head += gridDim.x * 4) {
    const float *partial = (const float *)u.p[1] + head * 8 * (D + 2);
    float peak = -1e30f, mass = 0.f;
    if (lane < 8) {
      float2 v = *(const float2 *)(partial + lane * (D + 2) + D);
      peak = fmaxf(peak, v.x);
      mass = v.y;
    }
    float mx = maximum(peak);
    float weight = lane < 8 ? expf(partial[lane * (D + 2) + D] - mx) : 0.f;
    float lo = 0.f, hi = 0.f, den = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const float *v = partial + s * (D + 2) + lane;
      float w = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(weight), s));
      float z = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(mass), s));
      lo = fmaf(v[0], w, lo);
      hi = fmaf(v[64], w, hi);
      den = fmaf(z, w, den);
    }
    int c = head * D + lane;
    const float *gate = (const float *)u.p[4] + c;
    lo = (lo / den) / (1.f + expf(-gate[0]));
    hi = (hi / den) / (1.f + expf(-gate[64]));
    ((float *)u.p[0])[c] = lo;
    ((float *)u.p[0])[c + 64] = hi;
    float maxabs = maximum(fmaxf(fabsf(lo), fabsf(hi)));
    if (!lane) ((float *)u.p[5])[head] = maxabs;
  }
}

// One wave folds the eight local split rows in their original order.
// Lanes 0 through 7 fetch the per-split metadata. Each lane keeps its
// eight channel contributions in registers through gating and peak output.
__device__ __noinline__ void merge_local_decode(const Inst &u) {
  const int task = blockIdx.x, lane = threadIdx.x;
  if (task >= 48 || lane >= 64)
    return;
  const int head = task / 2, channel = (task % 2) * 64 + lane;
  const float *partials = (const float *)u.p[1] + head * 8 * (D + 2);
  float values[8];
#pragma unroll
  for (int s = 0; s < 8; ++s)
    values[s] = partials[s * (D + 2) + channel];
  float peak = -1e30f, mass = 0.f;
  if (lane < 8) {
    const auto pair = *(const float2 *)&partials[lane * (D + 2) + D];
    peak = pair.x;
    mass = pair.y;
  }
  float weight = expf(peak - maximum(peak));
  float value = 0.f, denominator = 0.f;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    float w = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(weight), s));
    float z = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(mass), s));
    value = fmaf(values[s], w, value);
    denominator = fmaf(z, w, denominator);
  }
  int col = head * D + channel;
  float out = (value / denominator) / (1.f + expf(-((const float *)u.p[2])[col]));
  ((float *)u.p[0])[col] = out;
  float maxabs = maximum(fabsf(out));
  if (!lane)
    ((float *)u.p[3])[task] = maxabs;
}

// A workgroup owns 64 channels of one query head. Four waves fetch
// consecutive split rows together before the first wave folds the 64
// weights and values in the original FP32 merge order.
struct DecodeMergeTile {
  float values[64][64], weight[64], mass[64];
};
template <int Parts = 64, bool Gated = false>
__device__ __noinline__ void merge_decode_tiles(const Inst &u, DecodeMergeTile &sm,
                                                int used = Parts) {
  int task = blockIdx.x;
  if (task >= 48)
    return;
  int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
  int head = task / 2, channel = task % 2 * 64 + lane;
  const float *partials = (const float *)u.p[1] + head * Parts * (D + 2);
  if (!wave) {
    float peak = lane < used ? partials[lane * (D + 2) + D] : -1e30f;
    float weight = expf(peak - maximum(peak));
    if (lane < used) {
      sm.weight[lane] = weight;
      sm.mass[lane] = partials[lane * (D + 2) + D + 1];
    }
  }
#pragma unroll 4
  for (int split = wave; split < used; split += 4)
    sm.values[split][lane] = partials[split * (D + 2) + channel];
  __syncthreads();
  if (!wave) {
    float value = 0.f, den = 0.f;
#pragma unroll 8
    for (int split = 0; split < used; ++split) {
      value = fmaf(sm.values[split][lane], sm.weight[split], value);
      den = fmaf(sm.mass[split], sm.weight[split], den);
    }
    float out = value / den;
    int col = head * D + channel;
    if constexpr (Gated) {
      out /= 1.f + expf(-((const float *)u.p[2])[col]);
      float peak = maximum(fabsf(out));
      if (!lane)
        ((float *)u.p[3])[task] = peak;
    }
    ((float *)u.p[0])[col] = out;
  }
}
