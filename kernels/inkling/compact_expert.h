// Two K64 slots hold a complete g128 scale group while allowing the next
// half-group to arrive during arithmetic on the current half.
struct CompactExpertPanels {
  alignas(16) int a[2][16][64], b[2][16][128];
#if defined(INKLING_CODED_W13) && defined(INKLING_COMPACT_PREFILL)
  uint2 books[256];
#endif
};
union CompactGateTile {
  alignas(8) int partial[4][8][128];
  CompactExpertPanels panels;
  float activated[2][64][64];
  float projection[64][128];
  int words[32][64];
  int down_words[9][32][8];
};
static_assert(sizeof(CompactGateTile) == 32768);

template <int Slot, int Rows>
__device__ __forceinline__ void fetch_compact_input(BufferDescriptor ad, int group,
                                          CompactExpertPanels &sm) {
  if constexpr (Rows == 64) {
    fetch_half<64, Slot>(ad, (group * 33 + Slot * 16) * 64, &sm.a[Slot][0][0]);
  } else {
    // The input ABI uses a 64-row pitch. Copy only the live row class
    // and give those rows a compact pitch in this workgroup's LDS.
    const int tid = threadIdx.x, base = (group * 33 + Slot * 16) * 64;
    uint32_t base_lds = __builtin_amdgcn_readfirstlane(
        (uint32_t)(uintptr_t)&sm.a[Slot][0][0] + (tid / 64) * 256);
#pragma unroll
    for (int pass = 0; pass < Rows / 16; ++pass) {
      int idx = pass * 256 + tid;
      int global = base + (idx / Rows) * 64 + idx % Rows;
      raw_to_lds(ad, (LDSPointer)(uintptr_t)base_lds, 4,
                 (global - pass * 256) * 4, 0, pass * 1024, 0);
    }
  }
}

template <int Slot, int Rows>
__device__ __forceinline__ void fetch_k64(BufferDescriptor ad, BufferDescriptor bd,
                                          int group, CompactExpertPanels &sm) {
  fetch_compact_input<Slot, Rows>(ad, group, sm);
  fetch_half<128, Slot>(bd, (group * 32 + Slot * 16) * 128, &sm.b[Slot][0][0]);
}

template <int Rows, int Slot>
__device__ __forceinline__ void compact_dots(const CompactExpertPanels &sm,
                                             int mr, int nc,
                                             int (&acc)[Rows / 16][8]) {
  constexpr int rm = Rows / 16;
  auto input = [&](int p) {
    const int *src = (const int *)sm.a[Slot] + p * Rows + mr;
    if constexpr (rm == 4)
      return *(const WeightWords *)src;
    else {
      WeightWords v = {};
#pragma unroll
      for (int j = 0; j < rm; ++j)
        v[j] = src[j];
      return v;
    }
  };
  WeightWords a = input(0), b = *(const WeightWords *)&sm.b[Slot][0][nc],
              c = *(const WeightWords *)&sm.b[Slot][0][nc + 64];
#pragma unroll 4
  for (int p = 0; p < 16; ++p) {
    int next = min(p + 1, 15);
    WeightWords an = input(next),
                bn = *(const WeightWords *)&sm.b[Slot][next][nc],
                cn = *(const WeightWords *)&sm.b[Slot][next][nc + 64];
#pragma unroll
    for (int r = 0; r < rm; ++r)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        acc[r][j] = __builtin_amdgcn_sdot4(a[r], b[j], acc[r][j], false);
        acc[r][j + 4] =
            __builtin_amdgcn_sdot4(a[r], c[j], acc[r][j + 4], false);
      }
    __builtin_amdgcn_sched_barrier(0);
    a = an;
    b = bn;
    c = cn;
  }
}

template <int Rows>
__device__ __forceinline__ void
compact_product(const Inst &u, const int *av, size_t base, int groups, int mr,
                int nc, CompactExpertPanels &sm, float (&out)[Rows / 16][8]) {
  auto ad = weight_buffer(av, groups * 33 * 64 * 4);
  auto bd = weight_buffer((const int *)matrix_pointer<true>(u, 2) + base * 4096, groups * 16384);
  const half_t *scales = (const half_t *)matrix_pointer<true>(u, 3) + base * 128 + nc;
  fetch_k64<0, Rows>(ad, bd, 0, sm);
  wait_global_to_lds();
  for (int g = 0; g < groups; ++g) {
    int dots[Rows / 16][8] = {};
    fetch_k64<1, Rows>(ad, bd, g, sm);
    compact_dots<Rows, 0>(sm, mr, nc, dots);
    wait_global_to_lds();
    if (g + 1 < groups)
      fetch_k64<0, Rows>(ad, bd, g + 1, sm);
    compact_dots<Rows, 1>(sm, mr, nc, dots);
#pragma unroll
    for (int r = 0; r < Rows / 16; ++r) {
      float sa = ((const float *)av)[(g * 33 + 32) * 64 + mr + r];
#pragma unroll
      for (int j = 0; j < 8; ++j)
        out[r][j] = fmaf(
            dots[r][j], sa * __half2float(scales[g * 128 + j / 4 * 64 + j % 4]),
            out[r][j]);
    }
    wait_global_to_lds();
  }
}

// Channel-scaled projections use one input scale per token.
// Replicating that FP32 value keeps the g128 packing ABI shared with W2.
__device__ __noinline__ void quantize_channel_input(const Inst &u, int tokens,
                                                int wave, int waves, int lane, int first_row = 0) {
  for (int row = first_row + wave; row < tokens; row += waves) {
    constexpr int vectors = H / 4 / 64;
    float4 values[vectors];
    float peak = 0.f;
#pragma unroll
    for (int j = 0; j < vectors; ++j) {
      float4 v = ((const float4 *)u.p[1])[row * (H / 4) + j * 64 + lane];
      values[j] = v;
      peak = fmaxf(peak, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    peak = maximum(peak);
    float scale = peak > 0.f ? peak / 127.f : 1.f;
#ifdef INKLING_COMPACT_PREFILL
    double inverse = 1.0 / double(scale);
#endif
    if (lane < H / 128)
      ((float *)u.p[2])[row * (H / 128) + lane] = scale;
#pragma unroll
    for (int j = 0; j < vectors; ++j) {
      float4 v = values[j];
      uint32_t word;
#ifdef INKLING_COMPACT_PREFILL
      word = pack_i8(row_quotient(v.x, inverse), row_quotient(v.y, inverse),
                     row_quotient(v.z, inverse), row_quotient(v.w, inverse));
#else
      word = pack_i8(v.x / scale, v.y / scale, v.z / scale, v.w / scale);
#endif
      ((uint32_t *)u.p[0])[row * (H / 4) + j * 64 + lane] = word;
    }
  }
}

template <int Rows, bool Uniform>
__device__ __forceinline__ void scale_channel_product(const Inst &u, const int *av, size_t base,
    int mr, int nc, const int (&dots)[Rows / 16][8], float (&out)[Rows / 16][8]) {
  const half_t *scale = (const half_t *)matrix_pointer<Uniform>(u, 3) + base * 128 + nc;
#pragma unroll
  for (int r = 0; r < Rows / 16; ++r) {
    float activation = ((const float *)av)[32 * 64 + mr + r];
#pragma unroll
    for (int j = 0; j < 8; ++j)
      out[r][j] = float(dots[r][j]) *
                  (activation * __half2float(scale[j / 4 * 64 + j % 4]));
  }
}

// One scale per input row and per output channel permits a single int32
// accumulation over the complete K dimension of either expert matrix.
template <int Rows, bool Uniform = false>
__device__ __forceinline__ void
compact_channel_product(const Inst &u, const int *av, size_t base, int groups,
                        int mr, int nc, CompactExpertPanels &sm,
                        float (&out)[Rows / 16][8]) {
  int dots[Rows / 16][8] = {};
  auto ad = weight_buffer(av, groups * 33 * 64 * 4);
  auto bd = weight_buffer((const int *)matrix_pointer<Uniform>(u, 2) + base * 4096, groups * 16384);
  fetch_k64<0, Rows>(ad, bd, 0, sm);
  wait_global_to_lds();
  for (int g = 0; g < groups; ++g) {
    fetch_k64<1, Rows>(ad, bd, g, sm);
    compact_dots<Rows, 0>(sm, mr, nc, dots);
    wait_global_to_lds();
    if (g + 1 < groups)
      fetch_k64<0, Rows>(ad, bd, g + 1, sm);
    compact_dots<Rows, 1>(sm, mr, nc, dots);
    wait_global_to_lds();
  }
  scale_channel_product<Rows, Uniform>(u, av, base, mr, nc, dots, out);
}

#if defined(INKLING_CODED_W13) && defined(INKLING_COMPACT_PREFILL)
struct CodedDepthGroup {
  uint32_t tables;
  uint2 selectors[4];
};

__device__ __forceinline__ CodedDepthGroup load_coded_depth(const CodedGate &matrix, size_t group) {
  int col = threadIdx.x % 128, half = threadIdx.x / 128;
  CodedDepthGroup panel;
  panel.tables = matrix.ids[group * 256 + threadIdx.x];
#pragma unroll
  for (int part = 0; part < 4; ++part)
    panel.selectors[part] = matrix.selectors[(group * 8 + 4 * half + part) * 128 + col];
  return panel;
}

// Decode one K128 panel directly into this workgroup's dot-product layout.
// The two half-groups use the same four book indices for four K stripes.
__device__ __forceinline__ void expand_coded_depth(const CodedDepthGroup &panel,
                                                   CompactExpertPanels &sm) {
  int col = threadIdx.x % 128, first = (threadIdx.x / 128) * 4;
  uint2 book[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    book[j] = sm.books[(panel.tables >> (8 * j)) & 255];
#pragma unroll
  for (int part = 0; part < 4; ++part) {
    uint2 w = panel.selectors[part];
    int stripe = first + part;
    sm.b[0][stripe][col] = unpack_gate_word(w.x, book[0]);
    sm.b[0][stripe + 8][col] = unpack_gate_word(w.x >> 4, book[1]);
    sm.b[1][stripe][col] = unpack_gate_word(w.y, book[2]);
    sm.b[1][stripe + 8][col] = unpack_gate_word(w.y >> 4, book[3]);
  }
}

template <int Rows, int groups>
__device__ __forceinline__ void compact_coded_product(const Inst &u, const CodedGate &matrix,
    const int *av, size_t base, int mr, int nc, CompactExpertPanels &sm, float (&out)[Rows / 16][8]) {
  auto ad = weight_buffer(av, groups * 33 * 64 * 4);
  int dots[Rows / 16][8] = {};
  auto panel = load_coded_depth(matrix, base);
#pragma unroll 1
  for (int g = 0; g < groups; ++g) {
    fetch_compact_input<0, Rows>(ad, g, sm);
    fetch_compact_input<1, Rows>(ad, g, sm);
    expand_coded_depth(panel, sm);
    wait_global_to_lds();
    if (g + 1 < groups)
      panel = load_coded_depth(matrix, base + g + 1);
    compact_dots<Rows, 0>(sm, mr, nc, dots);
    compact_dots<Rows, 1>(sm, mr, nc, dots);
    __syncthreads();
  }
  scale_channel_product<Rows, true>(u, av, base, mr, nc, dots, out);
}
#endif

// The N128 output tile is exactly one query head. Preserve ClipQuery's
// 64-lane normalization tree while four adjacent columns live in each lane.
template <int Rows>
__device__ __noinline__ void project_query_rows(const Inst &u, const Inst &clip,
    int row0, int live, int head, const int *av, const int64_t *positions,
    CompactExpertPanels &sm) {
  const int tid = threadIdx.x, mr = tid / 16 * (Rows / 16), nc = tid % 16 * 4;
  float out[Rows / 16][8];
  compact_channel_product<Rows, true>(u, av, head * (H / 128), H / 128, mr, nc, sm, out);
  const float *weights = (const float *)clip.p[3] + head * D;
  using Four = float __attribute__((ext_vector_type(4)));
  Four w0 = *(const Four *)(weights + nc), w1 = *(const Four *)(weights + 64 + nc);
#pragma unroll
  for (int k = 0; k < Rows / 16; ++k) {
    if (mr + k >= live)
      continue;
    int row = row0 + mr + k;
    float ss[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      float a = out[k][c] * w0[c], b = out[k][4 + c] * w1[c];
      ss[c] = sum_row16(fmaf(b, b, a * a));
    }
    float squared = __shfl((ss[0] + ss[2]) + (ss[1] + ss[3]), 0, 16);
    float factor = fminf(1.f, 22.627416998f / (sqrtf(squared) + 1e-6f));
    if (clip.mode)
      factor *= 1.f + .1f * logf(fmaxf(1.f, (positions[row] + 1) / 8192.f));
    float peak = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      out[k][c] = (out[k][c] * factor) * w0[c];
      out[k][4 + c] = (out[k][4 + c] * factor) * w1[c];
      peak = fmaxf(peak, fmaxf(fabsf(out[k][c]), fabsf(out[k][4 + c])));
    }
#pragma unroll
    for (int d = 8; d; d >>= 1)
      peak = fmaxf(peak, __shfl_xor(peak, d, 16));
    float scale = peak > 0.f ? peak / 127.f : 1.f;
    int index = row * 24 + head;
    if (!nc)
      ((float *)clip.p[2])[index] = scale;
    int *bytes = (int *)clip.p[0] + index * (D / 4) + nc / 4;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const float *v = out[k] + 4 * half;
      bytes[16 * half] = pack_i8(v[0] / scale, v[1] / scale, v[2] / scale, v[3] / scale);
    }
  }
}

__device__ __noinline__ void project_queries(const Inst &u, const Inst &clip,
    int tokens, const int64_t *positions, CompactExpertPanels &sm, int first_row = 0) {
  constexpr int heads = 24, groups = H / 128;
  if (first_row) {
    // A sampled tail starts on a 16-row boundary within an M64 panel.
    // Both views retain the original 64-row pitch between depth words.
    for (int job = blockIdx.x; job < (tokens - first_row + 15) / 16 * heads; job += gridDim.x) {
      int row = first_row + job / heads * 16, head = job % heads;
      const int *av = (const int *)matrix_pointer<true>(u, 9) +
                      size_t(row / 64) * groups * 33 * 64 + row % 64;
      project_query_rows<16>(u, clip, row, min(16, tokens - row), head, av, positions, sm);
    }
    return;
  }
  for (int job = blockIdx.x; job < ((tokens + 63) / 64) * heads; job += gridDim.x) {
    int tile = job / heads, head = job % heads, first = tile * 64, live = tokens - first;
    const int *av = (const int *)matrix_pointer<true>(u, 9) + (size_t)tile * groups * 33 * 64;
    if (live <= 16)
      project_query_rows<16>(u, clip, first, live, head, av, positions, sm);
    else if (live <= 32)
      project_query_rows<32>(u, clip, first, live, head, av, positions, sm);
    else if (live <= 48)
      project_query_rows<48>(u, clip, first, live, head, av, positions, sm);
    else
      project_query_rows<64>(u, clip, first, live, head, av, positions, sm);
  }
}

template <int Rows, bool Channel, bool Raw, bool Coded>
__device__ __forceinline__ void
compact_gate_rows(const Inst &u, const Inst &quant, const int *av, size_t first,
                  int groups, int task, int column, const int *routes, int row0,
                  CompactGateTile &sm, const void *matrix) {
  const int tid = threadIdx.x, mr = tid / 16 * (Rows / 16), nc = tid % 16 * 4;
  float weight[Rows / 16], first_values[Rows / 16][4];
#pragma unroll
  for (int i = 0; i < Rows / 16; ++i) {
    int r = row0 + mr + i;
    weight[i] = ((const float *)quant.p[6])[r < routes[0] ? routes[r + 1] : 0];
  }
#pragma unroll 1
  for (int half = 0; half < (Raw ? 1 : 2); ++half) {
    float out[Rows / 16][8] = {};
#if defined(INKLING_CODED_W13) && defined(INKLING_COMPACT_PREFILL)
    if (Coded && matrix)
      compact_coded_product<Rows, H / 128>(u, *(const CodedGate *)matrix, av, first, mr, nc, sm.panels, out);
    else
#endif
    if constexpr (Channel)
      compact_channel_product<Rows>(u, av, first + half * groups, groups, mr,
                                    nc, sm.panels, out);
    else
      compact_product<Rows>(u, av, first + half * groups, groups, mr, nc,
                            sm.panels, out);
    if constexpr (Raw) {
      // Lane pairs of gate/up channels produce two adjacent FP16 activations.
      // Store by original routed slot to avoid padding the intermediate.
#pragma unroll
      for (int i = 0; i < Rows / 16; ++i) {
        int row = row0 + mr + i;
        if (row >= routes[0])
          continue;
        auto *dst = (half2 *)quant.p[8] +
                    (size_t)routes[1 + row] * (quant.k / 2) +
                    column / 2 + nc / 4;
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
          float a = expert_activation(out[i][pair * 4], out[i][pair * 4 + 1],
                                      weight[i]);
          float b = expert_activation(out[i][pair * 4 + 2],
                                      out[i][pair * 4 + 3], weight[i]);
          dst[pair * 16] = __floats2half2_rn(a, b);
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < Rows / 16; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float value =
              expert_activation(out[i][2 * j], out[i][2 * j + 1], weight[i]);
          int col = j / 2 * 32 + nc / 2 + j % 2;
          if (!half)
            first_values[i][j] = value;
          else {
            sm.activated[0][mr + i][col] = first_values[i][j];
            sm.activated[1][mr + i][col] = value;
          }
        }
    }
  }
  if constexpr (Raw)
    return;
  __syncthreads();
  int *dst = (int *)quant.p[3] + (size_t)task * 33 * 64;
  unsigned packs[Rows / 8];
  int lane = tid % 32;
#pragma unroll
  for (int r = 0; r < Rows / 8; ++r) {
    int row = tid / 32 + 8 * r;
    float4 v = *(const float4 *)&sm.activated[lane / 16][row][4 * (lane % 16)];
    float mx =
        fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int d = 16; d; d >>= 1)
      mx = fmaxf(mx, __shfl_xor(mx, d, 32));
    float scale = mx > 0.f ? mx / 127.f : 1.f;
    if (!lane)
      ((float *)dst)[32 * 64 + row] = scale;
    const float val[4] = {v.x, v.y, v.z, v.w};
    unsigned word = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      word |= (unsigned)(uint8_t)quantize_i8(val[j] / scale) << (8 * j);
    packs[r] = word;
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < Rows / 8; ++r)
    sm.words[lane][tid / 32 + 8 * r] = packs[r];
  __syncthreads();
  for (int i = tid; i < Rows * 32; i += 256)
    dst[i / Rows * 64 + i % Rows] = sm.words[i / Rows][i % Rows];
  __syncthreads();
}

// For up to eight routed rows, partition K over the four waves. A wave
// reads two neighboring gate/up channels per lane and broadcasts the same
// input row. All intermediate sums stay in int32 until the four-way merge.
template <int Rows>
__device__ __noinline__ void gate_few_rows(const Inst &u, const Inst &quant,
    const int *av, size_t base, int groups, int column, const int *routes,
    int row0, int live, int (&partial)[4][8][128]) {
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
  const int lane = threadIdx.x % 64;
  auto descriptor = weight_buffer((const int *)u.p[2] + base * 4096, groups * 16384);
  int acc[Rows][2] = {};
  for (int g = 0; g < groups; ++g) {
#pragma unroll
    for (int strip = 0; strip < 2; ++strip) {
      WeightPair b[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        int word = g * 32 + wave + 4 * (4 * strip + k);
        b[k] = raw_load2(descriptor, (word * 128 + lane * 2) * 4, 0, 0);
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int *input = av + (g * 33 + wave + 4 * (4 * strip + k)) * 64;
#pragma unroll
        for (int r = 0; r < Rows; r += 4) {
          WeightWords a = *(const WeightWords *)(input + r);
#pragma unroll
          for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int c = 0; c < 2; ++c)
              acc[r + j][c] = __builtin_amdgcn_sdot4(a[j], b[k][c], acc[r + j][c], false);
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < Rows; ++r)
    *(WeightPair *)&partial[wave][r][lane * 2] = {acc[r][0],acc[r][1]};
  __syncthreads();
  const half2 sw = ((const half2 *)u.p[3])[base * 64 + lane];
  const float2 scales = __half22float2(sw);
#pragma unroll
  for (int r = wave; r < Rows; r += 4) {
    if (r >= live)
      break;
    WeightPair dot = {};
#pragma unroll
    for (int z = 0; z < 4; ++z)
      dot += *(const WeightPair *)&partial[z][r][2 * lane];
    float sa = ((const float *)av)[32 * 64 + r];
    int slot = routes[1 + row0 + r];
    float a = float(dot[0]) * (sa * scales.x);
    float b = float(dot[1]) * (sa * scales.y);
    float rw = ((const float *)quant.p[6])[slot];
    ((half_t *)quant.p[8])[(size_t)slot * quant.k + column + lane] =
        __float2half_rn(expert_activation(a, b, rw));
  }
  __syncthreads();
}

// Up to four routed rows share a weight panel. Each half-wave reads
// four neighboring channels for one of the eight K stripes. The original
// W13 input and the compact W2 rows are contiguous in K.
template <int Rows, bool Gate>
__device__ __noinline__ void direct_expert_rows(const Inst &u, const Inst *quant,
    const int *packed, size_t panel, int channel, int row0, const int *routes,
    int pitch, CompactExpertPanels &sm) {
  constexpr int groups = Gate ? H / 128 : 9, words = groups * 32;
  int tid = threadIdx.x, sub = tid / 32, col = tid % 32 * 4;
  // Four full W13 rows occupy 2304 words. The weight-panel side
  // has 4096 words and the four reduced dot arrays use the other 2048.
  static_assert(Rows <= 4);
  int *input = &sm.b[0][0][0];
  int *partial = &sm.a[0][0][0];
  int slot[Rows];
  float activation_scale[Rows];
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    slot[r] = routes[1 + row0 + r];
    const int *src;
    if constexpr (Gate) {
      int token = slot[r] / 8;
      src = (const int *)u.p[1] + size_t(token) * words;
      activation_scale[r] = ((const float *)u.p[4])[token * groups];
    } else {
      src = packed + r * words;
      activation_scale[r] = ((const float *)packed)[4 * words + r];
    }
    for (int i = tid; i < words; i += 256)
      input[r * words + i] = src[i];
  }
  __syncthreads();
  auto weights = weight_buffer((const int *)u.p[2] + panel * 4096, groups * 16384);
  WeightWords total[Rows] = {};
#pragma unroll 1
  for (int g = 0; g < groups; ++g) {
    WeightWords w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      w[j] = raw_load4(weights, (sub * 128 + col) * 4, (g * 32 + j * 8) * 512, 0);
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int a = input[r * words + g * 32 + j * 8 + sub];
#pragma unroll
        for (int c = 0; c < 4; ++c)
          total[r][c] = __builtin_amdgcn_sdot4(a, w[j][c], total[r][c], false);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    WeightWords sum;
#pragma unroll
    for (int c = 0; c < 4; ++c)
      sum[c] = total[r][c] + __shfl_down(total[r][c], 32);
    if (!(sub & 1))
      *(WeightWords *)(partial + r * 512 + (tid / 64) * 128 + col) = sum;
  }
  __syncthreads();
  int c = tid % 128;
#pragma unroll
  for (int pass = 0; pass < (Rows + 1) / 2; ++pass) {
    int r = pass * 2 + tid / 128;
    if (r >= Rows) continue;
    const int *src = partial + r * 512 + c;
    int dot = (src[0] + src[128]) + (src[256] + src[384]);
    float sw = __half2float(((const half_t *)u.p[3])[panel * 128 + c]);
    float value = float(dot) * (activation_scale[r] * sw);
    if constexpr (Gate) {
      float up = __shfl_xor(value, 1);
      if (!(c & 1)) {
        float w = ((const float *)quant->p[6])[slot[r]];
        ((half_t *)quant->p[8])[size_t(slot[r]) * quant->k + channel * 64 + c / 2] =
            __float2half_rn(expert_activation(value, up, w));
      }
    } else {
      ((float *)u.p[0])[size_t(slot[r]) * pitch + channel * 128 + c] = value;
    }
  }
  __syncthreads();
}


template <bool Channel = false, bool Raw = false, bool Coded = false>
__device__ __noinline__ void compact_gate(const Inst &u, const Inst &quant,
                                          int tokens, CompactGateTile &sm, const void *matrix = nullptr) {
#if defined(INKLING_CODED_W13) && defined(INKLING_COMPACT_PREFILL)
  if constexpr (Coded) {
    sm.panels.books[threadIdx.x] = ((const CodedGate *)matrix)->books[threadIdx.x];
    __syncthreads();
  }
#endif
  const int gs = u.k / 128, ng = u.n / (Raw ? 128 : 256), *list = (const int *)u.p[6];
  bool reverse = false;
  int jobs = list[0] * ng;
  for (int index = blockIdx.x; index < jobs; index += gridDim.x, reverse = !reverse) {
    int task = expert_panel_job(index, jobs, reverse);
    int tile = task / ng, item = list[1 + tile], row0 = (item & 65535) * 64,
        e = item >> 16;
    const int *routes = expert_routes((const int *)u.p[8], tokens, e);
    const int *av = (const int *)u.p[9] + (size_t)tile * gs * 33 * 64;
    // The channel-scaled W2 consumes the raw FP16 output in a later phase.
    // Each W13 panel can write its 64 activated columns independently.
    int panel = task % ng, column = panel * (Raw ? 64 : 128);
    size_t first = ((size_t)e * ng + panel) * (Raw ? 1 : 2) * gs;
    int count = routes[0], n = count - row0;
    const void *direct = Coded && count <= coded_prefill_direct_rows ? matrix : nullptr;
    if constexpr (Channel && Raw) {
      if (quant.p[9] && n <= 4 && !direct) {
        if (n == 1)
          direct_expert_rows<1, true>(u, &quant, nullptr, first, panel, row0, routes, 0, sm.panels);
        else if (n == 2)
          direct_expert_rows<2, true>(u, &quant, nullptr, first, panel, row0, routes, 0, sm.panels);
        else if (n == 3)
          direct_expert_rows<3, true>(u, &quant, nullptr, first, panel, row0, routes, 0, sm.panels);
        else
          direct_expert_rows<4, true>(u, &quant, nullptr, first, panel, row0, routes, 0, sm.panels);
        continue;
      }
      if (n <= 8 && !direct) {
        if (n <= 4)
          gate_few_rows<4>(u, quant, av, first, gs, column, routes, row0, n, sm.partial);
        else
          gate_few_rows<8>(u, quant, av, first, gs, column, routes, row0, n, sm.partial);
        continue;
      }
    }
    if (n <= 16)
      compact_gate_rows<16, Channel, Raw, Coded>(u, quant, av, first, gs, task, column, routes,
                                     row0, sm, direct);
    else if (n <= 32)
      compact_gate_rows<32, Channel, Raw, Coded>(u, quant, av, first, gs, task, column, routes,
                                     row0, sm, direct);
    else if (n <= 48)
      compact_gate_rows<48, Channel, Raw, Coded>(u, quant, av, first, gs, task, column, routes,
                                     row0, sm, direct);
    else
      compact_gate_rows<64, Channel, Raw, Coded>(u, quant, av, first, gs, task, column, routes,
                                     row0, sm, direct);
  }
}

// A half-wave consumes one complete SwiGLU row. Write its maximum once
// and transpose eight rows together for the W2 global-to-LDS loads.
__device__ __noinline__ void pack_down_channel(const Inst &q, int tokens,
                                              CompactGateTile &sm) {
  constexpr int groups = 9, width = groups * 128;
  int lane = threadIdx.x % 32, local_row = threadIdx.x / 32;
  const int *tiles = (const int *)q.p[4];
  for (int task = blockIdx.x; task < tiles[0] * 8; task += gridDim.x) {
    int tile = task / 8, item = tiles[1 + tile];
    const int *routes = expert_routes((const int *)q.p[5], tokens, item >> 16);
    int base_row = task % 8 * 8, first = (item & 65535) * 64 + base_row;
    if (first >= routes[0])
      continue;
    int row = first + local_row;
    // Inactive lanes duplicate a real slot so every wave stays converged.
    int slot = routes[1 + min(row, routes[0] - 1)];
    // The transpose exchanges 32 four-value words across eight rows. XOR
    // the low row bits with the word quartet so both access directions
    // use all 32 LDS banks in each half-wave.
    using HalfPair = _Float16 __attribute__((ext_vector_type(2)));
    const uint2 *src = (const uint2 *)q.p[8] + (size_t)slot * (width / 4);
    uint2 groups_in[groups];
    HalfPair peaks = {};
#pragma unroll
    for (int g = 0; g < groups; ++g) {
      uint2 packed = src[g * 32 + lane];
      groups_in[g] = packed;
      HalfPair a = __builtin_bit_cast(HalfPair, packed.x & 0x7fff7fffU);
      HalfPair b = __builtin_bit_cast(HalfPair, packed.y & 0x7fff7fffU);
      peaks = __builtin_elementwise_max(peaks, __builtin_elementwise_max(a, b));
    }
    float peak = fmaxf(float(peaks[0]), float(peaks[1]));
#pragma unroll
    for (int d = 16; d; d >>= 1)
      peak = fmaxf(peak, __shfl_xor(peak, d, 32));
    int *dst = (int *)q.p[3] + (size_t)tile * groups * 33 * 64 + base_row;
    float scale = peak > 0.f ? peak / 127.f : 1.f;
    float inv = 1.f / scale;
    int live = routes[0] - (item & 65535) * 64;
    if (q.p[9] && live <= 4) {
      if (local_row < live) {
        if (!lane)
          ((float *)dst)[4 * (width / 4) + local_row] = scale;
#pragma unroll
        for (int g = 0; g < groups; ++g) {
          HalfPair lo = __builtin_bit_cast(HalfPair, groups_in[g].x);
          HalfPair hi = __builtin_bit_cast(HalfPair, groups_in[g].y);
          dst[local_row * (width / 4) + g * 32 + lane] = pack_i8(
              float(lo[0]) * inv, float(lo[1]) * inv, float(hi[0]) * inv, float(hi[1]) * inv);
        }
      }
      continue;
    }
    if (lane == 0)
      ((float *)dst)[32 * 64 + local_row] = scale;
#pragma unroll
    for (int g = 0; g < groups; ++g) {
      HalfPair lo = __builtin_bit_cast(HalfPair, groups_in[g].x);
      HalfPair hi = __builtin_bit_cast(HalfPair, groups_in[g].y);
      sm.down_words[g][lane][local_row ^ (lane / 4)] = pack_i8(float(lo[0]) * inv, float(lo[1]) * inv,
                                                  float(hi[0]) * inv, float(hi[1]) * inv);
    }
    __syncthreads();
#pragma unroll
    for (int g = 0; g < groups; ++g)
      dst[(g * 33 + threadIdx.x / 8) * 64 + threadIdx.x % 8] =
          sm.down_words[g][threadIdx.x / 8][(threadIdx.x % 8) ^ (threadIdx.x / 32)];
    __syncthreads();
  }
}

template <int Rows, bool Channel, bool Coded>
__device__ __forceinline__ void
compact_output(const Inst &u, const int *av, size_t base, int ch, int row0,
               int live, const int *routes, int groups, CompactExpertPanels &sm, int pitch, const void *matrix) {
  const int mr = threadIdx.x / 16 * (Rows / 16), nc = threadIdx.x % 16 * 4;
  float out[Rows / 16][8] = {};
#if defined(INKLING_CODED_W13) && defined(INKLING_COMPACT_PREFILL)
  if (Coded && matrix)
    compact_coded_product<Rows, 9>(u, *(const CodedGate *)matrix, av, base, mr, nc, sm, out);
  else
#endif
  if constexpr (Channel)
    compact_channel_product<Rows, true>(u, av, base, groups, mr, nc, sm, out);
  else
    compact_product<Rows>(u, av, base, groups, mr, nc, sm, out);
#pragma unroll
  for (int r = 0; r < Rows / 16; ++r) {
    if (mr + r >= live)
      continue;
    int slot = routes ? routes[1 + row0 + mr + r] : row0 + mr + r;
    float *dst = (float *)u.p[0] + (size_t)slot * pitch + ch * 128 + nc;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      dst[j / 4 * 64 + j % 4] = out[r][j];
  }
}
template <bool Channel = false, bool Coded = false>
__device__ __noinline__ void compact_gemm(const Inst &u, int tokens,
                                          CompactExpertPanels &sm, int first_row = 0, int first_panel = 0, int panel_count = 0, const void *matrix = nullptr, bool direct_rows = false) {
#if defined(INKLING_CODED_W13) && defined(INKLING_COMPACT_PREFILL)
  if constexpr (Coded) {
    sm.books[threadIdx.x] = ((const CodedGate *)matrix)->books[threadIdx.x];
    __syncthreads();
  }
#endif
  const int nt = __builtin_amdgcn_readfirstlane(u.n) / 128;
  const int gs = __builtin_amdgcn_readfirstlane(u.k) / 128;
  if constexpr (Channel && !Coded) {
    if (first_row && u.mode == 1 && (first_row % 64 || tokens - first_row < 64)) {
      for (int job = blockIdx.x; job < (tokens - first_row + 15) / 16 * nt; job += gridDim.x) {
        int row = first_row + job / nt * 16, panel = job % nt;
        const int *av = (const int *)matrix_pointer<true>(u, 9) +
                        size_t(row / 64) * gs * 33 * 64 + row % 64;
        compact_output<16, true, false>(u, av, size_t(panel) * gs, panel, row,
            min(16, tokens - row), nullptr, gs, sm, u.n, nullptr);
      }
      return;
    }
  }
  const int *list = (const int *)matrix_pointer<true>(u, 6);
  const bool routed = __builtin_amdgcn_readfirstlane(u.mode) >= 2;
  int blocks = routed ? __builtin_amdgcn_readfirstlane(list[0]) : (tokens + 63) / 64;
  int panels = panel_count ? panel_count : nt;
  bool reverse = false;
  for (int index = (first_row / 64) * panels + blockIdx.x; index < blocks * panels;
       index += gridDim.x, reverse = !reverse) {
    int task = routed ? expert_panel_job(index, blocks * panels, reverse) : index;
    int tile = task / panels, ch = task % panels, item = routed ? __builtin_amdgcn_readfirstlane(list[1 + tile]) : tile;
    int expert = item >> 16, row0 = (item & 65535) * 64;
    const int *routes =
        routed ? expert_routes((const int *)matrix_pointer<true>(u, 8), tokens, expert) : nullptr;
    int count = routed ? __builtin_amdgcn_readfirstlane(routes[0]) : tokens;
    int live = count - row0;
    const void *direct = Coded && count <= coded_prefill_direct_rows ? matrix : nullptr;
    size_t base = ((size_t)expert * nt + first_panel + ch) * gs;
    const int *av = (const int *)matrix_pointer<true>(u, 9) + (size_t)tile * gs * 33 * 64;
    if constexpr (Channel && !Coded) {
      if (direct_rows && live <= 4) {
        int pitch = panel_count ? panels * 128 : u.n;
        if (live == 1)
          direct_expert_rows<1, false>(u, nullptr, av, base, ch, row0, routes, pitch, sm);
        else if (live == 2)
          direct_expert_rows<2, false>(u, nullptr, av, base, ch, row0, routes, pitch, sm);
        else if (live == 3)
          direct_expert_rows<3, false>(u, nullptr, av, base, ch, row0, routes, pitch, sm);
        else
          direct_expert_rows<4, false>(u, nullptr, av, base, ch, row0, routes, pitch, sm);
        continue;
      }
    }
    if (live <= 16)
      compact_output<16, Channel, Coded>(u, av, base, ch, row0, live, routes, gs, sm, panel_count ? panels * 128 : u.n, direct);
    else if (live <= 32)
      compact_output<32, Channel, Coded>(u, av, base, ch, row0, live, routes, gs, sm, panel_count ? panels * 128 : u.n, direct);
    else if (live <= 48)
      compact_output<48, Channel, Coded>(u, av, base, ch, row0, live, routes, gs, sm, panel_count ? panels * 128 : u.n, direct);
    else
      compact_output<64, Channel, Coded>(u, av, base, ch, row0, live, routes, gs, sm, panel_count ? panels * 128 : u.n, direct);
  }
}

// Count and rank the 256 routed slots of a 32-token stripe. Bit masks keep
// slots in token/route order even when several lanes select the same expert.
__device__ __noinline__ void route_stripes(const int *ids, int rows, int *rank,
                                           int *counts, unsigned (&mask)[8][128]) {
  int tid = threadIdx.x, stripe_count = (rows + 31) / 32;
  for (int stripe = blockIdx.x; stripe < stripe_count; stripe += gridDim.x) {
#pragma unroll
    for (int i = tid; i < 8 * 128; i += 256)
      mask[i / 128][i % 128] = 0;
    __syncthreads();
    int slot = stripe * 256 + tid, expert = slot < rows * 8 ? ids[slot] : 0;
    unsigned bit = 1u << (tid % 32);
    if (slot < rows * 8)
      atomicOr(&mask[tid / 32][expert], bit);
    __syncthreads();
    if (slot < rows * 8) {
      int before = __popcll(mask[tid / 32][expert] & (bit - 1));
      for (int w = 0; w < tid / 32; ++w)
        before += __popcll(mask[w][expert]);
      rank[slot] = before;
    }
    if (tid < 128) {
      int total = 0;
#pragma unroll
      for (int w = 0; w < 8; ++w)
        total += __popcll(mask[w][tid]);
      counts[stripe * 128 + tid] = total;
    }
    __syncthreads();
  }
}

// Prefix four experts together. Each lane owns a stripe of 32 tokens
// and reads one contiguous vector. A workgroup covers 8192 tokens at a time.
__device__ __noinline__ void route_prefix(int rows, int *counts, int *table,
    int *tiles, unsigned (&scratch)[8][128], bool packed) {
  const int tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
  const int stripes = (rows + 31) / 32;
  auto *wave_totals = (WeightWords *)scratch;
  for (int panel = blockIdx.x; panel < 128 / 4; panel += gridDim.x) {
    auto *src = (WeightWords *)counts + panel;
    WeightWords carry = {};
    for (int first = 0; first < stripes; first += 256) {
      int stripe = first + tid;
      WeightWords value = stripe < stripes ? src[stripe * 32] : WeightWords{};
      WeightWords acc = value;
#pragma unroll
      for (int d = 1; d < 64; d *= 2) {
        WeightWords prior;
#pragma unroll
        for (int c = 0; c < 4; ++c)
          prior[c] = __shfl_up(acc[c], d);
        if (lane >= d)
          acc += prior;
      }
      if (lane == 63)
        wave_totals[wave] = acc;
      __syncthreads();
      WeightWords prefix = carry;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        WeightWords v = wave_totals[w];
        if (w < wave)
          prefix += v;
        carry += v;
      }
      if (stripe < stripes)
        src[stripe * 32] = prefix + acc - value;
      __syncthreads();
    }
    if (tid < 4) {
      int e = 4 * panel + tid;
      table[packed ? 128 + e : e * (rows + 1)] = carry[tid];
      if (tiles)
        tiles[e] = carry[tid];
    }
  }
}

// Largest row classes run first. Full tiles of an expert stay adjacent.
// Each of the two experts owned by a lane has at most one smaller tail.
__device__ __noinline__ void cost_ordered_tiles(const int *rows, int pitch,
                                                int *tiles, int lane) {
  int e = lane * 2;
  int count[2] = {rows[e * pitch], rows[(e + 1) * pitch]};
  int heavy[2], bucket[2];
  // Each byte counts at most 128 tails, one per expert.
  uint64_t tally = 0;
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    int n = count[side], tail = n % 64;
    // A tail with 49 to 63 rows uses the same M64 product as a full tile.
    heavy[side] = (n + 15) / 64;
    int bin = tail > 32 ? 0 : tail > 16 ? 1 : tail > 8 ? 2 : tail > 4 ? 3 : 4;
    bucket[side] = tail && tail <= 48 ? bin : -1;
    if (bucket[side] >= 0)
      tally += uint64_t(1) << (8 * bin);
  }
  int full = heavy[0] + heavy[1], end = full;
  uint64_t ranks = tally;
#pragma unroll
  for (int d = 1; d < 64; d *= 2) {
    int prev = __shfl_up(end, d);
    auto bins = __shfl_up(ranks, d);
    if (lane >= d) {
      end += prev;
      ranks += bins;
    }
  }
  int total = __shfl(end, 63);
  uint64_t all = __shfl(ranks, 63);
  int starts[5];
#pragma unroll
  for (int c = 0; c < 5; ++c) {
    starts[c] = total;
    total += int((all >> (8 * c)) & 255);
  }
  int write = end - full;
  ranks -= tally;
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    int id = (e + side) << 16;
    for (int j = 0; j < heavy[side]; ++j)
      tiles[1 + write++] = id | j;
    int c = bucket[side];
    if (c >= 0) {
      int shift = 8 * c;
      tiles[1 + starts[c] + int((ranks >> shift) & 255)] = id | heavy[side];
      ranks += uint64_t(1) << shift;
    }
  }
  if (lane == 63)
    tiles[0] = total;
}

__device__ __forceinline__ void write_expert_tiles(const int *counts, int pitch,
    int stride, int *tiles, int lane) {
  int e = lane * 2;
  bool packed = pitch > compact_prefill_min_rows && counts[0] < 0;
  int left = packed ? counts[128 + e] : counts[e * pitch];
  int right = packed ? counts[129 + e] : counts[(e + 1) * pitch];
  if (pitch != 1) {
    left = (left + stride - 1) / stride;
    right = (right + stride - 1) / stride;
  }
  int end = left + right;
#pragma unroll
  for (int d = 1; d < 64; d *= 2) {
    int prev = __shfl_up(end, d);
    if (lane >= d)
      end += prev;
  }
  int begin = end - left - right;
  for (int j = 0; j < left; ++j)
    tiles[1 + begin + j] = (e << 16) | j;
  for (int j = 0; j < right; ++j)
    tiles[1 + end - right + j] = ((e + 1) << 16) | j;
  if (lane == 63)
    tiles[0] = end;
}

// The 128 counts are visible after the existing stripe-prefix rendezvous.
// Each CTA calculates the same offsets before scattering its own slots.
// The first CTA also publishes the directory for subsequent projections.
__device__ __forceinline__ void route_offsets(int *table, unsigned *offsets) {
  int lane = threadIdx.x;
  if (lane < 64) {
    int e = 2 * lane;
    int a = table[128 + e], b = table[128 + e + 1], inclusive = a + b;
#pragma unroll
    for (int d = 1; d < 64; d *= 2) {
      int previous = __shfl_up(inclusive, d);
      if (lane >= d) inclusive += previous;
    }
    int first = 256 + e + inclusive - a - b;
    offsets[e] = first;
    offsets[e + 1] = first + a + 1;
    if (!blockIdx.x) {
      table[e] = -first;
      table[e + 1] = -(first + a + 1);
      table[first] = a;
      table[first + a + 1] = b;
    }
  }
  __syncthreads();
}

// The sampled suffix has at most 32 slots. This routine also supports
// replaying a marked program on the ordinary grid with its own tile size.
__device__ __noinline__ void group_route_range(const int *ids, int begin, int end,
    int *table, int wave, int waves, int lane) {
  for (int e = wave; e < 128; e += waves) {
    int before = 0;
    for (int start = begin; start < end; start += 64) {
      int slot = start + lane;
      before += __popcll(__ballot(slot < end && ids[slot] < e));
    }
    int first = 256 + e + before, size = 0;
    for (int start = begin; start < end; start += 64) {
      int slot = start + lane;
      bool match = slot < end && ids[slot] == e;
      uint64_t mask = __ballot(match);
      if (match) table[first + 1 + size + __popcll(mask & ((1ull << lane) - 1))] = slot;
      size += __popcll(mask);
    }
    if (!lane) {
      table[e] = -first;
      table[128 + e] = table[first] = size;
    }
  }
}

__device__ __noinline__ void route_scatter(const int *ids, int rows,
    const int *rank, const int *counts, int *table, const unsigned *offsets, int slot_base) {
  for (int slot = blockIdx.x * 256 + threadIdx.x; slot < rows * 8;
       slot += gridDim.x * 256) {
    int expert = ids[slot];
    int at = counts[(slot / 256) * 128 + expert] + rank[slot];
    int start = offsets ? int(offsets[expert]) : expert * (rows + 1);
    table[start + 1 + at] = slot_base + slot;
  }
}
