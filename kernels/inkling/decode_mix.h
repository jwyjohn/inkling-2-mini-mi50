// Each previously retained residual vector can be scored while another CU
// normalizes and scores the newest vector. The next phase reads all scores.
template <bool Batch = false>
__device__ __noinline__ void decode_mix_scores(const Inst &norm, const Inst &mix,
                                               float *scores, float *row,
                                               int token = 0, int job = 0) {
  const int stream = Batch ? job : int(blockIdx.x), tid = threadIdx.x;
  const int offset = Batch ? token * H : 0;
  if (stream >= mix.n)
    return;
  const float *src = (const float *)mix.p[2 + stream] + offset;
  if (stream + 1 == mix.n) {
    norm_short(row, (const float *)norm.p[1] + offset, (const float *)norm.p[2], row + H);
    // Later layer visits can also reuse this normalized residual.
    for (int i = tid; i < H; i += 256)
      ((float *)norm.p[0])[offset + i] = row[i];
    src = row;
  }
  if (tid < 64) {
    float v = narrow_dot(src + tid, (const float *)mix.p[1] + tid);
    if (!tid)
      scores[(Batch ? token * mix.n : 0) + stream] = v / 48.f;
  }
}

template <int Count, bool Local = false, bool Batch = false>
__device__ __noinline__ void decode_mix_output(const Inst &mix,
                                               const float *scores, float *partial, float *local = nullptr,
                                               int token = 0, int piece = 0) {
  const int tid = threadIdx.x, offset = Batch ? token * H : 0;
  if constexpr (Batch) scores += token * Count;
  const bool norm = Local || mix.op == MixNorm;
  if (!Local && !Batch && blockIdx.x >= (norm ? 1 : H / 256))
    return;
  float hi = scores[0], prob[Count], den = 0.f;
#pragma unroll
  for (int z = 1; z < Count; ++z)
    hi = fmaxf(hi, scores[z]);
#pragma unroll
  for (int z = 0; z < Count; ++z) {
    prob[z] = expf(scores[z] - hi);
    den += prob[z];
  }
  float row[H / 256], ss = 0.f;
#pragma unroll
  for (int j = 0; j < H / 256; ++j) {
    int col = (norm ? j : (Batch ? piece : int(blockIdx.x))) * 256 + tid;
    float v = 0.f;
#pragma unroll
    for (int z = 0; z < Count; ++z)
      v = fmaf(prob[z], ((const float *)mix.p[z + 2])[offset + col], v);
    v /= den;
    if (!norm) {
      ((float *)mix.p[0])[offset + col] = v;
      return;
    }
    row[j] = v;
    ss = fmaf(v, v, ss);
  }
  ss = sum(ss);
  if (!(tid % 64))
    partial[tid / 64] = ss;
  __syncthreads();
  float scale = rsqrtf(((partial[0] + partial[1]) + (partial[2] + partial[3])) /
                       H + 1e-6f);
  const float *weight = (const float *)mix.p[Count + 2];
#pragma unroll
  for (int j = 0; j < H / 256; ++j) {
    int col = j * 256 + tid;
    (Local ? local : (float *)mix.p[0])[offset + col] = (row[j] * scale) * (weight ? weight[col] : 1.f);
  }
}
