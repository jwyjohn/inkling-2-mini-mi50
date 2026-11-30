#pragma once
#include <hip/hip_runtime_api.h>
#include <stdint.h>

namespace ink {
constexpr int compact_prefill_min_rows = 32;

enum Op {
  Embed,
  Linear,
  Quantize,
  Norm,
  Mix,
  Add,
  Pair,
  Blend,
  Conv,
  SaveConv,
  Clip,
  Cache,
  Attention,
  Gate,
  Route,
  SwiGLU,
  Combine,
  Softcap,
  Relative,
  Output,
  Input,
  Group,
  Tiles,
  MergeAttention,
  PackExpertInput,
  PairNorm,
  QuantizePacked,
  Capture,
  BankMix,
  PrepareAttention,
  ExpertGateUp,
  ControllerBlend,
  AttentionProjections,
  ProjectionWeights,
  ControlDown,
  ClipQuery,
  NormalizeCache,
  ConvState,
  CachedControlDown,
  RouterProjection,
  MoeResidual,
  VerifyRelative,
  QuantizeGated,
  MixNorm,
  ParallelControllers,
  ControllerWeights,
  VerifyMoeInput,
  DecodeLogits,
  DecodeRows,
  DecodeAttentionSetup,
  DecodeGateUp,
  DecodeRouter,
  DecodeResidualMix,
  DecodeExpertDown,
  DecodeOutputConv,
  PrefillQueryProjection,
  VerifyLogits,
  DecodeGateActivation,
  DecodeDownActivation,
  PrefillKVConv,
  DecodeControlDown,
  VerifyAttentionSetup,
  DecodeRouterInput,
  DecodeVocabulary,
#ifdef INKLING_CODED_W13
  RestoreExpertGate,
#endif
};
// A weighted hidden-width Norm can publish a private M64 projection panel
// at p[4] on the compact grid. Its Quantize.p[5] marks that panel ready.
// A staged local NormalizeCache and its following PrepareAttention share a
// compact working ring of n rows. p[3] names the per-visit retained ring
// and p[4] its row capacity. Both are zero for direct cache access.
// Distant prefill value layout is shared by PrepareAttention.p[2] and
// Attention.p[1]: 0 uses FP16, 1 uses unsigned dots, 2 uses signed dots
// with a precomputed correction. The persistent INT8 KV cache is common.
// DecodeRouterInput owns n child instructions followed by DecodeRouter.
// n=1 is a private H-wide Norm. n=2 is Norm then MixNorm, with one
// FP32 score per residual stream at p[0]. Only the router consumes the row.
// DecodeControlDown.p[0..3] are the 64 outputs, first input row, scaled
// FP16 matrix and second input row. Each H-wide input is RMS-normalized.
// PrefillKVConv has ConvState operands for a 1024-channel K projection.
// The next ConvState computes V and NormalizeCache appends both heads.
// On the compact grid the three instructions share their input lifetimes.
// For FP32 Linear [24, H], optional p[3] points to the same weights
// in [channels/8][H/4][8][4] order. The compact grid uses this panel.
// DecodeGateActivation stores activated FP32 pairs at p[0] and the absolute
// maximum of each 32 pairs at p[8], using route probabilities at p[6].
// DecodeDownActivation reads these at p[1] and p[4]. Each owner quantizes
// a routed row in LDS with the original g128 scales and dot-product order.
// VerifyLogits consumes 2..8 consecutive target rows (anchor followed by
// draft IDs). The result has three contiguous regions: FP32 hidden states,
// FP32 softcapped vocabulary rows, and T int32 sampled IDs padded with -1.
// p[0] has two Winner records per workgroup per row. k is the input pitch.
// PrefillQueryProjection has the same arguments as Linear. Its sole output
// consumer is the following ClipQuery. The compact grid can write that
// instruction's bytes and scales directly from the N128 projection tile.
// DecodeOutputConv applies the input's sigmoid gate, W8A8 Wo and static
// four-tap convolution. p[0..7] are output, input, W, per-channel W scale,
// convolution taps, FP32 history, optional residual and gate. mode is the
// ring span, n is 2304 and k is 3072. All work stays in the resident grid.
// For a private single-token attention row, MergeAttention.p[2] is its gate
// and p[3] receives 48 maxima, one per half head. DecodeOutputConv.p[8]
// consumes these maxima with the already-gated row in p[1].
// For native routed W13 and W2, p[7] identifies the packed matrix. Code 2
// allows short verification to reuse a weight scale across K groups and
// enables a full-width int32 dot on the compact-prefill grid.
// For table-packed DecodeGateActivation and DecodeDownActivation,
// p[7] == 4 points p[2] at three device
// pointers: packed selectors, one-byte table IDs and 256 eight-byte tables.
// RestoreExpertGate uses p[0:4] for dense output, packed descriptor, route
// IDs and grouped routes. A null output names an immutable resident matrix.
// Mode 1 permits direct reads on a 9–15 row tail. Nonzero p[4] pairs the
// operation with a compact channel-scaled W13 or W2. Experts with at most
// coded_prefill_direct_rows routes expand inside their consumer workgroup;
// the grid expands all other selected experts into p[0] once per visit.
// In a compact-prefill program a private W2 consumer can put this pitch
// in MoeResidual.p[5]. The preceding channel-scaled W2 and its consumer
// retire one band before reusing the scratch for the next. Short launches
// retain full rows in the same buffer.
constexpr int expert_output_band = 1152;

// A Group with mode 1 and at least compact_prefill_min_rows input rows
// builds a route directory at p[0]. Entries 0..127 are negative int32
// offsets from p[0] to count-prefixed expert records. Entries 128..255
// hold the expert counts. Each record contains its original routed slot
// IDs in increasing order. The bound in int32 words is 384 + 8 * rows.
// Short launches consume the original 128 records of pitch rows + 1.
constexpr int coded_gate_scale = 4;
constexpr int coded_prefill_direct_rows = 128;
constexpr int expert_channel_scale = 2;
constexpr int dense_channel_scale = 3;

// DecodeVocabulary.p[4] can address one HIP-mapped host int32 in a
// synchronous single stream. It receives the same winner as the device
// result. The caller owns the slot through stream completion and reads
// it before the next sampled launch on that stream.
// QuantizePacked.p[9] selects contiguous activation rows for at most four
// live expert routes in compact W13/W2. The rest use M64 input panels.
// ConvState.p[6] marks a private static four-tap consumer of the
// channel-scaled 3072-to-H output projection. Its output and the
// projection's packed input can both be live during the Linear step.
// Value 2 reserves max(31, 3*ceil(chunk/64)) raw rows for this pair on
// the compact schedule. A sampled suffix computes its last seven in LDS.
// For sampled compact prefill, MixNorm.p[8] marks the last Q residual and
// Quantize.p[4] starts its 16-row suffix through the sink projection. The K/V
// commands that follow the sink still process the full chunk.
// Global attention mode 4 appends signed V panels for query-dependent
// distant blocks to the ordinary prepared KV allocation. Reserve up to
// ceil(chunk/64) * 8 * 17 * 128 dwords after the original panels.
// Route.p[4] may share the following Group rank/count workspace in compact prefill.
// Mode 6 uses the mode 4 arithmetic with two record sizes per KV head.
// An all-byte prefix panel occupies 17920 bytes and an FP16 panel 25600.
// The per-head spans precede the optional query-dependent byte values.
struct Inst {
  int op, n, k, mode;
  void *p[10];
};
static_assert(sizeof(Inst) == 96,
              "The MI50 device schedule uses 64-bit pointers");
} // namespace ink

// All pointers refer to device memory on the caller's HIP device. For a
// backbone launch, ids are contiguous int32 and positions contiguous int64.
// Both scratch and persistent KV addresses are encoded into the instructions.
// Allocate an 8-byte barrier for each independent stream. The call is async.
extern "C" int ink_forward(const ink::Inst *ops, int count, int rows,
                           const int *ids, const int64_t *positions,
                           float *output, uint32_t *barrier,
                           hipStream_t stream);
extern "C" int ink_forward_profile(const ink::Inst *ops, int count, int rows,
                                   const int *ids, const int64_t *positions,
                                   float *output, uint32_t *barrier,
                                   hipStream_t stream,
                                   uint64_t *device_timestamps);

// At least 2 uint32_t words per stream. With 60 words decode and the short verifier
// uses per-workgroup arrival flags. Pass nullptr to disable timestamps.
extern "C" int ink_forward_ex(const ink::Inst *ops, int count, int rows,
                              const int *ids, const int64_t *positions,
                              float *output, uint32_t *barrier,
                              hipStream_t stream, int barrier_words,
                              uint64_t *device_timestamps);

// One to eight rows, including short prefill, target verification and head
// projections. Shares the two 60-word banks and stream of ink_decode_forward.
// Initialize both banks to zero and alternate after each successful banked call.
extern "C" int ink_short_forward(const ink::Inst *ops, int count, int rows,
                                 const int *ids, const int64_t *positions, float *output,
                                 uint32_t *flags, int bank, hipStream_t stream, uint64_t *device_timestamps);

// A complete short verification program ending in VerifyLogits can return
// [rows*H hidden floats, rows int32 tokens] for ordinary greedy sampling.
// selected points to that same token region or a mapped host array of rows
// ints. Synchronize the producing stream before reading the host array.
extern "C" int ink_short_verify_selected(const ink::Inst *ops, int count, int rows,
    const int *ids, const int64_t *positions, float *output, uint32_t *flags,
    int bank, hipStream_t stream, uint64_t *trace, int *selected);

// DecodeVocabulary computes one row from FP32 hidden values. Its operands
// are 120 partial winners, H hidden values, packed W8 vocabulary and scales.
// The output holds the hidden row, all n capped scores and the int32 winner.
//
// Pass a host copy of a valid schedule to the compatibility check first.
extern "C" int ink_native_decode_schedule(const ink::Inst *code, int count);
// For schedules accepted by ink_native_decode_schedule, zero 120 private uint32 words once. Pass bank 0 for
// the first step, then alternate banks on this stream after each successful
// launch. The active grid clears the other 60 words for the following step.
extern "C" int ink_decode_forward(const ink::Inst *ops, int count,
                                  const int *ids, const int64_t *positions,
                                  float *output, uint32_t *flags, int bank,
                                  hipStream_t stream, uint64_t *device_timestamps);
// Single-position target decode with DFlash feature capture and verification KV traversal.
extern "C" int ink_native_feature_schedule(const ink::Inst *code, int count);
extern "C" int ink_feature_decode_forward(const ink::Inst *ops, int count,
                                  const int *ids, const int64_t *positions,
                                  float *output, uint32_t *flags, int bank,
                                  hipStream_t stream, uint64_t *device_timestamps);

// Single-row Norm.p[3] optionally receives H signed bytes followed by the
// FP32 step. AttentionProjections.p[9] marks packed source slots by bit.

// In short verification DecodeResidualMix.p[0] holds rows*n_streams
// FP32 scores. Each row/stream pair has an independent producer.

// DecodeRows partitions its next n children into k dependency chains. Each
// (position, chain) executes on one resident workgroup, including short batches.
// DecodeAttentionSetup fuses Q, relative bias, sink and K/V convolution/cache.
// VerifyAttentionSetup does the same for 2..8 positions. If k == 1, the
// immediately preceding AttentionProjections/ProjectionWeights pair produces
// the sink and optional dynamic taps in its quantization phase.

// DecodeExpertDown consumes eight K1152 rows packed by QuantizePacked.p[7] == 2.
// Its p[7] selects output-channel scales. The single-row W13 uses the same K order.

// DecodeRouter.mode == 1 lets the following DecodeGateUp select its routes
// in each workgroup. Keep router operands live until DecodeGateUp completes.
// Global route IDs and probabilities are ready at the end of that operation.

// In a one-token schedule, Attention.p[9] == 3 selects the compact KV
// decode path (k=8 for local, k=64 for global). Pair it with
// MergeAttention.mode=1 for global partials. Before 64 global tiles fill,
// the partial buffer contains the sink followed by the nonempty splits.

// For channel-scaled dense input, an optional Quantize.p[3] names the
// packed-only destination. If the next PackExpertInput matches, compact
// prefill writes the packed M64 panel and skips separate canonical outputs.
// Other grids execute both instructions and populate their usual outputs.

// PairNorm.mode=2 with CachedControlDown reuses the left normalized half
// and its scales in the preceding controller's shared packing buffer.

// Compact prefill can group eight routed slots per token using Group.p[2]
// as int32 scratch of length 8*rows + 128*ceil(rows/32). Group.p[0] holds
// the 128 counted route lists, each with capacity rows + 1, in token order.
// A null scratch pointer selects the original two-operand implementation.
// Optional Group.p[3] matches the following Tiles destination (at least
// 128 words and room for the complete tile list). It allows scatter and
// tile-list generation to share one phase of the compact prefill launch.
// Tiles[1..Tiles[0]] encodes (expert << 16) | tile-within-expert. Compact
// prefill groups entries by the row count of the GEMM. Consumers use the
// encoded coordinates to look up routes and the list index for packed input.

// Optional compact-prefill library. Query the resident grid once on the
// current device. A zero result selects ink_forward_ex. Pass the returned
// grid on the same device with backbone prefill bytecode and at least 32 rows.
extern "C" int ink_prefill_grid();
// Optional CachedControlDown.p[9] row limit for a private PairNorm.mode=1
// input panel and its split-K partials. Larger requests reuse both per slice.
extern "C" int ink_prefill_controller_slice_rows();
extern "C" int ink_prefill_forward(const ink::Inst *ops, int count, int rows,
                                   const int *ids, const int64_t *positions,
                                   float *output, uint32_t *barrier,
                                   hipStream_t stream, int barrier_words,
                                   uint64_t *device_timestamps, int grid);

// The caller validates the terminal four-tap MoE, Norm, MixNorm and Output
// sequence. The returned buffer holds H hidden floats, V softcapped logits,
// and an int32 winner. Scratch holds two (float, int32) pairs per workgroup.
extern "C" int ink_prefill_sample(const ink::Inst *ops, int count, int rows,
                                  const int *ids, const int64_t *positions,
                                  float *output, uint32_t *barrier, hipStream_t stream,
                                  int barrier_words, uint64_t *device_timestamps, int grid,
                                  const ink::Inst *decode_vocabulary, void *winner_scratch);

// Global VerifyRelative.k == 4 shares the 4096-by-12-head FP32 bias workspace
// across two head groups. Up to 2048 rows use all 24 heads in one pass.
// A larger forward consumes the following matching packed Attention in
// the same grid, preserving absolute query, KV-head and history indices.
// VerifyRelative.p[4] marks the final global attention chain eligible for
// query slicing in ink_prefill_sample. Full-output and draft grids ignore it.
// Keep the entire KV cache and relative query coordinates. The four trailing
// expert input rows depend on seven attention outputs through the two rings.
// Marker 2 also permits routing and channel quantization of only the final
// four expert input rows. Their indices and table strides stay absolute.
