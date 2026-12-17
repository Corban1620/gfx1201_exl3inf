// include/strata/kernels/dflash2.hpp - the small kernels of the DFlash2 drafter (core/dflash2.hpp) for
// Qwen3.8-Flash-Next, the f32-activation EXL3 edition.
//
// Ported from upstream Strata v0.2.13 (engine 0.1.59, src/kernels/cuda/dflash2.cu, Apache-2.0, Niko1221's
// DFlash2 work): the grouped dynamic 2-tap convolution, the per-head RMS norm + rotary rotation, the windowed
// non-causal attention over a K/V ring, the top-16 selection over the head's logits and the selector's
// left-to-right walk, and the target-side tap capture.  Dropped from the upstream file: the tiled Q8_0/Q4_0
// GEMM plane and every fused activation quantizer - this engine runs the drafter's 36 quantized linears
// directly through the EXL3 trellis GEMV (strata/kernels/exl3.hpp) with f32 activations end to end, and the
// two raw F16 projections per layer plus the selector's projection take the narrow direct F16 GEMV below.
// All launches are asynchronous on the given stream, allocate nothing and are graph-capturable.  Layouts are
// row-major f32 unless noted.
#pragma once

#include "strata/core/geometry.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

constexpr int kDf2Rows = 8;            ///< block rows (the anchor + 7 masks) and the most context rows one update takes
#if defined(STRATA_QWEN4_35B) && STRATA_QWEN4_35B
constexpr int kDf2Kv = 2;              ///< K/V heads (Qwen4-35B: 16 Q heads / 2 KV heads)
constexpr int kDf2Gqa = 8;             ///< query heads per K/V head
#else
constexpr int kDf2Kv = 8;              ///< K/V heads (Qwen3.8-Flash-Next)
constexpr int kDf2Gqa = 4;             ///< query heads per K/V head
#endif
constexpr int kDf2QHeads = kDf2Kv * kDf2Gqa;               ///< total Q heads (32 default, 16 Qwen4)
constexpr int kDf2QueriesPerHalf = 32;                     ///< 4 Q heads x kDf2Rows, the queries one attention CTA owns
constexpr int kDf2Halves = kDf2Gqa / 4;                    ///< 4-head halves per K/V head (1 default, 2 Qwen4)
constexpr int kDf2QueriesPerKv = kDf2Halves * kDf2QueriesPerHalf;  ///< partial rows per K/V head (32 default, 64 Qwen4)
constexpr int kDf2PartStride = 130;                        ///< floats per partial row: m, l, then HD accumulated values
static_assert(kDf2Gqa % 4 == 0, "DFlash2 attention groups Q heads in fours");
constexpr int kDf2Hd = 128;            ///< head dim
constexpr int kDf2Chunk = 128;         ///< keys per attention block
constexpr int kDf2MaxChunks = 17;      ///< ceil((2047 context keys + 8 block keys) / kDf2Chunk)
constexpr int kDf2TopK = 16;
constexpr int kDf2TopBlocks = 64;      ///< partial top-k blocks per row (a block holds at most 4096 logits)

/// Drafter widths mirrored from core/dflash2.hpp's validated checkpoint shape (the kernels take them as
/// arguments; these are for buffer sizing and documentation).  kDf2Hidden is also the target's hidden width - it
/// is the width of a tap row - so it follows the compiled geometry rather than repeating the number.  The conv
/// kernel count is 4 * hidden / group (the drafter's group is 16 in both profiles), and kDf2Inter is the
/// drafter's own MLP intermediate width.
#if defined(STRATA_QWEN4_35B) && STRATA_QWEN4_35B
constexpr int kDf2Hidden = (int) strata::core::kCompiledGeometry.n_embd;  ///< 2048
constexpr int kDf2Inter = 6144;     ///< DFlash2 MLP intermediate width
#else
constexpr int kDf2Hidden = (int) strata::core::kCompiledGeometry.n_embd;  ///< 2560
constexpr int kDf2Inter = 7680;     ///< DFlash2 MLP intermediate width
#endif
constexpr int kDf2ConvKernels = 4 * kDf2Hidden / 16;  ///< 640 default, 512 Qwen4

/// out[b][c] = sum_{o < 2, b - o >= 0} (base[o][c] + dyn[b * dyn_stride + o * groups + c / group]) * x[(b - o) * H + c]
/// (+ resid[b][c] when resid != null; out may equal resid).  x is [rows][H]; base is [2][H].
void df2_conv(const float* x, const float* dyn, int dyn_stride, const float* base, const float* resid, float* out,
              int rows, int H, int group, void* stream);

/// table[r][0][i], table[r][1][i] = cos, sin of pos[r] * theta^(-2 i / 128) for i < 64 (the angle reduced in
/// double first, so a large position keeps its precision under fast math).  table: [rows][2][64].
/// df2_rope_table with the inverse frequencies computed once (df2_rope_inv: the same double-precision pow per i),
/// so a round pays no pow.
void df2_rope_inv(float theta, double* inv, void* stream);
void df2_rope_table_inv(const int32_t* pos, int rows, const double* inv, float* table, void* stream);
void df2_rope_table_inv_range(int32_t pos0, int rows, const double* inv, float* table, void* stream);

/// The block's q (q_heads x 128) and k (k_heads x 128) per row: RMS norm and rope with the table of the block's
/// positions -> qo, ko (row-major).
void df2_norm_rope_qk(const float* q, const float* k, const float* gq, const float* gk, const float* table, float* qo,
                      float* ko, int rows, int q_heads, int k_heads, float eps, void* stream);

/// The context update's write: K (norm + rope) and V of `rows` rows into the head-major rings at slot pos[r] % slots.
/// With `tag` (int64 per slot) the slot is stamped (*epoch << 32 | pos) and the attention (same tag / epoch) ignores
/// a slot whose stamp is not the position it expects.
void df2_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table,
                 float* kring, float* vring, int slots, int rows, int heads, float eps, void* stream,
                 int64_t* tag = nullptr, const int32_t* epoch = nullptr);
void df2_kv_ring_range(const float* kin, const float* vin, const float* gk, int32_t pos0, const float* table,
                       float* kring, float* vring, int slots, int rows, int heads, float eps, void* stream,
                       int64_t* tag = nullptr, int32_t epoch_val = 0);

/// Attention of the block's kDf2Rows query rows (q: [kDf2Rows][kDf2QHeads][128], already normed and rotated) over
/// the context ring (kring, vring: head-major [kDf2Kv][ring_slots][128]) and the block's own keys
/// (kblk, vblk: [kDf2Rows][kDf2Kv][128]).  Row i at position s + i sees context position j when s + i - j < window
/// (j in [max(0, s - window + 1), s - 1], slot j % ring_slots) and every block key.  `s` is read from *anchor_pos
/// on the device.  The kDf2Gqa query heads of a K/V head are handled in kDf2Halves groups of four: each partial CTA
/// owns 4 heads x kDf2Rows = 32 queries, so its LDS stays at 32 rows in both profiles.  Partials in `part`
/// ([kDf2MaxChunks][kDf2Kv][kDf2Halves][32][kDf2PartStride] floats) are combined and the kDf2Rows output rows
/// written f32 to `out` (row-major [kDf2Rows][kDf2QHeads * 128]) - the f32 epilogue of upstream's quantizing merge
/// (attn_merge_kernel).
void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk,
                   const int32_t* anchor_pos, int ring_slots, int window, float* part, float* out, void* stream,
                   const int64_t* tag = nullptr, const int32_t* epoch = nullptr);

/// h += conv(x) (the finish convolution with the residual), then the RMS norm of the new h (weights gamma) -> xn
/// (optional) and h.  rows <= 8, H <= 3072 (H a multiple of 32).
void df2_conv_rms(const float* x, const float* dyn, int dyn_stride, const float* base, float* h, const float* gamma,
                  float* xn, int rows, int H, int group, float eps, void* stream);

/// The plain RMS norm (weights gamma) of `rows` rows of N -> xn.  Upstream's rms_quant_kernel without the
/// quantization tail.
void df2_rms(const float* h, const float* gamma, float* xn, int rows, int N, float eps, void* stream);

/// silu(gate) * up of `rows` rows of I -> out.  Upstream's swiglu_quant_kernel without the quantization tail.
void df2_swiglu(const float* gate, const float* up, float* out, int rows, int I, void* stream);

/// The drafter's two raw F16 conv kernel projections per layer (n_out x n_in = kDf2ConvKernels x kDf2Hidden:
/// 640 x 2560 in the default profile, 512 x 2048 under STRATA_QWEN4_35B) and the selector's hidden_projection
/// (rank x kDf2Hidden), kept checkpoint-native: y[r][o] = sum_i f32(w[o][i]) * x[r][i] with a warp per
/// (activation row, output row), f32 accumulation, one weight read per output row shared by all `rows` (<= 8)
/// activation rows.  w is [n_out][n_in] F16 bits; x/y row-major f32 with their own strides; n_in/n_out are
/// arguments, so no kernel constant pins them.
void df2_f16_gemv(const float* x, int64_t x_stride, const uint16_t* w, float* y, int64_t y_stride, int n_in,
                  int n_out, int rows, void* stream);

/// Top-16 per row of logits [rows][n] (value-descending; ties to the lower index).  idx_map (optional) maps a
/// column to a token id.  scratch: rows * kDf2TopBlocks * 16 * 2 words.  Outputs val[rows][16] and tok[rows][16].
/// n <= 4096 * kDf2TopBlocks.
void df2_topk(const float* logits, int n, const int32_t* idx_map, int rows, uint32_t* scratch, float* val,
              int32_t* tok, void* stream);

/// The candidate selector's walk: for row i = 0..rows-1 the 16 candidates' scores are unary[i][j] +
/// dot(succ[tok[i][j]], pred[prev] * hp[i]) over `rank` values; the pick is the argmax, prev = the pick.  Writes
/// out_tok[i] and out_prob[i] (the softmax probability of the pick among the 16).  `prev0` is read from
/// *anchor_tok on the device.  The codebooks are F16 rows of `rank` bits (this checkpoint's storage; upstream's
/// pack kept bf16 rows), widened exactly to f32 per value.
void df2_select(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb,
                const uint16_t* succ_cb, int rank, int rows, const int32_t* anchor_tok, int32_t* out_tok,
                float* out_prob, void* stream);

/// The verify window's tap: out[r][d] = mean over the hc streams c of (R[r][c][d] + bo[r][d] * 2 * sigmoid(inject[r][c] / hc)) -
/// the layer output with its pending FFN write (gr_write) applied, averaged over the streams.  R rows are
/// `R_stride` floats apart, bo rows `bo_stride`, inject rows `inj_stride`, out rows `out_stride`.
void df2_tap_gr(const float* R, int64_t R_stride, const float* bo, int64_t bo_stride, const float* inject,
                int64_t inj_stride, float* out, int64_t out_stride, int rows, int64_t n_embd, int hc, void* stream);

/// out[r][:n_embd] = the mean of the hc streams of row r of R ([rows][hc][n_embd]) written to out + r * out_stride
/// (a tap slot) - the prompt path's tap (the prompt has no pending write to fold).
void df2_tap_rows(const float* R, float* out, int64_t out_stride, int64_t n_embd, int hc, int rows, void* stream);

}  // namespace strata::kernels
