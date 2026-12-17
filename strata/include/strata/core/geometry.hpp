// include/strata/core/geometry.hpp - the model's geometry: one struct for the shape a model file declares and
// the shape the kernels are compiled for.
//
// A model file's geometry is read from its own metadata (`strata::read_geometry`, gguf_reader.hpp), and the
// engine passes that struct everywhere it needs a dimension.  The CUDA/HIP kernels still fix most of these
// numbers at compile time (`constexpr int N = 2560` and the like); `kCompiledGeometry` is that shape, written
// once, and each kernel that pins a number `static_assert`s it against this struct.  So a kernel and this file
// cannot drift apart without the build failing, and a model file of another shape is refused at load with the
// metadata key that differs (`strata::geometry_unsupported`) instead of mis-running.
//
// Dependency-free on purpose: the kernels include it.
#pragma once

#include "strata/artifact/model_family.hpp"

#include <cstdint>

#ifndef STRATA_QSA_INDEXER_BUDGET
#define STRATA_QSA_INDEXER_BUDGET 2048
#endif

namespace strata::core {

/// Every field is a number a kernel depends on, so a change to the compiled values is a change to a kernel
/// contract and not a tuning knob.  The defaults are the shape the kernels are compiled for: Qwen3.8-Flash-Next's
/// (qwen4exp) normally, Qwen4-35B-A3B's (qwen4_moe) in the opt-in STRATA_QWEN4_35B build.  All translation units
/// must be compiled with the same profile (CMake defines it directory-wide).  The checkpoint key each field is
/// read from is named beside it.
struct ModelGeometry {
#if defined(STRATA_QWEN4_35B) && STRATA_QWEN4_35B
    // Qwen4-35B-A3B profile (plans/qwen4-port.md).  checkpoint keys are config.json's text_config fields.
    int64_t n_embd = 2048;          ///< hidden_size
    int64_t n_layers = 40;          ///< num_hidden_layers (the trunk; the in-file MTP block is ignored for now)
    int64_t qsa_interval = 4;       ///< full_attention_interval: 30 GDN + 10 QSA layers
    int64_t n_vocab = 248320;       ///< vocab_size
    double rms_eps = 1e-6;          ///< rms_norm_eps

    // GDN (30 layers)
    int64_t ssm_state_size = 128;        ///< linear_key_head_dim, also linear_value_head_dim
    int64_t ssm_k_heads = 16;            ///< linear_num_key_heads
    int64_t ssm_v_heads = 32;            ///< linear_num_value_heads
    int64_t ssm_d_conv = 4;              ///< linear_conv_kernel_dim
    int64_t ssm_conv_channels = 8192;    ///< 2*128*16 + 128*32, derived
    int64_t ssm_value_dim = 4096;        ///< 32 * 128, derived

    // QSA (10 layers)
    int64_t n_head = 16;            ///< num_attention_heads
    int64_t n_head_kv = 2;          ///< num_key_value_heads
    int64_t head_dim = 256;         ///< head_dim
    int64_t n_rot = 64;             ///< head_dim * partial_rotary_factor (256 * 0.25)
    int64_t idx_q_heads = 4;        ///< indexer_n_heads
    int64_t idx_key_dim = 128;      ///< indexer_head_dim
    int64_t idx_block = 4;          ///< indexer_compress_ratio: one pooled key per 4 cells
    int64_t idx_top_k = STRATA_QSA_INDEXER_BUDGET;  ///< indexer_budget (default 2048; runtime --qsa-indexer)

    // gated residual, on every layer
    int64_t hc = 4;                 ///< hc_count
    int64_t hc_lr = 256;            ///< hc_lowrank

    // MoE, on every layer
    int64_t n_expert = 256;         ///< num_experts
    int64_t n_expert_used = 8;      ///< num_experts_per_tok
    int64_t n_ff = 512;             ///< moe_intermediate_size
    int64_t n_ff_shexp = 512;       ///< shared_expert_intermediate_size
#else
    // Qwen3.8-Flash-Next (qwen4exp): the original values, unchanged when the opt-in profile is off.
    int64_t n_embd = 2560;          ///< embedding_length
    int64_t n_layers = 48;          ///< block_count (the trunk; an in-file MTP block is counted in n_mtp_layers)
    int64_t qsa_interval = 4;       ///< full_attention_interval: every 4th layer is full attention, 3, 7, ... 47
    int64_t n_vocab = 248320;       ///< the length of tokenizer.ggml.tokens
    double rms_eps = 1e-6;          ///< attention.layer_norm_rms_epsilon

    // GDN (36 layers)
    int64_t ssm_state_size = 128;        ///< ssm.state_size: the key head width, and the value head width
    int64_t ssm_k_heads = 16;            ///< ssm.group_count
    int64_t ssm_v_heads = 48;            ///< ssm.time_step_rank
    int64_t ssm_d_conv = 4;              ///< ssm.conv_kernel
    int64_t ssm_conv_channels = 10240;   ///< 2*128*16 + 128*48, derived
    int64_t ssm_value_dim = 6144;        ///< ssm.inner_size, 128 * 48

    // QSA (12 layers)
    int64_t n_head = 24;            ///< attention.head_count
    int64_t n_head_kv = 2;          ///< attention.head_count_kv
    int64_t head_dim = 256;         ///< attention.key_length (= attention.value_length)
    int64_t n_rot = 64;             ///< rope.dimension_count: the rotated slice of head_dim and of idx_key_dim
    int64_t idx_q_heads = 4;        ///< attention.indexer.head_count
    int64_t idx_key_dim = 128;      ///< attention.indexer.key_length
    int64_t idx_block = 4;          ///< the non-zero attention.compress_ratios entry: one pooled key per 4 cells
    int64_t idx_top_k = STRATA_QSA_INDEXER_BUDGET;  ///< attention.indexer.top_k: cells of selection budget (default 2048; runtime --qsa-indexer)

    // gated residual, on every layer
    int64_t hc = 4;                 ///< hyper_connection.count
    int64_t hc_lr = 320;            ///< hyper_connection.low_rank

    // MoE, on every layer
    int64_t n_expert = 512;         ///< expert_count; pruned variants (GSQ-RCO Coder) ship fewer
    int64_t n_expert_used = 10;     ///< expert_used_count
    int64_t n_ff = 640;             ///< expert_feed_forward_length (= expert_shared_feed_forward_length)

    // appended for the model families (Qwen3.6 = qwen35moe); the defaults keep Flash-Next's values
    int64_t n_ff_shexp = 640;       ///< the shared expert's FFN width (qwen4exp: equal to n_ff, read_geometry checks)
#endif
    // The family and the MTP count are profile-dependent too (a Qwen4 build's family is Qwen4Moe, not Qwen4Exp).
#if defined(STRATA_QWEN4_35B) && STRATA_QWEN4_35B
    ModelFamily family = ModelFamily::Qwen4Moe;
    int64_t n_mtp_layers = 0;       ///< the in-file MTP block is deliberately ignored in the first pass
#else
    ModelFamily family = ModelFamily::Qwen4Exp;
    int64_t n_mtp_layers = 0;       ///< MTP blocks inside the model file, after the trunk (qwen35moe: blk.40)
#endif

    constexpr bool has_indexer() const { return idx_q_heads > 0; }              ///< false: dense attention only
    constexpr bool has_hyper_connections() const { return hc > 0; }             ///< false: plain pre-norm residual
    constexpr int64_t hc_dim() const { return hc * n_embd; }
    /// `layer % qsa_interval == qsa_interval - 1` is full attention.  Derived, not a second list.
    constexpr int64_t n_qsa_layers() const { return n_layers / qsa_interval; }
    constexpr int64_t n_gdn_layers() const { return n_layers - n_qsa_layers(); }
};

/// The shape the kernels are compiled for.  A kernel that fixes a dimension at compile time asserts it here.
/// It is simply the profile's defaults, so it follows STRATA_QWEN4_35B automatically.
inline constexpr ModelGeometry kCompiledGeometry{};

/// 0-based index of the layer carrying the PLE / n-gram block.  Qwen4's config lists `ple_layer_ids: [2]`
/// (an HF 1-based id), but the checkpoint's tensors are named `model.language_model.layers.1.ple.*`
/// (confirmed in this model's model.safetensors.index.json), i.e. 0-based index 1 - the same as Qwen3.8's.
/// So the value is 1 in both profiles.
inline constexpr int kPleLayer = 1;

/// True for the full-attention layers.  `docs/semantics.md` gives this twice over - `full_attention_interval
/// = 4` and an explicit `attention.compress_ratios` array - and `read_geometry` checks that the two agree.
inline bool is_qsa_layer(const ModelGeometry& g, int64_t layer) {
    return layer % g.qsa_interval == g.qsa_interval - 1;
}

}  // namespace strata::core
