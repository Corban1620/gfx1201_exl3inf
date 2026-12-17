// src/artifact/exl3_pack.cpp - build the engine WeightTable from a turboderp EXL3 model (docs/EXL3.md).
#include "strata/artifact/exl3_pack.hpp"

#include "strata/artifact/exl3_model.hpp"
#include "strata/artifact/safetensors.hpp"
#include "strata/core/layout.hpp"
#include "strata/kernels/exl3.hpp"
#include "strata/kernels/cpu/exl3.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <ggml.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <thread>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace strata::core {
namespace {

enum class Form { F32, BF16, F16 };
enum class Xf { Id, T, Swap, Conv1d, SplitQ, SplitK };

/// The v-head reorder of `llama.cpp`'s converter (`conversion/qwen.py`, `_LinearAttentionVReorderBase`).
///
/// HF stores the v heads grouped by k head, `[G0_v0 G0_v1 G0_v2 G1_v0 ...]`; the engine's GDN kernels pair
/// v head `h` with k head `h % n_k` (`gdn_step_kernel`'s `src = h % h_k`), which is the tiled order
/// `[G0_v0 G1_v0 ... G15_v0 G0_v1 ...]`.  The GGUF converter reorders, so every GDN weight the engine has
/// ever read is tiled; an EXL3 model is a straight quantization of the HF checkpoint, so this loader has to
/// do the same or every GDN layer pairs q/k/v from the wrong heads.
enum class Vr {
    None,   ///< no reorder
    Out,    ///< the whole output dim is v: rows of the projection, or the 1-D A/dt parameters
    OutV,   ///< only the v part of the output dim (q and k stay as stored): in_proj_qkv
    In,     ///< the input dim is v: out_proj's columns
    Conv,   ///< the v channels of the conv kernel, after the q|k channels
};

/// The value transforms the converter applies on top of the name mapping.
enum class Vt {
    None,
    Norm1,    ///< zero-centred gamma: HF stores `w` and the engine's RMSNorm reads `1 + w`
    NegExp,   ///< `A_log` -> `-exp(A_log)`, the decay the GDN gate multiplies the softplus by
};

// One engine role.  `hf` is the module path under `model.language_model.layers.<L>.` unless `global`.
struct RoleSpec {
    const char* engine;   // "{L}" for the layer; else a fixed engine name (blk.1.ple_*)
    const char* hf;
    bool exl3;
    bool qsa_only;
    bool gdn_only;
    Form form;
    Xf xf;
    bool global;
    bool deq = false;   // reconstruct an EXL3 linear and store it as BF16 (the indexer, read directly)
    Vr vr = Vr::None;
    Vt vt = Vt::None;
    // Qwen4 only: `hf` is exllamav3's quantized token embedding (.trellis + .signs), not a plain
    // [vocab, hidden] weight.  Decode it into the engine's [n_vocab, n_embd] BF16 embedding table.
    bool quant_emb = false;
};

/// Grouped -> tiled: tiled v head `t` is stored at grouped head `(t % n_k) * v_per_k + t / n_k`.
int64_t v_src_head(int64_t t, int64_t n_k, int64_t v_per_k) { return (t % n_k) * v_per_k + t / n_k; }

/// Reorder `n_v` head blocks of `block` elements each, starting at element `off`, from grouped to tiled.
template <typename T>
void reorder_v_blocks(T* p, int64_t off, int64_t n_v, int64_t block, int64_t n_k, int64_t v_per_k) {
    std::vector<T> tmp(p + off, p + off + n_v * block);
    for (int64_t t = 0; t < n_v; ++t)
        std::memcpy(p + off + t * block, tmp.data() + v_src_head(t, n_k, v_per_k) * block, block * sizeof(T));
}

const RoleSpec kCommon[] = {
    {"hc_attn_down.weight", "attn_hyper_connection.input_mix_weight_down.weight", false, false, false, Form::BF16, Xf::Swap, false},
    {"hc_attn_up.weight", "attn_hyper_connection.input_mix_weight_up.weight", false, false, false, Form::BF16, Xf::Swap, false},
    {"hc_attn_inject.weight", "attn_hyper_connection.block_inject_weight.weight", false, false, false, Form::BF16, Xf::Swap, false},
    {"hc_ffn_down.weight", "mlp_hyper_connection.input_mix_weight_down.weight", false, false, false, Form::BF16, Xf::Swap, false},
    {"hc_ffn_up.weight", "mlp_hyper_connection.input_mix_weight_up.weight", false, false, false, Form::BF16, Xf::Swap, false},
    {"hc_ffn_inject.weight", "mlp_hyper_connection.block_inject_weight.weight", false, false, false, Form::BF16, Xf::Swap, false},
    {"ffn_gate_inp.weight", "mlp.gate.weight", false, false, false, Form::BF16, Xf::Swap, false},
    {"ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj", true, false, false, Form::F16, Xf::Id, false},
    {"ffn_up_shexp.weight", "mlp.shared_expert.up_proj", true, false, false, Form::F16, Xf::Id, false},
    {"ffn_down_shexp.weight", "mlp.shared_expert.down_proj", true, false, false, Form::F16, Xf::Id, false},
    {"hc_attn_norm.weight", "attn_hyper_connection.hc_norm.weight", false, false, false, Form::F32, Xf::Id, false, false, Vr::None, Vt::Norm1},
    {"hc_ffn_norm.weight", "mlp_hyper_connection.hc_norm.weight", false, false, false, Form::F32, Xf::Id, false, false, Vr::None, Vt::Norm1},
    {"ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight", false, false, false, Form::BF16, Xf::Id, false},
};

const RoleSpec kGdn[] = {
    {"attn_qkv.weight", "linear_attn.in_proj_qkv", true, false, true, Form::F16, Xf::Id, false, false, Vr::OutV},
    {"attn_gate.weight", "linear_attn.in_proj_z", true, false, true, Form::F16, Xf::Id, false, false, Vr::Out},
    {"ssm_out.weight", "linear_attn.out_proj", true, false, true, Form::F16, Xf::Id, false, false, Vr::In},
    {"ssm_conv1d.weight", "linear_attn.conv1d.weight", false, false, true, Form::F32, Xf::Conv1d, false, false, Vr::Conv},
    {"ssm_alpha.weight", "linear_attn.in_proj_a.weight", false, false, true, Form::BF16, Xf::Swap, false, false, Vr::Out},
    {"ssm_beta.weight", "linear_attn.in_proj_b.weight", false, false, true, Form::BF16, Xf::Swap, false, false, Vr::Out},
    {"ssm_a", "linear_attn.A_log", false, false, true, Form::F32, Xf::Id, false, false, Vr::Out, Vt::NegExp},
    {"ssm_dt.bias", "linear_attn.dt_bias", false, false, true, Form::F32, Xf::Id, false, false, Vr::Out},
    {"ssm_norm.weight", "linear_attn.norm.weight", false, false, true, Form::F32, Xf::Id, false},
};

const RoleSpec kQsa[] = {
    {"attn_q.weight", "self_attn.q_proj", true, true, false, Form::F16, Xf::Id, false},
    {"attn_k.weight", "self_attn.k_proj", true, true, false, Form::F16, Xf::Id, false},
    {"attn_v.weight", "self_attn.v_proj", true, true, false, Form::F16, Xf::Id, false},
    {"attn_output.weight", "self_attn.o_proj", true, true, false, Form::F16, Xf::Id, false},
    {"attn_q_norm.weight", "self_attn.q_norm.weight", false, true, false, Form::F32, Xf::Id, false, false, Vr::None, Vt::Norm1},
    {"attn_k_norm.weight", "self_attn.k_norm.weight", false, true, false, Form::F32, Xf::Id, false, false, Vr::None, Vt::Norm1},
    {"indexer.q_proj.weight", "self_attn.indexer.index_qk_proj", false, true, false, Form::BF16, Xf::SplitQ, false, true},
    {"indexer.k_proj.weight", "self_attn.indexer.index_qk_proj", false, true, false, Form::BF16, Xf::SplitK, false, true},
    {"indexer.q_norm.weight", "self_attn.indexer.q_layernorm.weight", false, true, false, Form::F32, Xf::Id, false, false, Vr::None, Vt::Norm1},
    {"indexer.k_norm.weight", "self_attn.indexer.k_layernorm.weight", false, true, false, Form::F32, Xf::Id, false, false, Vr::None, Vt::Norm1},
};

const RoleSpec kGlobal[] = {
#if defined(STRATA_QWEN4_35B) && STRATA_QWEN4_35B
    // Qwen4-35B-A3B-exl3 has no `embed_tokens.weight`: the token embedding is exllamav3's trellis-quantized
    // table (`.trellis` I16 [248320, 776] + `.signs` F16 [8, 256]).  stage_quant_embedding() decodes it.
    // The default build below is untouched.
    {"token_embd.weight", "model.language_model.embed_tokens.trellis", false, false, false, Form::BF16, Xf::Swap,
     true, false, Vr::None, Vt::None, true},
#else
    {"token_embd.weight", "model.language_model.embed_tokens.weight", false, false, false, Form::BF16, Xf::Swap, true},
#endif
    {"output.weight", "lm_head", true, false, false, Form::F16, Xf::Id, true},
    {"output_hc_norm.weight", "model.language_model.hyper_connection_mixer.hc_norm.weight", false, false, false, Form::F32, Xf::Id, true, false, Vr::None, Vt::Norm1},
    {"output_hc_down.weight", "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", false, false, false, Form::BF16, Xf::Swap, true},
    {"output_hc_up.weight", "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", false, false, false, Form::BF16, Xf::Swap, true},
};

const RoleSpec kPle[] = {
    {"blk.1.ple_key.weight", "model.language_model.layers.1.ple.key_proj.weight", false, false, false, Form::BF16, Xf::Swap, true},
    {"blk.1.ple_value.weight", "model.language_model.layers.1.ple.value_proj.weight", false, false, false, Form::BF16, Xf::Swap, true},
    {"blk.1.ple_norm_key.weight", "model.language_model.layers.1.ple.norm_key.weight", false, false, false, Form::F32, Xf::Id, true, false, Vr::None, Vt::Norm1},
    {"blk.1.ple_norm_query.weight", "model.language_model.layers.1.ple.norm_query.weight", false, false, false, Form::F32, Xf::Id, true, false, Vr::None, Vt::Norm1},
    {"blk.1.ple_norm_conv.weight", "model.language_model.layers.1.ple.norm_conv.weight", false, false, false, Form::F32, Xf::Id, true, false, Vr::None, Vt::Norm1},
    {"blk.1.ple_conv1d.weight", "model.language_model.layers.1.ple.conv1d.weight", false, false, false, Form::F16, Xf::Conv1d, true},
};

const char* kLayerPrefix = "model.language_model.layers.";

float bf16_to_f32(uint16_t h) {
    uint32_t f = (uint32_t) h << 16;
    float o; std::memcpy(&o, &f, 4); return o;
}
float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31, exp = (h >> 10) & 0x1F, man = h & 0x3FF, f;
    if (exp == 0) { if (!man) f = sign; else { exp = 127 - 15 + 1; while (!(man & 0x400)) { man <<= 1; --exp; } man &= 0x3FF; f = sign | (exp << 23) | (man << 13); } }
    else if (exp == 0x1F) f = sign | 0x7F800000u | (man << 13);
    else f = sign | ((exp + 127 - 15) << 23) | (man << 13);
    float o; std::memcpy(&o, &f, 4); return o;
}
uint16_t f32_to_bf16(float v) {
    uint32_t f; std::memcpy(&f, &v, 4);
    uint32_t r = (f + 0x8000u) & 0xFFFF0000u;   // round-to-nearest
    return (uint16_t)(r >> 16);
}

#if defined(STRATA_QWEN4_35B) && STRATA_QWEN4_35B
// ---------------------------------------------------------------------------------------------------
// Quantized token embedding - exllamav3's `modules/quant/exl3_lib/ngram_codec.py`, TableEmbedding path.
//
// The checkpoint stores, per token, `groups` back-to-back rings of `1 + GROUP_DIM*K/16` little-endian
// uint16 words (stored as I16): word 0 is the ring's fp16 scale bit pattern, the rest are the packed
// bitstream.  Stream bit [i*K, (i+1)*K) is symbol[i], the low K bits of trellis state i; state i stacks
// symbols i, i-1, ... (mod GROUP_DIM).  A ring decodes to
//
//     group = hadamard(decode_mul1(state) * scale) * signs[g]      (fp32)
//
// and the groups concatenate to the token's n_embd values.  Verified bit-exact against upstream torch's
// `dequant_rows` on real rows from Qwen4-35B-A3B-exl3-4.17bpw_h5_ng8 (including the ring wrap at the end).
// ---------------------------------------------------------------------------------------------------

/// fp32 -> fp16, round to nearest even (torch's `.to(torch.float16)`; the staging path's f32->f16 differs).
uint16_t f32_to_f16_rne(float v) {
    uint32_t b; std::memcpy(&b, &v, 4);
    const uint32_t sign = (b >> 16) & 0x8000u;
    int e = (int)((b >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = b & 0x7FFFFFu;
    if (e <= 0) {
        if (e < -10) return (uint16_t) sign;
        m |= 0x800000u;
        const int sh = 14 - e;
        uint32_t r = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1u), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1u))) ++r;
        return (uint16_t)(sign | r);
    }
    if (e >= 0x1F) return (uint16_t)(sign | 0x7C00u);
    uint32_t r = m >> 13;
    const uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) {
        if (++r == 0x400u) { r = 0; if (++e == 0x1F) return (uint16_t)(sign | 0x7C00u); }
    }
    return (uint16_t)(sign | ((uint32_t) e << 10) | r);
}

/// `mul1_codebook`: the same 65536-entry fp16 LUT as tools/exl3/codebook.py:codebook_lut(CB_MUL1),
/// checked bit-exact against it and against upstream torch.  One load per decoded state instead of a
/// multiply/byte-sum/fma chain.
std::vector<uint16_t> mul1_lut() {
    std::vector<uint16_t> lut(1 << 16);
    const float inv = f16_to_f32(0x1EEE), bias = f16_to_f32(0xC931);
    for (uint32_t s = 0; s < (1u << 16); ++s) {
        const uint32_t prod = s * 0x83DCD12Du;   // wraps mod 2^32, as the CUDA multiply does
        const uint32_t bs = (prod & 0xFFu) + ((prod >> 8) & 0xFFu) + ((prod >> 16) & 0xFFu)
                          + ((prod >> 24) & 0xFFu);
        const float h = (float)(1024u + bs);
        const float v = h * inv + bias;
        lut[s] = f32_to_f16_rne(v);
    }
    return lut;
}

/// Decode `n` token rows of a quantized embedding table into `n * n_embd` floats.
/// `packed` starts at row `row0` of the I16 trellis; each row is `row_words` uint16 words.
/// `signs` is `groups * group_dim` fp32 values, one [groups, group_dim] vector.
void decode_embedding_rows(const uint16_t* lut, const uint16_t* packed, int row_words, const float* signs,
                           int groups, int group_dim, int K, int n_embd, int64_t row0, int64_t n, float* out) {
    const int words_per_ring = row_words / groups;
    const int n_stream = words_per_ring - 1;
    const int n_rolls = (15 + K) / K;              // 3 for K=6, 4 for K=5
    const int symbols_n = group_dim;               // GROUP_DIM = 256, a power of two
    std::vector<int> sym(symbols_n);
    std::vector<float> ring(symbols_n);
    const float norm = 1.0f / std::sqrt((float) symbols_n);
    for (int64_t r = 0; r < n; ++r) {
        const uint16_t* row = packed + (size_t)(row0 + r) * (size_t) row_words;
        float* dst = out + (size_t) r * (size_t) n_embd;
        for (int g = 0; g < groups; ++g) {
            const uint16_t* src = row + (size_t) g * (size_t) words_per_ring;
            const float scale = f16_to_f32(src[0]);
            const uint16_t* stream = src + 1;
            // One 16-bit window per position: bits [i*K, i*K+16) of the ring bitstream, with the
            // stream read cyclically.  `symbol[i]` is its low K bits.
            for (int i = 0; i < symbols_n; ++i) {
                const int bit = i * K;
                const int w0 = bit >> 4;
                const int w1 = (w0 + 1) % n_stream;
                const uint32_t window = (uint32_t) stream[w0] | ((uint32_t) stream[w1] << 16);
                sym[i] = (int)((window >> (bit & 15)) & ((1u << K) - 1u));
            }
            for (int i = 0; i < symbols_n; ++i) {
                int state = sym[i];
                for (int j = 1; j < n_rolls; ++j) {
                    int p = i - j;
                    if (p < 0) p += symbols_n;
                    state |= sym[p] << (j * K);
                }
                ring[i] = f16_to_f32(lut[state & 0xFFFF]) * scale;
            }
            // Orthonormal Walsh-Hadamard, same butterfly order as upstream `hadamard_rotate`.
            for (int h = 1; h < symbols_n; h *= 2)
                for (int base = 0; base < symbols_n; base += 2 * h)
                    for (int k = 0; k < h; ++k) {
                        const float a = ring[base + k], b = ring[base + h + k];
                        ring[base + k] = a + b;
                        ring[base + h + k] = a - b;
                    }
            const int off = g * group_dim;
            const int ncopy = std::min(group_dim, n_embd - off);
            const float* s = signs + off;
            for (int i = 0; i < ncopy; ++i) dst[off + i] = ring[i] * norm * s[i];
        }
    }
}
#endif  // STRATA_QWEN4_35B

}  // namespace

struct Exl3Pack::Impl {
    std::string dir;
    Exl3Model model;
    std::map<std::string, std::string> weight_map;
    std::map<std::string, std::unique_ptr<SafetensorsFile>> shards;
    std::vector<void*> dev_allocs;   // Exl3Mat uploads + arena
    int device = -1;

    explicit Impl(const std::string& d) : dir(d), model(d) {
        if (cudaGetDevice(&device) != cudaSuccess) throw std::runtime_error("exl3: no CUDA device");
        std::ifstream in(d + "/model.safetensors.index.json", std::ios::binary);
        std::ostringstream ss; ss << in.rdbuf();
        weight_map = exl3_detail::parse_weight_map(ss.str());
    }
    ~Impl() {
        int previous = -1;
        (void) cudaGetDevice(&previous); (void) cudaSetDevice(device);
        for (void* p : dev_allocs) (void) cudaFree(p);
        if (previous >= 0) (void) cudaSetDevice(previous);
    }

    const SafetensorsFile& shard(const std::string& name) {
        auto it = shards.find(name);
        if (it != shards.end()) return *it->second;
        auto f = std::make_unique<SafetensorsFile>(dir + "/" + name);
        auto* raw = f.get();
        shards.emplace(name, std::move(f));
        return *raw;
    }
    // GGUF parity for host RAM: only the EXPERT tensors belong in the page cache (the expert stream
    // stages them from its own mappings).  Everything this pack reads - the EXL3 linears and the staged
    // roles - is uploaded to VRAM inside build() and never read again, so its host pages are dead weight.
    // Record each touched tensor's byte range in the file; release_host_pages() gives exactly those back.
    std::vector<std::tuple<std::string, uint64_t, uint64_t>> touched_;   // (shard path, file begin, file end)
    void touch(const std::string& name) {
        std::string path; size_t off = 0, bytes = 0;
        if (model.locate(name, path, off, bytes) && bytes > 0)
            touched_.emplace_back(path, off, off + bytes);
    }
    Exl3Linear linear_tracked(const std::string& base) {
        Exl3Linear L = model.linear(base);
        touch(base + ".trellis");
        touch(base + ".suh");
        touch(base + ".svh");
        return L;
    }
    const StTensor* raw(const std::string& name) {
        auto it = weight_map.find(name);
        if (it == weight_map.end()) return nullptr;
        return shard(it->second).find(name);
    }
    const uint8_t* raw_data(const std::string& name, const StTensor** shape_out) {
        auto it = weight_map.find(name);
        if (it == weight_map.end()) return nullptr;
        const SafetensorsFile& sf = shard(it->second);
        const StTensor* t = sf.find(name);
        if (!t) return nullptr;
        if (shape_out) *shape_out = t;
        touched_.emplace_back(sf.path(), sf.data_offset() + t->begin, sf.data_offset() + t->end);
        return sf.data(*t);
    }

    void* alloc(size_t bytes) {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes ? bytes : 1) != cudaSuccess) throw std::runtime_error("exl3: cudaMalloc failed");
        dev_allocs.push_back(p);
        return p;
    }

    // Read one HF tensor as float (handles F16/F32/BF16).  `n` elements.
    void read_f32(const std::string& name, std::vector<float>& out) {
        const StTensor* t = nullptr;
        const uint8_t* p = raw_data(name, &t);
        if (!p) throw std::runtime_error("exl3: no tensor " + name);
        const size_t n = t->nelem();
        out.resize(n);
        if (t->dtype == "F32") { std::memcpy(out.data(), p, n * 4); }
        else if (t->dtype == "F16" || t->dtype == "BF16") {
            const uint16_t* h = (const uint16_t*) p;
            const bool bf = t->dtype == "BF16";
            for (size_t i = 0; i < n; ++i) out[i] = bf ? bf16_to_f32(h[i]) : f16_to_f32(h[i]);
        } else throw std::runtime_error("exl3: unsupported dtype " + t->dtype + " for " + name);
    }
};

Exl3Pack::Exl3Pack(const std::string& dir) : impl_(new Impl(dir)) {}
Exl3Pack::~Exl3Pack() = default;

namespace {

// Stage one non-EXL3 role into `dst` (arena cursor) in engine form; returns the WeightRef and advances dst.
bool stage_role(Exl3Pack::Impl& im, const RoleSpec& r, const ModelGeometry& g, const std::string& hf_name,
                const std::string& engine_name, uint8_t*& dst, WeightRef& out, std::string& err) {
    int64_t out_ne0 = 0, out_ne1 = 0;
    if (r.deq) {
        // the engine reads the indexer projections directly as BF16; reconstruct the EXL3 index_qk_proj
        // (out = q(512) | k(128)) and split it into the two engine [in, out] matrices.
        Exl3Linear L = im.linear_tracked(hf_name);
        std::vector<uint16_t> w((size_t) L.in() * L.out());
        strata::kernels::cpu::exl3_reconstruct_weight(L.trellis, L.ki, L.nj, L.bits,
                                                      (strata::kernels::cpu::Exl3Codebook) L.cb, L.suh, L.svh, w.data());
        const bool q = r.xf == Xf::SplitQ;
        const int oc = q ? L.out() * 4 / 5 : L.out() / 5;   // 512 / 128
        const int c0 = q ? 0 : oc * 4;
        // `bf16_gemv` walks a row of `n_in` per output (`row = w + o * n_in`), so the engine form is
        // [out][in]: row j is HF's output j, the input index contiguous inside it.  The reconstruct gives
        // [in][out], so this is where the transpose is taken - a [in][out] buffer reads as the transpose
        // and nothing faults.
        std::vector<float> eng((size_t) L.in() * oc);
        for (int i = 0; i < L.in(); ++i)
            for (int j = 0; j < oc; ++j)
                eng[(size_t) j * L.in() + i] = f16_to_f32(w[(size_t) i * L.out() + c0 + j]);
        out_ne0 = L.in(); out_ne1 = oc;
        const int64_t elems = (int64_t) eng.size();
        const size_t bytes = (size_t) elems * 2;
        for (int64_t i = 0; i < elems; ++i) ((uint16_t*) dst)[i] = f32_to_bf16(eng[i]);
        out.data = dst; out.bytes = bytes; out.ne0 = out_ne0; out.ne1 = out_ne1; out.elements = elems;
        out.kind = WeightKind::Bf16InF32;
        dst += (bytes + 255) & ~(size_t) 255;
        return true;
    }
    std::vector<float> f;
    try { im.read_f32(hf_name, f); } catch (const std::exception& e) { err = e.what(); return false; }
    // the converter's value transforms (elementwise, so before the shape handling)
    if (r.vt == Vt::Norm1) for (float& x : f) x += 1.0f;
    else if (r.vt == Vt::NegExp) for (float& x : f) x = -std::exp(x);
    const StTensor* t = nullptr;
    im.raw_data(hf_name, &t);
    const std::vector<int64_t>& sh = t->shape;
    // engine shape + element order
    int64_t ne0 = 0, ne1 = 0;
    std::vector<float> eng;
    if (r.xf == Xf::Swap) {
        // HF [a, b] is already [ne1=a][ne0=b] with b contiguous, which is exactly the engine's convention
        // (ne0 the contiguous axis).  Swap the shape, keep the data.
        ne0 = sh[1]; ne1 = sh[0];
        eng = f;
    } else if (r.xf == Xf::Conv1d) {
        // HF [C, 1, K] flattens to [c][k] with k contiguous, which is exactly the engine's ne0=K (the
        // CONTIGUOUS axis is the kernel).  No reorder.
        const int64_t C = sh[0], K = sh[sh.size() - 1];
        ne0 = K; ne1 = C;
        eng = f;
    } else {   // Id
        ne0 = sh[0]; ne1 = sh.size() > 1 ? sh[1] : 0;
        eng = f;
    }
    const int64_t elems = (int64_t) eng.size();
    // the v-head reorder, on the staged values: `Vr::Out` blocks are one head of the output dim (a whole
    // row of the [n_v, n_embd] gates, one element of the 1-D A/dt), `Vr::Conv` is one head of the v
    // channels, after the q|k ones.
    if (r.vr != Vr::None) {
        const int64_t n_k = g.ssm_k_heads, n_v = g.ssm_v_heads, v_per_k = n_v / n_k;
        int64_t off = 0, block = 0;
        if (r.vr == Vr::Out) {
            block = elems / n_v;
        } else if (r.vr == Vr::Conv) {
            const int64_t K = elems / g.ssm_conv_channels;
            block = (g.ssm_value_dim / n_v) * K;
            off = (g.ssm_conv_channels - g.ssm_value_dim) * K;
        } else {
            err = engine_name + ": this role's v reorder is EXL3-only";
            return false;
        }
        if (block <= 0 || elems != off + n_v * block) {
            err = engine_name + ": the v reorder does not tile the staged tensor";
            return false;
        }
        reorder_v_blocks(eng.data(), off, n_v, block, n_k, v_per_k);
    }
    size_t bytes;
    if (r.form == Form::F32) {
        bytes = (size_t) elems * 4;
        std::memcpy(dst, eng.data(), bytes);
    } else if (r.form == Form::BF16) {
        bytes = (size_t) elems * 2;
        for (int64_t i = 0; i < elems; ++i) ((uint16_t*) dst)[i] = f32_to_bf16(eng[i]);
    } else {   // F16
        bytes = (size_t) elems * 2;
        for (int64_t i = 0; i < elems; ++i) {
            // f32 -> f16 (round to nearest even)
            uint32_t b; std::memcpy(&b, &eng[i], 4);
            uint32_t sign = (b >> 16) & 0x8000u, m = b & 0x7FFFFFu; int e = (int)((b >> 23) & 0xFF) - 127 + 15;
            uint16_t hh;
            if (e <= 0) hh = (uint16_t) sign;
            else if (e >= 0x1F) hh = (uint16_t)(sign | 0x7C00u);
            else hh = (uint16_t)(sign | (e << 10) | (m >> 13));
            ((uint16_t*) dst)[i] = hh;
        }
    }
    out.data = dst;
    out.bytes = bytes;
    out.ne0 = ne0;
    out.ne1 = ne1;
    out.elements = elems;
    out.kind = r.form == Form::F32 ? WeightKind::F32 : (r.form == Form::BF16 ? WeightKind::Bf16InF32 : WeightKind::F16InF32);
    dst += (bytes + 255) & ~(size_t) 255;
    (void) engine_name;
    return true;
}

#if defined(STRATA_QWEN4_35B) && STRATA_QWEN4_35B
// Stage Qwen4's quantized token embedding as the engine's `token_embd.weight`: a contiguous
// [n_vocab, n_embd] BF16 table, which `embed_row`'s Bf16InF32 path gathers by row.  Decoding the whole
// table once at load (~1 GiB of BF16) is what lets the rest of the engine stay unchanged.
//
// Mia v2 ships no trellis/signs pair: its `embed_tokens.weight` is a plain BF16 [n_vocab, n_embd]
// table.  When the trellis pair is absent, that BF16 table is staged straight to the same device
// buffer form below (the default profile's `Xf::Swap` Form::BF16 role, staged in bounded chunks
// instead of through the host arena) and the trellis decode never runs.
bool stage_quant_embedding(Exl3Pack::Impl& im, const ModelGeometry& g, WeightRef& out,
                           std::string& err) {
    const char* signs_name = "model.language_model.embed_tokens.signs";
    const char* trellis_name = "model.language_model.embed_tokens.trellis";
    const char* plain_name = "model.language_model.embed_tokens.weight";
    const StTensor *ts = nullptr, *tt = nullptr, *tp = nullptr;
    const uint8_t* signs_raw = im.raw_data(signs_name, &ts);
    const uint8_t* trellis_raw = im.raw_data(trellis_name, &tt);
    if (!signs_raw || !trellis_raw) {
        const uint8_t* plain_raw = im.raw_data(plain_name, &tp);
        if (!plain_raw || !tp) {
            err = "exl3: quantized embedding needs F16 .signs [groups, group_dim] and I16 .trellis [n_vocab, words], or a plain BF16 embed_tokens.weight";
            return false;
        }
        if (tp->shape.size() != 2 || tp->dtype != "BF16" || tp->shape[0] != g.n_vocab ||
            tp->shape[1] != g.n_embd) {
            err = "exl3: plain BF16 embedding has unexpected dtype/shape (want BF16 [n_vocab, n_embd])";
            return false;
        }
        const int64_t n_rows = tp->shape[0], n_embd = tp->shape[1];
        const size_t total = (size_t) n_rows * (size_t) n_embd;
        uint8_t* const dev = (uint8_t*) im.alloc(total * 2);
        const size_t chunk = 1024;  // rows per upload, as in the trellis path below
        for (int64_t r0 = 0; r0 < n_rows; r0 += (int64_t) chunk) {
            const size_t nr = (size_t) std::min<int64_t>((int64_t) chunk, n_rows - r0);
            if (cudaMemcpy(dev + (size_t) r0 * (size_t) n_embd * 2,
                           plain_raw + (size_t) r0 * (size_t) n_embd * 2, nr * (size_t) n_embd * 2,
                           cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "exl3: plain BF16 embedding upload failed";
                return false;
            }
        }
        out.data = dev;
        out.bytes = total * 2;
        out.ne0 = n_embd;
        out.ne1 = n_rows;
        out.elements = (int64_t) total;
        out.kind = WeightKind::Bf16InF32;
        return true;
    }
    if (!ts || !tt || ts->shape.size() != 2 || tt->shape.size() != 2) {
        err = "exl3: quantized embedding needs F16 .signs [groups, group_dim] and I16 .trellis [n_vocab, words]";
        return false;
    }
    (void) signs_raw;
    if (ts->dtype != "F16" || tt->dtype != "I16") {
        err = "exl3: quantized embedding has unexpected dtypes " + ts->dtype + "/" + tt->dtype;
        return false;
    }
    const int64_t n_rows = tt->shape[0], row_words = tt->shape[1];
    const int groups = (int) ts->shape[0], group_dim = (int) ts->shape[1];
    const int n_embd = (int) g.n_embd;
    if (groups <= 0 || group_dim <= 0 || (group_dim & (group_dim - 1)) != 0 || row_words <= 0 ||
        row_words % groups != 0 || n_rows != g.n_vocab || n_embd <= 0 || n_embd > groups * group_dim) {
        err = "exl3: quantized embedding shape mismatch (signs/trellis vs geometry)";
        return false;
    }
    const int words = (int)(row_words / groups);
    const int K = (words - 1) * 16 / group_dim;
    if (K < 1 || K > 8 || words != 1 + group_dim * K / 16 || (group_dim * K) % 16 != 0) {
        err = "exl3: quantized embedding ring geometry is invalid (K, words per group)";
        return false;
    }
    std::vector<float> signs((size_t) groups * (size_t) group_dim);
    const uint16_t* sh = (const uint16_t*) signs_raw;
    for (size_t i = 0; i < signs.size(); ++i) signs[i] = f16_to_f32(sh[i]);
    const std::vector<uint16_t> lut = mul1_lut();

    const size_t total = (size_t) n_rows * (size_t) n_embd;
    // Stage straight to device in bounded host chunks: a ~1.7 GiB pageable host arena makes ROCm's hipMemcpy
    // fault on this RDNA4 stack, while small pinned/pageable chunks copy reliably.
    uint8_t* const dev = (uint8_t*) im.alloc(total * 2);
    const size_t chunk = 1024;                       // 1024 * 2048 values = 4 MiB of BF16 on the wire
    std::vector<float> decoded(chunk * (size_t) n_embd);
    std::vector<uint16_t> bf16(chunk * (size_t) n_embd);
    const uint16_t* packed = (const uint16_t*) trellis_raw;
    if (std::getenv("STRATA_EXL3_DEBUG_BUILD") != nullptr) {
        uint8_t tiny[16] = {};
        std::fprintf(stderr, "exl3dbg: tiny copy test\n");
        if (cudaMemcpy(dev, tiny, sizeof tiny, cudaMemcpyHostToDevice) != cudaSuccess)
            std::fprintf(stderr, "exl3dbg: tiny copy failed\n");
        std::fprintf(stderr, "exl3dbg: tiny copy ok\n");
    }
    for (int64_t r0 = 0; r0 < n_rows; r0 += (int64_t) chunk) {
        const size_t nr = (size_t) std::min<int64_t>((int64_t) chunk, n_rows - r0);
        decode_embedding_rows(lut.data(), packed, (int) row_words, signs.data(), groups, group_dim, K,
                              n_embd, r0, (int64_t) nr, decoded.data());
        for (size_t i = 0; i < nr * (size_t) n_embd; ++i) bf16[i] = f32_to_bf16(decoded[i]);
        if (std::getenv("STRATA_EXL3_DEBUG_BUILD") != nullptr && (r0 % (32768)) == 0)
            std::fprintf(stderr, "exl3dbg: emb chunk r0=%lld dev=%p src=%p bytes=%zu\n", (long long) r0,
                         (void*) (dev + (size_t) r0 * (size_t) n_embd * 2), (void*) bf16.data(),
                         nr * (size_t) n_embd * 2);
        if (cudaMemcpy(dev + (size_t) r0 * (size_t) n_embd * 2, bf16.data(), nr * (size_t) n_embd * 2,
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "exl3: quantized embedding upload failed";
            return false;
        }
    }
    out.data = dev;
    out.bytes = total * 2;
    out.ne0 = n_embd;
    out.ne1 = n_rows;
    out.elements = (int64_t) total;
    out.kind = WeightKind::Bf16InF32;
    return true;
}
#endif  // STRATA_QWEN4_35B

// Upload one EXL3 linear and attach an Exl3Mat.
bool stage_exl3(Exl3Pack::Impl& im, const RoleSpec& r, const ModelGeometry& g, const std::string& hf_base,
                const std::string& engine_name, WeightTable& wt, std::string& err, uint64_t& bytes_out) {
    if (!im.model.has(hf_base)) { err = "exl3: no EXL3 linear " + hf_base; return false; }
    Exl3Linear L;
    try { L = im.linear_tracked(hf_base); } catch (const std::exception& e) { err = e.what(); return false; }
    const int words = L.words();
    int nj = L.nj;
    const uint16_t* svh = L.svh;
    uint16_t* d_trellis = nullptr; uint16_t* d_suh = nullptr; uint16_t* d_svh = nullptr;
    if (r.xf == Xf::SplitQ || r.xf == Xf::SplitK) {
        // index_qk_proj: out 640 = q(512, nj=32) | k(128, nj=8).  Repack the trellis (stride nj changes).
        const bool q = r.xf == Xf::SplitQ;
        const int nj_new = q ? L.nj * 4 / 5 : L.nj / 5;   // 40 -> 32 / 8
        const int j0 = q ? 0 : nj_new * 4;
        d_trellis = (uint16_t*) im.alloc((size_t) L.ki * nj_new * words * 2);
        std::vector<uint16_t> tmp((size_t) L.ki * nj_new * words);
        for (int i = 0; i < L.ki; ++i)
            for (int j = 0; j < nj_new; ++j)
                std::memcpy(&tmp[((size_t) i * nj_new + j) * words], L.trellis + ((size_t) i * L.nj + j0 + j) * words, (size_t) words * 2);
        (void) cudaMemcpy(d_trellis, tmp.data(), tmp.size() * 2, cudaMemcpyHostToDevice);
        d_suh = (uint16_t*) im.alloc((size_t) L.in() * 2);
        (void) cudaMemcpy(d_suh, L.suh, (size_t) L.in() * 2, cudaMemcpyHostToDevice);
        d_svh = (uint16_t*) im.alloc((size_t) nj_new * 16 * 2);
        (void) cudaMemcpy(d_svh, svh + (size_t) j0 * 16, (size_t) nj_new * 16 * 2, cudaMemcpyHostToDevice);
        nj = nj_new;
        svh = d_svh;
    } else {
        // host copies, permuted where the converter reorders: the trellis carries the weights, so the
        // reorder is done on it, at whole 16-row tiles (a v head is 128 = 8 tiles, so a head boundary is
        // always a tile boundary).
        std::vector<uint16_t> h_trellis(L.trellis, L.trellis + (size_t) L.ki * L.nj * words);
        std::vector<uint16_t> h_suh(L.suh, L.suh + (size_t) L.in());
        std::vector<uint16_t> h_svh(L.svh, L.svh + (size_t) L.out());
        const int64_t n_k = g.ssm_k_heads, n_v = g.ssm_v_heads, v_per_k = n_v / n_k;
        const int64_t tiles_per_head = g.ssm_state_size / 16;
        if (r.vr == Vr::Out || r.vr == Vr::OutV) {
            // the output dim: `Vr::OutV` keeps q and k as stored and moves only the v tiles after them
            const int64_t j0 = r.vr == Vr::OutV ? (g.ssm_conv_channels - g.ssm_value_dim) / 16 : 0;
            for (int i = 0; i < L.ki; ++i)
                reorder_v_blocks(h_trellis.data() + (size_t) i * L.nj * words, j0 * words, n_v,
                                 tiles_per_head * words, n_k, v_per_k);
            reorder_v_blocks(h_svh.data(), j0 * 16, n_v, g.ssm_state_size, n_k, v_per_k);
        } else if (r.vr == Vr::In) {
            // the input dim: whole groups of `tiles_per_head` i-tiles, and the input scales
            reorder_v_blocks(h_trellis.data(), 0, n_v, tiles_per_head * (int64_t) L.nj * words, n_k, v_per_k);
            reorder_v_blocks(h_suh.data(), 0, n_v, g.ssm_state_size, n_k, v_per_k);
        } else if (r.vr != Vr::None) {
            err = engine_name + ": this role's v reorder is not implemented for an EXL3 linear";
            return false;
        }
        d_trellis = (uint16_t*) im.alloc((size_t) L.ki * L.nj * words * 2);
        d_suh = (uint16_t*) im.alloc((size_t) L.in() * 2);
        d_svh = (uint16_t*) im.alloc((size_t) L.out() * 2);
        (void) cudaMemcpy(d_trellis, h_trellis.data(), h_trellis.size() * 2, cudaMemcpyHostToDevice);
        (void) cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * 2, cudaMemcpyHostToDevice);
        (void) cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * 2, cudaMemcpyHostToDevice);
    }
    bytes_out += (uint64_t) L.ki * nj * words * 2 + (uint64_t) L.in() * 2 + (uint64_t) nj * 16 * 2;
    auto* m = new strata::kernels::Exl3Mat;
    m->trellis = d_trellis; m->suh = d_suh; m->svh = d_svh;
    m->ki = L.ki; m->nj = nj; m->bits = L.bits; m->frac = L.frac; m->cb = L.cb;
    WeightRef w;
    w.exl3 = m;
    w.ne0 = L.in();
    w.ne1 = nj * 16;
    w.elements = (int64_t) L.in() * nj * 16;
    w.kind = WeightKind::Verbatim;
    wt.set(engine_name, w);
    return true;
}

}  // namespace

// ================================ the dense linears: a ggml block quant, made at load ================================
//
// **A TRELLIS WEIGHT COSTS ABOUT TWO LOADS AND ELEVEN ALU OPS TO DECODE; A GGML BLOCK QUANT'S `vec_dot` COSTS
// ABOUT ONE LOAD PER FOUR OR FIVE WEIGHTS.**  Measured on the W7800, a 2560x10240 dense linear: the EXL3
// decode-GEMV kernel 106.8 us against the native Q8_0 MMVQ kernel's 31.8 us, 3.4x.  The dense linears are
// 2117 MiB of the model; as Q8_0 they are ~3.7 GiB, which the expert cache pays for (measured: 24.57 GiB free
// -> 289 slots/layer against 311 at 5 bits), and the dense GEMV is still ~3x faster.
//
// **Q8_0, NOT A 5-BIT BLOCK QUANT.**  The trellis decode's values are ALREADY quantized (a 10-bit code per
// weight), and a 5-bit block quant on top of them measures a 4% round-trip error - enough to turn the model
// into "surface表面的表面的" (measured).  Q8_0's round-trip error is 0.65% (measured, the same way).
//
// **THE REQUANTIZATION STREAMS THROUGH SMALL BUFFERS.**  Holding a whole matrix on the host (7 GB of fp16 for
// the model, one tensor at a time) leaves that much anonymous dirty memory behind, and the kernel evicts the
// model's page cache to make room for it: measured, the expert reads then came off the SATA SSD - 1132 MiB of
// disk reads for 8 tokens, ~500 ms/token of uploads against 14-27 ms.  A row chunk per worker keeps the host
// footprint at a couple of MiB per worker and leaves the cache alone.
//
// **THE V-HEAD REORDER IS PART OF THE WEIGHT.**  The GDN's v projections are staged with their v heads permuted
// - `stage_exl3` reorders the trellis and the scales, and the activations are permuted to match.  A
// requantized copy has to carry the SAME permutation or its rows are in the wrong order: measured, every GDN
// v role (attn_qkv, attn_gate, ssm_out - `Vr::OutV`/`Out`/`In`) then answers nonsense ("surface表面的表面的"),
// while the QSA roles (`Vr::None`) are correct.  The host copies below are the same code `stage_exl3` runs, so
// the two paths cannot drift.
//
// The routed EXPERTS stay EXL3: 45 GB of trellis streamed per token, where the decode's cost is amortized
// against the read and nothing else could hold them.
bool stage_exl3_requantized(Exl3Pack::Impl& im, const RoleSpec& r, const ModelGeometry& g, const std::string& hf_base,
                            const std::string& engine_name, WeightTable& wt, std::string& err, uint64_t& bytes_out,
                            void* q8_scratch) {
    Exl3Linear L;
    try { L = im.linear_tracked(hf_base); } catch (const std::exception& e) { err = e.what(); return false; }
    const int n_in = L.in(), n_out = L.out();
    const int words = L.words();
    auto fail = [&](const char* what, cudaError_t e) {
        err = std::string("exl3: ") + engine_name + ": " + what + ": " + cudaGetErrorString(e);
        return false;
    };
    uint16_t *d_tr = nullptr, *d_suh = nullptr, *d_svh = nullptr, *d_w = nullptr, *d_wt = nullptr, *d_q = nullptr;
    auto alloc = [&](uint16_t** p, size_t bytes) {
        try { *p = (uint16_t*) im.alloc(bytes); } catch (const std::exception& e) { err = e.what(); return false; }
        return true;
    };
    if (!alloc(&d_tr, (size_t) L.ki * L.nj * words * 2) || !alloc(&d_suh, (size_t) n_in * 2) ||
        !alloc(&d_svh, (size_t) n_out * 2) || !alloc(&d_w, (size_t) n_in * n_out * 2) ||
        !alloc(&d_wt, (size_t) n_in * n_out * 2)) return false;
    const uint16_t* up_trellis = L.trellis;
    const uint16_t* up_suh = L.suh;
    const uint16_t* up_svh = L.svh;
    std::vector<uint16_t> h_trellis, h_suh, h_svh;
    if (r.vr != Vr::None) {
        h_trellis.assign(L.trellis, L.trellis + (size_t) L.ki * L.nj * words);
        h_suh.assign(L.suh, L.suh + (size_t) n_in);
        h_svh.assign(L.svh, L.svh + (size_t) n_out);
        const int64_t n_k = g.ssm_k_heads, n_v = g.ssm_v_heads, v_per_k = n_v / n_k;
        const int64_t tiles_per_head = g.ssm_state_size / 16;
        if (r.vr == Vr::Out || r.vr == Vr::OutV) {
            const int64_t j0 = r.vr == Vr::OutV ? (g.ssm_conv_channels - g.ssm_value_dim) / 16 : 0;
            for (int i = 0; i < L.ki; ++i)
                reorder_v_blocks(h_trellis.data() + (size_t) i * L.nj * words, j0 * words, n_v,
                                 tiles_per_head * words, n_k, v_per_k);
            reorder_v_blocks(h_svh.data(), j0 * 16, n_v, g.ssm_state_size, n_k, v_per_k);
        } else if (r.vr == Vr::In) {
            reorder_v_blocks(h_trellis.data(), 0, n_v, tiles_per_head * (int64_t) L.nj * words, n_k, v_per_k);
            reorder_v_blocks(h_suh.data(), 0, n_v, g.ssm_state_size, n_k, v_per_k);
        } else {
            err = "exl3: " + engine_name + ": this role's v reorder is not implemented for a requantized linear";
            return false;
        }
        up_trellis = h_trellis.data(); up_suh = h_suh.data(); up_svh = h_svh.data();
    }
    if (cudaMemcpy(d_tr, up_trellis, (size_t) L.ki * L.nj * words * 2, cudaMemcpyHostToDevice) != cudaSuccess)
        return fail("trellis upload", cudaGetLastError());
    if (cudaMemcpy(d_suh, up_suh, (size_t) n_in * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_svh, up_svh, (size_t) n_out * 2, cudaMemcpyHostToDevice) != cudaSuccess)
        return fail("scale upload", cudaGetLastError());
    strata::kernels::exl3_reconstruct_weight(d_tr, L.ki, L.nj, L.bits, L.cb, d_suh, d_svh, d_w, nullptr, L.frac);
    // **THE RECONSTRUCT HANDS BACK [in][out]; A BLOCK QUANT STORES A ROW OF `n_in` PER OUTPUT.**  So the
    // weight is transposed on the GPU (a 32x32 tiled kernel) before it is downloaded and quantized.
    strata::kernels::exl3_transpose_f16(d_w, d_wt, n_in, n_out, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) return fail("reconstruct", cudaGetLastError());
    (void) cudaFree(d_tr); (void) cudaFree(d_suh); (void) cudaFree(d_svh);
    // **THE UNTRANSPOSED COPY IS DONE WITH THE TRANSPOSE.**  It was not freed, and it is the same size as the
    // matrix: 301 dense projections leaked ~7 GiB of VRAM, which the expert cache then could not have.  It
    // cost 78 slots per layer (measured: 216 slots/layer at 18.5 GiB free against 294 at 25.3 GiB).
    (void) cudaFree(d_w); d_w = nullptr;

    const ggml_type qtype = GGML_TYPE_Q8_0;
    const size_t row_bytes = ggml_row_size(qtype, n_in);
    if (!alloc(&d_q, row_bytes * (size_t) n_out)) return false;
    const int chunk = 32;
    std::atomic<int> next_row{0};
    const unsigned hw_threads = std::max(1u, std::thread::hardware_concurrency());
    const char* nw_env = std::getenv("STRATA_EXL3_QUANT_THREADS");
    const int n_workers = nw_env != nullptr ? std::max(1, std::atoi(nw_env)) : (int) std::min<unsigned>(hw_threads, 8u);
    std::string werr;
    auto worker = [&] {
        std::vector<uint16_t> h16((size_t) chunk * (size_t) n_in);
        std::vector<float> f32((size_t) chunk * (size_t) n_in);
        std::vector<uint8_t> q((size_t) chunk * row_bytes);
        for (;;) {
            const int r0 = next_row.fetch_add(chunk);
            if (r0 >= n_out) break;
            const int nr = std::min(chunk, n_out - r0);
            const size_t elems = (size_t) nr * (size_t) n_in;
            if (cudaMemcpy(h16.data(), d_wt + (size_t) r0 * (size_t) n_in, elems * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
                werr = "reconstruct download: " + std::string(cudaGetErrorString(cudaGetLastError()));
                return;
            }
            for (size_t i = 0; i < elems; ++i) f32[i] = f16_to_f32(h16[i]);
            // These buffers contain only this chunk. Quantize from row zero rather than forming
            // pointers before their allocations to cancel ggml_quantize_chunk's own row offset.
            ggml_quantize_chunk(qtype, f32.data(), q.data(), 0, nr, n_in, nullptr);
            if (std::getenv("STRATA_EXL3_Q5_CHECK") != nullptr && r0 == 0) {
                // round trip: dequantize what we just quantized and compare with the source
                std::vector<float> back(elems);
                ggml_get_type_traits(qtype)->to_float(q.data(), back.data(), (int64_t) elems);
                double num = 0, den = 0;
                for (size_t i = 0; i < elems; ++i) { const double d = (double) back[i] - f32[i]; num += d * d; den += (double) f32[i] * f32[i]; }
                std::fprintf(stderr, "exl3 q8 check %s: rel %.3e (first row, %zu elems)\n", engine_name.c_str(),
                             std::sqrt(num / (den + 1e-30)), elems);
            }
            if (cudaMemcpy((uint8_t*) d_q + (size_t) r0 * row_bytes, q.data(), (size_t) nr * row_bytes,
                           cudaMemcpyHostToDevice) != cudaSuccess) {
                werr = "quantized upload: " + std::string(cudaGetErrorString(cudaGetLastError()));
                return;
            }
        }
    };
    {
        std::vector<std::thread> pool;
        pool.reserve((size_t) n_workers - 1);
        for (int i = 0; i < n_workers - 1; ++i) pool.emplace_back(worker);
        worker();
        for (std::thread& t : pool) t.join();
    }
    if (!werr.empty()) { err = "exl3: " + engine_name + ": " + werr; return false; }
    (void) cudaFree(d_wt);

    WeightRef w;
    w.native_data = d_q;
    w.native_type = (int) qtype;
    w.native_q8_1 = q8_scratch;
    w.ne0 = n_in;
    w.ne1 = n_out;
    w.elements = (int64_t) n_in * (int64_t) n_out;
    w.kind = WeightKind::Verbatim;
    wt.set(engine_name, w);
    bytes_out += row_bytes * (size_t) n_out;
    return true;
}

bool Exl3Pack::build(WeightTable& wt, std::string& err, void* stream, int layer_lo, int layer_hi) {
    (void) stream;
    Impl& im = *impl_;
    try {
        int device = -1;
        const int64_t n_layers = kCompiledGeometry.n_layers;   // 40 under STRATA_QWEN4_35B, else 48
        if (layer_lo < 0 || layer_lo >= layer_hi || layer_hi > n_layers || !im.dev_allocs.empty() ||
            cudaGetDevice(&device) != cudaSuccess || device != im.device) {
            err = "exl3: invalid layer range, repeated build or device mismatch"; return false;
        }
        // All shape-dependent staging (v-head reorders, indexer split, check_all) uses the same geometry
        // the kernels were compiled for.  kCompiledGeometry is the default Qwen3.8 shape in the default
        // build, so this does not change a single byte there.
        const ModelGeometry& g = kCompiledGeometry;
        // ---- size the non-EXL3 arena by walking the roles once (all staged tensors), then upload.
        struct Staged { const RoleSpec* r; std::string hf, engine; bool quant_emb; };
        std::vector<Staged> staged;
        auto add = [&](const RoleSpec& r, const std::string& hf, const std::string& engine) {
            staged.push_back({&r, hf, engine, r.quant_emb});
        };
        for (const RoleSpec& r : kGlobal)
            if (!r.exl3) add(r, r.hf, r.engine);
        for (int layer = layer_lo; layer < layer_hi; ++layer) {
            const bool qsa = layer % g.qsa_interval == g.qsa_interval - 1;
            auto for_each = [&](const RoleSpec* arr, size_t n) {
                for (size_t i = 0; i < n; ++i) {
                    const RoleSpec& r = arr[i];
                    if (r.qsa_only && !qsa) continue;
                    if (r.gdn_only && qsa) continue;
                    if (r.exl3) continue;
                    std::string eng = "blk." + std::to_string(layer) + "." + r.engine;
                    add(r, kLayerPrefix + std::to_string(layer) + "." + r.hf, eng);
                }
            };
            for_each(kCommon, sizeof kCommon / sizeof kCommon[0]);
            for_each(qsa ? kQsa : kGdn, qsa ? sizeof kQsa / sizeof kQsa[0] : sizeof kGdn / sizeof kGdn[0]);
        }
        for (const RoleSpec& r : kPle) if (!r.exl3) add(r, r.hf, r.engine);

        uint64_t need = 0;
        for (const Staged& s : staged) {
#if defined(STRATA_QWEN4_35B) && STRATA_QWEN4_35B
            if (s.quant_emb) {
                // The embedding is staged straight to its own device buffer in bounded chunks.
                continue;
            }
#endif
            if (s.r->deq) {   // reconstructed to BF16 [in, out]
                Exl3Linear L = im.linear_tracked(s.hf);
                const uint64_t oc = s.r->xf == Xf::SplitQ ? L.out() * 4 / 5 : L.out() / 5;
                const uint64_t bytes = (uint64_t) L.in() * oc * 2;
                need += (bytes + 255) & ~(uint64_t) 255;
                continue;
            }
            const StTensor* t = nullptr; im.raw_data(s.hf, &t);
            if (!t) { err = "exl3: missing tensor " + s.hf; return false; }
            const uint64_t bytes = t->nelem() * (s.r->form == Form::F32 ? 4 : 2);
            need += (bytes + 255) & ~(uint64_t) 255;
        }
        const bool dbg_build = std::getenv("STRATA_EXL3_DEBUG_BUILD") != nullptr;
        if (dbg_build) std::fprintf(stderr, "exl3dbg: staged %zu roles, need %.1f MiB\n", staged.size(), need / 1048576.0);
        std::vector<uint8_t> host_arena((size_t) need);
        uint8_t* dst = host_arena.data();
        std::vector<std::pair<std::string, uint64_t>> placed;
        for (const Staged& s : staged) {
            WeightRef w;
            if (dbg_build && (placed.size() % 100) == 0)
                std::fprintf(stderr, "exl3dbg: stage %zu %s\n", placed.size(), s.engine.c_str());
#if defined(STRATA_QWEN4_35B) && STRATA_QWEN4_35B
            if (s.quant_emb) {
                if (!stage_quant_embedding(im, g, w, err)) return false;
            } else
#endif
            if (!stage_role(im, *s.r, g, s.hf, s.engine, dst, w, err)) return false;
            if (!s.quant_emb)
                placed.emplace_back(s.engine, (uint64_t) ((const uint8_t*) w.data - host_arena.data()));
            if (!s.quant_emb) w.data = nullptr;   // filled in after the upload
            wt.set(s.engine, w);
        }
        if (dbg_build) std::fprintf(stderr, "exl3dbg: staging done, allocating %.1f MiB arena\n", need / 1048576.0);
        uint8_t* arena = (uint8_t*) im.alloc((size_t) need);
        arena_bytes_ = need;
        if (dbg_build) std::fprintf(stderr, "exl3dbg: arena=%p, uploading\n", (void*) arena);
        // ROCm's hipMemcpy can fault on a single >1 GiB host-pageable source (the Qwen4 embedding makes this
        // arena 1.7 GiB).  Bounded chunks copy the same bytes and stay within the driver's staging path.
        const size_t copy_chunk = 4u << 10;
        for (size_t off = 0; off < need;) {
            const size_t n = std::min(copy_chunk, (size_t) need - off);
            if (dbg_build && (off % (256u << 20)) == 0)
                std::fprintf(stderr, "exl3dbg: copy off=%zu n=%zu src=%p dst=%p\n", off, n,
                             (void*) (host_arena.data() + off), (void*) (arena + off));
            if (cudaMemcpy(arena + off, host_arena.data() + off, n, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "exl3: arena upload failed"; return false;
            }
            off += n;
        }
        for (const auto& p : placed) {
            WeightRef w = *wt.find(p.first);
            w.data = arena + p.second;
            wt.set(p.first, w);
        }

        if (dbg_build) std::fprintf(stderr, "exl3dbg: arena uploaded\n");
        // ---- the dense linears: requantized to a block quant and served by native_mmvq (see above).
        // STRATA_EXL3_DENSE=exl3 keeps the trellis decode instead; STRATA_EXL3_DENSE=only:<role>[,...]
        // requantizes just those roles (a bisect aid).  Both are A/B arms, and the way back if a machine
        // prefers the trellis.  The q8_1 scratch is shared: the projections are serialized, as in NativeDense.
        const char* dense_env = std::getenv("STRATA_EXL3_DENSE");
        const std::string dense_only = dense_env != nullptr && std::strncmp(dense_env, "only:", 5) == 0 ? dense_env + 5 : "";
        const bool dense_q5 = !(dense_env != nullptr && std::strcmp(dense_env, "exl3") == 0);
        auto use_q5 = [&](const RoleSpec& r) {
            if (!dense_q5 || r.xf != Xf::Id) return false;   // the split (indexer) roles keep the trellis
            if (dense_only.empty()) return true;
            return dense_only.find(r.engine) != std::string::npos;
        };
        void* q8_scratch = nullptr;
        {
            int64_t max_in = 0;
            for (const RoleSpec& r : kGlobal)
                if (r.exl3) { try { max_in = std::max(max_in, (int64_t) im.linear_tracked(r.hf).in()); } catch (...) {} }
            for (int layer = layer_lo; layer < layer_hi; ++layer) {
                const bool qsa = layer % g.qsa_interval == g.qsa_interval - 1;
                auto scan = [&](const RoleSpec* arr, size_t n) {
                    for (size_t i = 0; i < n; ++i) {
                        const RoleSpec& r = arr[i];
                        if (!r.exl3 || (r.qsa_only && !qsa) || (r.gdn_only && qsa)) continue;
                        try { max_in = std::max(max_in, (int64_t) im.linear_tracked(kLayerPrefix + std::to_string(layer) + "." + r.hf).in()); } catch (...) {}
                    }
                };
                scan(kCommon, sizeof kCommon / sizeof kCommon[0]);
                scan(qsa ? kQsa : kGdn, qsa ? sizeof kQsa / sizeof kQsa[0] : sizeof kGdn / sizeof kGdn[0]);
            }
            q8_scratch = im.alloc((size_t) strata::kernels::native_q8_1_bytes((int) max_in));
            if (std::getenv("STRATA_EXL3_DEBUG") != nullptr)
                std::fprintf(stderr, "exl3 dense: q8_1 scratch for max_in=%lld (%zu bytes)\n", (long long) max_in,
                             (size_t) strata::kernels::native_q8_1_bytes((int) max_in));
        }
        if (dbg_build) std::fprintf(stderr, "exl3dbg: global EXL3 roles start\n");
        for (const RoleSpec& r : kGlobal)
            if (r.exl3 && !(use_q5(r) ? stage_exl3_requantized(im, r, g, r.hf, r.engine, wt, err, exl3_bytes_, q8_scratch)
                                      : stage_exl3(im, r, g, r.hf, r.engine, wt, err, exl3_bytes_))) return false;
        if (dbg_build) std::fprintf(stderr, "exl3dbg: layer EXL3 roles start (%d..%d)\n", layer_lo, layer_hi);
        for (int layer = layer_lo; layer < layer_hi; ++layer) {
            if (dbg_build) std::fprintf(stderr, "exl3dbg: layer %d\n", layer);
            const bool qsa = layer % g.qsa_interval == g.qsa_interval - 1;
            auto for_each = [&](const RoleSpec* arr, size_t n) -> bool {
                for (size_t i = 0; i < n; ++i) {
                    const RoleSpec& r = arr[i];
                    if (!r.exl3) continue;
                    if (r.qsa_only && !qsa) continue;
                    if (r.gdn_only && qsa) continue;
                    std::string eng = "blk." + std::to_string(layer) + "." + r.engine;
                    if (!(use_q5(r) ? stage_exl3_requantized(im, r, g, kLayerPrefix + std::to_string(layer) + "." + r.hf,
                                                             eng, wt, err, exl3_bytes_, q8_scratch)
                                    : stage_exl3(im, r, g, kLayerPrefix + std::to_string(layer) + "." + r.hf, eng, wt,
                                                 err, exl3_bytes_)))
                        return false;
                }
                return true;
            };
            if (!for_each(kCommon, sizeof kCommon / sizeof kCommon[0])) return false;
            if (!for_each(qsa ? kQsa : kGdn, qsa ? sizeof kQsa / sizeof kQsa[0] : sizeof kGdn / sizeof kGdn[0]))
                return false;
        }

        // ---- validate against the engine's own shape contract
        if (dbg_build) std::fprintf(stderr, "exl3dbg: shape checks start\n");
        if (layer_lo == 0 && layer_hi == n_layers) {
            if (!check_all(wt, g, err)) return false;
        } else for (int layer = layer_lo; layer < layer_hi; ++layer)
            if (!check_layer(wt, g, layer, err)) return false;
        LoadReport rep;
        rep.tensors = wt.all().size();
        rep.arena_bytes = arena_bytes_ + exl3_bytes_;
        wt.finish(rep);
        return true;
    } catch (const std::exception& e) {
        err = std::string("exl3: ") + e.what();
        return false;
    }
}

uint64_t Exl3Pack::release_host_pages(std::string& note) {
#if defined(_WIN32)
    note = "POSIX only";
    return 0;
#else
    // Unmap first: a clean page that is still mapped survives POSIX_FADV_DONTNEED (the same reason
    // GGUF's #1250 cache drop madvises before it fadvises).  Both mapping sets the pack used go; the
    // expert stream holds its own, separate mappings of the expert tensors and is untouched.
    impl_->shards.clear();
    impl_->model.close_shards();
    if (impl_->touched_.empty()) { note = "nothing was read"; return 0; }
    std::sort(impl_->touched_.begin(), impl_->touched_.end());
    const long ps = ::sysconf(_SC_PAGESIZE);
    const uint64_t page = ps > 0 ? (uint64_t) ps : 4096;
    // Inward page alignment per range: the head page of the first dense tensor and the tail page of
    // the last can be shared with a NEIGHBOUR's bytes in the file, and a neighbour can be an expert
    // tensor - a shared page is left alone (ArenaExpertSource::release takes the same care).  Ranges
    // that end up touching are merged so one shard is fadvise'd in few calls.
    struct Range { std::string path; uint64_t begin, end; };
    std::vector<Range> ranges;
    for (const auto& [path, b, e] : impl_->touched_) {
        const uint64_t ab = (b + page - 1) & ~(page - 1), ae = e & ~(page - 1);
        if (ae <= ab) continue;
        if (!ranges.empty() && ranges.back().path == path && ranges.back().end == ab)
            ranges.back().end = ae;   // dense tensors packed back to back in the shard
        else ranges.push_back({path, ab, ae});
    }
    uint64_t dropped = 0;
    int64_t shard_count = 0;
    std::string cur_path;
    int fd = -1;
    for (const Range& r : ranges) {
        if (r.path != cur_path) {
            if (fd >= 0) ::close(fd);
            cur_path = r.path;
            fd = ::open(cur_path.c_str(), O_RDONLY);
            ++shard_count;
        }
        if (fd < 0) continue;
        if (::posix_fadvise(fd, (off_t) r.begin, (off_t) (r.end - r.begin), POSIX_FADV_DONTNEED) == 0)
            dropped += r.end - r.begin;
    }
    if (fd >= 0) ::close(fd);
    note = std::to_string(ranges.size()) + " ranges over " + std::to_string(shard_count) + " shards";
    return dropped;
#endif
}

}  // namespace strata::core
