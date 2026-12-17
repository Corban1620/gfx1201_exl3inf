// include/strata/artifact/model_family.hpp - which model family a GGUF holds, from its general.architecture.
//
// Strata was written for one model (Qwen3.8-Flash-Next, `qwen4exp`).  Qwen3.6-35B-A3B (`qwen35moe`) is a close
// cousin (same tokenizer, the same Gated-DeltaNet + gated-attention 3:1 layer pattern, the same head dims), so the
// reader, the geometry and the layout tables know both.  Qwen4-35B-A3B (`qwen4_moe`) is recognised the same way but
// only runs in a build compiled with STRATA_QWEN4_35B=1 (core/geometry.hpp switches its compiled shape with it).
// The ENGINE runs only the families `model_family_runs` names; a recognised family it does not run yet is refused
// with `model_family_not_supported`, not mis-run.
//
// No dependencies: the GGUF reader (the architecture guard) and the core geometry both include this.
#pragma once

#include <string>

namespace strata {

enum class ModelFamily {
    Unknown = 0,
    Qwen4Exp,    ///< Qwen3.8-Flash-Next and its fine-tunes / pruned variants (Swift 1.5, the Coder)
    Qwen35Moe,   ///< Qwen3.6-35B-A3B (Unsloth's MTP GGUFs): plain pre-norm residual, dense attention, nextn MTP block
    MiMoV2,      ///< Xiaomi MiMo v2.x (EXL3 checkpoints, `model_type: mimo_v2`): softmax attention, SWA hybrid
    Qwen4Moe,    ///< Qwen4-35B-A3B (`model_type: qwen4_moe`, text config `qwen4_moe_text`): opt-in compiled profile
};

inline ModelFamily model_family_from_arch(const std::string& arch) {
    if (arch == "qwen4exp") return ModelFamily::Qwen4Exp;
    if (arch == "qwen35moe") return ModelFamily::Qwen35Moe;
    if (arch == "mimo_v2") return ModelFamily::MiMoV2;
    // The checkpoint declares `model_type: qwen4_moe` at the top level and `qwen4_moe_text` in text_config;
    // either string in general.architecture means the same family.
    if (arch == "qwen4_moe" || arch == "qwen4_moe_text") return ModelFamily::Qwen4Moe;
    return ModelFamily::Unknown;
}

/// The GGUF architecture string (also the metadata key prefix: "<arch>.block_count").
inline const char* model_family_arch(ModelFamily f) {
    switch (f) {
    case ModelFamily::Qwen4Exp:
        return "qwen4exp";
    case ModelFamily::Qwen35Moe:
        return "qwen35moe";
    case ModelFamily::Qwen4Moe:
        return "qwen4_moe";
    default:
        return "";
    }
}

/// The model's name for messages.
inline const char* model_family_title(ModelFamily f) {
    switch (f) {
    case ModelFamily::Qwen4Exp:
        return "Qwen3.8-Flash-Next";
    case ModelFamily::Qwen35Moe:
        return "Qwen3.6-35B-A3B";
    case ModelFamily::MiMoV2:
        return "MiMo v2 (EXL3)";
    case ModelFamily::Qwen4Moe:
        return "Qwen4-35B-A3B";
    default:
        return "an unknown model";
    }
}

/// Whether this binary's engine path runs the family.  Qwen4-35B-A3B is an opt-in compiled profile: the family is
/// always recognised (so it can be refused by name), but it is only run in a build with STRATA_QWEN4_35B=1.  With
/// the macro off this returns exactly what it did before, so the default path stays unchanged.
inline bool model_family_runs(ModelFamily f) {
#if defined(STRATA_QWEN4_35B) && STRATA_QWEN4_35B
    if (f == ModelFamily::Qwen4Moe) return true;
#endif
    return f == ModelFamily::Qwen4Exp;
}

/// The refusal for a recognised family the engine does not run (empty when it runs it).
inline std::string model_family_not_supported(ModelFamily f) {
    if (model_family_runs(f)) return {};
    if (f == ModelFamily::Unknown) return "this is not a model family Strata knows";
    return std::string(model_family_title(f)) + " (architecture '" + model_family_arch(f) +
           "') runs on the NVIDIA (CUDA) and AMD (HIP) builds of Strata; this build does not run it yet (the Intel "
           "Arc / SYCL port is in development). Use a CUDA or HIP build, or a Qwen3.8-Flash-Next model file";
}

}  // namespace strata
