# Qwen4 Strata port — implementation plan

## Design

Opt-in compile profile `STRATA_QWEN4_35B` (CMake option, default OFF). When ON, all compiled geometry
constants and family become Qwen4-35B-A3B's; when OFF the existing Qwen3.8 path stays byte-identical.
One binary per build directory (`strata`), selected by `STRATA_EXL3_ENGINE` in the launcher.

### Qwen4 compiled profile values

| Field | Value |
|---|---|
| family | `Qwen4Moe` (`qwen4_moe`) |
| n_embd / n_layers / qsa_interval | 2048 / 40 / 4 (30 GDN + 10 QSA) |
| ssm_k_heads / ssm_v_heads / state / conv | 16 / 32 / 128 / 4 |
| ssm_conv_channels / ssm_value_dim | 8192 / 4096 |
| n_head / n_head_kv / head_dim / n_rot | 16 / 2 / 256 / 64 |
| indexer q heads / key dim / block / top_k | 4 / 128 / 4 / 2048 |
| hc / hc_lr | 4 / 256 |
| n_expert / used / n_ff / shared FF | 256 / 8 / 512 / 512 |
| PLE layer (0-based) | 1 (HF layer id 2) |
| PLE head dim / table rows / EXL3 ng8 row bytes | 128 / 160003584 / 130 |
| n_mtp_layers | 0 (in-file MTP block ignored in first pass) |

### Runtime data read from the checkpoint

- Geometry from `config.json` (`text_config`) for EXL3 dirs; never trust compiled defaults for a different family.
- PLE hash constants (`head_vocab_sizes`, `head_offsets`, `head_bias`, `layer_multipliers`) from
  `ngram_embedding.safetensors`; the multipliers are unchanged but the ~10M primes are new.
- EXL3 quantized embedding (`embed_tokens.signs` + `.trellis`) decoded into the engine's embedding table.

## File ownership (do not edit files outside your area)

- Agent A: `include/strata/artifact/model_family.hpp`, `include/strata/core/geometry.hpp`,
  `include/strata/core/family_layout.hpp`, `include/strata/artifact/gguf_reader.hpp`, `CMakeLists.txt`.
- Agent B: `include/strata/kernels/ngram.hpp`, `include/strata/kernels/ple.hpp`, `src/kernels/ngram.cpp`,
  `include/strata/core/layer.hpp`, `include/strata/core/verify.hpp`, `src/prefill/prefill.cpp`,
  `tools/exl3/ngram.py`, `tools/exl3/emit_ngram_table.py`.
- Agent C: `src/artifact/exl3_pack.cpp`, `include/strata/artifact/exl3_pack.hpp`,
  `tools/exl3/check_engine_form.py`, `tools/exl3/codebook.py`, `tools/exl3/reconstruct.py`.
- Agent D: `src/kernels/cuda/fused_gr.cu`, `include/strata/kernels/qsa.hpp`,
  `include/strata/kernels/cpu/expert.hpp`, `src/kernels/cuda/exl3.cu`, `src/kernels/cuda/exl3_experts.cu`.
- Integrator (main session): `src/program/generate.cpp`, `serve/server.py`, `tools/run_exl3.py`,
  `tools/strata_experts.py`, `tools/strata_inspect.py`, `setup.py`, build/launch scripts, docs/brain.

## Rules

- No changes to the default OFF path's behaviour or numeric output.
- Build HIP/gfx1201 for the ON profile; report what was and was not verified.
- The drafter port is a later phase; the main model must load and generate first.
