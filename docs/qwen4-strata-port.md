---
description: Requirements and acceptance criteria for Qwen4 support in the Strata EXL3 AMD fork.
read_if: Planning, implementing or verifying Qwen4 model support, KV cache, n-gram streaming, expert offload or drafting.
---

# Qwen4-35B-A3B support in Strata EXL3 AMD fork

## Contract

- Model: `turboderp/Qwen4-35B-A3B-exl3`, revision `4.17bpw_h5_ng8` (EXL3 v1.6.9, `mul1`, `bits 4.17`, `head_bits 5`, `vision_bits 6`, `mtp_bits 4`).
- Architecture: `Qwen4MoeForConditionalGeneration` / `qwen4_moe`. 40 layers: 30 Gated DeltaNet + 10 Qwen Sparse Attention (`full_attention_interval: 4`), 256 routed experts, 8 routed + 1 shared active, 4-branch gated residual (`hc_count: 4`, `hc_lowrank: 256`), PLE/n-gram embedding at layer 2 (`ngram_vocab_size_base: 10,000,000`, `ngram_size: 3`, `heads_per_ngram: 8`).
- Native 1,048,576-token context; this setup targets 131,072 tokens.

## Requirements / invariants

1. The engine must detect `qwen4_moe` and reject unsupported quant formats by name rather than silently producing wrong output.
2. KV cache: 8-bit / fp8-style 128k context. In the fork this is its int8/8-bit KV mode; verify the exact CLI flag before claiming fp8.
3. Memory: n-gram table **streamed from disk** (`ngram_ram: false`); subset of MoE experts kept in system RAM via CPU-expert split. No full 20.8 GB n-gram load into 31 GiB RAM.
4. Drafter: Qwen4 DFlash2. Prefer GGUF `dflash2-Qwen4-35B-A3B-Q8_0.gguf` if the loader supports it; otherwise an EXL3 DFlash2 quant or a locally packed EXL3 from its safetensors.
5. Server binds to 127.0.0.1; do not expose without an API key.
6. Never overwrite or delete existing model files.

## Verified so far (2026-12-05)

- Opt-in profile builds cleanly for `gfx1201`; `strata --families` → `qwen4_moe`.
- Real EXL3 load reads 40-layer/2048/256-expert geometry from `config.json`; pack builds 901 roles; PLE table streams with direct SSD reads; resident RAM arena stages ~8.3 GiB of experts.
- Engine reaches `READY` at 4096 context with `--kv int8`, `--spec 4`, `--ple-io direct`. Full-resident mode
  (`--resident all`, ~20 GB of experts in RAM) cannot fit 31 GiB; the working config uses
  `--resident 0 --expert-ram-cache 2048` for partial weight offload to RAM.
- HTTP smoke test passed at 4096: `/v1/models` lists `qwen4-35b-a3b`; a chat completion returned a coherent answer
  (29 prompt tokens, 12 generated tokens).
- Qwen4's chat template uses a non-Jinja `{% generation %}` tag; the pack copy has those two tags stripped
  (original saved as `chat_template.jinja.qwen4-orig`) so `serve/server.py` can compile it.
- Blockers solved on the way: ROCm 10.1 `hipStreamCreateWithFlags` alignment bug (LD_PRELOAD 64-byte-aligned new), `HIP_VISIBLE_DEVICES=0` crash, 1.7 GiB pageable arena copy, and remaining geometry pins in prefill/verify.

## Acceptance criteria — result

- Clean HIP build for `gfx1201` — **verified**.
- `--dry-run` / config validation — **verified**.
- READY at 131072 context with 8-bit KV, n-gram streamed from SSD, 2 GiB host-RAM expert cache — **verified**.
- `/v1/models` reports `n_ctx: 131072`; `/v1/chat/completions` returns a coherent answer — **verified**.
- Drafter — **verified**: ported Strata's DFlash2 loader/kernels to Qwen4 geometry, added a BF16 linear path
  (using `df2_f16_gemv`) so the local RadixArk BF16 checkpoint works without EXL3 conversion, and changed tap
  capture to the GatedResidual collapsed state. At 131072 context the API smoke test reports
  `draft_n: 11`, `draft_n_accepted: 6` (~31 tok/s on the short prompt). The requested GGUF stays unusable
  (llama.cpp-only); the NVFP4 pack is Blackwell/veloGB10-only.
