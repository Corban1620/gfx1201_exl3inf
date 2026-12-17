# Operator Instructions

## Purpose

Make `turboderp/Qwen4-35B-A3B-exl3` branch `4.17bpw_h5_ng8` run locally on this machine with 128k context, fp8/8-bit KV cache, CPU/RAM offload of some weights, and an n-gram table streamed from disk. Also wire up a Qwen4 DFlash2 speculative drafter.

## Essential working context

- Host: Linux, Intel i7-14700KF (20 cores / 28 threads, AVX2 + AVX-VNNI, **no AVX-512**), 31 GiB RAM (~14 GiB free at start), 31 GiB swap.
- GPU: AMD Radeon RX 9070 XT, `gfx1201` (RDNA4), 16 GB VRAM (~2 GB desktop use). ROCm 7.x at `/opt/rocm` (tools at `/opt/rocm/bin`, not on PATH). System torch is CUDA 2.9.1+cu128 — a ROCm build is needed for ExLlamaV3.
- Disk: model must live on the external drive (`/run/media/corba/3979b63c-...`), which has >600 GB free. Root filesystem has little free space.
- Model size: weights ~20.2 GB + `ngram_embedding.safetensors` 20.8 GB. Every HF branch is `ng8`, so the n-gram table is always ~20.8 GB.
- Engine decision: use `nasone32/Strata-EXL3-fork` branch `amd-exl3-community` and **implement Qwen4 support there** (the fork currently supports only Qwen3.8-Flash-Next, Hy4-Flash, MiMo-V2.6-Flash).
- Memory decision: `ngram_ram` stays **false**; stream the n-gram table from disk. Offload part of the MoE experts to system RAM via the engine's CPU-expert split.
- Drafter decision: prefer `foobarbif/Qwen4-35B-A3B-DFlash2-GGUF` (`dflash2-Qwen4-35B-A3B-Q8_0.gguf`) if the fork can ingest a GGUF drafter; otherwise use an EXL3 DFlash2 quant or pack the GGUF into EXL3.

## Rules

- Keep any server bound to `127.0.0.1`; only expose on LAN when the user explicitly asks and sets an API key.
- Ask before installing system packages or deleting/overwriting existing models.
- Never claim Qwen4 works until a real load + generation has been verified; record dry-run and smoke-test evidence.
- Keep the brain current: update the spec and guide when verified flags or constraints change.
