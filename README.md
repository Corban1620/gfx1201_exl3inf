# gfx1201_exl3inf

## Archived in favour of https://github.com/Corban1620/welq
Qwen4-35B-A3B (EXL3) inference on AMD Radeon RX 9070 XT (RDNA4), tuned for
**single-stream, temperature=1** decode at 256k–512k context. This repo is a
snapshot of the working engine trees plus launch tooling, configs, and the
measured-results documentation from the optimization campaign (Dec 2026).

## Hardware / stack

- GPU: RX 9070 XT, 16 GB. The driver reports `gfx1201` after reboot, but all
  local code is built for **`gfx1200`** (gfx1201 fatbins fault in
  `libamdhip64`); launchers pin `HSA_OVERRIDE_GFX_VERSION=12.0.0`.
- CPU: Intel i7-14700KF (AVX2 + AVX-VNNI, **no AVX-512**), 31 GiB RAM.
- ROCm 7.x (`/opt/rocm`), torch ROCm build in `tabby-venv`.
- The ROCm 10.1 `libamdhip64` 64-byte alignment bug is worked around with the
  `sp/aligned_new.so` shim (`LD_PRELOAD`, source in `sp/`).
- Model weights are **not** in this repo (see Layout). Primary quant:
  Mia v2-16GB EXL3 (2.61 bpw, K=4 engram table streamed from disk).

## Results (temp=1, single-stream, filled prompts)

| Config @256k (254,102 tok prompt) | tok/s |
|---|---:|
| MTP dynamic conf=0.6 (γ≤7) | **133.6** (settled ~124–127) |
| MTP static γ2 | 128.2 |
| DF2-BF16 γ3 | 112.8 |
| No-draft KV8,4 (host-pinned) | 78.7 |

- @512k: static MTP γ2 115.2, dynamic ~104.6 settled, no-draft 75.4
- Short prompt: dynamic MTP 145.3 tok/s
- Cold prefill @256k: ~1,711 tok/s (TTFT ~149 s); prefix-cached repeats ~1–2 s
- VRAM after load ~14.4 GB (peak ~15.8 GB prefill); RAM ~21 GB serving single-stream

Roofline note: at 640 GB/s peak bandwidth and 2.37 GB/token effective active
weights (5.7 effective bpw — fp16 HC mixers dominate), this quant ceilings at
~270 tok/s absolute, ~190–240 tok/s with perfect kernels. See
`docs/rdna4-steal-list.md` (R87) for the full bound.

## Layout

| Path | Contents |
|---|---|
| `exllamav3/` | Turboderp ExLlamaV3 @ `ba401909` + local RDNA4/Qwen4 changes (uncommitted upstream; snapshot here). Source only — no build artifacts or `.so`. |
| `tabbyapi/` | TabbyAPI serving frontend (unmodified upstream). |
| `strata/` | Nasone32 Strata-EXL3-fork @ `dbfc082` (`amd-exl3-community`) + local 44-file Qwen4 port. Source only. |
| `scripts/` | Launch/build/bench tooling: supervised Tabby launcher, GPU-queue daemon + job template, `rebuild-exllamav3.sh` (gfx1200, `MAX_JOBS=12`), DF2 converters. |
| `configs/` | Tabby serving configs (`tabby-config-v2-*.yml` are the current primaries). |
| `sp/` | `aligned_new` shim source + HIP memcpy probes. |
| `recipes-setup/` | Base recipe setup scripts (incl. the `HSA_OVERRIDE` pin). |
| `discord/` | Discord `/ask` bot (`qwen_bot.py`) + redacted `.env.example`. Real credentials are never committed. |
| `docs/` | Measured-results guides, specs, and the RDNA4 steal-list (optimization ledger with gates and No-Go list). Start with `docs/rdna4-steal-list.md`. |

Excluded by design: model weights, virtualenvs, build outputs, logs, secrets
(API keys live outside the repo, e.g. `~/.config/opencode/secrets/tabby-api-key`).

## Build & run

```bash
# Build the extension for this card (gfx1200, not gfx1201)
bash scripts/rebuild-exllamav3.sh

# Serve single-stream, dynamic MTP, supervised (auto-restart + warmup)
TABBY_CONFIG=$PWD/configs/tabby-config-v2-mtpdyn06-s1.yml \
  bash scripts/run-tabby-supervised.sh
```

Serving binds `127.0.0.1:5000` only. GPU work is serialized through
`.tmp_probe/gpu-queue/` jobs in the original workspace (see
`scripts/gpu_queue_daemon.py` and `scripts/bench-job-template.sh`).

Key environment facts (see `docs/strata-gfx1201.md` for the full ledger):

- `PYTORCH_ROCM_ARCH=gfx1200` for every build; `HSA_OVERRIDE_GFX_VERSION=12.0.0` at runtime
- `LD_PRELOAD=<workspace>/sp/aligned_new.so` for HIP/torch processes
- `HIP_VISIBLE_DEVICES` must stay **unset** (this ROCm stack faults on it)
- Defaults kept in `scripts/run-tabby-hostkv.sh`: `EXL3_GR_FOLD_R1=1`,
  `EXL3_GDN_FUSE_PROLOGUE=1`, host-pinned KV (`EXL3_KV_HOST=1`), BC-multi

## Notable optimizations in this snapshot

Kept (measured, temp=1): dynamic MTP conf=0.6 drafting, GR fold R=1 (+0.8%),
GDN fused prologue (+3.7%), BC multi-row QSA, host-pinned KV8,4, `hd_pad=256`
prefill cherry-pick (+37% prefill), shared-gate fusion.

Default-off (implemented, parity-exact, e2e neutral on the v2 quant):
direct WMMA-B fragment decode (`EXL3_GEMV_WMMA_DIRECT`), strip repack
(`EXL3_TRELLIS_STRIP` — prefill tier collapse, do not enable), coupled DF2
sampled walk, sampled MTP/DF2 drafting.

Measured No-Gos (details in `docs/rdna4-steal-list.md`): tree/block
verification, untrained DMTP hidden injection, sparse draft head, persistent
MoE as built, 2:4 SWMMAC decode, KV swaps (keep 8,4), chunk2048 @256k
(OOM-fatal), batch≥2 for single-stream priority.

## Upstream attribution

- `exllamav3/` — [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) (MIT, see its `LICENSE`)
- `tabbyapi/` — [theroyallab/tabbyAPI](https://github.com/theroyallab/tabbyAPI) (see its `LICENSE`)
- `strata/` — [nasone32/Strata-EXL3-fork](https://github.com/nasone32/Strata-EXL3-fork) branch `amd-exl3-community` (see its license files)
- Base setup recipe — parth-thakre `exl3-rdna4-recipes` (`recipes-setup/`)

Local changes on top of each upstream tree are included in place in this
snapshot; diff against the commits above to isolate them.
