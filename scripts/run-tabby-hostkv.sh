#!/usr/bin/env bash
# TabbyAPI launcher with bulk KV in pinned host RAM and QSA indexer planes in VRAM.
# Default: 3 concurrent streams x 256k context, full 8-bit KV, all experts on GPU.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

export TABBY_CONFIG="${TABBY_CONFIG:-$ROOT/tabby-config-256k-hostkv-3.yml}"
export EXL3_KV_HOST="${EXL3_KV_HOST:-1}"
# Fused multirow QSA BC slot for bsz>1 (eager fallback at bsz=1); exact parity verified.
export EXL3_QSA_BC_MULTI="${EXL3_QSA_BC_MULTI:-1}"
# ROCm gated-residual deferred-apply fold (R=2..8 only; bit-exact parity verified).
export EXL3_GR_FOLD="${EXL3_GR_FOLD:-1}"
# Extend GR fold to R=1 single-stream (bit-exact parity; +0.8-0.9% replicated short+256k, 2026-12-14).
export EXL3_GR_FOLD_R1="${EXL3_GR_FOLD_R1:-1}"
# Fused GDN T=1 prologue (conv+gating+recurrent one launch; bit-exact, +3.7% e2e 2026-12-14; declines under graphs/prefill/spec).
export EXL3_GDN_FUSE_PROLOGUE="${EXL3_GDN_FUSE_PROLOGUE:-1}"
export EXL3_AUTOSPLIT_MARGIN_MB="${EXL3_AUTOSPLIT_MARGIN_MB:-0}"
# Multi-stream QSA selection uses the eager tiled top-k; 16k tiles cut launches 24 -> 12 per layer/job.
export EXL3_QSA_SCORE_TILE="${EXL3_QSA_SCORE_TILE:-16384}"
# Only the pool-update kernel reads raw indexer keys, so a pinned host alias is bit-exact and
# cuts indexer VRAM from 320 B to 64 B per token/layer.
export EXL3_QSA_RAW_HOST="${EXL3_QSA_RAW_HOST:-1}"

exec bash "$ROOT/scripts/run-tabby.sh"
