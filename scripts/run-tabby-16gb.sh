#!/usr/bin/env bash
# TabbyAPI launcher for the Mia 2.67bpw mcg quant (16 GB card).
# Enables the verified fused gfx12 mcg-dequant + WMMA multi-row GEMV; both flags
# can still be overridden to 0 from the environment.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

export TABBY_CONFIG="${TABBY_CONFIG:-$ROOT/tabby-config-16gb.yml}"
# Without this, the PyTorch caching allocator fragments ~1.8 GB on this load sequence,
# which is the difference between fitting the drafter and OOM-ing on a 16 GB card.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export EXL3_GEMV_WMMA="${EXL3_GEMV_WMMA:-1}"
export EXL3_ROCM_RDNA4_FUSED_MOE="${EXL3_ROCM_RDNA4_FUSED_MOE:-1}"

exec bash "$ROOT/scripts/run-tabby.sh"
