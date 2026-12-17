#!/usr/bin/env bash
# TabbyAPI server for Qwen4-35B-A3B EXL3 4.17bpw with the Qwen4 DFlash2 drafter.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export VENV="$ROOT/tabby-venv"
# Extension + all local kernels are built for gfx1200. The driver reports gfx1201 after reboot (previously
# masked by a shell-level override), and gfx1201 fatbins fault in libamdhip64. Force the gfx1200 view.
export HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-12.0.0}"
# The recipe pins the single card via HIP_VISIBLE_DEVICES=0; this ROCm stack faults on that variable
# (see .operator/guides/strata-gfx1201.md). The card is device 0 by default, so leave it unset.
set +e
source "$ROOT/recipes/setup/env.sh"
set -e
unset HIP_VISIBLE_DEVICES

# ROCm 10.1's libamdhip64 has an alignment bug in hipStreamCreateWithFlags; the shim works around it.
export LD_PRELOAD="$ROOT/sp/aligned_new.so${LD_PRELOAD:+:$LD_PRELOAD}"

cd "$ROOT/recipes/tabbyAPI"
exec python main.py --config "${TABBY_CONFIG:-$ROOT/tabby-config.yml}"
