#!/usr/bin/env bash
# Same 128k Qwen4 server, with the Qwen4 BF16 DFlash2 drafter attached.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec bash "$ROOT/scripts/run-qwen4.sh" \
  --draft dflash2 \
  --dflash2-dir "$ROOT/models/Qwen4-DFlash2-bf16" \
  "$@"
