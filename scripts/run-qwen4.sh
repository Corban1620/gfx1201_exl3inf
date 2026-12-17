#!/usr/bin/env bash
# Local-only OpenAI-compatible server for Qwen4-35B-A3B EXL3 4.17bpw_h5_ng8.
# 128k context, 8-bit (fp8-style) KV, n-gram table streamed from disk, CPU expert offload.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# ROCm 10.1 / libamdhip64 7.16 has an alignment bug in hipStreamCreateWithFlags (class-scope
# operator new handing 16-byte storage to alignas(64) VirtualGPU). The shim forces 64-byte
# alignment; see sp/aligned_new.cpp and .operator/guides/strata-gfx1201.md.
export LD_PRELOAD="$ROOT/sp/aligned_new.so${LD_PRELOAD:+:$LD_PRELOAD}"

# 31 GiB host: the resident expert arena needs a smaller safety floor than the 1.5 GiB default.
export STRATA_EXL3_RESIDENT_HEADROOM_MIB="${STRATA_EXL3_RESIDENT_HEADROOM_MIB:-256}"

MODEL=models/Qwen4-35B-A3B-exl3-4.17bpw_h5_ng8
ENGINE=Strata-EXL3-fork/build-qwen4-hip/strata
PY=.venv/bin/python

EXTRA=()
if [[ "${1:-}" == "--dry-run" ]]; then
  EXTRA+=(--dry-run)
  shift
fi
# Extra args (e.g. --draft dflash2 --dflash2-dir ...) are forwarded to run_exl3.py.
exec "$PY" Strata-EXL3-fork/tools/run_exl3.py \
  --engine-bin "$ENGINE" \
  --model-dir "$MODEL" \
  --max-context 131072 \
  --prefill 8192 \
  --reserve 1700 \
  --cpu on \
  --cpu-threads 8 \
  --resident 0 \
  --expert-ram-cache 2048 \
  --no-expert-profile \
  --ple-io direct \
  --port 8085 \
  --host 127.0.0.1 \
  --model-name qwen4-35b-a3b \
  "${EXTRA[@]}" "$@"
