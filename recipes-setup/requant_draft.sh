#!/bin/bash
# Requantize the bf16 DFlash2 draft to EXL3 with the patched exllamav3 converter. Uses the GPU.
#
#   setup/requant_draft.sh            3.0 bpw -> models/Qwen3.8-27B-DFlash2-EXL3-3.0bpw (what we run)
#   setup/requant_draft.sh 3.5        3.5 bpw (not benchmarked)
#   setup/requant_draft.sh inkling    Inkling 2 Mini's drafter, 8.0 bpw -> models/Inkling-2-Mini-DFlash2-EXL3-8.0bpw
#   setup/requant_draft.sh qwen4      Qwen4-35B-A3B's drafter, 8.0 bpw -> models/Qwen4-35B-A3B-DFlash2-EXL3-8.0bpw
#   setup/requant_draft.sh qwen4-6.0  the same at 6.0 bpw -> models/Qwen4-35B-A3B-DFlash2-EXL3-6.0bpw
#   setup/requant_draft.sh --dry-run  print the command only (before the other argument)
#
# Source: incoai/Qwen3.8-27B-DFlash2, revision 015e795645c74b1a0eeef3b570031fb62e769bc5, Apache-2.0
# (setup/download_models.sh draft-bf16). model.safetensors is 3,848,817,896 bytes, 1.92B bf16 parameters.
# Inkling: incoai/Inkling-2-Mini-DFlash2, revision 4f9088ea66c21f2b99ed657d1941c306b03e84d2, Apache-2.0
# (setup/download_models.sh inkling-draft-bf16), 989,975,616 bytes. On Parth's RX 9070 XT (draft_max_rows: 16), greedy
# coding prompts ran at 74.5 / 78.5 / 81.6 tok/s with the 4.0 / 6.0 / 8.0 bpw conversions (one request; 151 / 164 / 167
# combined for three), on the first version of patch 0016; 8.0 bpw measured 82.7 / 165.9 on the final one.
# Qwen4: RadixArk/Qwen4-35B-A3B-Dflash2, revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7, 395M bf16 parameters,
# 790,326,352 bytes (setup/download_models.sh qwen4 or qwen4-draft fetches it into DRAFT_DIR, models/ by default). The
# Qwen4 profile runs that BF16 drafter as published: the repo has no license file or tag, so its requants stay on your
# machine and this recipe doesn't publish one on Hugging Face. 8.0 bpw is 0.52 GB on disk (6.0 bpw: 0.46 GB) and about
# 250 MiB less VRAM; point draft_model_name in serve/config.qwen4.yml at the output to use it. On Parth's RX 9070 XT
# (earlier 3.05 bpw quant, SPLIT=96, PINNED=1, draft_max_rows=16, 6 greedy coding prompts), 8.0 bpw matched BF16
# (100.7 tok/s, 4.92 tokens/step vs BF16's 94.6 and 4.52) while 6.0 bpw dropped to 85.7 tok/s (4.68 tokens/step;
# notes/measurements.md).
#
# Notes:
# - Upstream exllamav3 dev knows DFlash2DraftModel and skips tokenizer/calibration loading for it, so no target model
#   or tokenizer is needed to convert. The converter disables checkpoint resumption for this architecture, so a
#   failed run has to start over in a fresh work directory.
# - --out_scales always matches the existing Mia-AiLab quant. The selector codebooks stay bf16 and the selector
#   projection fp16. This converter also quantizes the dynamic-convolution projections, which the Mia-AiLab 5.0 bpw
#   file keeps in fp16. Speed through TabbyAPI was the same as with the 5.0 bpw draft (154.3 vs 153.8 tok/s).
# - Result: 0.89 GB on disk vs 1.4 GB for the 5.0 bpw draft (Inkling: 0.60 GB, from 0.99 GB in bf16; Qwen4: 0.52 GB,
#   from 0.79 GB).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
EXLLAMAV3_DIR=${EXLLAMAV3_DIR:-$ROOT/exllamav3}
SOURCE=${SOURCE:-$ROOT/models/Qwen3.8-27B-DFlash2-bf16}

dry_run=false
if [ "${1:-}" = --dry-run ]; then dry_run=true; shift; fi
bits=${1:-3.0} bits_arg=${1:-3.0}
name=Qwen3.8-27B-DFlash2 work_name=dflash2
case $bits in
    3.0|3.5) ;;
    inkling) bits=8.0 name=Inkling-2-Mini-DFlash2 work_name=inkling-dflash2 SOURCE=${INKLING_SOURCE:-$ROOT/models/Inkling-2-Mini-DFlash2-bf16} ;;
    qwen4 | qwen4-6.0)
        bits=8.0; [ "$bits_arg" = qwen4-6.0 ] && bits=6.0
        name=Qwen4-35B-A3B-DFlash2 work_name=qwen4-dflash2 SOURCE=${QWEN4_SOURCE:-$ROOT/models/Qwen4-35B-A3B-DFlash2-bf16} ;;
    *) echo "usage: $0 [--dry-run] [3.0|3.5|inkling|qwen4|qwen4-6.0]" >&2; exit 2 ;;
esac

output=$ROOT/models/$name-EXL3-${bits}bpw
work=$ROOT/requant_work/$work_name-${bits}bpw
cmd=(python "$EXLLAMAV3_DIR/convert.py" -i "$SOURCE" -o "$output" -w "$work" -b "$bits"
     --out_scales always -cb mul1 -d 0)

if $dry_run; then
    printf 'source %q\n' "$ROOT/setup/env.sh"
    printf '%q ' "${cmd[@]}"; printf '\n'
    exit 0
fi

[ -f "$SOURCE/config.json" ] && [ -f "$SOURCE/model.safetensors" ] || {
    echo "missing bf16 source in $SOURCE; run setup/download_models.sh draft-bf16 (inkling-draft-bf16, qwen4-draft)" >&2; exit 1; }
[ -f "$EXLLAMAV3_DIR/convert.py" ] || { echo "missing $EXLLAMAV3_DIR/convert.py; run setup/build_exllamav3.sh" >&2; exit 1; }
# The job can't resume, so never reuse a work dir or overwrite an output
[ ! -e "$output" ] && [ ! -e "$work" ] || {
    echo "$output or $work already exists; remove them to convert again" >&2; exit 1; }

source "$ROOT/setup/env.sh"
mkdir -p "$ROOT/requant_work"
"${cmd[@]}"
echo "draft written to $output (you can delete $work)"
