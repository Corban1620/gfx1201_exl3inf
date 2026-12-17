#!/bin/bash
# Download the models into models/ (or MODELS_DIR; the DFlash2 drafts into DRAFT_DIR, default the same). Uses the `hf`
# CLI from huggingface_hub (in the venv).
#
#   setup/download_models.sh            Qwen4-35B-A3B EXL3 3.65 bpw (turboderp's 3.65bpw_h5_ng8 quant, 38.8 GB:
#                                       self-calibrated, 5-bit head, 6-bit vision, 3-bit MTP, 20.8 GB 8-bit n-gram table,
#                                       chat template included) + RadixArk's DFlash2 drafter in BF16 (0.79 GB, into DRAFT_DIR)
#   setup/download_models.sh qwen4      same as no arguments (Qwen4-35B-A3B + BF16 DFlash2 drafter)
#   setup/download_models.sh qwen4-main  Qwen4-35B-A3B main model only (for DRAFT=mtp / none)
#   setup/download_models.sh qwen4-draft  the Qwen4 DFlash2 drafter only (BF16 as published: its repo has no license, so
#                                         there is no EXL3 copy to download; setup/requant_draft.sh qwen4 makes one)
#   setup/download_models.sh qwen38     Qwen3.8-27B (3.0 bpw self-calibrated, ~13.4 GB) + 3.0 bpw DFlash2 draft (0.9 GB; alias: qwen)
#   setup/download_models.sh main       Qwen3.8-27B main model only
#   setup/download_models.sh draft      the Qwen3.8-27B 3.0 bpw DFlash2 draft only (our requant of inco.ai's draft, on Hugging Face)
#   setup/download_models.sh 3.0bpw-plain  turboderp's plain 3.0 bpw Qwen3.8 quant, the default until 2026-10-09 (13.8 GB)
#   setup/download_models.sh draft-bf16 bf16 Qwen3.8 DFlash2 draft, to make the 3.0 bpw draft yourself (setup/requant_draft.sh)
#   setup/download_models.sh draft-mia  ready-made 5.0 bpw Qwen3.8 DFlash2 draft by Mia-AiLab (1.5 GB, no requant needed,
#                                       but it leaves less room for context)
#   setup/download_models.sh 2.5bpw     the 2.5 bpw Qwen3.8 main model, only for the GPQA/perplexity comparison
#   setup/download_models.sh inkling    Inkling 2 Mini EXL3 3.6 bpw (12.7 GB, vision tower and MTP head included) + its
#                                       8.0 bpw DFlash2 drafter (0.6 GB, into DRAFT_DIR)
#   setup/download_models.sh inkling-draft       the Inkling DFlash2 drafter only (our requant of inco.ai's, on Hugging Face)
#   setup/download_models.sh inkling-draft-bf16  inco.ai's bf16 drafter, to make the 8.0 bpw one yourself
#                                                (setup/requant_draft.sh inkling)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
MODELS_DIR=${MODELS_DIR:-models}
DRAFT_DIR=${DRAFT_DIR:-$MODELS_DIR}
VENV=${VENV:-$ROOT/.venv}
[ -x "$VENV/bin/hf" ] && export PATH="$VENV/bin:$PATH"
command -v hf >/dev/null || { echo "hf CLI not found; run setup/make_venv.sh first or pip install huggingface_hub" >&2; exit 1; }
cd "$ROOT"

# mark_complete PATH TEXT: write PATH/.download-complete atomically (a partial marker can never look valid)
mark_complete() {
    local tmp
    tmp=$(mktemp "$1/.download-complete.XXXXXX")
    printf '%s\n' "$2" > "$tmp"
    mv -f "$tmp" "$1/.download-complete"
}
# fetch REPO REVISION PATH: download, then leave .download-complete (the revision) in PATH, so an interrupted download
# isn't mistaken for a finished one (container/run.sh checks it). The old marker goes first, so an interrupted
# re-download (another revision) doesn't keep it. Rerunning resumes and only fetches what's missing.
fetch() {
    rm -f "$3/.download-complete"
    hf download "$1" --revision "$2" --local-dir "$3"
    mark_complete "$3" "$1@$2"
}
main() {
    # Branch SC_3.00bpw_H4 of turboderp's repo: self-calibrated 3.0 bpw with a 4-bit head (pinned to the tested commit)
    fetch turboderp/Qwen3.8-27B-exl3 86b95530f9d365d90dd24d01a997a8de0cdf6c55 "$MODELS_DIR/Qwen3.8-27B-EXL3-SC3.0bpw-H4"
}
main_plain() {
    # Branch 3.00bpw (commit 6fe61ad620abfe97c5b49f9722c2bceeea4ccc28 when tested)
    hf download turboderp/Qwen3.8-27B-exl3 --revision 3.00bpw --local-dir "$MODELS_DIR/Qwen3.8-27B-EXL3-3.0bpw"
}
draft() {
    # setup/requant_draft.sh's output for incoai/Qwen3.8-27B-DFlash2 at 015e795, byte-identical to what we run
    fetch parth-thakre/Qwen3.8-27B-DFlash2-EXL3-3.0bpw 3d915b126ceecdb3ce41587ca19faa782a91fee0 "$DRAFT_DIR/Qwen3.8-27B-DFlash2-EXL3-3.0bpw"
}
draft_bf16() {
    # The DFlash2 draft (inco.ai / z-lab, Apache-2.0; mirrored at z-lab/Qwen3.8-27B-DFlash2), at the revision we converted
    hf download incoai/Qwen3.8-27B-DFlash2 --revision 015e795645c74b1a0eeef3b570031fb62e769bc5 \
        --local-dir "$MODELS_DIR/Qwen3.8-27B-DFlash2-bf16"
}
draft_mia() {
    hf download Mia-AiLab/Qwen3.8-27B-DFlash2-EXL3-5.0bpw --local-dir "$MODELS_DIR/Qwen3.8-27B-DFlash2-EXL3-5.0bpw"
}
main_25() {
    # Branch 2.50bpw (commit 0cd1091272291d008e06976acb81e25946cdc767 when tested)
    hf download turboderp/Qwen3.8-27B-exl3 --revision 2.50bpw --local-dir "$MODELS_DIR/Qwen3.8-27B-EXL3-2.5bpw"
}

inkling() {
    # Branch sc_3.60bpw of turboderp's repo: self-calibrated 3.6 bpw, with the MTP head and the vision tower
    fetch turboderp/Inkling-2-Mini-exl3 91947fcbe5fc5a5486ca85f23979d39808a4d58f "$MODELS_DIR/Inkling-2-Mini-EXL3-3.6bpw"
}
inkling_draft() {
    # setup/requant_draft.sh inkling's output for incoai/Inkling-2-Mini-DFlash2 at 4f9088e, byte-identical to what we run
    fetch parth-thakre/Inkling-2-Mini-DFlash2-EXL3-8.0bpw b98b0818dbe67b03497495567f3bfa543ef4dc61 \
        "$DRAFT_DIR/Inkling-2-Mini-DFlash2-EXL3-8.0bpw"
}
inkling_draft_bf16() {
    # inco.ai's DFlash2 drafter for Inkling 2 Mini (Apache-2.0), at the revision we converted
    hf download incoai/Inkling-2-Mini-DFlash2 --revision 4f9088ea66c21f2b99ed657d1941c306b03e84d2 \
        --local-dir "$MODELS_DIR/Inkling-2-Mini-DFlash2-bf16"
}
qwen4() {
    # turboderp's 3.65 bpw self-calibrated quant of Qwen/Qwen4-35B-A3B (branch 3.65bpw_h5_ng8: 5-bit head, 6-bit vision,
    # 3-bit MTP, 8-bit n-gram table, mul1 codebook), pinned to the tested commit. It ships chat_template.jinja and
    # LICENSE directly; the fallback below only runs if a future branch omits chat_template.jinja. TabbyAPI still uses
    # templates/qwen4-effort-aliases.jinja (serve/templates/) so OpenAI effort names (medium/max/minimal/none) work.
    # To switch quants, change QWEN4_REPO and QWEN4_REV AND give QWEN4_DIR a new folder name so shards never mix. Then
    # change model_name in serve/config.qwen4.yml and container/config.qwen4.yml, and the folder container/run.sh and
    # container/entrypoint.sh check (want=, .download-complete and the missing-file checks).
    local QWEN4_REPO=turboderp/Qwen4-35B-A3B-exl3
    local QWEN4_REV=4e07bf6fa3dcf1a1d9cd6d7c0a05e37854e2e493
    local QWEN4_DIR=Qwen4-35B-A3B-EXL3-3.65bpw
    local QWEN4_TEMPLATE_REPO=Qwen/Qwen4-35B-A3B
    local QWEN4_TEMPLATE_REV=849378c8db0d4537b7c6731738147378729d8920
    local dir=$MODELS_DIR/$QWEN4_DIR refs
    rm -f "$dir/.download-complete"
    hf download "$QWEN4_REPO" --revision "$QWEN4_REV" --local-dir "$dir"
    refs="$QWEN4_REPO@$QWEN4_REV"
    if [ ! -f "$dir/chat_template.jinja" ]; then
        local stage
        stage=$(mktemp -d "$dir/.chat_template.XXXXXX")
        hf download "$QWEN4_TEMPLATE_REPO" tokenizer-compat/chat_template.jinja --revision "$QWEN4_TEMPLATE_REV" --local-dir "$stage"
        cp "$stage/tokenizer-compat/chat_template.jinja" "$dir/chat_template.jinja.tmp"
        mv -f "$dir/chat_template.jinja.tmp" "$dir/chat_template.jinja"
        rm -rf "$stage"
        refs+=" $QWEN4_TEMPLATE_REPO@$QWEN4_TEMPLATE_REV"
    fi
    # Written only once everything has finished (see fetch)
    mark_complete "$dir" "$refs"
}
qwen4_draft() {
    # RadixArk's DFlash2 drafter for Qwen4-35B-A3B (395M parameters, BF16), at the revision we run. Its repo has no
    # license file or tag, so this recipe doesn't redistribute a requant: setup/requant_draft.sh qwen4 converts it locally
    fetch RadixArk/Qwen4-35B-A3B-Dflash2 cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 "$DRAFT_DIR/Qwen4-35B-A3B-DFlash2-bf16"
}

case ${1:-default} in
    default | qwen4) qwen4; qwen4_draft ;;
    qwen4-main) qwen4 ;;
    qwen4-draft) qwen4_draft ;;
    qwen38 | qwen) main; draft ;;
    main)       main ;;
    draft)      draft ;;
    3.0bpw-plain) main_plain ;;
    draft-bf16) draft_bf16 ;;
    draft-mia)  draft_mia ;;
    2.5bpw)     main_25 ;;
    inkling)    inkling; inkling_draft ;;
    inkling-draft) inkling_draft ;;
    inkling-draft-bf16) inkling_draft_bf16 ;;
    *) echo "usage: $0 [qwen4|qwen4-main|qwen4-draft|qwen38|qwen|main|draft|3.0bpw-plain|draft-bf16|draft-mia|2.5bpw|inkling|inkling-draft|inkling-draft-bf16]" >&2
       exit 2 ;;
esac
