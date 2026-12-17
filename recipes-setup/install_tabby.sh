#!/bin/bash
# Clone TabbyAPI at the pinned commit (applying TABBY_PATCH if one is set), install its dependencies into the same
# venv, copy serve/config.example.yml to tabbyAPI/config.yml if there's none yet, and copy the prompt templates in
# serve/templates/ (the Qwen4 profile's qwen4-effort-aliases) to tabbyAPI/templates/ on every run.
#
# Environment overrides:
#   TABBY_GIT_URL / TABBY_COMMIT / TABBY_PATCH   see setup/versions.sh
#   TABBY_DIR    checkout location (default: tabbyAPI/ in the repo root)
#   RESET=1      discard local changes in TABBY_DIR first (e.g. the old hardware.py patch). config.yml and
#                api_tokens.yml are git-ignored by TabbyAPI; RESET=1 deletes them too, so back them up.
#   VENV         default: .venv/
#   NO_INSTALL=1 clone (and patch) only
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "$ROOT/setup/versions.sh"
source "$ROOT/setup/lib.sh"
TABBY_DIR=${TABBY_DIR:-$ROOT/tabbyAPI}
VENV=${VENV:-$ROOT/.venv}

patches=()
[ -n "$TABBY_PATCH" ] && patches+=("$TABBY_PATCH")
checkout_patched "$TABBY_DIR" "$TABBY_GIT_URL" "$TABBY_COMMIT" "${patches[@]}"

if [ ! -f "$TABBY_DIR/config.yml" ]; then
    cp "$ROOT/serve/config.example.yml" "$TABBY_DIR/config.yml"
    echo "wrote $TABBY_DIR/config.yml from serve/config.example.yml"
fi

# Prompt templates, copied on every run so a rerun picks up changes. TabbyAPI git-ignores templates/* apart from its
# own, so checkout_patched's hash of the checkout doesn't see them, and RESET=1 deletes them before this copies them
# back. Copying over a file TabbyAPI tracks (or doesn't ignore) would change the checkout and stop the next run, so the
# script refuses that.
mkdir -p "$TABBY_DIR/templates"
for t in "$ROOT"/serve/templates/*.jinja "$ROOT"/serve/templates/LICENSE.*; do
    [ -f "$t" ] || continue
    name=templates/$(basename "$t")
    git -C "$TABBY_DIR" check-ignore -q "$name" ||
        die "$TABBY_DIR/$name is tracked by TabbyAPI or not git-ignored; copying serve/templates/$(basename "$t") over it would change the checkout"
    cp "$t" "$TABBY_DIR/$name"
    echo "copied serve/templates/$(basename "$t") to $TABBY_DIR/$name"
done

if [ "${NO_INSTALL:-0}" != 1 ]; then
    [ -f "$VENV/bin/activate" ] || die "no venv at $VENV; run setup/make_venv.sh first"
    source "$VENV/bin/activate"
    # TabbyAPI runs from its checkout (python main.py); only its dependencies go into the venv. requirements.txt pins
    # the versions we tested, which cover TabbyAPI's pyproject dependencies. torch and exllamav3 come from
    # make_venv.sh and build_exllamav3.sh, not from TabbyAPI's CUDA wheel pins.
    python -m pip install -r "$ROOT/setup/requirements.txt"
    python -c "import fastapi, uvicorn, sse_starlette, ruamel.yaml, loguru; print('TabbyAPI dependencies OK')"
fi
