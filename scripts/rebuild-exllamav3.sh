#!/usr/bin/env bash
# Rebuild the already-patched ExLlamaV3 extension in place (does not reset/checkout sources).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source recipes/setup/versions.sh
source recipes/setup/lib.sh
source recipes/setup/rocm.sh
source "$ROOT/tabby-venv/bin/activate"
find_rocm || die "no usable ROCm"
export CC=${BUILD_CC:-$ROCM_CLANG_DIR/clang} CXX=${BUILD_CXX:-$ROCM_CLANG_DIR/clang++}
export PYTORCH_ROCM_ARCH=gfx1200
export HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-12.0.0}"
export CPATH="$ROOT/recipes/deps/usr/include:$ROOT/recipes/deps/usr/include/python3.12${CPATH:+:$CPATH}"
export MAX_JOBS=${MAX_JOBS:-12}
export TMPDIR="$ROOT/pip-tmp"
cd "$ROOT/recipes/exllamav3"
python setup.py build_ext --inplace
EXLAMA_NOCOMPILE=1 python -m pip install -e . --no-deps --no-build-isolation
python -c "from exllamav3.ext import exllamav3_ext; print('exllamav3_ext loaded')"
