#!/usr/bin/env bash
# Opt-in Qwen4-35B-A3B build of the Strata EXL3 AMD fork for this RX 9070 XT (gfx1201).
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="/opt/rocm/bin:$PATH"
export CMAKE_PREFIX_PATH="/opt/rocm${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
export LD_LIBRARY_PATH="/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cmake -S Strata-EXL3-fork -B Strata-EXL3-fork/build-qwen4-hip -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON \
  -DSTRATA_BUILD_TESTS=ON \
  -DSTRATA_QWEN4_35B=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DCMAKE_PREFIX_PATH=/opt/rocm
cmake --build Strata-EXL3-fork/build-qwen4-hip --target strata -j4
