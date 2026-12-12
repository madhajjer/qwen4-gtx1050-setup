#!/bin/bash
# Build upstream llama.cpp (ggml-org) for GTX 1050 (Pascal sm_61), CUDA 12.x (not 13), host gcc-12.
# empero-org/llama.cpp-quark is a plain mirror of upstream (0 commits ahead), so upstream is used directly.
# REF defaults to the commit all results were measured on; REF=master builds latest (patch applies, flags untested).
set -euo pipefail
DIR=${1:-$HOME/llama.cpp}
REF=${REF:-f6c2b72798ca915de48c18494c8a59f7edd82c26}
HERE=$(cd "$(dirname "$0")/.." && pwd)
[ -d "$DIR" ] || git clone https://github.com/ggml-org/llama.cpp "$DIR"
cd "$DIR"
git fetch origin
git checkout "$REF"
git apply "$HERE/llama-cpp-patch/pascal-mmvq.patch"
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_HOST_COMPILER=gcc-12
cmake --build build -j"$(nproc)" --target llama-server llama-quantize llama-bench
