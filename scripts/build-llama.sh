#!/bin/bash
# Build upstream llama.cpp (ggml-org) for GTX 1050 (Pascal sm_61), CUDA 12.x (not 13), host gcc-12.
# Default applies llama-cpp-patch/pascal-mmvq.patch (mmvq 1-warp/2-rows + mmvf pre-Turing F32 batching).
# Set TURBOQUANT=1 to apply llama-cpp-patch/turboquant-sm61-b13405.patch instead (includes Pascal mmvq/mmvf
# plus TheTom/llama-cpp-turboquant WHT+Lloyd-Max turbo2/3/4 KV cache, sm_61 fused sparse QSA kv_rows, and warp-shuffle LUT dequant).
# REF defaults to b13405 (e31e6819b), measured with Swift-Qwen4; REF=master builds latest (untested).
set -euo pipefail
DIR=${1:-$HOME/llama.cpp}
REF=${REF:-e31e6819bec09ae00af5a2a25ea3d90ba03bd36c}
TURBOQUANT=${TURBOQUANT:-0}
HERE=$(cd "$(dirname "$0")/.." && pwd)
PATCH="$HERE/llama-cpp-patch/pascal-mmvq.patch"
if [ "$TURBOQUANT" = "1" ]; then
  PATCH="$HERE/llama-cpp-patch/turboquant-sm61-b13405.patch"
fi
[ -d "$DIR" ] || git clone https://github.com/ggml-org/llama.cpp "$DIR"
cd "$DIR"
git fetch origin
git checkout "$REF"
git apply "$PATCH"
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_HOST_COMPILER=gcc-12 \
  -DCMAKE_CUDA_FLAGS="-D_AVX512BF16INTRIN_H_INCLUDED -D_AVX512BF16VLINTRIN_H_INCLUDED -D_AMXTILEINTRIN_H_INCLUDED" \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build -j"$(nproc)" --target llama-server llama-quantize llama-bench
