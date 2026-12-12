#!/bin/bash
# Champion config: GTX 1050 4 GiB + 14 GiB RAM, 32K ctx, IQ3_XXS-Q4_1emb.
# PROFILE=bench (uncapped CoT, default) | agent (reasoning budget 1024, temp 0) | long (80K ctx)
set -euo pipefail
MODEL=${MODEL:?set MODEL=path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Q4_1emb-00001-of-00002.gguf}
LLAMA=${LLAMA:-$HOME/llama.cpp/build/bin}
PORT=${PORT:-8089}
CTX="-c 32768 --moe-cache-mib 1088 -ctk q8_0 -ctv q8_0 -b 1024 -ub 512"
SAMP="--reasoning-budget -1 --temp 1.0 --top-p 0.95 --top-k 20"
case "${PROFILE:-bench}" in
  agent) SAMP="--reasoning-budget 1024 --temp 0.0" ;;
  long)  CTX="-c 81920 --moe-cache-mib 768 -ctk q8_0 -ctv q4_0 -b 512 -ub 256" ;;
esac
export LLAMA_MOE_CACHE_DIRECT_IO=0 GGML_CUDA_DISABLE_FUSION=0
exec "$LLAMA/llama-server" -m "$MODEL" \
  -ngl 99 --cpu-moe --moe-cache-cpu-share 0.0 --load-mode auto --lazy-mode on \
  -ot "per_layer_token_embd=CPU" --fit off -np 1 -fa on -t 6 --jinja --no-reasoning-preserve \
  $CTX $SAMP --port "$PORT"
