#!/bin/bash
# Re-quantize only token_embd (BF16 -> Q4_1, ~700 MB RAM saved); all 910 GSQ-RCO tensors kept byte-for-byte.
# The dummy imatrix only bypasses llama-quant's pre-check on unchanged IQ tensors.
# Usage: quantize-q4_1emb.sh <stock IQ3_XXS shard1.gguf> <out.gguf>
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
LLAMA=${LLAMA:-$HOME/llama.cpp/build/bin}
"$LLAMA/llama-quantize" --tensor-type-file "$HERE/quantize/tensor_types.txt" \
  --imatrix "$HERE/quantize/dummy_imatrix.dat" "$1" "$2" IQ3_XXS
# Then put shard 2 (ngram-BF16 40.96 GB lossless, or ngram-Q8_0 21.8 GB) next to the output as <out-stem>-00002-of-00002.gguf (hardlink/symlink ok).
