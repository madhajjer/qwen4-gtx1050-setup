#!/bin/bash
# Serve Swift-Qwen4-35B-A3B IQ3_XXS-Q4_1emb + ngram-BF16 via Strata q4-lite 0.1.79 CUDA12 + MTP (32K, k8v4).
# Fastest 32K setup (~17.5-18.1 t/s live decode, 85 t/s prefill); needs ~13.5 GiB free RAM (close desktop apps).
# PROFILE=chat (default, answer_room=false) | go (adds effort_position=end, reasoning_budget_tokens=768)
# Pass CONFIG=/path/to/serve.json to use a custom Strata config instead of generating one.
set -euo pipefail
STRATA_DIR=${STRATA_DIR:-$HOME/strata-engine}
SWIFT_DIR=${SWIFT_DIR:-$STRATA_DIR/swift}
TRUNK40=${TRUNK40:?set TRUNK40=path/to/swift-trunk40.gguf (from qwen4_split_gguf.py on IQ3_XXS-Q4_1emb shard 1)}
PLE_GGUF=${PLE_GGUF:?set PLE_GGUF=path/to/Qwen4-35B-A3B-ngram-BF16.gguf}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8089}
PROFILE=${PROFILE:-chat}
CONFIG=${CONFIG:-}

if [ -z "$CONFIG" ]; then
  CONFIG=$(mktemp /tmp/strata-swift-XXXXXX.json)
  trap 'rm -f "$CONFIG"' EXIT
  EXTRA_FIELDS='"answer_room": false,'
  if [ "$PROFILE" = "go" ]; then
    EXTRA_FIELDS='"effort_position": "end", "answer_room": false, "reasoning_budget_tokens": 768,'
  fi
  cat > "$CONFIG" <<EOF
{
  "exe": "$STRATA_DIR/strata",
  "arch": "qwen4exp_q4_lite",
  "tokenizer": "$SWIFT_DIR/pack/tokenizer",
  "model_name": "swift-qwen4-35b-strata",
  "aliases": ["swift-qwen4-35b-iq3xxs-q41emb-ngbf16", "qwen4-35b-a3b"],
  "host": "$HOST",
  "port": $PORT,
  "open_browser": false,
  "fit_max_tokens": true,
  $EXTRA_FIELDS
  "log": "$SWIFT_DIR/serve-engine.log",
  "args": [
    "--conversation-cache-mib", "0",
    "--pack", "$SWIFT_DIR/pack",
    "--native", "$TRUNK40",
    "--native-dense-gguf", "$TRUNK40",
    "--ple-gguf", "$PLE_GGUF",
    "--expert-profile", "$SWIFT_DIR/expert-profile.bin",
    "--expert-cache", "40",
    "--prefill", "512",
    "--max-context", "32768",
    "--kv", "k8v4",
    "--vram-reserve-mib", "64",
    "--mtp", "$SWIFT_DIR/mtp-rt-blk40",
    "--mtp-draft-vocab", "$STRATA_DIR/src/terminal/data/draft_vocab_en.bin",
    "--spec", "3",
    "--spec-min-p", "0.5",
    "--suffix-draft", "0",
    "--lookup-max-t", "0",
    "--prompt-cache", "6"
  ]
}
EOF
fi

cd "$STRATA_DIR"
export LD_LIBRARY_PATH="$STRATA_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$STRATA_DIR/src/terminal${PYTHONPATH:+:$PYTHONPATH}"
export STRATA_RESIDENT_HEADROOM_GIB=${STRATA_RESIDENT_HEADROOM_GIB:-0.25}
export STRATA_MTP_KEEP=${STRATA_MTP_KEEP:-1}
export STRATA_PREFILL_CPU_SHARE=${STRATA_PREFILL_CPU_SHARE:-auto}

exec "$STRATA_DIR/.venv/bin/python" "$STRATA_DIR/src/terminal/serve/server.py" \
  --engine strata --config "$CONFIG" \
  --host "$HOST" --port "$PORT" --no-api-key
