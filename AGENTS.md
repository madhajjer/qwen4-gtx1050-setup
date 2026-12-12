# AGENTS.md

Instructions for coding agents working in this repo. Humans: start with README.md.

## What this repo is

A reproducible recipe, not a code project: scripts, one llama.cpp patch, a quantization rule file, measured notes, and
learning docs for running Qwen4-35B-A3B on a GTX 1050 (4 GiB, Pascal sm_61) + 14 GiB RAM. No model weights, no build
output. Map: `llms.txt`. Vocabulary: `learn/glossary.md` (use its terms; add new ones there).

| Path | Edit rules |
|---|---|
| `scripts/*.sh` | bash, `set -euo pipefail`, config via env vars with defaults; keep the header comment accurate |
| `llama-cpp-patch/` | a `git diff` against upstream llama.cpp; regenerate, never hand-edit hunks |
| `quantize/` | `tensor_types.txt` is generated from the stock GGUF's types (only `token_embd` changes); `dummy_imatrix.dat` is binary, leave it |
| `notes/`, `bench/` | historical records: do not rewrite results; add a new dated file instead |
| `README.md`, `learn/`, `llms.txt` | living docs: keep the three consistent with each other and with the scripts |

## Hard facts (do not "fix" these)

- CUDA 12.x only. CUDA 13 dropped Pascal.
- Upstream is `ggml-org/llama.cpp`. `empero-org/llama.cpp-quark` is a plain mirror (0 commits ahead); results were
  measured at `f6c2b72`. Prefer upstream; use a fork only for commits upstream lacks.
- Shard 2 (the n-gram/PLE table) must be named `<shard-1 stem>-00002-of-00002.gguf` next to shard 1. Verified:
  any other name fails with `failed to load GGUF split`.
- `LLAMA_MOE_CACHE_DIRECT_IO=0`, `--moe-cache-cpu-share 0.0`, q8_0 KV, no speculative decoding: each was measured
  slower the other way (see `notes/report-2026-12-10-*`).
- Leave >= 768 tokens between `--reasoning-budget` and a request's `max_tokens`.

## Numbers and claims

- Every speed or score in the docs must trace to a file in `notes/` or `bench/`. Do not round, extrapolate, or
  carry a number to different hardware without saying so.
- Mark anything not measured on this hardware as untested (e.g. `REF=master` builds).
- Dates in dd-mm-yyyy.

## Verifying changes

- Shell: `bash -n scripts/*.sh` and `shellcheck scripts/*.sh` if available.
- Patch: `git apply --check llama-cpp-patch/pascal-mmvq.patch` inside a llama.cpp checkout at the pinned commit and
  at `master`.
- Hugging Face file names: check the API listing
  (`https://huggingface.co/api/models/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`), not memory.
- A real load/serve test needs the GPU free: check `nvidia-smi` first and never stop another user's server
  without asking. A model load takes ~10 s and ~4 GiB VRAM; expect out-of-memory if anything else holds VRAM.
- Docs: after editing, re-check that README, `learn/`, `llms.txt` and this file still agree.

## Don'ts

- Don't commit GGUF files, logs over a few MB, or anything with tokens/keys.
- Don't change `serve.sh` defaults without new measurements in `notes/`.
- Don't push to `main` without being asked.
