# AGENTS.md

Instructions for coding agents working in this repo. Humans: start with README.md.

## What this repo is

A reproducible recipe, not a code project: scripts, `llama.cpp` patches (Pascal `mmvq`/`mmvf` and TurboQuant `sm_61`), a Strata 32K serve wrapper, a quantization rule file, measured notes, and learning docs for running **Swift-Qwen4-35B-A3B** and **Qwen4-35B-A3B** on a GTX 1050 (4 GiB, Pascal `sm_61`) + 14 GiB RAM. No model weights, no build output. Map: `llms.txt`. Vocabulary: `learn/glossary.md` (use its terms; add new ones there).

| Path | Edit rules |
|---|---|
| `scripts/*.sh` | bash, `set -euo pipefail`, config via env vars with defaults; keep the header comment accurate |
| `llama-cpp-patch/` | `git diff` against upstream `llama.cpp` (`e31e6819b` `b13405`); regenerate, never hand-edit hunks |
| `quantize/` | `tensor_types.txt` is generated from the stock GGUF's types (only `token_embd` changes); `dummy_imatrix.dat` is binary, leave it |
| `notes/`, `bench/` | historical records: do not rewrite dated reports; add a new dated file instead |
| `README.md`, `learn/`, `llms.txt` | living docs: keep the three consistent with each other and with the scripts |

## Hard facts (do not "fix" these)

- CUDA 12.x only. CUDA 13 dropped Pascal. GCC 12 + CUDA 12.4 needs `-D_AVX512BF16INTRIN_H_INCLUDED -D_AVX512BF16VLINTRIN_H_INCLUDED -D_AMXTILEINTRIN_H_INCLUDED` in `CMAKE_CUDA_FLAGS` for `internal-ops.cu`.
- Upstream is `ggml-org/llama.cpp` (pinned at `b13405` `e31e6819b`; the original 12-12-2026 `f6c2b72` snapshot is tagged `v1-base-qwen4`).
- Shard 2 (the n-gram/PLE table) must be named `<shard-1 stem>-00002-of-00002.gguf` next to shard 1. Verified: any other name fails with `failed to load GGUF split`. Prefer lossless `ngram-BF16` (40.96 GB, 0 extra VRAM) over `ngram-Q8_0` (21.8 GB, 0.021–0.029 KLD).
- In `llama.cpp`: `LLAMA_MOE_CACHE_DIRECT_IO=0`, `--moe-cache-cpu-share 0.0`, `--cache-ram 0` (prevents 8 GiB RSS leak), no speculative decoding (MTP/DFlash2 were slower on PCIe-streamed MoE).
- In **TurboQuant `sm_61`** (`llama-cpp-patch/turboquant-sm61-b13405.patch`): `-ctk q8_0 -ctv turbo3` at 80K beats upstream `q8_0/q4_0` (+18.2% 13K decode, -68 MiB VRAM) because `fattn-vec` `kv_rows` is unlocked for `sm_61` and V centroid lookups use `__shfl_sync` instead of `__constant__`.
- In **Strata `0.1.79` CUDA12 + MTP**: pinning the 11.28 GiB expert arena in RAM (`STRATA_RESIDENT_HEADROOM_GIB=0.25`, needs ~13.5 GiB free RAM) + `draft_vocab_en.bin` (64.9 MiB) makes `--spec 3 --spec-min-p 0.5` a clean win (`17.5–18.1 t/s` live decode at 32K `k8v4`).
- Leave >= 768 tokens (ideally 1,536, e.g., `thinking_budget=1024` + `max_tokens=2560`) between the reasoning budget and `max_tokens`.

## Numbers and claims

- Every speed or score in the docs must trace to a file in `notes/` or `bench/`. Do not round, extrapolate, or carry a number to different hardware without saying so.
- Mark anything not measured on this hardware as untested (e.g. `REF=master` builds).
- Dates in dd-mm-yyyy (report filenames stay `YYYY-MM-DD`).

## Verifying changes

- Shell: `bash -n scripts/*.sh` and `shellcheck scripts/*.sh` if available.
- Patches: `git apply --check llama-cpp-patch/pascal-mmvq.patch` and `git apply --check llama-cpp-patch/turboquant-sm61-b13405.patch` inside a clean `llama.cpp` checkout at `e31e6819b`.
- Hugging Face file names: check the API listings (`https://huggingface.co/api/models/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF` and `https://huggingface.co/api/models/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`), not memory.
- A real load/serve test needs the GPU free: check `nvidia-smi` first and never stop another user's server without asking.
- Docs: after editing, re-check that README, `learn/`, `llms.txt` and this file still agree.

## Don'ts

- Don't commit GGUF files, logs over a few MB, or anything with tokens/keys.
- Don't change `serve.sh` or `serve-strata.sh` defaults without new measurements in `notes/`.
- Don't push to `main` without being asked.
