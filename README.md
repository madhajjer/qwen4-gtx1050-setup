# Qwen4-35B-A3B & Swift-Qwen4 on a 4 GiB GTX 1050 laptop

New to the terms below? Start with [`learn/`](learn/README.md). Hugging Face page: https://huggingface.co/madhajjer/Qwen4-35B-A3B-GTX1050-setup

Run **Swift-Qwen4-35B-A3B** (or base **Qwen4-35B-A3B**, 35B MoE, ~3B active per token) locally on an old gaming laptop with a 4 GiB Pascal GPU (`sm_61`) and 14 GiB RAM, with three measured runtime paths:

1. **Strata `0.1.79` CUDA12 + MTP (`32K`):** fastest overall (**17.5–18.1 t/s** live decode, **102/104 (98.1%)** Go `verify-loop`). Needs ~13.5 GiB free RAM (desktop apps closed).
2. **`llama.cpp` `b13405` + TurboQuant KV `q8_0/turbo3` (`80K`):** fastest long-context path (**10.72 t/s** at 13K depth — **+18.2%** faster and **−68 MiB** VRAM vs upstream `q8_0/q4_0`, zero slowdown from 0K→13K).
3. **Upstream `llama.cpp` `b13405` + Pascal patch (`32K` / `80K`):** desktop-safe (~6–9 GiB RAM), pure upstream + 2-file Pascal `mmvq`/`mmvf` patch (**12.8–13.9 t/s** at 32K, **9.07 t/s** at 13K in 80K).

*(The original 12-12-2026 base-Qwen4 / `llama.cpp f6c2b72` snapshot is preserved at git tag `v1-base-qwen4`.)*

## What a working setup gets you

| Setup (all `IQ3_XXS-Q4_1emb`) | Context | Prefill (`pp`) | Decode (`tg`) | Peak VRAM / RAM | Notes & Report |
|---|---|---|---|---|---|
| **Swift-Qwen4 + `ngram-BF16` on Strata `0.1.79` + MTP** | 32K (`k8v4`) | **85.3 t/s** med | **17.5–18.1 t/s** live | 4,020 MiB / ~13.5 GiB | Fastest 32K; **102/104** Full-104 ([report](notes/report-2026-12-15-strata-swift-qwen4-100of104.md)) |
| **Swift-Qwen4 + `ngram-BF16` on `llama.cpp` `b13405` + TurboQuant `sm_61`** | 80K (`q8_0/turbo3`) | **78.2–89.7 t/s** (`13K`) | **10.72 t/s** (`13K`), **11.17 t/s** 5-turn avg | **3,873 MiB** / ~6–9 GiB | Fastest 80K; +18.2% vs `q8_0/q4_0`, 3/3 12K NIAH ([report](notes/report-2026-12-17-turboquant-sm61-hillclimb.md)) |
| **Swift-Qwen4 + `ngram-BF16` on upstream `llama.cpp` `b13405`** | 32K (`q8_0`) / 80K (`q8_0/q4_0`) | 143.7 t/s (`2.1K` warm) / 79.3 t/s (`13K`) | 13.1–13.9 t/s (`32K`) / 9.07 t/s (`13K` in `80K`) | 3,672–3,941 MiB / ~6–9 GiB | Desktop-safe, 2-file Pascal patch ([PLE report](notes/report-2026-12-14-qwen4-ple-bf16-vs-q8.md)) |
| *Base Qwen4 + `ngram-Q8_0` on `llama.cpp` `f6c2b72` (`v1-base-qwen4`)* | 32K / 80K | 127.5 t/s (`2.1K`) | 11.5–12.9 t/s (`32K`) | 3,779 MiB / ~7.8 GiB | AIME25 **28/30**, Holdout-43 **37/43** ([KLD report](notes/report-2026-12-12-q4_1emb-kld.md)) |

Measured capability on this laptop:

- **Go coding (`verify-loop` Full-104, Strata 32K, Swift-Qwen4):** **102/104 (98.1%)** single-pass (**61/61 Dev**, **41/43 Holdout-43**, **59/59 in-envelope**, **83/104 Call-1**), 2h37m, 0 OOMs ([report](notes/report-2026-12-15-strata-swift-qwen4-100of104.md)). Unmodified stock harness baseline: **85/104 (81.7%)** ([report](notes/report-2026-12-15-strata-swift-qwen4-full104.md)).
- **Long-context coding (`driftwood` stages 0–2, TurboQuant `80K` `q8_0/turbo3`, Swift-Qwen4):** all 3 stages pass end-to-end up to 56K prompt tokens — **5/5** stage-1 hidden traps, **12/12** stage-2 hidden traps, **3/3** 12K NIAH at 10.15–11.09 t/s ([arc report](notes/report-2026-12-17-driftwood-arc-qwen-tq.md), [hillclimb](notes/report-2026-12-17-turboquant-sm61-hillclimb.md)).
- **Web coding (`verify-loop-web`, 3-task matched A/B):** Strata 32K matches `llama.cpp` quality (**2/3 tasks, 23/24 Playwright checks**) at **1.75× faster wall time** (34.4m vs 60.3m; 18.1 vs 10.9 t/s live decode) ([report](notes/report-2026-12-14-strata-q4lite-cuda12-swift-gtx1050.md)).
- **Math (AIME25, base Qwen4 `IQ3_XXS-Q4_1emb`):** **28/30 (93.3%)** with uncapped thinking (27/30 at 32K; one truncated problem recovered at 80K), zero repetition loops up to ~40K reasoning tokens.

## Hardware this was tuned on

| Part | Spec |
|---|---|
| Laptop | ASUS ROG GL553VD |
| GPU | GTX 1050 Mobile, 4 GiB, Pascal `sm_61`, 112 GB/s (display on the Intel iGPU, so VRAM is ~empty) |
| CPU | i7-7700HQ, 4C/8T, AVX2 |
| RAM | 14 GiB |
| Disk | NVMe (2.55 GB/s) for shard 1 / trunk40; USB SSD or NVMe for the lazy-read PLE table |
| OS | Ubuntu, CUDA 12.4, gcc-12 |

Other 4 GiB Pascal/Turing cards should work with the same flags; re-tune `--moe-cache-mib` (or `--expert-cache` in Strata) to your free VRAM.

## How it works

- **Swift-Qwen4 GSQ-RCO quantization** (`ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF`, Apache-2.0): calibrated `IQ3_XXS` GGUF; 811/911 shard-1 tensors are byte-for-byte identical to `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, with 100 Swift reasoning-efficient attention tensors.
- **Surgical re-quant of one tensor:** only `token_embd.weight` goes BF16 -> Q4_1 (970 -> 303 MiB). All other 910 calibrated tensors are copied byte-for-byte. Perplexity is unchanged; KLD vs stock is 0.026–0.036 ([report](notes/report-2026-12-12-q4_1emb-kld.md)). Saves ~700 MB RAM, which on a 14 GiB box keeps more routed experts resident.
- **Lossless `ngram-BF16` PLE table (shard 2):** `per_layer_token_embd.weight` stays on disk and is read lazily on CPU (`--lazy-mode on -ot per_layer_token_embd=CPU`). Direct KLD testing showed `ngram-Q8_0` (21.8 GB) is *not* lossless (0.021–0.029 KLD, flipping 5–6% of top-1 tokens); switching to `ngram-BF16` (40.96 GB) eliminates that drift for **0 extra VRAM** ([report](notes/report-2026-12-14-qwen4-ple-bf16-vs-q8.md)).
- **Pascal `sm_61` `llama.cpp` patch** (`llama-cpp-patch/pascal-mmvq.patch`): 1 warp/CTA + 2 rows/block for single-token `mmvq`, plus `MMVF_MAX_BATCH_SIZE` for pre-Turing F32 `mmvf`.
- **TurboQuant KV (`q8_0/turbo3`) on `sm_61`** (`llama-cpp-patch/turboquant-sm61-b13405.patch`): ports [TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant) (`feature/turboquant-kv-cache`, WHT + Lloyd-Max `turbo2`/`turbo3`/`turbo4` KV quantization) onto upstream `b13405`'s GPU-streaming MoE cache, **unlocks fused sparse QSA `kv_rows` in `fattn-vec` on pre-Turing `sm_61`**, and replaces divergent `__constant__` centroid lookups with `__shfl_sync` warp-shuffle LUTs. Result: **+18.2% faster 13K decode** and **−68 MiB VRAM** vs upstream `q8_0/q4_0` ([report](notes/report-2026-12-17-turboquant-sm61-hillclimb.md)).
- **Strata `0.1.79` CUDA12 + MTP (32K):** pins the full 11.28 GiB expert arena in RAM (`STRATA_RESIDENT_HEADROOM_GIB=0.25`), trims the MTP draft head to 64.9 MiB via `draft_vocab_en.bin`, and runs `--spec 3 --spec-min-p 0.5` at **85–97% draft acceptance**, lifting live decode to **17.5–18.1 t/s** ([report](notes/report-2026-12-14-strata-q4lite-cuda12-swift-gtx1050.md)).

## Setup

### 1. Prerequisites

- NVIDIA driver with CUDA 12.x (**not 13**: CUDA 13 drops Pascal), `nvcc`, `gcc-12`, `cmake`, `git`
- ~60 GB free disk for shard 1 (14.8 GB) + `ngram-BF16` (41.0 GB), or ~40 GB with `ngram-Q8_0` (21.8 GB); 14 GiB+ RAM

### 2. Build `llama.cpp` (`b13405`)

```sh
# Standard upstream b13405 + Pascal mmvq/mmvf patch (32K & 80K q8_0/q4_0):
./scripts/build-llama.sh

# Or with TurboQuant sm_61 KV (80K q8_0/turbo3, fastest long-context):
TURBOQUANT=1 ./scripts/build-llama.sh ~/llama.cpp-tq-b13405
```

### 3. Download Swift-Qwen4 + lossless `ngram-BF16` PLE

```sh
uvx --from huggingface_hub hf download ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF \
  Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --local-dir ~/models/swift-stock

uvx --from huggingface_hub hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  ngram/Qwen4-35B-A3B-ngram-BF16.gguf \
  --local-dir ~/models/qwen4-ngram
```

*(Tight on disk? Download `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (21.8 GB) instead of `ngram-BF16.gguf` (40.96 GB). Both base Qwen4 and Swift-Qwen4 share the exact same PLE file.)*

### 4. Re-quantize `token_embd` (optional, saves ~700 MB RAM)

```sh
mkdir -p ~/models/swift-qwen4
./scripts/quantize-q4_1emb.sh \
  ~/models/swift-stock/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  ~/models/swift-qwen4/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Q4_1emb-00001-of-00002.gguf
ln -s ~/models/qwen4-ngram/ngram/Qwen4-35B-A3B-ngram-BF16.gguf \
  ~/models/swift-qwen4/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Q4_1emb-00002-of-00002.gguf
```

`llama.cpp` finds shard 2 by name, so it must sit next to shard 1 as `<stem>-00002-of-00002.gguf` (symlink or hardlink avoids a second 41 GB copy; any other name fails with `failed to load GGUF split`).

### 5. Serve

#### Option A: `llama.cpp` (`scripts/serve.sh`, desktop-safe & 80K)

```sh
MODEL=~/models/swift-qwen4/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Q4_1emb-00001-of-00002.gguf \
  ./scripts/serve.sh
```

| `PROFILE=` | Use | Settings |
|---|---|---|
| `bench` (default) | math, benchmarks, hard reasoning | 32K, `q8_0/q8_0`, uncapped thinking, temp 1.0 / top-p 0.95 / top-k 20 |
| `agent` | agentic coding with tight `max_tokens` | 32K, `--reasoning-budget 1024`, temp 0 |
| `long` | >32K chains of thought (upstream) | 80K, `q8_0/q4_0`, `--moe-cache-mib 768` |
| `long-tq` | **fastest 80K** (requires `TURBOQUANT=1` build) | 80K, `q8_0/turbo3`, `--moe-cache-mib 768`, `--reasoning-budget 1024`, temp 0.4 |

*(For `long-tq`, pass `LLAMA=~/llama.cpp-tq-b13405/build/bin PROFILE=long-tq`.)*

#### Option B: Strata `0.1.79` CUDA12 + MTP (`scripts/serve-strata.sh`, fastest 32K)

After installing Strata `q4-lite 0.1.79` CUDA12 (`~/strata-engine`) and preparing the trunk40 split, pack, profile, and MTP runtime from the `IQ3_XXS-Q4_1emb` shard 1 (see [Strata report](notes/report-2026-12-14-strata-q4lite-cuda12-swift-gtx1050.md)):

```sh
TRUNK40=/path/to/swift-trunk40.gguf \
PLE_GGUF=~/models/qwen4-ngram/ngram/Qwen4-35B-A3B-ngram-BF16.gguf \
  ./scripts/serve-strata.sh
```

Close heavy desktop apps first (~13.5 GiB free RAM needed for the full 11.28 GiB pinned expert arena). Set `PROFILE=go` for bounded agentic coding (`effort_position=end`, `reasoning_budget_tokens=768`).

### 6. Check it works

```sh
curl -s localhost:8089/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages":[{"role":"user","content":"Write is_palindrome in Python with 3 asserts."}],
  "max_tokens": 2048}' | jq -r '.choices[0].message.content'
```

## Tuning rules that held

- `LLAMA_MOE_CACHE_DIRECT_IO=0`: let experts live in the Linux page cache (`=1` cost 33% tg and 37% pp).
- `--moe-cache-cpu-share 0.0 --load-mode auto`: GPU computes cache misses; CPU share only lost speed in `llama.cpp`.
- `--cache-ram 0`: prevents `llama-server`'s default 8 GiB prompt-cache RAM from leaking RSS on long multi-turn runs.
- `-ctk q8_0 -ctv q8_0` at 32K, or **`-ctk q8_0 -ctv turbo3`** at 80K (TurboQuant build): faster than `q4_0` V and saves 68 MiB VRAM.
- `-t 6` on the 4C/8T CPU. Default CUDA fusion on (+5%).
- **Speculative decoding depends on the runtime:** in `llama.cpp`, MTP / DFlash2 were slower on this card (wider verify batches trigger more PCIe expert uploads and steal MoE cache VRAM). In **Strata**, pinning all experts in RAM + shrinking the MTP draft vocab (`draft_vocab_en.bin`, 64.9 MiB) makes `--spec 3 --spec-min-p 0.5` a clean win (85–97% acceptance, **~18 t/s**).

## Using the model well

- Reasoning effort levels: `off`, `low`, `high` (default), `xhigh`. Pass `"reasoning_effort": "xhigh"` per request.
- It thinks a lot even at `low` (1–2K tokens). With small `max_tokens`, cap thinking with `--reasoning-budget` (or `thinking_budget` in Strata) and leave **at least 768–1,536 tokens** between the budget and `max_tokens` (e.g., `thinking_budget=1024` with `max_tokens=2560`), or code gets cut off mid-function.
- For coding, `temp=0.4, top_p=0.95, top_k=20` matches Qwen4's native distribution while reducing off-by-one/delimiter typos.
- Weak spot: once committed to a slow approach it rarely backs out (see the AIME25-I-15 note in the model card).

## Repo layout

| Path | What |
|---|---|
| `scripts/build-llama.sh` | build upstream `llama.cpp` `b13405` for `sm_61` (`TURBOQUANT=1` for TurboQuant KV) |
| `scripts/quantize-q4_1emb.sh`, `quantize/` | one-tensor `token_embd` re-quant (912-rule tensor-type file, dummy imatrix) |
| `scripts/serve.sh` | `llama-server` launch (`bench`, `agent`, `long`, `long-tq`) |
| `scripts/serve-strata.sh` | Strata `0.1.79` CUDA12 + MTP 32K HTTP server wrapper (`chat`, `go`) |
| `llama-cpp-patch/pascal-mmvq.patch` | Pascal `sm_61` `mmvq` + `mmvf` patch (`b13405`) |
| `llama-cpp-patch/turboquant-sm61-b13405.patch` | TurboQuant KV (`turbo2`/`3`/`4`, ported from [TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant)) + `sm_61` `kv_rows` + `__shfl_sync` LUTs + Pascal `mmvq`/`mmvf` (`b13405`) |
| `notes/` | model card, PLE BF16 KLD report, Strata & 102/104 reports, TurboQuant `sm_61` hillclimb & Driftwood arc, earlier baselines |
| `bench/` | Magnitude bench scripts and logs, AIME25 runner and results |
| `learn/` | domain language: concept map + glossary of every term used here |
| `llms.txt` | LLM-readable map of the repo ([llmstxt.org](https://llmstxt.org) format) |
| `AGENTS.md` | rules for coding agents editing this repo |

Notes reference local paths from the original machine. Model weights are not included.
