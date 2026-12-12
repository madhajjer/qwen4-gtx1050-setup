# Qwen4-35B-A3B on a 4 GiB GTX 1050 laptop

New to the terms below? Start with [`learn/`](learn/README.md). Hugging Face page: https://huggingface.co/madhajjer/Qwen4-35B-A3B-GTX1050-setup

Run Qwen4-35B-A3B (35B MoE, ~3B active per token) locally on an old gaming laptop with a
4 GiB Pascal GPU and 14 GiB RAM, through upstream llama.cpp's OpenAI-compatible `llama-server`.

## What a working setup gets you

| | IQ3_XXS-Q4_1emb (primary, best quality) | IQ2_S-Q4emb (speed tier) |
|---|---|---|
| Context | 32K (80K with the `long` profile) | 32K / 8K |
| Prompt processing (2.1K prompt) | **127.5 t/s** | 150.5 t/s |
| Generation (tg128) | **11.5-12.9 t/s** | 15.4-16.4 t/s at 32K, 17.9-18.2 t/s at 8K |
| Load time | ~10 s | 4-8 s |
| Peak VRAM / min free RAM | 3,779 MiB / 6.2 GB | 3,903 MiB / 11.0 GB |
| Quality vs BF16 (5-bench recovery, GSQ-RCO card) | 100.2% | 95.3% |
| KLD vs stock IQ3_XXS, wiki / Go ([report](notes/report-2026-12-12-q4_1emb-kld.md)) | 0.026 / 0.036 (PPL unchanged) | 0.229 / 0.382 |

Measured capability (IQ3_XXS-Q4_1emb):

- **AIME25: 28/30 (93.3%)** with uncapped thinking (27/30 at 32K; one context-truncated problem recovered at 80K).
  Zero repetition loops across all 30 problems, coherent up to ~40K tokens of reasoning.
- **Holdout-43 (Go coding, verify-loop): 37/43 (86%)**, 30/30 in-envelope tasks. Best local model measured on this box.
- At long context, generation slows smoothly: 14.1 / 11.7 / 9.9 / 7.3 t/s at 4K / 12K / 20K / 36K.

Versus the previous setup (Magnitude 0.3.21, Vulkan, IQ2_S): 1.7-1.9x faster generation, 2x faster prefill,
10-20x faster load, ~6 GB more free RAM.

## Hardware this was tuned on

| Part | Spec |
|---|---|
| Laptop | ASUS ROG GL553VD |
| GPU | GTX 1050 Mobile, 4 GiB, Pascal `sm_61`, 112 GB/s (display on the Intel iGPU, so VRAM is ~empty) |
| CPU | i7-7700HQ, 4C/8T, AVX2 |
| RAM | 14 GiB |
| Disk | NVMe (2.55 GB/s) for the model; a USB SSD worked but slower |
| OS | Ubuntu, CUDA 12.4, gcc-12 |

Other 4 GiB Pascal/Turing cards should work with the same flags; re-tune `--moe-cache-mib` to your free VRAM.

## How it works

- **GSQ-RCO quantization** (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`): calibrated mixed-type GGUF that keeps
  ~BF16 quality at IQ3_XXS size.
- **Surgical re-quant of one tensor**: only `token_embd.weight` goes BF16 -> Q4_1 (970 -> 303 MiB). The 910
  calibrated tensors are copied byte-for-byte. Perplexity is unchanged; KLD vs stock is 0.026-0.036 (IQ2_S: 0.23-0.38).
  Saves ~700 MB RAM, which on a 14 GiB box is the difference between
  experts staying in page cache or not.
- **Dense layers on GPU, routed experts in RAM** (`-ngl 99 --cpu-moe`), with llama.cpp's **MoE cache**: 1,088 MiB
  of VRAM holds hot experts, misses are uploaded over PCIe and computed on the GPU (`--moe-cache-cpu-share 0.0`).
  The 4-core CPU is slower at IQ dequant than PCIe + GPU.
- **The 21.8 GB PLE n-gram table** (shard 2) stays on disk and is read lazily on the CPU
  (`--lazy-mode on -ot per_layer_token_embd=CPU`).
- **A Pascal decode patch** (`llama-cpp-patch/pascal-mmvq.patch`): 1 warp per CTA and 2 rows per block in
  single-token `mmvq`, since decode on 5 small SMs is bandwidth-bound.

## Setup

### 1. Prerequisites

- NVIDIA driver with CUDA 12.x (**not 13**: CUDA 13 drops Pascal), `nvcc`, `gcc-12`, `cmake`, `git`
- ~40 GB free on a fast disk, 14 GiB+ RAM

### 2. Build llama.cpp

```sh
./scripts/build-llama.sh            # clones ggml-org/llama.cpp to ~/llama.cpp, pins f6c2b72, applies the patch
REF=master ./scripts/build-llama.sh # optional: latest upstream (patch applies; flags untested)
```

### 3. Download the model

```sh
uvx --from huggingface_hub hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --local-dir ~/models/qwen4-stock
```

Shard 1 is 15.5 GB, the n-gram table 21.8 GB.

### 4. Re-quantize the embedding (optional but recommended)

```sh
mkdir -p ~/models/qwen4
./scripts/quantize-q4_1emb.sh \
  ~/models/qwen4-stock/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  ~/models/qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Q4_1emb-00001-of-00002.gguf
ln ~/models/qwen4-stock/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
   ~/models/qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Q4_1emb-00002-of-00002.gguf
```

llama.cpp finds shard 2 by name, so it must sit next to shard 1 as `<stem>-00002-of-00002.gguf`, where `<stem>` is
shard 1's name minus `-00001-of-00002.gguf` (a hardlink or symlink avoids a second 21.8 GB copy; use `cp` across
filesystems). The stem can be anything: the n-gram file already carries `split.no=1, split.count=2` metadata. Left
under its download name, loading fails with `failed to load GGUF split from .../<stem>-00002-of-00002.gguf`. Skip this step to run the stock shard 1
directly; it costs ~700 MB more RAM.

### 5. Serve

```sh
MODEL=~/models/qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Q4_1emb-00001-of-00002.gguf ./scripts/serve.sh
```

| `PROFILE=` | Use | Settings |
|---|---|---|
| `bench` (default) | math, benchmarks, hard reasoning | 32K, uncapped thinking, temp 1.0 / top-p 0.95 / top-k 20 |
| `agent` | agentic coding with tight `max_tokens` | 32K, `--reasoning-budget 1024`, temp 0 |
| `long` | very long chains of thought | 80K, K q8_0 / V q4_0, moe-cache 768 MiB |

### 6. Check it works

```sh
curl -s localhost:8089/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages":[{"role":"user","content":"Write is_palindrome in Python with 3 asserts."}],
  "max_tokens": 2048}' | jq -r '.choices[0].message.content'
```

Expect ~10 s to ready, `nvidia-smi` near 3.8 GiB used, and 11-13 t/s in the server log's `eval time` line.

## Tuning rules that held

- `LLAMA_MOE_CACHE_DIRECT_IO=0`: let experts live in the Linux page cache. `=1` cost 33% tg and 37% pp.
- `--moe-cache-cpu-share 0.0 --load-mode auto`: GPU computes cache misses; CPU share only lost speed.
- `-ctk q8_0 -ctv q8_0`: faster than q4_0 KV on Pascal. Default CUDA fusion on (+5%).
- `-t 6` on the 4C/8T CPU.
- **No speculative decoding.** Built-in MTP and a DFlash2 drafter were both slower: verifying a batch touches more
  distinct experts (more PCIe uploads) and the draft model steals moe-cache VRAM.
- Close other RAM users (another model server cost ~750 MB of expert cache).

## Using the model well

- Reasoning effort levels: `off`, `low`, `high` (default), `xhigh`. Pass `"reasoning_effort": "xhigh"` per request.
- It thinks a lot even at `low` (1-2K tokens). With small `max_tokens`, cap thinking with `--reasoning-budget` and
  leave **at least 768 tokens** between the budget and `max_tokens`, or code gets cut off mid-function.
- `off` stops truncation but hurts multi-constraint logic; a bounded budget (768-1024) is the better trade.
- Weak spot: once committed to a slow approach it rarely backs out (see the AIME25-I-15 note in the model card).

## Repo layout

| Path | What |
|---|---|
| `scripts/build-llama.sh` | build upstream llama.cpp for `sm_61` with the patch |
| `scripts/quantize-q4_1emb.sh`, `quantize/` | the one-tensor re-quant (912-rule tensor-type file, dummy imatrix) |
| `scripts/serve.sh` | launch with the tuned flags |
| `llama-cpp-patch/pascal-mmvq.patch` | Pascal single-token decode patch |
| `notes/` | model card, CUDA hill-climb report, Magnitude baseline, handoffs |
| `bench/` | Magnitude bench scripts and logs, AIME25 runner and results |
| `learn/` | domain language: concept map + glossary of every term used here |
| `llms.txt` | LLM-readable map of the repo ([llmstxt.org](https://llmstxt.org) format) |
| `AGENTS.md` | rules for coding agents editing this repo |

Results were measured on `empero-org/llama.cpp-quark` @ `f6c2b72`, a plain mirror of `ggml-org/llama.cpp`
(0 commits ahead; the qwen4 model #33626 and moe-cache #33698 / #33966 PRs are merged upstream).
Notes reference local paths from the original machine. Model weights are not included.
