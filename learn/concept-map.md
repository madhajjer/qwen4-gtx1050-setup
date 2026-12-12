# Concept map

## 1. The four layers

```
  MODEL          what is computed        Qwen4-35B-A3B: MoE + attention + DeltaNet + PLE + MTP
    |
  FILE           how weights are stored  GGUF, 2 shards, quantized (GSQ-RCO IQ3_XXS, token_embd Q4_1)
    |
  RUNTIME        who computes it         llama.cpp llama-server (CUDA build for sm_61 + Pascal patch)
    |
  HARDWARE       where it runs           GTX 1050 4 GiB VRAM  <-PCIe->  14 GiB RAM  <->  NVMe disk
```

Every tuning flag is a decision about **which part of the model lives on which piece of hardware**, given the file
format. Every benchmark is a measurement of the result: **speed** (pp, tg) and **quality** (AIME25, Holdout-43).

## 2. Where each part of the model lives

| Model part | Size (IQ3_XXS-Q4_1emb) | Lives in | Why there | Flag |
|---|---:|---|---|---|
| Dense spine (attention, DeltaNet, hyper-connections, router, norms) | ~1.2 GiB | VRAM | used for every token | `-ngl 99` |
| Shared experts | ~130 MiB | VRAM | used for every token | `-ngl 99` |
| Output head (`output.weight`) | ~390 MiB | VRAM | used for every token | `-ngl 99` |
| Routed experts (256 per layer, 8 used) | ~12 GiB | RAM (page cache), hot ones copied to VRAM | too big for VRAM, each used rarely | `--cpu-moe`, `--moe-cache-mib` |
| `token_embd` (input embeddings) | 303 MiB | RAM | one row looked up per token, no math | (automatic) |
| PLE n-gram table (shard 2) | 21.8 GB | disk, rows read on demand | far bigger than RAM, a few rows per token | `--lazy-mode on -ot per_layer_token_embd=CPU` |
| KV cache + recurrent state | grows with context | VRAM | read every token by attention | `-c`, `-ctk`, `-ctv` |
| MTP head (`blk.40`) | ~480 MiB | not loaded | speculative decoding was slower here | (not enabled) |

## 3. What happens for one generated token (decode)

```
token id
  -> token_embd row (RAM)            ---+
  -> PLE n-gram rows (disk, lazy)    ---+--> input vector
  -> 40 layers, each:
       mixer: 30 x DeltaNet (recurrent state)  or  10 x QSA attention (KV cache + indexer)   [GPU]
       hyper-connections mix 4 residual streams                                               [GPU]
       router picks top-8 of 256 routed experts                                               [GPU]
       routed experts: in MoE cache? -> GPU compute; else upload over PCIe from RAM -> GPU    [RAM -> PCIe -> GPU]
       shared expert always runs                                                              [GPU]
  -> output head -> logits -> sampler (temp, top-p, top-k) -> next token
```

The slowest step is moving routed-expert weights (RAM -> PCIe -> GPU). That is why the knobs that matter most are
the ones about experts: `--moe-cache-mib`, `--moe-cache-cpu-share`, `LLAMA_MOE_CACHE_DIRECT_IO`, and how much
free RAM the page cache gets.

## 4. Prompt processing (prefill) vs generation (decode)

| | pp (prefill) | tg (decode) |
|---|---|---|
| What | read the whole prompt at once | write one token at a time |
| Bound by | compute (many tokens share each weight read) | memory bandwidth (all weights read per token) |
| Knobs | `-b`, `-ub` (batch sizes) | MoE cache, Pascal `mmvq` patch, KV type |
| This setup | 127.5 t/s | 11.5-12.9 t/s |

## 5. Knob -> what it affects

| Knob | Affects | Trade-off |
|---|---|---|
| Quant type (IQ2_S vs IQ3_XXS) | quality, RAM, speed | smaller = faster and less RAM, lower quality |
| `token_embd` re-quant | RAM, quality | -700 MB; PPL unchanged, small drift (KLD 0.03 vs stock) |
| `-c` context | VRAM (KV cache) | more context = less VRAM for MoE cache = slower |
| `-ctk/-ctv` KV quant | VRAM, speed | q4_0 V saves VRAM for 80K, q8_0 is faster on Pascal |
| `--moe-cache-mib` | tg speed | bigger = more hits, but must fit beside KV + compute buffers |
| `-b/-ub` | pp speed, VRAM | bigger batches = faster prefill, bigger compute buffer |
| `--reasoning-budget` | quality, latency, truncation | more thinking = better logic, slower, risk of running out of `max_tokens` |
| speculative decoding (MTP, drafter) | tg speed | normally faster; here slower (see glossary) |

## 6. How the files in this repo relate

```
HF repo (ISTA-DASLab GSQ-RCO GGUF)
   |-- shard 1 (IQ3_XXS) --[scripts/quantize-q4_1emb.sh + quantize/tensor_types.txt]--> shard 1 (IQ3_XXS-Q4_1emb)
   |-- ngram/...Q8_0.gguf --[hardlink, renamed to <stem>-00002-of-00002.gguf]--------> shard 2
upstream llama.cpp --[scripts/build-llama.sh + llama-cpp-patch/]--> llama-server (sm_61)
llama-server + shards --[scripts/serve.sh PROFILE=bench|agent|long]--> OpenAI API on :8089
   --> bench/ (speed logs, AIME25)  --> notes/ (model card, reports)
```
