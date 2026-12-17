# Glossary

Grouped by layer. "Relates to" points at other entries in this file.

---

## A. Model

**LLM / model**
A neural network that predicts the next token from the tokens before it. Its learned numbers are **weights** (also
called parameters).
Relates to: token, weights, Qwen4-35B-A3B.

**Token**
The unit a model reads and writes: a word piece, about 3/4 of an English word on average. Speed is counted in tokens
per second.
Relates to: pp, tg, context, tokenizer.

**Weights / parameters**
The numbers inside the model. "35B" = 35 billion of them. Their storage size depends on quantization.
Relates to: quantization, tensor.

**Tensor**
A named block of weights, e.g. `blk.3.ffn_up_exps.weight`. A GGUF file is a list of tensors plus metadata.
Relates to: GGUF, tensor-type file, `-ot`.

**Qwen4-35B-A3B / Swift-Qwen4-35B-A3B**
The model. "35B" total parameters, "A3B" = about 3B **active** per token. Architecture name in GGUF: `qwen4exp`.
40 layers: 30 DeltaNet + 10 QSA attention, MoE in every layer, plus PLE, hyper-connections and an MTP head.
**Swift-Qwen4-35B-A3B** (`ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF`) is a reasoning-efficient variant whose shard 1 shares 811/911 tensors byte-for-byte with ISTA's base `IQ3_XXS` and uses the exact same PLE shard 2.
Relates to: MoE, DeltaNet, QSA, PLE, hyper-connections, MTP.

**Mixture of Experts (MoE)**
Instead of one big feed-forward block per layer, a layer has many small ones (**experts**) and a **router** that
picks a few per token. You store all of them but compute only a few, so a 35B model costs about as much per token
as a 3B one.
Relates to: router, routed experts, shared experts, active parameters, MoE cache.

**Router (gate)**
A tiny layer that scores all 256 experts for the current token and picks the **top-8**. Cheap, always on GPU.
Relates to: MoE, routed experts.

**Routed experts**
The 256 experts per layer the router chooses from. ~12 GiB in this file, far too big for 4 GiB VRAM. Each token uses
8 per layer, but different tokens use different ones. They are the main reason the setup is hard.
Relates to: `--cpu-moe`, MoE cache, page cache, PCIe.

**Shared experts**
An expert that runs for every token regardless of the router. Small, kept on GPU.
Relates to: MoE, dense spine.

**Active parameters**
Weights actually used for one token (~3B here). Sets the compute cost per token; total parameters set the storage
cost.
Relates to: MoE, tg.

**Dense spine**
Everything that is not a routed expert and runs every token: attention/DeltaNet, hyper-connections, routers, norms,
shared experts, output head. Small enough for VRAM. Offloaded with `-ngl 99`.
Relates to: VRAM, `-ngl`.

**Attention / QSA**
The layer type that lets a token look back at all earlier tokens. Qwen4 uses it in 10 of 40 layers, as QSA (a
sparse attention): an **indexer** first picks which past blocks matter, then attention reads only those. Needs the
KV cache.
Relates to: KV cache, indexer, context, flash attention.

**Indexer**
Part of QSA that keeps a compressed key per group of past tokens and scans them to choose what to attend to. Its scan
grows with context, which is why tg drops from 14.1 to 7.3 t/s between 4K and 36K.
Relates to: QSA, context, tg.

**DeltaNet / GDN (Gated DeltaNet), SSM**
The other 30 layers. A **recurrent** (state-space-model-like) layer: instead of looking back at every token, it keeps
a fixed-size **state** that it updates each token. Cost does not grow with context. The state cannot be rebuilt from
the KV cache, which matters for prompt reuse.
Relates to: recurrent state, QSA, context.

**Recurrent state**
The fixed-size memory DeltaNet carries forward (~60 MiB). Lives in VRAM.
Relates to: DeltaNet, KV cache.

**Hyper-connections (HC)**
Instead of one residual stream, the model carries 4 and mixes them in each layer with small learned matrices
(`hc_up`, `hc_down`, `hc_norm`). Part of the dense spine.
Relates to: dense spine.

**Embedding / `token_embd`**
The table that turns a token id into its first vector: one row per vocabulary entry (248K rows). Only one row is read
per token, so it lives in RAM. Re-quantized here from BF16 to Q4_1 to save ~700 MB.
Relates to: Q4_1, surgical re-quant, RAM.

**PLE (per-layer embedding) / n-gram table / Engram**
An extra, very large lookup table (`per_layer_token_embd.weight`: 40.96 GB at lossless `BF16`, or 21.8 GB at `Q8_0`) indexed by hashes of the last
few tokens (n-grams). It injects memorized knowledge cheaply: a few rows read per token, no big math. Shipped as its
own GGUF file, used as shard 2. Direct KLD testing showed `Q8_0` flips ~5–6% of top-1 tokens, so `ngram-BF16` is preferred for 0 extra VRAM. "Engram" is the name qwen.v uses for it.
Relates to: shard, lazy mode, mmap, NVMe.

**MTP (multi-token prediction) head**
An extra layer (`blk.40`) trained to guess the token after next. Drives speculative decoding. Unused in `llama.cpp` here (slower on PCIe-streamed MoE), but enabled in **Strata** with `draft_vocab_en.bin` (64.9 MiB) and `--spec 3 --spec-min-p 0.5` for 85–97% draft acceptance (~18 t/s live decode).
Relates to: speculative decoding, Strata.

**Strata (`q4-lite 0.1.79` CUDA12)**
An alternative CUDA inference engine (`~/strata-engine`) that pins the full 11.28 GiB expert arena in RAM (`STRATA_RESIDENT_HEADROOM_GIB=0.25`, needs ~13.5 GiB free RAM) and pairs it with a trimmed-vocab MTP drafter (`draft_vocab_en.bin`). Fastest 32K setup on this laptop (17.5–18.1 t/s live decode, 102/104 Full-104), while `llama.cpp` remains better for >32K context or desktop-safe RAM.
Relates to: MTP, MoE, `serve-strata.sh`.

**TurboQuant KV (`turbo2` / `turbo3` / `turbo4`)**
A KV-cache quantization scheme using a Walsh-Hadamard Transform (WHT) followed by Lloyd-Max 2/3/4-bit scalar quantization, originally implemented for `llama.cpp` in [TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant) (`feature/turboquant-kv-cache`). Ported onto upstream `llama.cpp b13405` (`llama-cpp-patch/turboquant-sm61-b13405.patch`) with two Pascal `sm_61` fixes: unlocking fused sparse QSA `kv_rows` in `fattn-vec` (pre-Turing) and replacing divergent `__constant__` centroid reads with `__shfl_sync` warp-shuffle LUTs. At 80K (`-ctk q8_0 -ctv turbo3`), it runs +18.2% faster at 13K depth (`10.72` vs `9.07` t/s) and uses 68 MiB less VRAM than `q8_0/q4_0`.
Relates to: KV cache, QSA, `fattn-vec`, `build-llama.sh`.

**Logits / sampling**
The model outputs a score per vocabulary token (logits). The **sampler** turns them into a choice:
**temperature** (randomness; 0 = always the top token), **top-k** (keep the k best), **top-p** (keep the smallest set
whose probability sums to p). Model defaults: temp 1.0, top-p 0.95, top-k 20.
Relates to: profiles (`agent` uses temp 0).

**Chat template / Jinja**
The text format that wraps system/user/assistant messages and thinking blocks into the raw prompt. Stored in the GGUF,
applied by `--jinja`.
Relates to: reasoning effort, llama-server.

**Reasoning / thinking**
The model writes a hidden chain of thought before the answer. Improves hard logic, costs tokens and time.
Relates to: reasoning effort, reasoning budget, max_tokens.

**Reasoning effort**
A level set through the chat template: `off`, `low`, `high` (default), `xhigh`. Sent per request as
`"reasoning_effort"`.
Relates to: reasoning budget.

**Reasoning budget**
A hard cap on thinking tokens (`--reasoning-budget N`, -1 = no cap). Unlike effort, it is enforced by the server.
Leave >= 768 tokens between the budget and `max_tokens`.
Relates to: max_tokens, truncation.

**max_tokens / truncation**
The request's cap on output tokens. If thinking uses it all, the answer gets cut off (a "parse" or EOF failure in the
coding benchmark).
Relates to: reasoning budget.

**Context / context window (`-c`)**
How many tokens (prompt + output) the model can see at once. Native 1M; limited to 32K or 80K here by VRAM for the KV
cache.
Relates to: KV cache, indexer, VRAM.

---

## B. File format and quantization

**GGUF**
llama.cpp's model file format: metadata (architecture, tokenizer, chat template, split info) + tensors, each with its
own quant type. Can be memory-mapped.
Relates to: shard, quantization, mmap.

**Shard / split**
A GGUF spread over several files named `<stem>-0000N-of-0000M.gguf`. Metadata `split.no` / `split.count`
says which part a file is. llama.cpp is given shard 1 and builds the other names from its stem, so shard 2 must be
renamed to match. Here: shard 1 = model (911 tensors), shard 2 = PLE table (1 tensor).
Relates to: GGUF, PLE.

**Quantization**
Storing weights with fewer bits (e.g. 3 instead of 16) in blocks that share a scale. Smaller file, less memory
bandwidth per token, some quality loss.
Relates to: quant types, imatrix, GSQ-RCO, BF16 recovery.

**Quant types (bits per weight, roughly)**
- **BF16** (16): full precision reference.
- **Q8_0** (8.5): near-lossless. Used for the PLE table and KV cache.
- **Q4_0 / Q4_1** (4.5 / 5): simple 4-bit blocks; Q4_1 adds an offset, so slightly better. Used for `token_embd`.
- **K-quants: Q4_K, Q5_K, Q6_K** (4.5-6.6): smarter block layout; used for sensitive dense tensors and the output head.
- **I-quants: IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS** (~2.5-4.3): use lookup tables (codebooks) to get good quality at very
  low bits. Used for routed experts.
- **Q2_K_XL**: a 2-bit k-quant mix.

The file name (IQ3_XXS) names the main type; real files mix types per tensor.
Relates to: GSQ-RCO, tensor-type file.

**GSQ-RCO**
The method ISTA-DASLab used to make these GGUFs: a calibrated quantization (GSQ) with a per-tensor type allocation
(RCO) that chooses which tensors get more bits. Their IQ3_XXS recovers ~100% of BF16 benchmark scores.
Relates to: quantization, BF16 recovery, tensor-type file.

**BF16 recovery %**
Quantized model's benchmark score divided by the full-precision model's. 100.2% (IQ3_XXS) means no measurable loss;
95.3% (IQ2_S) means a small loss.
Relates to: GSQ-RCO, benchmarks.

**Surgical re-quant**
Re-quantizing only selected tensors and copying the rest byte-for-byte. Here: only `token_embd` BF16 -> Q4_1.
Done with `llama-quantize --tensor-type-file`.
Relates to: tensor-type file, imatrix, token_embd.

**Tensor-type file (`quantize/tensor_types.txt`)**
912 rules `^tensor_name$=type` telling `llama-quantize` the exact type of each tensor, set to each tensor's
current type except `token_embd`. That is how the 910 calibrated tensors stay unchanged.
Relates to: surgical re-quant.

**imatrix (importance matrix)**
Statistics of which weights matter most, used by low-bit quantizers. `llama-quantize` refuses to make IQ types
without one. Since nothing is really re-quantized to IQ here, a 32-byte **dummy imatrix** satisfies that check.
Relates to: surgical re-quant, I-quants.

---

## C. Runtime (llama.cpp)

**llama.cpp / upstream**
The open-source C/C++ inference engine (`ggml-org/llama.cpp`). **Upstream** = the original repo. Qwen4 support
(PR #33626) and the MoE cache (#33698, #33966) are merged there.
Relates to: llama-server, llama.cpp-quark.

**llama.cpp-quark**
`empero-org/llama.cpp-quark`, the fork the results were measured on. It is a plain mirror of upstream (0 commits
ahead), so the build uses upstream at the same commit `f6c2b72`.
Relates to: upstream.

**ggml**
The tensor library inside llama.cpp; has backends for CPU, CUDA, Vulkan, etc.
Relates to: CUDA, backend.

**llama-server**
llama.cpp's HTTP server. Loads the model once and serves an OpenAI-compatible API (`/v1/chat/completions`).
Relates to: OpenAI API, profiles.

**OpenAI-compatible API**
The request/response format most chat clients speak. Point any such client at `http://localhost:8089/v1`.
Relates to: llama-server.

**`llama-quantize`, `llama-bench`**
llama.cpp tools: change quant types; measure pp/tg.
Relates to: surgical re-quant, pp, tg.

**Offload / `-ngl` (n-gpu-layers)**
How many layers go to the GPU. 99 = all of them (the dense part; routed experts are excluded by `--cpu-moe`).
Relates to: dense spine, `--cpu-moe`.

**`--cpu-moe`**
Keep all routed-expert tensors in host RAM instead of VRAM.
Relates to: routed experts, MoE cache.

**`-ot` / `--override-tensor`**
Place tensors matching a pattern on a chosen device, e.g. `per_layer_token_embd=CPU` keeps the PLE table off the GPU.
Relates to: PLE.

**MoE cache (`--moe-cache-mib`)**
A VRAM area holding recently used routed experts. On a **hit**, the GPU computes the expert directly. On a **miss**,
the expert is uploaded from RAM over PCIe (or computed on the CPU, see cpu-share). 1,088 MiB here (768 for 80K).
Relates to: routed experts, PCIe, cpu-share, pins.

**`--moe-cache-cpu-share`**
Fraction of cache misses computed on the CPU instead of uploaded to the GPU. 0.0 here: the 4-core CPU is slower at
I-quant math than PCIe + GPU.
Relates to: MoE cache.

**`--load-mode`**
How weights are read at load: `mmap`, `none` (read into memory), `auto`. `auto` was fastest here.
Relates to: mmap.

**Pins (MoE cache pins)**
Experts kept permanently in the cache. PR #33966 skips direct-I/O re-reads for pinned experts.
Relates to: MoE cache, direct I/O.

**mmap (memory mapping)**
The file is mapped into memory; the OS reads pages from disk only when touched and keeps them in the page cache.
Relates to: page cache, lazy mode.

**Page cache**
Free RAM the Linux kernel uses to keep recently read file data. Routed experts live here; every MB another program
takes is a MB of experts that must come from disk again. Why you stop other model servers.
Relates to: RAM, direct I/O.

**Direct I/O (`LLAMA_MOE_CACHE_DIRECT_IO`)**
Reading the file while bypassing the page cache. =1 forces misses to go to NVMe (2.55 GB/s) instead of RAM; it cost
33% tg here, so it is set to 0.
Relates to: page cache, MoE cache.

**Lazy mode (`--lazy-mode on`)**
Read rows of huge lookup tables (the PLE table) from disk on demand instead of loading them. Needs mmap.
Relates to: PLE, mmap.

**`--fit`**
llama.cpp's automatic sizing of layers/context to free VRAM. Turned off because everything is set by hand.

**KV cache, `-ctk` / `-ctv`**
Stored keys (K) and values (V) of past tokens for attention layers, so they are not recomputed. Size grows with
context. Can be quantized: q8_0 (default here) or q4_0 V for 80K.
Relates to: context, QSA, VRAM.

**Flash attention (`-fa on`)**
A faster, memory-saving way to compute attention; needed for quantized KV.
Relates to: KV cache.

**Batch / ubatch (`-b`, `-ub`)**
How many prompt tokens are processed per step during prefill. Bigger = faster pp but a bigger VRAM compute buffer.
Relates to: pp, VRAM.

**Threads (`-t`)**
CPU threads for CPU-side work. 6 on the 4-core / 8-thread CPU.

**`-np` (parallel slots)**
Number of requests served at once. 1, to give all memory to one conversation.

**Kernel fusion (`GGML_CUDA_DISABLE_FUSION`)**
Combining several GPU operations into one kernel launch. On by default; +5% here.
Relates to: CUDA kernel.

**Speculative decoding / drafter / MTP**
A cheap predictor (a small **draft** model like DFlash2, or the MTP head) guesses several tokens; the big model
verifies them in one batch. Usually faster. Here slower: a batch of tokens touches more distinct experts (more PCIe
uploads), and the drafter steals MoE-cache VRAM.
Relates to: MTP, MoE cache, PCIe.

**Profiles (`scripts/serve.sh`)**
Preset flag sets: `bench` (32K, uncapped thinking), `agent` (budget 1024, temp 0), `long` (80K, q4_0 V,
smaller cache).
Relates to: reasoning budget, context, KV cache.

**Magnitude**
The runtime used before this setup (version 0.3.21, Vulkan backend). Baseline: 9.0 t/s tg, 64.8 t/s pp.
Relates to: Vulkan, baseline.

---

## D. Hardware

**GPU / VRAM**
The graphics card (GTX 1050 Mobile) and its own fast memory (4 GiB, 112 GB/s). Holds the dense spine, KV cache, MoE
cache, compute buffers. The tightest resource: ~3.8 of 4 GiB used.
Relates to: dense spine, MoE cache, KV cache.

**RAM**
System memory (14 GiB). Holds routed experts (page cache) and `token_embd`.
Relates to: page cache.

**PCIe**
The bus between CPU/RAM and GPU (Gen3 x16 here). Routed-expert uploads on cache misses travel over it; it is the
main decode bottleneck.
Relates to: MoE cache.

**NVMe / USB SSD**
Disks. The internal NVMe (2.55 GB/s) holds the model; the USB SSD (445 MB/s) worked but slower. The PLE table is read
from disk on demand.
Relates to: lazy mode, direct I/O.

**CUDA**
NVIDIA's GPU programming platform. CUDA 12.x is required: CUDA 13 dropped Pascal.
Relates to: sm_61.

**Pascal / sm_61 / compute capability**
The GPU generation (GTX 10-series) and its CUDA architecture code (6.1). The build targets it with
`-DCMAKE_CUDA_ARCHITECTURES=61`. Pascal has no tensor cores; integer math uses **DP4A**.
Relates to: DP4A, mmvq patch.

**DP4A**
A Pascal instruction that multiplies four 8-bit numbers and adds them in one step. llama.cpp's quantized math on
Pascal is built on it.
Relates to: mmvq.

**Kernel, warp, CTA**
A **kernel** is a function that runs on the GPU. Threads run in groups of 32 (**warps**); warps are grouped into
blocks (**CTAs**) that share fast memory and can synchronize.
Relates to: mmvq patch.

**GEMV / mmvq**
Matrix x vector multiply, the core of decode (one token = one vector). `mmvq` is llama.cpp's CUDA kernel for it on
quantized weights.
Relates to: Pascal mmvq patch, tg.

**Pascal mmvq patch (`llama-cpp-patch/pascal-mmvq.patch`)**
For single-token decode on Pascal: 1 warp per CTA (no synchronization) and 2 rows per block. Decode on the 1050's 5
small SMs is limited by memory bandwidth, so less coordination is faster.
Relates to: mmvq, sm_61.

**Vulkan**
A cross-vendor GPU API. Magnitude used it; the CUDA build is faster on this card.
Relates to: Magnitude.

---

## E. Measurement

**pp (prompt processing, prefill)**
Speed of reading the prompt, tokens/s. Measured on a 2.1K-token prompt. 127.5 t/s here.
Relates to: batch, tg.

**tg (token generation, decode), tg128**
Speed of writing the answer, tokens/s. tg128 = generate 128 tokens. 11.5-12.9 t/s here.
Relates to: MoE cache, PCIe, indexer.

**Speed at depth**
tg measured after the context already holds N tokens. Drops with depth because of the QSA indexer.
Relates to: indexer, context.

**Peak VRAM / min available RAM**
Highest GPU memory used, and lowest free system memory during a run. Safety margins against out-of-memory.

**Benchmarks**
- **AIME25**: 30 hard competition math problems (2025 AIME). Score = exact answers. 28/30 here.
- **Holdout-43**: 43 private Go coding tasks run through **verify-loop** (the model writes code, it is built and
  tested, the model gets one repair attempt). **In-envelope** tasks fit the harness's expected task shape (30);
  **OOE** (out of envelope) tasks are harder or differently shaped (13). 37/43 here.
- **is_palindrome**: a smoke test: write the function plus 3 asserts, then run them.
Relates to: BF16 recovery, reasoning budget.

**KLD (KL divergence), same top-1**
How far a quant's next-token probabilities move from a reference model, averaged over a text (`llama-perplexity
--kl-divergence`). 0 = identical. **Same top-1** = share of positions where both pick the same most likely token.
Catches drift that perplexity hides: Q4_1emb keeps PPL unchanged but has KLD 0.026-0.036 vs stock IQ3_XXS.
Relates to: BF16 recovery, quant types.

**Hill-climb**
Changing one knob at a time, keeping what improves speed, until nothing does. How the flags in `serve.sh` were
chosen (see `notes/report-2026-12-10-*`).
