---
name: Qwen4-35B-A3B & Swift-Qwen4-35B-A3B GSQ-RCO (IQ3_XXS-Q4_1emb + ngram-BF16) — Ubuntu GTX 1050 CUDA model card
description: Empirical model card for UkisAI/ISTA-DASLab Qwen4-35B-A3B GSQ-RCO (surgically quantized Q4_1emb + lossless ngram-BF16 PLE) on Ubuntu Linux 7.0 + GTX 1050 4 GiB CUDA sm_61 (llama.cpp-quark), updated 2026-12-14
metadata:
  type: model-card
  host: ubuntu-gtx1050
  date: 2026-12-15
  status: tested
---

# Model Card Result: `Swift-Qwen4-35B-A3B` & `Qwen4-35B-A3B` (`GSQ-RCO IQ3_XXS-Q4_1emb` + `ngram-BF16`) on Ubuntu GTX 1050 (`sm_61` CUDA)

## 1. Identity & Artifacts
- **Active Default Primary (`Swift` + `ngram-BF16` — Long-CoT / Web / General Daily Driver):**
  - Source repo: `ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF` (Apache-2.0; 811/911 shard-1 tensors byte-for-byte identical to ISTA's `IQ3_XXS`, 100 Swift reasoning-efficient attention tensors).
  - Shard 1: `/data/models/swift-qwen4-iq3xxs-q41emb/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Q4_1emb-00001-of-00002.gguf` (`14,838,644,960` bytes / `13.82 GiB`, `token_embd.weight` `BF16` → `Q4_1` `303 MiB`, saving `~700 MB` RAM vs stock `15.54 GB`).
  - Shard 2 (shared PLE): symlink → `/data/models/qwen4-ngram-bf16/Qwen4-35B-A3B-ngram-BF16.gguf` (`40,960,917,696` bytes / `38.15 GiB`, lossless `BF16` `per_layer_token_embd.weight`, lazy-loaded on CPU from `/data`). Replaces deleted `21.76 GB` `ngram-Q8_0` (`0.0211` Wiki / `0.0294` Go KLD eliminated for 0 VRAM; see `report-2026-12-14-qwen4-ple-bf16-vs-q8.md`).
- **Base `Qwen4-35B-A3B` Secondary (NVMe — Short-Cap Go `verify-loop` & AIME25 Baseline, `100.2%` BF16 5-bench recovery):**
  - Source repo: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (Apache-2.0).
  - Shard 1: `/run/media/hajir/BEB6E9C1B6E979F3/models/qwen4-iq3xxs-q41emb/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Q4_1emb-00001-of-00002.gguf` (`14,838,645,024` bytes / `13.82 GiB`, 910 GSQ-RCO tensors preserved byte-for-byte + `token_embd.weight` `BF16` → `Q4_1` `303 MiB`).
  - Shard 2: symlink → `/data/models/qwen4-ngram-bf16/Qwen4-35B-A3B-ngram-BF16.gguf` (shared `40.96 GB` `BF16` PLE).
- **Speed Backup (`/data` — Fast Tier, `95.3%` BF16 recovery):**
  - Shard 1: `/data/models/qwen4-iq2s-q4emb-backup/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-Q4emb-00001-of-00002.gguf` (`12,655,337,760` bytes / `11.79 GiB`, `token_embd.weight` `BF16` → `Q4_0` `273 MiB`).
- **Stock Backups (`/data`):**
  - `IQ3_XXS` stock shard 1 (`15,537,914,144` bytes): `/data/models/qwen4-iq3xxs-stock/`
  - `IQ2_S` stock shard 1 (`13.39 GB`): `/data/qwen4-stock-shard1-backup/`
- **Architecture:** `qwen4exp` (256 routed experts, top-8 active, 40 layers + `blk.40` built-in MTP head, 10 full-attention QSA layers w/ indexer + 30 DeltaNet SSM layers, 4-stream hyper-connections, `1M` native context, `40.96 GB` `BF16` PLE n-gram table).
- **GGUF Default Sampling Metadata:** `temperature=1.0`, `top_p=0.95`, `top_k=20`; chat template supports reasoning preservation by default (`--no-reasoning-preserve` to disable for single-turn evals).
- **Runtime:** `/home/hajir/llama.cpp-quark/build/bin/llama-server` (CUDA 12.4 `V12.4.131`, `CMAKE_CUDA_ARCHITECTURES=61`, commit `f6c2b72`: `qwen4exp` PR #33626, `moe-cache` Direct I/O PR #33698, `moe_cache_pins` PR #33966, local Pascal `mmvq(2, 1)` patch).
- **Box:** Ubuntu Linux 7.0, Intel Core i7-7700HQ (`4C/8T`), `14 GiB` RAM, NVIDIA GeForce GTX 1050 Mobile (`4,096 MiB` VRAM, Pascal `sm_61`, `112 GB/s`; display on Intel iGPU, `7 MiB` idle VRAM), internal NVMe `ntfs3` (`2.55 GB/s`), USB SSD `/data` (`445 MB/s`).

---

## 2. CUDA `sm_61` Fit & Speed Summary (vs Prior Magnitude Vulkan)

All `llama.cpp-quark` runs use `LLAMA_MOE_CACHE_DIRECT_IO=0 GGML_CUDA_DISABLE_FUSION=0 -ngl 99 --cpu-moe --moe-cache-cpu-share 0.0 --load-mode auto --lazy-mode on -ot per_layer_token_embd=CPU --fit off -np 1 -fa on -ctk q8_0 -ctv q8_0 -t 6 --jinja`.

| Variant & Profile | Context | `--moe-cache-mib` | `-b / -ub` | Load | `pp` (2.1K) | `tg128` | Peak VRAM | Min Avail RAM |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Magnitude `0.3.21` Vulkan `IQ2_S-Q4emb` (old baseline) | 32K | — | — | `77 s` | `64.8 t/s` | `9.0 t/s` | `3,720 MiB` | `4.94 GB` |
| **`Swift IQ3_XXS-Q4_1emb + ngram-BF16` `32K` Strata Serve (`k8v4` + MTP)** | **32K** | `EC=40` | `PREFILL=512` | **`~20 s`** | **`88.0` (6K) · `84.0` (live)** | **`18.1 t/s` live med (`15.4–18.7`)** | `4,020 MiB` | `~1.0 GB` (`13.5` req) |
| **`Swift IQ3_XXS-Q4_1emb + ngram-BF16` `32K` Balanced (`llama.cpp` Default)** | **32K** | **`1088`** | `1024 / 512` | **`~15 s`** | **`143.7 t/s` warm (`69.0` cold)** | **`13.1–13.9 t/s`** | `3,779 MiB` | `6.22 GB` |
| **`Swift IQ3_XXS-Q4_1emb + ngram-BF16` `80K` Long-CoT (`q8_0 K / q4_0 V`)** | **80K** | **`768`** | `512 / 256` | **`~54 s`** | **`61.3 t/s` live med** | **`10.9 t/s` live med (`8.6–13.0`)** | `3,894 MiB` | `12.1 GB` |
| `Base IQ3_XXS-Q4_1emb` CUDA `32K` Balanced (`ngram-Q8_0` hist.) | 32K | `1088` | `1024 / 512` | `~10 s` | `127.5 t/s` (1.97×) | `11.5–12.9 t/s` (+43%) | `3,779 MiB` | `6.22 GB` |
| `Base IQ3_XXS-Q4_1emb` CUDA `80K` Long-CoT (`q8_0 K / q4_0 V`, `Q8_0` hist.) | 80K | `768` | `512 / 256` | `~3 s` | — | `14.1 → 7.3 t/s` (4K→36K) | `3,975 MiB` | `12.1 GB` |
| `IQ2_S-Q4emb` CUDA `32K` Balanced | 32K | `1344` | `1024 / 512` | `8 s` | `150.5 t/s` (2.32×) | `15.4–16.4 t/s` (1.71×) | `3,903 MiB` | `11.0 GB` |
| `IQ2_S-Q4emb` CUDA `32K` Max-TG | 32K | `1408` | `512 / 256` | `17 s` | `102.5 t/s` (1.58×) | `16.0–16.9 t/s` (1.78×) | `3,941 MiB` | `11.3 GB` |
| `IQ2_S-Q4emb` CUDA `8K` Max-TG | 8K | `1792` | `512 / 256` | `4 s` | `113.7 t/s` (1.75×) | `17.9–18.2 t/s` (1.93×) | `3,955 MiB` | `11.5 GB` |

### Hardware Tuning Rules Locked In for GTX 1050 (4 GiB) + 14 GiB RAM
- **`LLAMA_MOE_CACHE_DIRECT_IO=0` (mandatory):** Routed experts (`10.1 GiB` for `IQ2_S`, `~12.2 GiB` for `IQ3_XXS`) stay mostly hot in Linux RAM page cache; `DIRECT_IO=1` dropped `tg/s` by 33% and `pp` by 37% by forcing misses to `2.55 GB/s` NVMe.
- **`--moe-cache-cpu-share 0.0` + `--load-mode auto`:** PCIe Gen3 x16 upload + GTX 1050 CUDA compute beats 4-core i7-7700HQ CPU `IQ2_S`/`IQ3_XXS` dequantization.
- **`GGML_CUDA_DISABLE_FUSION=0` + `-t 6` + `-ctk q8_0 -ctv q8_0`:** Default CUDA fusion beat `DISABLE_FUSION=1` by +5.3% on `IQ2_S` MoE (unlike dense `Q4_0` in Issue #32229); `q8_0` KV beat `q4_0` KV on Pascal.
- **Speculative drafting on 4 GiB VRAM (`llama.cpp` vs `Strata`):** In `llama.cpp-quark`, both built-in `draft-mtp` (`14.82` at `dmax=1`, `12.92` at `dmax=2`) and `DFlash2 Q4_K_M` (`7.04` prose / `8.36` code at `dmax=4`) were slower than no-drafter because batch verification multiplies unique routed-expert PCIe uploads while stealing `~384–512 MiB` from `--moe-cache-mib`. In **`Strata 0.1.79` CUDA12**, however, MTP with `--mtp-draft-vocab draft_vocab_en.bin` (`64.9 MiB` head), `--spec 3`, `--kv k8v4`, and `STRATA_PREFILL_CPU_SHARE=auto` **wins decisively** (`18.1 tok/s` live decode, `86–97%` acceptance, `1.75×` faster `verify-loop-web` with 100% check parity) when ~13.5 GiB RAM is free for its pinned 11.28 GiB expert arena.
- **Keep `magnitude` stopped:** Frees `~750 MB` RAM directly into hot expert page cache.

---

## 3. Capability Benchmarks (`Full-104`, `Holdout-43`, & `AIME25`)
- **`Full-104` (`verify-loop`, `Dev-61` + `Holdout-43`, `H1`, `seed=1`, single pass — `Swift-Qwen4` + `ngram-BF16` on Strata `0.1.79` CUDA12 + MTP `32K`):**
  - **All-time local Full-104 record (`102 / 104 = 98.1%`, Phase 2b formula):** **`102 / 104 (98.1%)`** in `2h 37m 03s` (`156.3m` bench wall, `61/61 = 100.0%` Dev, `41/43 = 95.3%` Holdout, `59/59 = 100.0%` ENV, `43/45 = 95.6%` OOE, `83/104 = 79.8%` Call-1 solves, `149` calls, `110,144` output tokens, `17.5 t/s` med decode, `0` OOMs, `0` restarts) using Go `1.26` + `G7-size >= 50` + `fixFuncBrace` + `compactBodyStructure` + `PI_MAX_TOKENS=2560` + `PI_TOP_K=20, PI_TOP_P=0.95, PI_TEMPERATURE=0.4` + `PI_STEER_FORM=1` + `PI_SEQ_ADAPTIVE=1` (`PI_MAX_SEQ_STEPS=6`). Paired **`+17 / −0` (`p = 0.000015`)** and `16.5m` faster than the stock `85/104` baseline (`report-2026-12-15-strata-swift-qwen4-100of104.md`).
  - **Prior stock-harness baseline (`85 / 104 = 81.7%`):** `2h 53m 21s` (`52/61 = 85.2%` Dev, `33/43 = 76.7%` Holdout; `56/59 = 94.9%` ENV, `29/45 = 64.4%` OOE; `66/104 = 63.5%` Call-1 solves; `142,977` output tokens; `17.9 t/s` median live decode, `85.3 t/s` uncached prefill, `85.0%` MTP acceptance, `59.4%` prompt-token KV reuse, `0` OOMs / `0` 503s; see [`report-2026-12-15-strata-swift-qwen4-full104.md`](report-2026-12-15-strata-swift-qwen4-full104.md)).
- **`Holdout-43` (`verify-loop`, Go coding):**
  - `IQ2_S-Q4emb` (Magnitude, Run 1 `low` + Run 2 `none`): `33/43 (76.7%)` — `28/30` In-Env, `5/13` OOE.
  - `IQ3_XXS-Q4_1emb` (CUDA, `--reasoning-budget 1024`, 10 failing tasks): Recovered **`+4/10`** (`G-2013/T-002`, `G-2020/T-003` First-1, `G-2021/T-002` First-1, `G-2022/T-004`).
  - Combined `Qwen4-35B-A3B` Standing: **`37/43 (86.0%)`** — **`30/30 (100.0%)` In-Envelope**, `7/13 (53.8%)` OOE (**#1 local model on this box**, beating `Inkling-2-Mini Q2_K_XS` `36/43`, `Bonsai 2.5 27B` `31/43`, `Spark-4B-SFT` `26/43`).
  - `--reasoning-budget 768` verification (3 EOF-truncated `parse` tasks): Eliminated **100% of EOF truncations (`3/3 → 0/3`)**; `G-2018/T-001` advanced to `heldout` (`34/40` lines, passed all public tests).
- **`AIME25` (`30` problems, `IQ3_XXS-Q4_1emb`, uncapped `--reasoning-budget -1`, `temp=1.0, top_p=0.95, top_k=20`):**
  - **Standard `32K` Run (`high` on `I-01`–`I-14`, switched to `xhigh` on 1st fail from `I-15`–`II-15`):** **`27 / 30 (90.0%)`** (`13/15` Part I, `14/15` Part II, sweeping `II-13`, `II-14`, `II-15`; `6h 50m`, `avg 8,482` tok, `0` repetition loops across all 30 problems). Only **1** wrong answer (`II-09`: `150` vs `149`); the other 2 misses (`I-14`, `I-15`) were pure `32K` context-cap truncations (`27/28 = 96.4%` on non-truncated completions).
  - **`80K` Mixed-KV (`-ctk q8_0 -ctv q4_0`, `c768`, `xhigh`) Retry on Truncations:** Recovered **`AIME25-I-14`** (`PASS 60` in `17,391` tok / `24m50s`, `rep=0` → **`28 / 30 = 93.3%`** with `I-14` recovered). `I-15` remained coherent through `~40K` tokens (`rep=0`, `7.3 t/s` @ `36K`) but fell into a sunk-cost casework framing (see Quirk #5 below).

---

## 4. Empirical Code-Generation & Thinking/Reasoning Quirks

### Thinking & Reasoning Flairs
1. **Native effort levels (`off`, `low`, `high`, `xhigh`) — no `max` level:** The GGUF Jinja chat template only supports `off`, `low`, `high` *(default when omitted)*, and `xhigh`. Omitting `reasoning_effort` injects `Reasoning effort is set to high.` To run true `xhigh`, pass `"reasoning_effort": "xhigh"` per request (or `--reasoning xhigh` on server launch).
2. **Heavy default thinker:** Even at `low` effort, Qwen4 routinely burns `1,000–2,000+` tokens of chain-of-thought before emitting the first code token. Inside tight `max_tokens` caps (`1,536`–`2,048`), uncapped thinking causes empty-output or mid-function EOF `parse` truncations. On easy AIME problems, `xhigh` stays compact (`930–1,191` tok) and only scales up on hard problems.
3. **Sharp cliff between `off` vs bounded thinking:** Disabling thinking (`off`) eliminates truncations and keeps code compact, but degrades multi-constraint arithmetic/state logic (e.g. `G-2013/T-002` overtime miscalculation `1100` vs `950`). Bounded thinking (`--reasoning-budget 768–1024`) preserves logic while capping latency.
4. **Mandatory headroom rule & long-CoT stability:** Always leave **`>= 768` tokens** between `--reasoning-budget` and `max_tokens` for code emission. At uncapped `high`/`xhigh`, `IQ3_XXS-Q4_1emb` showed **zero repetition/degeneration loops across all 30 AIME25 problems** (tested coherently up to `40K` continuous tokens; `tg/s` decays smoothly at `~1.18 ms/tok` per 1K context due to QSA indexer scan: `14.1 → 11.7 → 9.9 → 7.3 t/s` from `4K → 12K → 20K → 36K`).
5. **Sunk-cost framing / weak strategic "zoom-out" under `xhigh` (capacity ceiling, not fixable by generic meta-prompt):** `Qwen4-35B-A3B` has strong object-level math tools (LTE, 3-adic valuations, CRT, probabilistic sanity checks), but as a 3B-active MoE it rarely **steps back and discards a slow path** once committed. On `AIME25-I-15`, it locked onto fixing `(a, b)` and solving for the non-unit `c` (splitting into ~10 valuation sub-cases for `40K+` tokens) instead of fixing `(a, c)` and solving for the unit `b` (a 5-line bijection). `xhigh` amplifies this: on a good opening framing it is a superpower (`14/15` on AIME25-II, `I-14` `24.6K TRUNC` → `17.4K PASS`), but on a bad framing it grinds the sunk-cost tree to 40K+ tokens.
   - **Zero-hint meta-prompt ablation (`AIME25-I-15`, `xhigh`, `max_tokens=24576`):** Explicitly prompting *"pause to consider 2–3 framings; step back if messy"* **failed to solve it** (`TRUNC` at `24,576` tok / `37m14s`, `11.02 t/s`, `rep=0`, `0` mentions of `735`). Although it shifted the opening slightly, the model still burned thousands of tokens over-verifying intermediate group-theory lemmas from first principles (`u^{18} ≡ 1 mod 81`) instead of recognizing the 1-line `±1 mod 9` cube criterion. **Verdict:** the zoom-out bottleneck is a **true 3B-active capacity limit**, not merely a promptable quirk.

### Code Generation Quirks
1. **Clean syntax & types:** Across all 43 tasks at `IQ3_XXS` + `rb=768`, **0 `parse`, 0 `build`, 0 `vet`, and 0 `coverage` failures**.
2. **Defensive verbosity under line-count gates (`G7-size` ≤ 40 lines):** On long OOE specs (`doc_len` 850–1,085), Qwen4 writes explicit step-by-step guard/overflow checks (`50–70` lines). Under repair hints, it tends to **micro-edit** (renaming `volume → vol`) rather than **structurally compress** (`max()`, `(n-1)/d+1`, merging redundant overflow bounds, table-driven loops).
3. **Copy-forward inertia across repair turns:** Observed in `G-2012/T-001`, where Call 3 copied Call 1's `s[3]` index typo even after Call 2 had fixed `s[2]`.
4. **Quantization sensitivity on multi-constraint specs:** `IQ2_S` (`95.3%` BF16) produces syntactically clean Go that silently drops edge-case rules on multi-constraint `pricing`/`validator` tasks; `IQ3_XXS-Q4_1emb` (`100.2%` BF16) recovered 40% of `IQ2_S`'s hardest misses.

---

## 5. Recommended Launch Profiles

### Profile 1 — Default Daily Driver / Long-CoT & External Benchmarks (`Swift + ngram-BF16`)
```bash
LLAMA_MOE_CACHE_DIRECT_IO=0 GGML_CUDA_DISABLE_FUSION=0 \
/home/hajir/llama.cpp-quark/build/bin/llama-server \
  -m /data/models/swift-qwen4-iq3xxs-q41emb/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Q4_1emb-00001-of-00002.gguf \
  -ngl 99 --cpu-moe --moe-cache-mib 1088 --moe-cache-cpu-share 0.0 \
  --load-mode auto --lazy-mode on -ot "per_layer_token_embd=CPU" \
  --fit off -c 32768 -np 1 -fa on -ctk q8_0 -ctv q8_0 \
  -b 1024 -ub 512 -t 6 --jinja --reasoning-budget -1 --no-reasoning-preserve \
  --temp 1.0 --top-p 0.95 --top-k 20 --port 8089
```
*(Pass `"reasoning_effort": "xhigh"` per request for true max effort, or omit for default `high`. For **`80K` ctx** on hard long-CoT / `verify-loop-web` tasks, use `-c 81920 --moe-cache-mib 768 -ctk q8_0 -ctv q4_0 -b 512 -ub 256` → `3,894 MiB` VRAM. For short-cap Go `verify-loop`, swap `-m` to Base `/run/media/hajir/BEB6E9C1B6E979F3/models/qwen4-iq3xxs-q41emb/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Q4_1emb-00001-of-00002.gguf`, which shares the same `ngram-BF16` shard 2.)*

### Profile 2 — Bounded Agentic Coding (`verify-loop` / `1,536–2,048` `max_tokens`)
Same as Profile 1, replacing `--reasoning-budget -1` with `--reasoning-budget 768` (for `max_tokens=1536`) or `--reasoning-budget 1024` (for `max_tokens>=2048`), and `--temp 0.0` for deterministic grading.

### Profile 3 — Fastest 32K Agentic Serving (`Strata 0.1.79` CUDA12 + MTP, `18.1 t/s` live)
Requires terminal CLI with ~13.5 GiB free RAM (desktop app + agy closed) and `<=32K` context; achieves **100% quality parity** with Profile 1 on `verify-loop-web` at **`1.75×` faster wall time** (`report-2026-12-14-strata-q4lite-cuda12-swift-gtx1050.md`):
```bash
cd ~/strata-engine
LD_LIBRARY_PATH=$PWD PYTHONPATH=$PWD/src/terminal \
STRATA_RESIDENT_HEADROOM_GIB=0.25 STRATA_MTP_KEEP=1 STRATA_PREFILL_CPU_SHARE=auto \
  .venv/bin/python src/terminal/serve/server.py \
  --engine strata --config ~/strata-engine/swift/serve-32k.json \
  --host 127.0.0.1 --port 8089 --no-api-key
```
*(Config uses `--expert-cache 40 --prefill 512 --max-context 32768 --kv k8v4 --vram-reserve-mib 64 --mtp-draft-vocab draft_vocab_en.bin --spec 3 --spec-min-p 0.5 --suffix-draft 0 --lookup-max-t 0 --conversation-cache-mib 0 --prompt-cache 6`. Verified refinement: `"answer_room": false` eliminates 512+512 splits on `max_tokens=1024` think calls (`W-0060`: `4.7m → 3.77m`, `10/10`). For `verify-loop` Go, `serve-32k-go.json` adds `"effort_position": "end"`, `"answer_room": false`, `"reasoning_budget_tokens": 768`, and `spark-think1024` aliases — note Strata honors client `thinking_budget` before config `reasoning_budget_tokens`, so unmodified `pi-harness` runs at `1024` think + `494` code tokens and hits `85/104 = 81.7%` in `2h53m`.)*
