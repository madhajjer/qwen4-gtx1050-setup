# Full Run Report (2026-12-10): `Qwen4-35B-A3B IQ2_S-Q4emb` `llama.cpp` CUDA (`sm_61`) Hill-Climb on Ubuntu GTX 1050

- **Date:** 2026-12-10 (08:42–09:21 WIB)
- **Box:** Ubuntu Linux 7.0, NVIDIA GeForce GTX 1050 Mobile (`4,096 MiB` VRAM, Pascal `sm_61`, `112 GB/s`, display on Intel iGPU — only `7 MiB` idle VRAM), Intel Core i7-7700HQ (`4C/8T`, AVX2+FMA), `14 GiB` RAM, internal NVMe `ntfs3` (`2.55 GB/s`, `/mnt/nvme`), USB SSD `/data` (`ext4`, `59 GB` free).
- **Engine Tested:** `~/llama.cpp-quark/build/bin/llama-server` (CUDA 12.4 `V12.4.131`, `CMAKE_CUDA_ARCHITECTURES=61`, `GGML_CUDA_FORCE_MMQ=OFF`, commit `f6c2b72`, containing `qwen4exp` PR #33626, `moe-cache` pipelined Direct I/O PR #33698, `moe_cache_pins` PR #33966, and local Pascal `mmvq(2, 1)` patch in `ggml/src/ggml-cuda/mmvq.cu`).
- **Model Tested:** `/mnt/nvme/models/qwen4-iq2s-q4emb/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-Q4emb-00001-of-00002.gguf` (`12.66 GB` shard 1 + hardlinked `21.76 GB` `Q8_0` PLE n-gram table).
  - **Shard 1 Tensor Breakdown (911 tensors, `12,366.6 MiB`):**
    - `routed_exps` (41 layers × 3, incl. `blk.40` MTP): `10,352.0 MiB` (CPU/RAM + GPU MoE cache)
    - `dense_attn_ssm` (589 tensors): `1,198.1 MiB` (VRAM)
    - `output` (12 tensors): `388.1 MiB` (VRAM)
    - `token_embd` (1 tensor, `Q4_0`): `272.8 MiB` (CPU)
    - `shared_exps` (164 tensors): `129.5 MiB` (VRAM)
    - `mtp_blk40` dense (22 tensors): `26.0 MiB` (VRAM when MTP enabled)
- **Prior Baseline:** [`report-2026-12-09-qwen4-35b-a3b-magnitude-gtx1050.md`](report-2026-12-09-qwen4-35b-a3b-magnitude-gtx1050.md) & [`handoff-2026-12-09-magnitude-hillclimb-ubuntu.md`](handoff-2026-12-09-magnitude-hillclimb-ubuntu.md).

---

## 1. Executive Summary: Apples-to-Apples Champion vs Magnitude Baseline

All final runs used the exact same prompts as the Magnitude benchmark (`pp` = 2,127-tok harbor boat prompt, `tg128` = 3× 128-tok story generations, `is_palindrome` = code + 3 asserts executed and verified):

| Engine & Config | Context | Load | `pp` (2.1K) | `tg128` (3 runs / avg) | `is_palindrome` | Peak VRAM | Avail RAM |
|---|---:|---:|---:|---:|---|---:|---:|
| Magnitude `0.3.21` Vulkan (baseline) | 32K | `77 s` | `64.8 t/s` | `8.8 / 9.2 / 9.0` (`9.00`) | PASS (`8.53 t/s`) | `3,720 MiB` | `4.94 GB` |
| Magnitude `0.3.21` Vulkan (baseline) | 8K | `86 s` | `64.8 t/s` | `8.9 / 9.6 / 9.4` (`9.30`) | PASS (`9.07 t/s`) | `3,882 MiB` | `3.78 GB` |
| **`llama.cpp-quark` CUDA `32K` Balanced** (`c1344`, `-b 1024 -ub 512`) | **32K** | **`8 s`** | **`150.5 t/s` (2.32×)** | `13.90 / 16.03 / 16.35` (**`15.43` avg, 1.71×**) | PASS (`12.32 t/s`) | `3,903 MiB` | `11.0 GB` |
| **`llama.cpp-quark` CUDA `32K` Max-TG** (`c1408`, `-b 512 -ub 256`) | **32K** | **`17 s`** | **`102.5 t/s` (1.58×)** | `14.60 / 16.42 / 16.93` (**`15.98` avg, 1.78×**) | PASS (**`14.10 t/s`**) | `3,941 MiB` | `11.3 GB` |
| **`llama.cpp-quark` CUDA `8K` Max-TG** (`c1792`, `-b 512 -ub 256`) | **8K** | **`4 s`** | **`113.7 t/s` (1.75×)** | `17.41 / 18.16 / 18.20` (**`17.92` avg, 1.93×**) | PASS (`13.51 t/s`) | `3,955 MiB` | `11.5 GB` |

**Headline gains:** **1.78–1.93× faster token generation** (peaking at **`18.20 t/s`** at 8K and **`16.93 t/s`** at 32K), **2.32× faster prompt prefill** (**`150.5 t/s`**), **10–20× faster cold/warm load** (`4–8 s`), and **~6 GB more available RAM** (with idle Magnitude stopped).

---

## 2. Complete Hill-Climb Sweep Telemetry

### Step 1 — Initial Smoke Test (`32K`, `c1024`, `share=0.5`, `dio=0`, `lm=mmap`, `fus_dis=1`, `-t 4`, `-ub 256`)
- Ready in `12 s`, `pp(2114) = 87.5 t/s`, `tg1 = 8.66` (cold cache) → `tg2 = 12.05 t/s` (warmed) → `13.98 t/s` post-pp, `VRAM = 3,561 MiB` (`535 MiB` free).

### Step 2 — MoE Cache, CPU Share, Direct I/O & Load Mode (`32K`, `fus_dis=1`, `-t 4`, `-b 512 -ub 256`)

| Label | `DIRECT_IO` | `--load-mode` | `--moe-cache-mib` | `--moe-cache-cpu-share` | `pp(2114)` | `tg1` | `tg2` | VRAM |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `c1024_s00_dio0_mmap` | `0` | `mmap` | `1024` | `0.00` | `113.9` | `15.65` | `16.17` | `3,561` |
| `c1024_s25_dio0_mmap` | `0` | `mmap` | `1024` | `0.25` | `109.4` | `15.75` | `15.98` | `3,561` |
| `c1024_s75_dio0_mmap` | `0` | `mmap` | `1024` | `0.75` | `112.3` | `15.91` | `15.73` | `3,561` |
| `c1024_s95_dio0_mmap` | `0` | `mmap` | `1024` | `0.95` | `109.7` | `14.33` | `15.00` | `3,561` |
| `c1024_s00_dio1_mmap` | `1` | `mmap` | `1024` | `0.00` | `71.1` | `10.15` | `10.78` | `3,561` |
| `c1024_s50_dio1_mmap` | `1` | `mmap` | `1024` | `0.50` | `69.6` | `11.05` | `11.34` | `3,561` |
| `c1024_s00_dio0_auto` | `0` | `auto` | `1024` | `0.00` | `113.1` | `15.39` | **`16.32`** | `3,561` |
| `c1024_s50_dio0_auto` | `0` | `auto` | `1024` | `0.50` | `109.2` | `15.69` | `15.90` | `3,561` |
| `c1408_s00_dio0_mmap` | `0` | `mmap` | `1408` | `0.00` | **`114.5`** | **`16.49`** | `16.21` | `3,941` |
| `c1408_s50_dio0_mmap` | `0` | `mmap` | `1408` | `0.50` | `114.1` | `16.37` | `16.23` | `3,941` |

- **Takeaways:** `DIRECT_IO=0` beats `=1` by **+50%** (`10.1 GiB` routed experts stay hot in RAM page cache instead of hitting `2.55 GB/s` NVMe); `cpu-share 0.0` beats all nonzero shares (PCIe + GTX 1050 CUDA beats 4-core CPU `IQ2_S` dequant); `-lm auto` (host expert pinning) slightly beats `mmap`; `c1408` fits cleanly at 32K.

### Step 3 — Pascal Fusion, Threads, Ubatch & 8K Context (`dio=0`, `lm=auto`, `share=0.0`)

| Label | `DISABLE_FUSION` | Ctx | Cache | `-t` | `-b / -ub` | `pp(2114)` | `tg1` | `tg2` | VRAM |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `32k_fus0_t4_ub256` | **`0`** | 32K | `1408` | `4` | `512 / 256` | `112.0` | `15.14` | **`17.23`** | `3,941` |
| `32k_fus1_t4_ub256` | `1` | 32K | `1408` | `4` | `512 / 256` | `115.2` | `16.28` | `16.37` | `3,941` |
| `32k_fus1_t6_ub256` | `1` | 32K | `1408` | **`6`** | `512 / 256` | `110.9` | **`16.64`** | **`16.72`** | `3,941` |
| `32k_fus1_t8_ub256` | `1` | 32K | `1408` | `8` | `512 / 256` | `111.1` | `16.58` | `16.44` | `3,941` |
| `32k_fus1_t4_ub512_c1280` | `1` | 32K | `1280` | `4` | `1024 / 512` | **`153.1`** | `16.29` | `16.06` | `3,847` |
| `32k_fus1_t4_ub1024_c1024` | `1` | 32K | `1024` | `4` | `1024 / 1024` | **`171.6`** | `15.80` | `15.33` | `3,727` |
| `8k_fus1_t4_ub256_c1792` | `1` | 8K | `1792` | `4` | `512 / 256` | `114.6` | **`16.93`** | `16.43` | `3,955` |

- **Takeaways:** Contrary to dense `Q4_0` (Issue #32229), **`GGML_CUDA_DISABLE_FUSION=0` beat `=1` by +5.3%** on `IQ2_S` MoE (`17.23` vs `16.37 t/s`); `-t 6` beat `-t 4` and `-t 8`; `-ub 512` / `1024` boosted `pp` to `153–171.6 t/s`.

### Step 4 — VRAM Ceiling & Speculative Decoding (Built-in MTP + DFlash2)

#### A. No-Drafter VRAM Ceiling (`fus_dis=0`, `-t 6`, `dio=0`, `lm=auto`)
| Label | Ctx | Cache | KV | `-b / -ub` | `pp(2114)` | `tg1` | `tg2` | VRAM / Note |
|---|---:|---:|---|---|---:|---:|---:|---|
| `32k_c1472_q8_ub256` | 32K | `1472` | `q8_0` | `512 / 256` | OOM | `16.84` | `17.61` | OOM on 2.1K `pp` realloc |
| `32k_c1344_q8_ub512` | 32K | `1344` | `q8_0` | `1024 / 512` | **`142.9`** | `15.52` | **`17.06`** | `3,903 MiB` — rock-solid |
| `32k_c1600_q4_ub256` | 32K | `1600` | `q4_0` | `512 / 256` | `102.5` | `14.89` | `16.54` | `q4_0` KV slower than `q8_0` |
| `8k_c1856_q8_ub256` | 8K | `1856` | `q8_0` | `512 / 256` | OOM | `18.32` | **`18.79`** | OOM on 2.1K `pp` realloc |

#### B. Speculative Decoding (`draft-mtp` & `draft-dflash2`)
| Drafter | Config | `pp` | `tg128` | `pal` (code) | Acceptance | VRAM |
|---|---|---:|---:|---:|---|---:|
| Built-in `draft-mtp` | 32K `c1024` `dmax=1` `fus=0` | `101.0` | `14.82` | — | `48/79` (61%) | `3,863` |
| Built-in `draft-mtp` | 32K `c1024` `dmax=2` `fus=0` | `103.6` | `12.92` | — | `59/133` (44%) | `3,865` |
| Built-in `draft-mtp` | 32K `c1024` `dmax=3` `fus=0` | `99.6` | `8.01` | — | `51/222` (23%) | `3,865` |
| Built-in `draft-mtp` | 8K `c1408` `dmax=2` `fus=0` | `102.3` | `12.77` | — | `57/138` (41%) | `3,807` |
| `DFlash2` (`Q4_K_M`, 230 MiB) | 32K `c896` `dmax=4` | `99.5` | `7.04` avg | `8.36` PASS | `~16%` | `3,961` |
| `DFlash2` (`Q4_K_M`, 230 MiB) | 32K `c896` `dmax=8` | `93.6` | `3.85` avg | `6.42` PASS | `~9%` | `3,969` |

- **Why all speculative drafters lose on 4 GiB VRAM:** With ~85% of routed experts in RAM, verifying `1 + dmax` tokens activates ~2–4× as many unique routed experts per layer, causing a PCIe upload miss explosion while also stealing `~384–512 MiB` from `--moe-cache-mib`.

---

## 3. Champion Launch Setups

### Champion A — 32K Balanced (Best for Agentic Coding / `verify-loop`: `150.5 t/s` pp, `15.4–16.4 t/s` tg128)
```bash
LLAMA_MOE_CACHE_DIRECT_IO=0 GGML_CUDA_DISABLE_FUSION=0 \
~/llama.cpp-quark/build/bin/llama-server \
  -m /mnt/nvme/models/qwen4-iq2s-q4emb/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-Q4emb-00001-of-00002.gguf \
  -ngl 99 --cpu-moe --moe-cache-mib 1344 --moe-cache-cpu-share 0.0 \
  --load-mode auto --lazy-mode on -ot "per_layer_token_embd=CPU" \
  --fit off -c 32768 -np 1 -fa on -ctk q8_0 -ctv q8_0 \
  -b 1024 -ub 512 -t 6 --jinja --port 8089
```

### Champion B — 8K Max-TG (Absolute Highest Decode Throughput: `113.7 t/s` pp, `17.9–18.2 t/s` tg128)
```bash
LLAMA_MOE_CACHE_DIRECT_IO=0 GGML_CUDA_DISABLE_FUSION=0 \
~/llama.cpp-quark/build/bin/llama-server \
  -m /mnt/nvme/models/qwen4-iq2s-q4emb/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-Q4emb-00001-of-00002.gguf \
  -ngl 99 --cpu-moe --moe-cache-mib 1792 --moe-cache-cpu-share 0.0 \
  --load-mode auto --lazy-mode on -ot "per_layer_token_embd=CPU" \
  --fit off -c 8192 -np 1 -fa on -ctk q8_0 -ctv q8_0 \
  -b 512 -ub 256 -t 6 --jinja --port 8089
```

---

## 4. Things That Can Still Be Improved (Ranked by Impact)

1. **Upgrade to `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` + Surgical `Q4emb` (Highest Coding Quality ROI):**
   - Jumps 5-bench quality recovery from **`95.3%` (`IQ2_S`) → `100.2%` (`IQ3_XXS`)** vs BF16, while preserving the exact `Q8_0` PLE table (offload `IQ2_S-Q4emb` to `/data` to free `12.7 GB` NVMe).
   - Expected speed: `~11.5–13.5 t/s` tg and `~115–125 t/s` pp (still +30–45% faster than Magnitude `IQ2_S`).
   - **Queued immediately** on the 10 failing `Holdout-43` tasks (`G-2012/T-001`, `G-2013/T-002`, `G-2016/T-002`, `G-2018/T-001`, `G-2020/T-003`, `G-2021/T-002`, `G-2022/T-001`, `G-2022/T-002`, `G-2022/T-004`, `G-2024/T-001`).
2. **Bounded Thinking via `--reasoning-budget 1024` (Unlocked by Switching from Magnitude to `llama-server`):**
   - Magnitude had no token-level reasoning budget cap, which caused 6 `parse` truncations in Run 1 (`low` effort) and forced `none` effort in Run 2 (which fixed `parse` but lost reasoning on hard OOE `parser`/`pricing` tasks). `llama-server`'s `--reasoning-budget 1024` gives the best of both worlds (the same lever that took `Inkling-2-Mini` to `36/43`).
3. **Test `GGML_CUDA_FORCE_MMQ=ON` Rebuild on `sm_61`:**
   - Current `~/llama.cpp-quark/build` has `GGML_CUDA_FORCE_MMQ=OFF`. Rebuilding with `-DGGML_CUDA_FORCE_MMQ=ON` may further improve `pp` (`-ub 512`) on Pascal DP4A by avoiding cuBLAS dequant-to-FP16 fallback on quantized prompt batches.
4. **Test `Q2_K_XL` (`14.46 GB` → `13.73 GB` Q4emb, `96.0%` BF16) or `aretaic 19GiB` (0 2-bit routed experts):**
   - If `IQ3_XXS-Q4emb` (`14.81 GB`) spills too hard into NVMe page faults under 14 GiB RAM, `Q2_K_XL-Q4emb` (`~11.1 GiB` routed experts) sits right inside the RAM cliff.
5. **Re-check `LLAMA_MOE_CACHE_DIRECT_IO=0` vs `1` once model > RAM (`IQ3_XXS`):**
   - For `IQ2_S` (`10.1 GiB` experts < `11 GiB` RAM), `DIRECT_IO=0` won decisively. For `IQ3_XXS` (`~12.2 GiB` experts > `11 GiB` RAM), re-verify `DIRECT_IO=0` vs `1` and `--moe-cache-cpu-share` (`0.0` vs `0.25`)!
6. **Optional Infra Hardening:** Persistent `/etc/fstab` mount for `nvme0n1p3` (`ntfs3,uid=1000,gid=1000,noatime,nofail`) and keeping `magnitude` stopped during `llama-server` runs (`+750 MB` RAM for hot expert page cache).

---

## 5. `IQ3_XXS-Q4_1emb` Upgrade & 10-Failing-Task `Holdout-43` Recovery Results

- **Model:** `/mnt/nvme/models/qwen4-iq3xxs-q41emb/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Q4_1emb-00001-of-00002.gguf` (`14.8 GB` shard 1: 910 GSQ-RCO `IQ3_XXS` tensors preserved byte-for-byte, `token_embd.weight` quantized `BF16` → `Q4_1` `303 MiB`, saving `~700 MB` RAM; hardlinked `21.76 GB` `Q8_0` PLE n-gram table).
- **Config:** Champion CUDA `32K` Balanced (`LLAMA_MOE_CACHE_DIRECT_IO=0 GGML_CUDA_DISABLE_FUSION=0`, `--moe-cache-mib 1088 --moe-cache-cpu-share 0.0 --load-mode auto -b 1024 -ub 512 -t 6 -ctk q8_0 -ctv q8_0 --reasoning-budget 1024`).
- **Speed (`IQ3_XXS-Q4_1emb` vs prior Magnitude `IQ2_S`):**
  - **`pp(2114) = 127.5 t/s`** (**1.97×** faster than Magnitude `IQ2_S` `64.8 t/s`)
  - **`tg128 = 11.54 / 12.88 t/s`** (**+43%** faster than Magnitude `IQ2_S` `9.0 t/s`)
  - **Footprint:** `peak_VRAM = 3,779 MiB` (`317 MiB` headroom), `peak_RAM = 9,169 MB`, `min_avail_RAM = 6,218 MB`, `0` stalls across `3,763 s` (`62.7 min`).

### 10-Failing-Task Recovery Breakdown (`verify-loop/runs/holdout43_qwen4_iq3xxs_q4emb_10fail_20261210/`)

| Task | Type / Env | Prior `IQ2_S` Fail | `IQ3_XXS-Q4_1emb` (`rb=1024`) | Calls / Tokens / Wall | Note |
|---|---|---|---|---:|---|
| `G-2012/T-001` | parser (OOE) | `vet` | `FAIL tests` | `3 / 3,839 / 308 s` | `39/40` lines, MAC colon edge case |
| **`G-2013/T-002`** | **pricing (OOE)** | `parse` / `tests` / `guard` | **`PASS`** | `3 / 4,269 / 338 s` | Recovered in repair (`30/40` lines) |
| `G-2016/T-002` | pricing (OOE) | `guard` | `FAIL guard` | `3 / 4,433 / 365 s` | `50/40` lines |
| `G-2018/T-001` | parser (OOE) | `build` | `FAIL parse` | `3 / 4,608 / 380 s` | Hit `1536×3` `max_tokens` EOF truncation |
| **`G-2020/T-003`** | **validator (In-Env)** | `coverage` | **`PASS` (First-1)** | `2 / 1,871 / 168 s` | Clean `24/40` lines |
| **`G-2021/T-002`** | **pricing (OOE)** | `guard` | **`PASS` (First-1)** | `2 / 2,971 / 269 s` | Clean `40/40` lines |
| `G-2022/T-001` | parser (OOE) | `guard` | `FAIL parse` | `3 / 4,608 / 424 s` | Hit `1536×3` `max_tokens` EOF truncation |
| `G-2022/T-002` | validator (OOE) | `guard` | `FAIL parse` | `3 / 4,608 / 471 s` | Hit `1536×3` `max_tokens` EOF truncation |
| **`G-2022/T-004`** | **pure_fn (In-Env)** | `build` | **`PASS`** | `3 / 4,336 / 528 s` | Recovered in repair (`36/40` lines) |
| `G-2024/T-001` | parser (OOE) | `tests` | `FAIL heldout` | `3 / 4,166 / 510 s` | Passed public tests (`32/40` lines), missed hidden spec |

### Updated `Holdout-43` Local Standings
- **`Qwen4-35B-A3B` (`IQ2_S` + `IQ3_XXS-Q4_1emb` recovery): `37/43 (86.0%)`** — **`30/30 (100.0%)` In-Envelope**, `7/13 (53.8%)` OOE.
- `Inkling-2-Mini Q2_K_XS` (`--reasoning-budget 1024`): `36/43 (83.7%)`.
- `Bonsai 2.5 27B`: `31/43 (72.1%)`.
- `Spark-4B-SFT`: `26/43 (60.5%)`.

### Immediate Next Edge (Remaining 6 Tasks)
- All 3 `parse` failures (`G-2018/T-001`, `G-2022/T-001`, `G-2022/T-002`) hit `4,608 = 1,536 × 3` tokens (`--reasoning-budget 1024` left only `512` tokens for Go code). Lowering `--reasoning-budget 768` (or raising `max_tokens` to `2048`) leaves `768–1024` tokens for code emission and is the clearest next edge.

### 3-Task `--reasoning-budget 768` Verification (`holdout43_qwen4_iq3xxs_q41emb_3parse_rb768_20261210/`)
- **Result (`1,003 s`, `0` stalls):** Eliminated **100% of EOF `parse` truncations (`3/3 → 0/3`)**, proving the `rb=1024` truncation diagnosis:
  - `G-2018/T-001`: `parse` → **`heldout`** (`34/40` lines — passed `guard`, `build`, `vet`, and all public `tests`; missed only a hidden spec edge case).
  - `G-2022/T-001`: `parse` → **`guard`** (`70/40` lines, `doc_len=1,085`).
  - `G-2022/T-002`: `parse` → **`guard`** (`61/40` lines, `doc_len=980`).
- **Final 6 remaining OOE misses across all 43 tasks (0 `parse` / `build` / `vet` / `coverage` failures):** `3× guard` (`G-2016/T-002`, `G-2022/T-001`, `G-2022/T-002`), `2× heldout` (`G-2018/T-001`, `G-2024/T-001`), `1× tests` (`G-2012/T-001`, 1-char `s[3]` vs `s[2]` bug).
