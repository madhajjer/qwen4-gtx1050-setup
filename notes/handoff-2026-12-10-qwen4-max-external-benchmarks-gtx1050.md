# Handoff 2026-12-10 12:10 WIB: `Qwen4-35B-A3B` (`IQ3_XXS-Q4_1emb`) `Max` Effort & External Benchmark Replication (Ubuntu GTX 1050)

- **Box:** Ubuntu Linux 7.0, NVIDIA GeForce GTX 1050 Mobile (`4,096 MiB` VRAM, Pascal `sm_61`, display on Intel iGPU), Intel Core i7-7700HQ (`4C/8T`), `14 GiB` RAM.
- **Model Card:** [`notes/model-card-qwen4-35b-a3b-ubuntu-gtx1050.md`](model-card-qwen4-35b-a3b-ubuntu-gtx1050.md)
- **Full Hill-Climb Report:** [`notes/report-2026-12-10-qwen4-llama-cuda-hillclimb-gtx1050.md`](report-2026-12-10-qwen4-llama-cuda-hillclimb-gtx1050.md)

---

## 1. Current Box State (Clean & Ready)
- **Processes:** `magnitude` is **stopped** (`+750 MB` RAM freed for hot expert page cache); no `llama-server` running (`7 MiB` idle VRAM).
- **Binary:** `~/llama.cpp-quark/build/bin/llama-server` (CUDA 12.4 `sm_61`, `qwen4exp`, `moe-cache` Direct I/O + pinning, local Pascal `mmvq(2, 1)` patch).
- **Active Model on NVMe (`2.55 GB/s`):**
  - `/mnt/nvme/models/qwen4-iq3xxs-q41emb/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Q4_1emb-00001-of-00002.gguf` (`14.84 GB`, `100.2%` BF16 5-bench recovery; 910 GSQ-RCO tensors preserved + `token_embd=Q4_1`).
  - Hardlinked shard 2: `...-00002-of-00002.gguf` (`21.76 GB` `Q8_0` PLE n-gram table, lazy-loaded on CPU).
- **Backups on `/data` (`32 GB` free):**
  - `/data/models/qwen4-iq2s-q4emb-backup/` (`12.66 GB` `IQ2_S-Q4emb`)
  - `/data/models/qwen4-iq3xxs-stock/` (`15.54 GB` stock `IQ3_XXS` shard 1)
  - `/data/models/qwen4-dflash2/dflash-Qwen4-35B-A3B-Q4_K_M.gguf` (`230 MiB`, tested slower on 4 GiB VRAM)
- **NVMe Free Space (`/mnt/nvme`):** `9.1 GB` free (`468G / 477G` used).

---

## 2. What Was Completed This Session
1. **CUDA `sm_61` Hill-Climb (`IQ2_S-Q4emb`):** Beat Magnitude Vulkan (`64.8 pp / 9.0 tg128`) by **2.32× `pp` (`150.5 t/s`)** and **1.78–1.93× `tg128` (`16.93 t/s` at 32K, `18.20 t/s` at 8K)**, `4–8 s` load. Proved `DIRECT_IO=0`, `cpu-share=0.0`, `DISABLE_FUSION=0`, `-lm auto`, `-t 6`, `q8_0` KV, and no-drafter (both MTP and DFlash2 lose on 4 GiB VRAM due to PCIe expert-miss explosion).
2. **Quality Upgrade (`IQ3_XXS-Q4_1emb`):** Built & staged on NVMe (`127.5 t/s` pp, `11.5–12.9 t/s` tg128, `3,779 MiB` VRAM, `0` stalls).
3. **`Holdout-43` Recovery (`verify-loop`):**
   - `IQ3_XXS-Q4_1emb` (`--reasoning-budget 1024`) recovered **`+4/10`** failing tasks (`G-2013/T-002`, `G-2020/T-003`, `G-2021/T-002`, `G-2022/T-004`), setting a **new local record of `37/43 (86.0%)`** (`30/30 = 100%` In-Env, beating `Inkling-2-Mini`'s `36/43`).
   - Follow-up `--reasoning-budget 768` retry on the 3 EOF-truncated `parse` tasks eliminated **100% of EOF truncations (`3/3 → 0/3`)**, advancing `G-2018/T-001` to `heldout` (`34/40` lines, passed all public tests).
4. **Model Card Written:** [`notes/model-card-qwen4-35b-a3b-ubuntu-gtx1050.md`](model-card-qwen4-35b-a3b-ubuntu-gtx1050.md) documents all speed/fit rules and empirical coding/reasoning quirks.

---

## 3. Next Session Plan: `Qwen4 Max` Effort & External Benchmark Replication

### Launch Command (`Qwen4 Max` — Uncapped Thinking, Official Sampling, `32K` ctx)
```bash
LLAMA_MOE_CACHE_DIRECT_IO=0 GGML_CUDA_DISABLE_FUSION=0 \
~/llama.cpp-quark/build/bin/llama-server \
  -m /mnt/nvme/models/qwen4-iq3xxs-q41emb/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Q4_1emb-00001-of-00002.gguf \
  -ngl 99 --cpu-moe --moe-cache-mib 1088 --moe-cache-cpu-share 0.0 \
  --load-mode auto --lazy-mode on -ot "per_layer_token_embd=CPU" \
  --fit off -c 32768 -np 1 -fa on -ctk q8_0 -ctv q8_0 \
  -b 1024 -ub 512 -t 6 --jinja --reasoning-budget -1 --no-reasoning-preserve \
  --temp 1.0 --top-p 0.95 --top-k 20 --port 8089
```
*(If a benchmark needs `64K` ctx, drop `--moe-cache-mib` from `1088` → `512` to cover the extra `~480 MiB` KV+indexer; `VRAM` at `32K` `c1088` is `3,779 / 4,096 MiB`.)*

### Suggested Order of Experiments
1. **Long-CoT Smoke & Depth Check (10 min):** Run 2–3 hard math/coding prompts with `max_tokens=16384` under `Qwen4 Max` (`--reasoning-budget -1`) to verify:
   - No repetition/degeneration loops at `4K–16K` thinking tokens on `IQ3_XXS-Q4_1emb`.
   - Actual `tg/s` decay from `0K → 8K → 16K → 24K` generated tokens.
2. **Replicate External Benchmarks (compare directly against ISTA-DASLab's published `IQ3_XXS` `76.08` 5-bench avg & `aretaic`'s HumanEval `89.6–92.1%`):**
   - **Fastest first:** **HumanEval / HumanEval+** (164 tasks; at `~12 t/s` with `max_tokens=8192`, quick sanity check on coding recovery vs BF16).
   - **Reasoning / Math:** **AIME25** (30 problems; great test of `Qwen4 Max` uncapped CoT at `max_tokens=16384–24576`, `temp=1.0, top_p=0.95, top_k=20`).
   - **Hard Competitive Coding:** **LiveCodeBench v6** subset (`max_tokens=16384–24576`).
   - **Knowledge/Science:** **GPQA-Diamond** (198 questions, multiple choice).
3. **Optional Hardware/Engine Follow-Up (only if extra speed is desired):**
   - Test rebuilding `~/llama.cpp-quark` with `-DGGML_CUDA_FORCE_MMQ=ON` (currently `OFF`) to check if `pp` on `IQ3_XXS` improves further on Pascal `sm_61`.
   - Re-check `--moe-cache-mib 1216` on `IQ3_XXS-Q4_1emb` (currently `3,779 MiB` at `c1088`, leaving `~317 MiB` unused VRAM!).
