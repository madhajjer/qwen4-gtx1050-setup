# Handoff 09-12-2026 14:15 WIB: Magnitude + NVMe Hill-Climb Opportunities (Ubuntu GTX 1050)

- **Box:** Ubuntu Linux 7.0, GTX 1050 4 GiB (`sm_61`, Vulkan in Magnitude), i7-7700HQ, 14 GiB RAM.
- **Box tally:** [`notes/model-bench-tally-ubuntu-gtx1050.md`](model-bench-tally-ubuntu-gtx1050.md)
- **Baseline report:** [`notes/report-2026-12-09-qwen4-35b-a3b-magnitude-gtx1050.md`](report-2026-12-09-qwen4-35b-a3b-magnitude-gtx1050.md)
- **Prior setup handoff:** [`notes/handoff-2026-12-09-magnitude-setup-qwen4.md`](handoff-2026-12-09-magnitude-setup-qwen4.md)

## Current State (15:08 WIB)
- `magnitude serve` (`0.3.21`) running on `127.0.0.1:10100`, **no model loaded** (`6 MiB` VRAM, idle).
- **Active `modelsDirectory`:** `/mnt/nvme/magnitude-models` (**NVMe `ntfs3`**, probed at **`2.55 GB/s`** — 5.7× faster than USB `/data`).
- **Active best Qwen4 model on NVMe:** `local:qwen4-35b-a3b-gsq-rco-q4_0:39846b91200d` at `/mnt/nvme/models/qwen4-iq2s-q4emb/` (`12.66 GB` surgically quantized shard 1 + 0-byte NTFS hardlink to the `21 GB` `Q8_0` n-gram blob; configured at **`32K` ctx, no drafter**). Original stock shard 1 blob (`13.4 GB`) is backed up at `/data/qwen4-stock-shard1-backup/`.
- **Disk space:**
  - `/data` (`ext4`, USB `ADATA SE760`): **`59 GB` free** (holds `/data/qwen4-stock-shard1-backup/`).
  - `/mnt/nvme` (`ntfs3`, internal `XPG GAMMI` NVMe): **`12 GB` free** (`466G / 477G` used; `Q4emb` shard 1 + hardlinked `ngram` + `Qwen4 DFlash2` + `Inkling DFlash2`).
  - `/mnt/hdd` (`ntfs`, HDD): **`45 GB` free** (`models-offload/` + `archives-offload/`).
- **Bench scripts & logs:** [`notes/magnitude-bench/`](magnitude-bench/) (`qwen_nvme_bench.log`, `qwen_nvme_8k_bench.log`, `qwen_q4emb_none_32k_usb_bench.log`, `qwen_q4emb_nvme_32k_bench.log`, `qwen_q4emb_nvme_8k_bench.log`, `qwen_q4emb_dflash2_32k_usb_bench.log`, `qwen_q4emb_dflash2_8k_usb_bench.log`).

---

## Completed Hill-Climb (15:08 WIB): Surgical `llama-quantize` (`Q4emb`) + Context/Drafter Sweep
- **GGUF tensor audit (`Qwen4-35B-A3B-GSQ-RCO-IQ2_S`):** Shard 1 (`13.39 GB`) held **`token_embd.weight` in `BF16` (`970 MiB` / `1,017 MB`)**, while shard 2 (`ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`, `21.76 GB`) is `per_layer_token_embd.weight` (`Q8_0`, stays on SSD).
- **Stock context × drafter sweep:** Magnitude enforces an `8K` minimum context on Qwen4. On stock `IQ2_S`:
  - `none` drafter: `32K` (`10%` VRAM experts) → `16K` (`11%`) → `8K` (`12%`). Stock NVMe `8K` loaded in `85 s` (`3,788 MiB` VRAM) but failed `pp.py` (`HTTP 500`, async prefill fill error at layer 36).
  - `DFlash2` (`790 MB`): refused (`needs 151.9 MB more, even at 8K`).
  - Built-in `MTP heads`: refused (`needs 1.1 GB more, even at 8K`).
- **Surgical `llama-quantize` (`llama.cpp-quark`, `qwen4exp`):** Generated a 912-rule `--tensor-type-file` preserving all 910 GSQ-RCO calibrated tensors byte-for-byte while quantizing only `token_embd.weight` (`BF16` → `Q4_0`, `970 MiB` → `272.81 MiB`, **`-731 MB` resident**; used a 1-entry dummy `--imatrix` to bypass `llama-quant.cpp`'s pre-check on unchanged `IQ2` tensors).
  - Note: re-quantizing shard 2 (`per_layer_token_embd.weight`, `20.75 GiB Q8_0` → `10.99 GiB Q4_0`) thrashed swap with default buffer size; pass `--max-buffer-size 256` if attempting shard 2 later.
- **`Q4emb` (`token_embd=Q4_0`, text-only without `mmproj`) results in Magnitude `0.3.21` Vulkan:**
  - **Fit unlocked:** Resident weights dropped `7.8 GB` → `7.1 GB`, max context jumped `32K` → **`128K`** (4×), and `DFlash2` flipped from refused → **Fits at `32K` (`12.0 GB`, est. `~9 t/s`)**.
  - **DFlash2 runtime blocker (Magnitude `0.3.21` bug):** Both `Q4emb + DFlash2` at `32K` and `8K` loaded all the way to `domain allocated` (`2.94 GB` VRAM, `6.98 GB` RAM still available) and then failed with the exact same `LoadFailed(InsufficientMemory { purpose: "the executor domain", store: HostRam, required: 127139840, available: 0 })` — an internal Magnitude host-pool accounting bug when combining DFlash2 with deferred host expert slots (`host_slots=174`).
  - **`Q4emb` (`none` drafter) NVMe `32K` (`7%` VRAM experts):** **`77 s` load** (1.71× faster than stock NVMe `132 s`), **`64.8 t/s`** pp, **`8.53 t/s`** `is_palindrome` PASS, **`8.8 / 9.2 / 9.0 t/s`** `tg128`, `10.4 GB` peak RAM / `4.94 GB` min avail / `3,720 MiB` VRAM, **0 stalls**.
  - **`Q4emb` (`none` drafter) NVMe `8K` (`11%` VRAM experts):** **`86 s` load**, **`64.8 t/s`** pp, **`9.07 t/s`** `is_palindrome` PASS (`14.3 s` wall), **`8.9 / 9.6 / 9.4 t/s`** `tg128`, `11.6 GB` peak RAM / `3.78 GB` min avail / `3,882 MiB` VRAM, **0 stalls**.
  - **`Q4emb` NVMe `128K` max-KV depth sweep (`0%` VRAM experts, `141 s` load, `qwen_q4emb_nvme_128k_depth_sweep.log`, 0 stalls, `peak_used=13,433 MB`, `min_avail=1,923 MB`, `peak_VRAM=4,021 MiB`):**
    - `4,611` tok (`4K` target): **`51.4 t/s`** pp (`89.6 s`), **`9.46 t/s`** `tg128`
    - `18,534` tok (`16K` target): **`45.2 t/s`** pp (`410.1 s`), **`8.06 t/s`** `tg128`
    - `37,098` tok (`32K` target): **`40.5 t/s`** pp (`917.0 s`), **`7.42 t/s`** `tg128`
    - `74,226` tok (`64K` target): **`35.9 t/s`** pp (`2,069.9 s`), **`6.15 t/s`** `tg128` (stopped cleanly after `64K`, restored `32K` default).

---

## Why Magnitude Hill-Climbing Differs from `llama.cpp`
- **What doesn't apply:** Kernel/shader edits (`mmvq.cu`, `-ub`) — Magnitude is a closed-source Rust/Vulkan engine with its own load-time autotuner (`~/.magnitude/cache/kernels/`). Also, Vulkan quant-speed rankings differ from Pascal CUDA (`LFM3 Q4_0` edges out `Q4_1` in Magnitude Vulkan).
- **What DOES apply:**
  1. **Context-budget → expert-slot & drafter trade-offs** (`magnitude models context <id> 4k|8k|16k`)
  2. **DFlash2 speculative drafters** (`magnitude models drafter <id> ...`)
  3. **Pure-quant GGUFs** (stripping F32/Q8_0 `token_embd`/`output` via `llama-quantize` for supported families: `qwen35/4`, `gemma4`, `lfm2/3`, `inkling2`, `nemotron_h_moe`, `deepseek41`, `glm5-next`, `ergo`)
  4. **Fast NVMe placement** (already proved **3.5× load**, **+20% prefill**, **5× TTFT**, **0 stalls** on `Qwen4-35B-A3B IQ2_S`).

---

## Ranked Hill-Climb Opportunities (Next Session)

### P0 — ~~`Qwen4-35B-A3B IQ2_S` Context Sweep + DFlash2 Drafter (`4K` / `8K` / `16K` vs `32K`)~~ **DONE (see above)**
- Follow-up: re-test `Q4emb + DFlash2` on future Magnitude releases (`>0.3.21`) to see if the `executor domain` `121 MiB` (`available: 0`) host-pool bug is fixed. Also test `per_layer_token_embd.weight` `Q8_0` → `Q4_0` with `--max-buffer-size 256` (`-9.77 GiB` disk, 2× less SSD read per n-gram lookup) to see if Magnitude accepts `Q4_0` n-gram tables.

### P1 — ~~Coding Capability Eval (`Holdout-43` / `verify-loop`) on `Qwen4-35B-A3B IQ2_S` NVMe~~ **DONE (2026-12-10 01:30 WIB)**
- **Run 1 (`holdout43_qwen4_q4emb_nvme_20261209`, `32K` ctx, serialized 1-slot proxy, wave1=`low`/2048, repair=`medium`/2560, `4h 24m`, `0` stalls, `min_avail=2,024 MB`):**
  - **`31/43 (72.1%)`** — `In-Env 26/30 (86.7%)`, `OOE 5/13 (38.5%)`, `First-1=26`, `Wave-1=30`, `Repair=+1`.
  - **`0` `tests` / `heldout` / `vet` / `golangci-lint` failures** across all 43 tasks! All 12 misses were `parse` truncation (`6`), `guard` >40 lines (`4`), `build` truncation (`1`), and `coverage` (`1`).
- **Run 2 (`holdout43_qwen4_q4emb_nvme_20261209_retry_none`, `reasoning_effort: none` on the 12 misses, `58m`, `0` stalls, `min_avail=2,768 MB`):**
  - Recovered **`+2/12`** (`G-2018/T-004` + `G-2020/T-002`) → **Combined `33/43 (76.7%)`** (`In-Env 28/30 = 93.3%`, `OOE 5/13 = 38.5%`).
  - Eliminated all `parse` truncations (`0`), revealing that hard OOE `parser`/`pricing` tasks need bounded thinking (`none` turned `parse` truncations into `guard` ×2, `tests` ×2, `coverage` ×1, `build` ×1).
  - **Standings:** `Inkling-2-Mini Q2_K_XS` (`36/43`, `83.7%`, with hard `--reasoning-budget 1024`) > **`Qwen4-35B-A3B IQ2_S Q4emb` (`33/43`, `76.7%` combined / `31/43` single-pass)** ≥ `Bonsai 2.5 27B` (`31/43`, `72.1%`) > `Spark-4B-SFT` (`26/43`, `60.5%`).

### P2 — Higher-Quant `Qwen4-35B-A3B` (`IQ3_XXS` `39 GB` or `NVFP4` `45.6 GB` at `4K` ctx)
- Earlier (on USB `/data`), `NVFP4` was refused by only **`167 MB` at `4K` ctx**.
- With NVMe (`min_avail_RAM = 5.16 GB` during `IQ2_S`) and by freeing ~15–20 GB more on `nvme0n1p3` (or offloading `IQ2_S` temporarily), test whether `IQ3_XXS` (`39 GB`) or `NVFP4` (`45.6 GB`) fits at `4K`–`8K` ctx for higher quality.

### P3 — Pure-Quant Vulkan Sweep (`Q4_0-pure` vs `Q4_1-pure` on `LFM3` / `Gemma 4` / `Qwen 3.5`)
- In Magnitude Vulkan, `LFM3-1.7B Q4_0` assessed slightly faster than `Q4_1` (`~50` vs `~49 t/s`).
- For any dense/small model run in Magnitude, test `Q4_0-pure` vs `Q4_1-pure` (with matched `--token-embedding-type` and `--output-tensor-type`) directly inside Magnitude to see if the pure-quant embedding trick unlocks faster decode or extra context/drafter room.

### P4 — Infrastructure Hardening (Optional)
- Add a persistent `/etc/fstab` mount for `nvme0n1p3` (e.g., `/mnt/nvme` with `ntfs3,uid=1000,gid=1000,noatime,nofail`) so `magnitude serve` doesn't depend on `udisks2` desktop auto-mount after reboot.
- Keep Windows Fast Startup disabled so `nvme0n1p3` never boots dirty under `ntfs3`.
