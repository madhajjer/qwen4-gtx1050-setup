# Handoff 09-12-2026 07:55 WIB: Magnitude on the ubuntu box (GTX 1050), Qwen4 35B-A3B download

## Update 14:08 WIB: `modelsDirectory` moved to NVMe (`ntfs3`) + `Qwen4-35B-A3B IQ2_S` NVMe bench COMPLETE (unloaded)
- Freed `19.2 GB` on `/mnt/nvme` (`XPG GAMMI` NVMe `ntfs3`): moved Metronic zips (`3.09 GB`) → `/mnt/hdd/archives-offload/`, deleted `pagefile.sys` (`13 GB`) + WSL2 `Temp/.../swap.vhdx` (`3.1 GB`), leaving `OptGuideOnDeviceModel/weights.bin` and `Pixel_3a` AVD untouched.
- Copied `/data/magnitude-models` (`36 GB`) → `/mnt/nvme/magnitude-models` (`11 GB` free on NVMe), updated `~/.magnitude/config.json`, and removed `/data/magnitude-models` (`/data` back to **`71 GB` free**).
- **Next handoff & box tally:** [`handoff-2026-12-09-magnitude-hillclimb-ubuntu.md`](handoff-2026-12-09-magnitude-hillclimb-ubuntu.md) · [`model-bench-tally-ubuntu-gtx1050.md`](model-bench-tally-ubuntu-gtx1050.md)
- **Storage probe:** `0.445 GB/s` (USB `/data`) → **`2.55 GB/s`** (NVMe `ntfs3`, **5.7×**).
- **Results (`notes/magnitude-bench/qwen_nvme_bench.log`, full table in [`report-2026-12-09-qwen4-35b-a3b-magnitude-gtx1050.md`](report-2026-12-09-qwen4-35b-a3b-magnitude-gtx1050.md)):**
  - **Load:** `459 s` → **`132 s`** (`2m 12s`, **3.5× faster**).
  - **Prefill (`pp.py`, 2,127 tok):** `41.08 s` (`51.8 t/s`) → **`34.18 s` (`62.2 tok/s`)**.
  - **Smoke (`is_palindrome`):** **1st-try `PALINDROME_PASS`** (`4.9 s` TTFT, **`7.43 tok/s`**, `21.6 s` wall).
  - **Decode (`tg128` ×3):** **`7.5` / `8.1` / `8.3 tok/s`** (`2.71–2.75 s` TTFT, `18.1–19.9 s` total).
  - **Memory & stability:** `peak_used_RAM = 10,194 MB`, `min_avail_RAM = 5,164 MB`, `peak_VRAM = 3,738 MiB`, **0 stalls** (full suite finished in `4m 24s` vs `11m 57s` on USB).
- **Current state:** Model unloaded (`magnitude models stop`). `magnitude serve` running on `127.0.0.1:10100` pointed at `/mnt/nvme/magnitude-models`.

## Update 11:52 WIB: NVMe (`ntfs3`) test with Inkling-2-Mini `Q2_K_XXS` + DFlash2 COMPLETE (unloaded)
- Moved `Inkling-2-Mini-dondon-Q2_K_XXS.gguf` (`6.1 GB`) from `/data/models/` (USB `ADATA SE760`) to `/mnt/nvme/models/` (internal `XPG GAMMI` NVMe, `ntfs3`, `21 GB` free) and added that folder to Magnitude (`magnitude models folders add`).
- **Results (`notes/magnitude-bench/inkling_nvme_bench.log`):** Load dropped **401 s → 101 s** (`1m 41s`), TTFT improved across the board (`pp` `284.8 → 276.9 s`, `tg` `5.20–5.41 → 4.68–4.74 s`, `palindrome` `10.2 → 8.5 s`), peak RAM `10.2 GB` (`5.15 GB` min avail), 0 stalls. Steady-state decode (`3.9–4.5 tok/s` vs `4.3–6.0 tok/s`) wasn't SSD-bound because `6.1 GB` fits in RAM+VRAM; real NVMe streaming payoff is for `Qwen4-35B-A3B IQ2_S` (`35 GB`) once ~15 GB is freed on `nvme0n1p3`.
- **Current state:** Unloaded. `magnitude serve` still running on `127.0.0.1:10100`.

## Update 11:30 WIB: Inkling-2-Mini `Q2_K_XXS` + DFlash2 Magnitude trial COMPLETE (unloaded)
- **Model:** Copied `/mnt/hdd/models-offload/inkling-2-mini-strata/Inkling-2-Mini-dondon-Q2_K_XXS.gguf` (`6.1 GB`) to `/data/models/` (Magnitude skips symlinks escaping watched roots). Detected as `local:inkling-2-mini-q8_0:f3622719cd56`.
- **Drafter:** Attached `magnitudedev/Inkling-2-Mini-DFlash2-GGUF/Inkling-2-Mini-DFlash2-BF16.gguf` (`990 MB`, `VERDICT: Works · DFlash2`); set context to `24K` (`32K` was short `412.5 MB` with drafter).
- **Results (archived in `notes/magnitude-bench/inkling_bench.log` + `inkling_ram.log`, full table in [`report-2026-12-09-qwen4-35b-a3b-magnitude-gtx1050.md`](report-2026-12-09-qwen4-35b-a3b-magnitude-gtx1050.md)):**
  - Cold load: `401 s` (`6m 41s`).
  - Prefill (`pp.py`, 2,269 tok): `284.82 s` TTFT → **~8.0 tok/s** (6.5× slower than `Qwen4-35B-A3B` `51.8 tok/s`).
  - Decode (`tg128` ×3): **4.3 → 5.7 → 6.0 tok/s** (`ttft 5.20–5.41 s`); code gen (`is_palindrome`, 98 tok): **6.48 tok/s** (~2× faster than `3.1 tok/s` plain ref).
  - Smoke (`is_palindrome`): `PALINDROME_FAIL` (correct function, truncated its own assert string to `"A man, a plan, a canal!"`).
  - Memory: `peak_used_RAM = 10,711 MB`, `min_avail_RAM = 4,647 MB`, `peak_VRAM = 3,605 MiB`. **0 stalls.**
- **Current state:** Unloaded (`magnitude models stop`). `magnitude serve` still running on `127.0.0.1:10100`.

## Update 09:35 WIB: Qwen4 35B-A3B IQ2_S download + Magnitude bench COMPLETE (unloaded)
- **Full report:** [`notes/report-2026-12-09-qwen4-35b-a3b-magnitude-gtx1050.md`](report-2026-12-09-qwen4-35b-a3b-magnitude-gtx1050.md)
- **Download finished:** `09:20 WIB`, `35 GB` on disk in `/data/magnitude-models` (`/data` still has `37 GB` free; no HD1 offloading needed).
- **Model ID:** `hf:ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf` (Vulkan on GTX 1050 4 GiB, 32K ctx, no drafter).
- **Results (`notes/magnitude-bench/qwen_test.sh`, log `/tmp/magnitude-smoke/qwen_bench.log`):**
  - **Cold load:** `459 s` (`7m 39s`).
  - **Prefill (`pp.py`, 2,127 prompt tok):** `ttft = 41.08 s` → **~51.8 tok/s** (`total = 42.0 s`, 2 completion tok).
  - **Decode (`tg.py`, `tg128`, `reasoning_effort: none`):**
    - Run 1: HTTP 500 during automatic worker reload after stall (see stability note below).
    - Run 2 (post-reload): `128 tok`, `ttft = 116.43 s` (included reload wait), **5.6 tok/s**.
    - Run 3 (warm): `128 tok`, `ttft = 5.55 s`, **7.3 tok/s** (`total = 23.3 s`).
    - Run 4 (warm retry): `128 tok`, `ttft = 3.20 s`, **8.5 tok/s** (`total = 18.3 s`) — beats Magnitude's `~6–7 tok/s` estimate and is **2.7× faster** than Inkling 2 Mini (`3.1 tok/s`).
  - **Smoke task (`qwen_prompt.py`, `is_palindrome`):**
    - First attempt hit a Magnitude Vulkan expert-bank reactor stall (`DecodeReactor::prepare_flight stalled >5s waiting for slot reuse`, triggering worker PID restart).
    - Warm retry: **`PALINDROME_PASS`** (`79` completion tok @ **7.05 tok/s**, `ttft = 24.4 s`, `wall = 35.8 s`, clean `isalnum()` solution passing all 3 assertions).
  - **Memory:** `peak_used_RAM = 12,925 MB`, `min_avail_RAM = 2,435 MB` (RAM guard `< 1,024 MB` never tripped), `peak_VRAM = 3,739 MiB / 4,096 MiB`.
- **Current state:** Model unloaded via `~/.magnitude/bin/magnitude models stop` (`6 MiB / 4,096 MiB` VRAM, `11 GiB` RAM available). `magnitude serve` still running on `127.0.0.1:10100`.

## Update 09:15 WIB: load + bench handed to the user (run manually with agy, to keep RAM low)
- I load nothing. Download and `magnitude serve` keep running.
- Download at 09:13 WIB: 35.1 of 36.8 GB, 95%, ~7-8 MB/s, ETA ~09:16 WIB.
  Model ID: `hf:ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf`.
  Files land in HF-cache layout: `/data/magnitude-models/hub/models--ISTA-DASLab--Qwen4-35B-A3B-GSQ-RCO-GGUF/`
  (blobs/ now; `snapshots/<rev>/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-0000{1,2}-of-00002.gguf` once complete).
  Also pulled: DFlash2 drafter `/data/magnitude-models/hub/models--magnitudedev--Qwen4-35B-A3B-GGUF/snapshots/*/Qwen4-35B-A3B-DFlash2-BF16.gguf` (0.79 GB),
  although Magnitude says IQ2_S fits only without a drafter.
- Bench recipe (Magnitude only, its OpenAI API on 127.0.0.1:10100): `notes/magnitude-bench/`
  - `qwen_test.sh`: starts a 1 s RAM/VRAM sampler that runs `magnitude models stop` if MemAvailable < 1024 MB,
    times `magnitude models load <ID>` until status leaves Loading, then `pp.py` (~2.1k-token prompt, prefill t/s),
    `qwen_prompt.py` (is_palindrome, code saved to /tmp/magnitude-smoke/qwen_is_palindrome.py and run with python3),
    `tg.py` x3 (tg128 decode t/s via streaming, `reasoning_effort: none`), then prints peak used RAM, min available, peak VRAM.
  - Run: `bash ~/Github/evals/notes/magnitude-bench/qwen_test.sh 2>&1 | tee /tmp/magnitude-smoke/qwen_bench.log`
  - Unload after: `~/.magnitude/bin/magnitude models stop`.
- Known numbers: budget ~11.2 GB (VRAM 4.22 + RAM 6.99, fixed from Magnitude's assessment, did not rise when free RAM rose to 10 GB).
  NVFP4 44.8 GB refused (needs 11.80 GB, -465 MB @32K, -167 MB @4K). UD-Q8_K_XL 63.2 GB refused (needs 13.49 GB, -1.93 GB @32K).
  IQ2_S predicted ~6-7 tok/s, 32K ctx, GPU 4.1 GB / RAM 9.1 GB / 22.3 GB stays on SSD. Inkling 2 Mini reference: 3.1 tok/s.

## State at 07:55 WIB
- **Only work running:** Qwen4 35B-A3B **IQ2_S** (36.8 GB) download into `/data/magnitude-models`, 3% at 07:52 WIB, ~5-9 MB/s, ETA roughly 09:00-09:45 WIB.
  Model ID `hf:ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf`.
  Check: `~/.magnitude/bin/magnitude models list | grep -i qwen4`; `du -sh /data/magnitude-models`.
- **User order (07:52 WIB): "stop except the download".** Do NOT load or test Qwen4, connect Pi, or touch the Hermes config until the user says go.
  When the download finishes: report path, size, finish time once, then wait.
- `magnitude serve` running detached (setsid nohup, log `~/.magnitude/serve.log`), 127.0.0.1:10100. No model loaded.
  Stop: `~/.magnitude/bin/magnitude models stop` (unload), `pkill -f 'magnitude serve'` (service).
- lfm-hermes.service: inactive the whole session. GPU idle.

## What was done / measured (already reported to the user)
- Magnitude CLI was already installed (0.3.20, 07:11 WIB); self-updated to **0.3.21** at 07:46 and restarted itself.
- Backend **Vulkan** on the GTX 1050. Reason: Magnitude's CUDA path requires sm_80+ (binary string "compute capability … is below the sm_80 emission floor"); the 1050 is sm_61.
- Config changes on this box:
  - `~/.magnitude/config.json` = `{"modelsDirectory":"/data/magnitude-models"}` (backup `config.json.bak-20261209`, was `{}`). Store moved off `/` (39 GB free) to /data (71 GB free).
  - Watched folder: `magnitude models folders add ~/models` (no copies). Warns with a 409 "deletion is unsafe: model component escaped its source root: ~/models/lfm3/lfm3-1.7b-frontier-q8_0.gguf" (lfm3/ is now a symlink to HD1, see brain `machines/ubuntu/models-offload-hd1.md`); harmless.
  - Hermes: connected then **disconnected**; `~/.hermes/config.yaml` restored byte-identical to the pre-connect copy. Backup dir `~/.hermes/backup-pre-magnitude-20261209/`.
- LFM3 smoke test (model `local:lfm3-1.7b-q4_1:8591be72da1b` = `~/models/LFM3-1.7B-Q4_1-pure.gguf`, regular file on /data ext4):
  load ~2.5 min first time, fully in VRAM 1.4 GB; tg128 **~54 tok/s** (llama.cpp CUDA baseline 75.4); prefill ~40 tok/s (2114 tok in 53 s);
  Hermes task is_palindrome PASS in 72.6 s; peak RAM used 7.55 GB, avail never < 7.8 GB.
- Hermes gotchas: sticky profile is `lfm` (base_url :8082 llama-server), so use `hermes -p default ...`; `--provider custom:magnitude` is rejected ("Unknown provider"), connect writes provider `magnitude` and model IDs prefixed `magnitude-local/`.
- Qwen4 4-bit **NVFP4 (44.8 GB) refused**: needs 11.67 GB vs budget 11.20 GB (= VRAM room 4.22 GB + host RAM supply 6.99 GB). Shortfall 465 MB @32K, 295 @16K, 213 @8K, 167 @4K. Freeing ~0.5 GB RAM might flip it to fits at 4K. IQ2_S is the only quant marked runnable ("Streams from RAM", ~6-7 tok/s predicted, 32K ctx; GPU 4.1 GB, RAM 9.1 GB, 22.3 GB stays on SSD).
- Pi: supported harness (`magnitude connections connect pi`), writes `~/.pi/agent/models.json` + `settings.json` globally (verify-loop uses pi). Not connected; back up both files first if asked.

## Next steps (only after user says go)
1. Download done -> report path/size/finish time. Files under `/data/magnitude-models`.
2. On "go": run `/tmp/scratch/qwen_test.sh` (timed load, palindrome prompt via curl, tg128 x2, RAM guard that runs `models stop` if MemAvailable < 1 GB; helper scripts `tg.py`, `qwen_prompt.py`, `pp.py` beside it). Scratchpad may be wiped; scripts are simple to rewrite (stream `/inference/v1/chat/completions`, `reasoning_effort: none`, `stream_options.include_usage`).
3. Optional: Pi connection + smoke task; NVFP4 retry at `--context 4k` after freeing RAM.

## Suggested skills
- `remote-vm-ops` not needed (local box). Use `small-model-bench` conventions if benching more models; `handoff`/`pickup` for continuity.
- Write any durable box facts to the machine notes (e.g. a `magnitude-setup.md`).
