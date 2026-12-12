# Benchmark Report: `Qwen4-35B-A3B` (`IQ2_S`) via Magnitude 0.3.21 (GTX 1050 4 GiB + i7-7700HQ)

- **Date:** 2026-12-09 (09:20–09:35 WIB)
- **Model:** `hf:ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf` (`Qwen4-35B-A3B` MoE, 2-bit `IQ2_S`, 32K active context of 1M, no drafter)
- **Files on disk:** `/data/magnitude-models/hub/models--ISTA-DASLab--Qwen4-35B-A3B-GSQ-RCO-GGUF/` (`13G` + `21G` model shards + `861M` `mmproj-Qwen4-35B-A3B-BF16.gguf` = `35G` total; DFlash2 drafter `754M` downloaded separately but not used since IQ2_S fits only without a drafter)
- **Engine:** Magnitude `0.3.21` (`magnitude serve` on `127.0.0.1:10100`), **Vulkan** backend (Magnitude's CUDA path enforces an `sm_80` floor; GTX 1050 is `sm_61`)
- **Hardware:** NVIDIA GeForce GTX 1050 (4 GiB VRAM, `sm_61`, 112 GB/s), Intel Core i7-7700HQ (4C/8T), 14 GiB RAM, `/data` ext4 SSD (`37 GB` free after download)
- **Bench scripts & logs:** [`notes/magnitude-bench/`](magnitude-bench/) (`qwen_test.sh`, `pp.py`, `tg.py`, `qwen_prompt.py`, `qwen_bench.log`, `inkling_bench.log`, `q_ram.log`, `inkling_ram.log`)

## Verdict

- **A 35B-A3B MoE actually runs comfortably on a 4 GiB GTX 1050 + 14 GiB RAM laptop via Magnitude's SSD/RAM/VRAM expert streaming:** warm `tg128` decode reaches **7.3–8.5 tok/s** (beating Magnitude's own `~6–7 tok/s` estimate and **2.7× faster** than Inkling 2 Mini's `3.1 tok/s` reference), and 2.1K-token prefill hits **~51.8 tok/s**.
- **Memory stayed well inside the safety envelope:** peak RAM `12,925 MB`, minimum available RAM `2,435 MB` (the `< 1,024 MB` auto-stop guard never tripped), peak VRAM `3,739 MiB / 4,096 MiB`.
- **One stability hiccup:** the first generation immediately after the 2.1K prefill hit a Vulkan expert-bank reactor deadlock (`DecodeReactor::prepare_flight stalled >5s waiting for slot reuse`), triggering an automatic worker restart (`HTTP 500` during reload). Every request after the reload succeeded cleanly and sped up (`5.6 → 7.3 → 8.5 tok/s`) as hot experts settled in cache.
- **Cold load is slow (`459 s` / `7m 39s`),** so this setup is viable for persistent local sessions, not quick cold-start CLI calls.

---

## 1. Benchmark Results (`IQ2_S`, `reasoning_effort: none`, streaming OpenAI API)

| Phase / Script | Prompt Tok | Gen Tok | TTFT | Throughput | Wall | Outcome |
|---|---:|---:|---:|---:|---:|---|
| Cold load (`magnitude models load`) | — | — | — | — | **459 s** (`7m 39s`) | Ready (`32K` ctx) |
| Prefill (`pp.py`) | 2,127 | 2 | **41.08 s** | **~51.8 tok/s** pp (`2.1 t/s` 2-tok decode) | 42.0 s | PASS |
| Smoke (`qwen_prompt.py`, run 1) | 69 | — | — | — | — | FAIL (reactor stall → worker restart) |
| Decode (`tg.py`, run 1) | 33 | — | — | — | — | HTTP 500 (worker reloading) |
| Decode (`tg.py`, run 2, post-reload) | 33 | 128 | 116.43 s* | **5.6 tok/s** | 139.5 s | PASS (*TTFT included reload wait) |
| Decode (`tg.py`, run 3, warm) | 33 | 128 | 5.55 s | **7.3 tok/s** | 23.3 s | PASS |
| Smoke (`qwen_prompt.py`, warm retry) | 69 | 79 | 24.4 s | **7.05 tok/s** | 35.8 s | **`PALINDROME_PASS`** |
| Decode (`tg.py`, run 4, warm retry) | 33 | 128 | **3.20 s** | **8.5 tok/s** | **18.3 s** | PASS |

### Smoke test output (`/tmp/magnitude-smoke/qwen_is_palindrome.py`)
```python
def is_palindrome(s):
    filtered = [ch.lower() for ch in s if ch.isalnum()]
    return filtered == filtered[::-1]

assert is_palindrome("racecar") == True
assert is_palindrome("A man, a plan, a canal: Panama") == True
assert is_palindrome("hello world") == False
```
Executed cleanly with `python3 -I` (`PALINDROME_PASS`).

---

## 1b. NVMe (`ntfs3`, `2.55 GB/s`) vs USB `/data` (`ext4`, `0.445 GB/s`) — `Qwen4-35B-A3B IQ2_S`

Moved `modelsDirectory` from `/data/magnitude-models` (USB `ADATA SE760`) to `/mnt/nvme/magnitude-models` (internal `XPG GAMMI` NVMe mounted via in-kernel `ntfs3`). Magnitude's storage probe jumped **5.7×** (`0.1508 s` → `0.0264 s` for 64 MiB = **`2.55 GB/s`**). Raw logs: [`qwen_nvme_bench.log`](magnitude-bench/qwen_nvme_bench.log), [`qwen_nvme_ram.log`](magnitude-bench/qwen_nvme_ram.log).

| Metric | USB `/data` (`0.445 GB/s`) | NVMe `ntfs3` (`2.55 GB/s`) | Improvement |
|---|---:|---:|---|
| **Load time** | `459 s` (`7m 39s`) | **`132 s`** (`2m 12s`) | **3.5× faster** |
| **Prefill (`pp.py`, 2,127 tok)** | `41.08 s` (`51.8 tok/s`) | **`34.18 s` (`62.2 tok/s`)** | **+20% faster** |
| **`is_palindrome` smoke** | Stall → retry `24.4 s` TTFT, `7.05 t/s` (`35.8 s` wall) | **1st-try PASS: `4.9 s` TTFT, `7.43 t/s` (`21.6 s` wall)** | **5× faster TTFT, 0 stalls** |
| **`tg128` Run 1 / 2 / 3** | HTTP 500 / `5.6` / `7.3` (`8.5` warm #4) | **`7.5` / `8.1` / `8.3 tok/s`** (`2.71–2.75 s` TTFT) | Rock-solid, **2× lower TTFT** |
| **Total suite wall time** | `11m 57s` (+ retry) | **`4m 24s`** | **2.7× faster end-to-end** |
| **Peak RAM / Min Avail / VRAM** | `12,925` / `2,435` / `3,739 MiB` | **`10,194` / `5,164` / `3,738 MiB`** | **+2.7 GB RAM headroom, 0 stalls** |

---

## 2. Resource Profile & Fit Boundaries

- **Sampled during `qwen_test.sh` (1 s interval, `notes/magnitude-bench/q_ram.log`):**
  - Peak used RAM: **12,925 MB**
  - Minimum available RAM: **2,435 MB** (abort threshold `1,024 MB` never triggered)
  - Peak VRAM: **3,739 MiB / 4,096 MiB**
  - Post-unload (`magnitude models stop`): **6 MiB / 4,096 MiB** VRAM, **11 GiB** available RAM
- **Magnitude's assessment budget on this box:** `11.20 GB` fixed (`4.22 GB` VRAM room + `6.99 GB` host RAM supply).
  - **`IQ2_S` (36.8 GB):** Only Qwen4 quant marked runnable (`"Streams from RAM"`, GPU `4.1 GB` / RAM `9.1 GB` / `22.3 GB` on SSD, `32K` ctx, no drafter).
  - **`NVFP4` (44.8 GB):** Refused (`needs 11.80 GB`, shortfall `-465 MB` @32K, `-167 MB` @4K).
  - **`UD-Q8_K_XL` (63.2 GB):** Refused (`needs 13.49 GB`, shortfall `-1.93 GB` @32K).

---

## 3. Comparison vs Other Local Models on This Box

| Model | Engine / Backend | Size on Disk | Peak RAM / VRAM | Cold Load | Prefill (~2.1–2.3K) | Decode (`tg128`) | `is_palindrome` |
|---|---|---:|---|---:|---:|---:|---|
| **`Qwen4-35B-A3B` (`IQ2_S`)** | Magnitude 0.3.21 (Vulkan, `32K`) | 35 GB | 12.9 GB / 3.74 GB | 459 s | **~51.8 tok/s** | **7.3 – 8.5 tok/s** | **PASS** (`7.05 t/s`) |
| **`Inkling-2-Mini` (`Q2_K_XXS` + DFlash2)** | Magnitude 0.3.21 (Vulkan, `24K`) | 6.1 GB + 0.99 GB | **10.7 GB / 3.61 GB** | **401 s** | ~8.0 tok/s (`284.8 s`) | **4.3 → 6.0 tok/s** (`6.48 t/s` code) | FAIL* (forgot `: Panama` in assert) |
| `LFM3-1.7B` (`Q4_1-pure`) | Magnitude 0.3.21 (Vulkan) | 1.09 GB | 7.55 GB / 1.40 GB | ~150 s | ~40 tok/s | ~54 tok/s | PASS |
| `LFM3-1.7B` (`Q4_1-pure`) | `llama.cpp` patched `mmvq` (CUDA) | 1.09 GB | — / 1.37 GB | <2 s | — | 75.4 tok/s (`63.5` w/ server) | — |
| `Inkling-2-Mini` (plain ref.) | — | — | — | — | — | 3.1 tok/s | — |

*\*Note on `Inkling-2-Mini Q2_K_XXS + DFlash2` (`local:inkling-2-mini-q8_0:f3622719cd56`, log `/tmp/magnitude-smoke/inkling_bench.log`):*
- `magnitudedev/Inkling-2-Mini-DFlash2-GGUF/Inkling-2-Mini-DFlash2-BF16.gguf` (`990 MB`) attaches cleanly to the local `Q2_K_XXS` GGUF at `24K` context (`Fits at 24K`) and ran with **zero stalls** (`min_avail_RAM = 4,647 MB`), roughly doubling Inkling's decode speed from `3.1` → **`6.0–6.48 tok/s`**.
- However, `Qwen4-35B-A3B IQ2_S` still beats it across the board on this box: **6.5× faster prefill** (`51.8` vs `8.0 tok/s`), **~1.4× faster warm decode** (`8.5` vs `6.0 tok/s`), `32K` vs `24K` context, and cleaner `is_palindrome` output (Inkling wrote a valid `is_palindrome()` function but truncated its own assert string to `"A man, a plan, a canal!"`).
- Where `Inkling-2-Mini Q2_K_XXS + DFlash2` wins: **5× smaller on disk** (`7.1 GB` vs `35 GB`), **2.2 GB more RAM headroom** (`4.65 GB` vs `2.44 GB` min avail), and **zero Vulkan reactor stalls**.

---

## 3b. Head-to-Head Run Data: `Inkling-2-Mini` (`Q2_K_XXS` + DFlash2, `24K` ctx)

- **Model ID:** `local:inkling-2-mini-q8_0:f3622719cd56` (`/data/models/Inkling-2-Mini-dondon-Q2_K_XXS.gguf`, `6.1 GB`, copied from HD1 `models-offload/inkling-2-mini-strata/` so Magnitude's watched folder detects it off SSD)
- **Drafter:** `magnitudedev/Inkling-2-Mini-DFlash2-GGUF/Inkling-2-Mini-DFlash2-BF16.gguf` (`990 MB`, `VERDICT: Works · DFlash2`, attached via `magnitude models drafter`)
- **Context:** `24K` (`32K` needed `412.5 MB` more with DFlash2; `24K` fits cleanly)
- **Raw logs:** [`notes/magnitude-bench/inkling_bench.log`](magnitude-bench/inkling_bench.log), [`notes/magnitude-bench/inkling_ram.log`](magnitude-bench/inkling_ram.log)

| Phase / Script | Prompt Tok | Gen Tok | TTFT | Throughput | Wall | Outcome |
|---|---:|---:|---:|---:|---:|---|
| Cold load (`magnitude models load`) | — | — | — | — | **401 s** (`6m 41s`) | Ready (`24K` ctx + DFlash2) |
| Prefill (`pp.py`) | 2,269 | 2 | 284.82 s | **~8.0 tok/s** pp (`3.2 t/s` 2-tok decode) | 285.7 s | PASS |
| Smoke (`qwen_prompt.py`) | 69 | 98 | 10.2 s | **6.48 tok/s** (`pp ~6.7 t/s`) | 25.9 s | **FAIL*** (assert typo) |
| Decode (`tg.py`, run 1) | 26 | 128 | 5.41 s | **4.3 tok/s** | 35.1 s | PASS |
| Decode (`tg.py`, run 2) | 26 | 128 | 5.32 s | **5.7 tok/s** | 27.8 s | PASS |
| Decode (`tg.py`, run 3) | 26 | 128 | **5.20 s** | **6.0 tok/s** | **26.7 s** | PASS |

- **Memory (1 s sampler):** `peak_used_RAM = 10,711 MB`, `min_avail_RAM = 4,647 MB` (guard never tripped), `peak_VRAM = 3,605 MiB / 4,096 MiB`. **0 stalls / 0 worker restarts.**
- **Smoke output note:** `is_palindrome(s)` itself was correct (`''.join(c for c in s.lower() if c.isalnum())`), but the model truncated its own assert string to `assert is_palindrome("A man, a plan, a canal!") == True` (missing `: Panama`), causing `AssertionError`.

### NVMe (`ntfs3`) vs USB `/data` (`ext4`) check (`Inkling-2-Mini Q2_K_XXS + DFlash2`, `24K` ctx)
Moved `Inkling-2-Mini-dondon-Q2_K_XXS.gguf` (`6.1 GB`) from `/data/models/` (USB `ADATA SE760`) to `/mnt/nvme/models/` (internal `XPG GAMMI` NVMe mounted via in-kernel `ntfs3`, `21 GB` free after move). Raw logs: [`inkling_nvme_bench.log`](magnitude-bench/inkling_nvme_bench.log), [`inkling_nvme_ram.log`](magnitude-bench/inkling_nvme_ram.log).

| Metric | USB `/data` (`ext4`) | NVMe (`ntfs3`) | Notes |
|---|---:|---:|---|
| Load time | `401 s` | **`101 s`** | 4× faster (NVMe + cached Vulkan shaders) |
| Prefill (`pp.py`, 2,269 tok) | `284.8 s` (`8.0 t/s`) | **`276.9 s` (`8.2 t/s`)** | Slight edge |
| Short-prompt TTFT (`tg.py`, 26 tok) | `5.20–5.41 s` | **`4.68–4.74 s`** | ~12% faster |
| Code gen (`is_palindrome`) | `6.48 tok/s` (`10.2 s` TTFT) | `5.56 tok/s` (**`8.5 s`** TTFT) | Both failed on self-written assert typo |
| Decode (`tg128` ×3) | **`4.3 → 5.7 → 6.0 tok/s`** | `3.9 → 4.5 → 4.5 tok/s` | Not SSD-bound (`6.1 GB` fits in RAM+VRAM); variance from `4%` vs `7%` VRAM experts + DFlash2 acceptance |
| Peak RAM / Min Avail / VRAM | `10.7 GB` / `4.65 GB` / `3,605 MiB` | **`10.2 GB` / `5.15 GB` / `3,604 MiB`** | 0 stalls |

- **Takeaway:** `ntfs3` NVMe works cleanly with Magnitude (`load_s = 101 s`, 0 stalls). `Inkling-2-Mini Q2_K_XXS` (`6.1 GB`) already fits in RAM+VRAM so steady-state decode isn't SSD-bound; the real NVMe streaming payoff will be on **`Qwen4-35B-A3B IQ2_S`** (where `22.3 GB` actually streams from disk) once ~15 GB is freed on `nvme0n1p3`.

---

## 4. Stability Diagnosis (Vulkan Expert-Bank Stall)

During the first `qwen_prompt.py` call (immediately following the 2,127-token `pp.py` prefill), `~/.magnitude/logs/inference.log` recorded:

```text
WARN magnitude_executor::experts::bank::reactor:
  DecodeReactor::prepare_flight stalled >5s waiting for slot reuse
  slot=25 prev_gen=3426 current=3425 gate_signalled=Some(false)
  ready_gen=Some(3426) settled=3425 reactor_phase=3 reactor_cursor=3426
```

- Magnitude's watchdog detected the stall (~16.8 s after step 92 began), terminated worker PID `1607891`, and spawned a fresh worker (`1612105`), which reloaded in ~85 s (faster than cold load thanks to OS page cache).
- Note from `inference.log`: `BankLayout VRAM raw stage not admitted: using 0 B SM-pull fallback slots=2 host_slots=136 h2d_gb_s=11.82 sm_pull_gb_s=12.12 vram_gb_s=82.7`, and the host tier backing was preempted (`Stopped { holding: Host, at: 0, preempted: true }`) when a request arrived immediately on ready.
- After the reload stabilized, 4 consecutive requests (`tg.py` ×3 + `qwen_prompt.py`) ran with zero stalls.

---

## 5. Reproduction

```bash
# Run full timed load + prefill + palindrome + tg128 x3 with 1 GiB RAM guard
bash ~/Github/evals/notes/magnitude-bench/qwen_test.sh 2>&1 | tee /tmp/magnitude-smoke/qwen_bench.log

# Unload when done (leaves magnitude serve running on 127.0.0.1:10100)
~/.magnitude/bin/magnitude models stop
```
