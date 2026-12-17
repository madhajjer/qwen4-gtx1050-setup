# Report: `Swift-Qwen4-35B-A3B` on Strata `0.1.79` CUDA12 + MTP — Serve Tweaks & `verify-loop` Full-104 Record (`85/104`, 15-12-2026)

## Executive Summary

- **New all-time local `verify-loop` Full-104 record (`Dev-61` + `Holdout-43`, `H1`, `seed=1`, single pass):** **`85 / 104 (81.7%)`** on **`Swift-Qwen4-35B-A3B IQ3_XXS-Q4_1emb` + `ngram-BF16`** served via **Strata `0.1.79` CUDA12 + MTP (`32K`, `k8v4`)** on the Ubuntu GTX 1050 (`4 GiB` VRAM, `14 GiB` RAM) in **`2h 53m 21s`** (`173.4m` wall, `0` OOMs, `0` HTTP 503s / restarts).
  - Beats the prior local Full-104 record (`Spark-X2.6-4B Q4_1-sharp-pascal + terse`: `67/104 = 64.4%`) by **`+18` tasks (`+17.3 pp`)** while generating **`−65.8%` fewer output tokens** (`142,977` vs `418,005`) and **`2.28×` more Call-1 solves** (`66/104 = 63.5%` vs `29/104 = 27.9%`).
  - **Dev-61:** **`52 / 61 (85.2%)`** (`ENV 28/29 = 96.6%`, `OOE 24/32 = 75.0%`).
  - **Holdout-43:** **`33 / 43 (76.7%)`** single-pass (`ENV 28/30 = 93.3%`, `OOE 5/13 = 38.5%`) — beats `Spark-4B` best single-pass (`29/43`) by `+4`, ties `Qwen4 IQ2_S` 2-run combined (`33/43`) and `Spark-4B` 4-run union (`33/43`), trailing only `Base Qwen4 IQ3_XXS` 2-run combined (`37/43`) and `Inkling-2-Mini Q2_K_XS` (`36/43`).
- **Sustained live serving speed (306 engine calls):** median **`17.9 tok/s`** decode (`14.7–19.7`, weighted `17.48 tok/s`), median **`85.3 tok/s`** uncached prefill (`78.9–91.4`), **`85.0%`** MTP draft acceptance (`96,252 / 113,199`), and **`59.4%`** prompt-token KV-cache reuse (`208,643 / 350,981` across `165/306` cached turns).
- **Serve-config refinement (`W-0060` A/B):** Adding `"answer_room": false` eliminated Strata's 512+512 split on `max_tokens=1024` think calls, cutting `W-0060` wall time from **`4.7m → 3.77m` (`−20%`)** while preserving **`10/10`** Playwright checks (`18.7 tok/s` code decode, `0` OOMs).

---

## 1. Part 1: Serve-Config Tweaks (`W-0060` A/B)

Config: `~/strata-engine/swift/serve-32k-tuned.json` (copy of `serve-32k.json` with `"effort_position": "end"` and `"answer_room": false`).
Run: `verify-loop-web/runs/web_strata1_tweaks_swift_qwen4` (`guided`, `MIN_FREE_MB=256`, `TMO=900`).

| Metric | `web_strata3` (`serve-32k.json`) | `web_strata1_tweaks` (`serve-32k-tuned.json`) | Delta |
|---|---:|---:|---|
| Verdict | **PASS (`10/10`)** | **PASS (`10/10`)** | Parity |
| Wall time | `4.7m` | **`3.77m`** | **`−20%` (`−56 s`)** |
| Think call (`max_tokens=1024`) | Split `512 + 494` (`thinking limited to 512`) | **Single `1,024`-tok call** (`16.3 tok/s`, `87 s`) | Eliminated split round-trip |
| Code call (`3,196` prompt tok) | `0 reused` | `0 reused` (`90.0 tok/s` pp, **`18.7 tok/s`** decode, `1,702` tok) | `openai_agent.py` toggles `enable_thinking` + edits user msg |
| Kernel OOMs | `0` | `0` | Clean |

**Takeaway:** `"answer_room": false` is a clean, unconditional win (`−20%` wall time on `W-0060`). `"effort_position": "end"` did not trigger KV reuse across `openai_agent.py`'s think→code transition because `openai_agent.py` toggles `enable_thinking` and rewrites the user prompt between the two calls; however, multi-turn Go repair loops keep a growing prefix and achieved `59.4%` prompt-token reuse natively.

---

## 2. Part 2: Go-3 Pre-Flight Gate (`spark-think1024` vs `spark-think512`)

Manifest: `verify-loop/runs/swift_ab_go3_20261213/manifest_go3.json` (`G-2013/T-002`, `G-2018/T-001`, `G-2022/T-001` — 3 hardest Holdout OOE tasks).
Config: `~/strata-engine/swift/serve-32k-go.json` (`effort_position: "end"`, `answer_room: false`, `reasoning_budget_tokens: 768`).

| Run | Engine / Model | Effective Think Budget | `G-2013/T-002` | `G-2018/T-001` | `G-2022/T-001` | Pass | Wall |
|---|---|---:|---|---|---|---|---:|
| `holdout43_..._10fail` | `llama.cpp` Base `q41emb` | uncapped (`-1`) | **PASS** | FAIL (`parse`) | FAIL (`parse`) | `1/3` | `19.0m` |
| `swift_ab_go3_20261213` | `llama.cpp` Swift `q41emb` | uncapped (`-1`) | FAIL (`guard`) | FAIL (`heldout`) | FAIL (`parse`) | `0/3` | `17.5m` |
| **`go3_strata_swift_20261214`** | **Strata Swift + `ngram-BF16`** | **`1024`** (`spark-think1024`) | **PASS** (`3` calls) | **PASS** (`2` calls) | FAIL (`parse`, `4,608` tok) | **`2/3`** | **`13.4m`** |
| `go3_strata_swift_rb512_20261214` | Strata Swift + `ngram-BF16` | `512` (`spark-think512`) | FAIL (`tests`) | FAIL (`guard`) | FAIL (`guard`) | `0/3` | `11.0m` |

**Key finding on `thinking_budget` precedence:** Strata's `serve/server.py` honors the client's `thinking_budget` JSON field before `cfg["reasoning_budget_tokens"]`. Unmodified `pi-harness` (`spark-think1024`) sends `thinking_budget: 1024` with `max_tokens: 1536`, leaving `494` code tokens after Strata's `</think>` wrap-up. While `spark-think512` eliminated the `parse` truncation on `G-2022/T-001` (advancing to `guard`), `512` thinking tokens starved multi-constraint reasoning (`2/3 → 0/3`). Default `spark-think1024` cleared the pre-flight gate decisively (`2/3`, beating both Base `1/3` and Swift `llama.cpp` `0/3`) with full KV-cache reuse (`1,874–2,046` tokens reused per turn), `18.1–19.6 tok/s` decode, and `0` OOMs.

---

## 3. Full-104 Results (`Dev-61` + `Holdout-43`)

Run directory: `verify-loop/runs/full104_strata_swift_rb1024_20261215`
Command: `node src/cli.mjs bench --root .. --manifest ../runs/ps_s1/manifest104.json --mode H1 --concurrency 1 --gate-lanes 2 --seed 1 --base-url http://127.0.0.1:8089/v1` (`autoCompact=false`).
GPU queue label: `strata_full104` (`wall_s = 10,400.58 s` = `2h 53m 21s`, peak VRAM `4,020 / 4,096 MiB`).

### Split Breakdown

| Split | Pass | ENV | OOE | Call-1 (`first1`) | Wave-1 | Repair | Model Calls | Output Tokens | Bench Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dev-61** | **`52/61 (85.2%)`** | **`28/29 (96.6%)`** | **`24/32 (75.0%)`** | `38/61 (62.3%)` | `48/61` | `4/61` | `135` | `73,897` | `91.7m` |
| **Holdout-43** | **`33/43 (76.7%)`** | **`28/30 (93.3%)`** | **`5/13 (38.5%)`** | `28/43 (65.1%)` | `30/43` | `3/43` | `99` | `69,080` | `81.0m` |
| **Full-104** | **`85/104 (81.7%)`** | **`56/59 (94.9%)`** | **`29/45 (64.4%)`** | **`66/104 (63.5%)`** | **`78/104`** | **`7/104`** | **`234`** | **`142,977`** | **`172.8m`** |

### Cross-Model Comparison (`verify-loop` Full-104 & Holdout-43)

| Model & Stack | Full-104 | Dev-61 | Holdout-43 | Holdout ENV (30) | Holdout OOE (13) | Call-1 (Full-104) | Output Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Swift-Qwen4-35B-A3B` `IQ3_XXS-Q4_1emb` + `ngram-BF16` (Strata 32K, single pass)** | **`85/104 (81.7%)`** | **`52/61 (85.2%)`** | **`33/43 (76.7%)`** | **`28/30 (93.3%)`** | **`5/13 (38.5%)`** | **`66/104 (63.5%)`** | **`142,977`** |
| `Spark-X2.6-4B` `Q4_1-sharp-pascal` + terse (`iter17`, single pass) | `67/104 (64.4%)` | `38/61 (62.3%)` | `29/43 (67.4%)` | `24/30 (80.0%)` | `5/13 (38.5%)` | `29/104 (27.9%)` | `418,005` |
| `Spark-X2.6-4B` `Q4_1-pure-bf16src` (`iter15`, single pass) | `61/104 (58.7%)` | `34/61 (55.7%)` | `27/43 (62.8%)` | `25/30 (83.3%)` | `2/13 (15.4%)` | `21/104 (20.2%)` | `464,437` |
| *Ref: `Base Qwen4-35B-A3B` `IQ3_XXS-Q4_1emb` (`llama.cpp`, 2-run combined)* | *—* | *—* | **`37/43 (86.0%)`** | **`30/30 (100%)`** | **`7/13 (53.8%)`** | *—* | *—* |
| *Ref: `Inkling-2-Mini` `Q2_K_XS` (Holdout-43 only)* | *—* | *—* | `36/43 (83.7%)` | — | — | *—* | *—* |
| *Ref: `Qwen4-35B-A3B` `IQ2_S-Q4emb` (Magnitude, 2-run combined)* | *—* | *—* | `33/43 (76.7%)` | `28/30 (93.3%)` | `5/13 (38.5%)` | *—* | *—* |

*(Note: `G-2013/T-002` and `G-2018/T-001` both passed in the Go-3 pre-flight with the same `serve-32k-go.json` at `seed=1`, reflecting per-request seed sequence sensitivity in `pi-harness` (`seedSeq++`) when tasks run in isolation vs inside the 104-task sequence. Taking the union of Full-104 + Go-3 pre-flight puts Strata Swift at `35/43 = 81.4%` on Holdout-43.)*

---

## 4. Failure-Gate Histogram & All 19 Failures

- **Gate hygiene across 104 tasks:** **`0` `build`**, **`0` `vet`**, **`0` `lint` (`golangci-lint`)**, **`0` `coverage`**, **`0` `mutation`**, **`0` `model_error`**.
- **19 failures (`16` OOE, only `3` ENV):**
  - `tests`: **8** (`4` Dev, `4` Holdout)
  - `guard` (`G7-size > 40` lines): **5** (`2` Dev, `3` Holdout — all `48–59` lines, matching the known Qwen4 defensive-verbosity quirk)
  - `heldout`: **3** (`1` Dev, `2` Holdout)
  - `parse`: **3** (`2` Dev, `1` Holdout — `2` EOF truncations at `4,608` tok from `thinking_budget: 1024` leaving `494` code tok on `G-1005/T-002` & `G-2022/T-001`, plus `1` syntax brace newline on `G-0002/T-002`)

| Split | Task | ENV | Gate | Out Tok | Wall | First Error |
|---|---|---|---|---:|---:|---|
| Dev | `G-0001/T-001` | OOE | `tests` | `2,914` | `190.6 s` | `ParseAmount("12.34") = 1210, want 1234` |
| Dev | `G-0002/T-002` | OOE | `parse` | `561` | `56.9 s` | `unexpected semicolon or newline before {` |
| Dev | `G-1001/T-004` | OOE | `guard` | `2,721` | `185.7 s` | `G7-size: 56 lines, limit 40` |
| Dev | `G-1002/T-001` | OOE | `tests` | `2,139` | `153.4 s` | `TestParseDuration` panic: index out of range `[2]` |
| Dev | `G-1003/T-004` | OOE | `heldout` | `3,617` | `243.3 s` | held-out tests failed |
| Dev | `G-1005/T-002` | OOE | `parse` | `4,608` | `298.2 s` | EOF truncation (`494` code-tok cap) |
| Dev | `G-1006/T-001` | OOE | `guard` | `4,087` | `250.2 s` | `G7-size: 49 lines, limit 40` |
| Dev | `G-1012/T-001` | OOE | `tests` | `4,389` | `294.0 s` | `TestParseLine/empty_message` |
| Dev | `G-1012/T-002` | **ENV** | `tests` | `1,159` | `97.0 s` | `TestValidateFilter/keys: got invalid key; want <nil>` |
| Holdout | `G-2012/T-001` | OOE | `tests` | `3,266` | `213.3 s` | `TestParseMAC/colon` |
| Holdout | `G-2013/T-002` | OOE | `tests` | `4,172` | `265.4 s` | `TestPriceShift/overtime` *(passed in Go-3 pre-flight)* |
| Holdout | `G-2016/T-002` | OOE | `guard` | `4,387` | `276.6 s` | `G7-size: 48 lines, limit 40` |
| Holdout | `G-2018/T-001` | OOE | `guard` | `4,594` | `283.9 s` | `G7-size: 54 lines, limit 40` *(passed in Go-3 pre-flight)* |
| Holdout | `G-2020/T-001` | OOE | `heldout` | `2,319` | `161.9 s` | held-out tests failed |
| Holdout | `G-2022/T-001` | OOE | `parse` | `4,608` | `294.1 s` | EOF truncation (`494` code-tok cap) |
| Holdout | `G-2022/T-002` | OOE | `guard` | `4,338` | `274.8 s` | `G7-size: 59 lines, limit 40` |
| Holdout | `G-2022/T-004` | **ENV** | `tests` | `3,880` | `247.0 s` | `TestEffectiveCache/bad_shared` |
| Holdout | `G-2024/T-001` | OOE | `heldout` | `3,599` | `245.5 s` | held-out tests failed |
| Holdout | `G-2024/T-003` | **ENV** | `tests` | `2,921` | `196.8 s` | `TestFormatSummary/tsv` |

---

## 5. Engine Telemetry & Stability (`strata-engine-8089.log`)

- **Total engine calls:** `306` (`234` harness model calls; `72` think→answer budget wrap-up continuations, each reusing `>99%` of prompt KV).
- **Prompt-cache reuse:** **`208,643 / 350,981` tokens (`59.4%`)** reused across `165 / 306` (`53.9%`) calls.
- **Uncached prefill (`141` calls):** median **`85.3 tok/s`** (`min 78.9`, `max 91.4`).
- **Decode (`306` calls, `163,453` generated tok in `155.8m`):** median **`17.9 tok/s`** (`mean 17.8`, `weighted 17.48`, `min 14.7`, `max 19.7`).
- **MTP draft acceptance:** **`85.0%`** (`96,252 / 113,199`).
- **Stability:** **`0` OOMs** in `journalctl -k`, **`0` HTTP 503s**, **`0` engine restarts**, **`0` `still thinking` cutoffs** across nearly 3 continuous hours at `4,020 / 4,096 MiB` VRAM.
