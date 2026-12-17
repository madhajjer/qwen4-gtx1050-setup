# Qwen4-35B-A3B PLE (`per_layer_token_embd`): `ngram-BF16` vs `ngram-Q8_0` (2026-12-14)

**Decision:** Set **`Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Q4_1emb` + `ngram-BF16`** (`/data/models/swift-qwen4-iq3xxs-q41emb/` → `/data/models/qwen4-ngram-bf16/Qwen4-35B-A3B-ngram-BF16.gguf`) as the default local 35B stack on the Ubuntu GTX 1050 laptop. Base `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Q4_1emb` also points to `ngram-BF16` (kept for short-cap Go `verify-loop`). Deleted `Qwen4-35B-A3B-ngram-Q8_0.gguf` (`21.76 GB`) from `ADATA SE760` (`+20.3 GiB` freed).

---

## 1. Direct Isolated KLD (`PLE: Q8_0 vs BF16`)

Measured with `~/llama.cpp-quark/build/bin/llama-perplexity` (`-c 512 --chunks 12 -ngl 99 --cpu-moe -ot per_layer_token_embd=CPU -fa on -t 6`, `LLAMA_MOE_CACHE_DIRECT_IO=0`). Identical `IQ3_XXS-Q4_1emb` shard 1; only PLE shard 2 swapped (`BF16` as base logits, `Q8_0` as test). Noise floor (`self-wiki.log`): `KLD = 0.000000`, `Max KLD = 0.000053`, `Same top-1 = 100.000%`.

| Comparison | Wiki Mean KLD | Wiki 99% | Wiki Top-1 | Wiki PPL ratio | Go Mean KLD | Go 99% | Go Max KLD | Go Top-1 | Go PPL ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`PLE: Q8_0 vs BF16` (direct)** | **`0.0211 ± 0.0012`** | `0.221` | `93.86%` | `1.0019` | **`0.0294 ± 0.0022`** | `0.366` | **`4.930`** | `95.26%` | `0.9945` |
| *Ref: `token_embd: Q4_1 vs BF16` (12-12)* | *`0.0262 ± 0.0014`* | *`0.275`* | *`93.27%`* | *`0.9957`* | *`0.0358 ± 0.0019`* | *`0.449`* | *`1.960`* | *`94.38%`* | *`0.9955`* |
| *Ref: `IQ2_S vs IQ3_XXS` (12-12)* | *`0.229 ± 0.010`* | *`2.45`* | *`82.1%`* | *`1.030`* | *`0.382 ± 0.016`* | *`4.48`* | — | *`84.0%`* | *`1.062`* |

**Takeaways:**
- `Q8_0` on `per_layer_token_embd.weight` is **not** lossless (~10–30× larger than typical `Q8_0` weight KLD, and ~80% as large as quantizing `token_embd` from `BF16 → Q4_1`). PPL stays flat (`8.136` vs `8.121` Wiki; `2.759` vs `2.774` Go), yet `Q8_0` PLE flips **6.1% of top-1 tokens on Wiki** and **4.7% on Go** (`RMS Δp` `3.44%` / `5.28%`, Go max KLD `4.93`).
- Indirect comparison against `stock IQ3_XXS + ngram-Q8_0` (`q41emb-ngbf16-{wiki,go}.log`: `0.0247` Wiki / `0.0359` Go vs `q41emb`: `0.0262` / `0.0358`) masked this because `token_embd` (`Q4_1`) and `PLE` (`Q8_0`) perturbations form a rough equilateral triangle in logit space.

Logs: `/data/kld-qwen4/direct-q8-vs-bf16-{wiki,go}.log`, `/data/kld-qwen4/direct-ngbf16-base-{wiki,go}.log`, `/data/kld-qwen4/q41emb-ngbf16-{wiki,go,speed,server}.log`.

---

## 2. Speed & Storage Impact (GTX 1050 4 GiB / 14 GiB RAM)

- **Disk:** `40.96 GB` (`BF16`) vs `21.76 GB` (`Q8_0`) — `+19.2 GB` on `/data`, **0 extra VRAM**.
- **32K Balanced (`prompt_n=2164`, `pred_n=128`, `q41emb-ngbf16-speed.log`):**
  - Run 1 (cold): `pp = 69.02 t/s`, `tg = 13.14 t/s`
  - Run 2 (warm): `pp = 143.72 t/s`, `tg = 13.93 t/s` (parity with `Q8_0`)
- **80K Long-CoT live (`verify-loop-web`, `PROFILE=long`, `-c 81920`, `3,894 MiB` VRAM):**
  - `BF16` (`19` calls): `pp` median **`61.3 t/s`**, `tg` median **`10.91 t/s`** (`8.60–12.98`)
  - `Q8_0` (`17` calls): `pp` median **`59.7 t/s`**, `tg` median **`11.53 t/s`** (`10.23–13.08`)
  - Net: `pp` parity, `tg` `−5.4%` median (cold NVMe page fetches dip slightly lower on the 41 GB file).

---

## 3. Matched 5-Task `verify-loop-web` A/B (`Swift + ngram-BF16` vs `Swift + ngram-Q8_0`)

Same 5-task guided slice (`TMO=2400`, `PROFILE=long`, `-c 81920`):
- **Q8_0 run:** `verify-loop-web/runs/web_swift5_guided_swift_qwen4` (2026-12-13)
- **BF16 run:** `verify-loop-web/runs/web_swift5_ngbf16_swift_qwen4` (2026-12-14)

| Task | `Swift + ngram-Q8_0` | `Swift + ngram-BF16` | `index.html` lines (`Q8_0` → `BF16`) | Notes |
|---|---|---|---|---|
| `W-0068` | FAIL `40.0m` (`1/3`) | FAIL `40.0m` (`1/3`) | `639 → 667` | Tie |
| `W-0049` | **PASS `12.5m` (`9/9`)** | FAIL `40.0m` (`8/9`) | `632 → 994` | Used `structuredClone()` cleanly; failed `Exp 1` only because it modeled `note` as order-level instead of per-item `<li>` |
| `W-0060` | **PASS `5.4m` (`10/10`)** | **PASS `5.8m` (`10/10`)** | `232 → 246` | Tie (`+0.4m`) |
| `W-0036` | FAIL `21.6m` (`7/8`) | FAIL `24.8m` (`7/8`) | `451 → 476` | Tie (`+3.2m`) |
| `W-0074` | **PASS `14.4m` (`5/5`)** | **PASS `14.5m` (`5/5`)** | `856 → 737` | Tie (`+0.1m`) |
| **Total** | **`3/5` · `94.0m` (med `14.4m`)** | **`2/5` · `125.1m` (med `24.8m`)** | — | `−1` pass from `W-0049` prompt-ambiguity coin flip |

**Qualitative trace findings (`think_attempt1.txt` + `app/index.html`):**
- Across `W-0068`, `W-0049`, `W-0060`, and `W-0036`, `ngram-BF16` consistently produced more detailed, defensive implementations (`Object.freeze()`, URL param validation, `Map.groupBy`, `Intl.DateTimeFormat`, `aria-live="polite"`, spec-accurate module-script `blocking="render"` reasoning).
- On `IQ3_XXS-Q4_1emb`, main-weight quantization (`~0.09–0.15` KLD) + `Q4_1` `token_embd` (`0.026–0.036` KLD) still dominate pass rate on a small `n=5` sample, so `ngram-BF16` is best viewed as a **nearly free fidelity upgrade** (eliminates `0.021–0.029` KLD for 0 VRAM and ~parity speed) rather than a dramatic pass-rate jump on its own.
