# Strata q4-lite 0.1.79 cuda12 engine vs llama.cpp-quark: Swift-Qwen4 on GTX 1050 (14-12-2026)

Engine: Strata v0.2.30 asset `strata-q4-lite-0.1.79-linux-x86_64-cuda-cuda12.tar.gz` (sha256 verified against v0.2.31 feed),
BUILD archs 60;61;...;89, CUDA 12.9 runtime bundled, driver 580.196.07. Installed in `~/strata-engine` (on `/`, /data full).
Model: Swift-Qwen4 GSQ-RCO IQ3_XXS-Q4_1emb shard 1 + ngram-BF16 PLE. Q4_1 token_embd accepted, output coherent.

Prep (Strata src 53f5815, `~/strata-engine/src`, uv venv `.venv`):
- `qwen4_split_gguf.py` -> `swift/swift-trunk40.gguf` (14.35 GB, 7m22s off /data USB SSD)
- `iq_pack.py --compat-bf16` -> `swift/pack` (822 MB, 19 s)
- `make_profile.py --no-base --n-layer 40 --n-expert 256`; `qwen4_mtp_rt.py --experts native` -> `swift/mtp-rt-blk40` + draft_vocab.bin
- A native pack requires `--mtp`/`--spec >= 2`; cannot run drafter-less.

Run: `strata --pack swift/pack --native/--native-dense-gguf swift-trunk40.gguf --ple-gguf <ngram-BF16> --expert-profile ...
--expert-cache auto --prefill 4096 --max-context 8192 --kv int8 --vram-reserve-mib 256 --mtp swift/mtp-rt-blk40 --spec 3 --spec-min-p 0.5`,
31-token prompt, thinking off.

| STRATA_RESIDENT_HEADROOM_GIB | experts in RAM | decode | CPU pool ms/tok |
|---|---:|---:|---:|
| default (4) | 5.60 GiB | 2.37 tok/s (128) | 381 |
| 1.5 | 8.16 GiB | 6.75 tok/s (128) | 106 |
| 0.75 | 9.00 GiB | 8.47 tok/s (256) | 71 |


Trunk40 copied to internal NVMe (`/run/media/hajir/BEB6E9C1B6E979F3/models/strata-swift/`, ntfs3), same flags, 256 tokens, same output tokens:

| headroom | experts in RAM | disk read ms/round | decode | CPU pool ms/tok |
|---|---:|---:|---:|---:|
| 0.75 (NVMe) | 9.01 GiB | 9.7 (1.39 GB/s/thread) | 11.98 tok/s | 35 |
| 4 (NVMe) | 5.86 GiB | 40.5 | 9.31 tok/s | 61 |

GPU cache: 705 of 10,240 experts (4 GB card). MTP acceptance ~0.5, 1.02-1.04 tok/round (no gain).
Load + first token 31-50 s. Verdict (NVMe best 11.98): still slower than llama.cpp-quark Swift 32K (13.1-13.9 tok/s tg); keep llama.cpp as default.
Not tried: HTTP serve via Control, longer context, `STRATA_RESIDENT_PIN=0`.

## Terminal CLI run, full expert arena (14-12-2026 21:46-21:56 WIB)

Desktop app and agy closed: 13.5 GiB available, 0.9 GiB swap. NVMe trunk40, 256 tokens, same prompt. At H<=0.25 the
**full 11.28 GiB expert arena fits** (`cudaHostRegister PORTABLE ok`, every expert in RAM), so the 9.01 GiB copy, the
8.0 GiB pin cap and the step-4 pin-reserve knob no longer matter. No OOM in `journalctl -k` after any run.

| run | H | prefill chunk | MTP | GPU expert cache | decode | CPU pool ms/tok |
|---|---:|---:|---|---:|---:|---:|
| h0.25 a | 0.25 | 4096 | off (VRAM short) | auto 685 | 15.97 tok/s | 22.0 |
| h0.25 b | 0.25 | 4096 | off | auto 685 | 15.25 tok/s | 23.8 |
| h0 | 0 | 4096 | off | auto 685 | 12.62 tok/s | 29.3 |
| p512 | 0.25 | 512 | off | auto 685 | 13.86 tok/s | 29.6 |
| mtp-ec150 | 0.25 | 512 | **on** | 150 | **17.92 tok/s** | 77.6 |
| mtp-ec150b | 0.25 | 512 | on | 150 | 15.55 tok/s | 93.0 |
| mtp-ec175 | 0.25 | 512 | on | 175 | 17.77 tok/s | 86.8 |
| mtp-ec200 | 0.25 | 512 | on | 200 | 17.78 tok/s | 73.4 |

MTP acceptance 0.85-0.89, 2.4-2.7 tokens per round (the earlier ~0.5 / 1.03 came from the mmap path). Run-to-run
spread is ~2 tok/s, so H=0 vs 0.25 and the EC values are within noise. Getting MTP to start took three changes:
- `STRATA_MTP_KEEP=1` plus `--prefill 512` (a 4096-token chunk wanted 600 MiB, 14 MiB free).
- `--vram-reserve-mib 128`.
- A fixed `--expert-cache 150-200`. With `auto` the cache takes the freed VRAM and the 170 MiB draft head or the
  verify capture runs out of memory; at 250 or 300 slots the head does not fit.
`--draft-vocab arabic` (the engine's hint) is not a `generate` flag; only `--mtp-draft-vocab FILE`, which needs a smaller vocab file.

**Verdict:** best Strata config = H=0.25, MTP on, EC 175-200, prefill 512: **~17.8 tok/s** (3 of 4 runs), above
llama.cpp-quark Swift 32K (13.1-13.9). Caveats: 8K context and a 31-token prompt (llama.cpp number is at 32K); load
~11 s arena + GEMM warm 6-32 s; needs the terminal CLI with ~13.5 GiB RAM free. Not yet tested: long prompt/prefill,
serve mode, output parity vs llama.cpp on the agentic evals. llama.cpp stays default until those are tested.

Best command:
```
TAG=-mtp EC=175 VRES=128 PREFILL=512 STRATA_MTP_KEEP=1 H=0.25 ~/strata-engine/run-swift.sh 256
```
Script knobs (default = the old behaviour): `PREFILL` (4096), `VRES` (256), `EC` (auto), `EXTRA` (extra args), `TAG` (log suffix).
Logs: `~/strata-engine/swift/run-h0.25{-a,-b,-p512,-mtp-ec150,-mtp-ec150b,-mtp-ec175,-mtp-ec200}.log`, `run-h0.log`.

## Long-prompt test vs llama.cpp-quark (14-12-2026 21:59-22:09 WIB)

Same 5,936 token ids for both: four Swift/Qwen4 notes plus "summarize each note, pick an engine for a 4 GB GPU"; thinking
off; greedy; 256 new tokens. Ids file: `~/strata-engine/swift/long6k.ids`. Both engines ran one at a time; no OOM.

| engine / config | prefill | time to first token | decode | 6K + 256 total |
|---|---:|---:|---:|---:|
| Strata MTP, EC 175, prefill chunk 512 (run a) | 69.1 tok/s | 91.5 s | **17.08 tok/s** | ~106 s |
| Strata, same config (run b) | 70.4 tok/s | 84.7 s | 15.19 tok/s | ~102 s |
| llama.cpp-quark Profile 1 32K, request 1 (cold) | 80.9 tok/s | 73.4 s | 12.45 tok/s | 94.2 s |
| llama.cpp-quark, request 2 (warm, `cache_prompt` off) | **131.9 tok/s** | 45.0 s | 12.94 tok/s | **64.9 s** |

- Strata no-MTP cannot run this prompt: with `--expert-cache auto`, prefill chunks of 4096, 2048 and 1024 all ran out of VRAM.
- Strata restarts per run (CLI `generate`), so it has no warm second request; llama-server's warm number is what a live
  agent loop sees.
- Output: both coherent and on task; identical for the first 35 tokens, then they diverge (different kernels). Both
  summarise Note 1 with the same figures; Strata called the repo "Swift's official" (it is UkisAI's ungated one).
- Break-even: Strata's ~3.5 tok/s decode lead pays back its ~40 s prefill deficit (vs warm llama-server) only after
  ~2,700 generated tokens; vs cold llama.cpp it takes ~700 tokens.

**Verdict:** Strata wins decode (~16-17 vs ~12.5-13 tok/s), but its prefill is held to 512-token chunks by the 4 GB card with
MTP on, so it is slower to first token on long prompts (85-92 s vs 45-73 s). For prompt-heavy agent loops llama.cpp-quark
stays the default. Strata is worth using for short prompts with long outputs (>~2.7K tokens), or with serve mode
(not tested yet; it may keep warm state).

## Run recipe (script: `~/strata-engine/run-swift.sh`)

```
H=0.25 ~/strata-engine/run-swift.sh 256     # H = STRATA_RESIDENT_HEADROOM_GIB; log -> ~/strata-engine/swift/run-h<H>.log
```
Prompt: `swift/prompt.ids` (31 tokens, Fibonacci, thinking off). New prompts: tokenize with
`.venv/bin/python -I` + `strata_tokenizer.Tokenizer.from_gguf(<trunk40>).encode(text, parse_special=True)`, comma-join.

RAM ceiling notes (from the 0.75 NVMe log):
- Experts outside the 705-slot GPU cache = **10.50 GiB**: the max useful RAM copy (not 14 GB).
- Engine wants 9.62 GiB auto copy; got 9.01 (headroom floor ~1 GiB + 0.25 margin), only 8.00 GiB page-locked
  (pin reserve), rest pageable. Expert arena (11.28 GiB) did not fit -> experts read in place from the GGUF.
- VRAM too short for the draft layer: runs went without MTP (`STRATA_MTP_KEEP=1` forces it).
- To push toward 10.5 GiB: run from a terminal `claude` CLI (not the desktop app, ~0.9 GB RSS), close agy,
  try H=0.25 then H=0, check `journalctl -k` for OOM. H=0.25/0 runs from the desktop app were stopped before finishing.

---

## Phase 1: Peak tuning, 32K context, and HTTP serve mode (14-12-2026 22:15–22:49 WIB)

### Key levers found

1. **`--mtp-draft-vocab src/terminal/data/draft_vocab_en.bin`** (40,525 vs 106,299 tokens): cuts MTP draft head VRAM from **170.3 → 64.9 MiB** (`−105.4 MiB`), cuts MTP drafting overhead from `10.4 → 6.3 ms/round`, and *improved* acceptance (`0.883 → 0.899`).
2. **`STRATA_PREFILL_CPU_SHARE=auto`**: offloads 58–66% of prefill experts to the CPU in parallel with GPU DMA, cutting PCIe streamed experts on `long6k` from `89,851 → 33,761`.
3. **Bigger prefill chunk (`PREFILL=1024` / `1536` at 8K)**: freed VRAM from `draft_vocab_en.bin` allows `PREFILL=1024` (`EC=175`) or `PREFILL=1536` (`EC=80`). `PREFILL=2048` OOMs by 16 MiB even at `EC=80`.
4. **MTP `--spec` sweep** (`prompt.ids`, 256 tok, `EC=175`, `PREFILL=1024`): `--spec 3` is the optimum on CPU-offloaded MoE (`18.06 tok/s` at `min-p 0.50`, `18.24 tok/s` at `min-p 0.65`, vs `17.54`/`16.83` at `--spec 4` and `14.18` at `--spec 5 --spec-min-p 0.4` because wider verify windows add distinct CPU experts per round).
5. **32K context parity (`--max-context 32768 --kv k8v4`)**: fits with MTP (`EC=80`, `PREFILL=512`, `VRES=64`, `draft_vocab_en.bin`).
6. **HTTP serve mode (`serve/server.py` + `strata --serve`, config: `~/strata-engine/swift/serve-32k.json`)**:
   - `--serve` defaults `--lookup-max-t` to 12 (`70.5 MiB`) and pre-captures verify graphs at startup, so 32K serve needs `--lookup-max-t 0 --suffix-draft 0 --expert-cache 40 --conversation-cache-mib 0 --prompt-cache 6`.
   - Boots in **19–22 s** (`4,020 MiB` VRAM, 0 graph-recapture thrashing).
   - Auto-tunes `pcie_frac` from `0.55 → 0.75` after measuring CPU pool (`5.1 GB/s`) vs PCIe (`12.5 GB/s`), lifting sustained multi-turn decode to **`17.7–18.7 tok/s`** even at 10K–16K context.
   - Notes: `--mtp-q4 all` adds `+65 MiB` VRAM copies (not a VRAM saver). `--prefill-head-alias` requires `--short-read 0` and `--expert-cache auto` (incompatible with fixed `EC` + MTP).

### Verified CLI & Serve numbers (`long6k.ids` 5,936 tok + 256 new, greedy; medians of >=2 runs)

| config | ctx | prefill | TTFT | decode | 6K + 256 total |
|---|---:|---:|---:|---:|---:|
| Previous Strata CLI baseline (`EC=175, P=512`) | 8K | 69.8 tok/s | 88.1 s | 16.1 tok/s | ~104 s |
| **Peak Strata CLI 8K** (`EC=175, P=1024, en vocab, cpu_share`) | 8K | **104.7 tok/s** | **59.6 s** | **16.22 tok/s** | **75.4 s** |
| Peak Strata CLI 8K (`EC=80, P=1536`, 1 run) | 8K | **110.6 tok/s** | **54.1 s** | 16.13 tok/s | **70.0 s** |
| **Peak Strata CLI 32K** (`EC=80, P=512, k8v4, en vocab, cpu_share`) | 32K | **96.5 tok/s** | **62.5 s** | **14.92 tok/s** | **79.7 s** |
| **Strata 32K HTTP Serve** (`serve-32k.json`, req 1 cold / req 2 warm uncached) | 32K | 88.0 / 87.6 tok/s | 67.6 / 68.0 s | **17.7 / 16.9 tok/s** | **84.8 / 83.2 s** |
| **Strata 32K HTTP Serve** (req 3 cached follow-up, `cache_n=6210`, +21 tok) | 32K | 18.5 tok/s (1.1 s) | 1.1 s | **16.4 tok/s** | **6.15 s** (82 tok) |
| *Ref: llama.cpp-quark Profile 1 32K (cold / warm uncached)* | 32K | *80.9 / 131.9 tok/s* | *73.4 / 45.0 s* | *12.45 / 12.94 tok/s* | *94.2 / 64.9 s* |

- Sustained 2K output (`prompt.ids` + 2,048 tok, Peak CLI 8K): **`16.12 tok/s`** (`127.0 s`, 82.2% acceptance, 2.57 tok/round).

---

## Phase 2: Output quality (`verify-loop-web`, 3-task matched A/B vs llama.cpp-quark, 14-12-2026 22:49–23:25 WIB)

Same `Swift-Qwen4 + ngram-BF16` weights, `guided` mode, `TMO=1800`, `MIN_FREE_MB=256`.
- **llama.cpp-quark baseline:** `verify-loop-web/runs/web_swift5_ngbf16_swift_qwen4` (`PROFILE=long`, `-c 81920`, `2026-12-14`)
- **Strata 32K serve run:** `verify-loop-web/runs/web_strata3_swift_qwen4` (`serve-32k.json`, `-c 32768 --kv k8v4`, `2026-12-14`)

| Task | `llama.cpp-quark` (`Swift + ngram-BF16`) | **Strata 32K serve (`Swift + ngram-BF16`)** | Lines (`llama` → `Strata`) | Notes |
|---|---|---|---|---|
| `W-0060` | **PASS `5.8m` (`10/10`)** | **PASS `4.7m` (`10/10`)** | `246 → 279` | Attempt 1 pass, **1.24× faster** |
| `W-0074` | **PASS `14.5m` (`5/5`)** | **PASS `19.6m` (`5/5`)** | `737 → 691` | Passed on Attempt 2 (Attempt 1 had 1 JS syntax typo) |
| `W-0049` | FAIL `40.0m` (`8/9`) | FAIL `10.2m` (`8/9`) | `994 → 658` | **Identical 8/9 & same `Exp 1: structuredClone` fail**, `rc=0` vs timeout (**3.9× faster**) |
| **Total (3 tasks)** | **`2/3` (`23/24` checks) · `60.3m` (med `14.5m`)** | **`2/3` (`23/24` checks) · `34.4m` (med `10.2m`)** | — | **100% quality parity (`23/24` checks), 1.75× faster wall time** |

### Live multi-turn speed across all 11 HTTP calls (`web_strata3_swift_qwen4`)
- **Uncached prefill (`8` calls, 2.1K–10.2K tok):** `82.3–86.7 tok/s` (median **`84.0 tok/s`** vs llama.cpp `61.3 tok/s`, **+37%**)
- **Decode (`11` calls, up to 6,158 gen tok at 10K–16K ctx):** `15.4–18.7 tok/s` (median **`18.1 tok/s`** vs llama.cpp `10.91 tok/s`, **+66%**)
- **MTP acceptance on live HTML/JS code:** **86.3%–96.7%** (`4,022/4,159 = 96.7%` on `W-0074` attempt 2).
- **Zero OOMs** in `journalctl -k`.

**Final Verdict:** Strata 32K HTTP serve mode (`serve-32k.json`) achieves **exact quality parity (`2/3` tasks, `23/24` automated Playwright checks)** with `llama.cpp-quark` on `Swift-Qwen4 + ngram-BF16` while running **1.75× faster end-to-end** (`34.4m` vs `60.3m`; **18.1 vs 10.9 tok/s** live decode, **84.0 vs 61.3 tok/s** live prefill). Caveats: requires ~13.5 GiB free RAM (desktop app + agy closed) and fits up to 32K context (keep `llama.cpp-quark` for >32K / 80K runs or when desktop RAM is tight). Two untested serve-config refinements (`"effort_position": "end"` to keep KV cache across think→code effort changes, and `"answer_room": false` to stop splitting `max_tokens=1024` think calls into 512+512) can shave further latency.
