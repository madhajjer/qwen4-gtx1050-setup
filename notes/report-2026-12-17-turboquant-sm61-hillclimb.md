# Report: TurboQuant KV Cache Hillclimb to Speed Parity on GTX 1050 (`sm_61`) (`17-12-2026`)

## Executive Summary

Starting from `~/llama.cpp-turboquant` (`TheTom/llama-cpp-turboquant` `feature/turboquant-kv-cache`), `Swift-Qwen4-35B-A3B` (`IQ3_XXS-Q4_1emb`) at 80K context (`-c 81920 -ctk q8_0 -ctv turbo3`) preserved full coding quality (1-turn `driftwood-loop` Stage 02 `make verify` PASS, 3/3 NIAH) but suffered a **2.26×–2.71× throughput regression** vs `llama.cpp` (`24.17 t/s` prefill, `4.78 t/s` decode vs `65.53 t/s` / `10.80 t/s` baseline).

Through root-cause diagnosis and two targeted hillclimb iterations on a clean upstream `b13405` worktree (`~/llama.cpp-tq-b13405`, branch `feature/turboquant-kv-b13405`), we eliminated the regression and **surpassed upstream `~/llama.cpp` `b13405` (`q8_0/q4_0`) on both decode speed and VRAM**:

- **`13K` decode (`tg256`):** `4.78 t/s` → **`10.72 t/s`** (**`2.24×` faster** than TheTom fork; **`+18.2%` faster** than upstream `b13405`'s `9.07 t/s`; zero slowdown from `0K` `10.79 t/s`).
- **`13K` / `12K` prefill (`pp`):** `24.17 t/s` → **`78.2–89.7 t/s`** (**`3.2×–3.7×` faster** than TheTom fork; matches/beats upstream `b13405`'s `77.7–86.2 t/s`).
- **5-turn coding loop (`10.2K → 15.6K` ctx, `9,940` generated tokens):** **`11.17 t/s` weighted average decode** (`10.52–11.44 t/s`, peaking `12.04 t/s`), beating `llama.cpp-quark` baseline (`10.72 t/s`).
- **Peak VRAM (`-c 81920`, `--moe-cache-mib 768`):** **`3,873 MiB / 4,096 MiB`** (**`-68 MiB` saved** vs upstream `b13405`'s `3,941 MiB`).
- **Model load time:** `185.7 s` → **`57 s`** (**`3.26×` faster**).
- **Quality:** **3/3 PASS** on 12K 3-depth NIAH (`10%`, `50%`, `90%`) at `10.15–11.09 t/s` decode.

---

## Hardware & Test Setup

- **GPU:** NVIDIA GTX 1050 4 GiB (`sm_61`, Pascal, no Tensor Cores), CUDA `12.4.131`, driver `580.196.07`, `g++-12`, Ubuntu 26.04.1.
- **Model:** `/data/models/swift-qwen4-iq3xxs-q41emb/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Q4_1emb-00001-of-00002.gguf` (40-layer Qwen4-35B-A3B with QSA sparse attention, `top_k = 2,051`, `per_layer_token_embd=CPU`).
- **Benchmarks:**
  1. **Fast Speed + NIAH Suite (`workdir/turboquant-driftwood/bench_speed_niah.py`):** `0K-cold` (`tg128`), `0K-warm` (`tg128`), `13K+256` (`13,159` prompt tok + `256` decode), and 3-depth `12K` NIAH (`10%`, `50%`, `90%`, `12,046` tok).
  2. **End-to-End Coding Loop (`driftwood-loop` Stage 02):** `pi-harness` (`driftwood.mjs`, `GET /units/available`, `make verify`, `rb=1024`, `temp=0.4`, `10.2K → 15.6K` ctx).

---

## Root-Cause Diagnosis

### Myth Disproved: "Un-repacked CPU MoE misses"
The initial hypothesis blamed `explicit MoE cache mode disables weight repacking` (`common/arg.cpp:851`). Source inspection of `ggml/src/ggml-cpu/repack.cpp:4573–4688` disproved this for `Swift-Qwen4-IQ3_XXS`:
- `CPU_REPACK` only supports `Q4_0`, `Q4_K`, `Q2_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, and `MXFP4`. **`IQ3_XXS` is never repacked.**
- Both `~/llama.cpp-turboquant` and upstream `~/llama.cpp` (`src/llama-moe-cache.cpp:381–407`) intentionally skip `CPU_REPACK` for cached MoE tensors because repacking mutates tensor layout in-place so the GPU cache cannot DMA standard GGML blocks back.

### Actual Bottlenecks Identified
1. **MoE cache architecture gap (TheTom fork vs upstream `b13405`):**
   - `~/llama.cpp-turboquant` uses an older CPU-fallback `ggml/src/ggml-cuda/moe-cache.cu` with **`moe_cache_batch_max = 8`**. During `-b 512` prefill, the GPU MoE cache is bypassed completely (100% CPU MoE → `24.17 t/s`). During decode, cache misses fall back to CPU and only enqueue an async GPU fill after `admit_after = 2` hits.
   - Upstream `~/llama.cpp` (`b13405`) uses `src/llama-moe-cache.cpp` with `--moe-cache-cpu-share 0.0`, which streams every missed expert over PCIe into the GPU LRU slab and executes all MoE matmuls on GPU for both prefill and decode (`79+ t/s` pp, `10.5 t/s` decode).
2. **`sm_61` locked out of fused sparse QSA `use_kv_rows`:**
   - In upstream `ggml/src/ggml-cuda/fattn.cu:949–952`, the `if (kv_rows)` path checked `turing_mma_available(cc)` *before* checking whether `BEST_FATTN_KERNEL_VEC` (`fattn-vec.cuh`) could handle `kv_rows`. Because GTX 1050 (`sm_61`) lacks Turing MMA, `llm_fused_op_flash_attn_kv_rows_probe` failed and Qwen4 fell back to **dense 13K–80K FlashAttention** instead of reading only the `2,051` `top_k` rows.
3. **Pascal `__constant__` memory serialization in TurboQuant V dequant:**
   - `dequantize_V_turbo{2,3,4}_0` indexed `TURBO_CENTROIDS_*BIT[idx]` in `__constant__` memory with divergent per-thread indices. On Pascal `sm_61`, divergent `__constant__` accesses serialize across the warp (up to 8×–16×), adding ~`+68.8 ms/tok` at 13K context.

---

## Hillclimb Progression

| Stage | Binary / Config | Load | Peak VRAM (`80K`) | `0K-warm` tg | `13K` pp | `13K` tg | `12K` NIAH | Key Change |
|---|---|---:|---:|---:|---:|---:|---|---|
| **Baseline 0** | `llama.cpp-turboquant` (`q8_0/turbo3`, pre-hotfix) | `~180 s` | `3,619 MiB` | — | `38.36 t/s` (`78K`) | `1.28 t/s` (`78K`) | 3/3 (`78K`) | MoE cache skipped `sm_61` + dense QSA |
| **Baseline 1** | `llama.cpp-turboquant` (`q8_0/turbo3`, `MIN_CC=610` + `get_rows` QSA) | `185.7 s` | `3,637 MiB` | `7.68 t/s` | `24.17 t/s` (`10K`) | `4.78 t/s` (`10K`) | 3/3 (`14K`) | Stage 02 1-turn PASS (`944.4 s`), bottlenecked by `moe-cache.cu` |
| **Upstream Ref** | `~/llama.cpp` `b13405` (`q8_0/q4_0`, `--moe-cache-mib 768 --moe-cache-cpu-share 0.0`) | `45 s` | `3,941 MiB` | `10.52 t/s` | `79.33 t/s` | `9.07 t/s` | 3/3 (`2.9–8.0 t/s` tg) | Target parity reference |
| **Iter 1** | `~/llama.cpp-tq-b13405` v1 (`q8_0/turbo3`, port onto `b13405`) | `49 s` | `3,873 MiB` | **`11.08 t/s`** | **`80.49 t/s`** | `5.73 t/s` | 3/3 (`6.4–7.1 t/s` tg) | Upstream GPU-streaming MoE cache + native `fattn-vec` TurboQuant |
| **Iter 2 (Final)** | `~/llama.cpp-tq-b13405` v2 (`q8_0/turbo3`, + `sm_61` `kv_rows` + `__shfl_sync` LUTs) | `57 s` | **`3,873 MiB`** | **`10.79 t/s`** | **`78.2–89.7 t/s`** | **`10.72 t/s`** | **3/3 (`10.15–11.09 t/s` tg)** | **+18.2% faster decode & -68 MiB VRAM vs upstream `b13405`** |

### 5-Turn `driftwood-loop` Stage 02 Throughput (`10.2K → 15.6K` Context)

| Turn | Prompt (`cached`) | `tq-b13405 v2` (`q8_0/turbo3`) | `llama.cpp-quark` baseline (`q8_0/q4_0`) | Old `llama.cpp-turboquant` (`q8_0/turbo3`) |
|---|---|---|---|---|
| **Turn 1** | `10,235` (`0`) | `58.34 t/s` pp / **`11.42 t/s`** dec (`3,142` tok) | `65.53 t/s` pp / `10.80 t/s` dec (`3,128` tok) | `24.17 t/s` pp / `4.78 t/s` dec (`2,401` tok) |
| **Turn 2** | `12,462` (`10,231`) | `72.28 t/s` pp / **`10.52 t/s`** dec (`718` tok) | `73.33 t/s` pp / `10.44 t/s` dec (`482` tok) | — |
| **Turn 3** | `13,674` (`12,458`) | `70.28 t/s` pp / **`11.31 t/s`** dec (`1,549` tok) | `45.21 t/s` pp / `10.01 t/s` dec (`142` tok) | — |
| **Turn 4** | `14,703` (`13,670`) | `59.92 t/s` pp / **`11.44 t/s`** dec (`1,382` tok) | `51.43 t/s` pp / `10.86 t/s` dec (`671` tok) | — |
| **Turn 5** | `15,565` (`14,699`) | `64.28 t/s` pp / **`10.88 t/s`** dec (`3,149` tok) | `40.12 t/s` pp / `10.50 t/s` dec (`670` tok) | — |
| **Weighted Avg Decode** | `9,940` total gen tok | **`11.17 t/s`** | `10.72 t/s` (`5,093` gen tok) | `4.78 t/s` |

*(Bonus harness finding: Node `undici` hit `UND_ERR_SOCKET: other side closed` on Turn 3 when `make verify` ran >5 s and `cpp-httplib` closed the idle keep-alive socket; adding `"Connection": "close"` in `driftwood.mjs` fixed it cleanly.)*

---

## Code Footprint (`~/llama.cpp-tq-b13405`, `+452/-12` lines across 25 modified files + 15 new files)

- **Core GGML & CPU (`+255/-2`):**
  - `ggml/include/ggml.h`, `ggml/src/ggml-common.h`, `ggml/src/ggml.c`, `ggml/src/ggml-quants.{h,c}`, `ggml/src/CMakeLists.txt`, `ggml/src/ggml-backend-meta.cpp` — added `GGML_TYPE_TURBO{2,3,4}_0` (ids 44–46, zero collision with `F8_E4M3=43` / `PTQ1_0=143`), `GGML_OP_TURBO_WHT`, and `ggml_turbo_wht()`.
  - `ggml/src/ggml-turbo-quant.c` (new, 770 lines) — CPU reference quantize/dequantize for `turbo2`/`turbo3`/`turbo4`.
  - `ggml/src/ggml-cpu/{ggml-cpu.c,ops.h,ops.cpp}` — CPU traits and `ggml_compute_forward_turbo_wht`.
- **CUDA Kernels & `sm_61` Patches (`+160/-8`):**
  - `ggml/src/ggml-cuda/{turbo-quant.cuh,turbo-wht.{cuh,cu},turbo-innerq.{cuh,cu},set-rows-turbo.cuh,fattn-turbo.cuh}` (new) — WHT op, fused `set_rows` WHT+quantize, and warp-shuffle (`__shfl_sync`) KQ/V dequantizers.
  - `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-*.cu` (7 new files) — compiled `fattn-vec` kernels for `q8_0-turbo{2,3,4}_0`, `turbo{2,3,4}_0-turbo{2,3,4}_0`, and `f16-turbo3_0`.
  - `ggml/src/ggml-cuda/{dequantize.cuh,convert.cu,getrows.cu,set-rows.cu,ggml-cuda.cu,fattn-vec-quant.cuh,fattn-vec.cuh,fattn.cu,CMakeLists.txt}` — wired TurboQuant ops + unlocked `BEST_FATTN_KERNEL_VEC` for `kv_rows` on pre-Turing (`sm_61`) GPUs.
  - `ggml/src/ggml-cuda/{mmvq.cu,mmvf.cu}` — carried over Pascal `sm_61` DP4A / F32 patches from `~/llama.cpp`.
- **llama.cpp Graph & CLI (`+37/-2`):**
  - `common/arg.cpp` — registered `turbo2`/`turbo3`/`turbo4` in `kv_cache_types[]`.
  - `src/llama-kv-cache.cpp` — set WHT group size in `op_params` on `cpy_k`/`cpy_v` `ggml_set_rows`.
  - `src/llama-graph.cpp` — applied forward `ggml_turbo_wht` to `q` (when `k_is_turbo`) and inverse `ggml_turbo_wht` to attention output `cur` (when `v_is_turbo`) inside `build_attn_mha` (automatically covers all architectures including `qwen4exp.cpp`).
  - `src/models/qwen4exp.cpp` — `sel_group` returns `1` for single-token decode (`fattn-vec` `kv_rows`) and `0` for multi-token prefill (`fattn-tile`).

---

## Build & Launch Recipe

### Build (`~/llama.cpp-tq-b13405`, Ubuntu 26.04, CUDA 12.4, GTX 1050 `sm_61`)
```bash
cmake -S /home/hajir/llama.cpp-tq-b13405 -B /home/hajir/llama.cpp-tq-b13405/build \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 \
  -DCMAKE_CUDA_FLAGS="-D_AVX512BF16INTRIN_H_INCLUDED -D_AVX512BF16VLINTRIN_H_INCLUDED -D_AMXTILEINTRIN_H_INCLUDED" \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF && \
cmake --build /home/hajir/llama.cpp-tq-b13405/build --target llama-server -j6
```

### Launch (`Swift-Qwen4-35B-A3B`, 80K `q8_0/turbo3`, wrapped in `gpu-queue.sh`)
```bash
./gpu-queue.sh run agy hermes-qwen-tq-b13405 -- \
  env LLAMA_MOE_CACHE_DIRECT_IO=0 GGML_CUDA_DISABLE_FUSION=0 \
  /home/hajir/llama.cpp-tq-b13405/build/bin/llama-server \
  -m /data/models/swift-qwen4-iq3xxs-q41emb/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Q4_1emb-00001-of-00002.gguf \
  -ngl 99 --cpu-moe --moe-cache-mib 768 --moe-cache-cpu-share 0.0 \
  --load-mode auto --lazy-mode on -ot "per_layer_token_embd=CPU" \
  --fit off -c 81920 -np 1 -fa on -ctk q8_0 -ctv turbo3 \
  -b 512 -ub 256 -t 6 --jinja --reasoning-budget 1024 --no-reasoning-preserve --cache-ram 0 \
  --temp 0.4 --top-p 0.95 --top-k 20 --host 127.0.0.1 --port 8089
```

---

## Artifacts
- Benchmark harness & runner: `workdir/turboquant-driftwood/bench_speed_niah.py`, `workdir/turboquant-driftwood/run_bench.sh`
- Server logs: `workdir/turboquant-driftwood/srv-b13405-q8q4.log`, `workdir/turboquant-driftwood/srv-tq-b13405-q8t3.log`, `workdir/turboquant-driftwood/srv-tq-b13405-q8t3-v2.log`
- Stage 02 runner & logs: `workdir/turboquant-driftwood/run_pi_tq_b13405.sh`, `hermes-qwen/driftwood-ab/llama-server-tq-b13405.log`, `hermes-qwen/driftwood-ab/pi-tq-b13405-run.json`
- Active handoff: `notes/handoff-2026-12-17-hermes-qwen-long.md`
- Machine memory: `~/claude-brain/machines/ubuntu/turboquant-sm61.md`
