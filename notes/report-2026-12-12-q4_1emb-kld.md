# Q4_1emb re-quant: KL divergence vs stock IQ3_XXS (12-12-2026)

Question: does re-quantizing only `token_embd.weight` BF16 -> Q4_1 cost quality? Earlier docs said "no measurable
quality loss" without a measurement. This is the measurement.

Reference: the **stock** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` shard 1 (BF16 `token_embd`). No BF16 Qwen4 fits on this
box, so loss vs BF16 is not measured here.

Method: `llama-perplexity` with `--kl-divergence-base` (stock) then `--kl-divergence` (each quant), `-c 512 --chunks 12`
(6,144 tokens per corpus), `LLAMA_MOE_CACHE_DIRECT_IO=0 -ngl 99 --cpu-moe -ot per_layer_token_embd=CPU -fa on -t 6`,
llama.cpp at `f6c2b72`, GTX 1050 4 GiB. Corpora: wikitext-2 raw test; a Go standard-library sample
(net/http server.go, encoding/json decode.go, strings, sort, bufio). Shard 2 (n-gram table) linked next to each shard 1.

| vs stock IQ3_XXS | wiki KLD | wiki 99% KLD | wiki same top-1 | wiki PPL ratio | Go KLD | Go 99% KLD | Go same top-1 | Go PPL ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stock vs itself (noise floor) | 0.000 | 0.00004 | 100.0% | 1.002 | | | | |
| **IQ3_XXS-Q4_1emb** | **0.026 ± 0.001** | 0.27 | 93.3% | 0.996 | **0.036 ± 0.002** | 0.45 | 94.4% | 0.995 |
| IQ2_S-Q4emb | 0.229 ± 0.010 | 2.45 | 82.1% | 1.030 | 0.382 ± 0.016 | 4.48 | 84.0% | 1.062 |

Stock IQ3_XXS PPL: wiki 8.19, Go 2.78.

- Q4_1emb leaves perplexity unchanged but is not bit-identical in behavior: the top token differs on 6-7% of
  positions (KLD 0.026-0.036). That is ~9-11x less drift than IQ2_S, for ~700 MB less RAM.
- IQ2_S drifts most on Go code (KLD 0.38, 99% KLD 4.5).
- Run time: ~2.7 min per base run, 1.3-2.2 min per quant run.
