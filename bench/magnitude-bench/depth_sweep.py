#!/usr/bin/env python3
"""Measure prefill & tg128 decode speed across increasing KV context depths."""
import json
import sys
import time
import urllib.request

URL = "http://127.0.0.1:10100/inference/v1/chat/completions"
# ~14 tokens per repeat (measured in pp.py: 150 repeats = 2,127 prompt tokens -> ~14.1 tok/repeat)
SENTENCE = "A small red boat drifts slowly past the old stone harbor wall. "


def run_depth(model: str, target_k: int, max_tokens: int = 128):
    # ~14.1 tokens per sentence; leave room for max_tokens + chat template
    n_rep = max(1, int((target_k * 1000 - 40) / 14.1))
    # Use deterministic varied sentences so n-gram / KV patterns are realistic while sharing prefix
    parts = [f"[{i:05d}] {SENTENCE}" for i in range(n_rep)]
    # Wait: "[00000] " adds ~4 tokens -> ~18.1 tok per line. Adjust n_rep accordingly:
    n_rep = max(1, int((target_k * 1000 - 40) / 18.1))
    prompt = "".join(f"[{i:05d}] {SENTENCE}" for i in range(n_rep)) + "\nWrite a detailed story about the harbor keeper."
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "reasoning_effort": "none",
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        URL,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    first = None
    last = None
    chunks = 0
    usage = None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            s = line.decode("utf-8", "replace").strip()
            if not s.startswith("data:") or s.endswith("[DONE]"):
                continue
            d = json.loads(s[5:])
            if d.get("usage"):
                usage = d["usage"]
            for c in d.get("choices", []):
                dl = c.get("delta", {})
                if dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning"):
                    now = time.time()
                    if first is None:
                        first = now
                    last = now
                    chunks += 1
    t1 = time.time()
    pt = (usage or {}).get("prompt_tokens", 0)
    ct = (usage or {}).get("completion_tokens", chunks)
    cached = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    ttft = (first - t0) if first else (t1 - t0)
    dec_tps = (ct - 1) / (last - first) if first and last and last > first and ct > 1 else 0.0
    uncached = max(0, pt - cached)
    pp_tps = uncached / ttft if ttft > 0 else 0.0
    print(
        f"depth={target_k}K prompt_tok={pt} cached={cached} uncached={uncached} "
        f"ttft={ttft:.2f}s pp={pp_tps:.1f}t/s gen={ct} tg={dec_tps:.2f}t/s total={t1-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    model = sys.argv[1]
    depths = [int(x) for x in sys.argv[2:]]
    for d in depths:
        try:
            run_depth(model, d, 128)
        except Exception as e:
            print(f"depth={d}K ERROR: {e}", flush=True)
            break
