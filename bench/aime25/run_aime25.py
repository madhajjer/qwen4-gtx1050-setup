#!/usr/bin/env python3
"""Resumable AIME25 (30 problems) evaluator for local llama-server (Qwen4 Max)."""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
import requests

DEFAULT_DATASET = Path("~/Github/evals/external-bench/aime25/aime25_dataset.json")
DEFAULT_OUT = Path("~/Github/evals/external-bench/aime25/results_qwen4_iq3xxs_max.jsonl")


def get_gpu_stats() -> tuple[int, int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        mem, temp = [int(x.strip()) for x in out.split(",")]
        return mem, temp
    except Exception:
        return -1, -1


def extract_last_boxed(text: str) -> str | None:
    """Extract the content of the last \\boxed{...} with balanced brace matching."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        idx = text.rfind("\\fbox{")
        if idx == -1:
            return None
        start = idx + len("\\fbox{")
    else:
        start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return None
    return text[start : i - 1].strip()


def normalize_aime_answer(raw: str | None) -> str | None:
    """Normalize an extracted AIME answer string to an integer string (0..999)."""
    if raw is None:
        return None
    s = raw.strip()
    # Strip common LaTeX wrappers
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", s)
    s = s.replace("\\,", "").replace(",", "").replace("$", "").replace(" ", "")
    s = re.sub(r"\^\{?\\circ\}?$", "", s)
    s = s.rstrip("°.")
    # Exact integer match
    if re.fullmatch(r"[+-]?\d+", s):
        return str(int(s))
    # Fallback: if expression like "070" or "answer=70" has a single trailing integer
    m = re.search(r"(\d+)\s*$", s)
    if m:
        return str(int(m.group(1)))
    return None


def count_repeated_windows(text: str, win: int = 120, step: int = 60) -> int:
    hits = 0
    seen = set()
    for i in range(0, max(0, len(text) - win), step):
        seg = text[i : i + win]
        if seg in seen:
            hits += 1
        else:
            seen.add(seg)
    return hits


def run_one(base_url: str, item: dict, max_tokens: int, temp: float, top_p: float, top_k: int, reasoning_effort: str | None = None, trace_file: Path | None = None) -> dict:
    prompt = f"{item['question']}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
    payload = {
        "model": "qwen4",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": top_p,
        "top_k": top_k,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort

    t0 = time.monotonic()
    reasoning_parts = []
    content_parts = []
    finish_reason = None
    usage = None
    timings = None
    chunk_count = 0
    bucket_start = None
    bucket_toks = 0
    in_content = False
    tf = trace_file.open("a", encoding="utf-8", buffering=1) if trace_file else None
    if tf:
        tf.write(f"\n\n==================== {item['id']} (effort={reasoning_effort or 'high'}, max_tokens={max_tokens}) ====================\n<think>\n")
        tf.flush()

    try:
        with requests.post(
            f"{base_url}/v1/chat/completions",
            json=payload,
            stream=True,
            timeout=(30, 300),
        ) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line or not raw_line.startswith("data:"):
                    continue
                data_str = raw_line[5:].strip()
                if data_str == "[DONE]":
                    break
                obj = json.loads(data_str)
                if obj.get("usage"):
                    usage = obj["usage"]
                if obj.get("timings"):
                    timings = obj["timings"]
                choices = obj.get("choices") or []
                if not choices:
                    continue
                ch = choices[0]
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                rc = delta.get("reasoning_content")
                ct = delta.get("content")
                if rc:
                    reasoning_parts.append(rc)
                    if tf:
                        tf.write(rc)
                        tf.flush()
                if ct:
                    content_parts.append(ct)
                    if tf:
                        if not in_content:
                            tf.write("\n</think>\n\n")
                            in_content = True
                        tf.write(ct)
                        tf.flush()
                if rc or ct:
                    now = time.monotonic()
                    if bucket_start is None:
                        bucket_start = now
                    chunk_count += 1
                    bucket_toks += 1
                    if bucket_toks >= 4096:
                        dt = now - bucket_start
                        btps = bucket_toks / dt if dt > 0 else 0.0
                        vram, temp = get_gpu_stats()
                        print(
                            f"   ... {item['id']} @ {chunk_count:5d} tok | bucket_tg={btps:5.2f} t/s | "
                            f"elapsed={fmt_dur(now - t0)} | VRAM={vram} MiB | {temp}C",
                            flush=True,
                        )
                        bucket_start = now
                        bucket_toks = 0
    finally:
        if tf:
            tf.write("\n")
            tf.close()

    wall_s = time.monotonic() - t0
    reasoning = "".join(reasoning_parts)
    content = "".join(content_parts)

    raw_boxed = extract_last_boxed(content)
    extracted_from = "content"
    if raw_boxed is None and not content.strip() and reasoning:
        raw_boxed = extract_last_boxed(reasoning)
        if raw_boxed is not None:
            extracted_from = "reasoning_fallback"

    pred = normalize_aime_answer(raw_boxed)
    gold = item["answer"]
    correct = (pred == gold) and (extracted_from == "content")
    correct_with_fallback = pred == gold

    vram_mib, gpu_temp = get_gpu_stats()
    comp_tokens = (usage or {}).get("completion_tokens") or (timings or {}).get("predicted_n") or 0
    tg_tps = (timings or {}).get("predicted_per_second") or (comp_tokens / wall_s if wall_s > 0 else 0.0)
    pp_tps = (timings or {}).get("prompt_per_second") or 0.0

    return {
        "id": item["id"],
        "part": item["part"],
        "num": item["num"],
        "reasoning_effort": reasoning_effort or "high",
        "gold": gold,
        "raw_boxed": raw_boxed,
        "pred": pred,
        "extracted_from": extracted_from,
        "correct": correct,
        "correct_with_fallback": correct_with_fallback,
        "finish_reason": finish_reason,
        "completion_tokens": comp_tokens,
        "prompt_tokens": (usage or {}).get("prompt_tokens", 0),
        "pp_tps": round(pp_tps, 2),
        "tg_tps": round(tg_tps, 2),
        "wall_s": round(wall_s, 1),
        "vram_mib": vram_mib,
        "gpu_temp_c": gpu_temp,
        "reasoning_chars": len(reasoning),
        "content_chars": len(content),
        "repeated_120char_windows": count_repeated_windows(reasoning),
        "content": content,
        "reasoning_tail": reasoning[-1200:],
    }


def fmt_dur(sec: float) -> str:
    sec = int(round(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m"
    return f"{m}m{s:02d}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8089")
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--max-tokens", type=int, default=24576)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--reasoning-effort", default=None, choices=["off", "low", "high", "xhigh"])
    ap.add_argument("--ids", default=None, help="Comma-separated subset of problem IDs to run")
    ap.add_argument("--trace-file", type=Path, default=None, help="Stream live thinking & output tokens to this file")
    ap.add_argument("--cooldown", type=int, default=10, help="Seconds to sleep between problems for GPU cooling")
    args = ap.parse_args()

    items = json.loads(args.dataset.read_text(encoding="utf-8"))
    if args.ids:
        wanted = set(x.strip() for x in args.ids.split(",") if x.strip())
        items = [it for it in items if it["id"] in wanted]
    done_by_id = {}
    if args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done_by_id[rec["id"]] = rec

    print(
        f"AIME25 Eval | total={len(items)} | already_done={len(done_by_id)} | "
        f"effort={args.reasoning_effort or 'high'} | max_tokens={args.max_tokens} | "
        f"temp={args.temp} top_p={args.top_p} top_k={args.top_k} | cooldown={args.cooldown}s",
        flush=True,
    )

    run_start = time.monotonic()
    ran_this_session = 0
    total_correct = sum(1 for r in done_by_id.values() if r["correct"])
    total_done = len(done_by_id)

    for idx, item in enumerate(items, 1):
        if item["id"] in done_by_id:
            r = done_by_id[item["id"]]
            status = "PASS" if r["correct"] else "FAIL"
            print(f"[{idx:02d}/{len(items)}] {item['id']} | CACHED {status} ({r['pred']} vs {r['gold']}) | tok={r['completion_tokens']}", flush=True)
            continue

        rec = run_one(args.base_url, item, args.max_tokens, args.temp, args.top_p, args.top_k, args.reasoning_effort, args.trace_file)
        with args.out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        done_by_id[item["id"]] = rec
        total_done += 1
        ran_this_session += 1
        if rec["correct"]:
            total_correct += 1

        elapsed_session = time.monotonic() - run_start
        remaining = len(items) - total_done
        eta_s = (elapsed_session / ran_this_session) * remaining if ran_this_session > 0 else 0
        status = "PASS" if rec["correct"] else ("TRUNC" if rec["finish_reason"] == "length" else "FAIL")
        print(
            f"[{idx:02d}/{len(items)}] {item['id']} | {status:5s} ({str(rec['pred']):>4s} vs {rec['gold']:>3s}) | "
            f"tok={rec['completion_tokens']:5d} | tg={rec['tg_tps']:5.2f} t/s | {fmt_dur(rec['wall_s']):>6s} | "
            f"{rec['gpu_temp_c']}C | rep={rec['repeated_120char_windows']} | "
            f"score={total_correct}/{total_done} ({100.0*total_correct/total_done:5.1f}%) | ETA={fmt_dur(eta_s)}",
            flush=True,
        )

        if remaining > 0 and args.cooldown > 0:
            time.sleep(args.cooldown)

    # Final summary
    recs = [done_by_id[it["id"]] for it in items if it["id"] in done_by_id]
    p1 = [r for r in recs if r["part"] == "I"]
    p2 = [r for r in recs if r["part"] == "II"]
    p1_pass = sum(1 for r in p1 if r["correct"])
    p2_pass = sum(1 for r in p2 if r["correct"])
    tot_pass = p1_pass + p2_pass
    tot_fb = sum(1 for r in recs if r["correct_with_fallback"])
    truncs = sum(1 for r in recs if r["finish_reason"] == "length")
    avg_tok = sum(r["completion_tokens"] for r in recs) / len(recs)
    avg_tg = sum(r["tg_tps"] for r in recs) / len(recs)
    tot_wall = sum(r["wall_s"] for r in recs)

    summary = {
        "total": len(recs),
        "pass": tot_pass,
        "pass_pct": round(100.0 * tot_pass / len(recs), 2),
        "pass_with_fallback": tot_fb,
        "part1": f"{p1_pass}/{len(p1)}",
        "part2": f"{p2_pass}/{len(p2)}",
        "truncations": truncs,
        "avg_completion_tokens": round(avg_tok, 1),
        "avg_tg_tps": round(avg_tg, 2),
        "total_generation_wall_s": round(tot_wall, 1),
    }
    sum_path = args.out.with_suffix(".summary.json")
    sum_path.write_text(json.dumps(summary, indent=2))
    print("\n=== AIME25 FINAL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
