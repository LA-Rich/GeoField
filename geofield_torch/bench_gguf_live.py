"""
Native C++/CUDA `llama-server` Head-to-Head Benchmark Harness for GeoField-Qwen4-35B-A3B-v8-GGUF
vs Stock `ggml-org/Qwen4-35B-A3B-GGUF` (on RTX 4090 24 GB / RTX 5090 32 GB / H100).

Evaluates via `llama-server`'s OpenAI-compatible HTTP API (`http://127.0.0.1:PORT/v1/chat/completions`)
using parallel slots (`--parallel 4`) + single-stream speed measurement (`timings.predicted_per_second`):
  1. Single-Stream Native C++/CUDA Decode Speed (`tok/s`, with & without MTP speculative decoding)
  2. Live Multimodal Vision + Text (`3/3`: OCR invoice math, shape count, bar chart via `--mmproj`)
  3. Official `GSM8K(100)` (0-shot)
  4. Official `LiveCodeBench-v6(80)` (accuracy AND wall-clock time-to-solution!)
  5. Official `HumanEval(164)` (accuracy AND wall-clock time-to-solution!)
  6. `HardAlgo(24)` (unseen hard Python algorithms)
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from geofield_distill.v6_benchmarks import build_hard_algo_eval_suite, verify_python_task
from geofield_torch.qwen4_v7_ruler_rlvr import load_humaneval_tasks, verify_humaneval_solution
from geofield_torch.qwen4_v8_frontier_rlvr import build_lcb_prompt_messages, load_lcb_jsonl, verify_lcb_problem


def post_chat(
    base_url: str,
    messages: List[Dict[str, Any]],
    max_tokens: int = 512,
    temperature: float = 0.0,
    timeout: int = 300,
) -> Tuple[str, Dict[str, Any]]:
    payload = {
        "model": "qwen4",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    timings = data.get("timings", {})
    usage = data.get("usage", {})
    return content, {
        "wall_s": round(dt, 3),
        "pred_tok": timings.get("predicted_n", usage.get("completion_tokens", 0)),
        "pred_tok_s": round(timings.get("predicted_per_second", 0.0), 2),
        "prompt_tok_s": round(timings.get("prompt_per_second", 0.0), 2),
    }


def _extract_gsm8k_num(text: str) -> str:
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"####\s*([\-+]?[0-9,]+(?:\.[0-9]+)?)", clean)
    if m:
        return m.group(1).replace(",", "").strip()
    m = re.search(r"\\boxed\{([^\}]+)\}", clean)
    if m:
        nums = re.findall(r"[\-+]?[0-9,]+(?:\.[0-9]+)?", m.group(1))
        if nums:
            return nums[-1].replace(",", "").strip()
    nums = re.findall(r"[\-+]?[0-9,]+(?:\.[0-9]+)?", clean)
    return nums[-1].replace(",", "").strip() if nums else ""


def bench_single_stream_speed(base_url: str, n_runs: int = 3) -> Dict[str, Any]:
    prompt = "Explain the architecture of a Mixture-of-Experts Transformer with GatedDeltaNet linear attention in thorough technical detail."
    # Warmup
    post_chat(base_url, [{"role": "user", "content": "Say hello."}], max_tokens=16)
    tpss, pp_tpss, toks = [], [], []
    for _ in range(n_runs):
        _, st = post_chat(base_url, [{"role": "user", "content": prompt}], max_tokens=256)
        tpss.append(st["pred_tok_s"])
        pp_tpss.append(st["prompt_tok_s"])
        toks.append(st["pred_tok"])
    res = {
        "mean_decode_tok_s": round(sum(tpss) / len(tpss), 2),
        "peak_decode_tok_s": round(max(tpss), 2),
        "mean_prefill_tok_s": round(sum(pp_tpss) / len(pp_tpss), 1),
        "runs": tpss,
    }
    print(f"  [Single-Stream Native C++/CUDA Speed] mean={res['mean_decode_tok_s']} tok/s | peak={res['peak_decode_tok_s']} tok/s | prefill={res['mean_prefill_tok_s']} tok/s", flush=True)
    return res


def bench_vision_3(base_url: str, vision_dir: str) -> Dict[str, Any]:
    tests = [
        ("ocr_invoice", "ocr_invoice.png", "Read this invoice image carefully. Compute the total cost (GPU Compute + Storage Fee) in dollars, and state the exact Code shown at the bottom.", ["61", "GEO-7741"]),
        ("shapes_count", "shapes_count.png", "Count how many red circles and how many blue squares appear in this image. Give exact numbers for both.", ["4", "3"]),
        ("bar_chart", "bar_chart.png", "Look at the bar chart titled QUARTERLY UNITS SOLD. Which quarter had the highest units sold, and what is its exact numeric value?", ["Q2", "80"]),
    ]
    passed = 0
    details = []
    for tid, fn, prompt, checks in tests:
        with open(os.path.join(vision_dir, fn), "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        reply, st = post_chat(base_url, msgs, max_tokens=160)
        ok = all(c.upper() in reply.upper() for c in checks)
        passed += int(ok)
        print(f"  [Vision/{tid}] {'PASS' if ok else 'FAIL'} ({st['pred_tok_s']} tok/s) | {reply[:130]!r}", flush=True)
        details.append({"id": tid, "pass": ok, "tok_s": st["pred_tok_s"], "reply": reply[:220]})
    return {"passed": passed, "total": len(tests), "pct": round(100.0 * passed / len(tests), 1), "details": details}


def bench_gsm8k(base_url: str, path: str, workers: int = 4) -> Dict[str, Any]:
    rows = [json.loads(ln) for ln in open(path) if ln.strip()]
    sys_msg = "You are an accurate math problem solver. Solve step by step and end your final line with `#### <final_number>`."
    t0 = time.time()

    def _one(r):
        out, st = post_chat(base_url, [{"role": "system", "content": sys_msg}, {"role": "user", "content": r["question"]}], max_tokens=384)
        exp = _extract_gsm8k_num(r["answer"])
        got = _extract_gsm8k_num(out)
        try:
            ok = abs(float(got) - float(exp)) < 1e-4
        except Exception:
            ok = (got == exp and bool(exp))
        return int(ok), st["pred_tok"]

    with ThreadPoolExecutor(max_workers=workers) as ex:
        res_list = list(ex.map(_one, rows))
    passed = sum(x[0] for x in res_list)
    tot_toks = sum(x[1] for x in res_list)
    dt = round(time.time() - t0, 1)
    pct = round(100.0 * passed / len(rows), 1)
    print(f"  [GSM8K-100] {passed}/{len(rows)} ({pct:.1f}%) in {dt}s | avg_tok={tot_toks/len(rows):.1f}", flush=True)
    return {"passed": passed, "total": len(rows), "pct": pct, "wall_s": dt, "avg_tokens": round(tot_toks / len(rows), 1)}


def bench_lcb_v6(base_url: str, path: str, limit: int = 80, workers: int = 4) -> Dict[str, Any]:
    all_rows = load_lcb_jsonl(path, path)
    rows = (
        [r for r in all_rows if r["difficulty"] == "easy"]
        + [r for r in all_rows if r["difficulty"] == "medium"][:25]
        + [r for r in all_rows if r["difficulty"] == "hard"][:12]
    )[:limit]
    t0 = time.time()

    def _one(r):
        out, st = post_chat(base_url, build_lcb_prompt_messages(r), max_tokens=768)
        sc, reason = verify_lcb_problem(r, out)
        return r["difficulty"], int(sc > 0.5), st["pred_tok"], reason

    with ThreadPoolExecutor(max_workers=workers) as ex:
        res_list = list(ex.map(_one, rows))

    passed = sum(x[1] for x in res_list)
    tot_toks = sum(x[2] for x in res_list)
    by_diff: Dict[str, List[int]] = {}
    for d, ok, _, _ in res_list:
        by_diff.setdefault(d, []).append(ok)
    diff_str = {d: f"{sum(v)}/{len(v)} ({100.0*sum(v)/len(v):.1f}%)" for d, v in sorted(by_diff.items())}
    dt = round(time.time() - t0, 1)
    pct = round(100.0 * passed / len(rows), 2)
    print(f"  [LiveCodeBench-v6({len(rows)})] {passed}/{len(rows)} ({pct:.2f}%) in {dt}s | avg_tok={tot_toks/len(rows):.1f} | {diff_str}", flush=True)
    return {"passed": passed, "total": len(rows), "pct": pct, "wall_s": dt, "avg_tokens": round(tot_toks / len(rows), 1), "by_diff": diff_str}


def bench_humaneval(base_url: str, path: str, workers: int = 4) -> Dict[str, Any]:
    rows = load_humaneval_tasks(path)
    sys_msg = "You are an expert Python programmer. Complete the given Python function cleanly and accurately so it passes all edge cases. Output ONLY the completed Python code inside a single ```python ... ``` block."
    t0 = time.time()

    def _one(r):
        msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": f"Complete the following Python function:\n\n```python\n{r['prompt']}```"}]
        out, st = post_chat(base_url, msgs, max_tokens=512)
        sc, _ = verify_humaneval_solution(r, out)
        return int(sc > 0.5), st["pred_tok"]

    with ThreadPoolExecutor(max_workers=workers) as ex:
        res_list = list(ex.map(_one, rows))
    passed = sum(x[0] for x in res_list)
    tot_toks = sum(x[1] for x in res_list)
    dt = round(time.time() - t0, 1)
    pct = round(100.0 * passed / len(rows), 2)
    print(f"  [HumanEval(164)] {passed}/{len(rows)} ({pct:.2f}%) in {dt}s | avg_tok={tot_toks/len(rows):.1f}", flush=True)
    return {"passed": passed, "total": len(rows), "pct": pct, "wall_s": dt, "avg_tokens": round(tot_toks / len(rows), 1)}


def bench_hard_algo(base_url: str, workers: int = 4) -> Dict[str, Any]:
    tasks = build_hard_algo_eval_suite()
    sys_msg = "You are an expert Python algorithm engineer. Output clean, bug-free Python code handling all edge cases."
    t0 = time.time()

    def _one(t):
        out, st = post_chat(base_url, [{"role": "system", "content": sys_msg}, {"role": "user", "content": t.prompt}], max_tokens=512)
        sc, _ = verify_python_task(t, out)
        return int(sc > 0.5), st["pred_tok"]

    with ThreadPoolExecutor(max_workers=workers) as ex:
        res_list = list(ex.map(_one, tasks))
    passed = sum(x[0] for x in res_list)
    tot_toks = sum(x[1] for x in res_list)
    dt = round(time.time() - t0, 1)
    pct = round(100.0 * passed / len(tasks), 2)
    print(f"  [HardAlgo(24)] {passed}/{len(tasks)} ({pct:.2f}%) in {dt}s | avg_tok={tot_toks/len(tasks):.1f}", flush=True)
    return {"passed": passed, "total": len(tasks), "pct": pct, "wall_s": dt, "avg_tokens": round(tot_toks / len(tasks), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--tag", default="geofield_v8_q4km")
    ap.add_argument("--data-dir", default="/workspace/data")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-vision", action="store_true")
    ap.add_argument("--speed-only", action="store_true")
    args = ap.parse_args()

    print(f"\n=== Native C++/CUDA llama-server Benchmark: {args.tag} ({args.url}) ===", flush=True)
    res: Dict[str, Any] = {"tag": args.tag}
    res["speed"] = bench_single_stream_speed(args.url, n_runs=3)
    if not args.speed_only:
        if not args.skip_vision:
            res["vision_3"] = bench_vision_3(args.url, os.path.join(args.data_dir, "vision_tests"))
        res["gsm8k_100"] = bench_gsm8k(args.url, os.path.join(args.data_dir, "gsm8k_test100.jsonl"), workers=args.workers)
        res["hard_algo_24"] = bench_hard_algo(args.url, workers=args.workers)
        res["livecodebench_v6_80"] = bench_lcb_v6(args.url, os.path.join(args.data_dir, "lcb_v6_test.jsonl"), limit=80, workers=args.workers)
        res["humaneval_164"] = bench_humaneval(args.url, os.path.join(args.data_dir, "humaneval_test.jsonl"), workers=args.workers)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved report to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
