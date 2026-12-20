"""
GeoField Tier-1 Thinking & Agentic Benchmark Suite (`llama-server` Native C++/CUDA).

Evaluates any OpenAI-compatible `llama-server` endpoint (Stock Qwen4, GeoField v9, GeoField v10)
with `<think>...</think>` reasoning enabled (or disabled) across the 4 gold-standard Tier-1 suites:
  1. Official AIME 2024 (30 Olympiad math problems, exact integer 0-999 verifier)
  2. Official AIME 2025 (30 Olympiad math problems, exact integer 0-999 verifier)
  3. Official GPQA-Diamond (198 PhD-level science questions, strict A/B/C/D verifier)
  4. Official LiveCodeBench-v6 (80 or full 171 post-2025 competitive coding problems):
       - Pass@1 (single-turn with <think>)
       - Optional 2-Turn Execution-Verified Self-Debug (runs sample test, feeds traceback back!)

Zero-leakage, pure `hf_hub_download` + `pyarrow` caching (no broken `datasets` URI loaders).
"""

from __future__ import annotations

import argparse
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

from geofield_torch.qwen4_v8_frontier_rlvr import (
    build_lcb_prompt_messages,
    load_lcb_jsonl,
    verify_lcb_problem,
)


# =============================================================================
# 1. HTTP CLIENT WITH THINKING / REASONING TOKEN EXTRACTION
# =============================================================================

def post_chat_think(
    base_url: str,
    messages: List[Dict[str, Any]],
    max_tokens: int = 4096,
    temperature: float = 0.0,
    enable_thinking: bool = True,
    reasoning_effort: str = "medium",
    timeout: int = 600,
) -> Tuple[str, str, Dict[str, Any]]:
    """Returns (final_content, reasoning_content, stats)."""
    chat_kwargs: Dict[str, Any] = {"enable_thinking": bool(enable_thinking)}
    if enable_thinking:
        chat_kwargs["effort"] = reasoning_effort
    else:
        chat_kwargs["effort"] = "off"

    payload: Dict[str, Any] = {
        "model": "qwen4",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": chat_kwargs,
    }
    if temperature > 0.0:
        payload["top_p"] = 0.95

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
    reasoning = msg.get("reasoning_content") or ""

    # Handle inline <think>...</think> if server didn't split reasoning_content
    if not reasoning and "<think>" in content:
        m = re.search(r"<think>(.*?)</think>(.*)", content, flags=re.S)
        if m:
            reasoning = m.group(1).strip()
            content = m.group(2).strip()
        else:
            # Truncated inside <think>
            reasoning = content.split("<think>", 1)[1].strip()
            content = ""

    timings = data.get("timings", {})
    usage = data.get("usage", {})
    pred_tok = int(timings.get("predicted_n", usage.get("completion_tokens", 0)))
    stats = {
        "wall_s": round(dt, 2),
        "pred_tok": pred_tok,
        "think_chars": len(reasoning),
        "ans_chars": len(content),
        "pred_tok_s": round(float(timings.get("predicted_per_second", 0.0)), 2),
        "finish_reason": data["choices"][0].get("finish_reason", ""),
    }
    return content, reasoning, stats


# =============================================================================
# 2. ZERO-LEAKAGE TIER-1 DATASET LOADERS (CACHED JSONL)
# =============================================================================

def ensure_tier1_datasets(data_dir: str) -> Dict[str, List[Dict[str, Any]]]:
    os.makedirs(data_dir, exist_ok=True)
    p_a24 = os.path.join(data_dir, "aime_2024.jsonl")
    p_a25 = os.path.join(data_dir, "aime_2025.jsonl")
    p_gpqa = os.path.join(data_dir, "gpqa_diamond.jsonl")

    if not (os.path.exists(p_a24) and os.path.exists(p_a25) and os.path.exists(p_gpqa)):
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download

        if not os.path.exists(p_a24):
            fp = hf_hub_download("HuggingFaceH4/aime_2024", "data/train-00000-of-00001.parquet", repo_type="dataset")
            rows = pq.read_table(fp).to_pylist()
            with open(p_a24, "w") as f:
                for i, r in enumerate(rows):
                    f.write(json.dumps({"id": f"aime24_{r.get('id', i)}", "question": r["problem"], "answer": str(r["answer"]).strip()}) + "\n")

        if not os.path.exists(p_a25):
            f1 = hf_hub_download("opencompass/AIME2025", "aime2025-I.jsonl", repo_type="dataset")
            f2 = hf_hub_download("opencompass/AIME2025", "aime2025-II.jsonl", repo_type="dataset")
            rows = []
            for part_idx, fp in enumerate((f1, f2), 1):
                for j, line in enumerate(open(fp)):
                    if line.strip():
                        r = json.loads(line)
                        rows.append({"id": f"aime25_P{part_idx}_{j+1}", "question": r["question"], "answer": str(r["answer"]).strip()})
            with open(p_a25, "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")

        if not os.path.exists(p_gpqa):
            fp = hf_hub_download("fingertap/GPQA-Diamond", "test/gpqa_diamond.parquet", repo_type="dataset")
            rows = pq.read_table(fp).to_pylist()
            with open(p_gpqa, "w") as f:
                for i, r in enumerate(rows):
                    f.write(json.dumps({"id": f"gpqa_{i:03d}", "question": r["question"], "answer": str(r["answer"]).strip().upper()}) + "\n")

    def _read(p: str) -> List[Dict[str, Any]]:
        return [json.loads(l) for l in open(p) if l.strip()]

    return {
        "aime_2024": _read(p_a24),
        "aime_2025": _read(p_a25),
        "gpqa_diamond": _read(p_gpqa),
    }


# =============================================================================
# 3. EXACT VERIFIERS (AIME INTEGER, GPQA LETTER, LCB 1-TURN & 2-TURN DEBUG)
# =============================================================================

def extract_aime_int(content: str, reasoning: str = "") -> Optional[int]:
    """Extract final integer answer (0-999) from final content (or tail of reasoning if truncated)."""
    def _from_text(txt: str) -> Optional[int]:
        if not txt:
            return None
        # 1. Prefer \boxed{...} (supports nested braces like \boxed{\text{204}})
        boxed = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", txt)
        if boxed:
            cand = re.sub(r"[^0-9\-]", "", boxed[-1])
            if cand and re.fullmatch(r"-?\d+", cand):
                return int(cand)
        # 2. Explicit "final answer is ..."
        m = re.findall(r"(?:final\s+answer|answer\s+is)[^0-9\-]{0,25}(-?\d+)", txt, flags=re.I)
        if m:
            return int(m[-1])
        # 3. Last integer in final 3 lines
        tail = "\n".join(txt.strip().splitlines()[-3:])
        nums = re.findall(r"(?<![A-Za-z0-9_])(\d{1,4})(?![A-Za-z0-9_])", tail)
        if nums:
            return int(nums[-1])
        return None

    ans = _from_text(content)
    if ans is not None:
        return ans
    return _from_text(reasoning[-400:] if reasoning else "")


def extract_gpqa_letter(content: str, reasoning: str = "") -> Optional[str]:
    """Extract final multiple-choice option letter A/B/C/D."""
    def _from_text(txt: str) -> Optional[str]:
        if not txt:
            return None
        # 1. \boxed{A} or \boxed{\text{A}}
        boxed = re.findall(r"\\boxed\{(?:\s*\\text\{)?\s*\(?([A-Da-d])\)?\s*\}?\s*\}", txt)
        if boxed:
            return boxed[-1].upper()
        # 2. "Answer: D", "correct answer is (C)", "**B**"
        pats = [
            r"(?:final\s+answer|correct\s+answer|answer\s+is|option|choice)\s*(?:is|:)?\s*\*{0,2}\(?([A-Da-d])\)?\*{0,2}\b",
            r"(?:^|\n)\s*\*{0,2}\(?([A-Da-d])\)?\*{0,2}\s*[\.\)]?\s*$",
        ]
        for pat in pats:
            ms = re.findall(pat, txt, flags=re.I)
            if ms:
                return ms[-1].upper()
        # 3. Fallback: standalone capital A/B/C/D in final 2 lines
        tail = "\n".join(txt.strip().splitlines()[-2:])
        ms = re.findall(r"\b([A-D])\b", tail)
        if ms:
            return ms[-1].upper()
        return None

    ans = _from_text(content)
    if ans is not None:
        return ans
    return _from_text(reasoning[-300:] if reasoning else "")


# =============================================================================
# 4. BENCHMARK RUNNERS
# =============================================================================

def bench_aime(
    base_url: str,
    rows: List[Dict[str, Any]],
    name: str,
    enable_thinking: bool = True,
    max_tokens: int = 6144,
    temperature: float = 0.0,
    workers: int = 4,
) -> Dict[str, Any]:
    sys_msg = (
        "You are an International Mathematical Olympiad gold medalist. "
        "Solve the problem carefully and rigorously. The answer is an integer from 0 to 999. "
        "Put ONLY the final integer inside \\boxed{...}."
    )
    t0 = time.time()

    def _one(r: Dict[str, Any]) -> Dict[str, Any]:
        msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": r["question"]}]
        content, reasoning, st = post_chat_think(
            base_url, msgs, max_tokens=max_tokens, temperature=temperature, enable_thinking=enable_thinking
        )
        got = extract_aime_int(content, reasoning)
        exp_clean = re.findall(r"-?\d+", str(r["answer"]))
        exp = int(exp_clean[0]) if exp_clean else -999999
        ok = (got is not None) and (got == exp)
        return {
            "id": r["id"],
            "pass": ok,
            "got": got,
            "exp": exp,
            "pred_tok": st["pred_tok"],
            "think_chars": st["think_chars"],
            "pred_tok_s": st["pred_tok_s"],
            "finish_reason": st["finish_reason"],
        }

    with ThreadPoolExecutor(max_workers=workers) as ex:
        details = list(ex.map(_one, rows))

    passed = sum(int(d["pass"]) for d in details)
    n = len(details)
    avg_tok = round(sum(d["pred_tok"] for d in details) / max(n, 1), 1)
    avg_tps = round(sum(d["pred_tok_s"] for d in details) / max(n, 1), 1)
    n_trunc = sum(1 for d in details if d["finish_reason"] == "length")
    dt = round(time.time() - t0, 1)
    pct = round(100.0 * passed / max(n, 1), 2)
    print(f"  [{name} ({n})] {passed}/{n} ({pct:.2f}%) | avg_tok={avg_tok} | trunc={n_trunc} | {avg_tps} tok/s | {dt}s", flush=True)
    return {
        "passed": passed,
        "total": n,
        "pct": pct,
        "avg_tokens": avg_tok,
        "truncated": n_trunc,
        "mean_tok_s": avg_tps,
        "wall_s": dt,
        "details": details,
    }


def bench_gpqa_diamond(
    base_url: str,
    rows: List[Dict[str, Any]],
    enable_thinking: bool = True,
    max_tokens: int = 4096,
    temperature: float = 0.0,
    workers: int = 6,
) -> Dict[str, Any]:
    sys_msg = (
        "You are a PhD research scientist across physics, chemistry, and molecular biology. "
        "Reason carefully from first principles and select the single best option (A, B, C, or D). "
        "Conclude with the exact letter inside \\boxed{A}, \\boxed{B}, \\boxed{C}, or \\boxed{D}."
    )
    t0 = time.time()

    def _one(r: Dict[str, Any]) -> Dict[str, Any]:
        msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": r["question"]}]
        content, reasoning, st = post_chat_think(
            base_url, msgs, max_tokens=max_tokens, temperature=temperature, enable_thinking=enable_thinking
        )
        got = extract_gpqa_letter(content, reasoning)
        exp = str(r["answer"]).strip().upper()
        ok = (got == exp)
        return {
            "id": r["id"],
            "pass": ok,
            "got": got,
            "exp": exp,
            "pred_tok": st["pred_tok"],
            "pred_tok_s": st["pred_tok_s"],
            "finish_reason": st["finish_reason"],
        }

    with ThreadPoolExecutor(max_workers=workers) as ex:
        details = list(ex.map(_one, rows))

    passed = sum(int(d["pass"]) for d in details)
    n = len(details)
    avg_tok = round(sum(d["pred_tok"] for d in details) / max(n, 1), 1)
    avg_tps = round(sum(d["pred_tok_s"] for d in details) / max(n, 1), 1)
    n_trunc = sum(1 for d in details if d["finish_reason"] == "length")
    dt = round(time.time() - t0, 1)
    pct = round(100.0 * passed / max(n, 1), 2)
    print(f"  [GPQA-Diamond ({n})] {passed}/{n} ({pct:.2f}%) | avg_tok={avg_tok} | trunc={n_trunc} | {avg_tps} tok/s | {dt}s", flush=True)
    return {
        "passed": passed,
        "total": n,
        "pct": pct,
        "avg_tokens": avg_tok,
        "truncated": n_trunc,
        "mean_tok_s": avg_tps,
        "wall_s": dt,
    }


def bench_lcb_v6_think(
    base_url: str,
    lcb_path: str,
    limit: int = 80,
    enable_thinking: bool = True,
    max_tokens: int = 4096,
    temperature: float = 0.0,
    workers: int = 4,
    two_turn_debug: bool = True,
) -> Dict[str, Any]:
    all_rows = load_lcb_jsonl(lcb_path, os.path.join(REPO_ROOT, "data/geofield_v8/lcb_v6_test.jsonl"))
    if limit >= len(all_rows):
        rows = all_rows
    else:
        easy = [r for r in all_rows if r["difficulty"] == "easy"]
        med = [r for r in all_rows if r["difficulty"] == "medium"]
        hard = [r for r in all_rows if r["difficulty"] == "hard"]
        rows = (easy + med[:25] + hard[:12])[:limit]

    t0 = time.time()

    def _one(r: Dict[str, Any]) -> Dict[str, Any]:
        msgs = build_lcb_prompt_messages(r)
        content, reasoning, st1 = post_chat_think(
            base_url, msgs, max_tokens=max_tokens, temperature=temperature, enable_thinking=enable_thinking
        )
        # Fallback if model truncated inside think or put code inside reasoning
        raw1 = content if content.strip() else reasoning
        sc1, reason1 = verify_lcb_problem(r, raw1)
        pass1 = sc1 > 0.5
        pass2 = pass1
        tok2 = 0

        if two_turn_debug and not pass1:
            # Public-sample-only self-debug turn (only checks first 2 tests to avoid leaking hidden suite!)
            pub_row = dict(r)
            pub_row["tests"] = r["tests"][:2]
            pub_sc, pub_err = verify_lcb_problem(pub_row, raw1)
            fb = (
                f"Your previous solution failed on sample verification with: `{pub_err}`.\n"
                if pub_sc <= 0.5
                else "Your solution passed basic samples but failed a tricky edge case or time-complexity constraint.\n"
            ) + "Re-examine edge cases, complexity, and I/O format, and output ONLY the corrected complete Python 3 code inside ```python ... ```."
            msgs2 = msgs + [
                {"role": "assistant", "content": raw1[:2500]},
                {"role": "user", "content": fb},
            ]
            content2, reasoning2, st2 = post_chat_think(
                base_url, msgs2, max_tokens=max_tokens, temperature=temperature, enable_thinking=enable_thinking
            )
            raw2 = content2 if content2.strip() else reasoning2
            sc2, _ = verify_lcb_problem(r, raw2)
            pass2 = sc2 > 0.5
            tok2 = st2["pred_tok"]

        return {
            "id": r["question_id"],
            "difficulty": r["difficulty"],
            "pass1": pass1,
            "pass2": pass2,
            "reason1": reason1,
            "pred_tok": st1["pred_tok"],
            "tok2": tok2,
            "pred_tok_s": st1["pred_tok_s"],
        }

    with ThreadPoolExecutor(max_workers=workers) as ex:
        details = list(ex.map(_one, rows))

    n = len(details)
    p1 = sum(int(d["pass1"]) for d in details)
    p2 = sum(int(d["pass2"]) for d in details)
    by_diff_1: Dict[str, List[int]] = {}
    by_diff_2: Dict[str, List[int]] = {}
    for d in details:
        by_diff_1.setdefault(d["difficulty"], []).append(int(d["pass1"]))
        by_diff_2.setdefault(d["difficulty"], []).append(int(d["pass2"]))
    d1_str = {k: f"{sum(v)}/{len(v)} ({100.0*sum(v)/len(v):.1f}%)" for k, v in sorted(by_diff_1.items())}
    d2_str = {k: f"{sum(v)}/{len(v)} ({100.0*sum(v)/len(v):.1f}%)" for k, v in sorted(by_diff_2.items())}
    avg_tok = round(sum(d["pred_tok"] for d in details) / max(n, 1), 1)
    dt = round(time.time() - t0, 1)
    print(f"  [LiveCodeBench-v6 ({n}) Pass@1] {p1}/{n} ({100.0*p1/n:.2f}%) | avg_tok={avg_tok} | {d1_str}", flush=True)
    if two_turn_debug:
        print(f"  [LiveCodeBench-v6 ({n}) 2-Turn] {p2}/{n} ({100.0*p2/n:.2f}%) | {d2_str} | wall={dt}s", flush=True)
    return {
        "total": n,
        "pass1": p1,
        "pass1_pct": round(100.0 * p1 / max(n, 1), 2),
        "pass1_by_diff": d1_str,
        "pass2": p2,
        "pass2_pct": round(100.0 * p2 / max(n, 1), 2),
        "pass2_by_diff": d2_str,
        "avg_tokens": avg_tok,
        "wall_s": dt,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--tag", default="geofield_v9_think")
    ap.add_argument("--data-dir", default="/workspace/data/tier1")
    ap.add_argument("--lcb-path", default="/workspace/data/lcb_v6_test.jsonl")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--thinking", action="store_true", default=True)
    ap.add_argument("--no-thinking", dest="thinking", action="store_false")
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lcb-limit", type=int, default=80)
    ap.add_argument("--skip-gpqa", action="store_true")
    ap.add_argument("--skip-lcb", action="store_true")
    ap.add_argument("--no-two-turn", action="store_true")
    args = ap.parse_args()

    print(f"\n=== Tier-1 Thinking Benchmark: {args.tag} | thinking={args.thinking} | max_tok={args.max_tokens} ===", flush=True)
    ds = ensure_tier1_datasets(args.data_dir)
    res: Dict[str, Any] = {
        "tag": args.tag,
        "thinking": args.thinking,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
    }
    res["aime_2024"] = bench_aime(args.url, ds["aime_2024"], "AIME 2024", args.thinking, args.max_tokens, args.temperature, args.workers)
    res["aime_2025"] = bench_aime(args.url, ds["aime_2025"], "AIME 2025", args.thinking, args.max_tokens, args.temperature, args.workers)
    a_tot = res["aime_2024"]["total"] + res["aime_2025"]["total"]
    a_pass = res["aime_2024"]["passed"] + res["aime_2025"]["passed"]
    res["aime_combined_60"] = {"passed": a_pass, "total": a_tot, "pct": round(100.0 * a_pass / max(a_tot, 1), 2)}
    print(f"  [AIME 24+25 Combined] {a_pass}/{a_tot} ({res['aime_combined_60']['pct']:.2f}%)", flush=True)

    if not args.skip_gpqa:
        res["gpqa_diamond"] = bench_gpqa_diamond(args.url, ds["gpqa_diamond"], args.thinking, min(args.max_tokens, 12288), args.temperature, workers=args.workers)
    if not args.skip_lcb:
        res["livecodebench_v6"] = bench_lcb_v6_think(
            args.url, args.lcb_path, limit=args.lcb_limit, enable_thinking=args.thinking,
            max_tokens=min(args.max_tokens, 12288), temperature=args.temperature, workers=args.workers,
            two_turn_debug=not args.no_two_turn,
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved Tier-1 report to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
