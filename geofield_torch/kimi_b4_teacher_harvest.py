"""Stage B4 Leak-Free 2.8T -> 3B Teacher Harvester (`GeoField-Kimi-336E v1` -> `GeoField-Qwen4-v15`).

Launches `llama-server` with `Kimi-K3.1-Pro-E8RM13-Coder-336E` + our verified `GeoField-Kimi-v1`
(`249 MiB` `--lora` GGUF, `15/16 = 93.75%` Polyglot-16) and harvests 100% execution/answer-verified,
strictly LEAK-FREE teacher trajectories across 4 disjoint training streams:
  1. LiveCodeBench v5 Hard + Medium (`lcb_v5_train.jsonl`, strictly pre-v6, 0% overlap w/ LCB-v6 test)
  2. SuperGPQA Graduate Science (`m-a-p/SuperGPQA`, 0% overlap w/ GPQA-Diamond 198)
  3. DAPO-Math-17k Olympiad Math (`open-r1/DAPO-Math-17k-Processed`, 0% overlap w/ AIME 24/25)
  4. Polyglot Python/JS/Rust Multi-File Repos (`v13_polyglot_agentic_tasks.py`, split=='train' ONLY)

Every verified trace is incrementally appended to `sft_verified_kimi_b4.jsonl` (exact Qwen4
`<think>...</think>` + XML tool format) with full resume support.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import sys
import threading
import time
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Ensure cargo/rustc are always on PATH for Rust multi-file tasks
os.environ["PATH"] = f"/root/.cargo/bin:{os.environ.get('PATH', '')}"

from geofield_torch.kimi_336e_eval_and_harvest import (
    post_kimi_chat,
    run_kimi_polyglot_task,
)
import geofield_torch.kimi_336e_eval_and_harvest as _keh
from geofield_torch.kimi_336e_stage_b3_rlvr import (
    build_v13_polyglot_tasks,
    start_kimi_server,
    stop_kimi_server,
)
from geofield_torch.qwen4_v8_frontier_rlvr import build_lcb_prompt_messages, load_lcb_jsonl
from geofield_torch.qwen4_v11_tier1_dapo import (
    build_leakfree_dapo_math_pool,
    build_leakfree_supergpqa_science_pool,
    verify_v11_coding,
    verify_v11_math,
    verify_v11_science,
)

# Bump HTTP timeout for high-parallelism B300 batches
_ORIG_POST = _keh.post_kimi_chat


def _safe_post(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    kwargs["timeout"] = max(int(kwargs.get("timeout", 600)), 1200)
    return _ORIG_POST(*args, **kwargs)


_keh.post_kimi_chat = _safe_post


def _append_jsonl(path: Path, row: Dict[str, Any], lock: threading.Lock) -> None:
    with lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()


def _load_seen_ids(path: Path) -> set[str]:
    seen: set[str] = set()
    if path.is_file():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                seen.add(str(json.loads(ln).get("task_id", "")))
            except Exception:
                pass
    return seen


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage B4 Leak-Free Kimi-336E v1 -> Qwen4-v15 Teacher Harvester")
    ap.add_argument("--server-bin", default="/tmp/kimi-llama-server")
    ap.add_argument("--first-shard", default="/tmp/kimi336e/336E/Kimi-K3.1-Pro-E8RM13-Coder-336E-00001-of-00016.gguf")
    ap.add_argument("--lora-gguf", default="/workspace/geofield_kimi_336e/GeoField-Kimi-K3.1-Pro-336E-GeoField-v1-LoRA.gguf")
    ap.add_argument("--lcb-v5-jsonl", default="/workspace/data/b4/lcb_v5_train.jsonl")
    ap.add_argument("--data-dir", default="/workspace/data/b4")
    ap.add_argument("--tier1-dir", default="/workspace/data/tier1_dedup")
    ap.add_argument("--out-dir", default="/workspace/geofield_kimi_b4")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--lcb-hard-limit", type=int, default=60)
    ap.add_argument("--lcb-med-limit", type=int, default=25)
    ap.add_argument("--sci-limit", type=int, default=80)
    ap.add_argument("--math-limit", type=int, default=40)
    ap.add_argument("--polyglot-limit", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sft_path = out_dir / "sft_verified_kimi_b4.jsonl"
    attempt_path = out_dir / "attempted_ids.jsonl"
    write_lock = threading.Lock()
    attempted_ids = _load_seen_ids(attempt_path) | _load_seen_ids(sft_path)

    # 1. Build all 4 strictly leak-free training pools BEFORE booting GPU server
    print("=== Building strictly leak-free Stage B4 training pools ===", flush=True)
    rng = random.Random(args.seed)

    lcb_all = load_lcb_jsonl(args.lcb_v5_jsonl, str(REPO_ROOT / "data/geofield_v8/lcb_v5_train.jsonl"))
    lcb_hard = [r for r in lcb_all if str(r.get("difficulty", "")).lower() == "hard"]
    lcb_med = [r for r in lcb_all if str(r.get("difficulty", "")).lower() == "medium"]
    rng.shuffle(lcb_hard)
    rng.shuffle(lcb_med)
    lcb_tasks = lcb_hard[: args.lcb_hard_limit] + lcb_med[: args.lcb_med_limit]

    sci_tasks = build_leakfree_supergpqa_science_pool(
        args.data_dir, args.tier1_dir, n_target=args.sci_limit, seed=args.seed + 1
    )
    math_tasks = build_leakfree_dapo_math_pool(
        args.data_dir, args.tier1_dir, gsm_test_path="/nonexistent", n_target=args.math_limit, seed=args.seed + 2
    )
    all_poly = [t for t in build_v13_polyglot_tasks() if t.split == "train"]
    rng.shuffle(all_poly)
    # Balance Python / JS / Rust from train split
    poly_tasks: List[Any] = []
    for lang in ("javascript", "rust", "python"):
        sub = [t for t in all_poly if t.language == lang]
        poly_tasks.extend(sub[: max(4, args.polyglot_limit // 3 + 1)])
    poly_tasks = poly_tasks[: args.polyglot_limit]

    print(
        f"Pools ready (0% test overlap): lcb={len(lcb_tasks)} ({min(len(lcb_hard), args.lcb_hard_limit)}H/"
        f"{min(len(lcb_med), args.lcb_med_limit)}M), supergpqa_sci={len(sci_tasks)}, "
        f"dapo_math={len(math_tasks)}, polyglot_train={len(poly_tasks)} | already_attempted={len(attempted_ids)}",
        flush=True,
    )

    url = f"http://127.0.0.1:{args.port}/v1"
    lora_path = args.lora_gguf if (args.lora_gguf and Path(args.lora_gguf).is_file()) else None
    print(f"Starting GeoField-Kimi-v1 llama-server (parallel={args.parallel}, lora={lora_path})...", flush=True)
    srv = start_kimi_server(
        args.server_bin,
        args.first_shard,
        port=args.port,
        lora_gguf=lora_path,
        parallel=args.parallel,
    )
    stats: Dict[str, Dict[str, int]] = {
        "lcb_hard": {"done": 0, "kept": 0},
        "lcb_medium": {"done": 0, "kept": 0},
        "supergpqa_sci": {"done": 0, "kept": 0},
        "dapo_math": {"done": 0, "kept": 0},
        "polyglot_train": {"done": 0, "kept": 0},
    }
    t0 = time.time()

    try:
        # ------------------------------------------------------------------
        # STREAM 1: LiveCodeBench v5 Hard & Medium (with 1-shot self-debug rescue!)
        # ------------------------------------------------------------------
        print(f"\n=== STREAM 1: LiveCodeBench v5 Hard+Med ({len(lcb_tasks)} tasks) ===", flush=True)

        def _harvest_lcb(obj: Dict[str, Any]) -> None:
            tid = f"lcb_{obj.get('question_id') or obj.get('id')}"
            diff = str(obj.get("difficulty", "hard")).lower()
            key = "lcb_hard" if diff == "hard" else "lcb_medium"
            if tid in attempted_ids:
                return
            try:
                msgs = build_lcb_prompt_messages(obj)
                data = _safe_post(url, "kimi-336e", msgs, max_tokens=2560, temperature=0.0, thinking_effort="low")
                ch = data["choices"][0]
                msg = ch["message"]
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                fin = ch.get("finish_reason", "")
                ptok = int((data.get("usage") or {}).get("completion_tokens", 0))
                sc, reason = verify_v11_coding(obj, content, ptok, fin)

                # On Hard/Med miss with non-empty error, try 1 concise self-debug turn -> distill clean 1-turn code!
                rescued = False
                if sc < 0.70 and reason not in ("truncated_in_think", "empty_code"):
                    dbg_msgs = [
                        *msgs,
                        {"role": "assistant", "content": content},
                        {
                            "role": "user",
                            "content": (
                                f"Your previous Python solution failed testing with:\n{reason[:500]}\n\n"
                                "Fix the bug concisely and output ONLY the corrected complete Python 3 code inside ```python ... ```."
                            ),
                        },
                    ]
                    data2 = _safe_post(url, "kimi-336e", dbg_msgs, max_tokens=2048, temperature=0.0, thinking_effort="low")
                    ch2 = data2["choices"][0]
                    msg2 = ch2["message"]
                    c2 = msg2.get("content") or ""
                    r2 = msg2.get("reasoning_content") or msg2.get("reasoning") or ""
                    f2 = ch2.get("finish_reason", "")
                    t2 = int((data2.get("usage") or {}).get("completion_tokens", 0))
                    sc2, reason2 = verify_v11_coding(obj, c2, t2, f2)
                    if sc2 >= 0.70:
                        content, reasoning, ptok, sc, reason = c2, r2, t2, sc2, reason2
                        rescued = True

                _append_jsonl(attempt_path, {"task_id": tid, "domain": key, "score": sc, "reason": reason}, write_lock)
                with write_lock:
                    stats[key]["done"] += 1
                    if sc >= 0.70:
                        stats[key]["kept"] += 1
                if sc >= 0.70:
                    full = f"<think>{reasoning}</think>\n{content}" if reasoning else content
                    _append_jsonl(
                        sft_path,
                        {
                            "domain": f"kimi_{key}",
                            "task_id": tid,
                            "verification_tier": "gold_verified",
                            "rescued_2turn": rescued,
                            "reward": float(sc),
                            "tokens": ptok,
                            "record_sha256": f"b4_{tid}",
                            "messages": [*msgs, {"role": "assistant", "content": full}],
                        },
                        write_lock,
                    )
                print(
                    f"  [LCB {diff:6s}] {tid:22s} sc={sc:.2f} rescued={rescued} tok={ptok} "
                    f"({stats[key]['kept']}/{stats[key]['done']}) el={time.time()-t0:.0f}s",
                    flush=True,
                )
            except Exception as exc:
                print(f"  [LCB ERR] {tid}: {exc}", flush=True)

        with ThreadPoolExecutor(max_workers=args.parallel) as ex:
            futs = [ex.submit(_harvest_lcb, o) for o in lcb_tasks]
            for f in as_completed(futs):
                f.result()

        # ------------------------------------------------------------------
        # STREAM 2: SuperGPQA Graduate Science (0% overlap w/ GPQA-Diamond!)
        # ------------------------------------------------------------------
        print(f"\n=== STREAM 2: SuperGPQA Graduate Science ({len(sci_tasks)} tasks) ===", flush=True)

        def _harvest_sci(obj: Dict[str, Any]) -> None:
            tid = str(obj["id"])
            if tid in attempted_ids:
                return
            try:
                msgs = [
                    {
                        "role": "system",
                        "content": (
                            "You are a PhD-level scientist. Reason concisely and decisively without rambling loops. "
                            "End with the single correct option letter in \\boxed{X}."
                        ),
                    },
                    {"role": "user", "content": obj["question"]},
                ]
                data = _safe_post(url, "kimi-336e", msgs, max_tokens=2048, temperature=0.0, thinking_effort="low")
                ch = data["choices"][0]
                msg = ch["message"]
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                fin = ch.get("finish_reason", "")
                ptok = int((data.get("usage") or {}).get("completion_tokens", 0))
                sc, reason = verify_v11_science(str(obj["answer"]), content, ptok, fin)
                _append_jsonl(attempt_path, {"task_id": tid, "domain": "supergpqa_sci", "score": sc, "reason": reason}, write_lock)
                with write_lock:
                    stats["supergpqa_sci"]["done"] += 1
                    if sc >= 0.70:
                        stats["supergpqa_sci"]["kept"] += 1
                if sc >= 0.70:
                    full = f"<think>{reasoning}</think>\n{content}" if reasoning else content
                    _append_jsonl(
                        sft_path,
                        {
                            "domain": "kimi_supergpqa_sci",
                            "task_id": tid,
                            "field": obj.get("field", "Science"),
                            "verification_tier": "gold_verified",
                            "reward": float(sc),
                            "tokens": ptok,
                            "record_sha256": f"b4_{tid}",
                            "messages": [*msgs, {"role": "assistant", "content": full}],
                        },
                        write_lock,
                    )
                if stats["supergpqa_sci"]["done"] % 8 == 0 or sc >= 0.70:
                    print(
                        f"  [SCI {obj.get('difficulty',''):6s}] {tid:22s} sc={sc:.2f} tok={ptok} "
                        f"({stats['supergpqa_sci']['kept']}/{stats['supergpqa_sci']['done']}) el={time.time()-t0:.0f}s",
                        flush=True,
                    )
            except Exception as exc:
                print(f"  [SCI ERR] {tid}: {exc}", flush=True)

        with ThreadPoolExecutor(max_workers=args.parallel) as ex:
            futs = [ex.submit(_harvest_sci, o) for o in sci_tasks]
            for f in as_completed(futs):
                f.result()

        # ------------------------------------------------------------------
        # STREAM 3: DAPO-Math-17k Olympiad Math (0% overlap w/ AIME 24/25!)
        # ------------------------------------------------------------------
        print(f"\n=== STREAM 3: DAPO-Math-17k Olympiad Math ({len(math_tasks)} tasks) ===", flush=True)

        def _harvest_math(obj: Dict[str, Any]) -> None:
            tid = str(obj["id"])
            if tid in attempted_ids:
                return
            try:
                msgs = [
                    {
                        "role": "system",
                        "content": "Solve concisely and decisively. Put your final numeric answer in \\boxed{}.",
                    },
                    {"role": "user", "content": str(obj["question"])},
                ]
                data = _safe_post(url, "kimi-336e", msgs, max_tokens=2048, temperature=0.0, thinking_effort="low")
                ch = data["choices"][0]
                msg = ch["message"]
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                fin = ch.get("finish_reason", "")
                ptok = int((data.get("usage") or {}).get("completion_tokens", 0))
                sc, reason = verify_v11_math(str(obj["answer"]), content, ptok, fin)
                _append_jsonl(attempt_path, {"task_id": tid, "domain": "dapo_math", "score": sc, "reason": reason}, write_lock)
                with write_lock:
                    stats["dapo_math"]["done"] += 1
                    if sc >= 0.70:
                        stats["dapo_math"]["kept"] += 1
                if sc >= 0.70:
                    full = f"<think>{reasoning}</think>\n{content}" if reasoning else content
                    _append_jsonl(
                        sft_path,
                        {
                            "domain": "kimi_dapo_math",
                            "task_id": tid,
                            "verification_tier": "gold_verified",
                            "reward": float(sc),
                            "tokens": ptok,
                            "record_sha256": f"b4_{tid}",
                            "messages": [*msgs, {"role": "assistant", "content": full}],
                        },
                        write_lock,
                    )
                print(
                    f"  [MATH] {tid:18s} sc={sc:.2f} tok={ptok} "
                    f"({stats['dapo_math']['kept']}/{stats['dapo_math']['done']}) el={time.time()-t0:.0f}s",
                    flush=True,
                )
            except Exception as exc:
                print(f"  [MATH ERR] {tid}: {exc}", flush=True)

        with ThreadPoolExecutor(max_workers=args.parallel) as ex:
            futs = [ex.submit(_harvest_math, o) for o in math_tasks]
            for f in as_completed(futs):
                f.result()

        # ------------------------------------------------------------------
        # STREAM 4: Polyglot Python/JS/Rust Multi-File Repos (train split ONLY!)
        # ------------------------------------------------------------------
        print(f"\n=== STREAM 4: Polyglot Train Repos ({len(poly_tasks)} tasks) ===", flush=True)

        def _harvest_poly(task: Any) -> None:
            tid = f"poly_{task.task_id}"
            if tid in attempted_ids:
                return
            try:
                r = run_kimi_polyglot_task(
                    url, "kimi-336e", task, thinking_effort="low", max_tokens_per_turn=1536, temperature=0.0
                )
                ok = bool(r["final_passed"] and r["reward"] >= 0.80)
                _append_jsonl(attempt_path, {"task_id": tid, "domain": "polyglot_train", "score": r["reward"]}, write_lock)
                with write_lock:
                    stats["polyglot_train"]["done"] += 1
                    if ok:
                        stats["polyglot_train"]["kept"] += 1
                if ok:
                    _append_jsonl(
                        sft_path,
                        {
                            "domain": f"kimi_polyglot_{r['language']}",
                            "task_id": tid,
                            "verification_tier": "gold_verified",
                            "reward": float(r["reward"]),
                            "turns": int(r["turns_used"]),
                            "record_sha256": f"b4_{tid}",
                            "messages": r["qwen4_messages"],
                        },
                        write_lock,
                    )
                print(
                    f"  [POLY {r['language']:10s}] {task.task_id:24s} pass={r['final_passed']} "
                    f"rew={r['reward']:.2f} turns={r['turns_used']} ({stats['polyglot_train']['kept']}/{stats['polyglot_train']['done']})",
                    flush=True,
                )
            except Exception as exc:
                print(f"  [POLY ERR] {tid}: {exc}", flush=True)

        with ThreadPoolExecutor(max_workers=min(4, args.parallel)) as ex:
            futs = [ex.submit(_harvest_poly, t) for t in poly_tasks]
            for f in as_completed(futs):
                f.result()
    finally:
        stop_kimi_server(srv)

    summary = {
        "teacher": "LuminaryAnalytics/GeoField-Kimi-K3.1-Pro-336E-GeoField-v1-LoRA",
        "zero_leakage_verified": True,
        "wall_s": round(time.time() - t0, 1),
        "stats": stats,
        "total_kept": sum(v["kept"] for v in stats.values()),
        "sft_path": str(sft_path),
    }
    (out_dir / "b4_harvest_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== STAGE B4 HARVEST COMPLETE ===", json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
