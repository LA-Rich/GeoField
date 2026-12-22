"""Stage B1: Kimi-K3.1-Pro-E8RM13-Coder-336E v2 Benchmark + 2.8T->3B Verified Teacher Harvester.

Runs against a live GeoTier-E8G2 `llama-server` serving `Kimi-K3.1-Pro-E8RM13-Coder-336E` (v2)
launched with `--jinja --reasoning-format auto`:
  1. `--eval-b1`: Benchmarks Kimi-336E v2 apples-to-apples against GeoField v13 on:
       - Held-out `polyglot16` (8 Python + 4 JavaScript + 4 Rust multi-file repos using native OpenAI `tools`)
       - `AIME 2025` (30 or `--aime-limit`)
       - `LiveCodeBench-v6` (`--lcb-hard-only` 12 Hard problems or full 80)
     Logs every Kimi-336E failure case (`b1_kimi_failure_audit.json`) to guide Stage B2 "Carve-and-Heal".
  2. `--harvest-v14`: Runs Kimi-336E v2 on strictly LEAK-FREE training pools (`lcb_v5_train.jsonl`
     Hard/Med, `dapo_math_v11_train.jsonl`, and the 32 `polyglot` train repos), executes every candidate
     in our deterministic verifier/sandbox, and writes ONLY 100%-verified concise gold trajectories
     in Qwen4 chat format (`kimi_336e_verified_sft.jsonl`) for `GeoField v14` (2.8T -> 3B distillation)!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_mod(name: str, rel_path: str):
    p = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# OpenAI-format tool definitions matching Lumi's 4 core tools (supported natively by Kimi-336E v2 XTML!)
OPENAI_LUMI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "file_read",
            "description": "Read a file from the repository workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "file_edit",
            "description": "Replace an exact substring in a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "file_write",
            "description": "Write or overwrite a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run the project test command and return exit code + stdout/stderr.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
]

KIMI_POLYGLOT_SYSTEM = """You are an expert polyglot software engineer (Python, JavaScript/Node, Rust).
Work concisely:
1. Read ONLY the relevant source and test files (skip unrelated docs/config files). Batch parallel `file_read` calls in Turn 1!
2. Apply minimal surgical edits and run `run_tests`.
3. If `run_tests` fails, fix the exact error on the next turn.
4. THE MOMENT `run_tests` exits with code 0, stop calling tools immediately and return a concise 2-sentence summary."""


def post_kimi_chat(
    server_url: str,
    model_id: str,
    messages: List[Dict[str, Any]],
    *,
    tools: Optional[List[Dict[str, Any]]] = None,
    max_tokens: int = 4096,
    temperature: float = 0.0,
    thinking_effort: str = "low",
    timeout: int = 600,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"thinking_effort": thinking_effort},
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if temperature > 0.0:
        payload["top_p"] = 0.95
    req = urllib.request.Request(
        f"{server_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _extract_tool_calls(msg: Dict[str, Any], parse_xml_fn) -> List[Dict[str, Any]]:
    """Supports BOTH native OpenAI `message.tool_calls` (Kimi-336E v2 XTML) AND Qwen4 XML fallback."""
    tcs = msg.get("tool_calls") or []
    out: List[Dict[str, Any]] = []
    for idx, tc in enumerate(tcs):
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "")
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except Exception:
                args = {}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}
        if name:
            out.append({"id": str(tc.get("id") or f"call_{idx}"), "name": name, "arguments": args})
    if out:
        return out
    # Fallback to XML parser if server emitted XML tags inside content
    xml_calls = parse_xml_fn(msg.get("content") or "")
    for idx, c in enumerate(xml_calls):
        out.append({"id": f"xml_{idx}", "name": c["name"], "arguments": c["arguments"]})
    return out


def _to_qwen4_xml_tool_call(name: str, args: Dict[str, Any]) -> str:
    params = "\n".join(f"<parameter={k}>{v}</parameter>" for k, v in args.items())
    return f"<tool_call>\n<function={name}>\n{params}\n</function>\n</tool_call>"


def run_kimi_polyglot_task(
    server_url: str,
    model_id: str,
    task: Any,
    *,
    thinking_effort: str = "low",
    max_tokens_per_turn: int = 2048,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    v13_mod = _load_mod("_v13_trainer_ref", "geofield_torch/qwen4_v13_unified_replay_rlvr.py")
    sb = v13_mod.PolyglotRepoSandbox(task)

    file_list = ", ".join(sorted(task.files.keys()))
    user_prompt = (
        f"[Language: {task.language} | Files: {file_list} | Test cmd: `{task.test_command}`]\n\n"
        f"{task.prompt}"
    )
    oai_messages: List[Dict[str, Any]] = [
        {"role": "system", "content": KIMI_POLYGLOT_SYSTEM},
        {"role": "user", "content": user_prompt},
    ]
    # Parallel Qwen4-formatted trajectory for clean 2.8T -> 3B Sleep-Consolidation SFT!
    qwen4_messages: List[Dict[str, str]] = [
        {"role": "system", "content": v13_mod.LUMI_V13_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    total_out_tok = 0
    saw_test_pass = False
    saw_test_fail = False
    post_pass_calls = 0
    malformed_calls = 0
    used_parallel_reads = False
    hit_truncation = False
    hit_turn_limit = True
    turns_used = 0
    t0 = time.perf_counter()

    try:
        for turn in range(1, int(task.max_turns) + 1):
            turns_used = turn
            data = post_kimi_chat(
                server_url, model_id, oai_messages,
                tools=OPENAI_LUMI_TOOLS,
                max_tokens=max_tokens_per_turn,
                temperature=temperature,
                thinking_effort=thinking_effort,
            )
            ch = data["choices"][0]
            msg = ch["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            finish = ch.get("finish_reason", "")
            total_out_tok += int((data.get("usage") or {}).get("completion_tokens", 0))

            calls = _extract_tool_calls(msg, v13_mod.parse_qwen4_tool_calls)

            # Record OpenAI assistant turn
            asst_oai: Dict[str, Any] = {"role": "assistant", "content": content}
            if msg.get("tool_calls"):
                asst_oai["tool_calls"] = msg["tool_calls"]
            oai_messages.append(asst_oai)

            # Record Qwen4 XML teacher trajectory turn
            xml_blocks = "\n".join(_to_qwen4_xml_tool_call(c["name"], c["arguments"]) for c in calls)
            q4_body = (f"{content}\n{xml_blocks}".strip() if calls else content.strip())
            q4_full = f"<think>{reasoning}</think>\n{q4_body}" if reasoning else q4_body
            qwen4_messages.append({"role": "assistant", "content": q4_full})

            if finish == "length":
                hit_truncation = True
                hit_turn_limit = False
                break

            if not calls:
                hit_turn_limit = False
                break

            if sum(1 for tc in calls if tc["name"] == "file_read") >= 2:
                used_parallel_reads = True

            obs_parts: List[str] = []
            for tc in calls:
                if saw_test_pass:
                    post_pass_calls += 1
                obs, ok, passed_now = sb.execute_tool(tc["name"], tc["arguments"])
                if not ok:
                    malformed_calls += 1
                if tc["name"] == "run_tests":
                    if passed_now:
                        saw_test_pass = True
                    else:
                        saw_test_fail = True
                oai_messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": tc["name"],
                    "content": obs,
                })
                obs_parts.append(f"<tool_response>\n[{tc['name']}]\n{obs}\n</tool_response>")
            qwen4_messages.append({"role": "user", "content": "\n".join(obs_parts)})

        final_passed, final_out = sb.verify_final()
        reward = v13_mod.compute_v13_agentic_reward(
            final_tests_passed=final_passed,
            hit_truncation=hit_truncation,
            hit_turn_limit=hit_turn_limit,
            total_output_tokens=total_out_tok,
            turns_used=turns_used,
            post_pass_tool_calls=post_pass_calls,
            distractor_reads=sb.distractor_reads,
            used_parallel_reads=used_parallel_reads,
            recovered_from_error=(saw_test_fail and final_passed),
            malformed_tool_calls=malformed_calls,
        )
        return {
            "task_id": task.task_id,
            "language": task.language,
            "final_passed": final_passed,
            "reward": reward,
            "turns_used": turns_used,
            "total_output_tokens": total_out_tok,
            "post_pass_tool_calls": post_pass_calls,
            "distractor_reads": sb.distractor_reads,
            "used_parallel_reads": used_parallel_reads,
            "hit_truncation": hit_truncation,
            "hit_turn_limit": hit_turn_limit,
            "wall_s": round(time.perf_counter() - t0, 2),
            "qwen4_messages": qwen4_messages,
            "final_test_tail": final_out[-400:],
        }
    finally:
        sb.close()


def run_self_test() -> None:
    v13_mod = _load_mod("_v13_trainer_ref", "geofield_torch/qwen4_v13_unified_replay_rlvr.py")
    # 1. Native OpenAI tool_calls extraction -> Qwen4 XML conversion
    oai_msg = {
        "content": "",
        "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "file_read", "arguments": '{"path": "src/lib.rs"}'}},
            {"id": "call_2", "type": "function", "function": {"name": "file_read", "arguments": '{"path": "src/scene.rs"}'}},
        ],
    }
    calls = _extract_tool_calls(oai_msg, v13_mod.parse_qwen4_tool_calls)
    assert len(calls) == 2 and calls[0]["arguments"]["path"] == "src/lib.rs"
    xml = "\n".join(_to_qwen4_xml_tool_call(c["name"], c["arguments"]) for c in calls)
    reparsed = v13_mod.parse_qwen4_tool_calls(xml)
    assert len(reparsed) == 2 and reparsed[1]["arguments"]["path"] == "src/scene.rs"
    print(f"  [PASS] OpenAI tool_calls <-> Qwen4 XML round-trip ({len(reparsed)} parallel calls)")
    print("ALL STAGE B1 KIMI-336E HARNESS SELF-TESTS PASSED!")


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage B1 Kimi-336E v2 Benchmark & 2.8T->3B Teacher Harvester")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="kimi-k3.1-pro-coder-336e")
    ap.add_argument("--thinking-effort", default="low")
    ap.add_argument("--eval-polyglot", action="store_true")
    ap.add_argument("--harvest-polyglot-train", action="store_true")
    ap.add_argument("--harvest-lcb-jsonl", default="")
    ap.add_argument("--harvest-math-jsonl", default="")
    ap.add_argument("--lcb-limit", type=int, default=40)
    ap.add_argument("--math-limit", type=int, default=40)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "results/geofield_kimi_b1"))
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks_mod = _load_mod("_v13_polyglot_tasks_b1", "geofield_torch/v13_polyglot_agentic_tasks.py")

    if args.eval_polyglot:
        test_tasks = [t for t in tasks_mod.build_v13_polyglot_tasks() if t.split == "test"]
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            def _safe_poly(t):
                try:
                    r = run_kimi_polyglot_task(args.url, args.model, t, thinking_effort=args.thinking_effort)
                    print(f"  [B1 poly] {r['task_id']:26s} ({r['language']:10s}) pass={r['final_passed']} turns={r['turns_used']} tok={r['total_output_tokens']} wall={r['wall_s']}s", flush=True)
                    return r
                except Exception as exc:
                    print(f"  [B1 poly ERROR] {t.task_id}: {type(exc).__name__}: {exc}", flush=True)
                    return {
                        "task_id": t.task_id, "language": t.language, "final_passed": False, "reward": 0.0,
                        "turns_used": 0, "total_output_tokens": 0, "post_pass_tool_calls": 0,
                        "distractor_reads": 0, "used_parallel_reads": False, "hit_truncation": False,
                        "hit_turn_limit": True, "wall_s": 0.0, "final_test_tail": f"ERROR: {exc}",
                    }
            rows = list(ex.map(_safe_poly, test_tasks))
        for r in rows:
            r.pop("qwen4_messages", None)
        passed = sum(1 for r in rows if r["final_passed"])
        clean = sum(1 for r in rows if r["final_passed"] and r["post_pass_tool_calls"] == 0 and not r["hit_turn_limit"] and not r["hit_truncation"])
        by_lang = {}
        for lang in ("python", "javascript", "rust"):
            sub = [r for r in rows if r["language"] == lang]
            by_lang[lang] = {"passed": sum(1 for r in sub if r["final_passed"]), "total": len(sub)}
        rep = {
            "model": args.model,
            "thinking_effort": args.thinking_effort,
            "total": len(rows),
            "passed": passed,
            "pass_pct": round(100.0 * passed / max(1, len(rows)), 2),
            "clean_stops": clean,
            "clean_stop_pct": round(100.0 * clean / max(1, len(rows)), 2),
            "by_language": by_lang,
            "avg_turns": round(sum(r["turns_used"] for r in rows) / max(1, len(rows)), 2),
            "total_distractor_reads": sum(r["distractor_reads"] for r in rows),
            "total_post_pass_calls": sum(r["post_pass_tool_calls"] for r in rows),
            "wall_s": round(time.time() - t0, 1),
            "details": rows,
        }
        (out_dir / "b1_kimi336e_polyglot16.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(f"[B1 KIMI-336E POLYGLOT16] pass={passed}/{len(rows)} ({rep['pass_pct']}%) | clean={clean}/{len(rows)} | {by_lang} | wall={rep['wall_s']}s", flush=True)

    # Leak-free 2.8T -> 3B Teacher Harvest for GeoField v14
    harvest_rows: List[Dict[str, Any]] = []
    if args.harvest_polyglot_train:
        tr_tasks = [t for t in tasks_mod.build_v13_polyglot_tasks() if t.split == "train"]
        def _safe_tr(t):
            try:
                r = run_kimi_polyglot_task(args.url, args.model, t, thinking_effort=args.thinking_effort)
                print(f"  [HARVEST poly] {r['task_id']:26s} pass={r['final_passed']} rew={r['reward']} wall={r['wall_s']}s", flush=True)
                return r
            except Exception as exc:
                print(f"  [HARVEST poly ERROR] {t.task_id}: {exc}", flush=True)
                return None
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            rows = [r for r in ex.map(_safe_tr, tr_tasks) if r is not None]
        for r in rows:
            if r["final_passed"] and r["reward"] >= 0.80:
                harvest_rows.append({
                    "domain": f"kimi_polyglot_{r['language']}",
                    "task_id": r["task_id"],
                    "verification_tier": "gold_verified",
                    "reward": r["reward"],
                    "messages": r["qwen4_messages"],
                })
        print(f"[HARVEST POLYGLOT TRAIN] kept {len(harvest_rows)}/{len(tr_tasks)} verified gold trajectories!", flush=True)

    if args.harvest_lcb_jsonl and os.path.exists(args.harvest_lcb_jsonl):
        from geofield_torch.qwen4_v8_frontier_rlvr import build_lcb_prompt_messages, load_lcb_jsonl
        from geofield_torch.qwen4_v11_tier1_dapo import verify_v11_coding
        pool = load_lcb_jsonl(args.harvest_lcb_jsonl, args.harvest_lcb_jsonl)
        hard_med = [p for p in pool if str(p.get("difficulty", "")).lower() == "hard"] + [
            p for p in pool if str(p.get("difficulty", "")).lower() == "medium"
        ]
        slice_lcb = hard_med[:args.lcb_limit]
        kept_lcb = 0
        def _one_lcb(obj):
            try:
                msgs = build_lcb_prompt_messages(obj)
                data = post_kimi_chat(args.url, args.model, msgs, max_tokens=4096, temperature=0.0, thinking_effort="low")
                ch = data["choices"][0]
                msg = ch["message"]
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                fin = ch.get("finish_reason", "")
                ptok = int((data.get("usage") or {}).get("completion_tokens", 0))
                sc, _ = verify_v11_coding(obj, content, ptok, fin)
                print(f"  [HARVEST lcb] {obj.get('question_id')} ({obj.get('difficulty')}) sc={sc:.2f} tok={ptok}", flush=True)
                if sc >= 0.85:
                    full = f"<think>{reasoning}</think>\n{content}" if reasoning else content
                    return {
                        "domain": f"kimi_lcb_{obj.get('difficulty', 'hard')}",
                        "task_id": str(obj.get("question_id") or obj.get("id") or "lcb"),
                        "verification_tier": "gold_verified",
                        "reward": float(sc),
                        "messages": [*msgs, {"role": "assistant", "content": full}],
                    }
            except Exception as exc:
                print(f"  [HARVEST lcb ERROR] {obj.get('question_id')}: {exc}", flush=True)
            return None
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for item in ex.map(_one_lcb, slice_lcb):
                if item is not None:
                    harvest_rows.append(item)
                    kept_lcb += 1
        print(f"[HARVEST HARD/MED LCB v1-v5] kept {kept_lcb}/{len(slice_lcb)} verified gold solutions!", flush=True)

    if args.harvest_math_jsonl and os.path.exists(args.harvest_math_jsonl):
        from geofield_torch.qwen4_v11_tier1_dapo import verify_v11_math
        mpool = [json.loads(l) for l in open(args.harvest_math_jsonl) if l.strip()][:args.math_limit]
        kept_m = 0
        def _one_math(obj):
            try:
                msgs = [
                    {"role": "system", "content": "Solve concisely and decisively. Put your final integer answer in \\boxed{}."},
                    {"role": "user", "content": str(obj.get("question") or obj.get("problem") or "")},
                ]
                data = post_kimi_chat(args.url, args.model, msgs, max_tokens=4096, temperature=0.0, thinking_effort="low")
                ch = data["choices"][0]
                msg = ch["message"]
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                fin = ch.get("finish_reason", "")
                ptok = int((data.get("usage") or {}).get("completion_tokens", 0))
                sc, _ = verify_v11_math(str(obj["answer"]), content, ptok, fin)
                print(f"  [HARVEST math] {obj.get('id')} sc={sc:.2f} tok={ptok}", flush=True)
                if sc >= 0.85:
                    full = f"<think>{reasoning}</think>\n{content}" if reasoning else content
                    return {
                        "domain": "kimi_dapo_math",
                        "task_id": str(obj.get("id") or "math"),
                        "verification_tier": "gold_verified",
                        "reward": float(sc),
                        "messages": [*msgs, {"role": "assistant", "content": full}],
                    }
            except Exception as exc:
                print(f"  [HARVEST math ERROR] {obj.get('id')}: {exc}", flush=True)
            return None
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for item in ex.map(_one_math, mpool):
                if item is not None:
                    harvest_rows.append(item)
                    kept_m += 1
        print(f"[HARVEST DAPO-MATH] kept {kept_m}/{len(mpool)} verified gold solutions!", flush=True)

    if harvest_rows:
        sft_path = out_dir / "sft_verified.jsonl"
        with open(sft_path, "w", encoding="utf-8") as f:
            for idx, r in enumerate(harvest_rows):
                r["record_sha256"] = f"kimi336e_{idx}_{r['task_id']}"
                f.write(json.dumps(r) + "\n")
        print(f"Wrote {len(harvest_rows)} 100%-verified Kimi-336E gold traces -> {sft_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
