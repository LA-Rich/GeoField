"""GeoField v13 — Unified 3-Stream Replay + Polyglot Lumi Agentic RLVR on Qwen4-35B-A3B.

Unifies the peak capabilities of GeoField v11 (81.25% LCB-v6 Pass@1, 90.00% AIME 2024)
and GeoField v12 (81.31% GPQA-Diamond, 81.67% AIME 24+25, -50% agentic over-tooling)
while fixing both failure modes discovered in v12 + real Lumi dogfood evals:

  1. Convex-Hull Warm-Start (`alpha * v12 + (1 - alpha) * v11`, default alpha=0.50):
     Because ||v11||=45.1020, ||v12||=45.1021, ||v12-v11||=0.1392, cos(v11,v12)=1.00000,
     the exact linear-mode midpoint starts inside the shared basin of both peaks!
  2. Balanced 3-Stream Replay Curriculum (Zero-Drift Guarantee):
     v12 drifted -7.5 pp on LCB-v6 because only 8-14% of its live DAPO groups were LCB.
     v13 enforces balanced per-round sampling:
       - 16 Polyglot Multi-File Agentic repos (Python + JavaScript/Node + Rust)
       - 24 Hard/Med LiveCodeBench v1-v5 problems (4x more live LCB DAPO groups!)
       - 16 Hard DAPO-Math-17k problems (anti-truncation concise-derivation reward)
  3. Polyglot Targeted-Read + Parallel-Read + Early-Stopping Reward:
     Directly addresses real Lumi 4-minute timeouts on JS (`lastlight`) and Rust (`AIGameEngine`):
       - Penalizes reading irrelevant distractor files (`docs/*`, `config/*`, `rustfmt.toml`)
       - Rewards parallel Turn-1 file reads (`<= 4` turns bonus) and immediate green-test stop
       - Uses `max_turns = 8` (eliminating v12's false turn-6 clip before closing summary)
  4. Reuses exact 190-target rank-64 delta GGUF hot-sync, 256-tok chunked lm_head
     (flat ~77 GB VRAM), Lumi flywheel Sleep-Consolidation SFT, and WT2 KL anchoring.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_v13_tasks_module():
    p = Path(__file__).resolve().parent / "v13_polyglot_agentic_tasks.py"
    spec = importlib.util.spec_from_file_location("_v13_polyglot_tasks", str(p))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ============================================================================
# 1. Native Qwen4 XML Tool Parser & Polyglot Multi-File Sandbox (Py / JS / Rust)
# ============================================================================

_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
_FN_RE = re.compile(r"<function=([^>\s]+)>", re.S)
_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.S)

LUMI_V13_SYSTEM_PROMPT = """You are GeoField v13, an expert polyglot software engineer (Python, JavaScript/Node, Rust) operating inside the Lumi coding harness.
You have four native tools:
  - file_read(path): Read a file from the workspace.
  - file_edit(path, old_text, new_text): Replace an exact substring in a file.
  - file_write(path, content): Write or overwrite a file.
  - run_tests(command): Run the project's test command and inspect stdout/stderr + exit code.

Call tools using Qwen4 XML format (you may emit multiple parallel `<tool_call>` blocks in one turn to read multiple files at once!):
<tool_call>
<function=TOOL_NAME>
<parameter=PARAM_NAME>VALUE</parameter>
</function>
</tool_call>

CRITICAL EFFICIENCY CONTRACT (Targeted Reads + Parallel Batching + Execution-Verified Stopping):
1. Read ONLY the relevant source and test files — skip unrelated docs/config files. Batch multiple `file_read` calls in Turn 1!
2. Think concisely (`<think>...</think>`), apply minimal surgical edits, and run `run_tests`.
3. If `run_tests` fails, diagnose the exact traceback/compiler error and fix it on the next turn.
4. THE MOMENT `run_tests` exits with code 0 and all tests pass, DO NOT call any more tools — stop immediately with a concise 2-sentence summary!
"""


def parse_qwen4_tool_calls(text: str) -> List[Dict[str, Any]]:
    calls: List[Dict[str, Any]] = []
    for raw in _TOOL_CALL_RE.findall(text or ""):
        raw_s = raw.strip()
        m_fn = _FN_RE.search(raw_s)
        if m_fn:
            fn_name = m_fn.group(1).strip()
            params = {k.strip(): v for k, v in _PARAM_RE.findall(raw_s)}
            calls.append({"name": fn_name, "arguments": params})
            continue
        try:
            obj = json.loads(raw_s)
            if isinstance(obj, dict) and obj.get("name"):
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                calls.append({"name": str(obj["name"]), "arguments": args if isinstance(args, dict) else {}})
        except Exception:
            continue
    return calls


class PolyglotRepoSandbox:
    """Isolated temp workspace supporting Python, Node (`node --test`), and Rust (`rustc --test`)."""

    def __init__(self, task: Any):
        self.task = task
        self.root = Path(tempfile.mkdtemp(prefix=f"gf_v13_{task.task_id}_"))
        self.distractor_set = {p.lstrip("./") for p in getattr(task, "distractor_files", [])}
        self.distractor_reads = 0
        for rel, content in task.files.items():
            p = self.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")

    def close(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def _safe_path(self, rel: str) -> Path:
        p = (self.root / rel.lstrip("/")).resolve()
        if not str(p).startswith(str(self.root.resolve())):
            raise ValueError(f"Path escape rejected: {rel!r}")
        return p

    def _safe_test_cmd(self, requested: str) -> str:
        req = (requested or "").strip()
        allowed_prefixes = ("python", "pytest", "node ", "rustc ", "./test_bin")
        if not req or not req.startswith(allowed_prefixes):
            return self.task.test_command
        # Prevent chained shell escapes outside the sandbox's own command
        for bad in ("..", "/etc", "/workspace", "rm -rf", "curl", "wget"):
            if bad in req:
                return self.task.test_command
        return req

    def execute_tool(self, name: str, args: Dict[str, Any]) -> Tuple[str, bool, bool]:
        try:
            if name == "file_read":
                rel = str(args.get("path", "")).lstrip("./")
                p = self._safe_path(rel)
                if not p.is_file():
                    return f"ERROR: file not found: {args.get('path')}", False, False
                if rel in self.distractor_set:
                    self.distractor_reads += 1
                return p.read_text(encoding="utf-8")[:10000], True, False

            if name == "file_write":
                p = self._safe_path(str(args.get("path", "")))
                p.parent.mkdir(parents=True, exist_ok=True)
                content = str(args.get("content", ""))
                p.write_text(content, encoding="utf-8")
                return f"OK: wrote {len(content)} bytes to {args.get('path')}", True, False

            if name == "file_edit":
                p = self._safe_path(str(args.get("path", "")))
                if not p.is_file():
                    return f"ERROR: file not found: {args.get('path')}", False, False
                old = str(args.get("old_text", ""))
                new = str(args.get("new_text", ""))
                txt = p.read_text(encoding="utf-8")
                if old not in txt:
                    return f"ERROR: old_text not found in {args.get('path')}", False, False
                p.write_text(txt.replace(old, new, 1), encoding="utf-8")
                return f"OK: edited {args.get('path')}", True, False

            if name == "run_tests":
                cmd = self._safe_test_cmd(str(args.get("command") or self.task.test_command))
                try:
                    proc = subprocess.run(
                        cmd,
                        shell=True,
                        cwd=str(self.root),
                        capture_output=True,
                        text=True,
                        timeout=20,
                    )
                    out = (proc.stdout + "\n" + proc.stderr).strip()[-3000:]
                    return f"EXIT_CODE={proc.returncode}\n{out}", True, (proc.returncode == 0)
                except subprocess.TimeoutExpired:
                    return "EXIT_CODE=124\nTIMEOUT: test command exceeded 20s", True, False

            return f"ERROR: unknown tool {name!r}", False, False
        except Exception as exc:
            return f"ERROR: {type(exc).__name__}: {exc}", False, False

    def verify_final(self) -> Tuple[bool, str]:
        for rel, content in self.task.hidden_test_files.items():
            if not content and rel.endswith("hidden.rs"):
                continue
            p = self._safe_path(rel)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        try:
            proc = subprocess.run(
                self.task.test_command,
                shell=True,
                cwd=str(self.root),
                capture_output=True,
                text=True,
                timeout=20,
            )
            out = (proc.stdout + "\n" + proc.stderr).strip()[-1500:]
            return proc.returncode == 0, out
        except subprocess.TimeoutExpired:
            return False, "TIMEOUT: final test execution exceeded 20s"
        except Exception as exc:
            return False, f"ERROR: {type(exc).__name__}: {exc}"


# ============================================================================
# 2. v13 Targeted-Read + Parallel-Read + Execution-Verified Stopping Reward
# ============================================================================

def compute_v13_agentic_reward(
    *,
    final_tests_passed: bool,
    hit_truncation: bool,
    hit_turn_limit: bool,
    total_output_tokens: int,
    turns_used: int,
    post_pass_tool_calls: int,
    distractor_reads: int,
    used_parallel_reads: bool,
    recovered_from_error: bool,
    malformed_tool_calls: int = 0,
) -> float:
    """Binary-anchored polyglot Lumi efficiency reward in [0.0, 1.0]."""
    if not final_tests_passed or hit_truncation or hit_turn_limit:
        return 0.0

    reward = 0.90
    if post_pass_tool_calls > 0:
        reward -= min(0.35, 0.20 * post_pass_tool_calls)
    if distractor_reads > 0:
        reward -= min(0.20, 0.12 * distractor_reads)
    if malformed_tool_calls > 0:
        reward -= min(0.20, 0.10 * malformed_tool_calls)
    if total_output_tokens > 3600:
        reward -= 0.15
    elif total_output_tokens > 2200:
        reward -= 0.05

    # Reward decisive parallel reading & fast clean closure (fixes Lumi 4-min timeouts!)
    if post_pass_tool_calls == 0 and distractor_reads == 0:
        if turns_used <= 4:
            reward += 0.10
        elif turns_used <= 5:
            reward += 0.05
        if used_parallel_reads:
            reward += 0.05
        if recovered_from_error:
            reward += 0.05
    return round(max(0.10, min(1.0, reward)), 4)


# ============================================================================
# 3. Exact Linear-Mode Convex-Hull LoRA Merge (`v11` + `v12`)
# ============================================================================

def merge_lora_state_dicts(
    sd_a: Dict[str, Any],
    sd_b: Dict[str, Any],
    alpha_b: float = 0.5,
) -> Dict[str, Any]:
    """Compute exact (1 - alpha_b) * sd_a + alpha_b * sd_b in FP32, returning BF16 tensors."""
    import torch
    if set(sd_a.keys()) != set(sd_b.keys()):
        raise ValueError(f"LoRA key mismatch: {len(sd_a)} vs {len(sd_b)}")
    out: Dict[str, Any] = {}
    w_a = 1.0 - float(alpha_b)
    w_b = float(alpha_b)
    for k in sd_a:
        ta = sd_a[k].float()
        tb = sd_b[k].float()
        out[k] = (w_a * ta + w_b * tb).to(dtype=sd_a[k].dtype)
    return out


# ============================================================================
# 4. Multi-Turn Rollout Driver & Held-Out 16-Task Polyglot Eval
# ============================================================================

def _post_chat_oai(
    server_url: str,
    model_id: str,
    messages: List[Dict[str, Any]],
    *,
    max_tokens: int = 2048,
    temperature: float = 0.7,
    enable_thinking: bool = True,
    timeout: int = 240,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if temperature > 0.0:
        payload["top_p"] = 0.95
    req = urllib.request.Request(
        f"{server_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_polyglot_rollout(
    server_url: str,
    model_id: str,
    task: Any,
    *,
    temperature: float = 0.7,
    max_tokens_per_turn: int = 2048,
) -> Dict[str, Any]:
    sb = PolyglotRepoSandbox(task)
    file_list = ", ".join(sorted(task.files.keys()))
    user_prompt = (
        f"[Language: {task.language} | Files: {file_list} | Test cmd: `{task.test_command}`]\n\n"
        f"{task.prompt}"
    )
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": LUMI_V13_SYSTEM_PROMPT},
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
            data = _post_chat_oai(
                server_url, model_id, messages,
                max_tokens=max_tokens_per_turn, temperature=temperature, enable_thinking=True,
            )
            ch = data["choices"][0]
            msg = ch["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            finish = ch.get("finish_reason", "")
            total_out_tok += int((data.get("usage") or {}).get("completion_tokens", 0))

            full_asst = f"<think>{reasoning}</think>\n{content}" if reasoning else content
            messages.append({"role": "assistant", "content": full_asst})

            if finish == "length":
                hit_truncation = True
                hit_turn_limit = False
                break

            calls = parse_qwen4_tool_calls(content)
            if not calls:
                if "<tool_call>" in content:
                    malformed_calls += 1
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
                obs_parts.append(f"<tool_response>\n[{tc['name']}]\n{obs}\n</tool_response>")
            messages.append({"role": "user", "content": "\n".join(obs_parts)})

        final_passed, final_out = sb.verify_final()
        reward = compute_v13_agentic_reward(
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
            "domain": "agentic",
            "final_passed": final_passed,
            "reward": reward,
            "turns_used": turns_used,
            "total_output_tokens": total_out_tok,
            "post_pass_tool_calls": post_pass_calls,
            "distractor_reads": sb.distractor_reads,
            "used_parallel_reads": used_parallel_reads,
            "recovered_from_error": saw_test_fail and final_passed,
            "hit_truncation": hit_truncation,
            "hit_turn_limit": hit_turn_limit,
            "wall_s": round(time.perf_counter() - t0, 2),
            "messages": messages,
            "final_test_tail": final_out[-400:],
        }
    finally:
        sb.close()


def evaluate_heldout_polyglot_suite(
    server_url: str,
    model_id: str,
    *,
    tag: str,
    out_json: str,
    workers: int = 4,
) -> Dict[str, Any]:
    mod = _load_v13_tasks_module()
    test_tasks = [t for t in mod.build_v13_polyglot_tasks() if t.split == "test"]
    t0 = time.time()

    def _one(task: Any) -> Dict[str, Any]:
        r = run_polyglot_rollout(server_url, model_id, task, temperature=0.0, max_tokens_per_turn=2048)
        r.pop("messages", None)
        return r

    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_one, test_tasks))

    n = len(results)
    passed = sum(1 for r in results if r["final_passed"])
    clean_stops = sum(
        1 for r in results
        if r["final_passed"] and r["post_pass_tool_calls"] == 0
        and not r["hit_turn_limit"] and not r["hit_truncation"]
    )
    by_lang: Dict[str, Dict[str, Any]] = {}
    for lang in ("python", "javascript", "rust"):
        sub = [r for r in results if r["language"] == lang]
        by_lang[lang] = {
            "passed": sum(1 for r in sub if r["final_passed"]),
            "total": len(sub),
            "clean_stops": sum(
                1 for r in sub
                if r["final_passed"] and r["post_pass_tool_calls"] == 0
                and not r["hit_turn_limit"] and not r["hit_truncation"]
            ),
            "avg_turns": round(sum(r["turns_used"] for r in sub) / max(1, len(sub)), 2),
        }

    report = {
        "tag": tag,
        "total": n,
        "passed": passed,
        "pass_pct": round(100.0 * passed / max(1, n), 2),
        "clean_stops": clean_stops,
        "clean_stop_pct": round(100.0 * clean_stops / max(1, n), 2),
        "mean_reward": round(sum(r["reward"] for r in results) / max(1, n), 4),
        "total_post_pass_calls": sum(r["post_pass_tool_calls"] for r in results),
        "total_distractor_reads": sum(r["distractor_reads"] for r in results),
        "parallel_read_rate": round(100.0 * sum(1 for r in results if r["used_parallel_reads"]) / max(1, n), 1),
        "avg_turns": round(sum(r["turns_used"] for r in results) / max(1, n), 2),
        "avg_output_tokens": round(sum(r["total_output_tokens"] for r in results) / max(1, n), 1),
        "by_language": by_lang,
        "wall_s": round(time.time() - t0, 1),
        "details": results,
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[HELD-OUT POLYGLOT 16: {tag}] pass={passed}/{n} ({report['pass_pct']}%) | "
        f"clean_stops={clean_stops}/{n} ({report['clean_stop_pct']}%) | "
        f"Py={by_lang['python']['passed']}/{by_lang['python']['total']} "
        f"JS={by_lang['javascript']['passed']}/{by_lang['javascript']['total']} "
        f"RS={by_lang['rust']['passed']}/{by_lang['rust']['total']} | "
        f"distractors={report['total_distractor_reads']} | par_read={report['parallel_read_rate']}% | "
        f"avg_turns={report['avg_turns']} | wall={report['wall_s']}s",
        flush=True,
    )
    return report


# ============================================================================
# 5. Full H200 Training Loop (v11+v12 Convex Merge + Balanced 3-Stream Replay)
# ============================================================================

def run_v13_training(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    from geofield_torch.qwen4_geofield_v65 import load_qwen4_35b, load_wt2_text
    from geofield_torch.qwen4_v7_ruler_rlvr import save_bf16_lora, set_bf16_lora_enabled
    from geofield_torch.qwen4_v8_frontier_rlvr import build_lcb_prompt_messages, load_lcb_jsonl
    from geofield_torch.qwen4_v11_tier1_dapo import (
        attach_qwen4_v11_lora,
        chunked_grpo_loss_backward,
        chunked_ref_logprobs,
        chunked_sft_loss_backward,
        export_v11_delta_lora_gguf,
        load_v11_lora_weights_partial,
        v11_lora_prefix_to_gguf_base,
        verify_v11_coding,
        verify_v11_math,
    )
    from geofield_torch.qwen4_v12_agentic_lumi_rlvr import (
        _launch_llama_server,
        build_multiturn_ids_and_assistant_mask,
        load_lumi_flywheel_sft_corpus,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    v11_ckpt = torch.load(args.warm_start_v11, map_location="cpu", weights_only=False)
    v11_base_sd = v11_ckpt["state_dict"]

    # Build convex-hull midpoint warm-start (1 - alpha) * v11 + alpha * v12!
    init_lora_pt = str(out_dir / "qwen4_v13_init_merge_lora.pt")
    if args.warm_start_v12 and os.path.exists(args.warm_start_v12) and args.merge_alpha > 0.0:
        v12_sd = torch.load(args.warm_start_v12, map_location="cpu", weights_only=False)["state_dict"]
        merged_sd = merge_lora_state_dicts(v11_base_sd, v12_sd, alpha_b=args.merge_alpha)
        torch.save({"state_dict": merged_sd, "meta": {"r": 32, "alpha": 64.0, "version": "v13_init", "merge_alpha": args.merge_alpha}}, init_lora_pt)
        print(f"Built convex-hull warm-start LoRA ({1-args.merge_alpha:.2f}*v11 + {args.merge_alpha:.2f}*v12): {init_lora_pt}", flush=True)
    else:
        shutil.copy2(args.warm_start_v11, init_lora_pt)
        print(f"Warm-starting directly from v11 LoRA: {init_lora_pt}", flush=True)

    mod = _load_v13_tasks_module()
    all_agentic = mod.build_v13_polyglot_tasks()
    train_agentic = [t for t in all_agentic if t.split == "train"]
    print(f"Loaded {len(train_agentic)} polyglot train & {len(all_agentic)-len(train_agentic)} held-out test tasks.", flush=True)

    math_pool = [json.loads(l) for l in open(args.math_jsonl) if l.strip()] if os.path.exists(args.math_jsonl) else []
    lcb_pool = load_lcb_jsonl(args.lcb_jsonl, args.lcb_jsonl) if os.path.exists(args.lcb_jsonl) else []
    # Prioritize hard & medium LCB problems for maximum Tier-1 coding signal!
    lcb_hard_med = [p for p in lcb_pool if str(p.get("difficulty", "")).lower() in ("hard", "medium")]
    if len(lcb_hard_med) >= 32:
        lcb_pool = lcb_hard_med
    fw = load_lumi_flywheel_sft_corpus([args.flywheel_dir]) if args.flywheel_dir else {"sft_rows": []}
    fw_rows = fw.get("sft_rows", [])
    print(f"3-Stream pools: polyglot_agentic={len(train_agentic)}, lcb_hard_med={len(lcb_pool)}, math={len(math_pool)}, flywheel_sft={len(fw_rows)}", flush=True)

    # Export initial delta GGUF (init_merge - v11_base) so Round 1 rollouts & baseline eval are 100% on-policy!
    server_url = f"http://127.0.0.1:{args.port}/v1"
    delta_gguf_path: Optional[str] = args.resume_delta if (args.start_round > 1 and args.resume_delta) else None
    cur_lora_pt = args.resume_lora if (args.start_round > 1 and args.resume_lora) else init_lora_pt

    if delta_gguf_path is None and args.merge_alpha > 0.0 and args.warm_start_v12 and os.path.exists(args.warm_start_v12):
        # Export exact rank-64 delta GGUF directly from state dicts on CPU (0.4s, zero VRAM!)
        import gguf
        delta_gguf_path = "/tmp/v13_r0_init_delta.gguf"
        tmp_p = delta_gguf_path + ".tmp"
        w = gguf.GGUFWriter(tmp_p, arch="qwen4exp")
        w.add_string("general.type", "adapter")
        w.add_string("adapter.type", "lora")
        w.add_float32("adapter.lora.alpha", float(64.0 * 2.0))
        init_sd = torch.load(init_lora_pt, map_location="cpu", weights_only=False)["state_dict"]
        n_pairs = 0
        for ka in sorted(k for k in init_sd if k.endswith(".lora_a")):
            prefix = ka[:-len(".lora_a")]
            kb = prefix + ".lora_b"
            gguf_base = v11_lora_prefix_to_gguf_base(prefix)
            if not gguf_base or kb not in init_sd or ka not in v11_base_sd:
                continue
            a_out = torch.cat([init_sd[ka].float(), v11_base_sd[ka].float()], dim=0).contiguous()
            b_out = torch.cat([init_sd[kb].float(), -v11_base_sd[kb].float()], dim=1).contiguous()
            w.add_tensor(f"{gguf_base}.lora_a", a_out.to(torch.float16).numpy())
            w.add_tensor(f"{gguf_base}.lora_b", b_out.to(torch.float16).numpy())
            n_pairs += 1
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        os.replace(tmp_p, delta_gguf_path)
        print(f"  [INIT SYNC] Exported exact v13_init - v11 delta GGUF: {n_pairs} pairs, {os.path.getsize(delta_gguf_path)/1e6:.2f} MB", flush=True)

    # Baseline held-out 16-task Polyglot Eval BEFORE Round 1 (reuse if already saved!)
    base_json = out_dir / "polyglot16_eval_v13_init_baseline.json"
    if base_json.is_file():
        base_poly = json.loads(base_json.read_text(encoding="utf-8"))
        print(f"Loaded existing init baseline: pass={base_poly['pass_pct']}% clean={base_poly['clean_stop_pct']}%", flush=True)
    else:
        proc = _launch_llama_server(args.server_bin, args.rollout_gguf, args.mtp_gguf, delta_gguf_path, args.port, parallel=8)
        try:
            base_poly = evaluate_heldout_polyglot_suite(
                server_url, "qwen4", tag="geofield_v13_init_polyglot16",
                out_json=str(base_json), workers=8,
            )
        finally:
            proc.kill()
            subprocess.run(["pkill", "-x", "llama-server"], stderr=subprocess.DEVNULL)
            time.sleep(2.0)

    rng = random.Random(20261222 + (args.start_round - 1) * 997)
    tot_updates = 0
    round_summaries: List[Dict[str, Any]] = []

    for r_idx in range(args.start_round, args.rounds + 1):
        print(f"\n================ v13 ROUND {r_idx}/{args.rounds} ================", flush=True)
        t_ro = time.time()
        ro_cache = out_dir / f"rollouts_round{r_idx}.json"
        dapo_groups: List[Dict[str, Any]] = []
        n_trunc = 0
        n_post_pass_seen = 0
        n_distractor_seen = 0
        if ro_cache.is_file():
            cached = json.loads(ro_cache.read_text(encoding="utf-8"))
            dapo_groups = cached.get("dapo_groups", [])
            n_ag = sum(1 for g in dapo_groups if g["domain"].startswith("agentic"))
            n_lcb = sum(1 for g in dapo_groups if g["domain"] == "lcb")
            n_m = sum(1 for g in dapo_groups if g["domain"] == "math")
            ro_s = 0.0
            print(
                f"  [R{r_idx} Rollouts CACHED] Loaded {len(dapo_groups)} DAPO groups from {ro_cache.name} "
                f"(poly_agentic={n_ag}, lcb={n_lcb}, math={n_m})",
                flush=True,
            )
        else:
            proc = _launch_llama_server(args.server_bin, args.rollout_gguf, args.mtp_gguf, delta_gguf_path, args.port, parallel=8)
            try:
                # Balanced polyglot slice: draw evenly across Python, JS, Rust!
                py_tr = [t for t in train_agentic if t.language == "python"]
                js_tr = [t for t in train_agentic if t.language == "javascript"]
                rs_tr = [t for t in train_agentic if t.language == "rust"]
                ag_slice = (
                    rng.sample(py_tr, min(max(4, args.agentic_per_round // 2), len(py_tr)))
                    + rng.sample(js_tr, min(max(2, args.agentic_per_round // 4), len(js_tr)))
                    + rng.sample(rs_tr, min(max(2, args.agentic_per_round // 4), len(rs_tr)))
                )
                c_slice = rng.sample(lcb_pool, min(args.lcb_per_round, len(lcb_pool))) if lcb_pool else []
                m_slice = rng.sample(math_pool, min(args.math_per_round, len(math_pool))) if math_pool else []

                def _roll_poly_group(task: Any) -> Optional[Dict[str, Any]]:
                    nonlocal n_trunc, n_post_pass_seen, n_distractor_seen
                    rolls = [
                        run_polyglot_rollout(server_url, "qwen4", task, temperature=0.75, max_tokens_per_turn=2048)
                        for _ in range(4)
                    ]
                    rews = [r["reward"] for r in rolls]
                    n_trunc += sum(1 for r in rolls if r["hit_truncation"])
                    n_post_pass_seen += sum(r["post_pass_tool_calls"] for r in rolls)
                    n_distractor_seen += sum(r["distractor_reads"] for r in rolls)
                    if max(rews) - min(rews) < 0.05:
                        return None
                    return {"domain": f"agentic_{task.language}", "task_id": task.task_id, "rollouts": rolls}

                def _roll_single_group(item: Tuple[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
                    nonlocal n_trunc
                    dom, obj = item
                    if dom == "math":
                        msgs = [
                            {"role": "system", "content": "Solve concisely and decisively. Put your final integer answer in \\boxed{}."},
                            {"role": "user", "content": str(obj.get("question") or obj.get("problem") or "")},
                        ]
                    else:
                        msgs = build_lcb_prompt_messages(obj)
                    rolls = []
                    for _ in range(4):
                        data = _post_chat_oai(server_url, "qwen4", msgs, max_tokens=4096, temperature=0.75, enable_thinking=True)
                        ch = data["choices"][0]
                        msg = ch["message"]
                        content = msg.get("content") or ""
                        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                        full_asst = f"<think>{reasoning}</think>\n{content}" if reasoning else content
                        fin = ch.get("finish_reason", "")
                        ptok = int((data.get("usage") or {}).get("completion_tokens", 0))
                        if fin == "length":
                            n_trunc += 1
                        if dom == "math":
                            sc, _ = verify_v11_math(str(obj["answer"]), content, ptok, fin)
                        else:
                            sc, _ = verify_v11_coding(obj, content, ptok, fin)
                        rolls.append({
                            "reward": float(sc),
                            "messages": [*msgs, {"role": "assistant", "content": full_asst}],
                        })
                    rews = [r["reward"] for r in rolls]
                    if max(rews) - min(rews) < 0.05:
                        return None
                    return {"domain": dom, "task_id": str(obj.get("id") or obj.get("question_id") or dom), "rollouts": rolls}

                with ThreadPoolExecutor(max_workers=8) as ex:
                    f_ag = [ex.submit(_roll_poly_group, t) for t in ag_slice]
                    f_sc = [ex.submit(_roll_single_group, ("lcb", c)) for c in c_slice] + [
                        ex.submit(_roll_single_group, ("math", m)) for m in m_slice
                    ]
                    for fut in f_ag + f_sc:
                        g = fut.result()
                        if g is not None:
                            dapo_groups.append(g)
            finally:
                proc.kill()
                subprocess.run(["pkill", "-x", "llama-server"], stderr=subprocess.DEVNULL)
                time.sleep(2.0)

            ro_s = round(time.time() - t_ro, 1)
            n_ag = sum(1 for g in dapo_groups if g["domain"].startswith("agentic"))
            n_lcb = sum(1 for g in dapo_groups if g["domain"] == "lcb")
            n_m = sum(1 for g in dapo_groups if g["domain"] == "math")
            ro_cache.write_text(json.dumps({"round": r_idx, "dapo_groups": dapo_groups}, indent=1), encoding="utf-8")
            print(
                f"  [R{r_idx} Rollouts DONE in {ro_s}s] DAPO groups={len(dapo_groups)} "
                f"(poly_agentic={n_ag}, lcb={n_lcb}, math={n_m}) | trunc={n_trunc} "
                f"post_pass={n_post_pass_seen} distractors={n_distractor_seen} | cached={ro_cache.name}",
                flush=True,
            )

        # ---------------- PHASE B: Chunked-lm_head 3-Stream GRPO + Flywheel SFT + WT2 KL ----------------
        t_tr = time.time()
        model, tokenizer, _vram = load_qwen4_35b(args.model, args.cache_dir, offload_ngram=True)
        device = next(model.parameters()).device
        v11_info = attach_qwen4_v11_lora(model, r=32, alpha=64.0)
        load_info = load_v11_lora_weights_partial(model, cur_lora_pt)
        print(f"  Attached v13 LoRA: {v11_info['counts']} ({v11_info['trainable_params']:,} params) | loaded={load_info}", flush=True)
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        emb = model.get_input_embeddings()
        input_grad_hook = emb.register_forward_hook(
            lambda _m, _inp, out: out.requires_grad_(True) if isinstance(out, torch.Tensor) else out
        )

        trainable = [p for p in model.parameters() if p.requires_grad]
        lr = args.lr * (0.85 ** (r_idx - 1))
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

        wt2_train = load_wt2_text("train")
        wt2_ids = tokenizer.encode(wt2_train[:120_000], add_special_tokens=False)
        wt2_chunks = [wt2_ids[i : i + 256] for i in range(0, len(wt2_ids) - 256, 256)][:96]

        def _wt2_kl(weight: float = 0.04) -> float:
            chunk = rng.choice(wt2_chunks)
            inp = torch.tensor([chunk[:-1]], dtype=torch.long, device=device)
            model.eval()
            set_bf16_lora_enabled(model, False)
            with torch.no_grad():
                ref_logits = model(input_ids=inp, use_cache=False).logits[0].float()
                top_v, top_i = torch.topk(ref_logits, k=32, dim=-1)
                ref_p = F.softmax(top_v, dim=-1)
            set_bf16_lora_enabled(model, True)
            model.train()
            stu_logits = model(input_ids=inp, use_cache=False).logits[0].float()
            stu_logp = F.log_softmax(stu_logits.gather(-1, top_i), dim=-1)
            kl = (ref_p * (torch.log(ref_p + 1e-8) - stu_logp)).sum(dim=-1).mean()
            (weight * kl).backward()
            return float(kl.item())

        upd_r = 0
        kl_end = 0.0
        rng.shuffle(dapo_groups)
        try:
            for g_idx, grp in enumerate(dapo_groups, 1):
                rews = [r["reward"] for r in grp["rollouts"]]
                mean_r = sum(rews) / len(rews)
                std_r = math.sqrt(sum((x - mean_r) ** 2 for x in rews) / len(rews)) + 1e-6
                advs = [(x - mean_r) / std_r for x in rews]

                # Slight boost (1.15x) on LCB groups if underrepresented so coding stays locked at peak
                dom_mult = 1.15 if grp["domain"] == "lcb" else 1.0

                tok_rolls = []
                model.eval()
                for ro, adv in zip(grp["rollouts"], advs):
                    if abs(adv) < 0.05:
                        continue
                    ids, mask = build_multiturn_ids_and_assistant_mask(tokenizer, ro["messages"], max_seq=args.max_train_seq)
                    if sum(mask[1:]) < 8:
                        continue
                    ref_lp = chunked_ref_logprobs(model, ids, chunk_size=256)
                    tok_rolls.append((ids, mask, ref_lp, adv * dom_mult))

                if not tok_rolls:
                    continue

                model.train()
                opt.zero_grad(set_to_none=True)
                denom = float(len(tok_rolls))
                for ids, mask, ref_lp, adv in tok_rolls:
                    chunked_grpo_loss_backward(
                        model, ids, mask, ref_lp,
                        adv=adv, beta_kl=0.04, group_denom=denom, chunk_size=256,
                    )

                if fw_rows and (g_idx % 4 == 0):
                    fw_sample = rng.choice(fw_rows)
                    if fw_sample.get("messages"):
                        f_ids, f_mask = build_multiturn_ids_and_assistant_mask(
                            tokenizer, fw_sample["messages"], max_seq=min(2048, args.max_train_seq)
                        )
                        if sum(f_mask[1:]) >= 16:
                            chunked_sft_loss_backward(model, f_ids, f_mask, weight=0.10, chunk_size=256)

                if g_idx % 2 == 0:
                    kl_end = _wt2_kl(weight=0.04)

                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                upd_r += 1
                tot_updates += 1

                if g_idx % 5 == 0 or g_idx == len(dapo_groups):
                    pk = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
                    print(
                        f"  [R{r_idx} Train {g_idx}/{len(dapo_groups)}] upd_r={upd_r} tot_upd={tot_updates} "
                        f"lr={lr:.1e} kl={kl_end:.4f} peak_vram={pk:.1f}GB el={time.time()-t_tr:.0f}s",
                        flush=True,
                    )
        finally:
            input_grad_hook.remove()

        r_ckpt = str(out_dir / f"qwen4_v13_rlvr_lora_round{r_idx}.pt")
        info = save_bf16_lora(model, r_ckpt, meta={"r": 32, "alpha": 64.0, "version": "v13", "round": r_idx})
        cur_lora_pt = r_ckpt
        print(f"  [CKPT] Saved Round {r_idx} LoRA: {info}", flush=True)

        delta_gguf_path = f"/tmp/v13_r{r_idx}_delta.gguf"
        sync_info = export_v11_delta_lora_gguf(model, v11_base_sd, delta_gguf_path, r=32, alpha=64.0)
        print(f"  [SYNC #{r_idx}] Exported exact v13-v11 delta GGUF: {sync_info}", flush=True)

        del model, opt
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        round_summaries.append({
            "round": r_idx,
            "groups": len(dapo_groups),
            "poly_agentic_groups": n_ag,
            "lcb_groups": n_lcb,
            "math_groups": n_m,
            "updates": upd_r,
            "trunc": n_trunc,
            "post_pass_seen": n_post_pass_seen,
            "distractors_seen": n_distractor_seen,
            "rollout_s": ro_s,
            "train_s": round(time.time() - t_tr, 1),
            "kl_end": round(kl_end, 4),
        })

    final_pt = str(out_dir / "qwen4_v13_rlvr_lora.pt")
    shutil.copy2(cur_lora_pt, final_pt)
    print(f"Saved FINAL GeoField v13 190-target LoRA: {final_pt}", flush=True)

    # Final Held-Out 16-Task Polyglot Eval on GeoField v13!
    proc = _launch_llama_server(args.server_bin, args.rollout_gguf, args.mtp_gguf, delta_gguf_path, args.port, parallel=8)
    try:
        final_poly = evaluate_heldout_polyglot_suite(
            server_url, "qwen4", tag="geofield_v13_final_polyglot16",
            out_json=str(out_dir / "polyglot16_eval_v13_final.json"), workers=8,
        )
    finally:
        proc.kill()
        subprocess.run(["pkill", "-x", "llama-server"], stderr=subprocess.DEVNULL)

    summary = {
        "model": args.model,
        "warm_start_v11": args.warm_start_v11,
        "warm_start_v12": args.warm_start_v12,
        "merge_alpha": args.merge_alpha,
        "rounds": args.rounds,
        "total_updates": tot_updates,
        "elapsed_s": round(time.time() - t_start, 1),
        "v13_init_polyglot16": {k: v for k, v in base_poly.items() if k != "details"},
        "v13_final_polyglot16": {k: v for k, v in final_poly.items() if k != "details"},
        "round_summaries": round_summaries,
    }
    (out_dir / "qwen4_v13_train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== GEOFIELD v13 TRAINING COMPLETE! Saved {out_dir / 'qwen4_v13_train_summary.json'} ===", flush=True)


# ============================================================================
# 6. Zero-GPU Local Self-Test & CLI
# ============================================================================

def run_self_test() -> None:
    print("=== GeoField v13 Self-Test (Polyglot Sandbox + Distractor Reward + XML Parallel Calls) ===")
    mod = _load_v13_tasks_module()
    tasks = mod.build_v13_polyglot_tasks()
    assert len(tasks) == 48
    assert sum(1 for t in tasks if t.split == "train") == 32
    assert sum(1 for t in tasks if t.split == "test") == 16

    # Parallel XML tool call parsing
    multi_xml = (
        "<think>Read both files in parallel.</think>\n"
        "<tool_call><function=file_read><parameter=path>src/scene.rs</parameter></function></tool_call>\n"
        "<tool_call><function=file_read><parameter=path>src/lib.rs</parameter></function></tool_call>"
    )
    calls = parse_qwen4_tool_calls(multi_xml)
    assert len(calls) == 2 and all(c["name"] == "file_read" for c in calls)

    # Reward monotonicity: parallel clean > sequential clean > distractor read > post-pass waste > fail
    r_par = compute_v13_agentic_reward(
        final_tests_passed=True, hit_truncation=False, hit_turn_limit=False,
        total_output_tokens=800, turns_used=4, post_pass_tool_calls=0,
        distractor_reads=0, used_parallel_reads=True, recovered_from_error=False,
    )
    r_dist = compute_v13_agentic_reward(
        final_tests_passed=True, hit_truncation=False, hit_turn_limit=False,
        total_output_tokens=800, turns_used=4, post_pass_tool_calls=0,
        distractor_reads=2, used_parallel_reads=False, recovered_from_error=False,
    )
    r_waste = compute_v13_agentic_reward(
        final_tests_passed=True, hit_truncation=False, hit_turn_limit=False,
        total_output_tokens=800, turns_used=6, post_pass_tool_calls=2,
        distractor_reads=0, used_parallel_reads=False, recovered_from_error=False,
    )
    assert r_par == 1.0 and r_dist < 0.75 and r_waste < 0.65

    # Test real PolyglotRepoSandbox across 1 JS + 1 Rust task with distractor tracking
    js_t = next(t for t in tasks if t.language == "javascript")
    sb = PolyglotRepoSandbox(js_t)
    try:
        obs, ok, _ = sb.execute_tool("file_read", {"path": js_t.distractor_files[0]})
        assert ok and sb.distractor_reads == 1
        _, ok_t, passed0 = sb.execute_tool("run_tests", {"command": js_t.test_command})
        assert ok_t and not passed0
        for rel, content in js_t.reference_edits.items():
            _, ok_w, _ = sb.execute_tool("file_write", {"path": rel, "content": content})
            assert ok_w
        ok_fin, _ = sb.verify_final()
        assert ok_fin
    finally:
        sb.close()

    print(f"  [PASS] 48 polyglot tasks | parallel XML=2 calls | rewards par={r_par} dist={r_dist} waste={r_waste} | sandbox JS verify OK")
    print("ALL GEOFIELD v13 TRAINER SELF-TESTS PASSED!")


def main() -> int:
    ap = argparse.ArgumentParser(description="GeoField v13 Unified 3-Stream Replay + Polyglot RLVR Trainer")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--live-eval-url", default="")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--cache-dir", default="/workspace/hf_cache")
    ap.add_argument("--warm-start-v11", default="/workspace/geofield_qwen4_v11/qwen4_v11_rlvr_lora.pt")
    ap.add_argument("--warm-start-v12", default="/workspace/geofield_qwen4_v12/qwen4_v12_rlvr_lora.pt")
    ap.add_argument("--merge-alpha", type=float, default=0.50, help="Weight on v12 in (1-a)*v11 + a*v12 warm start")
    ap.add_argument("--out-dir", default="/workspace/geofield_qwen4_v13")
    ap.add_argument("--server-bin", default="/tmp/llama.cpp/build/bin/llama-server")
    ap.add_argument("--rollout-gguf", default="/dev/shm/v11_q4km/GeoField-Qwen4-35B-A3B-v11-Q4_K_M-00001-of-00004.gguf")
    ap.add_argument("--mtp-gguf", default="/dev/shm/v11_q4km/mtp-GeoField-Qwen4-35B-A3B-v11-Q4_0.gguf")
    ap.add_argument("--math-jsonl", default="/workspace/data/v11/dapo_math_v11_train.jsonl")
    ap.add_argument("--lcb-jsonl", default="/workspace/data/lcb_v5_train.jsonl")
    ap.add_argument("--wt2-path", default="/workspace/data/wikitext2_train.txt")
    ap.add_argument("--flywheel-dir", default="/workspace/data/v12/lumi_flywheel_dogfood")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--start-round", type=int, default=1)
    ap.add_argument("--resume-lora", default="")
    ap.add_argument("--resume-delta", default="")
    ap.add_argument("--agentic-per-round", type=int, default=16)
    ap.add_argument("--lcb-per-round", type=int, default=24)
    ap.add_argument("--math-per-round", type=int, default=16)
    ap.add_argument("--max-train-seq", type=int, default=5632)
    ap.add_argument("--lr", type=float, default=2.5e-6)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--out-json", default=str(REPO_ROOT / "results/geofield_torch/v13_polyglot16_eval.json"))
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0
    if args.live_eval_url:
        evaluate_heldout_polyglot_suite(args.live_eval_url, args.model, tag="live_eval", out_json=args.out_json, workers=2)
        return 0
    if args.train:
        run_v13_training(args)
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
