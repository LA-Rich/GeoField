"""GeoField v12 — Multi-Turn Agentic Coding + Execution-Verified Stopping RLVR on Qwen4-35B-A3B.

Warm-starts from GeoField v11 (`190`-target LoRA: 40 full-attn + 120 shared-expert + 30 GatedDeltaNet
`linear_attn.out_proj`, 22.61M params) and trains across 3 on-policy alternating rounds on 1× H200:

  Phase A (Native C++/CUDA `llama-server` on `GeoField-v11-Q4_K_M` + exact rank-64 delta GGUF LoRA):
    - Multi-Turn Agentic Repo Tasks (`32` train multi-file workspaces with `file_read`, `file_edit`,
      `file_write`, `run_tests`, up to 6 turns) graded by Execution-Verified Early-Stopping Reward:
        * `1.00`: tests pass cleanly AND model stops immediately after tests pass (`post_pass=0`)
        * `0.65–0.85`: tests pass but redundant post-pass tool calls or verbose bloat occurred
        * `0.00`: test fail, `finish=length` truncation, or hit max-turn limit without closing!
    - Hard `DAPO-Math-17k` & `LiveCodeBench v1–v5` Anti-Truncation Retention Tasks (4096-tok `<think>`
      with decisive-closure reward) so v12 preserves & lifts v11's Tier-1 `AIME` / `GPQA` / `LCB-v6`!
    - Held-Out `16`-Task Agentic Eval (`split="test"`, NEVER trained on!) run before Round 1 (`v11`
      baseline) and after Round 3 (`v12` final) for an exact apples-to-apples before/after delta!

  Phase B (Chunked-`lm_head` `5,632`-token Multi-Turn GRPO + Lumi Flywheel SFT + `WT2` KL Anchor):
    - Exact assistant-only token loss mask (`0.0` on system/user/`<tool_response>`, `1.0` on every
      assistant `<think>` + `<tool_call>` + final closing response).
    - Reuses v11's verified `256`-token chunked `lm_head` (`0.00e+00` error, flat `~76 GB` VRAM).
    - Mixes scrubbed Lumi flywheel trajectories (`data/lumi_flywheel_dogfood/sft_verified.jsonl`) as
      an auxiliary Sleep-Consolidation SFT anchor alongside `WikiText-2` KL anchoring (`kl=0.05`).
    - Saves persistent `qwen4_v12_rlvr_lora_round{1,2,3}.pt` + `qwen4_v12_rlvr_lora.pt` on `/workspace`!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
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

from geofield_torch.v12_agentic_tasks import AgenticRepoTask, build_v12_agentic_tasks


# ============================================================================
# 1. Native Qwen4 XML Tool Call Parser & Multi-File Agentic Sandbox
# ============================================================================

_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
_FN_RE = re.compile(r"<function=([^>\s]+)>", re.S)
_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.S)

LUMI_AGENT_SYSTEM_PROMPT = """You are GeoField v12, an expert software engineer operating inside the Lumi coding harness.
You have four native tools:
  - file_read(path): Read a file from the workspace.
  - file_edit(path, old_text, new_text): Replace an exact substring in a file.
  - file_write(path, content): Write or overwrite a file.
  - run_tests(command): Run the project's test command and inspect stdout/stderr + exit code.

Call tools using Qwen4 XML format:
<tool_call>
<function=TOOL_NAME>
<parameter=PARAM_NAME>VALUE</parameter>
</function>
</tool_call>

CRITICAL EFFICIENCY CONTRACT (Execution-Verified Early Stopping):
1. Think concisely between tool calls (`<think>...</think>`).
2. Read the relevant files, apply minimal surgical edits, and run `run_tests`.
3. If `run_tests` fails, diagnose the exact traceback and fix it in the next turn.
4. THE MOMENT `run_tests` exits with code 0 and all required tests pass, DO NOT run extra redundant sanity checks or extra tool calls — stop immediately and give a concise 2-sentence summary of the fix!
"""


def parse_qwen4_tool_calls(text: str) -> List[Dict[str, Any]]:
    """Parse native Qwen4 `<tool_call><function=...><parameter=...>` blocks (and JSON fallback)."""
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


class MultiFileRepoSandbox:
    """Isolated temporary workspace executing Lumi-style file & test tools safely."""

    def __init__(self, task: AgenticRepoTask):
        self.task = task
        self.root = Path(tempfile.mkdtemp(prefix=f"gf_v12_{task.task_id}_"))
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

    def execute_tool(self, name: str, args: Dict[str, Any]) -> Tuple[str, bool, bool]:
        """Returns (observation_text, tool_ok, tests_passed_now)."""
        try:
            if name == "file_read":
                p = self._safe_path(str(args.get("path", "")))
                if not p.is_file():
                    return f"ERROR: file not found: {args.get('path')}", False, False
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
                cmd = str(args.get("command") or self.task.test_command)
                # Restrict to safe python unittest commands inside sandbox
                if not cmd.strip().startswith(("python", "pytest")):
                    cmd = self.task.test_command
                proc = subprocess.run(
                    cmd,
                    shell=True,
                    cwd=str(self.root),
                    capture_output=True,
                    text=True,
                    timeout=12,
                )
                out = (proc.stdout + "\n" + proc.stderr).strip()[-3000:]
                return f"EXIT_CODE={proc.returncode}\n{out}", True, (proc.returncode == 0)

            return f"ERROR: unknown tool {name!r}", False, False
        except Exception as exc:
            return f"ERROR: {type(exc).__name__}: {exc}", False, False

    def verify_final(self) -> Tuple[bool, str]:
        for rel, content in self.task.hidden_test_files.items():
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
                timeout=12,
            )
            out = (proc.stdout + "\n" + proc.stderr).strip()[-1500:]
            return proc.returncode == 0, out
        except subprocess.TimeoutExpired:
            return False, "TIMEOUT: final test execution exceeded 12s"
        except Exception as exc:
            return False, f"ERROR: {type(exc).__name__}: {exc}"


# ============================================================================
# 2. Execution-Verified Early-Stopping Reward (GEAR_DEPTH + Interleaved Think)
# ============================================================================

def compute_v12_agentic_reward(
    *,
    final_tests_passed: bool,
    hit_truncation: bool,
    hit_turn_limit: bool,
    total_output_tokens: int,
    turns_used: int,
    post_pass_tool_calls: int,
    recovered_from_error: bool,
    malformed_tool_calls: int = 0,
) -> float:
    """Binary-anchored + execution-verified early-stopping reward in [0.0, 1.0]."""
    if not final_tests_passed or hit_truncation or hit_turn_limit:
        return 0.0

    reward = 1.0
    if post_pass_tool_calls > 0:
        reward -= min(0.35, 0.20 * post_pass_tool_calls)
    if malformed_tool_calls > 0:
        reward -= min(0.20, 0.10 * malformed_tool_calls)
    if total_output_tokens > 3600:
        reward -= 0.15
    elif total_output_tokens > 2200:
        reward -= 0.05
    if turns_used <= 4 and post_pass_tool_calls == 0:
        reward = min(1.0, reward + 0.05)
    if recovered_from_error and post_pass_tool_calls == 0:
        reward = min(1.0, reward + 0.05)
    return round(max(0.10, min(1.0, reward)), 4)


# ============================================================================
# 3. Lumi Flywheel Loader & Multi-Turn Token Mask Builder
# ============================================================================

def load_lumi_flywheel_sft_corpus(flywheel_dirs: List[str]) -> Dict[str, Any]:
    sft_rows: List[Dict[str, Any]] = []
    recovery_rows: List[Dict[str, Any]] = []
    seen_hashes: set[str] = set()

    for d in flywheel_dirs:
        root = Path(d)
        if not root.is_dir():
            continue
        sft_p = root / "sft_verified.jsonl"
        if sft_p.is_file():
            for line in sft_p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                h = obj.get("record_sha256") or str(len(sft_rows))
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                if obj.get("qwen4_text") or obj.get("messages"):
                    sft_rows.append(obj)
        rec_p = root / "recovery_pairs.jsonl"
        if rec_p.is_file():
            for line in rec_p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                recovery_rows.append(json.loads(line))

    return {
        "sft_count": len(sft_rows),
        "recovery_count": len(recovery_rows),
        "gold_count": sum(1 for r in sft_rows if r.get("verification_tier") == "gold_verified"),
        "sft_rows": sft_rows,
        "recovery_rows": recovery_rows,
    }


def build_multiturn_ids_and_assistant_mask(
    tokenizer: Any,
    messages: List[Dict[str, str]],
    max_seq: int = 5632,
) -> Tuple[List[int], List[float]]:
    """Build exact Qwen4 chat-formatted token IDs with mask=1.0 ONLY on assistant turns!

    System prompts, user prompts, and `<tool_response>` user observations get mask=0.0 so GRPO/SFT
    gradients update strictly on the model's `<think>`, `<tool_call>`, and final closing summary.
    """
    ids: List[int] = []
    mask: List[float] = []
    for m in messages:
        role = str(m.get("role") or "user")
        content = str(m.get("content") or "")
        hdr = f"<|im_start|>{role}\n"
        body = f"{content}<|im_end|>\n"
        hdr_ids = tokenizer.encode(hdr, add_special_tokens=False)
        body_ids = tokenizer.encode(body, add_special_tokens=False)
        ids.extend(hdr_ids)
        mask.extend([0.0] * len(hdr_ids))
        ids.extend(body_ids)
        mask.extend([1.0 if role == "assistant" else 0.0] * len(body_ids))
    if len(ids) > max_seq:
        ids = ids[:max_seq]
        mask = mask[:max_seq]
    return ids, mask


# ============================================================================
# 4. Multi-Turn Rollout Driver (Native C++/CUDA llama-server or MLX-VLM)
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


def run_agentic_rollout(
    server_url: str,
    model_id: str,
    task: AgenticRepoTask,
    *,
    temperature: float = 0.7,
    max_tokens_per_turn: int = 2048,
) -> Dict[str, Any]:
    """Run one complete multi-turn interleaved `<think>` + `<tool_call>` rollout inside MultiFileRepoSandbox."""
    sb = MultiFileRepoSandbox(task)
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": LUMI_AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": task.prompt},
    ]
    total_out_tok = 0
    saw_test_pass = False
    saw_test_fail = False
    post_pass_calls = 0
    malformed_calls = 0
    hit_truncation = False
    hit_turn_limit = True
    turns_used = 0
    t0 = time.perf_counter()

    try:
        for turn in range(1, task.max_turns + 1):
            turns_used = turn
            data = _post_chat_oai(
                server_url,
                model_id,
                messages,
                max_tokens=max_tokens_per_turn,
                temperature=temperature,
                enable_thinking=True,
            )
            ch = data["choices"][0]
            msg = ch["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            finish = ch.get("finish_reason", "")
            usage = data.get("usage") or {}
            total_out_tok += int(usage.get("completion_tokens", 0))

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
        reward = compute_v12_agentic_reward(
            final_tests_passed=final_passed,
            hit_truncation=hit_truncation,
            hit_turn_limit=hit_turn_limit,
            total_output_tokens=total_out_tok,
            turns_used=turns_used,
            post_pass_tool_calls=post_pass_calls,
            recovered_from_error=(saw_test_fail and final_passed),
            malformed_tool_calls=malformed_calls,
        )
        return {
            "task_id": task.task_id,
            "domain": "agentic",
            "final_passed": final_passed,
            "reward": reward,
            "turns_used": turns_used,
            "total_output_tokens": total_out_tok,
            "post_pass_tool_calls": post_pass_calls,
            "recovered_from_error": saw_test_fail and final_passed,
            "hit_truncation": hit_truncation,
            "hit_turn_limit": hit_turn_limit,
            "wall_s": round(time.perf_counter() - t0, 2),
            "messages": messages,
            "final_test_tail": final_out[-400:],
        }
    finally:
        sb.close()


def evaluate_heldout_agentic_suite(
    server_url: str,
    model_id: str,
    *,
    tag: str,
    out_json: str,
    workers: int = 4,
) -> Dict[str, Any]:
    """Evaluate all 16 held-out multi-file agentic test tasks (`split='test'`) at temp=0.0."""
    test_tasks = [t for t in build_v12_agentic_tasks() if t.split == "test"]
    t0 = time.time()

    def _one(task: AgenticRepoTask) -> Dict[str, Any]:
        r = run_agentic_rollout(server_url, model_id, task, temperature=0.0, max_tokens_per_turn=2048)
        r.pop("messages", None)
        return r

    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_one, test_tasks))

    n = len(results)
    passed = sum(1 for r in results if r["final_passed"])
    clean_stops = sum(
        1 for r in results
        if r["final_passed"] and r["post_pass_tool_calls"] == 0 and not r["hit_turn_limit"] and not r["hit_truncation"]
    )
    mean_rew = sum(r["reward"] for r in results) / max(1, n)
    tot_post_pass = sum(r["post_pass_tool_calls"] for r in results)
    avg_turns = sum(r["turns_used"] for r in results) / max(1, n)
    avg_tok = sum(r["total_output_tokens"] for r in results) / max(1, n)
    wall_s = round(time.time() - t0, 1)

    report = {
        "tag": tag,
        "total": n,
        "passed": passed,
        "pass_pct": round(100.0 * passed / max(1, n), 2),
        "clean_stops": clean_stops,
        "clean_stop_pct": round(100.0 * clean_stops / max(1, n), 2),
        "mean_stopping_reward": round(mean_rew, 4),
        "total_post_pass_calls": tot_post_pass,
        "avg_turns": round(avg_turns, 2),
        "avg_output_tokens": round(avg_tok, 1),
        "wall_s": wall_s,
        "details": results,
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[HELD-OUT AGENTIC SUITE 16: {tag}] pass={passed}/{n} ({report['pass_pct']}%) | "
        f"clean_stops={clean_stops}/{n} ({report['clean_stop_pct']}%) | mean_rew={report['mean_stopping_reward']:.4f} | "
        f"post_pass_calls={tot_post_pass} | avg_turns={report['avg_turns']} | wall={wall_s}s",
        flush=True,
    )
    return report


# ============================================================================
# 5. Full H200 Training Loop (3 On-Policy Rounds: Agentic + Math/Code Retention + Flywheel SFT)
# ============================================================================

def _launch_llama_server(
    server_bin: str,
    gguf_path: str,
    mtp_path: str,
    lora_gguf: Optional[str],
    port: int,
    parallel: int = 8,
) -> subprocess.Popen:
    subprocess.run(["pkill", "-x", "llama-server"], stderr=subprocess.DEVNULL)
    time.sleep(1.0)
    cmd = [
        server_bin,
        "-m", gguf_path,
        "-md", mtp_path,
        "--spec-draft-n-max", "4",
        "--spec-draft-n-min", "1",
        "-ngl", "99",
        "-fa", "on",
        "-c", str(16384 * parallel),
        "--parallel", str(parallel),
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    if lora_gguf and os.path.exists(lora_gguf):
        cmd.extend(["--lora", lora_gguf])

    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{os.path.dirname(server_bin)}:{env.get('LD_LIBRARY_PATH', '')}"
    log_f = open(f"/tmp/srv_v12_p{port}.log", "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    for _ in range(90):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if b'"ok"' in r.read():
                    return proc
        except Exception:
            time.sleep(1.0)
    proc.kill()
    raise RuntimeError(f"llama-server failed to start on port {port}; check /tmp/srv_v12_p{port}.log")


def run_v12_training(args: argparse.Namespace) -> None:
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
        verify_v11_coding,
        verify_v11_math,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    v11_base_sd = torch.load(args.warm_start, map_location="cpu", weights_only=False)["state_dict"]
    all_agentic = build_v12_agentic_tasks()
    train_agentic = [t for t in all_agentic if t.split == "train"]
    print(f"Loaded {len(train_agentic)} train & {len(all_agentic)-len(train_agentic)} held-out test agentic tasks.", flush=True)

    # Load DAPO-Math-17k & LiveCodeBench v1-v5 retention pools from persistent volume
    math_pool = [json.loads(l) for l in open(args.math_jsonl) if l.strip()] if os.path.exists(args.math_jsonl) else []
    lcb_pool = load_lcb_jsonl(args.lcb_jsonl, args.lcb_jsonl) if os.path.exists(args.lcb_jsonl) else []
    fw = load_lumi_flywheel_sft_corpus([args.flywheel_dir]) if args.flywheel_dir else {"sft_rows": []}
    fw_rows = fw.get("sft_rows", [])
    print(f"Retention pools: math={len(math_pool)}, lcb={len(lcb_pool)}, lumi_flywheel_sft={len(fw_rows)}", flush=True)

    # Baseline held-out 16-task Agentic eval on GeoField v11 BEFORE training (reuse if resuming!)
    server_url = f"http://127.0.0.1:{args.port}/v1"
    base_json = out_dir / "agentic16_eval_v11_baseline.json"
    if args.start_round > 1 and base_json.is_file():
        base_agentic = json.loads(base_json.read_text(encoding="utf-8"))
        print(f"Resuming at Round {args.start_round}/{args.rounds}; loaded existing baseline: pass={base_agentic['pass_pct']}% clean_stops={base_agentic['clean_stop_pct']}%", flush=True)
    else:
        proc = _launch_llama_server(args.server_bin, args.rollout_gguf, args.mtp_gguf, None, args.port, parallel=8)
        try:
            base_agentic = evaluate_heldout_agentic_suite(
                server_url, "qwen4", tag="geofield_v11_baseline_agentic16",
                out_json=str(base_json), workers=8,
            )
        finally:
            proc.kill()
            subprocess.run(["pkill", "-x", "llama-server"], stderr=subprocess.DEVNULL)
            time.sleep(2.0)

    rng = random.Random(20261221 + (args.start_round - 1) * 997)
    cur_lora_pt = args.resume_lora if (args.start_round > 1 and args.resume_lora) else args.warm_start
    delta_gguf_path: Optional[str] = args.resume_delta if (args.start_round > 1 and args.resume_delta) else None
    tot_updates = 0
    round_summaries: List[Dict[str, Any]] = []

    for r_idx in range(args.start_round, args.rounds + 1):
        print(f"\n================ ROUND {r_idx}/{args.rounds} ================", flush=True)
        # ---------------- PHASE A: Native C++/CUDA Multi-Turn Rollouts ----------------
        t_ro = time.time()
        proc = _launch_llama_server(args.server_bin, args.rollout_gguf, args.mtp_gguf, delta_gguf_path, args.port, parallel=8)
        dapo_groups: List[Dict[str, Any]] = []
        n_trunc = 0
        n_post_pass_seen = 0
        try:
            ag_slice = rng.sample(train_agentic, min(args.agentic_per_round, len(train_agentic)))
            m_slice = rng.sample(math_pool, min(args.math_per_round, len(math_pool))) if math_pool else []
            c_slice = rng.sample(lcb_pool, min(args.lcb_per_round, len(lcb_pool))) if lcb_pool else []

            def _roll_agentic_group(task: AgenticRepoTask) -> Optional[Dict[str, Any]]:
                nonlocal n_trunc, n_post_pass_seen
                train_task = AgenticRepoTask(
                    task_id=task.task_id, split=task.split, category=task.category,
                    prompt=task.prompt, files=task.files, test_command=task.test_command,
                    reference_files=task.reference_files, hidden_test_files=task.hidden_test_files,
                    max_turns=8,
                )
                rolls = [
                    run_agentic_rollout(server_url, "qwen4", train_task, temperature=0.75, max_tokens_per_turn=2048)
                    for _ in range(4)
                ]
                rews = [r["reward"] for r in rolls]
                n_trunc += sum(1 for r in rolls if r["hit_truncation"])
                n_post_pass_seen += sum(r["post_pass_tool_calls"] for r in rolls)
                if max(rews) - min(rews) < 0.05:
                    return None
                return {"domain": "agentic", "task_id": task.task_id, "rollouts": rolls}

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
                ag_res = list(ex.map(_roll_agentic_group, ag_slice))
                single_res = list(ex.map(_roll_single_group, [("math", x) for x in m_slice] + [("lcb", x) for x in c_slice]))

            for g in ag_res + single_res:
                if g is not None:
                    dapo_groups.append(g)
        finally:
            proc.kill()
            subprocess.run(["pkill", "-x", "llama-server"], stderr=subprocess.DEVNULL)
            time.sleep(2.0)

        ro_s = round(time.time() - t_ro, 1)
        n_ag_g = sum(1 for g in dapo_groups if g["domain"] == "agentic")
        n_m_g = sum(1 for g in dapo_groups if g["domain"] == "math")
        n_c_g = sum(1 for g in dapo_groups if g["domain"] == "lcb")
        print(
            f"  Round {r_idx} Phase A done in {ro_s}s: {len(dapo_groups)} mixed DAPO groups "
            f"(agentic={n_ag_g}, math={n_m_g}, lcb={n_c_g}) | trunc={n_trunc}, post_pass={n_post_pass_seen}",
            flush=True,
        )

        # ---------------- PHASE B: Chunked-lm_head 5.6K Multi-Turn GRPO + Lumi SFT ----------------
        t_tr = time.time()
        model, tokenizer, _vram = load_qwen4_35b(args.model, args.cache_dir, offload_ngram=True)
        device = next(model.parameters()).device
        v11_info = attach_qwen4_v11_lora(model, r=32, alpha=64.0)
        load_info = load_v11_lora_weights_partial(model, cur_lora_pt)
        print(f"  Attached v12 LoRA: {v11_info['counts']} ({v11_info['trainable_params']:,} params) | loaded={load_info}", flush=True)

        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        input_grad_hook = model.get_input_embeddings().register_forward_hook(lambda m, inp, out: out.requires_grad_(True))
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
        dapo_groups.sort(key=lambda g: max(x["reward"] for x in g["rollouts"]) - min(x["reward"] for x in g["rollouts"]), reverse=True)
        try:
            for g_idx, grp in enumerate(dapo_groups, 1):
                rews = [float(r["reward"]) for r in grp["rollouts"]]
                mean_r = sum(rews) / len(rews)
                std_r = max(0.05, math.sqrt(sum((x - mean_r) ** 2 for x in rews) / len(rews)))
                advs = [(x - mean_r) / std_r for x in rews]

                tok_rolls = []
                model.eval()
                for ro, adv in zip(grp["rollouts"], advs):
                    if abs(adv) < 0.05:
                        continue
                    ids, mask = build_multiturn_ids_and_assistant_mask(tokenizer, ro["messages"], max_seq=args.max_train_seq)
                    if sum(mask[1:]) < 8:
                        continue
                    ref_lp = chunked_ref_logprobs(model, ids, chunk_size=256)
                    tok_rolls.append((ids, mask, ref_lp, adv))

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

                # Lumi Flywheel Sleep-Consolidation SFT anchor (every 4th group)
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

        # Save persistent round checkpoint on /workspace!
        r_ckpt = str(out_dir / f"qwen4_v12_rlvr_lora_round{r_idx}.pt")
        info = save_bf16_lora(model, r_ckpt, meta={"r": 32, "alpha": 64.0, "version": "v12", "round": r_idx})
        cur_lora_pt = r_ckpt
        print(f"  [CKPT] Saved Round {r_idx} LoRA: {info}", flush=True)

        # Export exact 190-target rank-64 delta GGUF LoRA against v11 base for next round / final eval!
        delta_gguf_path = f"/tmp/v12_r{r_idx}_delta.gguf"
        sync_info = export_v11_delta_lora_gguf(model, v11_base_sd, delta_gguf_path, r=32, alpha=64.0)
        print(f"  [SYNC #{r_idx}] Exported exact v12-v11 delta GGUF: {sync_info}", flush=True)

        del model, opt
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        tr_s = round(time.time() - t_tr, 1)
        round_summaries.append({
            "round": r_idx,
            "groups": len(dapo_groups),
            "agentic_groups": n_ag_g,
            "math_groups": n_m_g,
            "lcb_groups": n_c_g,
            "updates": upd_r,
            "trunc": n_trunc,
            "post_pass_seen": n_post_pass_seen,
            "rollout_s": ro_s,
            "train_s": tr_s,
            "kl_end": round(kl_end, 4),
        })

    # Copy final round checkpoint -> qwen4_v12_rlvr_lora.pt
    final_pt = str(out_dir / "qwen4_v12_rlvr_lora.pt")
    shutil.copy2(cur_lora_pt, final_pt)
    print(f"Saved FINAL GeoField v12 190-target LoRA: {final_pt}", flush=True)

    # Final Held-Out 16-Task Agentic Eval on GeoField v12!
    proc = _launch_llama_server(args.server_bin, args.rollout_gguf, args.mtp_gguf, delta_gguf_path, args.port, parallel=8)
    try:
        final_agentic = evaluate_heldout_agentic_suite(
            server_url, "qwen4", tag="geofield_v12_final_agentic16",
            out_json=str(out_dir / "agentic16_eval_v12_final.json"), workers=8,
        )
    finally:
        proc.kill()
        subprocess.run(["pkill", "-x", "llama-server"], stderr=subprocess.DEVNULL)

    summary = {
        "model": args.model,
        "warm_start_lora": args.warm_start,
        "rounds": args.rounds,
        "total_updates": tot_updates,
        "elapsed_s": round(time.time() - t_start, 1),
        "v11_baseline_agentic16": {k: v for k, v in base_agentic.items() if k != "details"},
        "v12_final_agentic16": {k: v for k, v in final_agentic.items() if k != "details"},
        "round_summaries": round_summaries,
    }
    (out_dir / "qwen4_v12_train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== GEOFIELD v12 TRAINING COMPLETE! Saved {out_dir / 'qwen4_v12_train_summary.json'} ===", flush=True)


# ============================================================================
# 6. Local Zero-GPU Self-Test & CLI
# ============================================================================

def run_self_test() -> None:
    print("=== GeoField v12 Self-Test (48-Task Suite + Tool Parser + Mask + Stopping Reward + Flywheel) ===")
    tasks = build_v12_agentic_tasks()
    n_tr = sum(1 for t in tasks if t.split == "train")
    n_te = sum(1 for t in tasks if t.split == "test")
    assert len(tasks) == 48 and n_tr == 32 and n_te == 16

    # Verify XML parser
    calls = parse_qwen4_tool_calls(
        "<think>Check mem.py</think>\n<tool_call>\n<function=file_edit>\n"
        "<parameter=path>mem.py</parameter>\n<parameter=old_text>a</parameter>\n<parameter=new_text>b</parameter>\n</function>\n</tool_call>"
    )
    assert len(calls) == 1 and calls[0]["name"] == "file_edit"

    # Verify reward ordering
    r_clean = compute_v12_agentic_reward(
        final_tests_passed=True, hit_truncation=False, hit_turn_limit=False,
        total_output_tokens=900, turns_used=3, post_pass_tool_calls=0, recovered_from_error=True,
    )
    r_waste = compute_v12_agentic_reward(
        final_tests_passed=True, hit_truncation=False, hit_turn_limit=False,
        total_output_tokens=900, turns_used=5, post_pass_tool_calls=2, recovered_from_error=True,
    )
    r_fail = compute_v12_agentic_reward(
        final_tests_passed=True, hit_truncation=False, hit_turn_limit=True,
        total_output_tokens=900, turns_used=6, post_pass_tool_calls=0, recovered_from_error=False,
    )
    assert r_clean == 1.0 and r_waste < 0.70 and r_fail == 0.0

    # Verify assistant-only token mask using mock byte tokenizer
    class _MockTok:
        def encode(self, s: str, add_special_tokens: bool = False) -> List[int]:
            return list(s.encode("utf-8"))

    ids, mask = build_multiturn_ids_and_assistant_mask(
        _MockTok(),
        [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "USR"},
            {"role": "assistant", "content": "<think>T</think>CALL"},
            {"role": "user", "content": "<tool_response>OBS</tool_response>"},
            {"role": "assistant", "content": "DONE"},
        ],
    )
    assert len(ids) == len(mask) and sum(mask) > 0 and mask[0] == 0.0 and mask[-1] == 1.0

    fw = load_lumi_flywheel_sft_corpus([str(REPO_ROOT / "data/lumi_flywheel_dogfood")])
    print(f"  [PASS] 48 tasks ({n_tr} train / {n_te} test) | mask_asst_toks={int(sum(mask))}/{len(ids)} | flywheel_sft={fw['sft_count']}")
    print("ALL GEOFIELD v12 TRAINER SELF-TESTS PASSED!")


def main() -> int:
    ap = argparse.ArgumentParser(description="GeoField v12 Multi-Turn Agentic RLVR Trainer & Evaluator")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--live-eval-url", default="")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--cache-dir", default="/workspace/hf_cache")
    ap.add_argument("--warm-start", default="/workspace/geofield_qwen4_v11/qwen4_v11_rlvr_lora.pt")
    ap.add_argument("--out-dir", default="/workspace/geofield_qwen4_v12")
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
    ap.add_argument("--agentic-per-round", type=int, default=20)
    ap.add_argument("--math-per-round", type=int, default=8)
    ap.add_argument("--lcb-per-round", type=int, default=8)
    ap.add_argument("--max-train-seq", type=int, default=5632)
    ap.add_argument("--lr", type=float, default=3.0e-6)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--out-json", default=str(REPO_ROOT / "results/geofield_torch/v12_agentic16_eval.json"))
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0
    if args.live_eval_url:
        evaluate_heldout_agentic_suite(args.live_eval_url, args.model, tag="live_eval", out_json=args.out_json, workers=2)
        return 0
    if args.train:
        run_v12_training(args)
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
