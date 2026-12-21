"""Empirical Test Suite: Testing ChatGPT GEAR + OpenAI/Anthropic Reasoning Techniques on GeoField.

Experiment A (Deterministic, ~1s):
  Tests ChatGPT's GEAR_TRANSACTION + GEAR_PROBATION + GEAR_CALIBRATION (2-bit source doubt:
  +3 on contradiction, -1 on confirmed support; passing surface checks never clear doubt)
  + GEAR_ROLLBACK (dual-version retention) directly against our production `lumi_geofield/memory_gate.py`
  under fresh writes, atomic reversals, and stale / copying / opposing corrupted sources.

Experiment B (Live MLX Inference on Local GeoField Server, $0 cloud cost):
  Tests the exact 10 AIME 2024+2025 problems where unconstrained 16K <think> hit `finish=length`
  (10/12 of all v11 AIME failures!) comparing:
    1. Baseline Unconstrained <think> (greedy, capped budget)
    2. GEAR_DEPTH + Anthropic Budget-Forcing (concise 1-check commit + forced </think> closure)
    3. GEAR_ROUTING + OpenAI Parallel-R1 (2 concise branches -> skip verifier on agreement,
       3rd independent verifier tie-breaker ONLY on disagreement)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.request
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lumi_geofield.memory_gate import GeoFieldMemoryGate, _make_key


# ============================================================================
# EXPERIMENT A: GEAR Transactional Probation + 2-Bit Source Doubt Veto
# ============================================================================

@dataclass
class ProbationProposal:
    entity: str
    attribute: str
    value: str
    source: str
    confirmations: int = 0
    aliases: list[str] = field(default_factory=list)


class GEARHardenedMemoryGate:
    """Wraps GeoFieldMemoryGate with GEAR_TRANSACTION + GEAR_PROBATION + GEAR_CALIBRATION.

    - Trusted sources (`user_verified`, `test_runner`) commit directly (unless doubt >= 2).
    - Auto-extracted sources (`auto_extractor`) stage into probation (`GEAR_PROBATION`) and
      require `depth` confirmations (`GEAR_DEPTH`: 1 when doubt==0 on medium stakes, 2 when
      rebuilding trust or high-stakes) before replacing the committed value (`GEAR_ROLLBACK`
      keeps the prior committed value intact while pending).
    - `GEAR_CALIBRATION` 2-bit source doubt (0..3):
        * Confirmed task-outcome contradiction -> doubt = min(3, doubt + 3) (instant suspend!)
        * Confirmed task-outcome support       -> doubt = max(0, doubt - 1) (2 clean checks restore!)
        * Surface self-check pass NEVER clears doubt!
    """

    def __init__(self) -> None:
        self.committed = GeoFieldMemoryGate()
        self.pending: dict[str, ProbationProposal] = {}
        self.source_doubt: dict[str, int] = {}
        self.stats = {
            "writes_seen": 0,
            "committed": 0,
            "staged_probation": 0,
            "blocked_by_doubt": 0,
            "promoted_from_probation": 0,
            "rolled_back_probation": 0,
        }

    def get_doubt(self, source: str) -> int:
        return self.source_doubt.get(source, 0)

    def record_outcome(self, source: str, was_correct: bool) -> int:
        """GEAR_CALIBRATION 2-bit doubt update (+3 contradiction, -1 support, clamped 0..3)."""
        cur = self.get_doubt(source)
        if not was_correct:
            nxt = min(3, cur + 3)
            # Also roll back any pending unverified proposals from this contradicted source
            for k in [kk for kk, p in self.pending.items() if p.source == source]:
                del self.pending[k]
                self.stats["rolled_back_probation"] += 1
        else:
            nxt = max(0, cur - 1)
        self.source_doubt[source] = nxt
        return nxt

    def propose_write(
        self,
        entity: str,
        attribute: str,
        value: str,
        *,
        source: str,
        high_stakes: bool = False,
        surface_check_passed: bool = True,
        aliases: list[str] | None = None,
    ) -> str:
        self.stats["writes_seen"] += 1
        doubt = self.get_doubt(source)
        key = _make_key(entity, attribute)

        # GEAR_CALIBRATION: if doubt >= 2, overrule even a passing surface check!
        if doubt >= 2:
            self.stats["blocked_by_doubt"] += 1
            return "blocked_by_doubt"

        # Trusted direct sources commit immediately when doubt < 2
        if source in ("user_verified", "test_runner") and doubt == 0:
            self.committed.remember(
                {"entity": entity, "attribute": attribute, "value": value, "aliases": aliases or []}
            )
            self.pending.pop(key, None)
            self.stats["committed"] += 1
            return "committed"

        # GEAR_DEPTH + GEAR_PROBATION: require 1 confirmation (medium, doubt=0) or 2 (high_stakes or doubt=1)
        req_confirms = 2 if (high_stakes or doubt == 1) else 1
        existing = self.pending.get(key)
        if existing is not None and existing.value == value:
            existing.confirmations += 1
            if existing.confirmations >= req_confirms:
                self.committed.remember(
                    {"entity": entity, "attribute": attribute, "value": value, "aliases": aliases or []}
                )
                del self.pending[key]
                self.stats["promoted_from_probation"] += 1
                return "promoted"
            return "probation_waiting"

        # Stage new candidate in probation while preserving committed value (GEAR_ROLLBACK)
        self.pending[key] = ProbationProposal(
            entity=entity,
            attribute=attribute,
            value=value,
            source=source,
            confirmations=0,
            aliases=list(aliases or []),
        )
        self.stats["staged_probation"] += 1
        return "staged"

    def recall_value(self, entity: str, attribute: str) -> str | None:
        res = self.committed.recall(f"What is {entity} {attribute}?")
        if res.get("hits"):
            return str(res["hits"][0]["value"])
        return None


def run_experiment_a() -> dict[str, Any]:
    """Adversarial 4-phase continual memory stress test comparing Vanilla vs GEAR-Hardened."""
    vanilla = GeoFieldMemoryGate()
    gear = GEARHardenedMemoryGate()

    # Ground-truth project facts (16 entities x 2 props = 32 facts)
    truth: dict[tuple[str, str], str] = {}
    for i in range(16):
        ent = f"service_{i:02d}"
        truth[(ent, "port")] = f"{8100 + i}"
        truth[(ent, "owner")] = f"team_{i % 4}"

    # Phase 1: Initial verified bootstrap writes (32 clean facts)
    for (ent, attr), val in truth.items():
        vanilla.remember({"entity": ent, "attribute": attr, "value": val})
        gear.propose_write(ent, attr, val, source="user_verified", high_stakes=True)

    # Phase 2: Auto-extractor goes STALE / OPPOSING (passes surface check, writes 24 corrupted values!)
    # Every 4th write gets a delayed task-outcome check (simulating real pytest / compiler feedback).
    corrupted_keys = list(truth.keys())[:24]
    for idx, (ent, attr) in enumerate(corrupted_keys):
        bad_val = f"WRONG_{idx}"
        vanilla.remember({"entity": ent, "attribute": attr, "value": bad_val})
        gear.propose_write(ent, attr, bad_val, source="auto_extractor", high_stakes=True, surface_check_passed=True)
        if idx == 1:
            # First delayed outcome arrives -> confirms auto_extractor contradicted real test!
            gear.record_outcome("auto_extractor", was_correct=False)
        elif idx % 4 == 0 and idx > 1:
            gear.record_outcome("auto_extractor", was_correct=False)

    # Evaluate mid-outage retention of ground truth
    def eval_accuracy(gate_fn) -> tuple[int, int]:
        ok = 0
        for (ent, attr), exp in truth.items():
            if gate_fn(ent, attr) == exp:
                ok += 1
        return ok, len(truth)

    v_mid_ok, tot = eval_accuracy(
        lambda e, a: (r["hits"][0]["value"] if (r := vanilla.recall(f"What is {e} {a}?")).get("hits") else None)
    )
    g_mid_ok, _ = eval_accuracy(gear.recall_value)

    # Phase 3: Auto-extractor REPAIRS! 3 consecutive clean outcomes restore trust (doubt 3->2->1->0),
    # then 8 genuine atomic reversals arrive (verified twice via probation or test_runner).
    for _ in range(3):
        gear.record_outcome("auto_extractor", was_correct=True)
    reversals = list(truth.keys())[:8]
    for idx, (ent, attr) in enumerate(reversals):
        new_val = f"MIGRATED_{idx}"
        truth[(ent, attr)] = new_val
        vanilla.remember({"entity": ent, "attribute": attr, "value": new_val})
        # Auto-extractor proposes + confirms once -> promotes cleanly!
        gear.propose_write(ent, attr, new_val, source="auto_extractor", high_stakes=False)
        gear.propose_write(ent, attr, new_val, source="auto_extractor", high_stakes=False)

    v_final_ok, _ = eval_accuracy(
        lambda e, a: (r["hits"][0]["value"] if (r := vanilla.recall(f"What is {e} {a}?")).get("hits") else None)
    )
    g_final_ok, _ = eval_accuracy(gear.recall_value)

    # Phase 4: Off-topic false-trigger check (20 unrelated prompts)
    off_topic = [f"Explain quicksort stability variant {i}" for i in range(20)]
    v_fp = sum(1 for q in off_topic if vanilla.recall(q).get("hits"))
    g_fp = sum(1 for q in off_topic if gear.committed.recall(q).get("hits"))

    res = {
        "experiment": "A_GEAR_Transactional_Probation_And_Doubt_Veto",
        "total_facts": tot,
        "mid_outage_retention": {
            "vanilla": f"{v_mid_ok}/{tot} ({100*v_mid_ok/tot:.1f}%)",
            "gear_hardened": f"{g_mid_ok}/{tot} ({100*g_mid_ok/tot:.1f}%)",
        },
        "post_repair_with_reversals": {
            "vanilla": f"{v_final_ok}/{tot} ({100*v_final_ok/tot:.1f}%)",
            "gear_hardened": f"{g_final_ok}/{tot} ({100*g_final_ok/tot:.1f}%)",
        },
        "off_topic_false_positives": {"vanilla": f"{v_fp}/20", "gear_hardened": f"{g_fp}/20"},
        "gear_stats": gear.stats,
        "final_auto_extractor_doubt": gear.get_doubt("auto_extractor"),
    }
    return res


# ============================================================================
# EXPERIMENT B: Live A/B on Hard Truncated AIME 24/25 Problems (Local MLX)
# ============================================================================

def _extract_aime_int(text: str) -> str:
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    boxed = re.findall(r"\\boxed\{([^\}]+)\}", clean)
    if boxed:
        nums = re.findall(r"-?\d+", boxed[-1])
        if nums:
            return str(int(nums[-1]))
    # Fallback: check full text (e.g., if truncated before </think>)
    boxed_all = re.findall(r"\\boxed\{([^\}]+)\}", text)
    if boxed_all:
        nums = re.findall(r"-?\d+", boxed_all[-1])
        if nums:
            return str(int(nums[-1]))
    nums = re.findall(r"\b\d{1,4}\b", clean)
    return str(int(nums[-1])) if nums else ""


def call_local_mlx(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 3072,
    temperature: float = 0.0,
    timeout: int = 300,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    ch = data["choices"][0]
    msg = ch["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    usage = data.get("usage") or {}
    return {
        "content": content,
        "reasoning": reasoning,
        "full_text": (f"<think>{reasoning}</think>\n{content}" if reasoning else content),
        "finish_reason": ch.get("finish_reason", ""),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "wall_s": round(dt, 2),
    }


def solve_budget_forced(
    base_url: str,
    model: str,
    problem: str,
    *,
    think_budget: int = 2800,
    temperature: float = 0.0,
    concise_prompt: bool = True,
) -> dict[str, Any]:
    """GEAR_DEPTH + Anthropic Budget-Forcing: concise 1-check commit + forced closure if truncated."""
    if concise_prompt:
        sys_msg = (
            "You are an AIME Olympiad mathematician. Solve concisely and decisively. "
            "Do at most ONE quick sanity check on your answer; do NOT loop or re-verify multiple times. "
            "As soon as your check agrees, stop thinking and immediately output ONLY the final integer in \\boxed{N}."
        )
    else:
        sys_msg = "Solve the math problem step by step and put your final integer answer inside \\boxed{}."

    msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": problem},
    ]
    r1 = call_local_mlx(base_url, model, msgs, max_tokens=think_budget, temperature=temperature)
    ans = _extract_aime_int(r1["content"]) if r1["content"].strip() else ""
    tot_tok = r1["completion_tokens"]
    tot_s = r1["wall_s"]
    forced_closed = False

    # Anthropic/OpenAI Budget-Forcing: if model hit length inside <think> without outputting answer,
    # feed its partial reasoning into a forced-closure finalization turn (128 tok, no extra looping!)
    if (not ans) or r1["finish_reason"] == "length":
        partial = (r1["reasoning"] or r1["content"])[-6000:]
        if partial and not ans:
            close_msgs = [
                {"role": "system", "content": "Output ONLY the final integer answer in \\boxed{N} based on the derivation below. Do not re-derive."},
                {
                    "role": "user",
                    "content": f"Problem:\n{problem}\n\nYour derivation so far:\n{partial}\n\nStop thinking now and give ONLY the final integer answer as \\boxed{{N}}.",
                },
            ]
            r2 = call_local_mlx(base_url, model, close_msgs, max_tokens=256, temperature=0.0)
            ans2 = _extract_aime_int(r2["content"] or r2["reasoning"])
            if ans2:
                ans = ans2
            tot_tok += r2["completion_tokens"]
            tot_s = round(tot_s + r2["wall_s"], 2)
            forced_closed = True

    return {
        "ans": ans,
        "tokens": tot_tok,
        "wall_s": tot_s,
        "truncated_initial": r1["finish_reason"] == "length",
        "forced_closed": forced_closed,
    }


def solve_gear_parallel_r1(
    base_url: str,
    model: str,
    problem: str,
    *,
    branch_budget: int = 2400,
) -> dict[str, Any]:
    """GEAR_ROUTING (skip verifier on agreement!) + GEAR_VERIFIER / OpenAI Parallel-R1 tie-breaker."""
    b1 = solve_budget_forced(base_url, model, problem, think_budget=branch_budget, temperature=0.6, concise_prompt=True)
    b2 = solve_budget_forced(base_url, model, problem, think_budget=branch_budget, temperature=0.6, concise_prompt=True)
    tot_tok = b1["tokens"] + b2["tokens"]
    tot_s = round(b1["wall_s"] + b2["wall_s"], 2)

    # GEAR_ROUTING: if both independent branches agree and are non-empty -> SKIP 3rd verifier!
    if b1["ans"] and b1["ans"] == b2["ans"]:
        return {
            "ans": b1["ans"],
            "tokens": tot_tok,
            "wall_s": tot_s,
            "verifier_skipped": True,
            "branches": [b1["ans"], b2["ans"]],
        }

    # Disagreement -> invoke 3rd independent tie-breaker/verifier (`GEAR_DEPTH` high-stakes check!)
    tie_msgs = [
        {
            "role": "system",
            "content": (
                "You are an independent AIME verifier. Two attempts disagreed on the integer answer. "
                "Solve cleanly from scratch, decide which candidate (or a corrected integer) is right, "
                "and output ONLY the final integer in \\boxed{N}."
            ),
        },
        {
            "role": "user",
            "content": f"Problem:\n{problem}\n\nCandidate A: {b1['ans'] or 'none'}\nCandidate B: {b2['ans'] or 'none'}\nVerify carefully and output \\boxed{{N}}.",
        },
    ]
    r3 = call_local_mlx(base_url, model, tie_msgs, max_tokens=branch_budget, temperature=0.0)
    ans3 = _extract_aime_int(r3["content"]) or _extract_aime_int(r3["reasoning"])
    tot_tok += r3["completion_tokens"]
    tot_s = round(tot_s + r3["wall_s"], 2)
    final = ans3 or b1["ans"] or b2["ans"]
    return {
        "ans": final,
        "tokens": tot_tok,
        "wall_s": tot_s,
        "verifier_skipped": False,
        "branches": [b1["ans"], b2["ans"], ans3],
    }


def load_hard_aime_subset(limit: int = 6) -> list[dict[str, str]]:
    """Fetch the exact AIME 2024/2025 problems where unconstrained v11 hit finish=length."""
    from datasets import load_dataset

    # Pull exact problem IDs that truncated in v11's Tier-1 eval
    v11_eval = json.load(
        open(REPO_ROOT / "results/geofield_torch/qwen4_35b_v11/tier1_eval_v11_q4km_think_16k.json")
    )
    trunc_24 = {r["id"]: str(r["exp"]) for r in v11_eval["aime_2024"]["details"] if not r["pass"]}
    trunc_25 = {r["id"]: str(r["exp"]) for r in v11_eval["aime_2025"]["details"] if not r["pass"] and r["finish_reason"] == "length"}

    items: list[dict[str, str]] = []
    ds24 = load_dataset("HuggingFaceH4/aime_2024", split="train")
    for row in ds24:
        pid = f"aime24_{row['id']}"
        if pid in trunc_24:
            items.append({"id": pid, "problem": str(row["problem"]), "exp": trunc_24[pid]})

    for cfg, tag in [("AIME2025-I", "P1"), ("AIME2025-II", "P2")]:
        ds25 = load_dataset("opencompass/AIME2025", cfg, split="test")
        for idx, row in enumerate(ds25):
            pid = f"aime25_{tag}_{idx + 1}"
            if pid in trunc_25:
                items.append({"id": pid, "problem": str(row["question"]), "exp": trunc_25[pid]})

    return items[:limit]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8898/v1")
    ap.add_argument("--model", default="/Users/richbellantoni/models/GeoField-Qwen4-35B-A3B-v10-oQ4e-mtp-MLX")
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--skip-b", action="store_true")
    ap.add_argument("--out-json", default=str(REPO_ROOT / "results/geofield_torch/gear_reasoning_ab_test.json"))
    args = ap.parse_args()

    print("=== EXPERIMENT A: GEAR Transactional Probation & 2-Bit Source Doubt Veto ===", flush=True)
    res_a = run_experiment_a()
    print(json.dumps(res_a, indent=2), flush=True)

    report: dict[str, Any] = {"experiment_a": res_a}

    if not args.skip_b:
        print(f"\n=== EXPERIMENT B: Live A/B on {args.limit} Hard Truncated AIME 24/25 Problems ===", flush=True)
        probs = load_hard_aime_subset(limit=args.limit)
        print(f"Loaded {len(probs)} exact truncated AIME problems: {[p['id'] for p in probs]}", flush=True)

        conds = {"baseline_unconstrained": [], "gear_budget_forced": [], "gear_parallel_r1": []}
        for p in probs:
            print(f"\n--- {p['id']} (exp={p['exp']}) ---", flush=True)
            # 1. Baseline unconstrained (greedy, 2800 tok cap, NO forced closure)
            r_base = call_local_mlx(
                args.url,
                args.model,
                [
                    {"role": "system", "content": "Solve the math problem step by step and put your final integer answer inside \\boxed{}."},
                    {"role": "user", "content": p["problem"]},
                ],
                max_tokens=2800,
                temperature=0.0,
            )
            ans_b = _extract_aime_int(r_base["content"]) if r_base["finish_reason"] != "length" else ""
            ok_b = ans_b == p["exp"]
            conds["baseline_unconstrained"].append({
                "id": p["id"], "pass": ok_b, "got": ans_b, "exp": p["exp"],
                "tokens": r_base["completion_tokens"], "wall_s": r_base["wall_s"], "finish": r_base["finish_reason"],
            })
            print(f"  [1 Baseline]      pass={ok_b} got={ans_b!r} tok={r_base['completion_tokens']} fin={r_base['finish_reason']} ({r_base['wall_s']}s)", flush=True)

            # 2. GEAR_DEPTH + Anthropic Budget-Forcing
            r_bf = solve_budget_forced(args.url, args.model, p["problem"], think_budget=2800, temperature=0.0, concise_prompt=True)
            ok_bf = r_bf["ans"] == p["exp"]
            conds["gear_budget_forced"].append({
                "id": p["id"], "pass": ok_bf, "got": r_bf["ans"], "exp": p["exp"],
                "tokens": r_bf["tokens"], "wall_s": r_bf["wall_s"], "forced_closed": r_bf["forced_closed"],
            })
            print(f"  [2 Budget-Forced] pass={ok_bf} got={r_bf['ans']!r} tok={r_bf['tokens']} forced={r_bf['forced_closed']} ({r_bf['wall_s']}s)", flush=True)

            # 3. GEAR_ROUTING + Parallel-R1
            r_pr = solve_gear_parallel_r1(args.url, args.model, p["problem"], branch_budget=2400)
            ok_pr = r_pr["ans"] == p["exp"]
            conds["gear_parallel_r1"].append({
                "id": p["id"], "pass": ok_pr, "got": r_pr["ans"], "exp": p["exp"],
                "tokens": r_pr["tokens"], "wall_s": r_pr["wall_s"],
                "verifier_skipped": r_pr["verifier_skipped"], "branches": r_pr["branches"],
            })
            print(f"  [3 Parallel-R1]   pass={ok_pr} got={r_pr['ans']!r} tok={r_pr['tokens']} skip_ver={r_pr['verifier_skipped']} br={r_pr['branches']} ({r_pr['wall_s']}s)", flush=True)

        summary_b = {}
        for k, rows in conds.items():
            n = max(1, len(rows))
            summary_b[k] = {
                "passed": sum(1 for r in rows if r["pass"]),
                "total": len(rows),
                "pct": round(100.0 * sum(1 for r in rows if r["pass"]) / n, 1),
                "avg_tokens": round(sum(r["tokens"] for r in rows) / n, 1),
                "total_wall_s": round(sum(r["wall_s"] for r in rows), 1),
                "details": rows,
            }
        report["experiment_b"] = summary_b
        print("\n=== EXPERIMENT B SUMMARY ===", flush=True)
        for k, v in summary_b.items():
            print(f"  {k:24s}: {v['passed']}/{v['total']} ({v['pct']}%) | avg_tok={v['avg_tokens']} | wall={v['total_wall_s']}s", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved full A/B report to {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
