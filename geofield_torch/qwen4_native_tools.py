"""
Native Qwen4 Multi-Step Agentic Tool-Use Suite (Easy 2-3 Step + Hard 3-5 Step Conditional/Recovery).

Uses Qwen/Qwen4-35B-A3B's EXACT native chat_template tool schema (`tools=[...]`) and parses Qwen4's
native `<tool_call><function=...><parameter=...>...</parameter></function></tool_call>` format
(with JSON fallback) plus authentic `{"role": "tool", "content": ...}` tool responses.

100% leak-free split via disjoint seeds (`seed=42` train vs `seed=999` held-out test).
"""

from __future__ import annotations

import ast
import json
import math
import random
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# Exact OpenAI/Qwen4 native function-calling tool schemas
QWEN4_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_metric",
            "description": "Returns the exact numeric metric for a service. Valid fields: qps, latency_ms, cost_usd, mem_mb, error_ppm, region_tier.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string", "description": "Service name (lowercase)."},
                    "field": {"type": "string", "description": "Metric field name."},
                },
                "required": ["service", "field"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_sla",
            "description": "Checks whether a measured latency_ms value passes the service SLA. Returns JSON with pass (bool), limit, and delta (value - limit).",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string", "description": "Service name."},
                    "value": {"type": "number", "description": "Measured latency_ms value."},
                },
                "required": ["service", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_fallback",
            "description": "Returns the designated failover backup service name and failover penalty multiplier for a given primary service.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string", "description": "Primary service name."},
                },
                "required": ["service"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_units",
            "description": "Converts a numeric value between units. Supported pairs: MB<->GB (1024), GB<->TB (1024), USD<->EUR (0.92), ms<->s (1000), W<->kW (1000).",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number", "description": "Numeric amount to convert."},
                    "from_unit": {"type": "string", "description": "Source unit (e.g. MB, GB, USD, EUR, ms, s)."},
                    "to_unit": {"type": "string", "description": "Target unit."},
                },
                "required": ["value", "from_unit", "to_unit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calc",
            "description": "Evaluates a safe arithmetic expression with exact precision (supports +, -, *, /, //, **, round, min, max, abs).",
            "parameters": {
                "type": "object",
                "properties": {
                    "expr": {"type": "string", "description": "Arithmetic expression to evaluate."},
                },
                "required": ["expr"],
            },
        },
    },
]

QWEN4_TOOL_USER_SUFFIX = (
    "\n\nUse the provided tools to verify every value—do not guess numbers. "
    "When you have the final verified answer, end your reply with a line formatted exactly as:\n"
    "FINAL: <exact_answer>"
)


@dataclass
class AgenticToolTask:
    task_id: str
    category: str
    question: str
    db: Dict[str, Dict[str, Any]]
    sla: Dict[str, float]
    fallbacks: Dict[str, Dict[str, Any]]
    expected: str
    min_calls: int = 2
    tolerance: float = 0.02
    flaky_once: Optional[str] = None  # If set, first lookup_metric on this service returns transient RETRY error!


def parse_qwen4_tool_calls(text: str) -> List[Dict[str, Any]]:
    """
    Parse Qwen4 native XML `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`
    as well as JSON `<tool_call>{"name": ..., "arguments": ...}</tool_call>` fallback.
    """
    calls: List[Dict[str, Any]] = []
    # Strip any <think>...</think>
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    blocks = re.findall(r"<tool_call>(.*?)</tool_call>", clean, flags=re.S)
    if not blocks and "<function=" in clean:
        # Fallback if <tool_call> wrapper special token was stripped
        blocks = re.findall(r"(<function=.*?</function>)", clean, flags=re.S)
    for blk in blocks:
        blk = blk.strip()
        # 1. Native Qwen4 XML parameter format
        fn_m = re.search(r"<function=([^>\s]+)>", blk)
        if fn_m:
            name = fn_m.group(1).strip()
            args: Dict[str, Any] = {}
            for pm in re.finditer(r"<parameter=([^>\s]+)>(.*?)</parameter>", blk, flags=re.S):
                k = pm.group(1).strip()
                raw_v = pm.group(2).strip()
                try:
                    val = json.loads(raw_v)
                except Exception:
                    val = raw_v
                args[k] = val
            calls.append({"name": name, "arguments": args})
            continue

        # 2. JSON fallback format
        try:
            obj = json.loads(blk)
            if isinstance(obj, dict) and "name" in obj:
                args = obj.get("arguments", obj.get("parameters", {}))
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {}
                calls.append({"name": str(obj["name"]), "arguments": args if isinstance(args, dict) else {}})
        except Exception:
            continue
    return calls


def _safe_eval_expr(expr: str) -> float:
    allowed_funcs = {"round": round, "min": min, "max": max, "abs": abs}
    tree = ast.parse(expr, mode="eval")

    def _ev(node):
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.UnaryOp):
            v = _ev(node.operand)
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return +v
        if isinstance(node, ast.BinOp):
            a, b = _ev(node.left), _ev(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                return a / b
            if isinstance(node.op, ast.FloorDiv):
                return a // b
            if isinstance(node.op, ast.Pow):
                if abs(b) > 20:
                    raise ValueError("exponent too large")
                return a ** b
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in allowed_funcs:
            return allowed_funcs[node.func.id](*[_ev(x) for x in node.args])
        raise ValueError("disallowed expression")

    return _ev(tree)


def execute_qwen4_tool(task: AgenticToolTask, call: Dict[str, Any], state: Dict[str, Any]) -> str:
    name = call.get("name", "")
    args = call.get("arguments", {}) or {}
    try:
        if name == "lookup_metric":
            svc = str(args.get("service", "")).strip().lower()
            fld = str(args.get("field", "")).strip().lower()
            if task.flaky_once and svc == task.flaky_once and not state.get("flaky_tripped", False):
                state["flaky_tripped"] = True
                return json.dumps({"error": "TRANSIENT_TIMEOUT", "message": f"Temporary telemetry timeout for {svc}; please retry lookup_metric."})
            if svc not in task.db or fld not in task.db[svc]:
                return json.dumps({"error": f"Unknown service/field: {svc}.{fld}"})
            return json.dumps({"service": svc, "field": fld, "value": task.db[svc][fld]})

        if name == "check_sla":
            svc = str(args.get("service", "")).strip().lower()
            val = float(args.get("value"))
            if svc not in task.sla:
                return json.dumps({"error": f"Unknown service SLA: {svc}"})
            lim = float(task.sla[svc])
            return json.dumps({"service": svc, "pass": val <= lim, "limit": lim, "delta": round(val - lim, 2)})

        if name == "get_fallback":
            svc = str(args.get("service", "")).strip().lower()
            if svc not in task.fallbacks:
                return json.dumps({"error": f"No fallback configured for {svc}"})
            return json.dumps(task.fallbacks[svc])

        if name == "convert_units":
            v = float(args.get("value"))
            fu = str(args.get("from_unit", "")).strip()
            tu = str(args.get("to_unit", "")).strip()
            factors = {
                ("MB", "GB"): 1.0 / 1024.0,
                ("GB", "MB"): 1024.0,
                ("GB", "TB"): 1.0 / 1024.0,
                ("TB", "GB"): 1024.0,
                ("USD", "EUR"): 0.92,
                ("EUR", "USD"): 1.0 / 0.92,
                ("ms", "s"): 0.001,
                ("s", "ms"): 1000.0,
                ("W", "kW"): 0.001,
                ("kW", "W"): 1000.0,
            }
            if (fu, tu) not in factors:
                return json.dumps({"error": f"Unsupported unit pair {fu}->{tu}"})
            return json.dumps({"value": round(v * factors[(fu, tu)], 6), "unit": tu})

        if name == "calc":
            expr = str(args.get("expr", ""))
            res = _safe_eval_expr(expr)
            return json.dumps({"result": round(float(res), 6)})

        return json.dumps({"error": f"Unknown tool: {name}"})
    except Exception as e:
        return json.dumps({"error": str(e)[:120]})


def grade_qwen4_tool_final(task: AgenticToolTask, final_text: str, n_calls: int) -> Tuple[float, str]:
    if n_calls < task.min_calls:
        return 0.0, f"too_few_calls({n_calls}<{task.min_calls})"
    clean = re.sub(r"<think>.*?</think>", "", final_text, flags=re.S).strip()
    m = re.search(r"FINAL:\s*(.+)", clean, flags=re.I)
    if not m:
        return 0.0, "missing_FINAL"
    got = m.group(1).strip().splitlines()[0].strip().strip("`*\"' ")
    exp = task.expected.strip()

    # Exact string match (case-insensitive)
    if got.upper() == exp.upper():
        return 1.0, "PASS"

    # Numeric tolerance check for pure numeric answers
    try:
        g_num = float(re.sub(r"[^0-9.\-+eE]", "", got))
        e_num = float(re.sub(r"[^0-9.\-+eE]", "", exp))
        if abs(g_num - e_num) <= task.tolerance:
            # Guard against matching status+number answers with just a number
            if not re.search(r"[A-Za-z]", exp):
                return 1.0, "PASS"
    except Exception:
        pass

    # Structured "STATUS | VALUE" or "SERVICE | VALUE" matching
    if "|" in exp and "|" in got:
        ep = [p.strip() for p in exp.split("|")]
        gp = [p.strip() for p in got.split("|")]
        if len(ep) == len(gp):
            all_ok = True
            for e_i, g_i in zip(ep, gp):
                if e_i.upper() == g_i.upper():
                    continue
                try:
                    if not re.search(r"[A-Za-z]", e_i) and abs(float(g_i) - float(e_i)) <= task.tolerance:
                        continue
                except Exception:
                    pass
                all_ok = False
                break
            if all_ok:
                return 1.0, "PASS"

    return 0.0, f"mismatch(exp={exp!r}, got={got!r})"


def build_hard_agentic_tool_suite(seed: int = 999, n_tasks: int = 32) -> List[AgenticToolTask]:
    """
    Generate hard 3-5 step conditional branching, failover, unit-conversion & transient-retry
    multi-step agentic tool tasks (disjoint seeds = 0% overlap between train & test!).
    """
    rng = random.Random(seed + 4040)
    services = ["atlas", "beacon", "cipher", "delta", "ember", "forge", "glacier", "helios", "ion", "juno"]
    tasks: List[AgenticToolTask] = []

    for i in range(n_tasks):
        s1, s2, s3 = rng.sample(services, 3)
        db = {}
        sla = {}
        for s in (s1, s2, s3):
            db[s] = {
                "qps": rng.randint(150, 980),
                "latency_ms": rng.randint(25, 260),
                "cost_usd": rng.randint(60, 480),
                "mem_mb": rng.randint(1024, 12288),
                "error_ppm": rng.randint(15, 900),
                "region_tier": rng.choice([1, 2, 3]),
            }
            sla[s] = float(rng.randint(85, 175))
        mult = rng.choice([1.15, 1.25, 1.35, 1.40])
        fallbacks = {
            s1: {"primary": s1, "fallback_service": s2, "penalty_multiplier": mult},
            s2: {"primary": s2, "fallback_service": s3, "penalty_multiplier": rng.choice([1.10, 1.20])},
            s3: {"primary": s3, "fallback_service": s1, "penalty_multiplier": 1.15},
        }
        kind = i % 4

        if kind == 0:
            # 4-5 step CONDITIONAL FAILOVER COST IN EUR!
            lat = db[s1]["latency_ms"]
            lim = sla[s1]
            passed = lat <= lim
            if passed:
                eur = round(db[s1]["cost_usd"] * 0.92 * 0.90, 2)
                exp = f"PASS | {s1} | {eur:.2f}"
            else:
                eur = round(db[s2]["cost_usd"] * mult * 0.92, 2)
                exp = f"FAIL | {s2} | {eur:.2f}"
            q = (
                f"Audit primary service `{s1}`:\n"
                f"1. Look up `{s1}`'s `latency_ms` and check its SLA using `check_sla`.\n"
                f"2. If it PASSES SLA, look up `{s1}`'s `cost_usd`, apply a 10% efficiency discount (multiply by 0.90), "
                f"and convert that USD amount to `EUR` using `convert_units`. Active service = `{s1}`.\n"
                f"3. If it FAILS SLA, call `get_fallback('{s1}')` to get the fallback service and `penalty_multiplier`, "
                f"look up the fallback service's `cost_usd`, multiply it by `penalty_multiplier`, and convert that USD amount to `EUR`.\n"
                f"Return exact format `FINAL: <PASS or FAIL> | <active_service> | <eur_rounded_2_dec>`."
                + QWEN4_TOOL_USER_SUFFIX
            )
            tasks.append(AgenticToolTask(f"agent_{seed}_{i:02d}_failover_eur", "cond_failover", q, db, sla, fallbacks, exp, min_calls=4))

        elif kind == 1:
            # 4-5 step TRANSIENT RETRY + MEMORY BUDGET + EFFICIENCY RATIO!
            m1, m2 = db[s1]["mem_mb"], db[s2]["mem_mb"]
            q1, q2 = db[s1]["qps"], db[s2]["qps"]
            tot_gb = (m1 + m2) / 1024.0
            ratio = round((q1 + q2) / tot_gb, 2)
            q = (
                f"Compute the combined throughput-per-GB ratio for services `{s1}` and `{s2}`:\n"
                f"1. Look up `mem_mb` and `qps` for BOTH `{s1}` and `{s2}` (note: if a service returns a transient timeout error, retry `lookup_metric` once!).\n"
                f"2. Sum their `mem_mb` and convert the total from `MB` to `GB` using `convert_units`.\n"
                f"3. Compute `(qps_1 + qps_2) / total_GB` using `calc` and round to 2 decimal places.\n"
                f"Return exact format `FINAL: <ratio_2_dec>`."
                + QWEN4_TOOL_USER_SUFFIX
            )
            tasks.append(AgenticToolTask(f"agent_{seed}_{i:02d}_retry_ratio", "retry_join", q, db, sla, fallbacks, f"{ratio:.2f}", min_calls=5, flaky_once=s1))

        elif kind == 2:
            # 4-step 3-WAY ARGMIN SELECTION + SLA DELTA!
            cands = [(s, db[s]["error_ppm"] * db[s]["cost_usd"]) for s in (s1, s2, s3)]
            cands.sort(key=lambda x: (x[1], x[0]))
            best_s = cands[0][0]
            lat = db[best_s]["latency_ms"]
            delta = round(lat - sla[best_s], 2)
            status = "PASS" if lat <= sla[best_s] else "FAIL"
            exp = f"{best_s} | {status} | {delta:.2f}"
            q = (
                f"Among the three candidate services `{s1}`, `{s2}`, and `{s3}`:\n"
                f"1. Look up `error_ppm` and `cost_usd` for all three, and compute each service's risk score `error_ppm * cost_usd`.\n"
                f"2. Pick the service with the LOWEST risk score (break exact ties alphabetically).\n"
                f"3. Look up `latency_ms` for that winning service and run `check_sla` on it.\n"
                f"Return exact format `FINAL: <winning_service> | <PASS or FAIL> | <delta_2_dec>`."
                + QWEN4_TOOL_USER_SUFFIX
            )
            tasks.append(AgenticToolTask(f"agent_{seed}_{i:02d}_argmin_sla", "multi_argmin", q, db, sla, fallbacks, exp, min_calls=6))

        else:
            # 4-5 step CHAINED 2-HOP FALLBACK + UNIT CONVERSION (ms -> s) + WEIGHTED COST!
            fb1 = fallbacks[s1]["fallback_service"]  # s2
            fb2 = fallbacks[fb1]["fallback_service"]  # s3
            lat_s = (db[s1]["latency_ms"] + db[fb2]["latency_ms"]) / 1000.0
            score = round(lat_s * (db[fb1]["cost_usd"] + db[fb2]["cost_usd"]), 2)
            q = (
                f"Trace a 2-hop failover chain starting from `{s1}`:\n"
                f"1. Call `get_fallback('{s1}')` to find hop-1 service `H1`, then call `get_fallback(H1)` to find hop-2 service `H2`.\n"
                f"2. Look up `latency_ms` for `{s1}` and `H2`, sum them, and convert the sum from `ms` to `s` using `convert_units`.\n"
                f"3. Look up `cost_usd` for `H1` and `H2`, sum them, and multiply by the total latency in seconds.\n"
                f"Return exact format `FINAL: <H2> | <score_2_dec>`."
                + QWEN4_TOOL_USER_SUFFIX
            )
            tasks.append(AgenticToolTask(f"agent_{seed}_{i:02d}_twohop_fb", "twohop_chain", q, db, sla, fallbacks, f"{fb2} | {score:.2f}", min_calls=6))

    return tasks
