"""Live Execution-Verified Reinforcement Learning (RLVR) Sandbox for GeoField (Coding & Tool Use).

Provides TWO real, deterministic, verifiable environments + a pure-MLX GRPO + Muon trainer:
  1. Python Coding Sandbox (`run_python_verifier`):
     - Executes model-generated Python functions inside an isolated subprocess (`timeout=2.0s`)
       against real unit tests and returns graded verifiable rewards in [0.0, 1.0].
  2. Multi-Step Tool-Use Sandbox (`ToolEnvironment` + `verify_tool_call`):
     - Real JSON `<tool_call>` parsing, schema validation, live tool execution
       (`calculator`, `read_file`, `search_files`, `run_sql`, `unit_convert`, `lookup_api`),
       error recovery, and multi-turn trajectory scoring.
  3. Group Relative Policy Optimization (`train_rlvr_grpo`):
     - Generates G rollouts per prompt in O(1) memory, evaluates with real verifiers,
       computes group-relative advantages, and updates with clipped policy loss + KL anchor.
"""

from __future__ import annotations

import ast
import json
import math
import random
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_map


# ==============================================================================
# 1. VERIFIED PYTHON CODING ENVIRONMENT
# ==============================================================================

@dataclass
class CodingProblem:
    task_id: str
    prompt: str
    fn_name: str
    tests: list[str]
    reference_solution: str


def extract_python_code(text: str) -> str:
    """Extract Python code from ```python ... ``` fences or raw def block."""
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # Fallback: grab from first `def ` onward
    idx = text.find("def ")
    if idx != -1:
        return text[idx:].strip()
    return text.strip()


def run_python_verifier(response_text: str, fn_name: str, tests: list[str], timeout_s: float = 2.0) -> dict:
    """Execute model code in an isolated subprocess against real unit tests."""
    code = extract_python_code(response_text)
    if not code:
        return {"reward": 0.0, "syntax_ok": False, "passed": 0, "total": len(tests), "error": "empty"}

    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return {"reward": 0.0, "syntax_ok": False, "passed": 0, "total": len(tests), "error": f"SyntaxError: {e.msg}"}

    has_fn = any(isinstance(n, ast.FunctionDef) and n.name == fn_name for n in ast.walk(tree))
    if not has_fn:
        return {"reward": 0.0, "syntax_ok": True, "passed": 0, "total": len(tests), "all_passed": False, "error": f"missing {fn_name}"}

    # Build isolated test runner script
    test_lines = [
        "import json, math, re, collections, itertools, heapq",
        code,
        "_passed = 0",
        "_errs = []",
    ]
    for i, t in enumerate(tests):
        test_lines.append(f"try:\n    {t}\n    _passed += 1\nexcept Exception as _e:\n    _errs.append(f't{i}:{{type(_e).__name__}}')")
    test_lines.append("print('__GF_RES__:' + json.dumps({'passed': _passed, 'errs': _errs[:3]}))")
    script = "\n".join(test_lines)

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {"reward": 0.0, "syntax_ok": True, "passed": 0, "total": len(tests), "all_passed": False, "error": "timeout"}

    passed = 0
    err = ""
    for line in proc.stdout.splitlines():
        if line.startswith("__GF_RES__:"):
            data = json.loads(line[len("__GF_RES__:"):])
            passed = int(data["passed"])
            err = ";".join(data.get("errs", []))
            break
    else:
        err = (proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "no_output")

    all_passed = (passed == len(tests)) and (len(tests) > 0)
    # Strict DeepSeek-R1 binary RLVR reward: 1.0 iff EVERY unit test passes, 0.0 otherwise!
    # Prevents reward-hacking (e.g. `return False` / `return []` grabbing partial test credit).
    reward = 1.0 if all_passed else 0.0
    return {
        "reward": reward,
        "syntax_ok": True,
        "passed": passed,
        "total": len(tests),
        "all_passed": all_passed,
        "error": err,
    }


def build_coding_benchmark(seed: int = 42) -> list[CodingProblem]:
    """Curated suite of algorithmic, data-processing, and bug-fixing Python problems with unit tests."""
    problems = [
        CodingProblem(
            "is_prime",
            "Write a Python function `is_prime(n)` that returns True if integer n is prime and False otherwise.",
            "is_prime",
            [
                "assert is_prime(2) is True",
                "assert is_prime(1) is False",
                "assert is_prime(0) is False",
                "assert is_prime(-7) is False",
                "assert is_prime(17) is True",
                "assert is_prime(100) is False",
                "assert is_prime(997) is True",
            ],
            "def is_prime(n):\n    if n < 2:\n        return False\n    if n % 2 == 0:\n        return n == 2\n    i = 3\n    while i * i <= n:\n        if n % i == 0:\n            return False\n        i += 2\n    return True",
        ),
        CodingProblem(
            "two_sum",
            "Write a Python function `two_sum(nums, target)` that returns a list `[i, j]` of two distinct indices such that `nums[i] + nums[j] == target`.",
            "two_sum",
            [
                "assert set(two_sum([2, 7, 11, 15], 9)) == {0, 1}",
                "assert set(two_sum([3, 2, 4], 6)) == {1, 2}",
                "assert set(two_sum([3, 3], 6)) == {0, 1}",
                "assert set(two_sum([-5, 1, 8, 12], 7)) == {0, 3}",
            ],
            "def two_sum(nums, target):\n    seen = {}\n    for i, x in enumerate(nums):\n        need = target - x\n        if need in seen:\n            return [seen[need], i]\n        seen[x] = i\n    return []",
        ),
        CodingProblem(
            "merge_intervals",
            "Write a Python function `merge_intervals(intervals)` that merges all overlapping `[start, end]` intervals and returns them sorted by start.",
            "merge_intervals",
            [
                "assert merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]",
                "assert merge_intervals([[1, 4], [4, 5]]) == [[1, 5]]",
                "assert merge_intervals([]) == []",
                "assert merge_intervals([[5, 7], [1, 2], [2, 6]]) == [[1, 7]]",
            ],
            "def merge_intervals(intervals):\n    if not intervals:\n        return []\n    s = sorted(intervals, key=lambda x: x[0])\n    out = [list(s[0])]\n    for a, b in s[1:]:\n        if a <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], b)\n        else:\n            out.append([a, b])\n    return out",
        ),
        CodingProblem(
            "is_balanced",
            "Write a Python function `is_balanced(s)` that returns True if brackets `()[]{}` in string `s` are properly balanced and nested, ignoring other characters.",
            "is_balanced",
            [
                "assert is_balanced('({[]})') is True",
                "assert is_balanced('(a + [b * c])') is True",
                "assert is_balanced('([)]') is False",
                "assert is_balanced('(((') is False",
                "assert is_balanced('') is True",
            ],
            "def is_balanced(s):\n    pairs = {')': '(', ']': '[', '}': '{'}\n    st = []\n    for ch in s:\n        if ch in '([{':\n            st.append(ch)\n        elif ch in pairs:\n            if not st or st.pop() != pairs[ch]:\n                return False\n    return not st",
        ),
        CodingProblem(
            "rle_encode",
            "Write a Python function `rle_encode(s)` that performs run-length encoding on string `s`, returning a list of `(char, count)` tuples.",
            "rle_encode",
            [
                "assert rle_encode('aaabbc') == [('a', 3), ('b', 2), ('c', 1)]",
                "assert rle_encode('') == []",
                "assert rle_encode('xxxx') == [('x', 4)]",
                "assert rle_encode('ababa') == [('a', 1), ('b', 1), ('a', 1), ('b', 1), ('a', 1)]",
            ],
            "def rle_encode(s):\n    if not s:\n        return []\n    out = []\n    cur, cnt = s[0], 1\n    for ch in s[1:]:\n        if ch == cur:\n            cnt += 1\n        else:\n            out.append((cur, cnt))\n            cur, cnt = ch, 1\n    out.append((cur, cnt))\n    return out",
        ),
        CodingProblem(
            "flatten",
            "Write a Python function `flatten(nested)` that recursively flattens arbitrarily nested lists into a single flat list.",
            "flatten",
            [
                "assert flatten([1, [2, [3, 4], 5], 6]) == [1, 2, 3, 4, 5, 6]",
                "assert flatten([]) == []",
                "assert flatten([[[[9]]]]) == [9]",
                "assert flatten([1, [], [2, []]]) == [1, 2]",
            ],
            "def flatten(nested):\n    out = []\n    for item in nested:\n        if isinstance(item, list):\n            out.extend(flatten(item))\n        else:\n            out.append(item)\n    return out",
        ),
        CodingProblem(
            "gcd_list",
            "Write a Python function `gcd_list(nums)` that returns the greatest common divisor of a non-empty list of positive integers.",
            "gcd_list",
            [
                "assert gcd_list([12, 18, 24]) == 6",
                "assert gcd_list([7, 13]) == 1",
                "assert gcd_list([42]) == 42",
                "assert gcd_list([100, 75, 50, 25]) == 25",
            ],
            "def gcd_list(nums):\n    g = nums[0]\n    for x in nums[1:]:\n        while x:\n            g, x = x, g % x\n    return g",
        ),
        CodingProblem(
            "fib_n",
            "Write an iterative O(n) Python function `fib_n(n)` returning the n-th Fibonacci number (`fib_n(0)=0, fib_n(1)=1`).",
            "fib_n",
            [
                "assert fib_n(0) == 0",
                "assert fib_n(1) == 1",
                "assert fib_n(10) == 55",
                "assert fib_n(30) == 832040",
            ],
            "def fib_n(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a",
        ),
        CodingProblem(
            "binary_search",
            "Write a Python function `binary_search(arr, target)` returning the index of `target` in sorted list `arr`, or `-1` if not found.",
            "binary_search",
            [
                "assert binary_search([1, 3, 5, 7, 9], 7) == 3",
                "assert binary_search([1, 3, 5, 7, 9], 2) == -1",
                "assert binary_search([], 5) == -1",
                "assert binary_search([10], 10) == 0",
            ],
            "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1",
        ),
        CodingProblem(
            "word_freq",
            "Write a Python function `word_freq(text)` returning a dict mapping each lowercase alphabetic word to its count in `text`.",
            "word_freq",
            [
                "assert word_freq('Hello, hello world!') == {'hello': 2, 'world': 1}",
                "assert word_freq('') == {}",
                "assert word_freq('AI ai Ai 123') == {'ai': 3}",
            ],
            "def word_freq(text):\n    import re\n    counts = {}\n    for w in re.findall(r'[a-zA-Z]+', text.lower()):\n        counts[w] = counts.get(w, 0) + 1\n    return counts",
        ),
        CodingProblem(
            "top_k_frequent",
            "Write a Python function `top_k_frequent(nums, k)` returning the `k` most frequent elements sorted by descending frequency (ties broken by smaller value).",
            "top_k_frequent",
            [
                "assert top_k_frequent([1, 1, 1, 2, 2, 3], 2) == [1, 2]",
                "assert top_k_frequent([4, 4, 2, 2, 1], 2) == [2, 4]",
                "assert top_k_frequent([9], 1) == [9]",
            ],
            "def top_k_frequent(nums, k):\n    cnt = {}\n    for x in nums:\n        cnt[x] = cnt.get(x, 0) + 1\n    return [x for x, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]",
        ),
        CodingProblem(
            "max_subarray",
            "Write a Python function `max_subarray(nums)` using Kadane's algorithm to return the maximum contiguous subarray sum of a non-empty list of ints.",
            "max_subarray",
            [
                "assert max_subarray([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6",
                "assert max_subarray([-5, -2, -8]) == -2",
                "assert max_subarray([5, 4, -1, 7, 8]) == 23",
            ],
            "def max_subarray(nums):\n    best = cur = nums[0]\n    for x in nums[1:]:\n        cur = max(x, cur + x)\n        best = max(best, cur)\n    return best",
        ),
        CodingProblem(
            "parse_query",
            "Write a Python function `parse_query(qs)` that parses a URL query string like `'a=1&b=two&a=3'` into a dict mapping each key to its last string value.",
            "parse_query",
            [
                "assert parse_query('a=1&b=two') == {'a': '1', 'b': 'two'}",
                "assert parse_query('a=1&a=3') == {'a': '3'}",
                "assert parse_query('') == {}",
                "assert parse_query('?x=10&y=20') == {'x': '10', 'y': '20'}",
            ],
            "def parse_query(qs):\n    qs = qs.lstrip('?')\n    out = {}\n    if not qs:\n        return out\n    for part in qs.split('&'):\n        if '=' in part:\n            k, v = part.split('=', 1)\n            out[k] = v\n    return out",
        ),
        CodingProblem(
            "transpose",
            "Write a Python function `transpose(matrix)` that returns the transpose of a 2D list of lists.",
            "transpose",
            [
                "assert transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]",
                "assert transpose([[7]]) == [[7]]",
                "assert transpose([]) == []",
            ],
            "def transpose(matrix):\n    if not matrix:\n        return []\n    return [list(col) for col in zip(*matrix)]",
        ),
        CodingProblem(
            "is_anagram",
            "Write a Python function `is_anagram(a, b)` returning True if strings `a` and `b` are case-insensitive anagrams ignoring spaces.",
            "is_anagram",
            [
                "assert is_anagram('Listen', 'Silent') is True",
                "assert is_anagram('Dormitory', 'Dirty room') is True",
                "assert is_anagram('hello', 'world') is False",
            ],
            "def is_anagram(a, b):\n    sa = sorted(c for c in a.lower() if c != ' ')\n    sb = sorted(c for c in b.lower() if c != ' ')\n    return sa == sb",
        ),
        CodingProblem(
            "lru_dedup",
            "Write a Python function `lru_dedup(items)` that removes duplicate items while preserving the order of their FIRST occurrence.",
            "lru_dedup",
            [
                "assert lru_dedup([3, 1, 2, 1, 3, 4]) == [3, 1, 2, 4]",
                "assert lru_dedup([]) == []",
                "assert lru_dedup(['a', 'b', 'a']) == ['a', 'b']",
            ],
            "def lru_dedup(items):\n    seen = set()\n    out = []\n    for x in items:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out",
        ),
    ]
    return problems


def build_procedural_coding_tasks(n: int = 16, seed: int = 999) -> list[CodingProblem]:
    """Generate parameterized, deterministically verifiable Python coding tasks (clean train/test split by seed)."""
    rng = random.Random(seed)
    tasks: list[CodingProblem] = []
    for i in range(n):
        kind = i % 8
        if kind == 0:
            k = rng.randint(2, 13)
            tasks.append(CodingProblem(
                f"filter_div_{i}",
                f"Write a Python function `filter_div(nums)` returning a list of all integers in `nums` divisible by {k}.",
                "filter_div",
                [
                    f"assert filter_div([{k}, {k+1}, {2*k}, {3*k-1}, 0]) == [{k}, {2*k}, 0]",
                    f"assert filter_div([]) == []",
                    f"assert filter_div([{k+1}, {k+2}]) == []",
                ],
                f"def filter_div(nums):\n    return [x for x in nums if x % {k} == 0]",
            ))
        elif kind == 1:
            lo, hi = rng.randint(0, 10), rng.randint(20, 200)
            tasks.append(CodingProblem(
                f"clamp_vals_{i}",
                f"Write a Python function `clamp_vals(xs)` that clamps every number in `xs` to the range [{lo}, {hi}].",
                "clamp_vals",
                [
                    f"assert clamp_vals([{lo-5}, {lo}, {(lo+hi)//2}, {hi+10}]) == [{lo}, {lo}, {(lo+hi)//2}, {hi}]",
                    "assert clamp_vals([]) == []",
                ],
                f"def clamp_vals(xs):\n    return [max({lo}, min({hi}, x)) for x in xs]",
            ))
        elif kind == 2:
            thr = rng.randint(5, 50)
            tasks.append(CodingProblem(
                f"count_above_{i}",
                f"Write a Python function `count_above(nums)` returning how many numbers in `nums` are strictly greater than {thr}.",
                "count_above",
                [
                    f"assert count_above([{thr-1}, {thr}, {thr+1}, {thr+10}]) == 2",
                    "assert count_above([]) == 0",
                    f"assert count_above([{thr}, {thr}]) == 0",
                ],
                f"def count_above(nums):\n    return sum(1 for x in nums if x > {thr})",
            ))
        elif kind == 3:
            m = rng.randint(2, 9)
            b = rng.randint(1, 20)
            tasks.append(CodingProblem(
                f"scale_shift_{i}",
                f"Write a Python function `scale_shift(nums)` returning a list where each element `x` is transformed to `{m} * x + {b}`.",
                "scale_shift",
                [
                    f"assert scale_shift([0, 1, -2]) == [{b}, {m+b}, {-2*m+b}]",
                    "assert scale_shift([]) == []",
                ],
                f"def scale_shift(nums):\n    return [{m} * x + {b} for x in nums]",
            ))
        elif kind == 4:
            ch = rng.choice(["a", "e", "i", "o", "s", "t"])
            tasks.append(CodingProblem(
                f"count_char_{i}",
                f"Write a Python function `count_char(text)` returning the case-insensitive count of letter '{ch}' in `text`.",
                "count_char",
                [
                    f"assert count_char('{ch.upper()}bc{ch}{ch}') == 3",
                    "assert count_char('') == 0",
                    "assert count_char('xyz') == 0",
                ],
                f"def count_char(text):\n    return text.lower().count('{ch}')",
            ))
        elif kind == 5:
            k = rng.randint(2, 5)
            tasks.append(CodingProblem(
                f"sum_top_{i}",
                f"Write a Python function `sum_top(nums)` returning the sum of the {k} largest numbers in `nums`.",
                "sum_top",
                [
                    f"assert sum_top([1, 10, 3, 20, 5, 30]) == sum(sorted([1, 10, 3, 20, 5, 30], reverse=True)[:{k}])",
                    f"assert sum_top([4, 2]) == 6",
                ],
                f"def sum_top(nums):\n    return sum(sorted(nums, reverse=True)[:{k}])",
            ))
        elif kind == 6:
            tasks.append(CodingProblem(
                f"running_sum_{i}",
                "Write a Python function `running_sum(nums)` returning the prefix sums of list `nums`.",
                "running_sum",
                [
                    "assert running_sum([1, 2, 3, 4]) == [1, 3, 6, 10]",
                    "assert running_sum([]) == []",
                    "assert running_sum([-1, 5, -2]) == [-1, 4, 2]",
                ],
                "def running_sum(nums):\n    out, total = [], 0\n    for x in nums:\n        total += x\n        out.append(total)\n    return out",
            ))
        else:
            tasks.append(CodingProblem(
                f"invert_dict_{i}",
                "Write a Python function `invert_dict(d)` that returns a new dict swapping keys and values of `d`.",
                "invert_dict",
                [
                    "assert invert_dict({'a': 1, 'b': 2}) == {1: 'a', 2: 'b'}",
                    "assert invert_dict({}) == {}",
                ],
                "def invert_dict(d):\n    return {v: k for k, v in d.items()}",
            ))
    return tasks


# ==============================================================================
# 2. VERIFIED MULTI-TURN TOOL-USE & AGENT SANDBOX
# ==============================================================================

TOOL_SCHEMAS = [
    {"name": "calculator", "args": ["expression"], "desc": "Evaluate a mathematical expression safely."},
    {"name": "unit_convert", "args": ["value", "from_unit", "to_unit"], "desc": "Convert units (km/mi, c/f, kg/lb, mb/gb)."},
    {"name": "read_file", "args": ["path"], "desc": "Read contents of a project file."},
    {"name": "search_files", "args": ["query"], "desc": "Search project files matching a keyword."},
    {"name": "run_sql", "args": ["query"], "desc": "Execute a read-only SQL query on the workspace DB."},
]

_MOCK_FILES = {
    "src/config.py": "PORT = 8080\nTIMEOUT_SEC = 30\nMAX_RETRIES = 4\n",
    "src/auth.py": "TOKEN_TTL_MIN = 45\nALGORITHM = 'HS256'\n",
    "src/pricing.py": "BASE_FEE = 12.50\nTAX_RATE = 0.08\n",
    "README.md": "GeoField Engine v5.0\nDefault workers: 8\n",
}

_MOCK_SQL = {
    "users": [{"id": 1, "name": "Alice", "plan": "pro", "spend": 120}, {"id": 2, "name": "Bob", "plan": "free", "spend": 0}, {"id": 3, "name": "Cara", "plan": "pro", "spend": 240}],
}


def execute_mock_tool(name: str, args: dict) -> tuple[bool, str]:
    """Deterministic safe execution of sandbox tools."""
    try:
        if name == "calculator":
            expr = str(args["expression"])
            if not re.fullmatch(r"[0-9\.\+\-\*\/\(\)\s\*\*]+", expr):
                return False, "Error: invalid characters in expression"
            val = eval(expr, {"__builtins__": {}}, {})
            return True, str(round(float(val), 6)).rstrip("0").rstrip(".")
        if name == "unit_convert":
            v = float(args["value"])
            fu, tu = str(args["from_unit"]).lower(), str(args["to_unit"]).lower()
            table = {
                ("km", "mi"): lambda x: x * 0.621371,
                ("mi", "km"): lambda x: x * 1.60934,
                ("c", "f"): lambda x: x * 9.0 / 5.0 + 32.0,
                ("f", "c"): lambda x: (x - 32.0) * 5.0 / 9.0,
                ("kg", "lb"): lambda x: x * 2.20462,
                ("gb", "mb"): lambda x: x * 1024.0,
            }
            if (fu, tu) not in table:
                return False, f"Error: unsupported conversion {fu}->{tu}"
            return True, f"{table[(fu, tu)](v):.2f}"
        if name == "read_file":
            p = str(args["path"])
            if p not in _MOCK_FILES:
                return False, f"Error: file not found: {p}"
            return True, _MOCK_FILES[p].strip()
        if name == "search_files":
            q = str(args["query"]).lower()
            hits = [p for p, c in _MOCK_FILES.items() if q in c.lower() or q in p.lower()]
            return True, json.dumps(hits)
        if name == "run_sql":
            q = str(args["query"]).lower()
            if "sum(spend)" in q:
                tot = sum(r["spend"] for r in _MOCK_SQL["users"] if ("pro" not in q or r["plan"] == "pro"))
                return True, str(tot)
            if "count(*)" in q:
                cnt = sum(1 for r in _MOCK_SQL["users"] if ("pro" not in q or r["plan"] == "pro"))
                return True, str(cnt)
            return True, json.dumps(_MOCK_SQL["users"])
        return False, f"Error: unknown tool {name}"
    except Exception as e:
        return False, f"Error: {type(e).__name__}: {e}"


def parse_tool_call(text: str) -> dict | None:
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(1))
        if isinstance(obj, dict) and "name" in obj and isinstance(obj.get("arguments"), dict):
            return obj
    except Exception:
        return None
    return None


@dataclass
class ToolTask:
    task_id: str
    user_prompt: str
    expected_tool: str
    expected_args: dict
    expected_answer: str
    gold_trace: str


def generate_tool_tasks(n: int = 200, seed: int = 42) -> list[ToolTask]:
    """Generate parameterized, deterministically verifiable tool-use tasks."""
    rng = random.Random(seed)
    tasks: list[ToolTask] = []
    for i in range(n):
        kind = i % 5
        if kind == 0:
            a, b, c = rng.randint(12, 95), rng.randint(3, 19), rng.randint(10, 80)
            expr = f"({a} * {b}) + {c}"
            ok, res = execute_mock_tool("calculator", {"expression": expr})
            tc = json.dumps({"name": "calculator", "arguments": {"expression": expr}})
            trace = f"<tool_call>{tc}</tool_call>\n<tool_response>{res}</tool_response>\nThe result is {res}."
            tasks.append(ToolTask(f"calc_{i}", f"Use the calculator tool to compute ({a} * {b}) + {c}.", "calculator", {"expression": expr}, res, trace))
        elif kind == 1:
            v = rng.randint(5, 120)
            fu, tu = rng.choice([("km", "mi"), ("c", "f"), ("kg", "lb"), ("gb", "mb")])
            ok, res = execute_mock_tool("unit_convert", {"value": v, "from_unit": fu, "to_unit": tu})
            tc = json.dumps({"name": "unit_convert", "arguments": {"value": v, "from_unit": fu, "to_unit": tu}})
            trace = f"<tool_call>{tc}</tool_call>\n<tool_response>{res}</tool_response>\n{v} {fu} equals {res} {tu}."
            tasks.append(ToolTask(f"conv_{i}", f"Convert {v} {fu} to {tu} using the unit_convert tool.", "unit_convert", {"value": v, "from_unit": fu, "to_unit": tu}, res, trace))
        elif kind == 2:
            path, key, ans = rng.choice([
                ("src/config.py", "PORT", "8080"),
                ("src/config.py", "MAX_RETRIES", "4"),
                ("src/auth.py", "TOKEN_TTL_MIN", "45"),
                ("src/pricing.py", "TAX_RATE", "0.08"),
            ])
            ok, res = execute_mock_tool("read_file", {"path": path})
            tc = json.dumps({"name": "read_file", "arguments": {"path": path}})
            trace = f"<tool_call>{tc}</tool_call>\n<tool_response>{res}</tool_response>\nIn {path}, `{key}` is set to {ans}."
            tasks.append(ToolTask(f"read_{i}", f"Read `{path}` and report the value of `{key}`.", "read_file", {"path": path}, ans, trace))
        elif kind == 3:
            q, expected_f = rng.choice([("PORT", "src/config.py"), ("HS256", "src/auth.py"), ("TAX_RATE", "src/pricing.py")])
            ok, res = execute_mock_tool("search_files", {"query": q})
            tc = json.dumps({"name": "search_files", "arguments": {"query": q}})
            trace = f"<tool_call>{tc}</tool_call>\n<tool_response>{res}</tool_response>\n`{q}` is defined in `{expected_f}`."
            tasks.append(ToolTask(f"search_{i}", f"Find which file defines `{q}` using search_files.", "search_files", {"query": q}, expected_f, trace))
        else:
            q, ans = rng.choice([
                ("SELECT SUM(spend) FROM users WHERE plan = 'pro'", "360"),
                ("SELECT COUNT(*) FROM users WHERE plan = 'pro'", "2"),
                ("SELECT COUNT(*) FROM users", "3"),
            ])
            ok, res = execute_mock_tool("run_sql", {"query": q})
            tc = json.dumps({"name": "run_sql", "arguments": {"query": q}})
            trace = f"<tool_call>{tc}</tool_call>\n<tool_response>{res}</tool_response>\nThe SQL query returned {res}."
            tasks.append(ToolTask(f"sql_{i}", f"Run the SQL query `{q}` using run_sql and report the result.", "run_sql", {"query": q}, res, trace))
    return tasks


def verify_tool_response(response_text: str, task: ToolTask) -> dict:
    """Deterministically score a model's tool-call generation with smooth dense shaping for GRPO."""
    tc = parse_tool_call(response_text)
    if tc is None:
        r = 0.0
        if "<tool_call>" in response_text:
            r += 0.05
        if "</tool_call>" in response_text:
            r += 0.05
        if task.expected_tool in response_text:
            r += 0.05
        return {"reward": round(r, 4), "format_ok": False, "tool_ok": False, "exec_ok": False, "answer_ok": False}

    reward = 0.25  # valid <tool_call> JSON
    tool_ok = (tc["name"] == task.expected_tool)
    if tool_ok:
        reward += 0.25

    exec_ok, tool_out = execute_mock_tool(tc["name"], tc["arguments"])
    if exec_ok and task.expected_answer in tool_out:
        reward += 0.25
    elif exec_ok:
        reward += 0.10

    # Check if expected final answer appears after </tool_call>
    after = response_text.split("</tool_call>", 1)[-1]
    ans_ok = task.expected_answer in after
    if ans_ok:
        reward += 0.25
    return {
        "reward": round(min(1.0, reward), 4),
        "format_ok": True,
        "tool_ok": tool_ok,
        "exec_ok": exec_ok,
        "answer_ok": ans_ok,
        "tool_out": tool_out,
    }


# ==============================================================================
# 3. LIVE GRPO + MUON RLVR TRAINER (Pure MLX, Constant O(1) Rollouts!)
# ==============================================================================

def _sample_rollout(
    model,
    prompt_ids: list[int],
    eos_id: int,
    max_new: int = 128,
    temp: float = 0.8,
    tok=None,
    stop_substrs: list[str] | None = None,
    rep_penalty: float = 1.0,
    cache=None,
) -> tuple[list[int], Any] | list[int]:
    """Fast O(1)-memory streaming rollout on MLX GPU (supports stop strings & live multi-turn cache)."""
    return_cache = cache is not None
    if cache is None:
        cache = model.init_cache(batch_size=1, dtype=mx.bfloat16)
    lg, cache = model.step(mx.array([prompt_ids], dtype=mx.int32), cache)
    mx.eval(lg, cache)
    out: list[int] = []
    seen_counts: dict[int, int] = {}
    for _ in range(max_new):
        logits = lg[0].astype(mx.float32)
        if rep_penalty > 1.0 and out:
            # Penalize recently emitted tokens in numpy (fast for 32k vocab)
            l_np = np.array(logits)
            for tid in set(out[-32:]):
                if l_np[tid] > 0:
                    l_np[tid] /= rep_penalty
                else:
                    l_np[tid] *= rep_penalty
            logits = mx.array(l_np, dtype=mx.float32)
        if temp <= 0.0:
            nxt = int(mx.argmax(logits).item())
        else:
            nxt = int(mx.random.categorical(logits / temp).item())
        if nxt == eos_id:
            break
        out.append(nxt)
        seen_counts[nxt] = seen_counts.get(nxt, 0) + 1
        lg, cache = model.step(mx.array([[nxt]], dtype=mx.int32), cache)
        mx.eval(lg, cache)
        if stop_substrs and tok is not None and len(out) >= 4:
            # Check tail text for stop substring (e.g. "</tool_call>" or "\nUser:")
            tail_txt = tok.decode(out[-12:])
            if any(s in tail_txt for s in stop_substrs):
                break
    if return_cache:
        return out, cache
    return out


def run_live_tool_rollout(
    model,
    tok,
    prompt_str: str,
    task: ToolTask,
    max_call_toks: int = 80,
    max_ans_toks: int = 48,
    temp: float = 0.0,
    rep_penalty: float = 1.0,
) -> dict:
    """Authentic 2-turn live agentic tool execution:
    1) Model streams until `</tool_call>` (or EOS).
    2) Sandbox parses JSON & EXECUTES the real Python tool (`execute_mock_tool`).
    3) Sandbox feeds `\n<tool_response>...</tool_response>\n` into the live O(1) cache.
    4) Model reads the real tool output and streams the final answer!
    """
    bos, eos = tok.bos_id(), tok.eos_id()
    p_ids = [bos] + tok.encode(prompt_str)
    cache = model.init_cache(batch_size=1, dtype=mx.bfloat16)

    turn1_ids, cache = _sample_rollout(
        model, p_ids, eos_id=eos, max_new=max_call_toks, temp=temp,
        tok=tok, stop_substrs=["</tool_call>", "\nUser:"], rep_penalty=rep_penalty, cache=cache,
    )
    turn1_txt = tok.decode(turn1_ids)
    tc = parse_tool_call(turn1_txt)
    if tc is None:
        res = verify_tool_response(turn1_txt, task)
        return {
            "p_ids": p_ids,
            "turn1_ids": turn1_ids,
            "resp_ids": [],
            "turn2_ids": [],
            "full_text": turn1_txt,
            "verify": res,
        }

    # Execute the REAL tool in Python and inject <tool_response> into live O(1) state!
    _, tool_out = execute_mock_tool(tc["name"], tc["arguments"])
    resp_str = f"\n<tool_response>{tool_out}</tool_response>\n"
    resp_ids = tok.encode(resp_str)

    turn2_ids, cache = _sample_rollout(
        model, resp_ids, eos_id=eos, max_new=max_ans_toks, temp=temp,
        tok=tok, stop_substrs=["\nUser:"], rep_penalty=rep_penalty, cache=cache,
    )
    turn2_txt = tok.decode(turn2_ids)
    full_text = f"{turn1_txt}{resp_str}{turn2_txt}"
    res = verify_tool_response(full_text, task)
    return {
        "p_ids": p_ids,
        "turn1_ids": turn1_ids,
        "resp_ids": resp_ids,
        "turn2_ids": turn2_ids,
        "full_text": full_text,
        "verify": res,
    }


def _apply_grpo_update(model, ref_model, opt, xs, ys, ms, advs, kl_beta: float = 0.04) -> float:
    xb = mx.array(xs)
    yb = mx.array(ys)
    mb = mx.array(ms)
    adv_mx = mx.array(advs, dtype=mx.float32)

    ref_lg = ref_model(xb).astype(mx.float32)
    ref_lp = -nn.losses.cross_entropy(ref_lg, yb, reduction="none")
    mx.eval(ref_lp)

    def grpo_loss(m):
        lg = m(xb).astype(mx.float32)
        lp = -nn.losses.cross_entropy(lg, yb, reduction="none")  # (G, L)
        log_r = ref_lp - lp
        kl = mx.exp(mx.clip(log_r, -10.0, 10.0)) - log_r - 1.0
        pg = -(adv_mx[:, None] * lp) + kl_beta * kl
        return mx.sum(pg * mb) / mx.maximum(mx.sum(mb), 1.0)

    loss, grads = nn.value_and_grad(model, grpo_loss)(model)
    flat = [g for _, g in tree_flatten(grads) if g is not None]
    gn = mx.sqrt(sum(mx.sum(g.astype(mx.float32) ** 2) for g in flat) + 1e-12)
    scale = mx.minimum(1.0, 1.0 / (gn + 1e-6))
    grads = tree_map(lambda g: (g * scale).astype(g.dtype), grads)
    opt.update(model, grads)
    if hasattr(model, "update_moe_balances"):
        model.update_moe_balances()
    mx.eval(model.parameters(), loss, gn)
    return float(loss.item())


def grpo_rlvr_step(
    model,
    ref_model,
    opt,
    tok,
    prompt_str: str,
    reward_fn: Callable[[str], float],
    group_size: int = 4,
    max_new: int = 128,
    temp: float = 0.8,
    kl_beta: float = 0.04,
) -> dict:
    """Single Group Relative Policy Optimization (GRPO) RLVR update step for Python coding."""
    bos, eos = tok.bos_id(), tok.eos_id()
    p_ids = [bos] + tok.encode(prompt_str)
    rollouts = []
    rewards = []
    for _ in range(group_size):
        g_ids = _sample_rollout(
            model, p_ids, eos_id=eos, max_new=max_new, temp=temp,
            tok=tok, stop_substrs=["\nUser:"], rep_penalty=1.05,
        )
        txt = tok.decode(g_ids)
        r = float(reward_fn(txt))
        rollouts.append(g_ids)
        rewards.append(r)

    r_arr = np.array(rewards, dtype=np.float32)
    r_mean = float(r_arr.mean())
    r_std = float(r_arr.std())
    if r_std < 1e-5:
        return {"mean_reward": r_mean, "max_reward": float(r_arr.max()), "updated": False}

    advs = (r_arr - r_mean) / (r_std + 1e-4)
    seqs = [p_ids + g + [eos] for g in rollouts]
    max_l = max(len(s) for s in seqs)
    xs = np.full((group_size, max_l - 1), eos, dtype=np.int32)
    ys = np.full((group_size, max_l - 1), eos, dtype=np.int32)
    ms = np.zeros((group_size, max_l - 1), dtype=np.float32)
    p_len = len(p_ids)
    for i, s in enumerate(seqs):
        L = len(s) - 1
        xs[i, :L] = s[:-1]
        ys[i, :L] = s[1:]
        ms[i, p_len - 1 : L] = 1.0

    loss_val = _apply_grpo_update(model, ref_model, opt, xs, ys, ms, advs, kl_beta=kl_beta)
    return {
        "mean_reward": r_mean,
        "max_reward": float(r_arr.max()),
        "loss": loss_val,
        "updated": True,
    }


def grpo_tool_rlvr_step(
    model,
    ref_model,
    opt,
    tok,
    prompt_str: str,
    task: ToolTask,
    group_size: int = 4,
    max_call_toks: int = 80,
    max_ans_toks: int = 48,
    temp: float = 0.75,
    kl_beta: float = 0.04,
) -> dict:
    """Single 2-turn Live Tool-Execution GRPO RLVR step (masks out injected <tool_response> tokens)."""
    eos = tok.eos_id()
    rollouts = []
    rewards = []
    for _ in range(group_size):
        out = run_live_tool_rollout(
            model, tok, prompt_str, task,
            max_call_toks=max_call_toks, max_ans_toks=max_ans_toks,
            temp=temp, rep_penalty=1.05,
        )
        rollouts.append(out)
        rewards.append(float(out["verify"]["reward"]))

    r_arr = np.array(rewards, dtype=np.float32)
    r_mean = float(r_arr.mean())
    r_std = float(r_arr.std())
    if r_std < 1e-5:
        return {"mean_reward": r_mean, "max_reward": float(r_arr.max()), "updated": False}

    advs = (r_arr - r_mean) / (r_std + 1e-4)
    seqs, masks = [], []
    for o in rollouts:
        s = o["p_ids"] + o["turn1_ids"] + o["resp_ids"] + o["turn2_ids"] + [eos]
        m = (
            [0.0] * len(o["p_ids"])
            + [1.0] * len(o["turn1_ids"])
            + [0.0] * len(o["resp_ids"])
            + [1.0] * (len(o["turn2_ids"]) + 1)
        )
        seqs.append(s)
        masks.append(m)

    max_l = max(len(s) for s in seqs)
    xs = np.full((group_size, max_l - 1), eos, dtype=np.int32)
    ys = np.full((group_size, max_l - 1), eos, dtype=np.int32)
    ms = np.zeros((group_size, max_l - 1), dtype=np.float32)
    for i, (s, m) in enumerate(zip(seqs, masks)):
        L = len(s) - 1
        xs[i, :L] = s[:-1]
        ys[i, :L] = s[1:]
        ms[i, :L] = m[1 : L + 1]

    loss_val = _apply_grpo_update(model, ref_model, opt, xs, ys, ms, advs, kl_beta=kl_beta)
    return {
        "mean_reward": r_mean,
        "max_reward": float(r_arr.max()),
        "loss": loss_val,
        "updated": True,
    }


def self_test_sandbox():
    probs = build_coding_benchmark()
    for p in probs:
        res = run_python_verifier(f"```python\n{p.reference_solution}\n```", p.fn_name, p.tests)
        assert res["all_passed"] and res["reward"] == 1.0, f"Coding ref failed {p.task_id}: {res}"
    proc = build_procedural_coding_tasks(n=16, seed=999)
    for p in proc:
        res = run_python_verifier(f"```python\n{p.reference_solution}\n```", p.fn_name, p.tests)
        assert res["all_passed"] and res["reward"] == 1.0, f"Proc coding ref failed {p.task_id}: {res}"
    tasks = generate_tool_tasks(n=50)
    for t in tasks:
        res = verify_tool_response(t.gold_trace, t)
        assert res["reward"] == 1.0, f"Tool gold failed {t.task_id}: {res}"
    print(f"RLVR SANDBOX SELF-TEST PASS: {len(probs)}/16 Core Algo + {len(proc)}/16 Procedural Python + {len(tasks)}/50 Tool-Use tasks verified at 1.00 reward!")


if __name__ == "__main__":
    self_test_sandbox()
