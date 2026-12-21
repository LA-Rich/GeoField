"""48 Deterministic Multi-File Python Engineering Tasks for GeoField v12 Agentic RLVR.

Split strictly into:
  - 32 TRAIN tasks (`split == "train"`) used for multi-turn GRPO/DAPO rollouts
  - 16 HELD-OUT TEST tasks (`split == "test"`) NEVER seen during training, used for
    apples-to-apples `GeoField v11` vs `GeoField v12` head-to-head agentic evaluation!

Every single task ships with:
  - Broken multi-file workspace (2–3 files) that MUST FAIL `test_command` initially
  - Verified reference fix that MUST PASS `test_command` (checked by `--verify-all`)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import shutil
import subprocess
import tempfile
from pathlib import Path


@dataclass
class AgenticRepoTask:
    task_id: str
    split: str  # "train" or "test"
    category: str
    prompt: str
    files: dict[str, str]
    test_command: str
    reference_files: dict[str, str] = field(default_factory=dict)
    hidden_test_files: dict[str, str] = field(default_factory=dict)
    max_turns: int = 6


def _t(
    tid: str,
    split: str,
    cat: str,
    prompt: str,
    files: dict[str, str],
    test_file: str,
    ref_files: dict[str, str],
) -> AgenticRepoTask:
    return AgenticRepoTask(
        task_id=tid,
        split=split,
        category=cat,
        prompt=prompt,
        files=files,
        test_command=f"python3 -m unittest -v {test_file}",
        reference_files=ref_files,
        max_turns=6,
    )


def build_v12_agentic_tasks() -> list[AgenticRepoTask]:
    tasks: list[AgenticRepoTask] = []

    # ---- 1. Parametric multi-file stateful/algorithmic bugfix families (36 tasks) ----
    # Family A: TTL + LRU / LFU / Size-bounded caches (4 train + 2 test)
    for idx, (split, cap, ttl, name) in enumerate([
        ("train", 2, 10.0, "cache_ttl_lru_a"),
        ("train", 3, 5.0, "cache_ttl_lru_b"),
        ("train", 4, 20.0, "cache_ttl_lru_c"),
        ("train", 2, 15.0, "cache_ttl_lru_d"),
        ("test", 3, 12.0, "cache_ttl_lru_eval1"),
        ("test", 2, 8.0, "cache_ttl_lru_eval2"),
    ]):
        tasks.append(_t(
            name, split, "state_cache",
            f"Fix `cache.py` so `TTLCache` (default cap={cap}, ttl={ttl}) purges expired entries before capacity eviction in `put()` and refreshes LRU recency in `get()`. Verify with `run_tests` and stop immediately once tests pass.",
            {
                "models.py": f"DEFAULT_CAP = {cap}\nDEFAULT_TTL = {ttl}\n",
                "cache.py": (
                    "from collections import OrderedDict\nfrom models import DEFAULT_CAP, DEFAULT_TTL\n"
                    "class TTLCache:\n"
                    "    def __init__(self, cap=DEFAULT_CAP, ttl=DEFAULT_TTL):\n"
                    "        self.cap, self.ttl, self.data = cap, ttl, OrderedDict()\n"
                    "    def get(self, k, now: float):\n"
                    "        if k not in self.data: return None\n"
                    "        v, exp = self.data[k]\n"
                    "        if now >= exp:\n"
                    "            del self.data[k]\n"
                    "            return None\n"
                    "        return v\n"
                    "    def put(self, k, v, now: float):\n"
                    "        if len(self.data) >= self.cap and k not in self.data:\n"
                    "            self.data.popitem(last=False)\n"
                    "        self.data[k] = (v, now + self.ttl)\n"
                ),
                "test_cache.py": (
                    "import unittest\nfrom cache import TTLCache\n"
                    "class T(unittest.TestCase):\n"
                    "    def test_lru_ttl(self):\n"
                    f"        c = TTLCache(cap=2, ttl={ttl})\n"
                    "        c.put('a', 1, 0.0); c.put('b', 2, 1.0)\n"
                    "        self.assertEqual(c.get('a', 2.0), 1)\n"
                    "        c.put('c', 3, 3.0)\n"
                    "        self.assertIsNone(c.get('b', 4.0))\n"
                    "        self.assertEqual(c.get('a', 4.0), 1)\n"
                    f"        c.put('d', 4, {ttl + 1.0})\n"
                    f"        self.assertEqual(c.get('c', {ttl + 1.5}), 3)\n"
                    f"        self.assertEqual(c.get('d', {ttl + 1.5}), 4)\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
            "test_cache.py",
            {
                "cache.py": (
                    "from collections import OrderedDict\nfrom models import DEFAULT_CAP, DEFAULT_TTL\n"
                    "class TTLCache:\n"
                    "    def __init__(self, cap=DEFAULT_CAP, ttl=DEFAULT_TTL):\n"
                    "        self.cap, self.ttl, self.data = cap, ttl, OrderedDict()\n"
                    "    def _purge(self, now: float):\n"
                    "        for k in [kk for kk, (_, exp) in self.data.items() if now >= exp]:\n"
                    "            del self.data[k]\n"
                    "    def get(self, k, now: float):\n"
                    "        if k not in self.data: return None\n"
                    "        v, exp = self.data[k]\n"
                    "        if now >= exp:\n"
                    "            del self.data[k]\n"
                    "            return None\n"
                    "        self.data.move_to_end(k)\n"
                    "        return v\n"
                    "    def put(self, k, v, now: float):\n"
                    "        self._purge(now)\n"
                    "        if k in self.data:\n"
                    "            self.data.move_to_end(k)\n"
                    "        elif len(self.data) >= self.cap:\n"
                    "            self.data.popitem(last=False)\n"
                    "        self.data[k] = (v, now + self.ttl)\n"
                ),
            },
        ))

    # Family B: Token-Bucket Rate Limiter (4 train + 2 test)
    for split, rate, burst, name in [
        ("train", 2.0, 4.0, "ratelimit_a"),
        ("train", 5.0, 10.0, "ratelimit_b"),
        ("train", 1.0, 3.0, "ratelimit_c"),
        ("train", 4.0, 8.0, "ratelimit_d"),
        ("test", 3.0, 6.0, "ratelimit_eval1"),
        ("test", 2.5, 5.0, "ratelimit_eval2"),
    ]:
        tasks.append(_t(
            name, split, "rate_limiter",
            "Fix `limiter.py` so `TokenBucket.allow(now, cost=1.0)` refills tokens linearly at `rate` per second capped at `burst`, ignores backward timestamps (`now < last_t`), and ONLY deducts `cost` when sufficient tokens exist. Run `run_tests` and stop once green.",
            {
                "config.py": f"RATE = {rate}\nBURST = {burst}\n",
                "limiter.py": (
                    "from config import RATE, BURST\n"
                    "class TokenBucket:\n"
                    "    def __init__(self, rate=RATE, burst=BURST, start_t=0.0):\n"
                    "        self.rate, self.burst = float(rate), float(burst)\n"
                    "        self.tokens, self.last_t = float(burst), float(start_t)\n"
                    "    def allow(self, now: float, cost: float = 1.0) -> bool:\n"
                    "        self.tokens += (now - self.last_t) * self.rate\n"
                    "        self.last_t = now\n"
                    "        self.tokens -= cost\n"
                    "        return self.tokens >= 0\n"
                ),
                "test_limiter.py": (
                    "import unittest\nfrom limiter import TokenBucket\n"
                    "class T(unittest.TestCase):\n"
                    "    def test_bucket(self):\n"
                    f"        b = TokenBucket(rate={rate}, burst={burst}, start_t=0.0)\n"
                    f"        self.assertTrue(b.allow(0.0, {burst}))\n"
                    "        self.assertFalse(b.allow(0.0, 1.0))\n"
                    "        self.assertFalse(b.allow(-5.0, 1.0))\n"
                    f"        self.assertTrue(b.allow(100.0, {burst}))\n"
                    "        self.assertFalse(b.allow(100.0, 0.1))\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
            "test_limiter.py",
            {
                "limiter.py": (
                    "from config import RATE, BURST\n"
                    "class TokenBucket:\n"
                    "    def __init__(self, rate=RATE, burst=BURST, start_t=0.0):\n"
                    "        self.rate, self.burst = float(rate), float(burst)\n"
                    "        self.tokens, self.last_t = float(burst), float(start_t)\n"
                    "    def allow(self, now: float, cost: float = 1.0) -> bool:\n"
                    "        if now > self.last_t:\n"
                    "            self.tokens = min(self.burst, self.tokens + (now - self.last_t) * self.rate)\n"
                    "            self.last_t = now\n"
                    "        if self.tokens + 1e-12 >= cost:\n"
                    "            self.tokens = max(0.0, self.tokens - cost)\n"
                    "            return True\n"
                    "        return False\n"
                ),
            },
        ))

    # Family C: Transactional KV Store with Nested Savepoints (4 train + 2 test)
    for split, default_ns, name in [
        ("train", "app", "tx_kv_a"),
        ("train", "auth", "tx_kv_b"),
        ("train", "billing", "tx_kv_c"),
        ("train", "cache", "tx_kv_d"),
        ("test", "ledger", "tx_kv_eval1"),
        ("test", "session", "tx_kv_eval2"),
    ]:
        tasks.append(_t(
            name, split, "transactions",
            "Fix `store.py` so `TxStore` supports nested `begin()`, `commit()`, `rollback()`, `set(k, v)`, `delete(k)`, and `get(k)` including tombstones when deleting a key inside an active transaction. Run `run_tests` and stop once tests pass.",
            {
                "errors.py": "class NoActiveTx(RuntimeError): pass\n",
                "store.py": (
                    "from errors import NoActiveTx\n"
                    "class TxStore:\n"
                    f"    def __init__(self, ns={default_ns!r}):\n"
                    "        self.ns = ns\n"
                    "        self.base = {}\n"
                    "        self.stack = []\n"
                    "    def begin(self): self.stack.append({})\n"
                    "    def set(self, k, v):\n"
                    "        (self.stack[-1] if self.stack else self.base)[k] = v\n"
                    "    def delete(self, k):\n"
                    "        target = self.stack[-1] if self.stack else self.base\n"
                    "        target.pop(k, None)\n"
                    "    def get(self, k, default=None):\n"
                    "        for frame in reversed(self.stack):\n"
                    "            if k in frame: return frame[k]\n"
                    "        return self.base.get(k, default)\n"
                    "    def rollback(self):\n"
                    "        if not self.stack: raise NoActiveTx()\n"
                    "        self.stack.pop()\n"
                    "    def commit(self):\n"
                    "        if not self.stack: raise NoActiveTx()\n"
                    "        top = self.stack.pop()\n"
                    "        (self.stack[-1] if self.stack else self.base).update(top)\n"
                ),
                "test_store.py": (
                    "import unittest\nfrom store import TxStore\nfrom errors import NoActiveTx\n"
                    "class T(unittest.TestCase):\n"
                    "    def test_nested_delete_and_rollback(self):\n"
                    "        s = TxStore(); s.set('x', 1)\n"
                    "        s.begin(); s.delete('x')\n"
                    "        self.assertIsNone(s.get('x'))\n"
                    "        s.begin(); s.set('x', 2); s.rollback()\n"
                    "        self.assertIsNone(s.get('x'))\n"
                    "        s.commit()\n"
                    "        self.assertIsNone(s.get('x'))\n"
                    "        with self.assertRaises(NoActiveTx): s.commit()\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
            "test_store.py",
            {
                "store.py": (
                    "from errors import NoActiveTx\n"
                    "_DELETED = object()\n"
                    "class TxStore:\n"
                    f"    def __init__(self, ns={default_ns!r}):\n"
                    "        self.ns = ns\n"
                    "        self.base = {}\n"
                    "        self.stack = []\n"
                    "    def begin(self): self.stack.append({})\n"
                    "    def set(self, k, v):\n"
                    "        (self.stack[-1] if self.stack else self.base)[k] = v\n"
                    "    def delete(self, k):\n"
                    "        if self.stack:\n"
                    "            self.stack[-1][k] = _DELETED\n"
                    "        else:\n"
                    "            self.base.pop(k, None)\n"
                    "    def get(self, k, default=None):\n"
                    "        for frame in reversed(self.stack):\n"
                    "            if k in frame:\n"
                    "                return default if frame[k] is _DELETED else frame[k]\n"
                    "        return self.base.get(k, default)\n"
                    "    def rollback(self):\n"
                    "        if not self.stack: raise NoActiveTx()\n"
                    "        self.stack.pop()\n"
                    "    def commit(self):\n"
                    "        if not self.stack: raise NoActiveTx()\n"
                    "        top = self.stack.pop()\n"
                    "        if self.stack:\n"
                    "            self.stack[-1].update(top)\n"
                    "        else:\n"
                    "            for k, v in top.items():\n"
                    "                if v is _DELETED: self.base.pop(k, None)\n"
                    "                else: self.base[k] = v\n"
                ),
            },
        ))

    # Family D: DAG Topological Sort + Cycle Detection + Deterministic Lex Order (4 train + 2 test)
    for split, tag, name in [
        ("train", "build", "dag_topo_a"),
        ("train", "sched", "dag_topo_b"),
        ("train", "pipe", "dag_topo_c"),
        ("train", "pkg", "dag_topo_d"),
        ("test", "deploy", "dag_topo_eval1"),
        ("test", "graph", "dag_topo_eval2"),
    ]:
        tasks.append(_t(
            name, split, "graphs",
            "Fix `planner.py` so `topo_order(deps)` returns the lexicographically smallest valid build order (where `deps[node]` is the list of prerequisites that must run BEFORE `node`) and raises `CycleError` on any cycle. Run `run_tests` and stop once passing.",
            {
                "exceptions.py": "class CycleError(ValueError): pass\n",
                "planner.py": (
                    "from exceptions import CycleError\n"
                    "def topo_order(deps: dict[str, list[str]]) -> list[str]:\n"
                    "    return sorted(deps.keys())\n"
                ),
                "test_planner.py": (
                    "import unittest\nfrom planner import topo_order\nfrom exceptions import CycleError\n"
                    "class T(unittest.TestCase):\n"
                    "    def test_lex_and_cycle(self):\n"
                    f"        g = {{'{tag}_c': ['{tag}_a', '{tag}_b'], '{tag}_b': ['{tag}_a'], '{tag}_a': [], '{tag}_d': []}}\n"
                    f"        self.assertEqual(topo_order(g), ['{tag}_a', '{tag}_b', '{tag}_c', '{tag}_d'])\n"
                    "        g2 = {'x': ['y'], 'y': ['z'], 'z': ['x']}\n"
                    "        with self.assertRaises(CycleError): topo_order(g2)\n"
                    "        # Implicit prerequisite not in top-level keys\n"
                    "        self.assertEqual(topo_order({'b': ['a']}), ['a', 'b'])\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
            "test_planner.py",
            {
                "planner.py": (
                    "import heapq\nfrom exceptions import CycleError\n"
                    "def topo_order(deps: dict[str, list[str]]) -> list[str]:\n"
                    "    nodes = set(deps.keys())\n"
                    "    for ps in deps.values(): nodes.update(ps)\n"
                    "    indeg = {n: 0 for n in nodes}\n"
                    "    adj = {n: [] for n in nodes}\n"
                    "    for n, ps in deps.items():\n"
                    "        for p in set(ps):\n"
                    "            adj[p].append(n)\n"
                    "            indeg[n] += 1\n"
                    "    heap = [n for n, d in indeg.items() if d == 0]\n"
                    "    heapq.heapify(heap)\n"
                    "    out = []\n"
                    "    while heap:\n"
                    "        u = heapq.heappop(heap)\n"
                    "        out.append(u)\n"
                    "        for v in adj[u]:\n"
                    "            indeg[v] -= 1\n"
                    "            if indeg[v] == 0: heapq.heappush(heap, v)\n"
                    "    if len(out) != len(nodes): raise CycleError('cycle detected')\n"
                    "    return out\n"
                ),
            },
        ))

    # Family E: URL Path Router with Params & Static Priority (4 train + 2 test)
    for split, prefix, name in [
        ("train", "api", "router_a"),
        ("train", "v1", "router_b"),
        ("train", "svc", "router_c"),
        ("train", "web", "router_d"),
        ("test", "v2", "router_eval1"),
        ("test", "edge", "router_eval2"),
    ]:
        tasks.append(_t(
            name, split, "routing",
            "Fix `router.py` so `Router.match(method, path)` extracts `:param` path variables, strips query strings (`?foo=bar`), ignores trailing slashes, and prioritizes exact static segments over `:param` segments regardless of registration order. Verify and stop immediately.",
            {
                "router.py": (
                    "class Router:\n"
                    "    def __init__(self):\n"
                    "        self.routes = []\n"
                    "    def add(self, method: str, pattern: str, handler: str):\n"
                    "        self.routes.append((method.upper(), pattern, handler))\n"
                    "    def match(self, method: str, path: str):\n"
                    "        for m, pat, h in self.routes:\n"
                    "            if m == method.upper() and pat == path:\n"
                    "                return h, {}\n"
                    "        return None, {}\n"
                ),
                "test_router.py": (
                    "import unittest\nfrom router import Router\n"
                    "class T(unittest.TestCase):\n"
                    "    def test_routes(self):\n"
                    "        r = Router()\n"
                    f"        r.add('GET', '/{prefix}/users/:id', 'user_by_id')\n"
                    f"        r.add('GET', '/{prefix}/users/me', 'user_me')\n"
                    f"        r.add('POST', '/{prefix}/users/:id/roles/:role', 'add_role')\n"
                    f"        self.assertEqual(r.match('GET', '/{prefix}/users/me/?verbose=1'), ('user_me', {{}}))\n"
                    f"        self.assertEqual(r.match('GET', '/{prefix}/users/42?x=1'), ('user_by_id', {{'id': '42'}}))\n"
                    f"        self.assertEqual(r.match('POST', '/{prefix}/users/7/roles/admin'), ('add_role', {{'id': '7', 'role': 'admin'}}))\n"
                    f"        self.assertEqual(r.match('DELETE', '/{prefix}/users/42'), (None, {{}}))\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
            "test_router.py",
            {
                "router.py": (
                    "class Router:\n"
                    "    def __init__(self):\n"
                    "        self.routes = []\n"
                    "    @staticmethod\n"
                    "    def _parts(p: str) -> list[str]:\n"
                    "        p = p.split('?', 1)[0].strip('/')\n"
                    "        return [s for s in p.split('/') if s] if p else []\n"
                    "    def add(self, method: str, pattern: str, handler: str):\n"
                    "        parts = self._parts(pattern)\n"
                    "        static_score = sum(1 for s in parts if not s.startswith(':'))\n"
                    "        self.routes.append((method.upper(), parts, static_score, handler))\n"
                    "    def match(self, method: str, path: str):\n"
                    "        m = method.upper()\n"
                    "        segs = self._parts(path)\n"
                    "        best = None\n"
                    "        for rm, rparts, score, h in self.routes:\n"
                    "            if rm != m or len(rparts) != len(segs): continue\n"
                    "            params = {}\n"
                    "            ok = True\n"
                    "            for rp, sp in zip(rparts, segs):\n"
                    "                if rp.startswith(':'): params[rp[1:]] = sp\n"
                    "                elif rp != sp: ok = False; break\n"
                    "            if ok and (best is None or score > best[0]):\n"
                    "                best = (score, h, params)\n"
                    "        return (best[1], best[2]) if best else (None, {})\n"
                ),
            },
        ))

    # Family F: Interval Merger + Free Slot Finder (4 train + 2 test)
    for split, day_end, name in [
        ("train", 100, "intervals_a"),
        ("train", 480, "intervals_b"),
        ("train", 60, "intervals_c"),
        ("train", 240, "intervals_d"),
        ("test", 120, "intervals_eval1"),
        ("test", 300, "intervals_eval2"),
    ]:
        tasks.append(_t(
            name, split, "intervals",
            f"Fix `calendar_ops.py` so `merge_busy(intervals)` merges overlapping/touching `[start, end]` intervals and `free_slots(intervals, window=(0, {day_end}), min_len=1)` returns uncovered gaps within `window` of length >= `min_len`. Run `run_tests` and stop once passing.",
            {
                "calendar_ops.py": (
                    "def merge_busy(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
                    "    return sorted(intervals)\n"
                    f"def free_slots(intervals, window=(0, {day_end}), min_len=1):\n"
                    "    return [window]\n"
                ),
                "test_calendar.py": (
                    "import unittest\nfrom calendar_ops import merge_busy, free_slots\n"
                    "class T(unittest.TestCase):\n"
                    "    def test_merge_and_free(self):\n"
                    "        self.assertEqual(merge_busy([(10, 20), (5, 10), (25, 30), (18, 22)]), [(5, 22), (25, 30)])\n"
                    f"        gaps = free_slots([(-5, 10), (20, 30), (25, 40)], window=(0, {day_end}), min_len=10)\n"
                    f"        self.assertEqual(gaps, [(10, 20), (40, {day_end})])\n"
                    "        self.assertEqual(free_slots([(0, 10)], window=(0, 10), min_len=1), [])\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
            "test_calendar.py",
            {
                "calendar_ops.py": (
                    "def merge_busy(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
                    "    valid = sorted((a, b) for a, b in intervals if b > a)\n"
                    "    out = []\n"
                    "    for a, b in valid:\n"
                    "        if not out or a > out[-1][1]:\n"
                    "            out.append((a, b))\n"
                    "        else:\n"
                    "            out[-1] = (out[-1][0], max(out[-1][1], b))\n"
                    "    return out\n"
                    f"def free_slots(intervals, window=(0, {day_end}), min_len=1):\n"
                    "    w0, w1 = window\n"
                    "    clipped = [(max(w0, a), min(w1, b)) for a, b in intervals if min(w1, b) > max(w0, a)]\n"
                    "    busy = merge_busy(clipped)\n"
                    "    gaps, cur = [], w0\n"
                    "    for a, b in busy:\n"
                    "        if a - cur >= min_len: gaps.append((cur, a))\n"
                    "        cur = max(cur, b)\n"
                    "    if w1 - cur >= min_len: gaps.append((cur, w1))\n"
                    "    return gaps\n"
                ),
            },
        ))

    # ---- 2. 12 Specialized Lumi / GeoField / Systems Multi-File Tasks (8 train + 4 test) ----
    # Train 1: Short entity ID phrase matching (real lumi_geofield bug!)
    tasks.append(_t(
        "lumi_mem_short_id", "train", "lumi_memory",
        "In `mem.py`, `phrase_matches` drops short IDs like `00`, `01`, `v1`, `v2` causing `service_00` and `service_01` to collide. Fix `mem.py` so short IDs are preserved while English glue words (`of`, `in`, `to`, `a`) are ignored. Run `run_tests` and stop immediately once passing.",
        {
            "mem.py": (
                "import re\n"
                "def phrase_matches(phrase: str, query: str) -> bool:\n"
                "    p_toks = re.findall(r'[a-z0-9]+', phrase.lower())\n"
                "    q_set = set(re.findall(r'[a-z0-9]+', query.lower()))\n"
                "    req = [t for t in p_toks if not (len(t) < 3 and len(p_toks) > 1)]\n"
                "    return bool(req) and all(t in q_set for t in req)\n"
            ),
            "test_mem.py": (
                "import unittest\nfrom mem import phrase_matches\n"
                "class T(unittest.TestCase):\n"
                "    def test_ids(self):\n"
                "        self.assertTrue(phrase_matches('service_01', 'check service_01 port'))\n"
                "        self.assertFalse(phrase_matches('service_01', 'check service_02 port'))\n"
                "        self.assertFalse(phrase_matches('api_v1', 'check api_v2 status'))\n"
                "        self.assertTrue(phrase_matches('Project of Orion', 'Orion project'))\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "test_mem.py",
        {
            "mem.py": (
                "import re\n"
                "STOP = {'a','an','of','in','to','on','at','by','or','is','as','it'}\n"
                "def phrase_matches(phrase: str, query: str) -> bool:\n"
                "    p_toks = re.findall(r'[a-z0-9]+', phrase.lower())\n"
                "    q_set = set(re.findall(r'[a-z0-9]+', query.lower()))\n"
                "    req = [t for t in p_toks if not (len(t) < 3 and len(p_toks) > 1 and t in STOP)]\n"
                "    return bool(req) and all(t in q_set for t in req)\n"
            ),
        },
    ))

    # Train 2: GEAR 2-bit source doubt gate
    tasks.append(_t(
        "lumi_gear_doubt_veto", "train", "gear_memory",
        "Implement 2-bit GEAR source doubt tracking in `gate.py`: `record_outcome(source, ok)` adds +3 (clamped to 3) on `ok=False` and subtracts 1 (clamped to 0) on `ok=True`. `can_commit(source)` returns False whenever `doubt >= 2`. Verify with `run_tests` and stop.",
        {
            "gate.py": (
                "class DoubtGate:\n"
                "    def __init__(self): self.doubt = {}\n"
                "    def record_outcome(self, source: str, ok: bool) -> int: return 0\n"
                "    def can_commit(self, source: str) -> bool: return True\n"
            ),
            "test_gate.py": (
                "import unittest\nfrom gate import DoubtGate\n"
                "class T(unittest.TestCase):\n"
                "    def test_doubt(self):\n"
                "        g = DoubtGate()\n"
                "        self.assertTrue(g.can_commit('auto'))\n"
                "        self.assertEqual(g.record_outcome('auto', False), 3)\n"
                "        self.assertFalse(g.can_commit('auto'))\n"
                "        self.assertEqual(g.record_outcome('auto', True), 2)\n"
                "        self.assertFalse(g.can_commit('auto'))\n"
                "        self.assertEqual(g.record_outcome('auto', True), 1)\n"
                "        self.assertTrue(g.can_commit('auto'))\n"
                "        self.assertEqual(g.record_outcome('auto', True), 0)\n"
                "        self.assertEqual(g.record_outcome('auto', True), 0)\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "test_gate.py",
        {
            "gate.py": (
                "class DoubtGate:\n"
                "    def __init__(self): self.doubt = {}\n"
                "    def record_outcome(self, source: str, ok: bool) -> int:\n"
                "        cur = self.doubt.get(source, 0)\n"
                "        nxt = max(0, cur - 1) if ok else min(3, cur + 3)\n"
                "        self.doubt[source] = nxt\n"
                "        return nxt\n"
                "    def can_commit(self, source: str) -> bool:\n"
                "        return self.doubt.get(source, 0) < 2\n"
            ),
        },
    ))

    # Train 3: Secret & PII Scrubber (like lumi_geofield/scrub.py)
    tasks.append(_t(
        "lumi_secret_scrubber", "train", "security",
        "Fix `scrubber.py` so `scrub(text)` redacts `hf_[A-Za-z0-9]{10,}`, `sk-[A-Za-z0-9_-]{10,}`, `Bearer <token>`, and `/Users/<name>/` paths (to `/Users/[USER]/`), returning `(redacted_text, count)`. Verify with `run_tests` and stop.",
        {
            "scrubber.py": "def scrub(text: str):\n    return text, 0\n",
            "test_scrubber.py": (
                "import unittest\nfrom scrubber import scrub\n"
                "class T(unittest.TestCase):\n"
                "    def test_scrub(self):\n"
                "        s, n = scrub('tok=hf_AbCdEf1234567890 key=sk-proj_123456789012 /Users/alice/code Bearer xyz987654')\n"
                "        self.assertNotIn('hf_AbCd', s)\n"
                "        self.assertNotIn('sk-proj_', s)\n"
                "        self.assertNotIn('alice', s)\n"
                "        self.assertNotIn('xyz987654', s)\n"
                "        self.assertIn('/Users/[USER]/', s)\n"
                "        self.assertEqual(n, 4)\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "test_scrubber.py",
        {
            "scrubber.py": (
                "import re\n"
                "RULES = [\n"
                "    (re.compile(r'hf_[A-Za-z0-9]{10,}'), '[REDACTED_HF]'),\n"
                "    (re.compile(r'sk-[A-Za-z0-9_-]{10,}'), '[REDACTED_KEY]'),\n"
                "    (re.compile(r'Bearer\\s+[A-Za-z0-9._-]+'), 'Bearer [REDACTED]'),\n"
                "    (re.compile(r'/Users/[^/\\s]+/'), '/Users/[USER]/'),\n"
                "]\n"
                "def scrub(text: str):\n"
                "    total = 0\n"
                "    for pat, rep in RULES:\n"
                "        text, k = pat.subn(rep, text)\n"
                "        total += k\n"
                "    return text, total\n"
            ),
        },
    ))

    # Train 4: Streaming <think> tag splitter across arbitrary chunk boundaries
    tasks.append(_t(
        "lumi_think_splitter", "train", "streaming",
        "Fix `splitter.py` so `ThinkSplitter.feed(chunk)` and `flush()` split text containing `<think>...</think>` into `(reasoning_str, content_str)` even when `<think>` or `</think>` is split across arbitrary 1-byte or 3-byte chunks. Verify and stop.",
        {
            "splitter.py": (
                "class ThinkSplitter:\n"
                "    def __init__(self): self.in_think = False\n"
                "    def feed(self, chunk: str): return '', chunk\n"
                "    def flush(self): return '', ''\n"
            ),
            "test_splitter.py": (
                "import unittest\nfrom splitter import ThinkSplitter\n"
                "class T(unittest.TestCase):\n"
                "    def test_chunks(self):\n"
                "        raw = '<think>step 1 + 2</think>Final answer!'\n"
                "        for step in (1, 3, 7, 50):\n"
                "            sp = ThinkSplitter()\n"
                "            r_all, c_all = [], []\n"
                "            for i in range(0, len(raw), step):\n"
                "                r, c = sp.feed(raw[i:i+step])\n"
                "                r_all.append(r); c_all.append(c)\n"
                "            r, c = sp.flush(); r_all.append(r); c_all.append(c)\n"
                "            self.assertEqual(''.join(r_all), 'step 1 + 2')\n"
                "            self.assertEqual(''.join(c_all), 'Final answer!')\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "test_splitter.py",
        {
            "splitter.py": (
                "class ThinkSplitter:\n"
                "    OPEN = '<think>'\n    CLOSE = '</think>'\n"
                "    def __init__(self):\n"
                "        self.in_think = False\n"
                "        self.buf = ''\n"
                "    def feed(self, chunk: str):\n"
                "        self.buf += chunk\n"
                "        r_out, c_out = [], []\n"
                "        while self.buf:\n"
                "            tag = self.CLOSE if self.in_think else self.OPEN\n"
                "            idx = self.buf.find(tag)\n"
                "            if idx != -1:\n"
                "                (r_out if self.in_think else c_out).append(self.buf[:idx])\n"
                "                self.buf = self.buf[idx + len(tag):]\n"
                "                self.in_think = not self.in_think\n"
                "                continue\n"
                "            keep = 0\n"
                "            for k in range(1, min(len(tag), len(self.buf)) + 1):\n"
                "                if tag.startswith(self.buf[-k:]): keep = k\n"
                "            emit = self.buf[:-keep] if keep else self.buf\n"
                "            if emit: (r_out if self.in_think else c_out).append(emit)\n"
                "            self.buf = self.buf[-keep:] if keep else ''\n"
                "            break\n"
                "        return ''.join(r_out), ''.join(c_out)\n"
                "    def flush(self):\n"
                "        rem, self.buf = self.buf, ''\n"
                "        return (rem, '') if self.in_think else ('', rem)\n"
            ),
        },
    ))

    # Train 5: Circuit Breaker state machine
    tasks.append(_t(
        "sys_circuit_breaker", "train", "reliability",
        "Fix `breaker.py` to implement CLOSED -> OPEN (after `fail_threshold` consecutive failures) -> HALF_OPEN (after `cooldown` seconds) -> CLOSED (on 1 success in HALF_OPEN) or OPEN (on failure in HALF_OPEN). Verify with `run_tests` and stop.",
        {
            "breaker.py": (
                "class CircuitBreaker:\n"
                "    def __init__(self, fail_threshold=3, cooldown=10.0):\n"
                "        self.fail_threshold, self.cooldown = fail_threshold, cooldown\n"
                "        self.state = 'CLOSED'\n"
                "    def allow(self, now: float) -> bool: return True\n"
                "    def on_success(self, now: float): pass\n"
                "    def on_failure(self, now: float): pass\n"
            ),
            "test_breaker.py": (
                "import unittest\nfrom breaker import CircuitBreaker\n"
                "class T(unittest.TestCase):\n"
                "    def test_transitions(self):\n"
                "        cb = CircuitBreaker(fail_threshold=2, cooldown=5.0)\n"
                "        cb.on_failure(1.0); self.assertEqual(cb.state, 'CLOSED')\n"
                "        cb.on_failure(2.0); self.assertEqual(cb.state, 'OPEN')\n"
                "        self.assertFalse(cb.allow(6.0))\n"
                "        self.assertTrue(cb.allow(7.0)); self.assertEqual(cb.state, 'HALF_OPEN')\n"
                "        cb.on_failure(7.1); self.assertEqual(cb.state, 'OPEN')\n"
                "        self.assertTrue(cb.allow(12.2)); cb.on_success(12.3)\n"
                "        self.assertEqual(cb.state, 'CLOSED')\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "test_breaker.py",
        {
            "breaker.py": (
                "class CircuitBreaker:\n"
                "    def __init__(self, fail_threshold=3, cooldown=10.0):\n"
                "        self.fail_threshold, self.cooldown = fail_threshold, cooldown\n"
                "        self.state = 'CLOSED'\n"
                "        self.fails = 0\n"
                "        self.opened_at = 0.0\n"
                "    def allow(self, now: float) -> bool:\n"
                "        if self.state == 'OPEN':\n"
                "            if now - self.opened_at >= self.cooldown:\n"
                "                self.state = 'HALF_OPEN'\n"
                "                return True\n"
                "            return False\n"
                "        return True\n"
                "    def on_success(self, now: float):\n"
                "        self.fails = 0\n"
                "        self.state = 'CLOSED'\n"
                "    def on_failure(self, now: float):\n"
                "        if self.state == 'HALF_OPEN':\n"
                "            self.state = 'OPEN'; self.opened_at = now; return\n"
                "        self.fails += 1\n"
                "        if self.fails >= self.fail_threshold:\n"
                "            self.state = 'OPEN'; self.opened_at = now\n"
            ),
        },
    ))

    # Train 6: Semantic Version comparator & range matcher
    tasks.append(_t(
        "pkg_semver_range", "train", "parsing",
        "Fix `semver.py` so `parse_ver(s)` parses `MAJOR.MINOR.PATCH` and `satisfies(ver, spec)` supports comma-separated constraints with `>=`, `<=`, `>`, `<`, `==`, and caret `^1.2.3` (`>=1.2.3, <2.0.0`, or for `^0.2.3`: `>=0.2.3, <0.3.0`). Verify and stop.",
        {
            "semver.py": (
                "def parse_ver(s: str): return (0, 0, 0)\n"
                "def satisfies(ver: str, spec: str) -> bool: return False\n"
            ),
            "test_semver.py": (
                "import unittest\nfrom semver import satisfies\n"
                "class T(unittest.TestCase):\n"
                "    def test_ranges(self):\n"
                "        self.assertTrue(satisfies('1.4.2', '^1.2.3'))\n"
                "        self.assertFalse(satisfies('2.0.0', '^1.2.3'))\n"
                "        self.assertTrue(satisfies('0.2.9', '^0.2.3'))\n"
                "        self.assertFalse(satisfies('0.3.0', '^0.2.3'))\n"
                "        self.assertTrue(satisfies('1.5.0', '>=1.2.0, <2.0.0'))\n"
                "        self.assertFalse(satisfies('1.1.9', '>=1.2.0, <2.0.0'))\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "test_semver.py",
        {
            "semver.py": (
                "def parse_ver(s: str):\n"
                "    parts = [int(x) for x in s.strip().split('.')]\n"
                "    while len(parts) < 3: parts.append(0)\n"
                "    return tuple(parts[:3])\n"
                "def _check_one(v, c):\n"
                "    c = c.strip()\n"
                "    if c.startswith('^'):\n"
                "        lo = parse_ver(c[1:])\n"
                "        hi = (lo[0] + 1, 0, 0) if lo[0] > 0 else ((0, lo[1] + 1, 0) if lo[1] > 0 else (0, 0, lo[2] + 1))\n"
                "        return lo <= v < hi\n"
                "    for op, fn in [('>=', lambda a,b: a>=b), ('<=', lambda a,b: a<=b), ('==', lambda a,b: a==b), ('>', lambda a,b: a>b), ('<', lambda a,b: a<b)]:\n"
                "        if c.startswith(op): return fn(v, parse_ver(c[len(op):]))\n"
                "    return v == parse_ver(c)\n"
                "def satisfies(ver: str, spec: str) -> bool:\n"
                "    v = parse_ver(ver)\n"
                "    return all(_check_one(v, part) for part in spec.split(',') if part.strip())\n"
            ),
        },
    ))

    # Train 7: Event Bus with Wildcard Topics + Unsubscribe
    tasks.append(_t(
        "sys_event_bus", "train", "messaging",
        "Fix `bus.py` so `EventBus` supports dot-separated topic subscriptions with `*` (single segment) and `#` (zero or more trailing segments), returning an unsubscribe handle. Verify with `run_tests` and stop.",
        {
            "bus.py": (
                "class EventBus:\n"
                "    def __init__(self): self.subs = []\n"
                "    def subscribe(self, pattern: str, fn): return lambda: None\n"
                "    def publish(self, topic: str, payload): return 0\n"
            ),
            "test_bus.py": (
                "import unittest\nfrom bus import EventBus\n"
                "class T(unittest.TestCase):\n"
                "    def test_wildcards(self):\n"
                "        b = EventBus(); got = []\n"
                "        u1 = b.subscribe('tool.*.end', lambda t, p: got.append(('star', t, p)))\n"
                "        b.subscribe('session.#', lambda t, p: got.append(('hash', t, p)))\n"
                "        b.publish('tool.read.end', 1)\n"
                "        b.publish('tool.a.b.end', 2)\n"
                "        b.publish('session.start', 3)\n"
                "        b.publish('session.a.b.c', 4)\n"
                "        u1()\n"
                "        b.publish('tool.read.end', 5)\n"
                "        self.assertEqual(got, [('star', 'tool.read.end', 1), ('hash', 'session.start', 3), ('hash', 'session.a.b.c', 4)])\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "test_bus.py",
        {
            "bus.py": (
                "def _match(pat: str, topic: str) -> bool:\n"
                "    ps, ts = pat.split('.'), topic.split('.')\n"
                "    i = 0\n"
                "    while i < len(ps):\n"
                "        if ps[i] == '#': return True\n"
                "        if i >= len(ts): return False\n"
                "        if ps[i] != '*' and ps[i] != ts[i]: return False\n"
                "        i += 1\n"
                "    return i == len(ts)\n"
                "class EventBus:\n"
                "    def __init__(self): self.subs = []\n"
                "    def subscribe(self, pattern: str, fn):\n"
                "        rec = [pattern, fn, True]\n"
                "        self.subs.append(rec)\n"
                "        def unsub(): rec[2] = False\n"
                "        return unsub\n"
                "    def publish(self, topic: str, payload):\n"
                "        n = 0\n"
                "        for pat, fn, active in list(self.subs):\n"
                "            if active and _match(pat, topic):\n"
                "                fn(topic, payload); n += 1\n"
                "        return n\n"
            ),
        },
    ))

    # Train 8: Atomic Multi-Account Ledger with Insufficient-Funds Rollback
    tasks.append(_t(
        "fin_atomic_ledger", "train", "ledger",
        "Fix `ledger.py` so `Ledger.transfer(src, dst, amount)` rejects non-positive amounts or insufficient funds without mutating balances, and `batch_transfer(ops)` executes ALL transfers atomically (rolling back the entire batch if any single transfer fails). Verify and stop.",
        {
            "ledger.py": (
                "class LedgerError(ValueError): pass\n"
                "class Ledger:\n"
                "    def __init__(self, balances): self.bal = dict(balances)\n"
                "    def transfer(self, src, dst, amt):\n"
                "        self.bal[src] -= amt; self.bal[dst] = self.bal.get(dst, 0) + amt\n"
                "    def batch_transfer(self, ops):\n"
                "        for s, d, a in ops: self.transfer(s, d, a)\n"
            ),
            "test_ledger.py": (
                "import unittest\nfrom ledger import Ledger, LedgerError\n"
                "class T(unittest.TestCase):\n"
                "    def test_atomic(self):\n"
                "        l = Ledger({'a': 100, 'b': 20})\n"
                "        with self.assertRaises(LedgerError):\n"
                "            l.batch_transfer([('a', 'b', 50), ('b', 'c', 80)])\n"
                "        self.assertEqual(l.bal, {'a': 100, 'b': 20})\n"
                "        l.batch_transfer([('a', 'b', 50), ('b', 'c', 60)])\n"
                "        self.assertEqual(l.bal, {'a': 50, 'b': 10, 'c': 60})\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "test_ledger.py",
        {
            "ledger.py": (
                "class LedgerError(ValueError): pass\n"
                "class Ledger:\n"
                "    def __init__(self, balances): self.bal = dict(balances)\n"
                "    def transfer(self, src, dst, amt):\n"
                "        if amt <= 0: raise LedgerError('amount must be positive')\n"
                "        if self.bal.get(src, 0) < amt: raise LedgerError('insufficient funds')\n"
                "        self.bal[src] -= amt\n"
                "        self.bal[dst] = self.bal.get(dst, 0) + amt\n"
                "    def batch_transfer(self, ops):\n"
                "        snap = dict(self.bal)\n"
                "        try:\n"
                "            for s, d, a in ops: self.transfer(s, d, a)\n"
                "        except Exception:\n"
                "            self.bal = snap\n"
                "            raise\n"
            ),
        },
    ))

    # ---- 4 HELD-OUT SPECIALIZED TEST TASKS (NEVER SEEN IN TRAINING!) ----
    # Test 1: Unified Diff / Patch Applier with Exact Context Check
    tasks.append(_t(
        "eval_patch_applier", "test", "patching",
        "Fix `patcher.py` so `apply_edit(text, old, new, expected_count=1)` raises `PatchError` if `old` occurs != `expected_count` times, and otherwise replaces all occurrences cleanly. Run `run_tests` and stop immediately once tests pass.",
        {
            "patcher.py": (
                "class PatchError(ValueError): pass\n"
                "def apply_edit(text: str, old: str, new: str, expected_count: int = 1) -> str:\n"
                "    return text.replace(old, new)\n"
            ),
            "test_patcher.py": (
                "import unittest\nfrom patcher import apply_edit, PatchError\n"
                "class T(unittest.TestCase):\n"
                "    def test_patch(self):\n"
                "        self.assertEqual(apply_edit('a b c', 'b', 'B'), 'a B c')\n"
                "        with self.assertRaises(PatchError): apply_edit('a b b', 'b', 'B', expected_count=1)\n"
                "        with self.assertRaises(PatchError): apply_edit('a c', 'b', 'B', expected_count=1)\n"
                "        self.assertEqual(apply_edit('x y x', 'x', 'Z', expected_count=2), 'Z y Z')\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "test_patcher.py",
        {
            "patcher.py": (
                "class PatchError(ValueError): pass\n"
                "def apply_edit(text: str, old: str, new: str, expected_count: int = 1) -> str:\n"
                "    if not old: raise PatchError('empty target')\n"
                "    cnt = text.count(old)\n"
                "    if cnt != expected_count: raise PatchError(f'expected {expected_count}, found {cnt}')\n"
                "    return text.replace(old, new)\n"
            ),
        },
    ))

    # Test 2: Consistent Hashing Ring
    tasks.append(_t(
        "eval_hash_ring", "test", "distributed",
        "Fix `ring.py` so `HashRing(replicas=3)` places each node at `replicas` deterministic hash positions, `get_node(key)` returns the first node clockwise (wrapping around), and `remove_node(node)` cleanly deletes all its replicas (returning None when empty). Verify and stop.",
        {
            "ring.py": (
                "import hashlib\n"
                "class HashRing:\n"
                "    def __init__(self, replicas=3): self.replicas = replicas; self.nodes = []\n"
                "    def add_node(self, node: str): self.nodes.append(node)\n"
                "    def remove_node(self, node: str): pass\n"
                "    def get_node(self, key: str): return self.nodes[0] if self.nodes else None\n"
            ),
            "test_ring.py": (
                "import unittest\nfrom ring import HashRing\n"
                "class T(unittest.TestCase):\n"
                "    def test_ring(self):\n"
                "        r = HashRing(replicas=8)\n"
                "        self.assertIsNone(r.get_node('k1'))\n"
                "        for n in ('n1', 'n2', 'n3'): r.add_node(n)\n"
                "        seen = {r.get_node(f'key_{i}') for i in range(60)}\n"
                "        self.assertEqual(seen, {'n1', 'n2', 'n3'})\n"
                "        r.remove_node('n2')\n"
                "        seen2 = {r.get_node(f'key_{i}') for i in range(60)}\n"
                "        self.assertEqual(seen2, {'n1', 'n3'})\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "test_ring.py",
        {
            "ring.py": (
                "import bisect, hashlib\n"
                "def _h(s: str) -> int: return int(hashlib.md5(s.encode()).hexdigest(), 16)\n"
                "class HashRing:\n"
                "    def __init__(self, replicas=3):\n"
                "        self.replicas = replicas\n"
                "        self.keys = []\n"
                "        self.ring = {}\n"
                "    def add_node(self, node: str):\n"
                "        for i in range(self.replicas):\n"
                "            k = _h(f'{node}#{i}')\n"
                "            if k not in self.ring:\n"
                "                self.ring[k] = node\n"
                "                bisect.insort(self.keys, k)\n"
                "    def remove_node(self, node: str):\n"
                "        self.ring = {k: v for k, v in self.ring.items() if v != node}\n"
                "        self.keys = sorted(self.ring.keys())\n"
                "    def get_node(self, key: str):\n"
                "        if not self.keys: return None\n"
                "        idx = bisect.bisect_left(self.keys, _h(key))\n"
                "        if idx == len(self.keys): idx = 0\n"
                "        return self.ring[self.keys[idx]]\n"
            ),
        },
    ))

    # Test 3: Ini/Env Config Parser with Comments, Quotes & Type Coercion
    tasks.append(_t(
        "eval_env_parser", "test", "parsing",
        "Fix `envparse.py` so `parse_env(text)` skips blank lines and `#` comments, splits on the FIRST `=`, strips surrounding matching single/double quotes, and ignores inline `#` comments outside quotes. Verify with `run_tests` and stop.",
        {
            "envparse.py": "def parse_env(text: str) -> dict[str, str]:\n    return {}\n",
            "test_envparse.py": (
                "import unittest\nfrom envparse import parse_env\n"
                "class T(unittest.TestCase):\n"
                "    def test_parse(self):\n"
                "        raw = '''\n# comment\nA=1 # trailing\nB=\"hello # world\"\nC='a=b=c'\nD=plain\n'''\n"
                "        self.assertEqual(parse_env(raw), {'A': '1', 'B': 'hello # world', 'C': 'a=b=c', 'D': 'plain'})\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "test_envparse.py",
        {
            "envparse.py": (
                "def parse_env(text: str) -> dict[str, str]:\n"
                "    out = {}\n"
                "    for line in text.splitlines():\n"
                "        s = line.strip()\n"
                "        if not s or s.startswith('#') or '=' not in s: continue\n"
                "        k, v = s.split('=', 1)\n"
                "        k, v = k.strip(), v.strip()\n"
                "        if len(v) >= 2 and v[0] in ('\"', \"'\"):\n"
                "            q = v[0]\n"
                "            end = v.find(q, 1)\n"
                "            v = v[1:end] if end != -1 else v[1:]\n"
                "        else:\n"
                "            if '#' in v: v = v.split('#', 1)[0].strip()\n"
                "        out[k] = v\n"
                "    return out\n"
            ),
        },
    ))

    # Test 4: Trie with Prefix Search & Wildcard `.` Match
    tasks.append(_t(
        "eval_trie_wildcard", "test", "data_structures",
        "Fix `trie.py` so `Trie` supports `insert(word)`, `search(pattern)` (where `.` matches any single character), and `starts_with(prefix)` returning all matching words sorted alphabetically. Verify with `run_tests` and stop immediately.",
        {
            "trie.py": (
                "class Trie:\n"
                "    def __init__(self): self.words = set()\n"
                "    def insert(self, w: str): self.words.add(w)\n"
                "    def search(self, pat: str) -> bool: return pat in self.words\n"
                "    def starts_with(self, prefix: str) -> list[str]: return []\n"
            ),
            "test_trie.py": (
                "import unittest\nfrom trie import Trie\n"
                "class T(unittest.TestCase):\n"
                "    def test_trie(self):\n"
                "        t = Trie()\n"
                "        for w in ('bad', 'dad', 'mad', 'bade', 'bar'): t.insert(w)\n"
                "        self.assertTrue(t.search('.ad'))\n"
                "        self.assertTrue(t.search('b..'))\n"
                "        self.assertFalse(t.search('b.'))\n"
                "        self.assertEqual(t.starts_with('ba'), ['bad', 'bade', 'bar'])\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "test_trie.py",
        {
            "trie.py": (
                "class Trie:\n"
                "    def __init__(self): self.root = {}\n"
                "    def insert(self, w: str):\n"
                "        cur = self.root\n"
                "        for ch in w: cur = cur.setdefault(ch, {})\n"
                "        cur['$'] = True\n"
                "    def search(self, pat: str) -> bool:\n"
                "        def dfs(node, i):\n"
                "            if i == len(pat): return '$' in node\n"
                "            ch = pat[i]\n"
                "            if ch == '.':\n"
                "                return any(dfs(nxt, i + 1) for k, nxt in node.items() if k != '$')\n"
                "            return ch in node and dfs(node[ch], i + 1)\n"
                "        return dfs(self.root, 0)\n"
                "    def starts_with(self, prefix: str) -> list[str]:\n"
                "        cur = self.root\n"
                "        for ch in prefix:\n"
                "            if ch not in cur: return []\n"
                "            cur = cur[ch]\n"
                "        out = []\n"
                "        def collect(node, path):\n"
                "            if '$' in node: out.append(path)\n"
                "            for k in sorted(k for k in node if k != '$'):\n"
                "                collect(node[k], path + k)\n"
                "        collect(cur, prefix)\n"
                "        return out\n"
            ),
        },
    ))

    return tasks


def verify_all_tasks() -> None:
    tasks = build_v12_agentic_tasks()
    n_train = sum(1 for t in tasks if t.split == "train")
    n_test = sum(1 for t in tasks if t.split == "test")
    assert len(tasks) == 48 and n_train == 32 and n_test == 16, f"Got {len(tasks)} ({n_train}/{n_test})"

    for t in tasks:
        root = Path(tempfile.mkdtemp(prefix=f"verify_{t.task_id}_"))
        try:
            for rel, content in t.files.items():
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")
            p0 = subprocess.run(t.test_command, shell=True, cwd=str(root), capture_output=True, text=True, timeout=10)
            assert p0.returncode != 0, f"{t.task_id}: baseline unexpectedly PASSED!"

            for rel, content in t.reference_files.items():
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")
            p1 = subprocess.run(t.test_command, shell=True, cwd=str(root), capture_output=True, text=True, timeout=10)
            assert p1.returncode == 0, f"{t.task_id}: reference FAILED!\n{p1.stdout}\n{p1.stderr}"
        finally:
            shutil.rmtree(root, ignore_errors=True)
    print(f"VERIFIED ALL {len(tasks)} MULTI-FILE AGENTIC TASKS ({n_train} train, {n_test} held-out test): 100% fail-before / pass-after!")


if __name__ == "__main__":
    verify_all_tasks()
