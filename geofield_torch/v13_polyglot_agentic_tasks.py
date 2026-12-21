"""GeoField v13 (and GeoField-Kimi Stage B3) Polyglot Multi-File Agentic Suite.

48 deterministic multi-file repository tasks across 3 real languages matching Lumi's
production dogfood repos (`AIPerson` Python, `lastlight` JS/Node, `AIGameEngine` Rust):
  - 24 Python (`python3 -m unittest`) — 16 train / 8 held-out test
  - 12 JavaScript (`node --test`, zero external deps) — 8 train / 4 held-out test
  - 12 Rust (`rustc --test`, zero external crates, ~0.25s compile) — 8 train / 4 held-out test

Key v13 upgrades over v12:
  1. Every repo includes 1–2 realistic *distractor* files (README, unrelated config/docs)
     tagged in `distractor_files` so RLVR can reward targeted reading (`read_only_needed`)
     and directly eliminate the 4-minute Lumi exploration timeouts seen on JS/Rust repos.
  2. Every task supports parallel batched `file_read` calls in Turn 1 + `max_turns = 8`.
  3. Strict fail-before / pass-after self-verification (`--verify`) runs all 48 tasks
     in isolated temp directories with real `python3`, `node`, and `rustc`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass
class PolyglotAgenticTask:
    task_id: str
    language: str  # "python" | "javascript" | "rust"
    split: str     # "train" | "test"
    prompt: str
    files: Dict[str, str]
    test_command: str
    hidden_test_files: Dict[str, str]
    reference_edits: Dict[str, str]
    distractor_files: List[str] = field(default_factory=list)
    max_turns: int = 8


# ============================================================================
# Shared realistic distractor files (tests targeted read discipline)
# ============================================================================

_PY_DISTRACTORS = {
    "docs/CHANGELOG.md": "# Changelog\n\n- 0.3.0: Initial modular layout\n- 0.2.1: CI lint cleanups\n",
    "config/defaults.ini": "[logging]\nlevel = INFO\nformat = json\n[metrics]\nenabled = false\n",
}

_JS_DISTRACTORS = {
    "docs/ARCHITECTURE.md": "# Architecture Notes\n\nZero-dependency Node ESM/CJS modules.\n",
    "config/lint.json": '{"semi": true, "singleQuote": true, "tabWidth": 2}\n',
}

_RS_DISTRACTORS = {
    "docs/NOTES.md": "# Crate Notes\n\nPure stdlib Rust modules; compile with `rustc --test src/lib.rs`.\n",
    "rustfmt.toml": "edition = \"2021\"\nmax_width = 100\n",
}


# ============================================================================
# 1. PYTHON TASKS (24 total: 16 train / 8 held-out test)
# ============================================================================

def _build_python_tasks() -> List[PolyglotAgenticTask]:
    import importlib.util
    v12_path = Path(__file__).resolve().parent / "v12_agentic_tasks.py"
    spec = importlib.util.spec_from_file_location("_v12_agentic_tasks_standalone", str(v12_path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    import sys as _sys
    _sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    v12 = mod.build_v12_agentic_tasks()
    # Select 16 diverse train tasks + 8 diverse test tasks from v12 and augment with distractors
    v12_train = [t for t in v12 if t.split == "train"]
    v12_test = [t for t in v12 if t.split == "test"]

    # Pick 16 spread across all v12 families (every 2nd train task)
    picked_train = [v12_train[i] for i in range(0, min(32, len(v12_train)), 2)][:16]
    # Pick 8 diverse held-out test tasks (including the 3 tasks v12 struggled on + hard standalone evals)
    wanted_test_ids = {
        "cache_ttl_lru_eval1",
        "tx_kv_eval1",
        "dag_topo_eval2",
        "router_eval1",
        "eval_patch_applier",
        "eval_hash_ring",
        "eval_env_parser",
        "eval_trie_wildcard",
    }
    picked_test = [t for t in v12_test if t.task_id in wanted_test_ids]
    if len(picked_test) < 8:
        for t in v12_test:
            if t not in picked_test and len(picked_test) < 8:
                picked_test.append(t)

    out: List[PolyglotAgenticTask] = []
    for t in picked_train + picked_test:
        files = dict(t.files)
        files.update(_PY_DISTRACTORS)
        out.append(
            PolyglotAgenticTask(
                task_id=f"py_{t.task_id}",
                language="python",
                split=t.split,
                prompt=t.prompt + " Work concisely: read only the relevant source/test files.",
                files=files,
                test_command=t.test_command,
                hidden_test_files=dict(t.hidden_test_files),
                reference_edits=dict(t.reference_files),
                distractor_files=list(_PY_DISTRACTORS.keys()),
                max_turns=8,
            )
        )
    return out


# ============================================================================
# 2. JAVASCRIPT / NODE TASKS (12 total: 8 train / 4 held-out test)
#    Inspired by real Lumi JS/Node repos (`lastlight` lockstep, sim, net, cache)
# ============================================================================

def _js_task(
    task_id: str,
    split: str,
    prompt: str,
    files: Dict[str, str],
    hidden_test_files: Dict[str, str],
    reference_edits: Dict[str, str],
    test_command: str = "node --test test/*.test.mjs",
) -> PolyglotAgenticTask:
    all_files = dict(files)
    all_files.update(_JS_DISTRACTORS)
    return PolyglotAgenticTask(
        task_id=f"js_{task_id}",
        language="javascript",
        split=split,
        prompt=prompt + " Work concisely: read only the relevant source/test files.",
        files=all_files,
        test_command=test_command,
        hidden_test_files=hidden_test_files,
        reference_edits=reference_edits,
        distractor_files=list(_JS_DISTRACTORS.keys()),
        max_turns=8,
    )


def _build_js_tasks() -> List[PolyglotAgenticTask]:
    tasks: List[PolyglotAgenticTask] = []

    # 1 (train): Deterministic lockstep tick hash & desync detector (inspired by lastlight)
    tasks.append(_js_task(
        "lockstep_desync", "train",
        "Fix `src/net/lockstep.mjs` so `hashState` sorts unit IDs deterministically and `detectDesync` reports the first tick where any peer's hash differs from the majority/local hash.",
        files={
            "src/net/lockstep.mjs": (
                "export function hashState(units) {\n"
                "  // BUG: iterates keys in insertion order instead of sorted order\n"
                "  let h = 2166136261 >>> 0;\n"
                "  for (const [id, u] of Object.entries(units)) {\n"
                "    const s = `${id}:${u.x},${u.y},${u.hp};`;\n"
                "    for (let i = 0; i < s.length; i++) {\n"
                "      h ^= s.charCodeAt(i);\n"
                "      h = Math.imul(h, 16777619) >>> 0;\n"
                "    }\n"
                "  }\n"
                "  return h.toString(16).padStart(8, '0');\n"
                "}\n\n"
                "export function detectDesync(localLog, remoteLog) {\n"
                "  // BUG: returns last mismatch instead of first tick mismatch\n"
                "  let mismatch = null;\n"
                "  const ticks = Object.keys(localLog).map(Number).sort((a, b) => a - b);\n"
                "  for (const t of ticks) {\n"
                "    if (remoteLog[t] !== undefined && localLog[t] !== remoteLog[t]) {\n"
                "      mismatch = { tick: t, local: localLog[t], remote: remoteLog[t] };\n"
                "    }\n"
                "  }\n"
                "  return mismatch;\n"
                "}\n"
            ),
            "test/lockstep.test.mjs": (
                "import test from 'node:test';\nimport assert from 'node:assert/strict';\n"
                "import { hashState, detectDesync } from '../src/net/lockstep.mjs';\n\n"
                "test('hashState is order-independent and detects tamper', () => {\n"
                "  const a = hashState({ u2: { x: 4, y: 5, hp: 10 }, u1: { x: 1, y: 2, hp: 20 } });\n"
                "  const b = hashState({ u1: { x: 1, y: 2, hp: 20 }, u2: { x: 4, y: 5, hp: 10 } });\n"
                "  assert.equal(a, b);\n"
                "  const c = hashState({ u1: { x: 1, y: 2, hp: 19 }, u2: { x: 4, y: 5, hp: 10 } });\n"
                "  assert.notEqual(a, c);\n"
                "});\n\n"
                "test('detectDesync finds earliest divergent tick', () => {\n"
                "  const d = detectDesync({ 1: 'aa', 2: 'bb', 3: 'cc' }, { 1: 'aa', 2: 'xx', 3: 'yy' });\n"
                "  assert.deepEqual(d, { tick: 2, local: 'bb', remote: 'xx' });\n"
                "});\n"
            ),
        },
        hidden_test_files={
            "test/hidden_lockstep.test.mjs": (
                "import test from 'node:test';\nimport assert from 'node:assert/strict';\n"
                "import { hashState, detectDesync } from '../src/net/lockstep.mjs';\n"
                "test('no desync returns null', () => {\n"
                "  assert.equal(detectDesync({ 0: 'ab', 10: 'cd' }, { 0: 'ab', 10: 'cd' }), null);\n"
                "  assert.equal(hashState({ b: { x: 0, y: 0, hp: 1 }, a: { x: 1, y: 1, hp: 2 } }), hashState({ a: { x: 1, y: 1, hp: 2 }, b: { x: 0, y: 0, hp: 1 } }));\n"
                "});\n"
            ),
        },
        reference_edits={
            "src/net/lockstep.mjs": (
                "export function hashState(units) {\n"
                "  let h = 2166136261 >>> 0;\n"
                "  for (const id of Object.keys(units).sort()) {\n"
                "    const u = units[id];\n"
                "    const s = `${id}:${u.x},${u.y},${u.hp};`;\n"
                "    for (let i = 0; i < s.length; i++) {\n"
                "      h ^= s.charCodeAt(i);\n"
                "      h = Math.imul(h, 16777619) >>> 0;\n"
                "    }\n"
                "  }\n"
                "  return h.toString(16).padStart(8, '0');\n"
                "}\n\n"
                "export function detectDesync(localLog, remoteLog) {\n"
                "  const ticks = Object.keys(localLog).map(Number).sort((a, b) => a - b);\n"
                "  for (const t of ticks) {\n"
                "    if (remoteLog[t] !== undefined && localLog[t] !== remoteLog[t]) {\n"
                "      return { tick: t, local: localLog[t], remote: remoteLog[t] };\n"
                "    }\n"
                "  }\n"
                "  return null;\n"
                "}\n"
            ),
        },
    ))

    # 2 (train): Fixed-point PRNG & deterministic simulation replay
    tasks.append(_js_task(
        "sim_prng_replay", "train",
        "Fix `src/sim/prng.mjs` so `nextInt(min, max)` is inclusive on `[min, max]`, `fork(salt)` creates an independent deterministic child stream without mutating parent state, and `shuffle` returns a new shuffled array without mutating input.",
        files={
            "src/sim/prng.mjs": (
                "export class Rng {\n"
                "  constructor(seed) { this.state = (seed >>> 0) || 1; }\n"
                "  nextU32() {\n"
                "    let x = this.state;\n"
                "    x ^= x << 13; x ^= x >>> 17; x ^= x << 5;\n"
                "    this.state = x >>> 0;\n"
                "    return this.state;\n"
                "  }\n"
                "  nextInt(min, max) {\n"
                "    // BUG: exclusive of max\n"
                "    return min + (this.nextU32() % (max - min));\n"
                "  }\n"
                "  fork(salt) {\n"
                "    // BUG: mutates parent state by calling nextU32()\n"
                "    return new Rng((this.nextU32() ^ (salt * 2654435761)) >>> 0);\n"
                "  }\n"
                "  shuffle(arr) {\n"
                "    // BUG: mutates arr in place\n"
                "    for (let i = arr.length - 1; i > 0; i--) {\n"
                "      const j = this.nextInt(0, i);\n"
                "      [arr[i], arr[j]] = [arr[j], arr[i]];\n"
                "    }\n"
                "    return arr;\n"
                "  }\n"
                "}\n"
            ),
            "test/prng.test.mjs": (
                "import test from 'node:test';\nimport assert from 'node:assert/strict';\n"
                "import { Rng } from '../src/sim/prng.mjs';\n\n"
                "test('nextInt inclusive, fork pure, shuffle non-mutating', () => {\n"
                "  const r = new Rng(42);\n"
                "  const vals = new Set();\n"
                "  for (let i = 0; i < 60; i++) vals.add(r.nextInt(1, 3));\n"
                "  assert.deepEqual([...vals].sort(), [1, 2, 3]);\n"
                "  const snap = r.state;\n"
                "  const c1 = r.fork(7);\n"
                "  assert.equal(r.state, snap);\n"
                "  assert.equal(c1.nextU32(), new Rng(snap).fork(7).nextU32());\n"
                "  const orig = [1, 2, 3, 4, 5];\n"
                "  const shuf = r.shuffle(orig);\n"
                "  assert.deepEqual(orig, [1, 2, 3, 4, 5]);\n"
                "  assert.deepEqual([...shuf].sort(), orig);\n"
                "});\n"
            ),
        },
        hidden_test_files={
            "test/hidden_prng.test.mjs": (
                "import test from 'node:test';\nimport assert from 'node:assert/strict';\n"
                "import { Rng } from '../src/sim/prng.mjs';\n"
                "test('single-value range works', () => {\n"
                "  const r = new Rng(99);\n"
                "  assert.equal(r.nextInt(5, 5), 5);\n"
                "  assert.notEqual(r.fork(1).nextU32(), r.fork(2).nextU32());\n"
                "});\n"
            ),
        },
        reference_edits={
            "src/sim/prng.mjs": (
                "export class Rng {\n"
                "  constructor(seed) { this.state = (seed >>> 0) || 1; }\n"
                "  nextU32() {\n"
                "    let x = this.state;\n"
                "    x ^= x << 13; x ^= x >>> 17; x ^= x << 5;\n"
                "    this.state = x >>> 0;\n"
                "    return this.state;\n"
                "  }\n"
                "  nextInt(min, max) {\n"
                "    const span = max - min + 1;\n"
                "    return min + (this.nextU32() % span);\n"
                "  }\n"
                "  fork(salt) {\n"
                "    const mixed = (this.state ^ Math.imul(salt >>> 0, 2654435761)) >>> 0;\n"
                "    return new Rng(mixed || 1);\n"
                "  }\n"
                "  shuffle(arr) {\n"
                "    const out = arr.slice();\n"
                "    for (let i = out.length - 1; i > 0; i--) {\n"
                "      const j = this.nextInt(0, i);\n"
                "      [out[i], out[j]] = [out[j], out[i]];\n"
                "    }\n"
                "    return out;\n"
                "  }\n"
                "}\n"
            ),
        },
    ))

    # 3 (train): Sliding-window rate limiter with clock injection
    tasks.append(_js_task(
        "sliding_limiter", "train",
        "Fix `src/rate/limiter.mjs` so `allow(key, nowMs)` enforces `maxReq` within `(nowMs - windowMs, nowMs]` (strictly evicting timestamps `<= nowMs - windowMs`) and does NOT record denied requests.",
        files={
            "src/rate/limiter.mjs": (
                "export class SlidingWindowLimiter {\n"
                "  constructor(maxReq, windowMs) {\n"
                "    this.maxReq = maxReq;\n"
                "    this.windowMs = windowMs;\n"
                "    this.hits = new Map();\n"
                "  }\n"
                "  allow(key, nowMs) {\n"
                "    const arr = this.hits.get(key) || [];\n"
                "    // BUG 1: keeps expired boundary == nowMs - windowMs\n"
                "    const fresh = arr.filter((t) => t >= nowMs - this.windowMs);\n"
                "    // BUG 2: pushes even when denied\n"
                "    fresh.push(nowMs);\n"
                "    this.hits.set(key, fresh);\n"
                "    return fresh.length <= this.maxReq;\n"
                "  }\n"
                "}\n"
            ),
            "test/limiter.test.mjs": (
                "import test from 'node:test';\nimport assert from 'node:assert/strict';\n"
                "import { SlidingWindowLimiter } from '../src/rate/limiter.mjs';\n\n"
                "test('boundary eviction and denied requests not counted', () => {\n"
                "  const lim = new SlidingWindowLimiter(2, 100);\n"
                "  assert.equal(lim.allow('u', 0), true);\n"
                "  assert.equal(lim.allow('u', 50), true);\n"
                "  assert.equal(lim.allow('u', 60), false);\n"
                "  assert.equal(lim.allow('u', 70), false);\n"
                "  // At t=100, t=0 expired; only t=50 remains so t=100 must pass!\n"
                "  assert.equal(lim.allow('u', 100), true);\n"
                "  assert.equal(lim.allow('u', 110), false);\n"
                "});\n"
            ),
        },
        hidden_test_files={
            "test/hidden_limiter.test.mjs": (
                "import test from 'node:test';\nimport assert from 'node:assert/strict';\n"
                "import { SlidingWindowLimiter } from '../src/rate/limiter.mjs';\n"
                "test('isolated keys', () => {\n"
                "  const lim = new SlidingWindowLimiter(1, 50);\n"
                "  assert.equal(lim.allow('a', 10), true);\n"
                "  assert.equal(lim.allow('b', 10), true);\n"
                "  assert.equal(lim.allow('a', 59), false);\n"
                "  assert.equal(lim.allow('a', 60), true);\n"
                "});\n"
            ),
        },
        reference_edits={
            "src/rate/limiter.mjs": (
                "export class SlidingWindowLimiter {\n"
                "  constructor(maxReq, windowMs) {\n"
                "    this.maxReq = maxReq;\n"
                "    this.windowMs = windowMs;\n"
                "    this.hits = new Map();\n"
                "  }\n"
                "  allow(key, nowMs) {\n"
                "    const cutoff = nowMs - this.windowMs;\n"
                "    const fresh = (this.hits.get(key) || []).filter((t) => t > cutoff);\n"
                "    if (fresh.length >= this.maxReq) {\n"
                "      this.hits.set(key, fresh);\n"
                "      return false;\n"
                "    }\n"
                "    fresh.push(nowMs);\n"
                "    this.hits.set(key, fresh);\n"
                "    return true;\n"
                "  }\n"
                "}\n"
            ),
        },
    ))

    # 4 (train): Async semaphore / concurrency queue
    tasks.append(_js_task(
        "async_pool", "train",
        "Fix `src/async/pool.mjs` so `mapWithLimit(items, limit, fn)` preserves input ordering in the returned array, never exceeds `limit` concurrent invocations, and handles empty arrays cleanly.",
        files={
            "src/async/pool.mjs": (
                "export async function mapWithLimit(items, limit, fn) {\n"
                "  const out = [];\n"
                "  // BUG: pushes in completion order instead of index order & runs all at once\n"
                "  await Promise.all(items.map(async (item, idx) => {\n"
                "    const v = await fn(item, idx);\n"
                "    out.push(v);\n"
                "  }));\n"
                "  return out;\n"
                "}\n"
            ),
            "test/pool.test.mjs": (
                "import test from 'node:test';\nimport assert from 'node:assert/strict';\n"
                "import { mapWithLimit } from '../src/async/pool.mjs';\n\n"
                "test('preserves order and caps concurrency', async () => {\n"
                "  let active = 0, peak = 0;\n"
                "  const res = await mapWithLimit([30, 5, 20, 1, 10], 2, async (ms, idx) => {\n"
                "    active++; peak = Math.max(peak, active);\n"
                "    await new Promise((r) => setTimeout(r, ms));\n"
                "    active--;\n"
                "    return `${idx}:${ms}`;\n"
                "  });\n"
                "  assert.ok(peak <= 2, `peak concurrency was ${peak}`);\n"
                "  assert.deepEqual(res, ['0:30', '1:5', '2:20', '3:1', '4:10']);\n"
                "});\n"
            ),
        },
        hidden_test_files={
            "test/hidden_pool.test.mjs": (
                "import test from 'node:test';\nimport assert from 'node:assert/strict';\n"
                "import { mapWithLimit } from '../src/async/pool.mjs';\n"
                "test('empty and limit > len', async () => {\n"
                "  assert.deepEqual(await mapWithLimit([], 3, async (x) => x), []);\n"
                "  assert.deepEqual(await mapWithLimit([2, 3], 10, async (x) => x * 2), [4, 6]);\n"
                "});\n"
            ),
        },
        reference_edits={
            "src/async/pool.mjs": (
                "export async function mapWithLimit(items, limit, fn) {\n"
                "  if (!items.length) return [];\n"
                "  const out = new Array(items.length);\n"
                "  let next = 0;\n"
                "  const workers = Array.from({ length: Math.min(limit, items.length) }, async () => {\n"
                "    while (true) {\n"
                "      const idx = next++;\n"
                "      if (idx >= items.length) break;\n"
                "      out[idx] = await fn(items[idx], idx);\n"
                "    }\n"
                "  });\n"
                "  await Promise.all(workers);\n"
                "  return out;\n"
                "}\n"
            ),
        },
    ))

    # 5 (train): EventEmitter once + off during emit safety
    tasks.append(_js_task(
        "event_bus", "train",
        "Fix `src/events/bus.mjs` so `once` fires only one time, `off` removes both `on` and `once` listeners, and removing a listener during `emit` does not skip subsequent listeners.",
        files={
            "src/events/bus.mjs": (
                "export class EventBus {\n"
                "  constructor() { this.map = new Map(); }\n"
                "  on(ev, fn) {\n"
                "    if (!this.map.has(ev)) this.map.set(ev, []);\n"
                "    this.map.get(ev).push({ fn, once: false });\n"
                "  }\n"
                "  once(ev, fn) {\n"
                "    if (!this.map.has(ev)) this.map.set(ev, []);\n"
                "    this.map.get(ev).push({ fn, once: true });\n"
                "  }\n"
                "  off(ev, fn) {\n"
                "    const list = this.map.get(ev);\n"
                "    if (!list) return;\n"
                "    const idx = list.findIndex((e) => e.fn === fn);\n"
                "    if (idx >= 0) list.splice(idx, 1);\n"
                "  }\n"
                "  emit(ev, payload) {\n"
                "    const list = this.map.get(ev) || [];\n"
                "    // BUG: mutating list via splice during loop skips next listener\n"
                "    for (let i = 0; i < list.length; i++) {\n"
                "      const entry = list[i];\n"
                "      if (entry.once) list.splice(i, 1);\n"
                "      entry.fn(payload);\n"
                "    }\n"
                "  }\n"
                "}\n"
            ),
            "test/bus.test.mjs": (
                "import test from 'node:test';\nimport assert from 'node:assert/strict';\n"
                "import { EventBus } from '../src/events/bus.mjs';\n\n"
                "test('once does not skip next listener and off works on once', () => {\n"
                "  const bus = new EventBus();\n"
                "  const seen = [];\n"
                "  bus.once('tick', (v) => seen.push(`a:${v}`));\n"
                "  bus.on('tick', (v) => seen.push(`b:${v}`));\n"
                "  const c = (v) => seen.push(`c:${v}`);\n"
                "  bus.once('tick', c);\n"
                "  bus.off('tick', c);\n"
                "  bus.emit('tick', 1);\n"
                "  bus.emit('tick', 2);\n"
                "  assert.deepEqual(seen, ['a:1', 'b:1', 'b:2']);\n"
                "});\n"
            ),
        },
        hidden_test_files={
            "test/hidden_bus.test.mjs": (
                "import test from 'node:test';\nimport assert from 'node:assert/strict';\n"
                "import { EventBus } from '../src/events/bus.mjs';\n"
                "test('listener calling off on itself does not skip next', () => {\n"
                "  const bus = new EventBus();\n"
                "  const log = [];\n"
                "  const f1 = () => { log.push(1); bus.off('x', f1); };\n"
                "  bus.on('x', f1);\n"
                "  bus.on('x', () => log.push(2));\n"
                "  bus.emit('x');\n"
                "  assert.deepEqual(log, [1, 2]);\n"
                "});\n"
            ),
        },
        reference_edits={
            "src/events/bus.mjs": (
                "export class EventBus {\n"
                "  constructor() { this.map = new Map(); }\n"
                "  on(ev, fn) {\n"
                "    if (!this.map.has(ev)) this.map.set(ev, []);\n"
                "    this.map.get(ev).push({ fn, once: false });\n"
                "  }\n"
                "  once(ev, fn) {\n"
                "    if (!this.map.has(ev)) this.map.set(ev, []);\n"
                "    this.map.get(ev).push({ fn, once: true });\n"
                "  }\n"
                "  off(ev, fn) {\n"
                "    const list = this.map.get(ev);\n"
                "    if (!list) return;\n"
                "    this.map.set(ev, list.filter((e) => e.fn !== fn));\n"
                "  }\n"
                "  emit(ev, payload) {\n"
                "    const list = this.map.get(ev);\n"
                "    if (!list || !list.length) return;\n"
                "    const snap = list.slice();\n"
                "    this.map.set(ev, list.filter((e) => !e.once));\n"
                "    for (const entry of snap) {\n"
                "      entry.fn(payload);\n"
                "    }\n"
                "  }\n"
                "}\n"
            ),
        },
    ))

    # 6 (train): Length-prefixed binary stream framer (handles split & coalesced chunks)
    tasks.append(_js_task(
        "frame_codec", "train",
        "Fix `src/net/framer.mjs` so `FrameDecoder.push(chunk)` correctly reassembles 4-byte big-endian length-prefixed frames across arbitrary split and coalesced `Uint8Array` chunks.",
        files={
            "src/net/framer.mjs": (
                "export function encodeFrame(payload) {\n"
                "  const out = new Uint8Array(4 + payload.length);\n"
                "  new DataView(out.buffer).setUint32(0, payload.length, false);\n"
                "  out.set(payload, 4);\n"
                "  return out;\n"
                "}\n\n"
                "export class FrameDecoder {\n"
                "  constructor() { this.buf = new Uint8Array(0); }\n"
                "  push(chunk) {\n"
                "    // BUG: overwrites buf instead of concatenating, and only reads 1 frame\n"
                "    this.buf = chunk;\n"
                "    if (this.buf.length < 4) return [];\n"
                "    const len = new DataView(this.buf.buffer, this.buf.byteOffset, 4).getUint32(0, false);\n"
                "    if (this.buf.length < 4 + len) return [];\n"
                "    return [this.buf.slice(4, 4 + len)];\n"
                "  }\n"
                "}\n"
            ),
            "test/framer.test.mjs": (
                "import test from 'node:test';\nimport assert from 'node:assert/strict';\n"
                "import { encodeFrame, FrameDecoder } from '../src/net/framer.mjs';\n\n"
                "test('handles split header, split body, and coalesced frames', () => {\n"
                "  const f1 = encodeFrame(new TextEncoder().encode('hello'));\n"
                "  const f2 = encodeFrame(new TextEncoder().encode('world!'));\n"
                "  const merged = new Uint8Array(f1.length + f2.length);\n"
                "  merged.set(f1, 0); merged.set(f2, f1.length);\n"
                "  const dec = new FrameDecoder();\n"
                "  const got = [];\n"
                "  for (let i = 0; i < merged.length; i += 2) {\n"
                "    got.push(...dec.push(merged.subarray(i, i + 2)));\n"
                "  }\n"
                "  assert.deepEqual(got.map((u) => new TextDecoder().decode(u)), ['hello', 'world!']);\n"
                "});\n"
            ),
        },
        hidden_test_files={
            "test/hidden_framer.test.mjs": (
                "import test from 'node:test';\nimport assert from 'node:assert/strict';\n"
                "import { encodeFrame, FrameDecoder } from '../src/net/framer.mjs';\n"
                "test('empty payload frame and multi-frame single chunk', () => {\n"
                "  const f0 = encodeFrame(new Uint8Array(0));\n"
                "  const f1 = encodeFrame(new Uint8Array([9, 8]));\n"
                "  const both = new Uint8Array(f0.length + f1.length);\n"
                "  both.set(f0, 0); both.set(f1, f0.length);\n"
                "  const dec = new FrameDecoder();\n"
                "  const frames = dec.push(both);\n"
                "  assert.equal(frames.length, 2);\n"
                "  assert.equal(frames[0].length, 0);\n"
                "  assert.deepEqual([...frames[1]], [9, 8]);\n"
                "});\n"
            ),
        },
        reference_edits={
            "src/net/framer.mjs": (
                "export function encodeFrame(payload) {\n"
                "  const out = new Uint8Array(4 + payload.length);\n"
                "  new DataView(out.buffer).setUint32(0, payload.length, false);\n"
                "  out.set(payload, 4);\n"
                "  return out;\n"
                "}\n\n"
                "export class FrameDecoder {\n"
                "  constructor() { this.buf = new Uint8Array(0); }\n"
                "  push(chunk) {\n"
                "    const next = new Uint8Array(this.buf.length + chunk.length);\n"
                "    next.set(this.buf, 0);\n"
                "    next.set(chunk, this.buf.length);\n"
                "    this.buf = next;\n"
                "    const frames = [];\n"
                "    let off = 0;\n"
                "    while (this.buf.length - off >= 4) {\n"
                "      const len = new DataView(this.buf.buffer, this.buf.byteOffset + off, 4).getUint32(0, false);\n"
                "      if (this.buf.length - off < 4 + len) break;\n"
                "      frames.push(this.buf.slice(off + 4, off + 4 + len));\n"
                "      off += 4 + len;\n"
                "    }\n"
                "    if (off > 0) this.buf = this.buf.slice(off);\n"
                "    return frames;\n"
                "  }\n"
                "}\n"
            ),
        },
    ))

    # 7 (train): Deep immutable JSON patch (RFC-style set/remove/merge)
    tasks.append(_js_task(
        "json_patch", "train",
        "Fix `src/data/patch.mjs` so `applyPatch(doc, ops)` returns a deep-cloned object without mutating `doc`, supports `add`, `replace`, and `remove` on nested slash paths (including array indices), and throws on missing parent path.",
        files={
            "src/data/patch.mjs": (
                "export function applyPatch(doc, ops) {\n"
                "  // BUG: shallow copy mutates nested objects & ignores remove\n"
                "  const root = { ...doc };\n"
                "  for (const op of ops) {\n"
                "    const parts = op.path.split('/').filter(Boolean);\n"
                "    let cur = root;\n"
                "    for (let i = 0; i < parts.length - 1; i++) cur = cur[parts[i]];\n"
                "    const key = parts[parts.length - 1];\n"
                "    if (op.op === 'add' || op.op === 'replace') cur[key] = op.value;\n"
                "  }\n"
                "  return root;\n"
                "}\n"
            ),
            "test/patch.test.mjs": (
                "import test from 'node:test';\nimport assert from 'node:assert/strict';\n"
                "import { applyPatch } from '../src/data/patch.mjs';\n\n"
                "test('immutability, remove, array index, and missing parent', () => {\n"
                "  const orig = { a: { b: 1, c: [10, 20, 30] } };\n"
                "  const res = applyPatch(orig, [\n"
                "    { op: 'replace', path: '/a/b', value: 99 },\n"
                "    { op: 'remove', path: '/a/c/1' },\n"
                "  ]);\n"
                "  assert.equal(orig.a.b, 1);\n"
                "  assert.deepEqual(orig.a.c, [10, 20, 30]);\n"
                "  assert.equal(res.a.b, 99);\n"
                "  assert.deepEqual(res.a.c, [10, 30]);\n"
                "  assert.throws(() => applyPatch(orig, [{ op: 'add', path: '/nope/x', value: 1 }]));\n"
                "});\n"
            ),
        },
        hidden_test_files={
            "test/hidden_patch.test.mjs": (
                "import test from 'node:test';\nimport assert from 'node:assert/strict';\n"
                "import { applyPatch } from '../src/data/patch.mjs';\n"
                "test('add object property and remove object property', () => {\n"
                "  const d = { x: { y: 1 } };\n"
                "  const r = applyPatch(d, [{ op: 'add', path: '/x/z', value: 2 }, { op: 'remove', path: '/x/y' }]);\n"
                "  assert.deepEqual(r, { x: { z: 2 } });\n"
                "  assert.deepEqual(d, { x: { y: 1 } });\n"
                "});\n"
            ),
        },
        reference_edits={
            "src/data/patch.mjs": (
                "export function applyPatch(doc, ops) {\n"
                "  const root = structuredClone(doc);\n"
                "  for (const op of ops) {\n"
                "    const parts = op.path.split('/').filter(Boolean);\n"
                "    let cur = root;\n"
                "    for (let i = 0; i < parts.length - 1; i++) {\n"
                "      if (cur == null || !(parts[i] in cur)) throw new Error(`Missing parent: ${op.path}`);\n"
                "      cur = cur[parts[i]];\n"
                "    }\n"
                "    const key = parts[parts.length - 1];\n"
                "    if (op.op === 'add' || op.op === 'replace') {\n"
                "      cur[key] = structuredClone(op.value);\n"
                "    } else if (op.op === 'remove') {\n"
                "      if (Array.isArray(cur)) cur.splice(Number(key), 1);\n"
                "      else delete cur[key];\n"
                "    }\n"
                "  }\n"
                "  return root;\n"
                "}\n"
            ),
        },
    ))

    # 8 (train): Cron-like interval scheduler (merge overlapping maintenance windows)
    tasks.append(_js_task(
        "window_merge", "train",
        "Fix `src/sched/windows.mjs` so `mergeWindows(windows)` merges overlapping or touching `[start, end]` intervals and `subtractBlackouts(avail, blackouts)` returns remaining non-empty available intervals.",
        files={
            "src/sched/windows.mjs": (
                "export function mergeWindows(windows) {\n"
                "  if (!windows.length) return [];\n"
                "  const sorted = windows.map((w) => [w[0], w[1]]).sort((a, b) => a[0] - b[0]);\n"
                "  const out = [sorted[0]];\n"
                "  for (let i = 1; i < sorted.length; i++) {\n"
                "    const last = out[out.length - 1];\n"
                "    // BUG: strict < misses touching windows\n"
                "    if (sorted[i][0] < last[1]) last[1] = Math.max(last[1], sorted[i][1]);\n"
                "    else out.push(sorted[i]);\n"
                "  }\n"
                "  return out;\n"
                "}\n\n"
                "export function subtractBlackouts(avail, blackouts) {\n"
                "  // BUG: does not split an interval when blackout falls strictly inside it\n"
                "  return mergeWindows(avail);\n"
                "}\n"
            ),
            "test/windows.test.mjs": (
                "import test from 'node:test';\nimport assert from 'node:assert/strict';\n"
                "import { mergeWindows, subtractBlackouts } from '../src/sched/windows.mjs';\n\n"
                "test('merge touching and subtract middle blackout', () => {\n"
                "  assert.deepEqual(mergeWindows([[1, 3], [3, 5], [7, 8]]), [[1, 5], [7, 8]]);\n"
                "  assert.deepEqual(subtractBlackouts([[0, 10]], [[3, 5], [7, 12]]), [[0, 3], [5, 7]]);\n"
                "});\n"
            ),
        },
        hidden_test_files={
            "test/hidden_windows.test.mjs": (
                "import test from 'node:test';\nimport assert from 'node:assert/strict';\n"
                "import { subtractBlackouts } from '../src/sched/windows.mjs';\n"
                "test('full coverage leaves empty', () => {\n"
                "  assert.deepEqual(subtractBlackouts([[2, 5], [6, 8]], [[0, 10]]), []);\n"
                "});\n"
            ),
        },
        reference_edits={
            "src/sched/windows.mjs": (
                "export function mergeWindows(windows) {\n"
                "  if (!windows.length) return [];\n"
                "  const sorted = windows.map((w) => [w[0], w[1]]).sort((a, b) => a[0] - b[0]);\n"
                "  const out = [sorted[0]];\n"
                "  for (let i = 1; i < sorted.length; i++) {\n"
                "    const last = out[out.length - 1];\n"
                "    if (sorted[i][0] <= last[1]) last[1] = Math.max(last[1], sorted[i][1]);\n"
                "    else out.push(sorted[i]);\n"
                "  }\n"
                "  return out;\n"
                "}\n\n"
                "export function subtractBlackouts(avail, blackouts) {\n"
                "  let cur = mergeWindows(avail);\n"
                "  for (const [bs, be] of mergeWindows(blackouts)) {\n"
                "    const next = [];\n"
                "    for (const [as, ae] of cur) {\n"
                "      if (be <= as || bs >= ae) { next.push([as, ae]); continue; }\n"
                "      if (as < bs) next.push([as, bs]);\n"
                "      if (be < ae) next.push([be, ae]);\n"
                "    }\n"
                "    cur = next;\n"
                "  }\n"
                "  return cur;\n"
                "}\n"
            ),
        },
    ))

    # --- 4 HELD-OUT JS TEST TASKS ---

    # 9 (test): Multi-file JS lockstep command buffer + rollback snapshot (held-out!)
    tasks.append(_js_task(
        "eval_rollback_net", "test",
        "Fix `src/net/rollback.mjs` so `RollbackBuffer.rollbackTo(tick)` restores a deep snapshot at `tick`, replays all recorded inputs for ticks `>= tick` up to `currentTick`, and updates `currentState` deterministically.",
        files={
            "src/sim/step.mjs": (
                "export function stepWorld(state, inputs) {\n"
                "  const next = { x: state.x, y: state.y, score: state.score };\n"
                "  for (const cmd of (inputs || [])) {\n"
                "    if (cmd.type === 'move') { next.x += cmd.dx; next.y += cmd.dy; }\n"
                "    else if (cmd.type === 'score') { next.score += cmd.pts; }\n"
                "  }\n"
                "  return next;\n"
                "}\n"
            ),
            "src/net/rollback.mjs": (
                "import { stepWorld } from '../sim/step.mjs';\n\n"
                "export class RollbackBuffer {\n"
                "  constructor(initialState) {\n"
                "    this.currentTick = 0;\n"
                "    this.currentState = { ...initialState };\n"
                "    this.snapshots = new Map([[0, { ...initialState }]]);\n"
                "    this.inputs = new Map();\n"
                "  }\n"
                "  advance(tickInputs) {\n"
                "    this.inputs.set(this.currentTick, tickInputs);\n"
                "    this.currentState = stepWorld(this.currentState, tickInputs);\n"
                "    this.currentTick += 1;\n"
                "    this.snapshots.set(this.currentTick, { ...this.currentState });\n"
                "  }\n"
                "  injectLateInput(tick, cmd) {\n"
                "    const arr = this.inputs.get(tick) || [];\n"
                "    arr.push(cmd);\n"
                "    this.inputs.set(tick, arr);\n"
                "    // BUG: does not rollback and replay from tick to currentTick\n"
                "  }\n"
                "}\n"
            ),
            "test/rollback.test.mjs": (
                "import test from 'node:test';\nimport assert from 'node:assert/strict';\n"
                "import { RollbackBuffer } from '../src/net/rollback.mjs';\n\n"
                "test('late input triggers deterministic rollback and replay', () => {\n"
                "  const rb = new RollbackBuffer({ x: 0, y: 0, score: 0 });\n"
                "  rb.advance([{ type: 'move', dx: 1, dy: 0 }]);\n"
                "  rb.advance([{ type: 'move', dx: 2, dy: 1 }]);\n"
                "  rb.advance([{ type: 'score', pts: 5 }]);\n"
                "  rb.injectLateInput(1, { type: 'move', dx: 0, dy: 10 });\n"
                "  assert.deepEqual(rb.currentState, { x: 3, y: 11, score: 5 });\n"
                "  assert.equal(rb.snapshots.get(2).y, 11);\n"
                "});\n"
            ),
        },
        hidden_test_files={
            "test/hidden_rollback.test.mjs": (
                "import test from 'node:test';\nimport assert from 'node:assert/strict';\n"
                "import { RollbackBuffer } from '../src/net/rollback.mjs';\n"
                "test('late input at tick 0 replays entire history', () => {\n"
                "  const rb = new RollbackBuffer({ x: 0, y: 0, score: 0 });\n"
                "  rb.advance([{ type: 'score', pts: 1 }]);\n"
                "  rb.advance([{ type: 'score', pts: 2 }]);\n"
                "  rb.injectLateInput(0, { type: 'score', pts: 10 });\n"
                "  assert.equal(rb.currentState.score, 13);\n"
                "  assert.equal(rb.currentTick, 2);\n"
                "});\n"
            ),
        },
        reference_edits={
            "src/net/rollback.mjs": (
                "import { stepWorld } from '../sim/step.mjs';\n\n"
                "export class RollbackBuffer {\n"
                "  constructor(initialState) {\n"
                "    this.currentTick = 0;\n"
                "    this.currentState = { ...initialState };\n"
                "    this.snapshots = new Map([[0, { ...initialState }]]);\n"
                "    this.inputs = new Map();\n"
                "  }\n"
                "  advance(tickInputs) {\n"
                "    this.inputs.set(this.currentTick, (tickInputs || []).slice());\n"
                "    this.currentState = stepWorld(this.currentState, tickInputs);\n"
                "    this.currentTick += 1;\n"
                "    this.snapshots.set(this.currentTick, { ...this.currentState });\n"
                "  }\n"
                "  injectLateInput(tick, cmd) {\n"
                "    const arr = (this.inputs.get(tick) || []).slice();\n"
                "    arr.push(cmd);\n"
                "    this.inputs.set(tick, arr);\n"
                "    let state = { ...this.snapshots.get(tick) };\n"
                "    for (let t = tick; t < this.currentTick; t++) {\n"
                "      state = stepWorld(state, this.inputs.get(t) || []);\n"
                "      this.snapshots.set(t + 1, { ...state });\n"
                "    }\n"
                "    this.currentState = state;\n"
                "  }\n"
                "}\n"
            ),
        },
    ))

    # 10 (test): SemVer comparator + range matcher
    tasks.append(_js_task(
        "eval_semver", "test",
        "Fix `src/pkg/semver.mjs` so `compareSemver(a, b)` orders numeric `major.minor.patch` properly (no lexicographic string compare) and `satisfies(ver, range)` handles `^` (caret) and `>=` ranges.",
        files={
            "src/pkg/semver.mjs": (
                "export function parseSemver(s) {\n"
                "  const [maj, min, pat] = s.trim().split('.').map(Number);\n"
                "  return [maj, min, pat];\n"
                "}\n"
                "export function compareSemver(a, b) {\n"
                "  // BUG: string compare puts '1.10.0' < '1.2.0'\n"
                "  return a < b ? -1 : a > b ? 1 : 0;\n"
                "}\n"
                "export function satisfies(ver, range) {\n"
                "  if (range.startsWith('>=')) return compareSemver(ver, range.slice(2)) >= 0;\n"
                "  if (range.startsWith('^')) {\n"
                "    const base = parseSemver(range.slice(1));\n"
                "    const v = parseSemver(ver);\n"
                "    return v[0] === base[0] && compareSemver(ver, range.slice(1)) >= 0;\n"
                "  }\n"
                "  return compareSemver(ver, range) === 0;\n"
                "}\n"
            ),
            "test/semver.test.mjs": (
                "import test from 'node:test';\nimport assert from 'node:assert/strict';\n"
                "import { compareSemver, satisfies } from '../src/pkg/semver.mjs';\n\n"
                "test('numeric compare and caret 0.x rule', () => {\n"
                "  assert.equal(compareSemver('1.10.0', '1.2.0'), 1);\n"
                "  assert.equal(satisfies('1.10.0', '^1.2.0'), true);\n"
                "  assert.equal(satisfies('2.0.0', '^1.2.0'), false);\n"
                "  // For 0.x, ^0.2.3 allows < 0.3.0 only\n"
                "  assert.equal(satisfies('0.2.9', '^0.2.3'), true);\n"
                "  assert.equal(satisfies('0.3.0', '^0.2.3'), false);\n"
                "});\n"
            ),
        },
        hidden_test_files={
            "test/hidden_semver.test.mjs": (
                "import test from 'node:test';\nimport assert from 'node:assert/strict';\n"
                "import { satisfies } from '../src/pkg/semver.mjs';\n"
                "test('0.0.x caret and >=', () => {\n"
                "  assert.equal(satisfies('0.0.4', '^0.0.3'), false);\n"
                "  assert.equal(satisfies('0.0.3', '^0.0.3'), true);\n"
                "  assert.equal(satisfies('1.12.0', '>=1.2.0'), true);\n"
                "});\n"
            ),
        },
        reference_edits={
            "src/pkg/semver.mjs": (
                "export function parseSemver(s) {\n"
                "  const [maj, min, pat] = s.trim().split('.').map(Number);\n"
                "  return [maj, min, pat];\n"
                "}\n"
                "export function compareSemver(a, b) {\n"
                "  const pa = parseSemver(a), pb = parseSemver(b);\n"
                "  for (let i = 0; i < 3; i++) {\n"
                "    if (pa[i] !== pb[i]) return pa[i] < pb[i] ? -1 : 1;\n"
                "  }\n"
                "  return 0;\n"
                "}\n"
                "export function satisfies(ver, range) {\n"
                "  if (range.startsWith('>=')) return compareSemver(ver, range.slice(2)) >= 0;\n"
                "  if (range.startsWith('^')) {\n"
                "    const baseStr = range.slice(1);\n"
                "    if (compareSemver(ver, baseStr) < 0) return false;\n"
                "    const [bmaj, bmin, bpat] = parseSemver(baseStr);\n"
                "    const [vmaj, vmin, vpat] = parseSemver(ver);\n"
                "    if (bmaj > 0) return vmaj === bmaj;\n"
                "    if (bmin > 0) return vmaj === 0 && vmin === bmin;\n"
                "    return vmaj === 0 && vmin === 0 && vpat === bpat;\n"
                "  }\n"
                "  return compareSemver(ver, range) === 0;\n"
                "}\n"
            ),
        },
    ))

    # 11 (test): Dependency cycle detector + topological build order
    tasks.append(_js_task(
        "eval_dep_graph", "test",
        "Fix `src/build/graph.mjs` so `buildOrder(deps)` returns a deterministic lexicographical topological order (dependencies before dependents) and throws an Error naming `'cycle'` when a cycle exists.",
        files={
            "src/build/graph.mjs": (
                "export function buildOrder(deps) {\n"
                "  // deps: { pkg: [dep1, dep2] }\n"
                "  // BUG: outputs dependents before dependencies and misses cycles\n"
                "  return Object.keys(deps).sort();\n"
                "}\n"
            ),
            "test/graph.test.mjs": (
                "import test from 'node:test';\nimport assert from 'node:assert/strict';\n"
                "import { buildOrder } from '../src/build/graph.mjs';\n\n"
                "test('lexicographical topo order and cycle detection', () => {\n"
                "  assert.deepEqual(buildOrder({ app: ['ui', 'core'], ui: ['core'], core: [] }), ['core', 'ui', 'app']);\n"
                "  assert.deepEqual(buildOrder({ b: [], a: [], c: ['a'] }), ['a', 'b', 'c']);\n"
                "  assert.throws(() => buildOrder({ a: ['b'], b: ['a'] }), /cycle/i);\n"
                "});\n"
            ),
        },
        hidden_test_files={
            "test/hidden_graph.test.mjs": (
                "import test from 'node:test';\nimport assert from 'node:assert/strict';\n"
                "import { buildOrder } from '../src/build/graph.mjs';\n"
                "test('diamond and implicit leaf dep', () => {\n"
                "  assert.deepEqual(buildOrder({ d: ['b', 'c'], b: ['a'], c: ['a'], a: [] }), ['a', 'b', 'c', 'd']);\n"
                "});\n"
            ),
        },
        reference_edits={
            "src/build/graph.mjs": (
                "export function buildOrder(deps) {\n"
                "  const nodes = new Set(Object.keys(deps));\n"
                "  for (const arr of Object.values(deps)) for (const d of arr) nodes.add(d);\n"
                "  const indeg = new Map();\n"
                "  const adj = new Map();\n"
                "  for (const n of nodes) { indeg.set(n, 0); adj.set(n, []); }\n"
                "  for (const [pkg, reqs] of Object.entries(deps)) {\n"
                "    for (const r of reqs) {\n"
                "      adj.get(r).push(pkg);\n"
                "      indeg.set(pkg, indeg.get(pkg) + 1);\n"
                "    }\n"
                "  }\n"
                "  const ready = [...nodes].filter((n) => indeg.get(n) === 0).sort();\n"
                "  const out = [];\n"
                "  while (ready.length) {\n"
                "    const u = ready.shift();\n"
                "    out.push(u);\n"
                "    for (const v of adj.get(u)) {\n"
                "      indeg.set(v, indeg.get(v) - 1);\n"
                "      if (indeg.get(v) === 0) { ready.push(v); ready.sort(); }\n"
                "    }\n"
                "  }\n"
                "  if (out.length !== nodes.size) throw new Error('Dependency cycle detected');\n"
                "  return out;\n"
                "}\n"
            ),
        },
    ))

    # 12 (test): TTL LRU cache in JS
    tasks.append(_js_task(
        "eval_ttl_cache", "test",
        "Fix `src/cache/lru.mjs` so `TtlLru` evicts expired entries before capacity checks, promotes on `get`, and evicts the least-recently-used live entry when full.",
        files={
            "src/cache/lru.mjs": (
                "export class TtlLru {\n"
                "  constructor(capacity) { this.cap = capacity; this.map = new Map(); }\n"
                "  get(k, now) {\n"
                "    const e = this.map.get(k);\n"
                "    if (!e) return undefined;\n"
                "    // BUG: forgets expiry check and LRU promotion\n"
                "    return e.val;\n"
                "  }\n"
                "  set(k, val, now, ttl) {\n"
                "    if (this.map.size >= this.cap && !this.map.has(k)) {\n"
                "      const oldest = this.map.keys().next().value;\n"
                "      this.map.delete(oldest);\n"
                "    }\n"
                "    this.map.set(k, { val, exp: now + ttl });\n"
                "  }\n"
                "}\n"
            ),
            "test/lru.test.mjs": (
                "import test from 'node:test';\nimport assert from 'node:assert/strict';\n"
                "import { TtlLru } from '../src/cache/lru.mjs';\n\n"
                "test('promotes on get and evicts expired before LRU', () => {\n"
                "  const c = new TtlLru(2);\n"
                "  c.set('a', 1, 0, 10);\n"
                "  c.set('b', 2, 0, 5);\n"
                "  assert.equal(c.get('a', 2), 1);\n"
                "  // At t=6, b is expired so setting c must NOT evict a\n"
                "  c.set('c', 3, 6, 10);\n"
                "  assert.equal(c.get('a', 7), 1);\n"
                "  assert.equal(c.get('b', 7), undefined);\n"
                "  assert.equal(c.get('c', 7), 3);\n"
                "});\n"
            ),
        },
        hidden_test_files={
            "test/hidden_lru.test.mjs": (
                "import test from 'node:test';\nimport assert from 'node:assert/strict';\n"
                "import { TtlLru } from '../src/cache/lru.mjs';\n"
                "test('live LRU eviction order after promotion', () => {\n"
                "  const c = new TtlLru(2);\n"
                "  c.set('x', 1, 0, 100);\n"
                "  c.set('y', 2, 0, 100);\n"
                "  assert.equal(c.get('x', 1), 1);\n"
                "  c.set('z', 3, 2, 100);\n"
                "  assert.equal(c.get('y', 3), undefined);\n"
                "  assert.equal(c.get('x', 3), 1);\n"
                "});\n"
            ),
        },
        reference_edits={
            "src/cache/lru.mjs": (
                "export class TtlLru {\n"
                "  constructor(capacity) { this.cap = capacity; this.map = new Map(); }\n"
                "  _purge(now) {\n"
                "    for (const [k, e] of this.map.entries()) {\n"
                "      if (e.exp <= now) this.map.delete(k);\n"
                "    }\n"
                "  }\n"
                "  get(k, now) {\n"
                "    const e = this.map.get(k);\n"
                "    if (!e) return undefined;\n"
                "    if (e.exp <= now) { this.map.delete(k); return undefined; }\n"
                "    this.map.delete(k);\n"
                "    this.map.set(k, e);\n"
                "    return e.val;\n"
                "  }\n"
                "  set(k, val, now, ttl) {\n"
                "    this._purge(now);\n"
                "    if (this.map.has(k)) this.map.delete(k);\n"
                "    while (this.map.size >= this.cap) {\n"
                "      const oldest = this.map.keys().next().value;\n"
                "      this.map.delete(oldest);\n"
                "    }\n"
                "    this.map.set(k, { val, exp: now + ttl });\n"
                "  }\n"
                "}\n"
            ),
        },
    ))

    return tasks


# ============================================================================
# 3. RUST TASKS (12 total: 8 train / 4 held-out test)
#    Inspired by real Lumi Rust repos (`AIGameEngine` scene/ECS/spatial/ring)
#    Uses `rustc --test src/lib.rs -o target_test && ./target_test` (~0.25s!)
# ============================================================================

def _rs_task(
    task_id: str,
    split: str,
    prompt: str,
    files: Dict[str, str],
    hidden_test_files: Dict[str, str],
    reference_edits: Dict[str, str],
    test_command: str = "rustc --edition 2021 --test src/lib.rs -o test_bin && ./test_bin",
) -> PolyglotAgenticTask:
    all_files = dict(files)
    all_files.update(_RS_DISTRACTORS)
    return PolyglotAgenticTask(
        task_id=f"rs_{task_id}",
        language="rust",
        split=split,
        prompt=prompt + " Work concisely: read only the relevant source/test files.",
        files=all_files,
        test_command=test_command,
        hidden_test_files=hidden_test_files,
        reference_edits=reference_edits,
        distractor_files=list(_RS_DISTRACTORS.keys()),
        max_turns=8,
    )


def _build_rust_tasks() -> List[PolyglotAgenticTask]:
    tasks: List[PolyglotAgenticTask] = []

    # 1 (train): Scene graph world transform propagation (inspired by AIGameEngine plinth-scene)
    tasks.append(_rs_task(
        "scene_transform", "train",
        "Fix `src/scene.rs` so `world_position(node_id)` accumulates `(x, y)` translation along the full parent chain and detects parent cycles by returning `None`.",
        files={
            "src/scene.rs": (
                "use std::collections::{HashMap, HashSet};\n\n"
                "#[derive(Clone, Debug)]\n"
                "pub struct Node {\n"
                "    pub parent: Option<u32>,\n"
                "    pub local_x: i64,\n"
                "    pub local_y: i64,\n"
                "}\n\n"
                "pub struct Scene {\n"
                "    pub nodes: HashMap<u32, Node>,\n"
                "}\n\n"
                "impl Scene {\n"
                "    pub fn new() -> Self { Self { nodes: HashMap::new() } }\n"
                "    pub fn insert(&mut self, id: u32, parent: Option<u32>, x: i64, y: i64) {\n"
                "        self.nodes.insert(id, Node { parent, local_x: x, local_y: y });\n"
                "    }\n"
                "    pub fn world_position(&self, id: u32) -> Option<(i64, i64)> {\n"
                "        // BUG: only reads immediate node, ignores ancestors and cycles\n"
                "        let _ = HashSet::<u32>::new();\n"
                "        let n = self.nodes.get(&id)?;\n"
                "        Some((n.local_x, n.local_y))\n"
                "    }\n"
                "}\n"
            ),
            "src/lib.rs": (
                "pub mod scene;\n"
                "#[cfg(test)]\nmod tests {\n"
                "    use super::scene::Scene;\n"
                "    #[test]\n    fn test_chain_and_cycle() {\n"
                "        let mut s = Scene::new();\n"
                "        s.insert(1, None, 10, 20);\n"
                "        s.insert(2, Some(1), 5, -3);\n"
                "        s.insert(3, Some(2), 1, 2);\n"
                "        assert_eq!(s.world_position(3), Some((16, 19)));\n"
                "        s.insert(10, Some(11), 1, 1);\n"
                "        s.insert(11, Some(10), 2, 2);\n"
                "        assert_eq!(s.world_position(10), None);\n"
                "    }\n"
                "}\n"
            ),
        },
        hidden_test_files={
            "src/hidden.rs": "",
            "src/lib.rs": (
                "pub mod scene;\n"
                "#[cfg(test)]\nmod tests {\n"
                "    use super::scene::Scene;\n"
                "    #[test]\n    fn test_chain_and_cycle() {\n"
                "        let mut s = Scene::new();\n"
                "        s.insert(1, None, 10, 20);\n"
                "        s.insert(2, Some(1), 5, -3);\n"
                "        s.insert(3, Some(2), 1, 2);\n"
                "        assert_eq!(s.world_position(3), Some((16, 19)));\n"
                "        assert_eq!(s.world_position(999), None);\n"
                "        s.insert(4, Some(999), 1, 1);\n"
                "        assert_eq!(s.world_position(4), None);\n"
                "        s.insert(10, Some(11), 1, 1);\n"
                "        s.insert(11, Some(10), 2, 2);\n"
                "        assert_eq!(s.world_position(10), None);\n"
                "    }\n"
                "}\n"
            ),
        },
        reference_edits={
            "src/scene.rs": (
                "use std::collections::{HashMap, HashSet};\n\n"
                "#[derive(Clone, Debug)]\n"
                "pub struct Node {\n"
                "    pub parent: Option<u32>,\n"
                "    pub local_x: i64,\n"
                "    pub local_y: i64,\n"
                "}\n\n"
                "pub struct Scene {\n"
                "    pub nodes: HashMap<u32, Node>,\n"
                "}\n\n"
                "impl Scene {\n"
                "    pub fn new() -> Self { Self { nodes: HashMap::new() } }\n"
                "    pub fn insert(&mut self, id: u32, parent: Option<u32>, x: i64, y: i64) {\n"
                "        self.nodes.insert(id, Node { parent, local_x: x, local_y: y });\n"
                "    }\n"
                "    pub fn world_position(&self, id: u32) -> Option<(i64, i64)> {\n"
                "        let mut seen = HashSet::new();\n"
                "        let mut cur = Some(id);\n"
                "        let (mut tx, mut ty) = (0i64, 0i64);\n"
                "        while let Some(nid) = cur {\n"
                "            if !seen.insert(nid) { return None; }\n"
                "            let n = self.nodes.get(&nid)?;\n"
                "            tx += n.local_x;\n"
                "            ty += n.local_y;\n"
                "            cur = n.parent;\n"
                "        }\n"
                "        Some((tx, ty))\n"
                "    }\n"
                "}\n"
            ),
        },
    ))

    # 2 (train): Generational Arena (ECS entity slot allocator)
    tasks.append(_rs_task(
        "gen_arena", "train",
        "Fix `src/arena.rs` so `remove(handle)` increments slot generation (invalidating stale handles) and recycles the freed slot on the next `insert`.",
        files={
            "src/arena.rs": (
                "#[derive(Copy, Clone, Debug, PartialEq, Eq)]\n"
                "pub struct Handle { pub index: usize, pub gen: u32 }\n\n"
                "struct Slot<T> { gen: u32, value: Option<T> }\n\n"
                "pub struct Arena<T> { slots: Vec<Slot<T>>, free: Vec<usize> }\n\n"
                "impl<T> Arena<T> {\n"
                "    pub fn new() -> Self { Self { slots: Vec::new(), free: Vec::new() } }\n"
                "    pub fn insert(&mut self, val: T) -> Handle {\n"
                "        // BUG: ignores free list\n"
                "        let idx = self.slots.len();\n"
                "        self.slots.push(Slot { gen: 0, value: Some(val) });\n"
                "        Handle { index: idx, gen: 0 }\n"
                "    }\n"
                "    pub fn get(&self, h: Handle) -> Option<&T> {\n"
                "        let s = self.slots.get(h.index)?;\n"
                "        if s.gen != h.gen { return None; }\n"
                "        s.value.as_ref()\n"
                "    }\n"
                "    pub fn remove(&mut self, h: Handle) -> Option<T> {\n"
                "        let s = self.slots.get_mut(h.index)?;\n"
                "        if s.gen != h.gen { return None; }\n"
                "        // BUG: does not bump gen or push to free list\n"
                "        s.value.take()\n"
                "    }\n"
                "    pub fn slot_count(&self) -> usize { self.slots.len() }\n"
                "}\n"
            ),
            "src/lib.rs": (
                "pub mod arena;\n"
                "#[cfg(test)]\nmod tests {\n"
                "    use super::arena::Arena;\n"
                "    #[test]\n    fn test_stale_handle_and_reuse() {\n"
                "        let mut a = Arena::new();\n"
                "        let h1 = a.insert(\"hero\");\n"
                "        assert_eq!(a.remove(h1), Some(\"hero\"));\n"
                "        assert_eq!(a.get(h1), None);\n"
                "        let h2 = a.insert(\"mage\");\n"
                "        assert_eq!(a.slot_count(), 1);\n"
                "        assert_eq!(a.get(h1), None);\n"
                "        assert_eq!(a.get(h2), Some(&\"mage\"));\n"
                "    }\n"
                "}\n"
            ),
        },
        hidden_test_files={
            "src/lib.rs": (
                "pub mod arena;\n"
                "#[cfg(test)]\nmod tests {\n"
                "    use super::arena::Arena;\n"
                "    #[test]\n    fn test_stale_handle_and_reuse() {\n"
                "        let mut a = Arena::new();\n"
                "        let h1 = a.insert(\"hero\");\n"
                "        assert_eq!(a.remove(h1), Some(\"hero\"));\n"
                "        assert_eq!(a.remove(h1), None);\n"
                "        let h2 = a.insert(\"mage\");\n"
                "        assert_eq!(a.slot_count(), 1);\n"
                "        assert_eq!(a.get(h1), None);\n"
                "        assert_eq!(a.get(h2), Some(&\"mage\"));\n"
                "    }\n"
                "}\n"
            ),
        },
        reference_edits={
            "src/arena.rs": (
                "#[derive(Copy, Clone, Debug, PartialEq, Eq)]\n"
                "pub struct Handle { pub index: usize, pub gen: u32 }\n\n"
                "struct Slot<T> { gen: u32, value: Option<T> }\n\n"
                "pub struct Arena<T> { slots: Vec<Slot<T>>, free: Vec<usize> }\n\n"
                "impl<T> Arena<T> {\n"
                "    pub fn new() -> Self { Self { slots: Vec::new(), free: Vec::new() } }\n"
                "    pub fn insert(&mut self, val: T) -> Handle {\n"
                "        if let Some(idx) = self.free.pop() {\n"
                "            let s = &mut self.slots[idx];\n"
                "            s.value = Some(val);\n"
                "            return Handle { index: idx, gen: s.gen };\n"
                "        }\n"
                "        let idx = self.slots.len();\n"
                "        self.slots.push(Slot { gen: 0, value: Some(val) });\n"
                "        Handle { index: idx, gen: 0 }\n"
                "    }\n"
                "    pub fn get(&self, h: Handle) -> Option<&T> {\n"
                "        let s = self.slots.get(h.index)?;\n"
                "        if s.gen != h.gen { return None; }\n"
                "        s.value.as_ref()\n"
                "    }\n"
                "    pub fn remove(&mut self, h: Handle) -> Option<T> {\n"
                "        let s = self.slots.get_mut(h.index)?;\n"
                "        if s.gen != h.gen || s.value.is_none() { return None; }\n"
                "        let out = s.value.take();\n"
                "        s.gen = s.gen.wrapping_add(1);\n"
                "        self.free.push(h.index);\n"
                "        out\n"
                "    }\n"
                "    pub fn slot_count(&self) -> usize { self.slots.len() }\n"
                "}\n"
            ),
        },
    ))

    # 3 (train): Bounded Ring Buffer with overwrite-oldest semantics
    tasks.append(_rs_task(
        "ring_buffer", "train",
        "Fix `src/ring.rs` so `RingBuf::push` overwrites the oldest item when full, `pop` returns items in FIFO order, and `len` stays capped at `cap`.",
        files={
            "src/ring.rs": (
                "pub struct RingBuf<T> {\n"
                "    buf: Vec<Option<T>>,\n"
                "    head: usize,\n"
                "    len: usize,\n"
                "}\n"
                "impl<T> RingBuf<T> {\n"
                "    pub fn new(cap: usize) -> Self {\n"
                "        let mut buf = Vec::with_capacity(cap);\n"
                "        for _ in 0..cap { buf.push(None); }\n"
                "        Self { buf, head: 0, len: 0 }\n"
                "    }\n"
                "    pub fn len(&self) -> usize { self.len }\n"
                "    pub fn push(&mut self, val: T) {\n"
                "        let cap = self.buf.len();\n"
                "        if cap == 0 { return; }\n"
                "        let tail = (self.head + self.len) % cap;\n"
                "        self.buf[tail] = Some(val);\n"
                "        // BUG: increments len past cap and never advances head on overwrite\n"
                "        self.len += 1;\n"
                "    }\n"
                "    pub fn pop(&mut self) -> Option<T> {\n"
                "        if self.len == 0 { return None; }\n"
                "        let cap = self.buf.len();\n"
                "        let out = self.buf[self.head].take();\n"
                "        self.head = (self.head + 1) % cap;\n"
                "        self.len -= 1;\n"
                "        out\n"
                "    }\n"
                "}\n"
            ),
            "src/lib.rs": (
                "pub mod ring;\n"
                "#[cfg(test)]\nmod tests {\n"
                "    use super::ring::RingBuf;\n"
                "    #[test]\n    fn test_overwrite_fifo() {\n"
                "        let mut r = RingBuf::new(3);\n"
                "        for x in 1..=5 { r.push(x); }\n"
                "        assert_eq!(r.len(), 3);\n"
                "        assert_eq!(r.pop(), Some(3));\n"
                "        assert_eq!(r.pop(), Some(4));\n"
                "        assert_eq!(r.pop(), Some(5));\n"
                "        assert_eq!(r.pop(), None);\n"
                "    }\n"
                "}\n"
            ),
        },
        hidden_test_files={
            "src/lib.rs": (
                "pub mod ring;\n"
                "#[cfg(test)]\nmod tests {\n"
                "    use super::ring::RingBuf;\n"
                "    #[test]\n    fn test_overwrite_fifo() {\n"
                "        let mut r = RingBuf::new(2);\n"
                "        r.push(10); r.push(20); r.push(30);\n"
                "        assert_eq!(r.pop(), Some(20));\n"
                "        r.push(40); r.push(50);\n"
                "        assert_eq!(r.len(), 2);\n"
                "        assert_eq!(r.pop(), Some(40));\n"
                "        assert_eq!(r.pop(), Some(50));\n"
                "        assert_eq!(r.pop(), None);\n"
                "    }\n"
                "}\n"
            ),
        },
        reference_edits={
            "src/ring.rs": (
                "pub struct RingBuf<T> {\n"
                "    buf: Vec<Option<T>>,\n"
                "    head: usize,\n"
                "    len: usize,\n"
                "}\n"
                "impl<T> RingBuf<T> {\n"
                "    pub fn new(cap: usize) -> Self {\n"
                "        let mut buf = Vec::with_capacity(cap);\n"
                "        for _ in 0..cap { buf.push(None); }\n"
                "        Self { buf, head: 0, len: 0 }\n"
                "    }\n"
                "    pub fn len(&self) -> usize { self.len }\n"
                "    pub fn push(&mut self, val: T) {\n"
                "        let cap = self.buf.len();\n"
                "        if cap == 0 { return; }\n"
                "        if self.len == cap {\n"
                "            self.buf[self.head] = Some(val);\n"
                "            self.head = (self.head + 1) % cap;\n"
                "        } else {\n"
                "            let tail = (self.head + self.len) % cap;\n"
                "            self.buf[tail] = Some(val);\n"
                "            self.len += 1;\n"
                "        }\n"
                "    }\n"
                "    pub fn pop(&mut self) -> Option<T> {\n"
                "        if self.len == 0 { return None; }\n"
                "        let cap = self.buf.len();\n"
                "        let out = self.buf[self.head].take();\n"
                "        self.head = (self.head + 1) % cap;\n"
                "        self.len -= 1;\n"
                "        out\n"
                "    }\n"
                "}\n"
            ),
        },
    ))

    # 4 (train): 2D AABB spatial intersection & negative coordinate cell hashing
    tasks.append(_rs_task(
        "spatial_grid", "train",
        "Fix `src/spatial.rs` so `cell_of(coord, cell_size)` uses Euclidean floor division (`div_euclid`) for negative coordinates and `query_radius` returns sorted unique entity IDs within squared distance `<= r*r`.",
        files={
            "src/spatial.rs": (
                "use std::collections::HashMap;\n\n"
                "pub fn cell_of(v: i64, size: i64) -> i64 {\n"
                "    // BUG: truncating division maps -1..0 into cell 0 instead of -1\n"
                "    v / size\n"
                "}\n\n"
                "pub struct SpatialGrid {\n"
                "    cell_size: i64,\n"
                "    cells: HashMap<(i64, i64), Vec<(u32, i64, i64)>>,\n"
                "}\n\n"
                "impl SpatialGrid {\n"
                "    pub fn new(cell_size: i64) -> Self { Self { cell_size, cells: HashMap::new() } }\n"
                "    pub fn insert(&mut self, id: u32, x: i64, y: i64) {\n"
                "        let c = (cell_of(x, self.cell_size), cell_of(y, self.cell_size));\n"
                "        self.cells.entry(c).or_default().push((id, x, y));\n"
                "    }\n"
                "    pub fn query_radius(&self, x: i64, y: i64, r: i64) -> Vec<u32> {\n"
                "        let min_cx = cell_of(x - r, self.cell_size);\n"
                "        let max_cx = cell_of(x + r, self.cell_size);\n"
                "        let min_cy = cell_of(y - r, self.cell_size);\n"
                "        let max_cy = cell_of(y + r, self.cell_size);\n"
                "        let mut out = Vec::new();\n"
                "        for cx in min_cx..=max_cx {\n"
                "            for cy in min_cy..=max_cy {\n"
                "                if let Some(bucket) = self.cells.get(&(cx, cy)) {\n"
                "                    for &(id, px, py) in bucket {\n"
                "                        let dx = px - x; let dy = py - y;\n"
                "                        if dx * dx + dy * dy < r * r { out.push(id); }\n"
                "                    }\n"
                "                }\n"
                "            }\n"
                "        }\n"
                "        out\n"
                "    }\n"
                "}\n"
            ),
            "src/lib.rs": (
                "pub mod spatial;\n"
                "#[cfg(test)]\nmod tests {\n"
                "    use super::spatial::{cell_of, SpatialGrid};\n"
                "    #[test]\n    fn test_negative_cells_and_boundary() {\n"
                "        assert_eq!(cell_of(-1, 10), -1);\n"
                "        assert_eq!(cell_of(-10, 10), -1);\n"
                "        let mut g = SpatialGrid::new(10);\n"
                "        g.insert(2, -3, 0);\n"
                "        g.insert(1, 5, 0);\n"
                "        g.insert(3, 6, 0);\n"
                "        assert_eq!(g.query_radius(0, 0, 5), vec![1, 2]);\n"
                "    }\n"
                "}\n"
            ),
        },
        hidden_test_files={
            "src/lib.rs": (
                "pub mod spatial;\n"
                "#[cfg(test)]\nmod tests {\n"
                "    use super::spatial::{cell_of, SpatialGrid};\n"
                "    #[test]\n    fn test_negative_cells_and_boundary() {\n"
                "        assert_eq!(cell_of(-11, 10), -2);\n"
                "        let mut g = SpatialGrid::new(10);\n"
                "        g.insert(9, -4, -3);\n"
                "        g.insert(2, 0, 5);\n"
                "        assert_eq!(g.query_radius(0, 0, 5), vec![2, 9]);\n"
                "    }\n"
                "}\n"
            ),
        },
        reference_edits={
            "src/spatial.rs": (
                "use std::collections::HashMap;\n\n"
                "pub fn cell_of(v: i64, size: i64) -> i64 {\n"
                "    v.div_euclid(size)\n"
                "}\n\n"
                "pub struct SpatialGrid {\n"
                "    cell_size: i64,\n"
                "    cells: HashMap<(i64, i64), Vec<(u32, i64, i64)>>,\n"
                "}\n\n"
                "impl SpatialGrid {\n"
                "    pub fn new(cell_size: i64) -> Self { Self { cell_size, cells: HashMap::new() } }\n"
                "    pub fn insert(&mut self, id: u32, x: i64, y: i64) {\n"
                "        let c = (cell_of(x, self.cell_size), cell_of(y, self.cell_size));\n"
                "        self.cells.entry(c).or_default().push((id, x, y));\n"
                "    }\n"
                "    pub fn query_radius(&self, x: i64, y: i64, r: i64) -> Vec<u32> {\n"
                "        let min_cx = cell_of(x - r, self.cell_size);\n"
                "        let max_cx = cell_of(x + r, self.cell_size);\n"
                "        let min_cy = cell_of(y - r, self.cell_size);\n"
                "        let max_cy = cell_of(y + r, self.cell_size);\n"
                "        let mut out = Vec::new();\n"
                "        for cx in min_cx..=max_cx {\n"
                "            for cy in min_cy..=max_cy {\n"
                "                if let Some(bucket) = self.cells.get(&(cx, cy)) {\n"
                "                    for &(id, px, py) in bucket {\n"
                "                        let dx = px - x; let dy = py - y;\n"
                "                        if dx * dx + dy * dy <= r * r { out.push(id); }\n"
                "                    }\n"
                "                }\n"
                "            }\n"
                "        }\n"
                "        out.sort_unstable();\n"
                "        out.dedup();\n"
                "        out\n"
                "    }\n"
                "}\n"
            ),
        },
    ))

    # 5 (train): Run-length codec with escape handling
    tasks.append(_rs_task(
        "rle_codec", "train",
        "Fix `src/rle.rs` so `encode` splits runs longer than 255 bytes into multiple `(count, byte)` pairs and `decode` rejects odd-length or zero-count corrupted inputs with `Err`.",
        files={
            "src/rle.rs": (
                "pub fn encode(data: &[u8]) -> Vec<u8> {\n"
                "    if data.is_empty() { return Vec::new(); }\n"
                "    let mut out = Vec::new();\n"
                "    let mut cur = data[0];\n"
                "    let mut count: usize = 1;\n"
                "    for &b in &data[1..] {\n"
                "        if b == cur {\n"
                "            count += 1;\n"
                "        } else {\n"
                "            // BUG: casts count > 255 to u8, truncating!\n"
                "            out.push(count as u8);\n"
                "            out.push(cur);\n"
                "            cur = b; count = 1;\n"
                "        }\n"
                "    }\n"
                "    out.push(count as u8);\n"
                "    out.push(cur);\n"
                "    out\n"
                "}\n\n"
                "pub fn decode(enc: &[u8]) -> Result<Vec<u8>, &'static str> {\n"
                "    let mut out = Vec::new();\n"
                "    for chunk in enc.chunks(2) {\n"
                "        let c = chunk[0] as usize;\n"
                "        let b = chunk[1];\n"
                "        for _ in 0..c { out.push(b); }\n"
                "    }\n"
                "    Ok(out)\n"
                "}\n"
            ),
            "src/lib.rs": (
                "pub mod rle;\n"
                "#[cfg(test)]\nmod tests {\n"
                "    use super::rle::{encode, decode};\n"
                "    #[test]\n    fn test_long_run_and_validation() {\n"
                "        let big = vec![b'A'; 300];\n"
                "        assert_eq!(decode(&encode(&big)).unwrap(), big);\n"
                "        assert!(decode(&[3]).is_err());\n"
                "        assert!(decode(&[0, b'x']).is_err());\n"
                "    }\n"
                "}\n"
            ),
        },
        hidden_test_files={
            "src/lib.rs": (
                "pub mod rle;\n"
                "#[cfg(test)]\nmod tests {\n"
                "    use super::rle::{encode, decode};\n"
                "    #[test]\n    fn test_long_run_and_validation() {\n"
                "        assert_eq!(decode(&encode(&[])).unwrap(), Vec::<u8>::new());\n"
                "        let mut mix = vec![b'Z'; 512];\n"
                "        mix.push(b'Q');\n"
                "        assert_eq!(decode(&encode(&mix)).unwrap(), mix);\n"
                "        assert!(decode(&[1, 2, 3]).is_err());\n"
                "        assert!(decode(&[0, 5]).is_err());\n"
                "    }\n"
                "}\n"
            ),
        },
        reference_edits={
            "src/rle.rs": (
                "pub fn encode(data: &[u8]) -> Vec<u8> {\n"
                "    if data.is_empty() { return Vec::new(); }\n"
                "    let mut out = Vec::new();\n"
                "    let mut cur = data[0];\n"
                "    let mut count: u8 = 1;\n"
                "    for &b in &data[1..] {\n"
                "        if b == cur && count < 255 {\n"
                "            count += 1;\n"
                "        } else {\n"
                "            out.push(count);\n"
                "            out.push(cur);\n"
                "            cur = b; count = 1;\n"
                "        }\n"
                "    }\n"
                "    out.push(count);\n"
                "    out.push(cur);\n"
                "    out\n"
                "}\n\n"
                "pub fn decode(enc: &[u8]) -> Result<Vec<u8>, &'static str> {\n"
                "    if enc.len() % 2 != 0 { return Err(\"odd length\"); }\n"
                "    let mut out = Vec::new();\n"
                "    for chunk in enc.chunks_exact(2) {\n"
                "        if chunk[0] == 0 { return Err(\"zero run\"); }\n"
                "        out.extend(std::iter::repeat(chunk[1]).take(chunk[0] as usize));\n"
                "    }\n"
                "    Ok(out)\n"
                "}\n"
            ),
        },
    ))

    # 6 (train): Token-bucket rate limiter with fractional precision
    tasks.append(_rs_task(
        "token_bucket", "train",
        "Fix `src/limiter.rs` so `TokenBucket::take(now_ms, cost)` refills proportionally to elapsed time, caps tokens at `capacity`, handles out-of-order `now_ms < last_ms` safely without underflow, and only deducts when available.",
        files={
            "src/limiter.rs": (
                "pub struct TokenBucket {\n"
                "    cap: f64,\n"
                "    tokens: f64,\n"
                "    rate_per_ms: f64,\n"
                "    last_ms: u64,\n"
                "}\n"
                "impl TokenBucket {\n"
                "    pub fn new(cap: f64, rate_per_sec: f64, start_ms: u64) -> Self {\n"
                "        Self { cap, tokens: cap, rate_per_ms: rate_per_sec / 1000.0, last_ms: start_ms }\n"
                "    }\n"
                "    pub fn take(&mut self, now_ms: u64, cost: f64) -> bool {\n"
                "        // BUG 1: panics on now_ms < last_ms; BUG 2: no cap clamp; BUG 3: deducts even when failing\n"
                "        let dt = (now_ms - self.last_ms) as f64;\n"
                "        self.tokens += dt * self.rate_per_ms;\n"
                "        self.last_ms = now_ms;\n"
                "        self.tokens -= cost;\n"
                "        self.tokens >= 0.0\n"
                "    }\n"
                "}\n"
            ),
            "src/lib.rs": (
                "pub mod limiter;\n"
                "#[cfg(test)]\nmod tests {\n"
                "    use super::limiter::TokenBucket;\n"
                "    #[test]\n    fn test_cap_and_clock_skew() {\n"
                "        let mut b = TokenBucket::new(10.0, 10.0, 1000);\n"
                "        assert!(b.take(5000, 10.0));\n"
                "        assert!(!b.take(5000, 1.0));\n"
                "        assert!(!b.take(4000, 1.0));\n"
                "        assert!(b.take(5500, 5.0));\n"
                "    }\n"
                "}\n"
            ),
        },
        hidden_test_files={
            "src/lib.rs": (
                "pub mod limiter;\n"
                "#[cfg(test)]\nmod tests {\n"
                "    use super::limiter::TokenBucket;\n"
                "    #[test]\n    fn test_cap_and_clock_skew() {\n"
                "        let mut b = TokenBucket::new(5.0, 2.0, 100);\n"
                "        assert!(!b.take(100, 6.0));\n"
                "        assert!(b.take(100, 5.0));\n"
                "        assert!(b.take(1100, 2.0));\n"
                "    }\n"
                "}\n"
            ),
        },
        reference_edits={
            "src/limiter.rs": (
                "pub struct TokenBucket {\n"
                "    cap: f64,\n"
                "    tokens: f64,\n"
                "    rate_per_ms: f64,\n"
                "    last_ms: u64,\n"
                "}\n"
                "impl TokenBucket {\n"
                "    pub fn new(cap: f64, rate_per_sec: f64, start_ms: u64) -> Self {\n"
                "        Self { cap, tokens: cap, rate_per_ms: rate_per_sec / 1000.0, last_ms: start_ms }\n"
                "    }\n"
                "    pub fn take(&mut self, now_ms: u64, cost: f64) -> bool {\n"
                "        if now_ms > self.last_ms {\n"
                "            let dt = (now_ms - self.last_ms) as f64;\n"
                "            self.tokens = (self.tokens + dt * self.rate_per_ms).min(self.cap);\n"
                "            self.last_ms = now_ms;\n"
                "        }\n"
                "        if self.tokens + 1e-9 >= cost {\n"
                "            self.tokens = (self.tokens - cost).max(0.0);\n"
                "            true\n"
                "        } else {\n"
                "            false\n"
                "        }\n"
                "    }\n"
                "}\n"
            ),
        },
    ))

    # 7 (train): Bitset with range count and union/intersection
    tasks.append(_rs_task(
        "bitset", "train",
        "Fix `src/bitset.rs` so `BitSet::set`, `contains`, `count_ones`, and `intersect` work across multi-word (>64 bit) indices without out-of-bounds panics.",
        files={
            "src/bitset.rs": (
                "pub struct BitSet { words: Vec<u64> }\n"
                "impl BitSet {\n"
                "    pub fn new() -> Self { Self { words: Vec::new() } }\n"
                "    pub fn set(&mut self, bit: usize) {\n"
                "        let w = bit / 64;\n"
                "        if self.words.len() <= w { self.words.resize(w + 1, 0); }\n"
                "        // BUG: shifts by `bit` instead of `bit % 64` (panics for bit >= 64)\n"
                "        self.words[w] |= 1u64 << bit;\n"
                "    }\n"
                "    pub fn contains(&self, bit: usize) -> bool {\n"
                "        let w = bit / 64;\n"
                "        self.words.get(w).map_or(false, |v| (v & (1u64 << (bit % 64))) != 0)\n"
                "    }\n"
                "    pub fn count_ones(&self) -> u32 {\n"
                "        self.words.iter().map(|w| w.count_ones()).sum()\n"
                "    }\n"
                "    pub fn intersect(&self, other: &Self) -> Self {\n"
                "        let n = self.words.len().min(other.words.len());\n"
                "        let words = (0..n).map(|i| self.words[i] & other.words[i]).collect();\n"
                "        Self { words }\n"
                "    }\n"
                "}\n"
            ),
            "src/lib.rs": (
                "pub mod bitset;\n"
                "#[cfg(test)]\nmod tests {\n"
                "    use super::bitset::BitSet;\n"
                "    #[test]\n    fn test_multi_word_bitset() {\n"
                "        let mut a = BitSet::new();\n"
                "        let mut b = BitSet::new();\n"
                "        a.set(0); a.set(64); a.set(130);\n"
                "        b.set(64); b.set(200);\n"
                "        assert!(a.contains(130));\n"
                "        assert_eq!(a.count_ones(), 3);\n"
                "        let c = a.intersect(&b);\n"
                "        assert_eq!(c.count_ones(), 1);\n"
                "        assert!(c.contains(64));\n"
                "    }\n"
                "}\n"
            ),
        },
        hidden_test_files={
            "src/lib.rs": (
                "pub mod bitset;\n"
                "#[cfg(test)]\nmod tests {\n"
                "    use super::bitset::BitSet;\n"
                "    #[test]\n    fn test_multi_word_bitset() {\n"
                "        let mut a = BitSet::new();\n"
                "        a.set(63); a.set(64); a.set(255);\n"
                "        assert!(a.contains(63) && a.contains(64) && a.contains(255));\n"
                "        assert!(!a.contains(999));\n"
                "    }\n"
                "}\n"
            ),
        },
        reference_edits={
            "src/bitset.rs": (
                "pub struct BitSet { words: Vec<u64> }\n"
                "impl BitSet {\n"
                "    pub fn new() -> Self { Self { words: Vec::new() } }\n"
                "    pub fn set(&mut self, bit: usize) {\n"
                "        let w = bit / 64;\n"
                "        if self.words.len() <= w { self.words.resize(w + 1, 0); }\n"
                "        self.words[w] |= 1u64 << (bit % 64);\n"
                "    }\n"
                "    pub fn contains(&self, bit: usize) -> bool {\n"
                "        let w = bit / 64;\n"
                "        self.words.get(w).map_or(false, |v| (v & (1u64 << (bit % 64))) != 0)\n"
                "    }\n"
                "    pub fn count_ones(&self) -> u32 {\n"
                "        self.words.iter().map(|w| w.count_ones()).sum()\n"
                "    }\n"
                "    pub fn intersect(&self, other: &Self) -> Self {\n"
                "        let n = self.words.len().min(other.words.len());\n"
                "        let words = (0..n).map(|i| self.words[i] & other.words[i]).collect();\n"
                "        Self { words }\n"
                "    }\n"
                "}\n"
            ),
        },
    ))

    # 8 (train): Expression tokenizer with quoted strings & escape handling
    tasks.append(_rs_task(
        "shell_split", "train",
        "Fix `src/lexer.rs` so `split_args(input)` splits whitespace-delimited tokens, preserves spaces inside double quotes, supports `\\\"` escapes inside quotes, and returns `Err` on unclosed quotes.",
        files={
            "src/lexer.rs": (
                "pub fn split_args(input: &str) -> Result<Vec<String>, &'static str> {\n"
                "    // BUG: naive whitespace split ignores quotes & escapes\n"
                "    Ok(input.split_whitespace().map(|s| s.to_string()).collect())\n"
                "}\n"
            ),
            "src/lib.rs": (
                "pub mod lexer;\n"
                "#[cfg(test)]\nmod tests {\n"
                "    use super::lexer::split_args;\n"
                "    #[test]\n    fn test_quotes_and_escapes() {\n"
                "        assert_eq!(split_args(\"run \\\"hello world\\\" --flag\").unwrap(), vec![\"run\", \"hello world\", \"--flag\"]);\n"
                "        assert_eq!(split_args(\"say \\\"a\\\\\\\"b\\\"\").unwrap(), vec![\"say\", \"a\\\"b\"]);\n"
                "        assert!(split_args(\"bad \\\"unclosed\").is_err());\n"
                "    }\n"
                "}\n"
            ),
        },
        hidden_test_files={
            "src/lib.rs": (
                "pub mod lexer;\n"
                "#[cfg(test)]\nmod tests {\n"
                "    use super::lexer::split_args;\n"
                "    #[test]\n    fn test_quotes_and_escapes() {\n"
                "        assert_eq!(split_args(\"  a   \\\"b c\\\"  \").unwrap(), vec![\"a\", \"b c\"]);\n"
                "        assert!(split_args(\"\\\"\").is_err());\n"
                "    }\n"
                "}\n"
            ),
        },
        reference_edits={
            "src/lexer.rs": (
                "pub fn split_args(input: &str) -> Result<Vec<String>, &'static str> {\n"
                "    let mut out = Vec::new();\n"
                "    let mut cur = String::new();\n"
                "    let mut in_quote = false;\n"
                "    let mut chars = input.chars().peekable();\n"
                "    let mut has_tok = false;\n"
                "    while let Some(c) = chars.next() {\n"
                "        if in_quote {\n"
                "            if c == '\\\\' {\n"
                "                if let Some(nxt) = chars.next() { cur.push(nxt); }\n"
                "                else { return Err(\"dangling escape\"); }\n"
                "            } else if c == '\"' {\n"
                "                in_quote = false;\n"
                "            } else {\n"
                "                cur.push(c);\n"
                "            }\n"
                "        } else if c == '\"' {\n"
                "            in_quote = true;\n"
                "            has_tok = true;\n"
                "        } else if c.is_whitespace() {\n"
                "            if has_tok { out.push(std::mem::take(&mut cur)); has_tok = false; }\n"
                "        } else {\n"
                "            cur.push(c);\n"
                "            has_tok = true;\n"
                "        }\n"
                "    }\n"
                "    if in_quote { return Err(\"unclosed quote\"); }\n"
                "    if has_tok { out.push(cur); }\n"
                "    Ok(out)\n"
                "}\n"
            ),
        },
    ))

    # --- 4 HELD-OUT RUST TEST TASKS ---

    # 9 (test): Multi-file Rust ECS component query + dirty flag invalidation
    tasks.append(_rs_task(
        "eval_ecs_dirty", "test",
        "Fix `src/ecs.rs` so `World::set_pos` marks the entity dirty, `World::sync_bounds` updates cached AABBs only for dirty entities and clears dirty flags, and `World::despawn` removes position, bounds, and dirty flags.",
        files={
            "src/types.rs": (
                "#[derive(Copy, Clone, Debug, PartialEq, Eq)]\n"
                "pub struct Aabb { pub min_x: i64, pub max_x: i64, pub min_y: i64, pub max_y: i64 }\n"
            ),
            "src/ecs.rs": (
                "use std::collections::{HashMap, HashSet};\n"
                "use crate::types::Aabb;\n\n"
                "pub struct World {\n"
                "    pos: HashMap<u32, (i64, i64, i64)>,\n"
                "    bounds: HashMap<u32, Aabb>,\n"
                "    dirty: HashSet<u32>,\n"
                "}\n"
                "impl World {\n"
                "    pub fn new() -> Self { Self { pos: HashMap::new(), bounds: HashMap::new(), dirty: HashSet::new() } }\n"
                "    pub fn set_pos(&mut self, id: u32, x: i64, y: i64, half: i64) {\n"
                "        self.pos.insert(id, (x, y, half));\n"
                "        // BUG: forgets to mark dirty\n"
                "    }\n"
                "    pub fn despawn(&mut self, id: u32) {\n"
                "        self.pos.remove(&id);\n"
                "        // BUG: leaves stale bounds and dirty entry\n"
                "    }\n"
                "    pub fn sync_bounds(&mut self) -> usize {\n"
                "        let mut n = 0;\n"
                "        for &id in &self.dirty {\n"
                "            if let Some(&(x, y, h)) = self.pos.get(&id) {\n"
                "                self.bounds.insert(id, Aabb { min_x: x - h, max_x: x + h, min_y: y - h, max_y: y + h });\n"
                "                n += 1;\n"
                "            }\n"
                "        }\n"
                "        // BUG: never clears dirty\n"
                "        n\n"
                "    }\n"
                "    pub fn bounds(&self, id: u32) -> Option<Aabb> { self.bounds.get(&id).copied() }\n"
                "}\n"
            ),
            "src/lib.rs": (
                "pub mod types;\npub mod ecs;\n"
                "#[cfg(test)]\nmod tests {\n"
                "    use super::{ecs::World, types::Aabb};\n"
                "    #[test]\n    fn test_dirty_sync_and_despawn() {\n"
                "        let mut w = World::new();\n"
                "        w.set_pos(1, 10, 20, 5);\n"
                "        assert_eq!(w.sync_bounds(), 1);\n"
                "        assert_eq!(w.sync_bounds(), 0);\n"
                "        assert_eq!(w.bounds(1), Some(Aabb { min_x: 5, max_x: 15, min_y: 15, max_y: 25 }));\n"
                "        w.despawn(1);\n"
                "        assert_eq!(w.bounds(1), None);\n"
                "    }\n"
                "}\n"
            ),
        },
        hidden_test_files={
            "src/lib.rs": (
                "pub mod types;\npub mod ecs;\n"
                "#[cfg(test)]\nmod tests {\n"
                "    use super::{ecs::World, types::Aabb};\n"
                "    #[test]\n    fn test_dirty_sync_and_despawn() {\n"
                "        let mut w = World::new();\n"
                "        w.set_pos(1, 0, 0, 2);\n"
                "        w.set_pos(2, 5, 5, 1);\n"
                "        assert_eq!(w.sync_bounds(), 2);\n"
                "        w.set_pos(2, 8, 8, 1);\n"
                "        assert_eq!(w.sync_bounds(), 1);\n"
                "        assert_eq!(w.bounds(2), Some(Aabb { min_x: 7, max_x: 9, min_y: 7, max_y: 9 }));\n"
                "        w.despawn(1);\n"
                "        assert_eq!(w.bounds(1), None);\n"
                "    }\n"
                "}\n"
            ),
        },
        reference_edits={
            "src/ecs.rs": (
                "use std::collections::{HashMap, HashSet};\n"
                "use crate::types::Aabb;\n\n"
                "pub struct World {\n"
                "    pos: HashMap<u32, (i64, i64, i64)>,\n"
                "    bounds: HashMap<u32, Aabb>,\n"
                "    dirty: HashSet<u32>,\n"
                "}\n"
                "impl World {\n"
                "    pub fn new() -> Self { Self { pos: HashMap::new(), bounds: HashMap::new(), dirty: HashSet::new() } }\n"
                "    pub fn set_pos(&mut self, id: u32, x: i64, y: i64, half: i64) {\n"
                "        self.pos.insert(id, (x, y, half));\n"
                "        self.dirty.insert(id);\n"
                "    }\n"
                "    pub fn despawn(&mut self, id: u32) {\n"
                "        self.pos.remove(&id);\n"
                "        self.bounds.remove(&id);\n"
                "        self.dirty.remove(&id);\n"
                "    }\n"
                "    pub fn sync_bounds(&mut self) -> usize {\n"
                "        let dirty_ids: Vec<u32> = self.dirty.drain().collect();\n"
                "        let mut n = 0;\n"
                "        for id in dirty_ids {\n"
                "            if let Some(&(x, y, h)) = self.pos.get(&id) {\n"
                "                self.bounds.insert(id, Aabb { min_x: x - h, max_x: x + h, min_y: y - h, max_y: y + h });\n"
                "                n += 1;\n"
                "            }\n"
                "        }\n"
                "        n\n"
                "    }\n"
                "    pub fn bounds(&self, id: u32) -> Option<Aabb> { self.bounds.get(&id).copied() }\n"
                "}\n"
            ),
        },
    ))

    # 10 (test): Interval union & point coverage count
    tasks.append(_rs_task(
        "eval_intervals", "test",
        "Fix `src/intervals.rs` so `merge_intervals` sorts and merges overlapping/touching half-open `[start, end)` intervals and `total_covered` returns their exact combined length.",
        files={
            "src/intervals.rs": (
                "pub fn merge_intervals(mut ivs: Vec<(i64, i64)>) -> Vec<(i64, i64)> {\n"
                "    if ivs.is_empty() { return vec![]; }\n"
                "    ivs.sort();\n"
                "    let mut out = vec![ivs[0]];\n"
                "    for (s, e) in ivs.into_iter().skip(1) {\n"
                "        let last = out.last_mut().unwrap();\n"
                "        // BUG: overwrites last.1 instead of taking max, and misses touching s == last.1\n"
                "        if s < last.1 { last.1 = e; } else { out.push((s, e)); }\n"
                "    }\n"
                "    out\n"
                "}\n"
                "pub fn total_covered(ivs: Vec<(i64, i64)>) -> i64 {\n"
                "    merge_intervals(ivs).into_iter().map(|(s, e)| (e - s).max(0)).sum()\n"
                "}\n"
            ),
            "src/lib.rs": (
                "pub mod intervals;\n"
                "#[cfg(test)]\nmod tests {\n"
                "    use super::intervals::{merge_intervals, total_covered};\n"
                "    #[test]\n    fn test_nested_and_touching() {\n"
                "        assert_eq!(merge_intervals(vec![(1, 10), (2, 5), (10, 12)]), vec![(1, 12)]);\n"
                "        assert_eq!(total_covered(vec![(1, 10), (2, 5), (15, 20)]), 14);\n"
                "    }\n"
                "}\n"
            ),
        },
        hidden_test_files={
            "src/lib.rs": (
                "pub mod intervals;\n"
                "#[cfg(test)]\nmod tests {\n"
                "    use super::intervals::{merge_intervals, total_covered};\n"
                "    #[test]\n    fn test_nested_and_touching() {\n"
                "        assert_eq!(merge_intervals(vec![]), vec![]);\n"
                "        assert_eq!(total_covered(vec![(5, 8), (1, 5), (2, 3)]), 7);\n"
                "    }\n"
                "}\n"
            ),
        },
        reference_edits={
            "src/intervals.rs": (
                "pub fn merge_intervals(mut ivs: Vec<(i64, i64)>) -> Vec<(i64, i64)> {\n"
                "    if ivs.is_empty() { return vec![]; }\n"
                "    ivs.sort();\n"
                "    let mut out = vec![ivs[0]];\n"
                "    for (s, e) in ivs.into_iter().skip(1) {\n"
                "        let last = out.last_mut().unwrap();\n"
                "        if s <= last.1 { last.1 = last.1.max(e); } else { out.push((s, e)); }\n"
                "    }\n"
                "    out\n"
                "}\n"
                "pub fn total_covered(ivs: Vec<(i64, i64)>) -> i64 {\n"
                "    merge_intervals(ivs).into_iter().map(|(s, e)| (e - s).max(0)).sum()\n"
                "}\n"
            ),
        },
    ))

    # 11 (test): Deterministic lockstep FNV-1a state hash in Rust
    tasks.append(_rs_task(
        "eval_state_hash", "test",
        "Fix `src/checksum.rs` so `state_hash(entries)` hashes `(id, x, y)` pairs deterministically regardless of input slice order and mixes all three fields.",
        files={
            "src/checksum.rs": (
                "pub fn state_hash(entries: &[(u32, i32, i32)]) -> u64 {\n"
                "    // BUG: depends on slice order and ignores y\n"
                "    let mut h: u64 = 0xcbf29ce484222325;\n"
                "    for &(id, x, _y) in entries {\n"
                "        for b in id.to_le_bytes().into_iter().chain(x.to_le_bytes()) {\n"
                "            h ^= b as u64;\n"
                "            h = h.wrapping_mul(0x100000001b3);\n"
                "        }\n"
                "    }\n"
                "    h\n"
                "}\n"
            ),
            "src/lib.rs": (
                "pub mod checksum;\n"
                "#[cfg(test)]\nmod tests {\n"
                "    use super::checksum::state_hash;\n"
                "    #[test]\n    fn test_order_independent_and_sensitive() {\n"
                "        let a = state_hash(&[(2, 5, 9), (1, -3, 4)]);\n"
                "        let b = state_hash(&[(1, -3, 4), (2, 5, 9)]);\n"
                "        let c = state_hash(&[(1, -3, 4), (2, 5, 8)]);\n"
                "        assert_eq!(a, b);\n"
                "        assert_ne!(a, c);\n"
                "    }\n"
                "}\n"
            ),
        },
        hidden_test_files={
            "src/lib.rs": (
                "pub mod checksum;\n"
                "#[cfg(test)]\nmod tests {\n"
                "    use super::checksum::state_hash;\n"
                "    #[test]\n    fn test_order_independent_and_sensitive() {\n"
                "        let a = state_hash(&[(3, 0, 1), (1, 2, 3), (2, 4, 5)]);\n"
                "        let b = state_hash(&[(2, 4, 5), (3, 0, 1), (1, 2, 3)]);\n"
                "        let c = state_hash(&[(2, 4, 5), (3, 0, 2), (1, 2, 3)]);\n"
                "        assert_eq!(a, b);\n"
                "        assert_ne!(a, c);\n"
                "    }\n"
                "}\n"
            ),
        },
        reference_edits={
            "src/checksum.rs": (
                "pub fn state_hash(entries: &[(u32, i32, i32)]) -> u64 {\n"
                "    let mut sorted = entries.to_vec();\n"
                "    sorted.sort_unstable();\n"
                "    let mut h: u64 = 0xcbf29ce484222325;\n"
                "    for (id, x, y) in sorted {\n"
                "        for b in id.to_le_bytes().into_iter().chain(x.to_le_bytes()).chain(y.to_le_bytes()) {\n"
                "            h ^= b as u64;\n"
                "            h = h.wrapping_mul(0x100000001b3);\n"
                "        }\n"
                "    }\n"
                "    h\n"
                "}\n"
            ),
        },
    ))

    # 12 (test): Shortest path BFS on grid with obstacles
    tasks.append(_rs_task(
        "eval_grid_bfs", "test",
        "Fix `src/path.rs` so `shortest_steps(grid, start, goal)` computes the 4-directional shortest path avoiding `'#'` walls, returning `None` if unreachable or blocked.",
        files={
            "src/path.rs": (
                "use std::collections::VecDeque;\n\n"
                "pub fn shortest_steps(grid: &[&str], start: (usize, usize), goal: (usize, usize)) -> Option<usize> {\n"
                "    let rows = grid.len();\n"
                "    if rows == 0 { return None; }\n"
                "    let cols = grid[0].len();\n"
                "    let mut q = VecDeque::new();\n"
                "    let mut vis = vec![vec![false; cols]; rows];\n"
                "    q.push_back((start.0, start.1, 0));\n"
                "    vis[start.0][start.1] = true;\n"
                "    // BUG: forgets wall check on start/neighbors and misses up/left directions\n"
                "    while let Some((r, c, d)) = q.pop_front() {\n"
                "        if (r, c) == goal { return Some(d); }\n"
                "        for (dr, dc) in [(1isize, 0isize), (0, 1)] {\n"
                "            let nr = r as isize + dr;\n"
                "            let nc = c as isize + dc;\n"
                "            if nr >= 0 && nc >= 0 && (nr as usize) < rows && (nc as usize) < cols {\n"
                "                let (ur, uc) = (nr as usize, nc as usize);\n"
                "                if !vis[ur][uc] {\n"
                "                    vis[ur][uc] = true;\n"
                "                    q.push_back((ur, uc, d + 1));\n"
                "                }\n"
                "            }\n"
                "        }\n"
                "    }\n"
                "    None\n"
                "}\n"
            ),
            "src/lib.rs": (
                "pub mod path;\n"
                "#[cfg(test)]\nmod tests {\n"
                "    use super::path::shortest_steps;\n"
                "    #[test]\n    fn test_maze_detour_and_blocked() {\n"
                "        let g = vec![\"..#.\", \".##.\", \"....\"];\n"
                "        assert_eq!(shortest_steps(&g, (0, 1), (0, 3)), Some(8));\n"
                "        let b = vec![\".#.\", \".#.\", \".#.\"];\n"
                "        assert_eq!(shortest_steps(&b, (0, 0), (2, 2)), None);\n"
                "    }\n"
                "}\n"
            ),
        },
        hidden_test_files={
            "src/lib.rs": (
                "pub mod path;\n"
                "#[cfg(test)]\nmod tests {\n"
                "    use super::path::shortest_steps;\n"
                "    #[test]\n    fn test_maze_detour_and_blocked() {\n"
                "        let g = vec![\"#..\", \"...\"];\n"
                "        assert_eq!(shortest_steps(&g, (0, 0), (0, 2)), None);\n"
                "        assert_eq!(shortest_steps(&g, (0, 2), (0, 2)), Some(0));\n"
                "    }\n"
                "}\n"
            ),
        },
        reference_edits={
            "src/path.rs": (
                "use std::collections::VecDeque;\n\n"
                "pub fn shortest_steps(grid: &[&str], start: (usize, usize), goal: (usize, usize)) -> Option<usize> {\n"
                "    let rows = grid.len();\n"
                "    if rows == 0 { return None; }\n"
                "    let cols = grid[0].len();\n"
                "    let bytes: Vec<&[u8]> = grid.iter().map(|s| s.as_bytes()).collect();\n"
                "    if bytes[start.0][start.1] == b'#' || bytes[goal.0][goal.1] == b'#' { return None; }\n"
                "    let mut q = VecDeque::new();\n"
                "    let mut vis = vec![vec![false; cols]; rows];\n"
                "    q.push_back((start.0, start.1, 0));\n"
                "    vis[start.0][start.1] = true;\n"
                "    while let Some((r, c, d)) = q.pop_front() {\n"
                "        if (r, c) == goal { return Some(d); }\n"
                "        for (dr, dc) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {\n"
                "            let nr = r as isize + dr;\n"
                "            let nc = c as isize + dc;\n"
                "            if nr >= 0 && nc >= 0 && (nr as usize) < rows && (nc as usize) < cols {\n"
                "                let (ur, uc) = (nr as usize, nc as usize);\n"
                "                if !vis[ur][uc] && bytes[ur][uc] != b'#' {\n"
                "                    vis[ur][uc] = true;\n"
                "                    q.push_back((ur, uc, d + 1));\n"
                "                }\n"
                "            }\n"
                "        }\n"
                "    }\n"
                "    None\n"
                "}\n"
            ),
        },
    ))

    return tasks


def build_v13_polyglot_tasks() -> List[PolyglotAgenticTask]:
    tasks = _build_python_tasks() + _build_js_tasks() + _build_rust_tasks()
    return tasks


def verify_all_tasks() -> Tuple[int, int]:
    tasks = build_v13_polyglot_tasks()
    ok = 0
    for t in tasks:
        root = Path(tempfile.mkdtemp(prefix=f"v13_chk_{t.task_id}_"))
        try:
            for rel, txt in t.files.items():
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(txt, encoding="utf-8")
            p0 = subprocess.run(t.test_command, shell=True, cwd=str(root), capture_output=True, text=True, timeout=20)
            if p0.returncode == 0:
                raise RuntimeError(f"[{t.task_id}] starter code unexpectedly PASSED!\n{p0.stdout}\n{p0.stderr}")
            for rel, txt in t.reference_edits.items():
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(txt, encoding="utf-8")
            for rel, txt in t.hidden_test_files.items():
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(txt, encoding="utf-8")
            p1 = subprocess.run(t.test_command, shell=True, cwd=str(root), capture_output=True, text=True, timeout=20)
            if p1.returncode != 0:
                raise RuntimeError(f"[{t.task_id}] reference fix FAILED!\n{p1.stdout}\n{p1.stderr}")
            ok += 1
        finally:
            shutil.rmtree(root, ignore_errors=True)
    return ok, len(tasks)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    tasks = build_v13_polyglot_tasks()
    by_lang = {}
    for t in tasks:
        by_lang[(t.language, t.split)] = by_lang.get((t.language, t.split), 0) + 1
    print(f"Built {len(tasks)} polyglot tasks:", by_lang)
    if args.verify:
        ok, total = verify_all_tasks()
        print(f"VERIFIED {ok}/{total} polyglot tasks (100% fail-before / pass-after across Python + JS + Rust!)")
