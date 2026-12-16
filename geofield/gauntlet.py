"""4-Regime General Reasoning Gauntlet for GeoFieldLM.

Evaluates ONE unified, general-purpose architecture (`GeoFieldLM`, raw tokens in,
raw logits out, NO task-specific chunking or symbolic state) against:
  - Surgical ablation: `GeoFieldLM(n_householder=0)` (exact DeltaNet, no O(d) transport)
  - Parameter-matched `StandardTransformer` (RoPE + RMSNorm + causal MHA)
  - Parameter-matched `GRUBaseline`

Regimes:
  1. s4:      24-state non-abelian group S_4 (train L=10 -> OOD L=25, L=40)
  2. a5:      60-state non-solvable simple group A_5 (train L=10 -> OOD L=25, L=40)
  3. stories: Raw token-by-token TRADE+PAINT + CHAT distractor stories
              (NO manual 3-token clause chunking! Train E4+D4 -> OOD E8/E12/E24 & D32/D128)
  4. cot:     3-hop autoregressive Chain-of-Thought associative recall on unseen
              8-element permutations (evaluated by full 3-step autoregressive rollout!)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import time
import numpy as np

from geofield import GeoFieldConfig, GeoFieldLM, count_params, train_geofield
from geofield.model import AdamW
from torus_ssm.groups import build_group_table, make_group_data
from torus_ssm.model import GRUBaseline
from torus_ssm.parallel_o3 import make_distractor_stories
from torus_ssm.so3_a5 import build_a5_table
from torus_transformer.model import StandardTransformer

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "geofield"


# --- Generic trainer for Transformer / GRU baselines using the exact same AdamW + cosine schedule ---

def train_baseline(
    model,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    all_positions: bool = True,
    loss_slice: slice | None = None,
    steps: int = 3000,
    batch_size: int = 64,
    lr: float = 0.008,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    seed: int = 0,
    eval_every: int = 300,
):
    params = model.init_params(seed=seed)
    opt = AdamW(params, weight_decay=weight_decay, grad_clip=grad_clip)
    rng = np.random.default_rng(seed + 10000)

    def eval_acc(p, x, y):
        preds = []
        for i in range(0, len(x), 256):
            lg, _ = model.forward(p, x[i : i + 256], all_positions=all_positions)
            if all_positions and loss_slice is not None:
                lg = lg[:, loss_slice, :]
            preds.append(lg.argmax(axis=-1))
        preds = np.concatenate(preds, axis=0)
        return float(np.mean(preds == y))

    best_val = -1.0
    best_params = {k: v.copy() for k, v in params.items()}
    best_step = 0

    for step in range(steps):
        idx = rng.integers(len(x_tr), size=batch_size)
        lg, back = model.forward(params, x_tr[idx], all_positions=all_positions)
        if all_positions:
            if loss_slice is not None:
                sub = lg[:, loss_slice, :].astype(np.float64)
                sh = sub - sub.max(axis=-1, keepdims=True)
                ex = np.exp(sh)
                pr = ex / ex.sum(axis=-1, keepdims=True)
                B, S, _ = pr.shape
                pr[np.arange(B)[:, None], np.arange(S)[None, :], y_tr[idx]] -= 1.0
                dlg = np.zeros_like(lg, dtype=np.float64)
                dlg[:, loss_slice, :] = pr / (B * S)
            else:
                sh = lg.astype(np.float64)
                sh -= sh.max(axis=-1, keepdims=True)
                ex = np.exp(sh)
                pr = ex / ex.sum(axis=-1, keepdims=True)
                B, T, _ = pr.shape
                pr[np.arange(B)[:, None], np.arange(T)[None, :], y_tr[idx]] -= 1.0
                dlg = pr / (B * T)
        else:
            sh = lg.astype(np.float64)
            sh -= sh.max(axis=-1, keepdims=True)
            ex = np.exp(sh)
            pr = ex / ex.sum(axis=-1, keepdims=True)
            B = len(idx)
            pr[np.arange(B), y_tr[idx]] -= 1.0
            dlg = pr / B

        grads = back(dlg.astype(lg.dtype, copy=False))
        warm = min(1.0, (step + 1) / max(1.0, 0.05 * steps))
        cos_d = 0.04 + 0.96 * (math.cos(0.5 * math.pi * step / steps) ** 2)
        opt.update(params, grads, lr * warm * cos_d)

        if (step + 1) % eval_every == 0 or (step + 1) == steps:
            va = eval_acc(params, x_va, y_va)
            if va > best_val:
                best_val = va
                best_params = {k: v.copy() for k, v in params.items()}
                best_step = step + 1

    return best_params, {
        "best_val": best_val,
        "best_step": best_step,
        "params": count_params(best_params),
    }


def eval_group(model, params, x, y, batch_size=256):
    preds = []
    for i in range(0, len(x), batch_size):
        lg, _ = model.forward(params, x[i : i + batch_size], all_positions=True)
        preds.append(lg.argmax(axis=-1))
    preds = np.concatenate(preds, axis=0)
    return {
        "all_pos": float(np.mean(preds == y)),
        "final": float(np.mean(preds[:, -1] == y[:, -1])),
        "exact": float(np.mean(np.all(preds == y, axis=1))),
    }


def eval_stories_raw(model, params, x, y, hard_mask, batch_size=256):
    preds = []
    for i in range(0, len(x), batch_size):
        lg, _ = model.forward(params, x[i : i + batch_size], all_positions=True)
        preds.append(lg[:, -4:, :].argmax(axis=-1))
    preds = np.concatenate(preds, axis=0)
    correct = preds == y
    return {
        "per_query": float(np.mean(correct)),
        "exact_story": float(np.mean(np.all(correct, axis=1))),
        "hard_query": float(np.mean(correct[hard_mask])) if np.any(hard_mask) else 0.0,
    }


# --- Regime 4 dataset: Autoregressive 3-hop CoT associative recall ---

def make_cot_recall_dataset(
    n_train_perms: int = 12000,
    n_val_perms: int = 1500,
    n_test_perms: int = 2000,
    n_keys: int = 8,
    seed: int = 2026,
):
    """Disjoint permutations of {0..7}.
    Sequence (len 20): [k0, v0, ..., k7, v7, SEP(=8), s, h1, h2]
    Targets at last 3 positions (slice(-3, None)): [h1, h2, h3] = [pi(s), pi^2(s), pi^3(s)].
    """
    rng = np.random.default_rng(seed)
    total = n_train_perms + n_val_perms + n_test_perms
    seen = set()
    perms = []
    while len(perms) < total:
        p = tuple(rng.permutation(n_keys).tolist())
        if p not in seen:
            seen.add(p)
            perms.append(p)
    perms = np.array(perms, dtype=np.int64)

    def build(perm_arr: np.ndarray, samples_per_perm: int):
        n = len(perm_arr) * samples_per_perm
        x = np.empty((n, 2 * n_keys + 4), dtype=np.int64)
        y = np.empty((n, 3), dtype=np.int64)
        idx = 0
        for p in perm_arr:
            for _ in range(samples_per_perm):
                order = rng.permutation(n_keys)
                for pos, k in enumerate(order):
                    x[idx, 2 * pos] = k
                    x[idx, 2 * pos + 1] = p[k]
                s = int(rng.integers(n_keys))
                h1 = int(p[s])
                h2 = int(p[h1])
                h3 = int(p[h2])
                x[idx, 2 * n_keys] = n_keys  # SEP = 8
                x[idx, 2 * n_keys + 1] = s
                x[idx, 2 * n_keys + 2] = h1
                x[idx, 2 * n_keys + 3] = h2
                y[idx, 0] = h1
                y[idx, 1] = h2
                y[idx, 2] = h3
                idx += 1
        return x, y

    return (
        build(perms[:n_train_perms], 2),
        build(perms[n_train_perms : n_train_perms + n_val_perms], 1),
        build(perms[n_train_perms + n_val_perms :], 1),
    )


def eval_cot_rollout(model, params, x, y, batch_size=256):
    """Evaluate BOTH teacher-forced and TRUE 3-step autoregressive greedy rollout!"""
    # Prefix is [k0, v0, ..., k7, v7, SEP, s] (length 18)
    n = len(x)
    p1 = np.empty(n, dtype=np.int64)
    p2 = np.empty(n, dtype=np.int64)
    p3 = np.empty(n, dtype=np.int64)

    for i in range(0, n, batch_size):
        xb = x[i : i + batch_size]
        # Step 1: feed prefix up to s (len 18) -> predict h1
        lg1, _ = model.forward(params, xb[:, :18], all_positions=True)
        g1 = lg1[:, -1, :].argmax(axis=-1)
        # Step 2: append predicted g1 -> predict h2
        x2 = np.concatenate([xb[:, :18], g1[:, None]], axis=1)
        lg2, _ = model.forward(params, x2, all_positions=True)
        g2 = lg2[:, -1, :].argmax(axis=-1)
        # Step 3: append predicted g2 -> predict h3
        x3 = np.concatenate([x2, g2[:, None]], axis=1)
        lg3, _ = model.forward(params, x3, all_positions=True)
        g3 = lg3[:, -1, :].argmax(axis=-1)

        sl = slice(i, i + len(xb))
        p1[sl], p2[sl], p3[sl] = g1, g2, g3

    c1 = p1 == y[:, 0]
    c2 = p2 == y[:, 1]
    c3 = p3 == y[:, 2]
    return {
        "hop1": float(np.mean(c1)),
        "hop2_ar": float(np.mean(c2)),
        "hop3_ar": float(np.mean(c3)),
        "exact_3hop": float(np.mean(c1 & c2 & c3)),
    }


def _build_model(kind: str, kw: dict, seed: int):
    if kind == "geofield":
        return GeoFieldLM(GeoFieldConfig(**kw))
    elif kind == "tf":
        return StandardTransformer(seed=seed, **kw)
    elif kind == "gru":
        return GRUBaseline(seed=seed, **kw)
    raise ValueError(kind)


# --- Worker runners ---

def _run_group_job(job):
    regime, name, kind, kw, lr, steps, seed = job
    mult = build_group_table("S4") if regime == "s4" else build_a5_table()
    n_tr = 16000 if regime == "s4" else 24000
    x_tr, y_tr = make_group_data(mult, n_tr, 10, seed=1000)
    x_va, y_va = make_group_data(mult, 1200, 10, seed=2000)
    x_te10, y_te10 = make_group_data(mult, 1500, 10, seed=3000)
    x_te25, y_te25 = make_group_data(mult, 1000, 25, seed=4000)
    x_te40, y_te40 = make_group_data(mult, 800, 40, seed=5000)

    model = _build_model(kind, kw, seed)
    trainer = train_geofield if kind == "geofield" else train_baseline
    bp, info = trainer(
        model, x_tr, y_tr, x_va, y_va,
        all_positions=True, steps=steps, batch_size=64, lr=lr,
        weight_decay=0.01, seed=seed, eval_every=300,
    )
    return {
        "regime": regime,
        "name": name,
        "seed": seed,
        "params": info["params"],
        "best_step": info["best_step"],
        "L10": eval_group(model, bp, x_te10, y_te10),
        "L25": eval_group(model, bp, x_te25, y_te25),
        "L40": eval_group(model, bp, x_te40, y_te40),
    }


def _run_stories_job(job):
    name, kind, kw, lr, steps, seed = job
    x_tr, y_tr, _ = make_distractor_stories(16000, n_events=4, n_distractors=4, seed=101)
    x_va, y_va, _ = make_distractor_stories(1000, n_events=4, n_distractors=4, seed=202)
    te_sets = {
        "E4_D4": make_distractor_stories(1200, n_events=4, n_distractors=4, seed=303),
        "E8_D4": make_distractor_stories(1000, n_events=8, n_distractors=4, seed=404),
        "E12_D4": make_distractor_stories(800, n_events=12, n_distractors=4, seed=505),
        "E24_D4": make_distractor_stories(500, n_events=24, n_distractors=4, seed=606),
        "E4_D32": make_distractor_stories(500, n_events=4, n_distractors=32, seed=707),
        "E4_D128": make_distractor_stories(250, n_events=4, n_distractors=128, seed=808),
    }
    model = _build_model(kind, kw, seed)
    trainer = train_geofield if kind == "geofield" else train_baseline
    bp, info = trainer(
        model, x_tr, y_tr, x_va, y_va,
        all_positions=True, loss_slice=slice(-4, None),
        steps=steps, batch_size=64, lr=lr, weight_decay=0.01, seed=seed, eval_every=350,
    )
    res = {
        "regime": "stories",
        "name": name,
        "seed": seed,
        "params": info["params"],
        "best_step": info["best_step"],
    }
    for k, (xe, ye, he) in te_sets.items():
        res[k] = eval_stories_raw(model, bp, xe, ye, he)
    return res


def _run_cot_job(job):
    name, kind, kw, lr, steps, seed = job
    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = make_cot_recall_dataset()
    model = _build_model(kind, kw, seed)
    trainer = train_geofield if kind == "geofield" else train_baseline
    bp, info = trainer(
        model, x_tr, y_tr, x_va, y_va,
        all_positions=True, loss_slice=slice(-3, None),
        steps=steps, batch_size=64, lr=lr, weight_decay=0.01, seed=seed, eval_every=350,
    )
    return {
        "regime": "cot",
        "name": name,
        "seed": seed,
        "params": info["params"],
        "best_step": info["best_step"],
        "rollout": eval_cot_rollout(model, bp, x_te, y_te),
    }


def _summarize(rows, metric_fn, cols):
    by_name: dict[str, list[dict]] = {}
    for r in rows:
        by_name.setdefault(r["name"], []).append(r)
    header = f"{'Model':24s} {'Params':>7s} | " + " | ".join(f"{c:>14s}" for c in cols)
    print(header)
    print("-" * len(header))
    for name, rs in by_name.items():
        p = rs[0]["params"]
        vals = []
        for c in cols:
            arr = [metric_fn(r, c) * 100.0 for r in rs]
            vals.append(f"{np.mean(arr):5.1f}±{np.std(arr):4.1f}%")
        print(f"{name:24s} {p:7d} | " + " | ".join(f"{v:>14s}" for v in vals))


def run_s4(seeds=(101, 102, 103), steps=3000, workers=6):
    print("\n=== REGIME 1: 24-state Non-Abelian Group S4 (train L=10 -> OOD L=25, L=40) ===")
    cfgs = [
        ("geofield_R2_1L", "geofield", dict(vocab_size=24, d_model=24, n_layers=1, n_heads=4, d_key=4, d_val=4, n_householder=2, conv_kernel=4, d_ff=32, rot_init=1.0, alpha_init=-4.0), 0.015),
        ("geofield_R2_2L", "geofield", dict(vocab_size=24, d_model=24, n_layers=2, n_heads=4, d_key=4, d_val=4, n_householder=2, conv_kernel=4, d_ff=32), 0.012),
        ("deltanet_R0_2L", "geofield", dict(vocab_size=24, d_model=24, n_layers=2, n_heads=4, d_key=4, d_val=6, n_householder=0, conv_kernel=4, d_ff=36), 0.012),
        ("transformer_rope", "tf", dict(vocab_size=24, d_model=24, d_ff=48, n_heads=4, n_layers=2, n_classes=24), 0.008),
        ("gru_matched", "gru", dict(vocab_size=24, n_hid=48, n_classes=24), 0.010),
    ]
    jobs = [("s4", n, k, kw, lr, steps, s) for n, k, kw, lr in cfgs for s in seeds]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_run_group_job, jobs))
    _summarize(rows, lambda r, c: r[c]["all_pos"], ["L10", "L25", "L40"])
    print(f"Elapsed: {time.time() - t0:.1f}s")
    return rows


def run_a5(seeds=(201, 202, 203), steps=4000, workers=6):
    print("\n=== REGIME 2: 60-state Non-Solvable Simple Group A5 (train L=10 -> OOD L=25, L=40) ===")
    cfgs = [
        ("geofield_R2_1L", "geofield", dict(vocab_size=60, d_model=32, n_layers=1, n_heads=4, d_key=4, d_val=4, n_householder=2, conv_kernel=4, d_ff=48), 0.015),
        ("geofield_R2_2L", "geofield", dict(vocab_size=60, d_model=32, n_layers=2, n_heads=4, d_key=4, d_val=4, n_householder=2, conv_kernel=4, d_ff=48), 0.012),
        ("deltanet_R0_2L", "geofield", dict(vocab_size=60, d_model=32, n_layers=2, n_heads=4, d_key=4, d_val=6, n_householder=0, conv_kernel=4, d_ff=56), 0.012),
        ("transformer_rope", "tf", dict(vocab_size=60, d_model=32, d_ff=64, n_heads=4, n_layers=2, n_classes=60), 0.008),
        ("gru_matched", "gru", dict(vocab_size=60, n_hid=56, n_classes=60), 0.010),
    ]
    jobs = [("a5", n, k, kw, lr, steps, s) for n, k, kw, lr in cfgs for s in seeds]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_run_group_job, jobs))
    _summarize(rows, lambda r, c: r[c]["all_pos"], ["L10", "L25", "L40"])
    print(f"Elapsed: {time.time() - t0:.1f}s")
    return rows


def run_stories(seeds=(301, 302, 303), steps=4000, workers=6):
    print("\n=== REGIME 3: Raw Token-by-Token TRADE+PAINT + CHAT Distractors (NO chunking!) ===")
    cfgs = [
        ("geofield_R2_2L", "geofield", dict(vocab_size=16, n_classes=4, d_model=24, n_layers=2, n_heads=4, d_key=4, d_val=4, n_householder=2, conv_kernel=4, d_ff=32), 0.010),
        ("deltanet_R0_2L", "geofield", dict(vocab_size=16, n_classes=4, d_model=24, n_layers=2, n_heads=4, d_key=4, d_val=6, n_householder=0, conv_kernel=4, d_ff=36), 0.010),
        ("transformer_rope", "tf", dict(vocab_size=16, n_classes=4, d_model=24, d_ff=48, n_heads=4, n_layers=2), 0.008),
        ("gru_matched", "gru", dict(vocab_size=16, n_classes=4, n_hid=50), 0.010),
    ]
    jobs = [(n, k, kw, lr, steps, s) for n, k, kw, lr in cfgs for s in seeds]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_run_stories_job, jobs))
    _summarize(rows, lambda r, c: r[c]["per_query"], ["E4_D4", "E8_D4", "E12_D4", "E24_D4", "E4_D32", "E4_D128"])
    print(f"Elapsed: {time.time() - t0:.1f}s")
    return rows


def run_cot(seeds=(401, 402, 403), steps=4000, workers=6):
    print("\n=== REGIME 4: 3-Hop Autoregressive CoT Associative Recall (unseen permutations) ===")
    cfgs = [
        ("geofield_R2_2L", "geofield", dict(vocab_size=9, n_classes=8, d_model=24, n_layers=2, n_heads=4, d_key=4, d_val=4, n_householder=2, conv_kernel=4, d_ff=32), 0.010),
        ("deltanet_R0_2L", "geofield", dict(vocab_size=9, n_classes=8, d_model=24, n_layers=2, n_heads=4, d_key=4, d_val=6, n_householder=0, conv_kernel=4, d_ff=36), 0.010),
        ("transformer_rope", "tf", dict(vocab_size=9, n_classes=8, d_model=24, d_ff=48, n_heads=4, n_layers=2), 0.008),
        ("gru_matched", "gru", dict(vocab_size=9, n_classes=8, n_hid=50), 0.010),
    ]
    jobs = [(n, k, kw, lr, steps, s) for n, k, kw, lr in cfgs for s in seeds]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_run_cot_job, jobs))
    _summarize(rows, lambda r, c: r["rollout"][c], ["hop1", "hop2_ar", "hop3_ar", "exact_3hop"])
    print(f"Elapsed: {time.time() - t0:.1f}s")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", choices=["s4", "a5", "stories", "cot", "all"], default="all")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    all_res = {}
    if args.regime in ("s4", "all"):
        all_res["s4"] = run_s4(workers=args.workers)
        (OUT / "gauntlet_s4.json").write_text(json.dumps(all_res["s4"], indent=2))
    if args.regime in ("a5", "all"):
        all_res["a5"] = run_a5(workers=args.workers)
        (OUT / "gauntlet_a5.json").write_text(json.dumps(all_res["a5"], indent=2))
    if args.regime in ("stories", "all"):
        all_res["stories"] = run_stories(workers=args.workers)
        (OUT / "gauntlet_stories.json").write_text(json.dumps(all_res["stories"], indent=2))
    if args.regime in ("cot", "all"):
        all_res["cot"] = run_cot(workers=args.workers)
        (OUT / "gauntlet_cot.json").write_text(json.dumps(all_res["cot"], indent=2))

    if args.regime == "all":
        (OUT / "gauntlet.json").write_text(json.dumps(all_res, indent=2))


if __name__ == "__main__":
    main()
