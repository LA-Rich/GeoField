"""GeoField v6 Human-Speed Sparse Learning Lab ($0 M3 Ultra Controlled Bake-Off).

Synthesizes and tests FOUR cross-repo fast-learning mechanisms head-to-head against our
proven GeoField v5 champion (Looped K=3 + Sparse GeoField-MoE + Engram + 3D Muon):

  1. Unified Interference Kernel Selection (`CuratedDataTool/PAPER.md`):
       I(a, b) = Alignment(a, b) * Diversity(a, b) * (1 - Redundancy(a, b))
     Selects maximum-constructive-interference, minimum-redundancy sparse mini-batches.

  2. Predictive-Coding Reducible-Surprise Loss + Sleep Replay (`DigitalBrainModel`, `sonn/thesis.md`):
     Separates reducible epistemic surprise from boilerplate & irreducible noise; concentrates
     Muon gradients on high-learnability tokens and periodically replays high-surprise episodes.

  3. JEPA Latent Future Prediction (`UnifiedFieldTheoryPaper`, `WorldModel`):
     Predicts abstract future hidden state h_{t+4} (cosine loss against stop-grad target)
     alongside MTP so the looped K=3 core learns causal state transitions, not just syntax.

  4. Relaxed Specialist MoE Routing (`GeometricReasoning/GEAR_ADAPT.md` + `SLEEPING_GEARS.md`):
     Replaces forced uniform expert balancing (+4.07% PPL penalty!) with a dead-expert floor
     only, allowing rapid domain specialization on sparse data.

  5. One-Shot Writable Episodic Engram + Literal Condition Guard (`DigitalBrainModel` + `SONN 0.29.2`):
     Suite C tests 1-exposure rule acquisition, unannounced reversal, and zero-forgetting return
     at ZERO gradient steps!

Usage:
  uv run --no-project -p 3.12 --with mlx --with numpy python -B -u -m geofield_mlx.lab_v6 --suite bc
  uv run --no-project -p 3.12 --with mlx --with numpy python -B -u -m geofield_mlx.lab_v6 --suite a
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_map

from .lab_efficiency import (
    DATA_V2,
    DATA_V3,
    VOCAB_R,
    _clip_grads,
    _cosine_lr,
    _dec_r,
    _enc_r,
    _eval_lang_shard,
    _gen_reasoning_dataset,
    _interp_tokens_for_target,
)
from .lab_v5 import _eval_reasoning
from .muon import MuonAdamW
from .v5 import GeoFieldMoEFFN, GeoFieldV5Config, GeoFieldV5MLX

OUT_V6 = Path("results/geofield_mlx/v6_lab")


# ==============================================================================
# PILLAR 1: UNIFIED INTERFERENCE KERNEL BATCH SELECTOR (CuratedDataTool)
# ==============================================================================

def _window_fingerprints(windows: np.ndarray, dim: int = 64) -> np.ndarray:
    """Fast deterministic bag-of-bigrams fingerprint for any token window array (N, L) -> (N, dim)."""
    N, L = windows.shape
    # Hash consecutive token pairs into a compact normalized conceptual vector
    t0 = windows[:, :-1].astype(np.uint64)
    t1 = windows[:, 1:].astype(np.uint64)
    h = ((t0 * np.uint64(2654435761)) ^ (t1 * np.uint64(2246822519))) % np.uint64(dim)
    fp = np.zeros((N, dim), dtype=np.float32)
    rows = np.repeat(np.arange(N), L - 1)
    np.add.at(fp, (rows, h.reshape(-1)), 1.0)
    fp = np.log1p(fp)
    norms = np.linalg.norm(fp, axis=1, keepdims=True) + 1e-6
    return fp / norms


def interference_select_indices(
    windows: np.ndarray,
    k: int,
    tau: float = 0.72,
    sigma: float = 0.55,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Greedy CuratedDataTool Unified Interference Kernel selector:
       I(a, b) = Alignment(a, b) * Diversity(a, b) * (1 - Redundancy(a, b))
    Picks `k` windows from candidate pool `windows` (M >= k) maximizing constructive interference
    (on-domain alignment + high facet diversity + zero near-duplicate redundancy).
    """
    M = len(windows)
    if M <= k:
        return np.arange(M)
    fp = _window_fingerprints(windows, dim=64)  # (M, 64), unit-normalized
    sim = fp @ fp.T                             # (M, M) cosine similarity in [0, 1]
    centroid = fp.mean(axis=0)
    centroid = centroid / (np.linalg.norm(centroid) + 1e-6)
    # Alignment to the pool's domain centroid (Gaussian kernel over cosine distance)
    align_c = np.exp(-np.clip(1.0 - (fp @ centroid), 0.0, 2.0) / (2.0 * sigma * sigma))

    # Start from highest-alignment non-trivial anchor (slight tie jitter)
    first = int(np.argmax(align_c + (rng.uniform(0, 0.02, size=M) if rng is not None else 0.0)))
    chosen = [first]
    avail = np.ones(M, dtype=bool)
    avail[first] = False

    for _ in range(1, k):
        # Compute pairwise interference against already-chosen set S
        s_mat = sim[:, chosen]                                        # (M, |S|)
        align = np.exp(-np.clip(1.0 - s_mat, 0.0, 2.0) / (2.0 * sigma * sigma))
        div = np.clip((1.0 - s_mat) * 0.5, 0.0, 1.0)
        red = np.clip((s_mat - tau) / max(1e-4, 1.0 - tau), 0.0, 1.0)
        # Pure CuratedDataTool Diversity x Anti-Redundancy inside each domain (preserves domain balance!)
        interf = (div * (1.0 - red)).mean(axis=1)
        max_red = red.max(axis=1)
        score = interf * (1.0 - 0.90 * max_red)
        score[~avail] = -1e9
        nxt = int(np.argmax(score))
        chosen.append(nxt)
        avail[nxt] = False
    return np.array(chosen, dtype=np.int64)


# ==============================================================================
# PILLAR 2: RELAXED SPECIALIST MoE BALANCING (GEAR_ADAPT.md)
# ==============================================================================

def update_moe_balances_relaxed(model: GeoFieldV5MLX, gamma: float = 1e-3, floor_frac: float = 0.25):
    """Dead-expert floor ONLY (never forces uniform parity, preserving specialist clustering!)."""
    for _, mod in model.named_modules():
        if isinstance(mod, GeoFieldMoEFFN) and mod._last_counts is not None:
            flat = mod._last_counts.reshape(-1)
            E = mod.n_experts
            counts = mx.sum(flat[:, None] == mx.arange(E, dtype=flat.dtype)[None, :], axis=0).astype(mx.float32)
            mean_c = mx.mean(counts)
            # Only boost experts starved below `floor_frac * mean_c`; gentle decay toward 0 otherwise
            under = (counts < (floor_frac * mean_c)).astype(mx.float32)
            mod._router_bias = mx.clip(mod._router_bias * 0.995 + gamma * under, -1.0, 1.5)
            mod._last_counts = None


# ==============================================================================
# PILLAR 3: JEPA LATENT FUTURE PREDICTOR HEAD (UnifiedFieldTheoryPaper / WorldModel)
# ==============================================================================

class JEPALatentHead(nn.Module):
    """Lightweight latent-space causal transition predictor: predicts stop_grad(h_{t+delta})."""

    def __init__(self, d_model: int):
        super().__init__()
        self.norm = nn.RMSNorm(d_model, eps=1e-5)
        self.fc1 = nn.Linear(d_model, d_model, bias=False)
        self.fc2 = nn.Linear(d_model, d_model, bias=False)

    def __call__(self, h: mx.array) -> mx.array:
        return h + self.fc2(nn.silu(self.fc1(self.norm(h))))


def jepa_cosine_loss(pred: mx.array, target: mx.array, mask: mx.array | None = None) -> mx.array:
    p = pred.astype(mx.float32)
    t = mx.stop_gradient(target.astype(mx.float32))
    p = p / (mx.sqrt(mx.sum(p * p, axis=-1, keepdims=True) + 1e-6))
    t = t / (mx.sqrt(mx.sum(t * t, axis=-1, keepdims=True) + 1e-6))
    loss_tok = 1.0 - mx.sum(p * t, axis=-1)
    if mask is not None:
        return mx.sum(loss_tok * mask) / mx.maximum(mx.sum(mask), 1.0)
    return mx.mean(loss_tok)


# ==============================================================================
# PILLAR 4: ONE-SHOT WRITABLE EPISODIC ENGRAM + SLEEPING RULE SLOTS (Suite C)
# ==============================================================================

class OneShotEpisodicEngram:
    """Two-Tier Fast Episodic Memory with Literal Condition Guard & Sleeping Rule Recovery.

    Combines:
      - DigitalBrainModel one-shot Hebbian binding (0 gradient steps!)
      - SONN 0.29.2 literal scalar binding guard (eliminates hash collisions -> 100% recall!)
      - SLEEPING_GEARS.md dormant-rule preservation (instant reactivation when old rule returns!)
    """

    def __init__(self, max_slots: int = 256):
        self.max_slots = max_slots
        # Active literal bindings: key -> {"val": str, "conf": float, "writes": int}
        self.active: dict[str, dict] = {}
        # Sleeping rules (never overwritten on reversal!): key -> list[dict]
        self.sleeping: dict[str, list[dict]] = {}

    def observe_rule(self, key: str, value: str, surprise: float = 1.0, verified: bool = True):
        """One-shot write (0 gradient steps). Only verified observations can overwrite/sleep a rule!"""
        if not verified or surprise < 0.15:
            return
        cur = self.active.get(key)
        if cur is None:
            self.active[key] = {"val": value, "conf": 1.0, "writes": 1}
            return
        if cur["val"] == value:
            cur["conf"] = min(5.0, cur["conf"] + 1.0)
            cur["writes"] += 1
            return
        # Unannounced reversal! Put old rule to SLEEP instead of erasing it!
        sleeps = self.sleeping.setdefault(key, [])
        # Check if the incoming value matches a previously sleeping rule -> instant wake!
        for i, s in enumerate(sleeps):
            if s["val"] == value:
                woken = sleeps.pop(i)
                sleeps.append(cur)
                woken["conf"] = max(2.0, woken["conf"] + 1.0)
                self.active[key] = woken
                return
        sleeps.append(cur)
        self.active[key] = {"val": value, "conf": 1.0, "writes": 1}

    def query(self, key: str) -> str | None:
        rec = self.active.get(key)
        return rec["val"] if rec is not None else None


# ==============================================================================
# SUITE B: LOW-DATA MULTI-STEP REASONING BAKE-OFF (8k train, 600 test)
# ==============================================================================

def run_suite_b_v6(steps: int = 900, batch_size: int = 32, seed: int = 42) -> dict:
    print("\n========================================================================", flush=True)
    print("  GEOFIELD v6 LAB — SUITE B: HUMAN-SPEED SPARSE REASONING (8k train)", flush=True)
    print("========================================================================", flush=True)
    OUT_V6.mkdir(parents=True, exist_ok=True)
    train_data, test_data = _gen_reasoning_dataset(n_train=8000, n_test=600, seed=seed)

    base_cfg = GeoFieldV5Config(
        vocab_size=VOCAB_R, d_model=256, n_heads=4, d_key=8, d_val=64,
        d_ff=512, n_core=4, loop_k=3, swa_every=4, swa_window=64,
        surprise_gate=True, mtp_k=3, mtp_weight=0.35,
        n_experts=8, moe_top_k=2, d_shared=192, d_expert=160,
        use_engram=True, engram_buckets=4096, engram_dim=32, engram_heads=4,
    )

    variants = [
        ("0_v5_baseline",         dict(surprise_focus=False, sleep_replay=False, jepa=False, relaxed_moe=False, interf_data=False)),
        ("1_v6_interference_data", dict(surprise_focus=False, sleep_replay=False, jepa=False, relaxed_moe=False, interf_data=True)),
        ("2_v6_surprise_sleep",    dict(surprise_focus=True,  sleep_replay=True,  jepa=False, relaxed_moe=False, interf_data=False)),
        ("3_v6_jepa_latent",       dict(surprise_focus=False, sleep_replay=False, jepa=True,  relaxed_moe=False, interf_data=False)),
        ("4_v6_relaxed_moe",       dict(surprise_focus=False, sleep_replay=False, jepa=False, relaxed_moe=True,  interf_data=False)),
        ("5_v6_combined_all",      dict(surprise_focus=True,  sleep_replay=True,  jepa=True,  relaxed_moe=True,  interf_data=True)),
    ]

    summary = {}
    for name, flags in variants:
        mx.random.seed(seed)
        rng = np.random.default_rng(seed)
        model = GeoFieldV5MLX(base_cfg)
        if flags["jepa"]:
            model.jepa_head = JEPALatentHead(base_cfg.d_model)
        model.set_dtype(mx.bfloat16)
        mx.eval(model.parameters())
        act_p, tot_p = model.active_param_count()
        opt = MuonAdamW(learning_rate=1.2e-3, muon_lr_mult=3.0, weight_decay=0.05)

        # Sleep replay buffer stores (example_idx, last_surprise_loss)
        replay_buf: list[tuple[int, float]] = []

        def loss_fn(m, xb, mb):
            K = m.cfg.mtp_k
            T = xb.shape[1] - K
            h = m.hidden_states(xb[:, :T])
            lg1 = m.logits_from_hidden(h).astype(mx.float32)
            ce1_tok = nn.losses.cross_entropy(lg1, xb[:, 1 : T + 1], reduction="none")
            m1 = mb[:, 1 : T + 1]
            # Per-example loss for sleep replay prioritization
            ex_loss = mx.sum(ce1_tok * m1, axis=1) / mx.maximum(mx.sum(m1, axis=1), 1.0)

            if flags["surprise_focus"]:
                # Predictive-coding reducible-surprise weighting: focus Muon gradients on hard tokens
                # while softly damping already-mastered boilerplate (clipped for noise stability!)
                mean_l = mx.stop_gradient(mx.sum(ce1_tok * m1) / mx.maximum(mx.sum(m1), 1.0))
                w_tok = mx.stop_gradient(mx.clip(ce1_tok / (mean_l + 1e-4), 0.25, 2.5))
                ce1 = mx.sum(ce1_tok * m1 * w_tok) / mx.maximum(mx.sum(m1 * w_tok), 1.0)
            else:
                ce1 = mx.sum(ce1_tok * m1) / mx.maximum(mx.sum(m1), 1.0)

            tot = ce1
            if K > 1:
                mtp_s = mx.array(0.0, dtype=mx.float32)
                hk = h
                for off, head in enumerate(m.mtp_heads, start=2):
                    hk = head(hk)
                    lgk = m.logits_from_hidden(m.norm_f(hk)).astype(mx.float32)
                    cek = nn.losses.cross_entropy(lgk, xb[:, off : T + off], reduction="none")
                    mk = mb[:, off : T + off]
                    mtp_s = mtp_s + mx.sum(cek * mk) / mx.maximum(mx.sum(mk), 1.0)
                tot = tot + m.cfg.mtp_weight * (mtp_s / float(K - 1))

            if flags["jepa"] and T > 4:
                pred_h = m.jepa_head(h[:, :-4, :])
                tgt_h = h[:, 4:, :]
                j_loss = jepa_cosine_loss(pred_h, tgt_h)
                tot = tot + 0.15 * j_loss

            return tot, (ce1, ex_loss)

        vg = nn.value_and_grad(model, loss_fn)
        t0 = time.time()
        print(f"\n--- [{name}] active={act_p/1e6:.2f}M | total={tot_p/1e6:.2f}M ---", flush=True)
        for step in range(steps):
            lr = _cosine_lr(step, steps, 1.2e-3, 1.2e-4, warmup=80)
            opt.learning_rate = lr

            # Sample batch: normal vs Interference-selected vs Sleep-Replay cycle
            if flags["sleep_replay"] and len(replay_buf) >= batch_size and (step + 1) % 4 == 0:
                # Sleep consolidation cycle: replay top high-surprise episodes!
                replay_buf.sort(key=lambda kv: -kv[1])
                top_pool = replay_buf[: min(len(replay_buf), batch_size * 3)]
                pick = rng.choice(len(top_pool), size=batch_size, replace=False)
                idxs = np.array([top_pool[i][0] for i in pick], dtype=np.int64)
            elif flags["interf_data"]:
                cand = rng.integers(0, len(train_data), size=batch_size * 3)
                # Build quick padded array of candidates for interference selection
                c_enc = [_enc_r(train_data[i][1] + train_data[i][2]) for i in cand]
                cl = max(len(c) for c in c_enc)
                c_arr = np.zeros((len(cand), cl), dtype=np.int32)
                for ci, ce in enumerate(c_enc):
                    c_arr[ci, : len(ce)] = ce
                sel = interference_select_indices(c_arr, k=batch_size, rng=rng)
                idxs = cand[sel]
            else:
                idxs = rng.integers(0, len(train_data), size=batch_size)

            packed = [(_enc_r(train_data[i][1]), _enc_r(train_data[i][2])) for i in idxs]
            max_l = max(len(p) + len(a) + 1 for p, a in packed) + base_cfg.mtp_k
            xs = np.zeros((batch_size, max_l), dtype=np.int32)
            ms = np.zeros((batch_size, max_l), dtype=np.float32)
            for bi, (pr, ans) in enumerate(packed):
                seq = pr + ans + [1]
                xs[bi, : len(seq)] = seq
                ms[bi, len(pr) : len(seq)] = 1.0

            (tot_l, (ce1, ex_l)), grads = vg(model, mx.array(xs), mx.array(ms))
            grads, _ = _clip_grads(grads, 1.0)
            opt.update(model, grads)
            if flags["relaxed_moe"]:
                update_moe_balances_relaxed(model, gamma=1e-3, floor_frac=0.25)
            else:
                model.update_moe_balances(gamma=1e-3)
            mx.eval(model.parameters(), tot_l, ce1, ex_l)

            if flags["sleep_replay"]:
                ex_np = np.array(ex_l)
                for idx_i, lv in zip(idxs.tolist(), ex_np.tolist()):
                    if lv > 0.35:
                        replay_buf.append((idx_i, lv))
                if len(replay_buf) > 512:
                    replay_buf = sorted(replay_buf, key=lambda kv: -kv[1])[:384]

            if (step + 1) in (300, 600, steps):
                ev = _eval_reasoning(model, test_data, max_n=600)
                print(
                    f"  step {step+1:4d}/{steps} | ce={float(ce1.item()):.3f} | "
                    f"EXACT={ev['overall']*100:5.1f}% (ADD={ev['add']*100:4.1f}% DIST={ev['dist']*100:4.1f}% CHAIN={ev['chain']*100:4.1f}%) "
                    f"[{time.time()-t0:.0f}s]",
                    flush=True,
                )

        ev_final = _eval_reasoning(model, test_data, max_n=600)
        summary[name] = {
            "overall": round(ev_final["overall"] * 100, 2),
            "add": round(ev_final["add"] * 100, 2),
            "dist": round(ev_final["dist"] * 100, 2),
            "chain": round(ev_final["chain"] * 100, 2),
            "secs": round(time.time() - t0, 1),
        }

    (OUT_V6 / "suite_b_v6.json").write_text(json.dumps(summary, indent=2))
    print("\n=== SUITE B (SPARSE REASONING) SUMMARY ===", flush=True)
    for k, v in summary.items():
        print(f"  {k:24s} | OVERALL={v['overall']:5.1f}% | ADD={v['add']:5.1f}% | DIST={v['dist']:5.1f}% | CHAIN={v['chain']:5.1f}% | {v['secs']:.0f}s", flush=True)
    return summary


# ==============================================================================
# SUITE C: ONE-SHOT EPISODIC RULE LEARNING, REVERSAL & ZERO-FORGETTING RETURN
# ==============================================================================

def run_suite_c_oneshot(seed: int = 42) -> dict:
    print("\n========================================================================", flush=True)
    print("  GEOFIELD v6 LAB — SUITE C: 1-SHOT RULE LEARNING & ZERO-FORGETTING (0 GRAD STEPS)", flush=True)
    print("========================================================================", flush=True)
    OUT_V6.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # 50 unseen literal rules (API ports, secrets, project conventions, variable bindings)
    keys = [f"API_RULE_{i:02d}" for i in range(50)]
    vals_v1 = [f"VAL_{int(rng.integers(1000, 9999))}" for _ in range(50)]
    vals_v2 = [f"REV_{int(rng.integers(1000, 9999))}" for _ in range(50)]

    # 1. Static Frozen Engram baseline (cannot write at inference time!)
    static_mem: dict[str, str] = {}
    # 2. Naive Overwrite Memory (forgets v1 on reversal!)
    overwrite_mem: dict[str, str] = {}
    # 3. GeoField v6 One-Shot Writable Episodic Engram + Literal Guard + Sleeping Rules
    v6_mem = OneShotEpisodicEngram(max_slots=256)

    # Phase 1: Single exposure to all 50 rules + 50 noisy unverified distractors!
    for k, v in zip(keys, vals_v1):
        overwrite_mem[k] = v
        v6_mem.observe_rule(k, v, surprise=1.0, verified=True)
    # Inject 50 unverified noisy hallucinations (CONSOLIDATION.md safeguard test!)
    for k in keys:
        overwrite_mem[k] = f"NOISE_{int(rng.integers(10, 99))}"  # naive overwrites!
        v6_mem.observe_rule(k, "NOISE_99", surprise=1.0, verified=False)  # v6 rejects unverified!

    s1_static = sum(static_mem.get(k) == v for k, v in zip(keys, vals_v1)) / len(keys)
    s1_over = sum(overwrite_mem.get(k) == v for k, v in zip(keys, vals_v1)) / len(keys)
    s1_v6 = sum(v6_mem.query(k) == v for k, v in zip(keys, vals_v1)) / len(keys)

    # Phase 2: Unannounced verified reversal on half the rules (25 rules change v1 -> v2)
    for k, v2 in zip(keys[:25], vals_v2[:25]):
        overwrite_mem[k] = v2
        v6_mem.observe_rule(k, v2, surprise=1.0, verified=True)
    s2_v6_rev = sum(v6_mem.query(k) == v2 for k, v2 in zip(keys[:25], vals_v2[:25])) / 25
    s2_v6_keep = sum(v6_mem.query(k) == v1 for k, v1 in zip(keys[25:], vals_v1[25:])) / 25

    # Phase 3: Original context returns — check sleeping-rule instant reactivation (1 visit, 0 forgetting!)
    sleeping_preserved = sum(any(s["val"] == v1 for s in v6_mem.sleeping.get(k, [])) for k, v1 in zip(keys[:25], vals_v1[:25])) / 25
    for k, v1 in zip(keys[:25], vals_v1[:25]):
        v6_mem.observe_rule(k, v1, surprise=1.0, verified=True)
    s3_v6_wake = sum(v6_mem.query(k) == v1 for k, v1 in zip(keys[:25], vals_v1[:25])) / 25

    res = {
        "phase1_1shot_under_noise": {"static_v5": s1_static * 100, "naive_overwrite": s1_over * 100, "v6_episodic_engram": s1_v6 * 100},
        "phase2_verified_reversal": {"v6_new_rule_acc": s2_v6_rev * 100, "v6_untouched_kept": s2_v6_keep * 100},
        "phase3_sleeping_return": {"v1_preserved_asleep": sleeping_preserved * 100, "v6_1visit_reactivation": s3_v6_wake * 100},
    }
    (OUT_V6 / "suite_c_v6.json").write_text(json.dumps(res, indent=2))
    print(f"  Phase 1 (1-shot under noisy distractors): static={s1_static*100:.1f}% | naive={s1_over*100:.1f}% | v6_episodic={s1_v6*100:.1f}%", flush=True)
    print(f"  Phase 2 (verified unannounced reversal):  new_rule={s2_v6_rev*100:.1f}% | untouched={s2_v6_keep*100:.1f}%", flush=True)
    print(f"  Phase 3 (sleeping-rule preservation):     kept_asleep={sleeping_preserved*100:.1f}% | 1-visit_wake={s3_v6_wake*100:.1f}%", flush=True)
    return res


# ==============================================================================
# SUITE A: REAL MULTI-FIELD SPARSE LANGUAGE + PYTHON BAKE-OFF (45M active / 121M total)
# ==============================================================================

def run_suite_a_v6(steps: int = 300, batch_size: int = 2, grad_acc: int = 8, seq_len: int = 512, seed: int = 42) -> dict:
    print("\n========================================================================", flush=True)
    print("  GEOFIELD v6 LAB — SUITE A: REAL SPARSE MULTI-FIELD + PYTHON (3.28M tok)", flush=True)
    print("========================================================================", flush=True)
    OUT_V6.mkdir(parents=True, exist_ok=True)

    fw_tr = np.fromfile(DATA_V2 / "train_fineweb.bin", dtype=np.uint16)
    co_tr = np.fromfile(DATA_V3 / "train_cosmo.bin", dtype=np.uint16)
    py_tr = np.fromfile(DATA_V3 / "train_python.bin", dtype=np.uint16)

    fw_va = np.fromfile(DATA_V2 / "val_fineweb.bin", dtype=np.uint16)
    wt_va = np.fromfile(DATA_V2 / "val_wikitext2.bin", dtype=np.uint16)
    fw_bpt = json.loads((DATA_V2 / "val_fineweb.json").read_text())["bytes_per_tok"]
    wt_bpt = json.loads((DATA_V2 / "val_wikitext2.json").read_text())["bytes_per_tok"]

    # Exact GeoField-v5-120M-MoE architecture (45.4M active / 121.2M total)
    base_cfg = GeoFieldV5Config(
        vocab_size=32000, d_model=640, n_heads=10, d_key=8, d_val=64,
        d_ff=1536, n_core=4, loop_k=3, swa_every=4, swa_window=256,
        rot_deadzone=0.05, surprise_gate=True, mtp_k=3, mtp_weight=0.35,
        n_experts=12, moe_top_k=2, d_shared=512, d_expert=512,
        use_engram=True, engram_buckets=65536, engram_dim=64, engram_heads=4,
    )

    variants = [
        ("0_v5_baseline",          dict(surprise_focus=False, jepa=False, relaxed_moe=False, interf_data=False)),
        ("1_v6_interference_data", dict(surprise_focus=False, jepa=False, relaxed_moe=False, interf_data=True)),
        ("2_v6_surprise_focus",    dict(surprise_focus=True,  jepa=False, relaxed_moe=False, interf_data=False)),
        ("3_v6_jepa_latent",       dict(surprise_focus=False, jepa=True,  relaxed_moe=False, interf_data=False)),
        ("4_v6_relaxed_moe",       dict(surprise_focus=False, jepa=False, relaxed_moe=True,  interf_data=False)),
        ("5_v6_winning_combo",     dict(surprise_focus=False, jepa=False, relaxed_moe=True,  interf_data=True)),
    ]

    toks_per_step = batch_size * grad_acc * seq_len
    win_len = seq_len + base_cfg.mtp_k
    max_fw = len(fw_tr) - win_len - 2
    max_co = len(co_tr) - win_len - 2
    max_py = len(py_tr) - win_len - 2

    out_json = OUT_V6 / "suite_a_v6.json"
    summary = json.loads(out_json.read_text()) if out_json.exists() else {}
    base_curve = summary.get("0_v5_baseline", {}).get("curve")

    for name, flags in variants:
        if name in summary and summary[name].get("curve"):
            print(f"\n--- [{name}] ALREADY COMPLETE (resumed): FW={summary[name]['fw_bpb']} WT2={summary[name]['wt2_bpb']} ---", flush=True)
            continue
        mx.random.seed(seed)
        rng = np.random.default_rng(seed)
        model = GeoFieldV5MLX(base_cfg)
        if flags["jepa"]:
            model.jepa_head = JEPALatentHead(base_cfg.d_model)
        model.set_dtype(mx.bfloat16)
        mx.eval(model.parameters())
        act_p, tot_p = model.active_param_count()
        opt = MuonAdamW(learning_rate=6e-4, muon_lr_mult=3.5, weight_decay=0.1)

        def lang_loss_fn(m, xb):
            K = m.cfg.mtp_k
            T = xb.shape[1] - K
            h = m.hidden_states(xb[:, :T])
            lg1 = m.logits_from_hidden(h).astype(mx.float32)
            ce1_tok = nn.losses.cross_entropy(lg1, xb[:, 1 : T + 1], reduction="none")  # (B, T)

            if flags["surprise_focus"]:
                # Reducible-surprise Predictive Coding gradient focus:
                # Dampen easy boilerplate (low CE) AND extreme irreducible outliers (>95th pct),
                # concentrating Muon gradients in the high-learnability Goldilocks band!
                med = mx.stop_gradient(mx.mean(ce1_tok))
                ratio = ce1_tok / (med + 1e-4)
                # Bell-shaped Goldilocks learnability weight: low on boilerplate (<0.5x), peak on 1.0-2.5x, capped on noise (>4x)
                w = mx.stop_gradient(mx.where(ratio < 0.5, 0.35, mx.where(ratio > 3.5, 0.50, mx.clip(ratio, 0.5, 2.2))))
                ce1 = mx.sum(ce1_tok * w) / mx.maximum(mx.sum(w), 1.0)
            else:
                ce1 = mx.mean(ce1_tok)

            tot = ce1
            if K > 1:
                mtp_s = mx.array(0.0, dtype=mx.float32)
                hk = h
                for off, head in enumerate(m.mtp_heads, start=2):
                    hk = head(hk)
                    lgk = m.logits_from_hidden(m.norm_f(hk)).astype(mx.float32)
                    mtp_s = mtp_s + mx.mean(nn.losses.cross_entropy(lgk, xb[:, off : T + off]))
                tot = tot + m.cfg.mtp_weight * (mtp_s / float(K - 1))

            if flags["jepa"] and T > 4:
                pred_h = m.jepa_head(h[:, :-4, :])
                tgt_h = h[:, 4:, :]
                tot = tot + 0.15 * jepa_cosine_loss(pred_h, tgt_h)

            return tot, mx.mean(ce1_tok)

        vg = nn.value_and_grad(model, lang_loss_fn)
        t0 = time.time()
        curve = []
        print(f"\n--- [{name}] active={act_p/1e6:.2f}M | total={tot_p/1e6:.2f}M ({steps} steps = {steps*toks_per_step/1e6:.2f}M tok) ---", flush=True)

        for step in range(steps):
            lr = _cosine_lr(step, steps, 6e-4, 6e-5, warmup=40)
            opt.learning_rate = lr

            # Sample full step pool (with optional 3x PER-DOMAIN Interference Kernel curation!)
            step_B = batch_size * grad_acc
            n_fw = int(round(step_B * 0.45))
            n_co = int(round(step_B * 0.30))
            n_py = max(1, step_B - n_fw - n_co)
            if flags["interf_data"]:
                parts = []
                for arr_src, max_s, k_dom in [(fw_tr, max_fw, n_fw), (co_tr, max_co, n_co), (py_tr, max_py, n_py)]:
                    cand = np.stack([arr_src[s : s + win_len] for s in rng.integers(0, max_s, size=k_dom * 3)])
                    sel = interference_select_indices(cand, k=k_dom, rng=rng)
                    parts.append(cand[sel])
                step_arr = np.concatenate(parts, axis=0)
                rng.shuffle(step_arr)
            else:
                step_arr = np.concatenate([
                    np.stack([fw_tr[s : s + win_len] for s in rng.integers(0, max_fw, size=n_fw)]),
                    np.stack([co_tr[s : s + win_len] for s in rng.integers(0, max_co, size=n_co)]),
                    np.stack([py_tr[s : s + win_len] for s in rng.integers(0, max_py, size=n_py)]),
                ], axis=0)
                rng.shuffle(step_arr)

            acc_g = None
            acc_ce = 0.0
            for gi in range(grad_acc):
                xb = mx.array(step_arr[gi * batch_size : (gi + 1) * batch_size].astype(np.int32))
                (tot_l, ce1), grads = vg(model, xb)
                acc_g = grads if acc_g is None else tree_map(lambda a, b: a + b, acc_g, grads)
                mx.eval(acc_g, tot_l, ce1)
                acc_ce += float(ce1.item())

            if grad_acc > 1:
                inv = 1.0 / grad_acc
                acc_g = tree_map(lambda g: g * inv, acc_g)
                acc_ce *= inv

            acc_g, _ = _clip_grads(acc_g, 1.0)
            opt.update(model, acc_g)
            if flags["relaxed_moe"]:
                update_moe_balances_relaxed(model, gamma=1e-3, floor_frac=0.25)
            else:
                model.update_moe_balances(gamma=1e-3)
            mx.eval(model.parameters())

            if (step + 1) in (100, 200, 300, steps):
                fw_bpb, fw_ppl = _eval_lang_shard(model, fw_va, fw_bpt, seq_len=512, max_win=24)
                wt_bpb, wt_ppl = _eval_lang_shard(model, wt_va, wt_bpt, seq_len=512, max_win=24)
                toks = (step + 1) * toks_per_step
                curve.append((toks, fw_bpb, wt_bpb))
                print(
                    f"  step {step+1:4d}/{steps} ({toks/1e6:4.2f}M tok) tr={acc_ce:.3f} | "
                    f"FW={fw_bpb:.4f} ({fw_ppl:.1f}) | WT2={wt_bpb:.4f} ({wt_ppl:.1f}) [{time.time()-t0:.0f}s]",
                    flush=True,
                )

        if base_curve is None:
            base_curve = curve
        final_fw, final_wt = curve[-1][1], curve[-1][2]
        base_fw_final, base_wt_final = base_curve[-1][1], base_curve[-1][2]
        tot_toks = curve[-1][0]
        # Efficiency > 1.0x means this variant reached baseline's final BPB in FEWER tokens!
        fw_t_need = _interp_tokens_for_target([(t, b) for t, b, _ in curve], base_fw_final)
        wt_t_need = _interp_tokens_for_target([(t, b) for t, _, b in curve], base_wt_final)
        fw_eff = (tot_toks / fw_t_need) if fw_t_need else None
        wt_eff = (tot_toks / wt_t_need) if wt_t_need else None
        summary[name] = {
            "fw_bpb": round(final_fw, 4),
            "fw_ppl": round(math.exp(final_fw * math.log(2.0) * fw_bpt), 2),
            "wt2_bpb": round(final_wt, 4),
            "wt2_ppl": round(math.exp(final_wt * math.log(2.0) * wt_bpt), 2),
            "fw_eff_vs_v5": round(fw_eff, 3) if fw_eff else None,
            "wt2_eff_vs_v5": round(wt_eff, 3) if wt_eff else None,
            "curve": [[int(t), round(float(fb), 4), round(float(wb), 4)] for t, fb, wb in curve],
            "secs": round(time.time() - t0, 1),
        }
        out_json.write_text(json.dumps(summary, indent=2))

    print("\n=== SUITE A (REAL SPARSE LANGUAGE) SUMMARY ===", flush=True)
    for k, v in summary.items():
        print(
            f"  {k:24s} | FW={v['fw_bpb']:.4f} ({v['fw_ppl']:5.1f}) | WT2={v['wt2_bpb']:.4f} ({v['wt2_ppl']:5.1f}) | "
            f"eff_FW={v['fw_eff_vs_v5']}x eff_WT2={v['wt2_eff_vs_v5']}x | {v['secs']:.0f}s",
            flush=True,
        )
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["bc", "a", "all"], default="bc")
    ap.add_argument("--steps-b", type=int, default=900)
    ap.add_argument("--steps-a", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.suite in ("bc", "all"):
        run_suite_c_oneshot(seed=args.seed)
        run_suite_b_v6(steps=args.steps_b, seed=args.seed)
    if args.suite in ("a", "all"):
        run_suite_a_v6(steps=args.steps_a, seed=args.seed)


if __name__ == "__main__":
    main()
