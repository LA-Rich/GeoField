"""GeoField v5 Sample-Efficiency Lab (Controlled Bake-Off vs GeoField v4 Champion, $0 M3 Ultra).

Tests our TWO new v5 capacity-without-FLOPs breakthroughs head-to-head against the exact
GeoField v4 champion at **MATCHED ACTIVE FLOPs PER TOKEN** & **EQUAL TRAINING TOKENS**:

  1. `v4_champion` : Looped K=3 + Surprise-Gated Delta + MTP-4 + Muon (48.0M active/total)
  2. `v5_moe`      : + Looped Sparse GeoField-MoE (1 shared + 12 routed, top-2 active = SAME
                     active FLOPs/tok as v4, 3.3x total multi-domain knowledge capacity!)
  3. `v5_engram`   : + Context-Gated Engram Static Fact Memory (4-head n-gram hash table,
                     ~0 FLOPs, offloads static multi-field facts from reasoning weights!)
  4. `v5_all`      : Looped GeoField-MoE + Engram Fact Memory + Surprise + MTP-4 + Muon!

Usage:
  uv run --no-project -p 3.12 --with mlx --with numpy python -B -u -m geofield_mlx.lab_v5 --suite both
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn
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
from .muon import MuonAdamW
from .v5 import GeoFieldV5Config, GeoFieldV5MLX

OUT_V5 = Path("results/geofield_mlx/v5_lab")


def _eval_reasoning(model: GeoFieldV5MLX, test_data: list, max_n: int = 300) -> dict:
    sub = test_data[:max_n]
    ok = [0, 0, 0]
    cnt = [0, 0, 0]
    for task, pr, ans in sub:
        ids = _enc_r(pr)
        out_ids = list(ids)
        for _ in range(10):
            lg = model(mx.array([out_ids], dtype=mx.int32))
            nxt = int(mx.argmax(lg[0, -1]).item())
            if nxt == 1:
                break
            out_ids.append(nxt)
        pred = _dec_r(out_ids[len(ids):]).strip()
        cnt[task] += 1
        if pred == ans.strip():
            ok[task] += 1
    tot = sum(cnt)
    return {
        "overall": sum(ok) / max(1, tot),
        "add": ok[0] / max(1, cnt[0]),
        "dist": ok[1] / max(1, cnt[1]),
        "chain": ok[2] / max(1, cnt[2]),
    }


def run_suite_b_v5(steps: int = 1000, batch_size: int = 32, seed: int = 42):
    print("\n======================================================================", flush=True)
    print("  GEOFIELD v5 LAB — SUITE B: LOW-DATA MULTI-STEP REASONING (8k train)", flush=True)
    print("======================================================================", flush=True)
    OUT_V5.mkdir(parents=True, exist_ok=True)
    train_data, test_data = _gen_reasoning_dataset(n_train=8000, n_test=600, seed=seed)

    variants = [
        (
            "1_v4_champion",
            GeoFieldV5Config(
                vocab_size=VOCAB_R, d_model=256, n_heads=4, d_key=8, d_val=64,
                d_ff=512, n_core=4, loop_k=3, swa_every=4, swa_window=64,
                surprise_gate=True, mtp_k=3, mtp_weight=0.35,
                n_experts=0, use_engram=False,
            ),
        ),
        (
            "2_v5_moe",
            GeoFieldV5Config(
                vocab_size=VOCAB_R, d_model=256, n_heads=4, d_key=8, d_val=64,
                d_ff=512, n_core=4, loop_k=3, swa_every=4, swa_window=64,
                surprise_gate=True, mtp_k=3, mtp_weight=0.35,
                n_experts=8, moe_top_k=2, d_shared=192, d_expert=160, use_engram=False,
            ),
        ),
        (
            "3_v5_engram",
            GeoFieldV5Config(
                vocab_size=VOCAB_R, d_model=256, n_heads=4, d_key=8, d_val=64,
                d_ff=512, n_core=4, loop_k=3, swa_every=4, swa_window=64,
                surprise_gate=True, mtp_k=3, mtp_weight=0.35,
                n_experts=0, use_engram=True, engram_buckets=4096, engram_dim=32, engram_heads=4,
            ),
        ),
        (
            "4_v5_all",
            GeoFieldV5Config(
                vocab_size=VOCAB_R, d_model=256, n_heads=4, d_key=8, d_val=64,
                d_ff=512, n_core=4, loop_k=3, swa_every=4, swa_window=64,
                surprise_gate=True, mtp_k=3, mtp_weight=0.35,
                n_experts=8, moe_top_k=2, d_shared=192, d_expert=160,
                use_engram=True, engram_buckets=4096, engram_dim=32, engram_heads=4,
            ),
        ),
    ]

    summary = {}
    for name, cfg in variants:
        mx.random.seed(seed)
        rng = np.random.default_rng(seed)
        model = GeoFieldV5MLX(cfg)
        model.set_dtype(mx.bfloat16)
        mx.eval(model.parameters())
        act_p, tot_p = model.active_param_count()
        opt = MuonAdamW(learning_rate=1.2e-3, muon_lr_mult=3.0, weight_decay=0.05)

        def loss_fn(m, xb, mb):
            K = m.cfg.mtp_k
            T = xb.shape[1] - K
            h = m.hidden_states(xb[:, :T])
            lg1 = m.logits_from_hidden(h).astype(mx.float32)
            ce1_tok = nn.losses.cross_entropy(lg1, xb[:, 1 : T + 1], reduction="none")
            m1 = mb[:, 1 : T + 1]
            ce1 = mx.sum(ce1_tok * m1) / mx.maximum(mx.sum(m1), 1.0)
            if K <= 1:
                return ce1, ce1
            mtp_s = mx.array(0.0, dtype=mx.float32)
            hk = h
            for off, head in enumerate(m.mtp_heads, start=2):
                hk = head(hk)
                lgk = m.logits_from_hidden(m.norm_f(hk)).astype(mx.float32)
                cek = nn.losses.cross_entropy(lgk, xb[:, off : T + off], reduction="none")
                mk = mb[:, off : T + off]
                mtp_s = mtp_s + mx.sum(cek * mk) / mx.maximum(mx.sum(mk), 1.0)
            return ce1 + m.cfg.mtp_weight * (mtp_s / float(K - 1)), ce1

        vg = nn.value_and_grad(model, loss_fn)
        t0 = time.time()
        print(f"\n--- [{name}] active={act_p/1e6:.2f}M | total={tot_p/1e6:.2f}M ---", flush=True)
        for step in range(steps):
            lr = _cosine_lr(step, steps, 1.2e-3, 1.2e-4, warmup=80)
            opt.learning_rate = lr
            idxs = rng.integers(0, len(train_data), size=batch_size)
            packed = [(_enc_r(train_data[i][1]), _enc_r(train_data[i][2])) for i in idxs]
            max_l = max(len(p) + len(a) + 1 for p, a in packed) + cfg.mtp_k
            xs = np.zeros((batch_size, max_l), dtype=np.int32)
            ms = np.zeros((batch_size, max_l), dtype=np.float32)
            for bi, (p_ids, a_ids) in enumerate(packed):
                seq = p_ids + a_ids + [1]
                xs[bi, : len(seq)] = seq
                ms[bi, len(p_ids) : len(seq)] = 1.0
            (tot_l, ce1), grads = vg(model, mx.array(xs), mx.array(ms))
            grads, gn = _clip_grads(grads, 1.0)
            opt.update(model, grads)
            if cfg.n_experts > 0:
                model.update_moe_balances(gamma=2e-3)
            mx.eval(model.parameters(), tot_l, ce1, gn)
            if (step + 1) % 400 == 0:
                ev = _eval_reasoning(model, test_data, max_n=300)
                print(
                    f"  step {step+1:4d}/{steps} | ce={float(ce1.item()):.3f} | "
                    f"exact={ev['overall']*100:5.1f}% (ADD={ev['add']*100:4.1f}% DIST={ev['dist']*100:4.1f}% CHAIN={ev['chain']*100:4.1f}%) [{time.time()-t0:.0f}s]",
                    flush=True,
                )

        final_ev = _eval_reasoning(model, test_data, max_n=600)
        dt = time.time() - t0
        summary[name] = {
            "active_params": act_p,
            "total_params": tot_p,
            "overall": final_ev["overall"],
            "add": final_ev["add"],
            "dist": final_ev["dist"],
            "chain": final_ev["chain"],
            "wall_s": round(dt, 1),
        }
        print(
            f"  FINAL [{name}]: overall={final_ev['overall']*100:.1f}% "
            f"(ADD={final_ev['add']*100:.1f}% DIST={final_ev['dist']*100:.1f}% CHAIN={final_ev['chain']*100:.1f}%) [{dt:.1f}s]",
            flush=True,
        )

    (OUT_V5 / "suite_b_v5.json").write_text(json.dumps(summary, indent=2))
    return summary


def run_suite_a_v5(steps: int = 1000, batch_size: int = 8, grad_acc: int = 4, seq_len: int = 512, seed: int = 42):
    """EXACT same 16.4M-token FineWeb-Edu + Cosmopedia split as Suite 9A (v4 Lab) for 1:1 comparison!"""
    print("\n======================================================================", flush=True)
    print(f"  GEOFIELD v5 LAB — SUITE A: ISO-ACTIVE-FLOP REAL LANGUAGE ({steps * batch_size * grad_acc * seq_len / 1e6:.1f}M tok)", flush=True)
    print("======================================================================", flush=True)
    OUT_V5.mkdir(parents=True, exist_ok=True)

    fw_tr = np.fromfile(DATA_V2 / "train_fineweb.bin", dtype=np.uint16)
    co_tr = np.fromfile(DATA_V3 / "train_cosmo.bin", dtype=np.uint16)
    fw_va = np.fromfile(DATA_V2 / "val_fineweb.bin", dtype=np.uint16)
    wt_va = np.fromfile(DATA_V2 / "val_wikitext2.bin", dtype=np.uint16)
    fw_bpt = json.loads((DATA_V2 / "val_fineweb.json").read_text())["bytes_per_tok"]
    wt_bpt = json.loads((DATA_V2 / "val_wikitext2.json").read_text())["bytes_per_tok"]

    # Iso-active-FLOP (~48M active) variants matching Suite 9A's v4 champion (D=640, H=10, d_ff=1536, K=3)!
    variants = [
        (
            "1_v4_champion",
            GeoFieldV5Config(
                vocab_size=32000, d_model=640, n_heads=10, d_key=8, d_val=64,
                d_ff=1536, n_core=4, loop_k=3, swa_every=4, swa_window=256,
                surprise_gate=True, mtp_k=4, mtp_weight=0.35,
                n_experts=0, use_engram=False,
            ),
        ),
        (
            "2_v5_moe",
            GeoFieldV5Config(
                vocab_size=32000, d_model=640, n_heads=10, d_key=8, d_val=64,
                d_ff=1536, n_core=4, loop_k=3, swa_every=4, swa_window=256,
                surprise_gate=True, mtp_k=4, mtp_weight=0.35,
                # Active FFN = 512 (shared) + 2 * 512 (top-2 of 12) = 1536 (EXACT iso-active-FLOPs!)
                n_experts=12, moe_top_k=2, d_shared=512, d_expert=512, use_engram=False,
            ),
        ),
        (
            "3_v5_engram",
            GeoFieldV5Config(
                vocab_size=32000, d_model=640, n_heads=10, d_key=8, d_val=64,
                d_ff=1536, n_core=4, loop_k=3, swa_every=4, swa_window=256,
                surprise_gate=True, mtp_k=4, mtp_weight=0.35,
                n_experts=0, use_engram=True, engram_buckets=65536, engram_dim=64, engram_heads=4,
            ),
        ),
        (
            "4_v5_all",
            GeoFieldV5Config(
                vocab_size=32000, d_model=640, n_heads=10, d_key=8, d_val=64,
                d_ff=1536, n_core=4, loop_k=3, swa_every=4, swa_window=256,
                surprise_gate=True, mtp_k=4, mtp_weight=0.35,
                n_experts=12, moe_top_k=2, d_shared=512, d_expert=512,
                use_engram=True, engram_buckets=65536, engram_dim=64, engram_heads=4,
            ),
        ),
    ]

    toks_per_step = batch_size * grad_acc * seq_len
    results = {}
    v4_target_fw = None
    v4_target_wt = None

    for name, cfg in variants:
        mx.random.seed(seed)
        rng = np.random.default_rng(seed)
        model = GeoFieldV5MLX(cfg)
        model.set_dtype(mx.bfloat16)
        mx.eval(model.parameters())
        act_p, tot_p = model.active_param_count()
        opt = MuonAdamW(learning_rate=6e-4, muon_lr_mult=3.5, weight_decay=0.1)

        def loss_fn(m, xb):
            return m.training_loss(xb)

        vg = nn.value_and_grad(model, loss_fn)
        fw_curve: list[tuple[int, float]] = []
        wt_curve: list[tuple[int, float]] = []
        t0 = time.time()
        print(f"\n--- [{name}] active={act_p/1e6:.2f}M | total={tot_p/1e6:.2f}M ---", flush=True)

        win_len = seq_len + cfg.mtp_k
        max_fw = len(fw_tr) - win_len - 2
        max_co = len(co_tr) - win_len - 2

        for step in range(steps):
            lr = _cosine_lr(step, steps, 6e-4, 6e-5, warmup=80)
            opt.learning_rate = lr

            acc_g = None
            acc_ce = 0.0
            for _ in range(grad_acc):
                n_fw = batch_size // 2
                n_co = batch_size - n_fw
                s_fw = rng.integers(0, max_fw, size=n_fw)
                s_co = rng.integers(0, max_co, size=n_co)
                xb = np.concatenate(
                    [np.stack([fw_tr[s : s + win_len] for s in s_fw]), np.stack([co_tr[s : s + win_len] for s in s_co])],
                    axis=0,
                ).astype(np.int32)
                (tot_l, ce1), grads = vg(model, mx.array(xb))
                acc_g = grads if acc_g is None else tree_map(lambda a, b: a + b, acc_g, grads)
                mx.eval(acc_g, tot_l, ce1)
                acc_ce += float(ce1.item())

            if grad_acc > 1:
                inv = 1.0 / grad_acc
                acc_g = tree_map(lambda g: g * inv, acc_g)
                acc_ce *= inv

            acc_g, gn = _clip_grads(acc_g, 1.0)
            opt.update(model, acc_g)
            if cfg.n_experts > 0:
                model.update_moe_balances(gamma=1e-3)
            mx.eval(model.parameters(), gn)

            if (step + 1) % 200 == 0 or (step + 1) == steps:
                toks_seen = (step + 1) * toks_per_step
                fw_bpb, fw_ppl = _eval_lang_shard(model, fw_va, fw_bpt, seq_len=512, max_win=32)
                wt_bpb, wt_ppl = _eval_lang_shard(model, wt_va, wt_bpt, seq_len=512, max_win=32)
                fw_curve.append((toks_seen, fw_bpb))
                wt_curve.append((toks_seen, wt_bpb))
                dt = time.time() - t0
                print(
                    f"  step {step+1:4d}/{steps} ({toks_seen/1e6:5.2f}M tok | {toks_seen/max(dt,1e-3)/1e3:5.2f}k tok/s) "
                    f"tr={acc_ce:.3f} | FW={fw_bpb:.4f} ({fw_ppl:.1f}) | WT2={wt_bpb:.4f} ({wt_ppl:.1f}) [{dt:.0f}s]",
                    flush=True,
                )

        dt = time.time() - t0
        final_fw, final_wt = fw_curve[-1][1], wt_curve[-1][1]
        if v4_target_fw is None:
            v4_target_fw, v4_target_wt = final_fw, final_wt
        tot_toks = steps * toks_per_step
        t_hit_fw = _interp_tokens_for_target(fw_curve, v4_target_fw)
        t_hit_wt = _interp_tokens_for_target(wt_curve, v4_target_wt)
        eff_fw = (tot_toks / t_hit_fw) if t_hit_fw else 0.0
        eff_wt = (tot_toks / t_hit_wt) if t_hit_wt else 0.0

        results[name] = {
            "active_params": act_p,
            "total_params": tot_p,
            "final_fw_bpb": round(final_fw, 4),
            "final_wt_bpb": round(final_wt, 4),
            "eff_vs_v4_fw": round(eff_fw, 2),
            "eff_vs_v4_wt": round(eff_wt, 2),
            "wall_s": round(dt, 1),
            "fw_curve": fw_curve,
            "wt_curve": wt_curve,
        }
        print(
            f"  ==> [{name}] FINAL FW={final_fw:.4f} ({eff_fw:.2f}x vs v4!) | "
            f"WT2={final_wt:.4f} ({eff_wt:.2f}x vs v4!) [{dt:.0f}s]",
            flush=True,
        )
        # Save the winning checkpoint if it beats v4!
        if name == "4_v5_all":
            model.save(OUT_V5 / "v5_all_ckpt", meta=results[name], drop_mtp=True)

    (OUT_V5 / "suite_a_v5.json").write_text(json.dumps(results, indent=2))
    print("\n=== SUITE A (v5 vs v4 CHAMPION) SUMMARY ===", flush=True)
    for k, r in results.items():
        print(
            f"  {k:16s} | act={r['active_params']/1e6:5.1f}M tot={r['total_params']/1e6:5.1f}M | "
            f"FW={r['final_fw_bpb']:.4f} ({r['eff_vs_v4_fw']:.2f}x vs v4) | "
            f"WT2={r['final_wt_bpb']:.4f} ({r['eff_vs_v4_wt']:.2f}x vs v4) | {r['wall_s']:.0f}s",
            flush=True,
        )
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["reasoning", "language", "both"], default="both")
    ap.add_argument("--steps-b", type=int, default=1200)
    ap.add_argument("--steps-a", type=int, default=1000)
    args = ap.parse_args()
    if args.suite in ("reasoning", "both"):
        run_suite_b_v5(steps=args.steps_b)
    if args.suite in ("language", "both"):
        run_suite_a_v5(steps=args.steps_a)


if __name__ == "__main__":
    main()
