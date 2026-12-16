"""GeoField v4.1 Sample-Efficiency Multiplier Lab ($0, Apple M3 Ultra).

Tests TWO next-generation structural multipliers directly on top of our proven GeoField v4:

  1. Suite B v4.1 (--suite reasoning, ~2 min):
     Fixed-Point Stochastic Loop Depth (K ~ Uniform{2, 3, 4}) + Anytime Deep Supervision
     on the exact same 8,000-example arithmetic/reasoning gauntlet as Suite B!
     Evaluates zero-extra-parameter test-time thinking across K = 1, 2, 3, 4, 5, 6, 8 loops!

  2. Suite A v4.1 (--suite language, ~30 min):
     Selective Predictive-Coding Token Training on the exact same 16.4M-token FineWeb-Edu +
     Cosmopedia-v2 stream as Suite A (100% apples-to-apples vs Control 1.7342 / 2.2095 BPB!):
       - v4.1_self_band    : Goldilocks Self-Surprise Band (30th-95th percentile per batch)
       - v4.1_rho1_flat    : GeoField-Self-Bootstrapped Rho-1 Excess Learnability (Top-50% tokens
                             where E_t = L_student - L_ref using our own GeoField-H-102M!)
       - v4.1_rho1_looped  : Fixed-Point Stochastic Looped (K~{2,3,4} + Deep-Sup) + Muon +
                             Surprise-Gate + MTP-4 + Rho-1 Top-50%!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from .lab_efficiency import (
    DATA_V2,
    DATA_V3,
    OUT_ROOT,
    VOCAB_R,
    _clip_grads,
    _cosine_lr,
    _dec_r,
    _enc_r,
    _eval_lang_shard,
    _gen_reasoning_dataset,
    _interp_tokens_for_target,
)
from .model import GeoFieldMLX, count_mlx_params
from .muon import MuonAdamW
from .v4 import GeoFieldV4Config, GeoFieldV4MLX


def _selective_mask(scores: mx.array, keep_low_q: float, keep_high_q: float) -> mx.array:
    """Return binary float32 mask selecting tokens with score in [q_low, q_high] per batch."""
    flat = scores.reshape(-1)
    n = flat.size
    s = mx.sort(flat)
    lo_idx = min(n - 1, max(0, int(n * keep_low_q)))
    hi_idx = min(n - 1, max(lo_idx, int(n * keep_high_q) - 1))
    lo_v = s[lo_idx]
    hi_v = s[hi_idx]
    mask = ((scores >= lo_v) & (scores <= hi_v)).astype(mx.float32)
    return mx.stop_gradient(mask)


def run_v41_reasoning(steps: int = 800, seed: int = 42):
    print("\n========================================================================")
    print("  SUITE B v4.1: Fixed-Point Stochastic Looping (K~{2,3,4}) + Deep-Sup")
    print("========================================================================", flush=True)
    train_data, test_data = _gen_reasoning_dataset(n_train=8000, n_test=600, seed=seed)
    max_len = 52

    xs = np.zeros((len(train_data), max_len), dtype=np.int32)
    ms = np.zeros((len(train_data), max_len), dtype=np.float32)
    for i, (_, pr, ans) in enumerate(train_data):
        p_ids = _enc_r(pr)
        a_ids = _enc_r(ans) + [1]
        full = (p_ids + a_ids)[:max_len]
        xs[i, : len(full)] = full
        st = len(p_ids)
        end = min(len(full), max_len)
        if end > st:
            ms[i, st:end] = 1.0

    cfg = GeoFieldV4Config(
        vocab_size=VOCAB_R,
        d_model=224,
        n_core=2,
        n_heads=4,
        d_key=8,
        d_val=56,
        d_ff=640,
        swa_every=2,
        swa_window=64,
        loop_k=3,
        mtp_k=3,
        mtp_weight=0.35,
        surprise_gate=True,
        fixed_point_loop=True,
    )
    mx.random.seed(seed)
    model = GeoFieldV4MLX(cfg)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    n_p = count_mlx_params(model)
    mtp_p = sum(v.size for k, v in tree_flatten(model.parameters()) if "mtp_heads" in k)
    print(f"--- v4.1_fixed_point_stoch_loop | infer_params={(n_p - mtp_p)/1e6:.2f}M (total={n_p/1e6:.2f}M) ---", flush=True)

    opt = MuonAdamW(learning_rate=1.2e-3, muon_lr_mult=3.5, weight_decay=0.02)

    def loss_fn(m, xb, mb, k_run: int):
        K_mtp = m.cfg.mtp_k
        T = xb.shape[1] - K_mtp
        h_fin, h_prev = m.hidden_states(xb[:, :T], loop_override=k_run, return_prev_loop=True)

        def ce_masked(h_in, y_t, m_t):
            lg = m.logits_from_hidden(h_in).astype(mx.float32)
            ce = nn.losses.cross_entropy(lg, y_t, reduction="none")
            return mx.sum(ce * m_t) / mx.maximum(mx.sum(m_t), 1.0)

        y1, m1 = xb[:, 1 : T + 1], mb[:, 1 : T + 1]
        l_fin = ce_masked(h_fin, y1, m1)
        l_prev = ce_masked(h_prev, y1, m1) if h_prev is not None else l_fin
        tot = 0.75 * l_fin + 0.25 * l_prev

        hk = h_fin
        for off, hd in enumerate(m.mtp_heads, start=2):
            hk = hd(hk)
            tot = tot + (m.cfg.mtp_weight / (K_mtp - 1)) * ce_masked(m.norm_f(hk), xb[:, off : T + off], mb[:, off : T + off])
        return tot, l_fin

    vg = nn.value_and_grad(model, loss_fn)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    bs = 64

    for step in range(steps):
        lr = _cosine_lr(step, steps, 1.2e-3, 6e-5, warmup=40)
        opt.learning_rate = lr
        idx = rng.integers(0, len(xs), size=bs)
        k_run = int(rng.choice([2, 3, 4]))
        (tot_l, l_fin), grads = vg(model, mx.array(xs[idx]), mx.array(ms[idx]), k_run)
        grads, _ = _clip_grads(grads, 1.0)
        opt.update(model, grads)
        mx.eval(model.parameters(), tot_l, l_fin)
        if (step + 1) in (200, 400, 600, 800):
            print(f"  step {step+1:4d}/{steps} (K={k_run}): ans_loss={float(l_fin.item()):.4f} ({time.time()-t0:.1f}s)", flush=True)

    # Evaluate test-time thinking scaling across K = 1, 2, 3, 4, 5, 6, 8!
    tt_curve = {}
    for ko in (1, 2, 3, 4, 5, 6, 8):
        hits = [0, 0, 0]
        tots = [0, 0, 0]
        for task, pr, gold in test_data:
            ids = _enc_r(pr)
            gen = []
            for _ in range(10):
                lg = model(mx.array([ids + gen], dtype=mx.int32), loop_override=ko)[0, -1, :]
                nxt = int(mx.argmax(lg).item())
                if nxt == 1:
                    break
                gen.append(nxt)
            tots[task] += 1
            if _dec_r(gen).strip() == gold.strip():
                hits[task] += 1
        ov = 100.0 * sum(hits) / max(1, sum(tots))
        accs = [100.0 * hits[i] / max(1, tots[i]) for i in range(3)]
        tt_curve[f"K{ko}"] = {"overall": round(ov, 2), "add": round(accs[0], 2), "dist": round(accs[1], 2), "chain": round(accs[2], 2)}
        print(f"  => Test-Time K={ko}: Overall={ov:5.1f}% | ADD={accs[0]:4.1f}% | DIST={accs[1]:5.1f}% | CHAIN={accs[2]:5.1f}%", flush=True)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    out_file = OUT_ROOT / "suite_b_v41_reasoning.json"
    out_file.write_text(json.dumps({"infer_params": int(n_p - mtp_p), "test_time_scaling": tt_curve}, indent=2))
    print(f"Saved Suite B v4.1 results to {out_file}", flush=True)
    return tt_curve


def run_v41_language(steps: int = 1000, batch_size: int = 32, seq_len: int = 512, eval_every: int = 200, seed: int = 42):
    print("\n========================================================================")
    print(f"  SUITE A v4.1: Selective Surprise / Rho-1 Language Lab ({steps} steps = {steps*batch_size*seq_len/1e6:.1f}M toks)")
    print("========================================================================", flush=True)

    # Load exact Suite A baseline target for apples-to-apples Data-Efficiency Multiplier!
    suite_a = json.loads((OUT_ROOT / "suite_a_language.json").read_text())
    ctrl_fw = suite_a["1_control_v3_adamw"]["final_fw_bpb"]
    ctrl_wt = suite_a["1_control_v3_adamw"]["final_wt_bpb"]
    print(f"  Apples-to-apples Suite A Control target: FW_BPB={ctrl_fw:.4f} | WT2_BPB={ctrl_wt:.4f}", flush=True)

    fw_tr = np.memmap(DATA_V3 / "train_fw_edu.bin", dtype=np.uint16, mode="r")
    co_tr = np.memmap(DATA_V3 / "train_cosmo.bin", dtype=np.uint16, mode="r")
    fw_va = np.fromfile(DATA_V3 / "val_fw_edu.bin", dtype=np.uint16)
    wt_va = np.fromfile(DATA_V2 / "val_wikitext2.bin", dtype=np.uint16)
    fw_bpt = json.loads((DATA_V3 / "val_fw_edu.json").read_text())["bytes_per_tok"]
    wt_bpt = json.loads((DATA_V2 / "val_wikitext2.json").read_text())["bytes_per_tok"]

    # Load our own previously-trained GeoField-H-102M as frozen Rho-1 reference scorer!
    ref_dir = Path("results/geofield_mlx/geofield_h_102m_ctx1k")
    print(f"  Loading frozen GeoField-H-102M reference scorer from {ref_dir} ...", flush=True)
    ref_model, _ = GeoFieldMLX.load(ref_dir)
    ref_model.freeze()

    variants = [
        (
            "6_v41_self_band_30_95",
            GeoFieldV4Config(vocab_size=32000, d_model=512, n_layers=12, n_heads=8, d_key=8, d_val=64, d_ff=1408, swa_every=4, swa_window=256, loop_k=1, mtp_k=4, mtp_weight=0.35, surprise_gate=True),
            "self_band", False,
        ),
        (
            "7_v41_rho1_top50_flat",
            GeoFieldV4Config(vocab_size=32000, d_model=512, n_layers=12, n_heads=8, d_key=8, d_val=64, d_ff=1408, swa_every=4, swa_window=256, loop_k=1, mtp_k=4, mtp_weight=0.35, surprise_gate=True),
            "rho1_top50", False,
        ),
        (
            "8_v41_rho1_top50_fp_loop",
            GeoFieldV4Config(vocab_size=32000, d_model=640, n_core=4, n_heads=10, d_key=8, d_val=64, d_ff=1792, swa_every=4, swa_window=256, loop_k=3, mtp_k=4, mtp_weight=0.35, surprise_gate=True, fixed_point_loop=True),
            "rho1_top50", True,
        ),
    ]

    results = {}
    total_toks = steps * batch_size * seq_len

    for name, cfg, sel_mode, stoch_loop in variants:
        mx.random.seed(seed)
        model = GeoFieldV4MLX(cfg)
        model.set_dtype(mx.bfloat16)
        mx.eval(model.parameters())
        n_p = count_mlx_params(model)
        mtp_p = sum(v.size for k, v in tree_flatten(model.parameters()) if "mtp_heads" in k)
        print(f"\n--- {name} | infer_params={(n_p - mtp_p)/1e6:.2f}M | sel={sel_mode} | stoch_loop={stoch_loop} ---", flush=True)

        opt = MuonAdamW(learning_rate=6e-4, muon_lr_mult=4.0, weight_decay=0.1)

        def loss_fn(m, toks, ref_ce1, k_run):
            K_mtp = m.cfg.mtp_k
            T = toks.shape[1] - K_mtp
            xb = toks[:, :T]
            y1 = toks[:, 1 : T + 1]
            if stoch_loop:
                h, h_prev = m.hidden_states(xb, loop_override=k_run, return_prev_loop=True)
            else:
                h = m.hidden_states(xb)
                h_prev = None

            lg1 = m.logits_from_hidden(h).astype(mx.float32)
            ce1_tok = nn.losses.cross_entropy(lg1, y1, reduction="none")  # (B, T)

            if sel_mode == "self_band":
                mask = _selective_mask(ce1_tok, 0.30, 0.95)
            elif sel_mode == "rho1_top50":
                # Excess learnability E_t = L_student - L_ref (high = learnable & not yet learned!)
                excess = ce1_tok - ref_ce1
                mask = _selective_mask(excess, 0.50, 1.00)
            else:
                mask = mx.ones_like(ce1_tok)

            denom = mx.maximum(mx.sum(mask), 1.0)
            l1 = mx.sum(ce1_tok * mask) / denom
            if h_prev is not None:
                lg_p = m.logits_from_hidden(h_prev).astype(mx.float32)
                ce_p = nn.losses.cross_entropy(lg_p, y1, reduction="none")
                l1 = 0.80 * l1 + 0.20 * (mx.sum(ce_p * mask) / denom)

            # MTP lookahead heads also weighted by the same informative-token mask!
            mtp_sum = mx.array(0.0, dtype=mx.float32)
            hk = h
            for off, hd in enumerate(m.mtp_heads, start=2):
                hk = hd(hk)
                lgk = m.logits_from_hidden(m.norm_f(hk)).astype(mx.float32)
                cek = nn.losses.cross_entropy(lgk, toks[:, off : T + off], reduction="none")
                mtp_sum = mtp_sum + (mx.sum(cek * mask) / denom)
            tot = l1 + (m.cfg.mtp_weight / max(1, K_mtp - 1)) * mtp_sum
            return tot, mx.mean(ce1_tok)

        vg = nn.value_and_grad(model, loss_fn)
        rng = np.random.default_rng(seed)  # IDENTICAL token stream as Suite A!
        t0 = time.time()
        curve_fw, curve_wt = [], []

        win_len = seq_len + cfg.mtp_k
        max_fw = len(fw_tr) - win_len - 2
        max_co = len(co_tr) - win_len - 2
        n_fw = (batch_size * 3) // 4
        n_co = batch_size - n_fw

        for step in range(steps):
            lr = _cosine_lr(step, steps, 6e-4, 6e-5, warmup=80)
            opt.learning_rate = lr

            s_fw = rng.integers(0, max_fw, size=n_fw)
            s_co = rng.integers(0, max_co, size=n_co)
            xb_np = np.concatenate([
                np.stack([fw_tr[s : s + win_len] for s in s_fw]),
                np.stack([co_tr[s : s + win_len] for s in s_co]),
            ], axis=0).astype(np.int32)
            toks_arr = mx.array(xb_np)

            if sel_mode == "rho1_top50":
                ref_lg = ref_model(toks_arr[:, :seq_len]).astype(mx.float32)
                ref_ce = mx.stop_gradient(nn.losses.cross_entropy(ref_lg, toks_arr[:, 1 : seq_len + 1], reduction="none"))
                mx.eval(ref_ce)
            else:
                ref_ce = mx.zeros((batch_size, seq_len), dtype=mx.float32)

            k_run = int(rng.choice([2, 3, 4])) if stoch_loop else cfg.loop_k
            (tot_l, ce1), grads = vg(model, toks_arr, ref_ce, k_run)
            grads, gnorm = _clip_grads(grads, 1.0)
            opt.update(model, grads)
            mx.eval(model.parameters(), tot_l, ce1, gnorm)

            if (step + 1) % eval_every == 0 or (step + 1) == steps:
                toks_seen = (step + 1) * batch_size * seq_len
                fw_bpb, fw_ppl = _eval_lang_shard(model, fw_va, fw_bpt, seq_len=seq_len, max_win=32)
                wt_bpb, wt_ppl = _eval_lang_shard(model, wt_va, wt_bpt, seq_len=seq_len, max_win=32)
                curve_fw.append((toks_seen, round(fw_bpb, 5)))
                curve_wt.append((toks_seen, round(wt_bpb, 5)))
                tps = toks_seen / max(1e-3, time.time() - t0)
                print(
                    f"  [{step+1:4d}/{steps} | {toks_seen/1e6:5.1f}M tok] tr_ce1={float(ce1.item()):.3f} | "
                    f"FW_BPB={fw_bpb:.4f} (PPL={fw_ppl:.1f}) | WT2_BPB={wt_bpb:.4f} (PPL={wt_ppl:.1f}) | "
                    f"{tps/1e3:.1f}k tok/s ({time.time()-t0:.0f}s)",
                    flush=True,
                )

        final_fw, final_wt = curve_fw[-1][1], curve_wt[-1][1]
        t_fw = _interp_tokens_for_target(curve_fw, ctrl_fw)
        t_wt = _interp_tokens_for_target(curve_wt, ctrl_wt)
        eff_fw = (total_toks / t_fw) if t_fw else None
        eff_wt = (total_toks / t_wt) if t_wt else None

        # For fixed-point looped language model, ALSO check test-time K=1..6 BPB!
        tt_lang = None
        if stoch_loop:
            tt_lang = {}
            for ko in (1, 2, 3, 4, 5, 6):
                # Quick eval with loop_override
                n_win = 16
                tot_nll, tot_t = 0.0, 0
                for i in range(0, n_win, 8):
                    xs_e = np.stack([fw_va[(i + j) * seq_len : (i + j + 1) * seq_len] for j in range(8)])
                    ys_e = np.stack([fw_va[(i + j) * seq_len + 1 : (i + j + 1) * seq_len + 1] for j in range(8)])
                    lg = model(mx.array(xs_e, dtype=mx.int32), loop_override=ko).astype(mx.float32)
                    ce = nn.losses.cross_entropy(lg, mx.array(ys_e, dtype=mx.int32), reduction="sum")
                    mx.eval(ce)
                    tot_nll += float(ce.item())
                    tot_t += 8 * seq_len
                tt_lang[f"K{ko}"] = round(tot_nll / (tot_t * math.log(2.0) * fw_bpt), 4)
            print(f"  => Test-Time Language Loop Scaling (FW_BPB): {tt_lang}", flush=True)

        print(
            f"  => SUMMARY {name}: FW_BPB={final_fw:.4f} (Data-Eff vs Control = {eff_fw:.2f}x) | "
            f"WT2_BPB={final_wt:.4f} (Data-Eff = {eff_wt:.2f}x)" if (eff_fw and eff_wt) else
            f"  => SUMMARY {name}: FW_BPB={final_fw:.4f} | WT2_BPB={final_wt:.4f}",
            flush=True,
        )
        results[name] = {
            "infer_params": int(n_p - mtp_p),
            "final_fw_bpb": final_fw,
            "final_wt_bpb": final_wt,
            "data_eff_fw": round(eff_fw, 3) if eff_fw else None,
            "data_eff_wt": round(eff_wt, 3) if eff_wt else None,
            "curve_fw": curve_fw,
            "curve_wt": curve_wt,
            "test_time_lang_bpb": tt_lang,
            "wall_sec": round(time.time() - t0, 1),
        }
        (OUT_ROOT / "suite_a_v41_language.json").write_text(json.dumps(results, indent=2))

    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="both", choices=["reasoning", "language", "both"])
    p.add_argument("--reason-steps", type=int, default=800)
    p.add_argument("--lang-steps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.suite in ("reasoning", "both"):
        run_v41_reasoning(steps=args.reason_steps, seed=args.seed)
    if args.suite in ("language", "both"):
        run_v41_language(steps=args.lang_steps, seed=args.seed)
    os._exit(0)


if __name__ == "__main__":
    main()
