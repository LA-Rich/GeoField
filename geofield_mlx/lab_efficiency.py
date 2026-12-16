"""GeoField v4 Sample-Efficiency Scientific Lab (Apple M3 Ultra, $0).

Runs TWO strictly controlled iso-parameter, iso-token suites:

  Suite B (--suite reasoning, ~3 min):
    Low-Data Arithmetic & Multi-Step Reasoning Gauntlet (only 8,000 train examples!):
      - 3-digit carry addition (`384 + 579 = 963`)
      - Rate x Time multiplication (`60 mph * 2.5 hr = 150.0`)
      - 2-step chained variable algebra (`x=14; y=x+9; z=y*3 -> 69`)
      - Exact test-time loop scaling check (K=1, 2, 3, 4 loops at inference!)

  Suite A (--suite language, ~25-35 min):
    5-way Controlled Iso-Param (~43M), Iso-Token (24.6M tokens FineWeb-Edu + Cosmopedia)
    Language Modeling Sample-Efficiency Ablation:
      1) Control          : GeoField-H v3 + AdamW
      2) + Muon           : GeoField-H v3 + MuonAdamW (orthogonalized 2D matrix updates)
      3) + Looped (K=3)   : Iso-param wider core looped 3x (14 eff layers) + MuonAdamW
      4) + MTP4 + Surp    : GeoField-H v3 + Surprise-Gated Delta + MTP(k=4) + MuonAdamW
      5) GeoField v4 ALL  : Looped (K=3) + Surprise-Gated Delta + MTP(k=4) + MuonAdamW
    Measures exact Data-Efficiency Multiplier (Nx fewer tokens to hit Control's final BPB!).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map

from .model import count_mlx_params
from .muon import MuonAdamW
from .v4 import GeoFieldV4Config, GeoFieldV4MLX

DATA_V2 = Path("data/geofield_mlx")
DATA_V3 = Path("data/geofield_mlx_v3")
OUT_ROOT = Path("results/geofield_mlx/v4_lab")


def _clip_grads(grads, max_norm: float = 1.0):
    leaves = [g for _, g in tree_flatten(grads) if g is not None]
    tot_sq = mx.array(0.0, dtype=mx.float32)
    for g in leaves:
        tot_sq = tot_sq + mx.sum(g.astype(mx.float32) * g.astype(mx.float32))
    norm = mx.sqrt(tot_sq)
    scale = mx.minimum(mx.array(1.0, dtype=mx.float32), mx.array(max_norm, dtype=mx.float32) / (norm + 1e-6))
    return tree_map(lambda g: g * scale.astype(g.dtype), grads), norm


def _cosine_lr(step: int, total: int, peak: float, min_lr: float, warmup: int) -> float:
    if step < warmup:
        return peak * (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (peak - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))


def _eval_lang_shard(model: GeoFieldV4MLX, arr: np.ndarray, bpt: float, seq_len: int = 512, max_win: int = 40) -> tuple[float, float]:
    n_win = min(max_win, (len(arr) - 1) // seq_len)
    tot_nll = 0.0
    tot_toks = 0
    for i in range(0, n_win, 8):
        bs = min(8, n_win - i)
        xs = np.stack([arr[(i + j) * seq_len : (i + j + 1) * seq_len] for j in range(bs)])
        ys = np.stack([arr[(i + j) * seq_len + 1 : (i + j + 1) * seq_len + 1] for j in range(bs)])
        lg = model(mx.array(xs, dtype=mx.int32)).astype(mx.float32)
        ce = nn.losses.cross_entropy(lg, mx.array(ys, dtype=mx.int32), reduction="sum")
        mx.eval(ce)
        tot_nll += float(ce.item())
        tot_toks += bs * seq_len
    avg_nll = tot_nll / max(1, tot_toks)
    bpb = avg_nll / (math.log(2.0) * bpt)
    ppl = math.exp(min(20.0, avg_nll))
    return bpb, ppl


def _interp_tokens_for_target(curve: list[tuple[int, float]], target_bpb: float) -> float | None:
    """Linearly interpolate exact tokens needed to reach `target_bpb`."""
    for i in range(len(curve)):
        toks, bpb = curve[i]
        if bpb <= target_bpb:
            if i == 0:
                return float(toks)
            t0, b0 = curve[i - 1]
            if abs(b0 - bpb) < 1e-9:
                return float(toks)
            frac = (b0 - target_bpb) / (b0 - bpb)
            return t0 + frac * (toks - t0)
    return None


# ==============================================================================
# SUITE B: Low-Data Arithmetic & Multi-Step Reasoning Sample-Efficiency Gauntlet
# ==============================================================================

CHARS = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ +-*=;.,:?/\n()"
C2I = {c: i + 2 for i, c in enumerate(CHARS)}  # 0=PAD, 1=EOS
I2C = {i + 2: c for i, c in enumerate(CHARS)}
VOCAB_R = len(CHARS) + 4


def _enc_r(s: str) -> list[int]:
    return [C2I.get(c, 2) for c in s]


def _dec_r(ids: list[int]) -> str:
    out = []
    for t in ids:
        if t == 1:
            break
        if t in I2C:
            out.append(I2C[t])
    return "".join(out)


def _gen_reasoning_dataset(n_train: int = 8000, n_test: int = 600, seed: int = 42):
    """Disjoint low-data algorithmic & arithmetic reasoning dataset."""
    rng = random.Random(seed)
    seen_prompts: set[str] = set()

    def make_one(task: int):
        for _ in range(50):
            if task == 0:
                # 3-digit carry addition
                a, b = rng.randint(100, 999), rng.randint(100, 999)
                p = f"ADD: {a} + {b} ="
                ans = f" {a + b}"
            elif task == 1:
                # Rate * half-hour time (exact 60 * 2.5 = 150 pattern!)
                spd = rng.randint(12, 98) * 2
                half_hrs = rng.randint(3, 19)  # 1.5 to 9.5 hours
                t_str = f"{half_hrs // 2}.5" if (half_hrs % 2 == 1) else f"{half_hrs // 2}.0"
                dist = (spd * half_hrs) // 2
                p = f"DIST: {spd} mph * {t_str} hr ="
                ans = f" {dist}"
            else:
                # 2-step chained algebra
                x = rng.randint(5, 45)
                d = rng.randint(3, 35)
                m = rng.randint(2, 9)
                y = x + d
                z = y * m
                p = f"CHAIN: x={x}; y=x+{d}; z=y*{m}; z ="
                ans = f" {z}"
            if p not in seen_prompts:
                seen_prompts.add(p)
                return task, p, ans
        return task, p, ans

    train_data = [make_one(i % 3) for i in range(n_train)]
    test_data = [make_one(i % 3) for i in range(n_test)]
    return train_data, test_data


def run_reasoning_suite(steps: int = 800, seed: int = 42):
    print("\n========================================================================")
    print("  SUITE B: Low-Data Arithmetic & Multi-Step Reasoning (8,000 train ex!)")
    print("========================================================================", flush=True)
    train_data, test_data = _gen_reasoning_dataset(n_train=8000, n_test=600, seed=seed)
    max_len = 52

    def pack(items):
        xs = np.zeros((len(items), max_len), dtype=np.int32)
        ms = np.zeros((len(items), max_len), dtype=np.float32)
        for i, (_, pr, ans) in enumerate(items):
            p_ids = _enc_r(pr)
            a_ids = _enc_r(ans) + [1]
            full = (p_ids + a_ids)[:max_len]
            xs[i, : len(full)] = full
            # Loss strictly on answer tokens (after prompt!)
            st = len(p_ids)
            end = min(len(full), max_len)
            if end > st:
                ms[i, st:end] = 1.0
        return xs, ms

    tr_x, tr_m = pack(train_data)
    variants = [
        (
            "1_control_v3_adamw",
            GeoFieldV4Config(vocab_size=VOCAB_R, d_model=192, n_layers=6, n_heads=4, d_key=8, d_val=48, d_ff=512, swa_every=3, swa_window=64, loop_k=1, mtp_k=1, surprise_gate=False),
            "adamw", 1.5e-3,
        ),
        (
            "2_muon_v3",
            GeoFieldV4Config(vocab_size=VOCAB_R, d_model=192, n_layers=6, n_heads=4, d_key=8, d_val=48, d_ff=512, swa_every=3, swa_window=64, loop_k=1, mtp_k=1, surprise_gate=False),
            "muon", 1.2e-3,
        ),
        (
            "3_looped_k3_muon",
            # Iso-param: 1 prelude + 2 core (looped K=3 -> 8 eff layers!) + 1 coda, wider D=224, d_ff=640
            GeoFieldV4Config(vocab_size=VOCAB_R, d_model=224, n_core=2, n_heads=4, d_key=8, d_val=56, d_ff=640, swa_every=2, swa_window=64, loop_k=3, mtp_k=1, surprise_gate=False),
            "muon", 1.2e-3,
        ),
        (
            "4_v4_all_loop_surp_mtp",
            GeoFieldV4Config(vocab_size=VOCAB_R, d_model=224, n_core=2, n_heads=4, d_key=8, d_val=56, d_ff=640, swa_every=2, swa_window=64, loop_k=3, mtp_k=3, mtp_weight=0.35, surprise_gate=True),
            "muon", 1.2e-3,
        ),
    ]

    summary = {}
    for name, cfg, opt_kind, peak_lr in variants:
        mx.random.seed(seed)
        model = GeoFieldV4MLX(cfg)
        model.set_dtype(mx.bfloat16)
        mx.eval(model.parameters())
        n_p = count_mlx_params(model)
        # Inference params exclude MTP heads
        mtp_p = sum(v.size for k, v in tree_flatten(model.parameters()) if "mtp_heads" in k)
        print(f"\n--- {name} | infer_params={(n_p - mtp_p)/1e6:.2f}M (total={n_p/1e6:.2f}M) | opt={opt_kind} ---", flush=True)

        opt = MuonAdamW(learning_rate=peak_lr, muon_lr_mult=3.5, weight_decay=0.02) if opt_kind == "muon" else optim.AdamW(learning_rate=peak_lr, betas=[0.9, 0.95], weight_decay=0.02)

        def loss_fn(m, xb, mb):
            K_mtp = m.cfg.mtp_k
            T = xb.shape[1] - K_mtp
            h = m.hidden_states(xb[:, :T])
            lg1 = m.logits_from_hidden(h).astype(mx.float32)
            ce1 = nn.losses.cross_entropy(lg1, xb[:, 1 : T + 1], reduction="none")
            m1 = mb[:, 1 : T + 1]
            l1 = mx.sum(ce1 * m1) / mx.maximum(mx.sum(m1), 1.0)
            if K_mtp <= 1:
                return l1
            tot = l1
            hk = h
            for off, hd in enumerate(m.mtp_heads, start=2):
                hk = hd(hk)
                lgk = m.logits_from_hidden(m.norm_f(hk)).astype(mx.float32)
                cek = nn.losses.cross_entropy(lgk, xb[:, off : T + off], reduction="none")
                mk = mb[:, off : T + off]
                tot = tot + (m.cfg.mtp_weight / (K_mtp - 1)) * (mx.sum(cek * mk) / mx.maximum(mx.sum(mk), 1.0))
            return tot

        vg = nn.value_and_grad(model, loss_fn)
        rng = np.random.default_rng(seed)
        t0 = time.time()
        bs = 64
        for step in range(steps):
            lr = _cosine_lr(step, steps, peak_lr, peak_lr * 0.05, warmup=40)
            opt.learning_rate = lr
            idx = rng.integers(0, len(tr_x), size=bs)
            loss, grads = vg(model, mx.array(tr_x[idx]), mx.array(tr_m[idx]))
            grads, _ = _clip_grads(grads, 1.0)
            opt.update(model, grads)
            mx.eval(model.parameters(), loss)
            if (step + 1) in (200, 400, 800):
                print(f"  step {step+1:4d}/{steps}: ans_loss={float(loss.item()):.4f} ({time.time()-t0:.1f}s)", flush=True)

        # Evaluate exact held-out string accuracy (per task + test-time loop scaling!)
        def eval_exact(loop_ov=None):
            hits = [0, 0, 0]
            tots = [0, 0, 0]
            # Batch-greedy decode up to 10 answer chars
            for b0 in range(0, len(test_data), 64):
                sub = test_data[b0 : b0 + 64]
                for task, pr, gold in sub:
                    ids = _enc_r(pr)
                    gen = []
                    for _ in range(10):
                        lg = model(mx.array([ids + gen], dtype=mx.int32), loop_override=loop_ov)[0, -1, :]
                        nxt = int(mx.argmax(lg).item())
                        if nxt == 1:
                            break
                        gen.append(nxt)
                    pred = _dec_r(gen).strip()
                    tots[task] += 1
                    if pred == gold.strip():
                        hits[task] += 1
            accs = [100.0 * hits[i] / max(1, tots[i]) for i in range(3)]
            overall = 100.0 * sum(hits) / max(1, sum(tots))
            return overall, accs

        ov, accs = eval_exact(None)
        print(f"  => HELD-OUT EXACT ACC (n=600): Overall={ov:.1f}% | ADD={accs[0]:.1f}% | DIST(60*2.5)={accs[1]:.1f}% | CHAIN={accs[2]:.1f}%", flush=True)
        entry = {"infer_params": int(n_p - mtp_p), "overall_acc": round(ov, 2), "add_acc": round(accs[0], 2), "dist_acc": round(accs[1], 2), "chain_acc": round(accs[2], 2)}

        if cfg.loop_k > 1:
            tt = {}
            for ko in (1, 2, 3, 4):
                o_k, _ = eval_exact(loop_ov=ko)
                tt[f"K{ko}"] = round(o_k, 2)
            print(f"  => Test-Time Loop Scaling (zero extra params!): {tt}", flush=True)
            entry["test_time_loops"] = tt
        summary[name] = entry

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "suite_b_reasoning.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved Suite B results to {OUT_ROOT / 'suite_b_reasoning.json'}", flush=True)
    return summary


# ==============================================================================
# SUITE A: 5-Way Iso-Param, Iso-Token Language Sample-Efficiency Lab (~43M)
# ==============================================================================

def run_language_suite(steps: int = 1000, batch_size: int = 32, seq_len: int = 512, eval_every: int = 200, seed: int = 42):
    print("\n========================================================================")
    print(f"  SUITE A: 5-Way Iso-Param Language Sample-Efficiency ({steps} steps = {steps*batch_size*seq_len/1e6:.1f}M toks)")
    print("========================================================================", flush=True)
    fw_tr = np.memmap(DATA_V3 / "train_fw_edu.bin", dtype=np.uint16, mode="r")
    co_tr = np.memmap(DATA_V3 / "train_cosmo.bin", dtype=np.uint16, mode="r")
    fw_va = np.fromfile(DATA_V3 / "val_fw_edu.bin", dtype=np.uint16)
    wt_va = np.fromfile(DATA_V2 / "val_wikitext2.bin", dtype=np.uint16)
    fw_bpt = json.loads((DATA_V3 / "val_fw_edu.json").read_text())["bytes_per_tok"]
    wt_bpt = json.loads((DATA_V2 / "val_wikitext2.json").read_text())["bytes_per_tok"]

    # Iso-param (~43M inference params) across ALL 5 runs!
    variants = [
        (
            "1_control_v3_adamw",
            GeoFieldV4Config(vocab_size=32000, d_model=512, n_layers=12, n_heads=8, d_key=8, d_val=64, d_ff=1408, swa_every=4, swa_window=256, loop_k=1, mtp_k=1, surprise_gate=False),
            "adamw", 8e-4,
        ),
        (
            "2_muon_v3",
            GeoFieldV4Config(vocab_size=32000, d_model=512, n_layers=12, n_heads=8, d_key=8, d_val=64, d_ff=1408, swa_every=4, swa_window=256, loop_k=1, mtp_k=1, surprise_gate=False),
            "muon", 6e-4,
        ),
        (
            "3_looped_k3_muon",
            # 1 prelude + 4 core (looped K=3 -> 14 eff layers!) + 1 coda; D=640, H=10, d_ff=1792 -> ~43.5M params!
            GeoFieldV4Config(vocab_size=32000, d_model=640, n_core=4, n_heads=10, d_key=8, d_val=64, d_ff=1792, swa_every=4, swa_window=256, loop_k=3, mtp_k=1, surprise_gate=False),
            "muon", 6e-4,
        ),
        (
            "4_mtp4_surp_muon",
            GeoFieldV4Config(vocab_size=32000, d_model=512, n_layers=12, n_heads=8, d_key=8, d_val=64, d_ff=1408, swa_every=4, swa_window=256, loop_k=1, mtp_k=4, mtp_weight=0.35, surprise_gate=True),
            "muon", 6e-4,
        ),
        (
            "5_geofield_v4_all",
            GeoFieldV4Config(vocab_size=32000, d_model=640, n_core=4, n_heads=10, d_key=8, d_val=64, d_ff=1792, swa_every=4, swa_window=256, loop_k=3, mtp_k=4, mtp_weight=0.35, surprise_gate=True),
            "muon", 6e-4,
        ),
    ]

    results = {}
    control_final_fw_bpb = None
    control_final_wt_bpb = None

    for name, cfg, opt_kind, peak_lr in variants:
        mx.random.seed(seed)
        model = GeoFieldV4MLX(cfg)
        model.set_dtype(mx.bfloat16)
        mx.eval(model.parameters())
        n_p = count_mlx_params(model)
        mtp_p = sum(v.size for k, v in tree_flatten(model.parameters()) if "mtp_heads" in k)
        print(f"\n--- {name} | infer_params={(n_p - mtp_p)/1e6:.2f}M (total={n_p/1e6:.2f}M) | opt={opt_kind} ---", flush=True)

        opt = MuonAdamW(learning_rate=peak_lr, muon_lr_mult=4.0, weight_decay=0.1) if opt_kind == "muon" else optim.AdamW(learning_rate=peak_lr, betas=[0.9, 0.95], weight_decay=0.1)

        def loss_fn(m, toks):
            return m.training_loss(toks)

        vg = nn.value_and_grad(model, loss_fn)
        rng = np.random.default_rng(seed)  # IDENTICAL token stream for every single variant!
        t0 = time.time()
        curve_fw = []
        curve_wt = []

        win_len = seq_len + cfg.mtp_k
        max_fw = len(fw_tr) - win_len - 2
        max_co = len(co_tr) - win_len - 2
        n_fw = (batch_size * 3) // 4
        n_co = batch_size - n_fw

        for step in range(steps):
            lr = _cosine_lr(step, steps, peak_lr, peak_lr * 0.1, warmup=80)
            opt.learning_rate = lr

            s_fw = rng.integers(0, max_fw, size=n_fw)
            s_co = rng.integers(0, max_co, size=n_co)
            xb = np.concatenate([
                np.stack([fw_tr[s : s + win_len] for s in s_fw]),
                np.stack([co_tr[s : s + win_len] for s in s_co]),
            ], axis=0).astype(np.int32)

            (tot_loss, ce1), grads = vg(model, mx.array(xb))
            grads, gnorm = _clip_grads(grads, 1.0)
            opt.update(model, grads)
            mx.eval(model.parameters(), tot_loss, ce1, gnorm)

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

        final_fw = curve_fw[-1][1]
        final_wt = curve_wt[-1][1]
        total_toks = steps * batch_size * seq_len
        if control_final_fw_bpb is None:
            control_final_fw_bpb = final_fw
            control_final_wt_bpb = final_wt
            eff_fw = 1.0
            eff_wt = 1.0
        else:
            t_fw = _interp_tokens_for_target(curve_fw, control_final_fw_bpb)
            t_wt = _interp_tokens_for_target(curve_wt, control_final_wt_bpb)
            eff_fw = (total_toks / t_fw) if t_fw else None
            eff_wt = (total_toks / t_wt) if t_wt else None

        print(
            f"  => SUMMARY {name}: Final FW_BPB={final_fw:.4f} (Data-Eff vs Control = {eff_fw:.2f}x) | "
            f"WT2_BPB={final_wt:.4f} (Data-Eff = {eff_wt:.2f}x)" if (eff_fw and eff_wt) else
            f"  => SUMMARY {name}: Final FW_BPB={final_fw:.4f} | WT2_BPB={final_wt:.4f}",
            flush=True,
        )
        results[name] = {
            "infer_params": int(n_p - mtp_p),
            "total_params": int(n_p),
            "final_fw_bpb": final_fw,
            "final_wt_bpb": final_wt,
            "data_eff_fw": round(eff_fw, 3) if eff_fw else None,
            "data_eff_wt": round(eff_wt, 3) if eff_wt else None,
            "curve_fw": curve_fw,
            "curve_wt": curve_wt,
            "wall_sec": round(time.time() - t0, 1),
        }
        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        (OUT_ROOT / "suite_a_language.json").write_text(json.dumps(results, indent=2))

    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="both", choices=["reasoning", "language", "both"])
    p.add_argument("--lang-steps", type=int, default=1500)
    p.add_argument("--reason-steps", type=int, default=800)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.suite in ("reasoning", "both"):
        run_reasoning_suite(steps=args.reason_steps, seed=args.seed)
    if args.suite in ("language", "both"):
        run_language_suite(steps=args.lang_steps, seed=args.seed)
    os._exit(0)


if __name__ == "__main__":
    main()
