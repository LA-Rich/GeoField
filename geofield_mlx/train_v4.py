"""Resumable WSD Pretrainer, Context-Extension Annealer & Chat SFT for GeoField-H v4 (MLX).

Combines all 4 empirically proven GeoField v4 sample-efficiency breakthroughs:
  1. MuonAdamW (Newton-Schulz orthogonalized 2D matrix updates)
  2. Surprise-Gated Exact-O(d) Householder-Delta (fused Metal register kernel)
  3. Looped Recursive-Depth GeoField (K=3 shared geometric core -> 14 eff layers!)
  4. Multi-Token Prediction (MTP-4 during pretrain, dropped cleanly for inference/SFT!)

Saves safetensors checkpoints + MuonAdamW optimizer state to local SSD so runs survive
restarts seamlessly with `--resume`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
import time
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map, tree_unflatten
import sentencepiece as sp

from .muon import MuonAdamW
from .v4 import GeoFieldV4Config, GeoFieldV4MLX

DATA_V2 = Path("data/geofield_mlx")
DATA_V3 = Path("data/geofield_mlx_v3")
TOK_PATH = Path("data/weight_rings/tokenizer.model")


def _clip_grads(grads, max_norm: float = 1.0):
    leaves = [g for _, g in tree_flatten(grads) if g is not None]
    tot_sq = mx.array(0.0, dtype=mx.float32)
    for g in leaves:
        tot_sq = tot_sq + mx.sum(g.astype(mx.float32) * g.astype(mx.float32))
    norm = mx.sqrt(tot_sq)
    scale = mx.minimum(mx.array(1.0, dtype=mx.float32), mx.array(max_norm, dtype=mx.float32) / (norm + 1e-6))
    return tree_map(lambda g: g * scale.astype(g.dtype), grads), norm


def _wsd_lr(step: int, total: int, peak: float, min_lr: float, warmup: int, decay_frac: float = 0.15) -> float:
    if step < warmup:
        return peak * (step + 1) / max(1, warmup)
    decay_steps = max(1, int(total * decay_frac))
    stable_end = max(warmup, total - decay_steps)
    if step < stable_end:
        return peak
    prog = (step - stable_end) / max(1, decay_steps)
    return min_lr + 0.5 * (peak - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))


def _eval_shard(model: GeoFieldV4MLX, arr: np.ndarray, bpt: float, seq_len: int = 512, max_win: int = 32) -> tuple[float, float]:
    n_win = min(max_win, (len(arr) - 1) // seq_len)
    tot_nll, tot_toks = 0.0, 0
    bs_max = 8 if seq_len <= 512 else 4
    for i in range(0, n_win, bs_max):
        bs = min(bs_max, n_win - i)
        xs = np.stack([arr[(i + j) * seq_len : (i + j + 1) * seq_len] for j in range(bs)])
        ys = np.stack([arr[(i + j) * seq_len + 1 : (i + j + 1) * seq_len + 1] for j in range(bs)])
        lg = model(mx.array(xs, dtype=mx.int32)).astype(mx.float32)
        ce = nn.losses.cross_entropy(lg, mx.array(ys, dtype=mx.int32), reduction="sum")
        mx.eval(ce)
        tot_nll += float(ce.item())
        tot_toks += bs * seq_len
    avg = tot_nll / max(1, tot_toks)
    return avg / (math.log(2.0) * bpt), math.exp(min(20.0, avg))


def _sample_stream(model: GeoFieldV4MLX, tok, prompt: str, max_new: int = 48) -> str:
    ids = [tok.bos_id()] + tok.encode(prompt)
    cache = model.init_cache(batch_size=1, dtype=mx.bfloat16)
    lg = None
    for tid in ids:
        lg, cache = model.step(mx.array([[tid]], dtype=mx.int32), cache)
    mx.eval(lg)
    gen = []
    for _ in range(max_new):
        nxt = int(mx.argmax(lg[0]).item())
        if nxt == tok.eos_id():
            break
        gen.append(nxt)
        lg, cache = model.step(mx.array([[nxt]], dtype=mx.int32), cache)
        mx.eval(lg)
    return (prompt + tok.decode(gen)).replace("\n", " \\n ")


def _save_opt_state(opt: MuonAdamW, path: Path):
    flat = {}
    for pname, st in opt.state.items():
        for k, v in st.items():
            flat[f"{pname}::{k}"] = v
    mx.save_safetensors(str(path), flat)


def _load_opt_state(opt: MuonAdamW, path: Path, step_count: int):
    flat = mx.load(str(path))
    opt.state = {}
    for fk, v in flat.items():
        pname, k = fk.rsplit("::", 1)
        opt.state.setdefault(pname, {})[k] = v
    opt.step_count = step_count


def run_pretrain(args):
    out_dir = Path("results/geofield_mlx") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = sp.SentencePieceProcessor(model_file=str(TOK_PATH))

    fw_tr = np.memmap(DATA_V3 / "train_fw_edu.bin", dtype=np.uint16, mode="r")
    co_tr = np.memmap(DATA_V3 / "train_cosmo.bin", dtype=np.uint16, mode="r")
    py_tr = np.memmap(DATA_V3 / "train_python.bin", dtype=np.uint16, mode="r")
    fw_va = np.fromfile(DATA_V3 / "val_fw_edu.bin", dtype=np.uint16)
    wt_va = np.fromfile(DATA_V2 / "val_wikitext2.bin", dtype=np.uint16)
    ts_va = np.fromfile(DATA_V2 / "val_tinystories.bin", dtype=np.uint16)
    fw_bpt = json.loads((DATA_V3 / "val_fw_edu.json").read_text())["bytes_per_tok"]
    wt_bpt = json.loads((DATA_V2 / "val_wikitext2.json").read_text())["bytes_per_tok"]
    ts_bpt = json.loads((DATA_V2 / "val_tinystories.json").read_text())["bytes_per_tok"]

    opt_path = out_dir / "opt_state.safetensors"
    start_step = 0
    best_fw = 99.0

    if args.resume and (out_dir / "model.safetensors").exists():
        model, meta = GeoFieldV4MLX.load(out_dir)
        cfg = model.cfg
        start_step = int(meta.get("step", 0))
        best_fw = float(meta.get("best_fw_bpb", 99.0))
        print(f"Resumed {args.name} from step {start_step} (best_fw_bpb={best_fw:.4f})", flush=True)
    elif args.init_from:
        src = Path("results/geofield_mlx") / args.init_from
        model, _ = GeoFieldV4MLX.load(src)
        cfg = model.cfg
        print(f"Initialized {args.name} from {src}", flush=True)
    else:
        mx.random.seed(args.seed)
        cfg = GeoFieldV4Config(
            vocab_size=32000,
            d_model=args.d_model,
            n_layers=args.layers,
            n_core=args.n_core,
            loop_k=args.loop_k,
            n_heads=args.heads,
            d_key=args.d_key,
            d_val=args.d_model // args.heads,
            d_ff=args.d_ff,
            swa_every=args.swa_every,
            swa_window=args.swa_window,
            rot_deadzone=args.rot_deadzone,
            surprise_gate=not args.no_surprise,
            mtp_k=args.mtp_k,
            mtp_weight=0.35,
        )
        model = GeoFieldV4MLX(cfg)
        model.set_dtype(mx.bfloat16)
        mx.eval(model.parameters())

    opt = MuonAdamW(learning_rate=args.lr, muon_lr_mult=4.0, weight_decay=0.1)
    if args.resume and start_step > 0 and opt_path.exists():
        _load_opt_state(opt, opt_path, start_step)
        print("  Restored MuonAdamW optimizer state!", flush=True)

    tot_p = sum(v.size for _, v in tree_flatten(model.parameters()))
    mtp_p = sum(v.size for k, v in tree_flatten(model.parameters()) if "mtp_heads" in k)
    eff_L = (1 + cfg.n_core * cfg.loop_k + 1) if cfg.loop_k > 1 else cfg.n_layers
    toks_per_step = args.batch_size * args.grad_acc * args.seq_len
    print(
        f"=== GEOFIELD-H v4 WSD PRETRAIN: {args.name} ===\n"
        f"  Infer params={(tot_p - mtp_p)/1e6:.2f}M (total={tot_p/1e6:.2f}M) | D={cfg.d_model} H={cfg.n_heads} "
        f"d_ff={cfg.d_ff} loop_k={cfg.loop_k} (eff_L={eff_L}) | surprise={cfg.surprise_gate} mtp_k={cfg.mtp_k}\n"
        f"  Constant O(1) state={model.state_bytes_bf16()/1e6:.2f} MB | {args.steps} steps x {toks_per_step:,} tok = {args.steps*toks_per_step/1e6:.1f}M tokens",
        flush=True,
    )

    vg = nn.value_and_grad(model, lambda m, x: m.training_loss(x))
    rng = np.random.default_rng(args.seed + start_step)
    win_len = args.seq_len + cfg.mtp_k
    n_fw = int(args.batch_size * 0.55)
    n_co = int(args.batch_size * 0.32)
    n_py = args.batch_size - n_fw - n_co
    max_fw, max_co, max_py = len(fw_tr) - win_len - 2, len(co_tr) - win_len - 2, len(py_tr) - win_len - 2

    t0 = time.time()
    for step in range(start_step, args.steps):
        lr = _wsd_lr(step, args.steps, args.lr, args.lr * 0.1, warmup=min(300, args.steps // 10))
        opt.learning_rate = lr

        acc_g = None
        acc_ce = 0.0
        for _ in range(args.grad_acc):
            parts = [
                np.stack([fw_tr[s : s + win_len] for s in rng.integers(0, max_fw, size=n_fw)]),
                np.stack([co_tr[s : s + win_len] for s in rng.integers(0, max_co, size=n_co)]),
            ]
            if n_py > 0:
                parts.append(np.stack([py_tr[s : s + win_len] for s in rng.integers(0, max_py, size=n_py)]))
            xb = mx.array(np.concatenate(parts, axis=0).astype(np.int32))
            (tot_l, ce1), grads = vg(model, xb)
            acc_g = grads if acc_g is None else tree_map(lambda a, b: a + b, acc_g, grads)
            mx.eval(acc_g, tot_l, ce1)
            acc_ce += float(ce1.item())

        if args.grad_acc > 1:
            inv = 1.0 / args.grad_acc
            acc_g = tree_map(lambda g: g * inv, acc_g)
            acc_ce *= inv

        acc_g, gnorm = _clip_grads(acc_g, 1.0)
        opt.update(model, acc_g)
        mx.eval(model.parameters(), gnorm)

        if (step + 1) % args.log_every == 0 or step == start_step or (step + 1) == args.steps:
            dt = time.time() - t0
            steps_run = (step + 1) - start_step
            tps = (steps_run * toks_per_step) / max(1e-3, dt)
            fw_bpb, fw_ppl = _eval_shard(model, fw_va, fw_bpt, seq_len=min(512, args.seq_len), max_win=24)
            wt_bpb, wt_ppl = _eval_shard(model, wt_va, wt_bpt, seq_len=min(512, args.seq_len), max_win=24)
            ts_bpb, ts_ppl = _eval_shard(model, ts_va, ts_bpt, seq_len=256, max_win=24)
            best_fw = min(best_fw, fw_bpb)
            print(
                f"  step {step+1:5d}/{args.steps} ({(step+1)*toks_per_step/1e6:5.1f}M tok | {tps/1e3:.2f}k tok/s | lr={lr:.2e}) "
                f"tr_ce={acc_ce:.3f} | FW={fw_bpb:.4f} ({fw_ppl:.1f}) | WT2={wt_bpb:.4f} ({wt_ppl:.1f}) | TS={ts_bpb:.4f} ({ts_ppl:.1f})",
                flush=True,
            )

        if (step + 1) % args.save_every == 0 or (step + 1) == args.steps:
            sample = _sample_stream(model, tok, "In physics, the laws of thermodynamics explain that", max_new=44)
            print(f"    [ckpt @ {step+1}] Sample: {sample}", flush=True)
            meta = {
                "step": step + 1,
                "tokens_seen": int((step + 1) * toks_per_step),
                "best_fw_bpb": best_fw,
                "infer_params": int(tot_p - mtp_p),
            }
            model.save(out_dir, meta=meta, drop_mtp=False)
            _save_opt_state(opt, opt_path)


def run_sft(args):
    base_dir = Path("results/geofield_mlx") / args.base_name
    out_dir = Path("results/geofield_mlx") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = sp.SentencePieceProcessor(model_file=str(TOK_PATH))
    bos, eos = tok.bos_id(), tok.eos_id()

    model, base_meta = GeoFieldV4MLX.load(base_dir)
    # Drop MTP heads during SFT & inference so saved chat model is lean & fast!
    model.cfg.mtp_k = 1
    if hasattr(model, "mtp_heads"):
        delattr(model, "mtp_heads")

    print(f"=== GEOFIELD-H v4 CHAT SFT: {args.base_name} -> {args.name} ({args.steps} steps) ===", flush=True)
    convos = []
    with (DATA_V3 / "sft_smoltalk.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            try:
                msgs = json.loads(line).get("messages") or []
                if len(msgs) >= 2:
                    convos.append(msgs)
            except Exception:
                continue
    print(f"  Loaded {len(convos):,} SmolTalk multi-turn conversations", flush=True)

    opt = MuonAdamW(learning_rate=args.lr, muon_lr_mult=1.5, weight_decay=0.02)

    def sft_loss(m, xb, yb, mb):
        lg = m(xb).astype(mx.float32)
        ce = nn.losses.cross_entropy(lg, yb, reduction="none")
        return mx.sum(ce * mb) / mx.maximum(mx.sum(mb), 1.0)

    vg = nn.value_and_grad(model, sft_loss)
    rng = np.random.default_rng(args.seed)
    T = args.seq_len
    t0 = time.time()

    for step in range(args.steps):
        lr = _wsd_lr(step, args.steps, args.lr, args.lr * 0.1, warmup=min(60, args.steps // 10), decay_frac=0.35)
        opt.learning_rate = lr

        xs = np.full((args.batch_size, T), eos, dtype=np.int32)
        ys = np.zeros((args.batch_size, T), dtype=np.int32)
        ms = np.zeros((args.batch_size, T), dtype=np.float32)

        for bi in range(args.batch_size):
            msgs = convos[int(rng.integers(0, len(convos)))]
            ids = [bos]
            msk = [0.0]
            for turn in msgs:
                role = turn.get("role", "user")
                txt = (turn.get("content") or "").strip()
                if not txt:
                    continue
                if role == "user":
                    seg = tok.encode(f"User: {txt}\nAssistant: ")
                    ids.extend(seg)
                    msk.extend([0.0] * len(seg))
                elif role == "assistant":
                    seg = tok.encode(txt) + [eos]
                    ids.extend(seg)
                    msk.extend([1.0] * len(seg))
            if len(ids) < 8:
                continue
            L = min(len(ids) - 1, T)
            xs[bi, :L] = ids[:L]
            ys[bi, :L] = ids[1 : L + 1]
            ms[bi, :L] = msk[1 : L + 1]

        loss, grads = vg(model, mx.array(xs), mx.array(ys), mx.array(ms))
        grads, gnorm = _clip_grads(grads, 1.0)
        opt.update(model, grads)
        mx.eval(model.parameters(), loss, gnorm)

        if (step + 1) % args.log_every == 0 or step == 0 or (step + 1) == args.steps:
            print(f"  [SFT {step+1:4d}/{args.steps}] loss={float(loss.item()):.4f} gnorm={float(gnorm.item()):.2f} lr={lr:.2e} ({time.time()-t0:.0f}s)", flush=True)

    sample = _sample_stream(model, tok, "User: Explain why the sky is blue.\nAssistant: ", max_new=64)
    print(f"  Final Chat Sample: {sample}", flush=True)
    model.save(out_dir, meta={"stage": "chat_sft", "base": args.base_name, "steps": args.steps}, drop_mtp=True)
    print(f"Saved GeoField-H v4 Chat model to {out_dir}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="pretrain", choices=["pretrain", "sft"])
    p.add_argument("--name", required=True)
    p.add_argument("--init-from", default="")
    p.add_argument("--base-name", default="")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--d-model", type=int, default=896)
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--n-core", type=int, default=4)
    p.add_argument("--loop-k", type=int, default=3)
    p.add_argument("--heads", type=int, default=14)
    p.add_argument("--d-key", type=int, default=8)
    p.add_argument("--d-ff", type=int, default=2560)
    p.add_argument("--swa-every", type=int, default=4)
    p.add_argument("--swa-window", type=int, default=256)
    p.add_argument("--rot-deadzone", type=float, default=0.05)
    p.add_argument("--no-surprise", action="store_true")
    p.add_argument("--mtp-k", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-acc", type=int, default=1)
    p.add_argument("--steps", type=int, default=12200)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--log-every", type=int, default=250)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.mode == "pretrain":
        run_pretrain(args)
    else:
        run_sft(args)
    os._exit(0)


if __name__ == "__main__":
    main()
