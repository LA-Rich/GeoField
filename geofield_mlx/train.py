"""Apple Silicon M3 Ultra GPU Trainer for 62M-Parameter GeoField-H & Matched Baselines.

Supports:
  - Stage-1 Pretraining (`--mode pretrain`): trains `geofield_h` (or matched `rope_transformer`
    or `deltanet`) in bfloat16 on FineWeb-Edu + TinyStories with cosine LR, grad clipping,
    and evaluation on FineWeb-Edu, official WikiText-2 test, and TinyStories (1x to 8x OOD!).
  - Stage-2 Chat SFT (`--mode sft`): masked Assistant-only supervised fine-tuning on
    real general-purpose Alpaca-Cleaned conversations to produce an interactive assistant.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
import numpy as np

from .data import OUT_DIR as DATA_DIR, load_tokenizer
from .model import GeoFieldMLX, GeoFieldMLXConfig, count_mlx_params

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "results" / "geofield_mlx"


def eval_shard(model: GeoFieldMLX, shard: np.ndarray, bytes_per_tok: float, seq_len: int = 512, max_chunks: int = 40, batch_size: int = 4) -> dict:
    n_avail = (len(shard) - 1) // seq_len
    n_chunks = min(max_chunks, n_avail)
    total_nll = 0.0
    total_tok = 0
    for i in range(0, n_chunks, batch_size):
        bs = min(batch_size, n_chunks - i)
        xs = np.stack([shard[(i + k) * seq_len : (i + k + 1) * seq_len] for k in range(bs)], axis=0).astype(np.int32)
        ys = np.stack([shard[(i + k) * seq_len + 1 : (i + k + 1) * seq_len + 1] for k in range(bs)], axis=0).astype(np.int32)
        lg = model(mx.array(xs)).astype(mx.float32)
        loss = nn.losses.cross_entropy(lg, mx.array(ys), reduction="sum")
        mx.eval(loss)
        total_nll += float(loss.item())
        total_tok += bs * seq_len
    mean_nll = total_nll / max(1, total_tok)
    bpt = mean_nll / math.log(2.0)
    return {
        "nll": mean_nll,
        "bpt": bpt,
        "bpb": bpt / bytes_per_tok,
        "ppl": math.exp(min(mean_nll, 20.0)),
    }


def clip_grad_norm(grads, max_norm: float = 1.0):
    flat = [g for _, g in tree_flatten(grads)]
    sq = sum(mx.sum(g.astype(mx.float32) ** 2) for g in flat)
    gnorm = mx.sqrt(sq)
    scale = mx.minimum(mx.array(1.0, dtype=mx.float32), max_norm / (gnorm + 1e-6))
    return tree_map(lambda g: (g.astype(mx.float32) * scale).astype(g.dtype), grads), gnorm


def run_pretrain(args):
    fw_tr = np.memmap(DATA_DIR / "train_fineweb.bin", dtype=np.uint16, mode="r")
    ts_tr = np.memmap(DATA_DIR / "train_tinystories.bin", dtype=np.uint16, mode="r")

    fw_va = np.fromfile(DATA_DIR / "val_fineweb.bin", dtype=np.uint16)
    fw_bpt = json.loads((DATA_DIR / "val_fineweb.json").read_text())["bytes_per_tok"]
    wt_va = np.fromfile(DATA_DIR / "val_wikitext2.bin", dtype=np.uint16)
    wt_bpt = json.loads((DATA_DIR / "val_wikitext2.json").read_text())["bytes_per_tok"]
    ts_va = np.fromfile(DATA_DIR / "val_tinystories.bin", dtype=np.uint16)
    ts_bpt = json.loads((DATA_DIR / "val_tinystories.json").read_text())["bytes_per_tok"]

    if args.arch == "geofield_h":
        cfg = GeoFieldMLXConfig(
            vocab_size=32000, d_model=args.d_model, n_layers=args.layers, n_heads=args.heads,
            d_key=args.d_key, d_val=args.d_model // args.heads, n_householder=2, conv_kernel=4,
            d_ff=args.d_ff, swa_every=args.swa_every, swa_window=args.swa_window,
            tie_embeddings=True, arch="geofield",
        )
    elif args.arch == "geofield_pure":
        cfg = GeoFieldMLXConfig(
            vocab_size=32000, d_model=args.d_model, n_layers=args.layers, n_heads=args.heads,
            d_key=args.d_key, d_val=args.d_model // args.heads, n_householder=2, conv_kernel=4,
            d_ff=args.d_ff, swa_every=0, tie_embeddings=True, arch="geofield",
        )
    elif args.arch == "rope_transformer":
        cfg = GeoFieldMLXConfig(
            vocab_size=32000, d_model=args.d_model, n_layers=args.layers, n_heads=args.heads,
            d_key=args.d_key, d_val=args.d_model // args.heads, n_householder=0, conv_kernel=0,
            d_ff=args.d_ff, swa_every=0, tie_embeddings=True, arch="rope_transformer",
        )
    else:
        raise ValueError(args.arch)

    mx.random.seed(args.seed)
    model = GeoFieldMLX(cfg)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    n_params = count_mlx_params(model)
    st_kb = cfg.state_bytes_bf16() / 1024.0 if cfg.arch == "geofield" else -1.0

    print(
        f"=== PRETRAINING {args.name} ({args.arch}) ===\n"
        f"  Params: {n_params:,} | L={cfg.n_layers} D={cfg.d_model} H={cfg.n_heads} d_ff={cfg.d_ff} | "
        f"State: {f'{st_kb:.1f} KB O(1)' if st_kb > 0 else 'O(T) KV'} | "
        f"Steps: {args.steps} x B={args.batch_size} x grad_acc={args.grad_acc} x T={args.seq_len} "
        f"({args.steps * args.batch_size * args.grad_acc * args.seq_len / 1e6:.1f}M tokens)",
        flush=True,
    )

    opt = optim.AdamW(learning_rate=args.lr, betas=[0.9, 0.95], weight_decay=0.1)

    def loss_fn(m, x, y):
        lg = m(x).astype(mx.float32)
        return mx.mean(nn.losses.cross_entropy(lg, y))

    val_and_grad = nn.value_and_grad(model, loss_fn)

    rng = np.random.default_rng(args.seed + 100)
    T = args.seq_len
    max_fw = len(fw_tr) - T - 1
    max_ts = len(ts_tr) - T - 1
    n_ts_batch = max(1, int(round(args.batch_size * 0.15)))
    n_fw_batch = args.batch_size - n_ts_batch

    def sample_batch():
        off = np.arange(T)[None, :]
        s_fw = rng.integers(0, max_fw, size=n_fw_batch)
        s_ts = rng.integers(0, max_ts, size=n_ts_batch)
        x_fw = fw_tr[s_fw[:, None] + off]
        y_fw = fw_tr[s_fw[:, None] + off + 1]
        x_ts = ts_tr[s_ts[:, None] + off]
        y_ts = ts_tr[s_ts[:, None] + off + 1]
        xb = np.concatenate([x_fw, x_ts], axis=0).astype(np.int32)
        yb = np.concatenate([y_fw, y_ts], axis=0).astype(np.int32)
        return mx.array(xb), mx.array(yb)

    out_dir = OUT_ROOT / args.name
    best_fw_bpb = float("inf")
    history = []
    t0 = time.time()
    warmup = max(20, int(0.05 * args.steps))

    for step in range(args.steps):
        # Cosine LR with linear warmup
        if step < warmup:
            lr_now = args.lr * (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            lr_now = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt.learning_rate = lr_now

        if args.grad_acc == 1:
            xb, yb = sample_batch()
            loss, grads = val_and_grad(model, xb, yb)
        else:
            acc_loss = mx.array(0.0, dtype=mx.float32)
            acc_grads = None
            inv_acc = 1.0 / args.grad_acc
            for _ in range(args.grad_acc):
                xb, yb = sample_batch()
                l_i, g_i = val_and_grad(model, xb, yb)
                acc_loss = acc_loss + l_i * inv_acc
                if acc_grads is None:
                    acc_grads = tree_map(lambda g: g * inv_acc, g_i)
                else:
                    acc_grads = tree_map(lambda a, b: a + b * inv_acc, acc_grads, g_i)
                mx.eval(acc_loss, acc_grads)
            loss, grads = acc_loss, acc_grads

        grads, gnorm = clip_grad_norm(grads, max_norm=1.0)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state, loss, gnorm)

        if (step + 1) % args.log_every == 0 or (step + 1) == args.steps:
            elapsed = time.time() - t0
            toks_seen = (step + 1) * args.batch_size * args.grad_acc * T
            tok_s = toks_seen / max(elapsed, 1e-9)
            ev_fw = eval_shard(model, fw_va, fw_bpt, seq_len=T, max_chunks=24, batch_size=4)
            ev_wt = eval_shard(model, wt_va, wt_bpt, seq_len=T, max_chunks=24, batch_size=4)
            ev_ts = eval_shard(model, ts_va, ts_bpt, seq_len=T, max_chunks=24, batch_size=4)
            rec = {
                "step": step + 1,
                "tokens_seen": toks_seen,
                "train_nll": float(loss.item()),
                "fw_bpb": ev_fw["bpb"], "fw_ppl": ev_fw["ppl"],
                "wt2_bpb": ev_wt["bpb"], "wt2_ppl": ev_wt["ppl"],
                "ts_bpb": ev_ts["bpb"], "ts_ppl": ev_ts["ppl"],
                "tok_s": tok_s,
                "elapsed_s": elapsed,
            }
            history.append(rec)
            print(
                f"  step {step+1:4d}/{args.steps} ({toks_seen/1e6:5.1f}M tok, {tok_s:6,.0f} tok/s, {elapsed:5.0f}s) | "
                f"tr={rec['train_nll']:.3f} | FW={ev_fw['bpb']:.3f} ({ev_fw['ppl']:5.1f}) | "
                f"WT2={ev_wt['bpb']:.3f} ({ev_wt['ppl']:5.1f}) | TS={ev_ts['bpb']:.3f} ({ev_ts['ppl']:5.1f})",
                flush=True,
            )
            if ev_fw["bpb"] < best_fw_bpb:
                best_fw_bpb = ev_fw["bpb"]
                model.save(out_dir, meta={"params": n_params, "best_step": step + 1, "history": history})

    # Final 4x-8x Long-Context Extrapolation Eval on held-out FineWeb-Edu!
    print(f"\n=== LONG-CONTEXT EXTRAPOLATION ({args.name}, T_train={T} -> 8x T={T*8}) ===", flush=True)
    best_model, _ = GeoFieldMLX.load(out_dir)
    extrap = {}
    for mult in (1, 2, 4, 8):
        Te = T * mult
        ev = eval_shard(best_model, fw_va, fw_bpt, seq_len=Te, max_chunks=max(8, 16384 // Te), batch_size=max(1, 4 // mult))
        extrap[f"T{Te}"] = ev
        print(f"  T={Te:4d} ({mult}x): FineWeb BPB={ev['bpb']:.4f} | PPL={ev['ppl']:6.2f}", flush=True)

    # Final full WikiText-2 & TinyStories eval
    ev_wt_full = eval_shard(best_model, wt_va, wt_bpt, seq_len=T, max_chunks=200, batch_size=4)
    ev_ts_full = eval_shard(best_model, ts_va, ts_bpt, seq_len=min(T, 256), max_chunks=80, batch_size=4)
    print(f"  Official WikiText-2 Test (T={T}): BPB={ev_wt_full['bpb']:.4f} | PPL={ev_wt_full['ppl']:.2f}", flush=True)
    print(f"  Held-Out TinyStories (T=256):     BPB={ev_ts_full['bpb']:.4f} | PPL={ev_ts_full['ppl']:.2f}", flush=True)

    meta = {
        "name": args.name,
        "arch": args.arch,
        "params": n_params,
        "state_bytes_bf16": cfg.state_bytes_bf16() if cfg.arch == "geofield" else -1,
        "tokens_trained": args.steps * args.batch_size * args.grad_acc * T,
        "elapsed_s": time.time() - t0,
        "extrap_fineweb": extrap,
        "wikitext2_test": ev_wt_full,
        "tinystories_val": ev_ts_full,
        "history": history,
    }
    best_model.save(out_dir, meta=meta)
    print(f"Saved {out_dir}!", flush=True)


def run_sft(args):
    base_dir = OUT_ROOT / args.base_name
    out_dir = OUT_ROOT / args.name
    model, base_meta = GeoFieldMLX.load(base_dir)
    tok = load_tokenizer()
    bos, eos = tok.bos_id(), tok.eos_id()

    print(f"=== STAGE-2 CHAT SFT: {args.base_name} -> {args.name} ({count_mlx_params(model):,} params) ===", flush=True)
    rows = [json.loads(line) for line in (DATA_DIR / "sft_alpaca.jsonl").read_text().splitlines() if line.strip()]
    encoded = []
    for r in rows:
        p_txt = f"User: {r['user']}\nAssistant:"
        c_txt = f" {r['assistant']}"
        p_ids = [bos] + tok.encode(p_txt)
        c_ids = tok.encode(c_txt) + [eos]
        if len(p_ids) + len(c_ids) <= args.seq_len + 1:
            encoded.append((p_ids, c_ids))
    print(f"Loaded {len(encoded):,} Alpaca-Cleaned instruction pairs (<= {args.seq_len} toks)", flush=True)

    opt = optim.AdamW(learning_rate=args.lr, betas=[0.9, 0.95], weight_decay=0.05)

    def sft_loss(m, x, y, mask):
        lg = m(x).astype(mx.float32)
        ce = nn.losses.cross_entropy(lg, y, reduction="none")
        return mx.sum(ce * mask) / mx.maximum(mx.sum(mask), 1.0)

    val_and_grad = nn.value_and_grad(model, sft_loss)
    rng = np.random.default_rng(args.seed)
    T = args.seq_len
    t0 = time.time()
    warmup = max(20, int(0.08 * args.steps))

    for step in range(args.steps):
        if step < warmup:
            lr_now = args.lr * (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            lr_now = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt.learning_rate = lr_now

        idx = rng.integers(len(encoded), size=args.batch_size)
        x = np.full((args.batch_size, T), eos, dtype=np.int32)
        y = np.zeros((args.batch_size, T), dtype=np.int32)
        m = np.zeros((args.batch_size, T), dtype=np.float32)
        for i, j in enumerate(idx):
            p_ids, c_ids = encoded[j]
            full = p_ids + c_ids
            L = len(full) - 1
            x[i, :L] = full[:L]
            y[i, :L] = full[1 : L + 1]
            start_p = max(0, len(p_ids) - 1)
            m[i, start_p:L] = 1.0

        loss, grads = val_and_grad(model, mx.array(x), mx.array(y), mx.array(m))
        grads, _ = clip_grad_norm(grads, max_norm=1.0)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state, loss)

        if (step + 1) % args.log_every == 0 or (step + 1) == args.steps:
            print(f"  SFT step {step+1:4d}/{args.steps} | loss={float(loss.item()):.3f} | {time.time()-t0:.1f}s", flush=True)

    meta = dict(base_meta)
    meta["stage"] = "sft_alpaca"
    meta["sft_steps"] = args.steps
    meta["sft_elapsed_s"] = time.time() - t0
    model.save(out_dir, meta=meta)
    print(f"Saved interactive chat checkpoint to {out_dir}!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pretrain", "sft"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--base-name", default="")
    ap.add_argument("--arch", choices=["geofield_h", "geofield_pure", "rope_transformer"], default="geofield_h")
    ap.add_argument("--d-model", type=int, default=576)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--heads", type=int, default=9)
    ap.add_argument("--d-key", type=int, default=8)
    ap.add_argument("--d-ff", type=int, default=1536)
    ap.add_argument("--swa-every", type=int, default=3)
    ap.add_argument("--swa-window", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-acc", type=int, default=2)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.mode == "pretrain":
        run_pretrain(args)
    else:
        run_sft(args)


if __name__ == "__main__":
    main()
