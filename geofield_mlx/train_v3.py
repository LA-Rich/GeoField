"""Resumable Production WSD Trainer for GeoField-H-102M v3 (Pretrain -> Anneal -> SmolTalk SFT).

Features:
  - Warmup-Stable-Decay (WSD) LR schedule (MiniCPM / SmolLM2 standard):
      * Linear warmup (first 3%)
      * Constant peak LR during main stable phase (next 82%)
      * Smooth cosine cooldown / annealing (final 15%, optionally at T=1024!)
  - Crash-proof checkpointing every `--save-every` steps saving model.safetensors,
    optimizer.safetensors, config.json, and train_state.json (`--resume` continues seamlessly!)
  - Curated SmolLM2 multi-shard sampling (55% FineWeb-Edu-Dedup, 32% Cosmopedia-v2, 13% Python-Edu)
  - Live progress logging + live text generation samples + automatic WikiText-2 / FineWeb evals
  - Stage-2 Multi-Turn SmolTalk Chat SFT (`--mode sft`) with masked Assistant-only loss!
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
from mlx.utils import tree_flatten, tree_map, tree_unflatten
import numpy as np

from .data_v3 import OUT_DIR as DATA_V3, load_tokenizer
from .model import GeoFieldMLX, GeoFieldMLXConfig, count_mlx_params
from .train import clip_grad_norm, eval_shard

ROOT = Path(__file__).resolve().parent.parent
DATA_V2 = ROOT / "data" / "geofield_mlx"
OUT_ROOT = ROOT / "results" / "geofield_mlx"


def save_full_checkpoint(out_dir: Path, model: GeoFieldMLX, opt: optim.Optimizer, state_dict: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(out_dir, meta=state_dict)
    opt_flat = {k: v for k, v in tree_flatten(opt.state) if isinstance(v, mx.array)}
    if opt_flat:
        mx.save_safetensors(str(out_dir / "optimizer.safetensors"), opt_flat)
    (out_dir / "train_state.json").write_text(json.dumps(state_dict, indent=2))


def load_optimizer_state(out_dir: Path, opt: optim.Optimizer):
    p = out_dir / "optimizer.safetensors"
    if not p.exists():
        return False
    saved = mx.load(str(p))
    # Match structure of current opt.state
    cur_flat = dict(tree_flatten(opt.state))
    merged = []
    for k, v in cur_flat.items():
        if k in saved:
            merged.append((k, saved[k]))
        else:
            merged.append((k, v))
    opt.state = tree_unflatten(merged)
    mx.eval(opt.state)
    return True


def wsd_lr(step: int, total_steps: int, peak_lr: float, warmup_steps: int, decay_steps: int, min_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return peak_lr * (step + 1) / max(1, warmup_steps)
    decay_start = total_steps - decay_steps
    if step < decay_start:
        return peak_lr
    prog = (step - decay_start) / max(1, decay_steps)
    return peak_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))


def quick_sample(model: GeoFieldMLX, tok, prompt: str = "The laws of thermodynamics explain that", max_tokens: int = 45) -> str:
    cache = model.init_cache(batch_size=1, dtype=mx.bfloat16)
    ids = [tok.bos_id()] + tok.encode(prompt)
    lg = None
    for t in ids:
        lg, cache = model.step(mx.array([[t]], dtype=mx.int32), cache)
    mx.eval(lg)
    gen = []
    for _ in range(max_tokens):
        nxt = int(mx.argmax(lg[0]).item())
        if nxt == tok.eos_id():
            break
        gen.append(nxt)
        lg, cache = model.step(mx.array([[nxt]], dtype=mx.int32), cache)
        mx.eval(lg)
    return (prompt + tok.decode(gen)).replace("\n", " ")[:220]


def run_pretrain_v3(args):
    tok = load_tokenizer()
    fw_tr = np.memmap(DATA_V3 / "train_fw_edu.bin", dtype=np.uint16, mode="r")
    co_tr = np.memmap(DATA_V3 / "train_cosmo.bin", dtype=np.uint16, mode="r")
    py_tr = np.memmap(DATA_V3 / "train_python.bin", dtype=np.uint16, mode="r")

    fw_va = np.fromfile(DATA_V3 / "val_fw_edu.bin", dtype=np.uint16)
    fw_bpt = json.loads((DATA_V3 / "val_fw_edu.json").read_text())["bytes_per_tok"]
    co_va = np.fromfile(DATA_V3 / "val_cosmo.bin", dtype=np.uint16)
    co_bpt = json.loads((DATA_V3 / "val_cosmo.json").read_text())["bytes_per_tok"]
    wt_va = np.fromfile(DATA_V2 / "val_wikitext2.bin", dtype=np.uint16)
    wt_bpt = json.loads((DATA_V2 / "val_wikitext2.json").read_text())["bytes_per_tok"]
    ts_va = np.fromfile(DATA_V2 / "val_tinystories.bin", dtype=np.uint16)
    ts_bpt = json.loads((DATA_V2 / "val_tinystories.json").read_text())["bytes_per_tok"]

    out_dir = OUT_ROOT / args.name
    start_step = 0
    history = []
    best_fw_bpb = float("inf")

    if args.resume and (out_dir / "model.safetensors").exists():
        print(f"Resuming checkpoint from {out_dir}...", flush=True)
        model, saved_meta = GeoFieldMLX.load(out_dir)
        cfg = model.cfg
        st_path = out_dir / "train_state.json"
        if st_path.exists():
            st = json.loads(st_path.read_text())
            start_step = int(st.get("step", 0))
            history = list(st.get("history", []))
            best_fw_bpb = float(st.get("best_fw_bpb", float("inf")))
        print(f"  Resumed at step {start_step}/{args.steps} (best_fw_bpb={best_fw_bpb:.4f})", flush=True)
    elif args.init_from:
        init_dir = OUT_ROOT / args.init_from
        print(f"Initializing weights from {init_dir} (for annealing / context extension)...", flush=True)
        model, _ = GeoFieldMLX.load(init_dir)
        cfg = model.cfg
    else:
        cfg = GeoFieldMLXConfig(
            vocab_size=32000,
            d_model=args.d_model,
            n_layers=args.layers,
            n_heads=args.heads,
            d_key=args.d_key,
            d_val=args.d_model // args.heads,
            n_householder=2,
            conv_kernel=4,
            d_ff=args.d_ff,
            swa_every=args.swa_every,
            swa_window=args.swa_window,
            tie_embeddings=True,
            rot_deadzone=args.rot_deadzone,
            qk_norm=True,
            arch=args.arch,
        )
        mx.random.seed(args.seed)
        model = GeoFieldMLX(cfg)
        model.set_dtype(mx.bfloat16)
        mx.eval(model.parameters())

    n_params = count_mlx_params(model)
    st_kb = cfg.state_bytes_bf16() / 1024.0 if cfg.arch == "geofield" else -1.0
    toks_per_step = args.batch_size * args.grad_acc * args.seq_len
    total_tokens = args.steps * toks_per_step

    print(
        f"=== GEOFIELD-H v3 WSD PRETRAINING: {args.name} ===\n"
        f"  Params: {n_params:,} | L={cfg.n_layers} D={cfg.d_model} H={cfg.n_heads} dk={cfg.d_key} d_ff={cfg.d_ff} | "
        f"rot_deadzone={cfg.rot_deadzone} | qk_norm={cfg.qk_norm}\n"
        f"  O(1) State: {st_kb:.1f} KB | Schedule: WSD ({args.steps:,} steps x {toks_per_step:,} tok/step = {total_tokens/1e6:.1f}M tokens)\n"
        f"  Corpus shards: FW-Edu={len(fw_tr)/1e6:.0f}M, Cosmo-v2={len(co_tr)/1e6:.0f}M, Python-Edu={len(py_tr)/1e6:.0f}M",
        flush=True,
    )

    opt = optim.AdamW(learning_rate=args.lr, betas=[0.9, 0.95], weight_decay=0.1)

    def loss_fn(m, x, y):
        lg = m(x).astype(mx.float32)
        return mx.mean(nn.losses.cross_entropy(lg, y))

    val_and_grad = nn.value_and_grad(model, loss_fn)

    # Restore optimizer moments if resuming
    if args.resume and start_step > 0:
        # Trigger 1 dummy init of opt.state structure
        opt.init(model.trainable_parameters())
        if load_optimizer_state(out_dir, opt):
            print("  Restored AdamW optimizer state!", flush=True)

    rng = np.random.default_rng(args.seed + 1000 + start_step)
    T = args.seq_len
    max_fw = len(fw_tr) - T - 1
    max_co = len(co_tr) - T - 1
    max_py = len(py_tr) - T - 1

    # Batch mix: 55% FineWeb-Edu, 32% Cosmopedia-v2, 13% Python-Edu
    n_py = max(1, int(round(args.batch_size * 0.13)))
    n_co = max(1, int(round(args.batch_size * 0.32)))
    n_fw = args.batch_size - n_co - n_py

    def sample_batch():
        off = np.arange(T)[None, :]
        s_fw = rng.integers(0, max_fw, size=n_fw)
        s_co = rng.integers(0, max_co, size=n_co)
        s_py = rng.integers(0, max_py, size=n_py)
        xb = np.concatenate([fw_tr[s_fw[:, None] + off], co_tr[s_co[:, None] + off], py_tr[s_py[:, None] + off]], axis=0).astype(np.int32)
        yb = np.concatenate([fw_tr[s_fw[:, None] + off + 1], co_tr[s_co[:, None] + off + 1], py_tr[s_py[:, None] + off + 1]], axis=0).astype(np.int32)
        return mx.array(xb), mx.array(yb)

    warmup_steps = max(50, int(0.03 * args.steps))
    decay_steps = max(100, int(0.15 * args.steps)) if not args.constant_lr else 0
    t0 = time.time()
    ema_loss = None

    for step in range(start_step, args.steps):
        lr_now = wsd_lr(step, args.steps, args.lr, warmup_steps, decay_steps)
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

        lval = float(loss.item())
        ema_loss = lval if ema_loss is None else 0.95 * ema_loss + 0.05 * lval

        if (step + 1) % args.log_every == 0 or (step + 1) == args.steps:
            elapsed = time.time() - t0
            steps_done = step + 1 - start_step
            tok_s = (steps_done * toks_per_step) / max(elapsed, 1e-9)
            toks_total = (step + 1) * toks_per_step
            ev_fw = eval_shard(model, fw_va, fw_bpt, seq_len=T, max_chunks=24, batch_size=4)
            ev_co = eval_shard(model, co_va, co_bpt, seq_len=T, max_chunks=20, batch_size=4)
            ev_wt = eval_shard(model, wt_va, wt_bpt, seq_len=T, max_chunks=32, batch_size=4)
            ev_ts = eval_shard(model, ts_va, ts_bpt, seq_len=min(T, 256), max_chunks=24, batch_size=4)
            rec = {
                "step": step + 1,
                "tokens_seen": toks_total,
                "lr": lr_now,
                "train_nll": ema_loss,
                "fw_bpb": ev_fw["bpb"], "fw_ppl": ev_fw["ppl"],
                "cosmo_bpb": ev_co["bpb"], "cosmo_ppl": ev_co["ppl"],
                "wt2_bpb": ev_wt["bpb"], "wt2_ppl": ev_wt["ppl"],
                "ts_bpb": ev_ts["bpb"], "ts_ppl": ev_ts["ppl"],
                "tok_s": tok_s,
            }
            history.append(rec)
            print(
                f"  step {step+1:5d}/{args.steps} ({toks_total/1e6:6.1f}M tok | {tok_s:6,.0f} tok/s | lr={lr_now:.2e}) | "
                f"tr={ema_loss:.3f} | FW={ev_fw['bpb']:.3f} ({ev_fw['ppl']:5.1f}) | "
                f"Cosmo={ev_co['bpb']:.3f} ({ev_co['ppl']:4.1f}) | WT2={ev_wt['bpb']:.3f} ({ev_wt['ppl']:5.1f}) | "
                f"TS={ev_ts['bpb']:.3f} ({ev_ts['ppl']:4.1f})",
                flush=True,
            )
            if ev_fw["bpb"] < best_fw_bpb:
                best_fw_bpb = ev_fw["bpb"]
                model.save(out_dir / "best", meta={"step": step + 1, "tokens_seen": toks_total, "best_fw_bpb": best_fw_bpb})

        if (step + 1) % args.save_every == 0 or (step + 1) == args.steps:
            state_meta = {
                "name": args.name,
                "step": step + 1,
                "tokens_seen": (step + 1) * toks_per_step,
                "params": n_params,
                "state_bytes_bf16": cfg.state_bytes_bf16() if cfg.arch == "geofield" else -1,
                "best_fw_bpb": best_fw_bpb,
                "history": history,
            }
            save_full_checkpoint(out_dir, model, opt, state_meta)
            sample = quick_sample(model, tok)
            print(f"  [ckpt @ {step+1}] sample: {sample}", flush=True)

    print(f"\nFinished WSD training {args.name}! Saved to {out_dir}", flush=True)


def run_smoltalk_sft(args):
    base_dir = OUT_ROOT / args.base_name
    out_dir = OUT_ROOT / args.name
    model, base_meta = GeoFieldMLX.load(base_dir)
    tok = load_tokenizer()
    bos, eos = tok.bos_id(), tok.eos_id()

    print(f"=== STAGE-2 SMOLTALK MULTI-TURN CHAT SFT: {args.base_name} -> {args.name} ({count_mlx_params(model):,} params) ===", flush=True)
    rows = [json.loads(line) for line in (DATA_V3 / "sft_smoltalk.jsonl").read_text().splitlines() if line.strip()]
    T = args.seq_len
    encoded = []
    for r in rows:
        msgs = r["messages"]
        ids = [bos]
        mask = [0.0]
        for m in msgs:
            if m["role"] == "user":
                part = tok.encode(f"User: {m['content']}\nAssistant:")
                ids.extend(part)
                mask.extend([0.0] * len(part))
            else:
                part = tok.encode(f" {m['content']}\n") + [eos]
                ids.extend(part)
                mask.extend([1.0] * len(part))
        if 8 <= len(ids) <= T + 1 and sum(mask) >= 4:
            encoded.append((ids, mask))
    print(f"Loaded {len(encoded):,} SmolTalk multi-turn conversations (<= {T} toks)", flush=True)

    opt = optim.AdamW(learning_rate=args.lr, betas=[0.9, 0.95], weight_decay=0.05)

    def sft_loss(m, x, y, mask):
        lg = m(x).astype(mx.float32)
        ce = nn.losses.cross_entropy(lg, y, reduction="none")
        return mx.sum(ce * mask) / mx.maximum(mx.sum(mask), 1.0)

    val_and_grad = nn.value_and_grad(model, sft_loss)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    warmup = max(30, int(0.06 * args.steps))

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
            ids, msk = encoded[j]
            L = len(ids) - 1
            x[i, :L] = ids[:L]
            y[i, :L] = ids[1 : L + 1]
            # Target token ids[k+1] is predicted at position k -> mask[k] = msk[k+1]
            m[i, :L] = msk[1 : L + 1]

        loss, grads = val_and_grad(model, mx.array(x), mx.array(y), mx.array(m))
        grads, _ = clip_grad_norm(grads, max_norm=1.0)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state, loss)

        if (step + 1) % args.log_every == 0 or (step + 1) == args.steps:
            print(f"  SmolTalk SFT step {step+1:4d}/{args.steps} | loss={float(loss.item()):.3f} | lr={lr_now:.2e} | {time.time()-t0:.1f}s", flush=True)

    meta = dict(base_meta)
    meta["stage"] = "sft_smoltalk"
    meta["sft_steps"] = args.steps
    meta["sft_elapsed_s"] = time.time() - t0
    model.save(out_dir, meta=meta)
    print(f"Saved {out_dir}!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pretrain", "sft"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--base-name", default="")
    ap.add_argument("--init-from", default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--constant-lr", action="store_true")
    ap.add_argument("--arch", choices=["geofield", "rope_transformer"], default="geofield")
    ap.add_argument("--d-model", type=int, default=768)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--d-key", type=int, default=8)
    ap.add_argument("--d-ff", type=int, default=2048)
    ap.add_argument("--swa-every", type=int, default=4)
    ap.add_argument("--swa-window", type=int, default=256)
    ap.add_argument("--rot-deadzone", type=float, default=0.05)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-acc", type=int, default=2)
    ap.add_argument("--steps", type=int, default=18500)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--save-every", type=int, default=750)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.mode == "pretrain":
        run_pretrain_v3(args)
    else:
        run_smoltalk_sft(args)


if __name__ == "__main__":
    main()
