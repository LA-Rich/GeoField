"""GeoField Command-Line Interface: train, generate, chat, inspect, and export to C++.

Examples:
  # Train a GeoField language model on any text file or directory of docs/code
  python3 -m geofield.cli train --data README.md --out results/geofield/my_model.npz --steps 2000

  # Stream completions from a checkpoint (O(1) constant state memory!)
  python3 -m geofield.cli generate --ckpt results/geofield/geofield_lm.npz --prompt "# GeoField" --max-tokens 256

  # Interactive streaming REPL (persistent O(1) state across turns)
  python3 -m geofield.cli chat --ckpt results/geofield/geofield_lm.npz

  # Export compact .gfbin binary for the zero-dependency C++17 streaming engine
  python3 -m geofield.cli export-cpp --ckpt results/geofield/geofield_lm.npz --out results/geofield/geofield_lm.gfbin
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time
import numpy as np

from .bpe import ByteBPETokenizer
from .export_cpp import export_gfbin
from .model import (
    AdamW,
    GeoFieldConfig,
    GeoFieldLM,
    count_params,
    load_checkpoint,
    save_checkpoint,
)
from .tokenizer import ByteTokenizer, CharTokenizer, tokenizer_from_dict


def load_corpus_text(data_path: Path, glob_pattern: str = "*.md") -> str:
    if data_path.is_file():
        return data_path.read_text(encoding="utf-8", errors="replace")
    if data_path.is_dir():
        files = sorted(data_path.glob(glob_pattern))
        if not files:
            raise FileNotFoundError(f"No files matching '{glob_pattern}' in {data_path}")
        chunks = []
        for p in files:
            if p.is_file():
                chunks.append(f"\n\n=== {p.name} ===\n" + p.read_text(encoding="utf-8", errors="replace"))
        return "".join(chunks)
    raise FileNotFoundError(f"Data path not found: {data_path}")


def state_bytes(cfg: GeoFieldConfig) -> int:
    total = 0
    for l in range(cfg.n_layers):
        if cfg.is_swa_layer(l):
            total += 2 * max(0, cfg.swa_window - 1) * cfg.d_model * 4
        else:
            total += cfg.n_heads * cfg.d_key * cfg.d_val * 4
            if cfg.conv_kernel > 1:
                total += (cfg.conv_kernel - 1) * cfg.d_model * 4
    return total


def eval_lm_bpb(
    model: GeoFieldLM,
    params: dict[str, np.ndarray],
    tokens: np.ndarray,
    seq_len: int,
    max_chunks: int = 32,
    batch_size: int = 16,
) -> tuple[float, float]:
    """Evaluate cross-entropy loss (nats) and bits-per-token (BPT) on contiguous validation chunks."""
    n_avail = (len(tokens) - 1) // seq_len
    n_chunks = min(max_chunks, n_avail)
    if n_chunks <= 0:
        return float("nan"), float("nan")
    xs = np.stack([tokens[i * seq_len : (i + 1) * seq_len] for i in range(n_chunks)], axis=0)
    ys = np.stack([tokens[i * seq_len + 1 : (i + 1) * seq_len + 1] for i in range(n_chunks)], axis=0)

    total_nll = 0.0
    total_tok = 0
    for i in range(0, n_chunks, batch_size):
        xb = xs[i : i + batch_size]
        yb = ys[i : i + batch_size]
        lg, _ = model.forward(params, xb, all_positions=True)
        lg64 = lg.astype(np.float64)
        lg64 -= lg64.max(axis=-1, keepdims=True)
        lse = np.log(np.sum(np.exp(lg64), axis=-1))
        B, T = yb.shape
        target_lg = lg64[np.arange(B)[:, None], np.arange(T)[None, :], yb]
        total_nll += float(np.sum(lse - target_lg))
        total_tok += B * T

    nats = total_nll / total_tok
    bpt = nats / math.log(2.0)
    return nats, bpt


def train_lm(
    text: str,
    cfg: GeoFieldConfig | None = None,
    tokenizer_kind: str = "char",
    vocab_size: int = 1024,
    d_model: int = 64,
    n_layers: int = 3,
    n_heads: int = 4,
    d_key: int = 6,
    d_val: int = 16,
    n_householder: int = 2,
    conv_kernel: int = 4,
    d_ff: int = 128,
    swa_every: int = 0,
    swa_window: int = 64,
    tie_embeddings: bool = True,
    seq_len: int = 64,
    steps: int = 2500,
    batch_size: int = 32,
    lr: float = 0.006,
    weight_decay: float = 0.01,
    val_frac: float = 0.1,
    seed: int = 42,
    log_every: int = 200,
    verbose: bool = True,
    tok=None,
):
    if tok is None:
        if tokenizer_kind == "byte":
            tok = ByteTokenizer()
        elif tokenizer_kind == "bpe":
            tok = ByteBPETokenizer.train(text, vocab_size=vocab_size)
        else:
            tok = CharTokenizer.from_text(text)
    ids = np.array(tok.encode(text), dtype=np.int64)
    split = int(len(ids) * (1.0 - val_frac))
    tr_ids = ids[:split]
    va_ids = ids[split:]

    if cfg is None:
        cfg = GeoFieldConfig(
            vocab_size=tok.vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_key=d_key,
            d_val=d_val,
            n_householder=n_householder,
            conv_kernel=conv_kernel,
            d_ff=d_ff,
            tie_embeddings=tie_embeddings,
            learn_init_state=True,
            use_out_gate=False,
            swa_every=swa_every,
            swa_window=swa_window,
        )

    model = GeoFieldLM(cfg)
    params = model.init_params(seed=seed)
    opt = AdamW(params, weight_decay=weight_decay, grad_clip=1.0)
    rng = np.random.default_rng(seed + 1000)

    n_params = count_params(params)
    if verbose:
        print(
            f"Training GeoFieldLM | params={n_params:,} | vocab={cfg.vocab_size} | "
            f"L={cfg.n_layers} D={cfg.d_model} H={cfg.n_heads} dk={cfg.d_key} dv={cfg.d_val} "
            f"R={cfg.n_householder} | O(1) state={state_bytes(cfg)/1024:.2f} KB | "
            f"train_toks={len(tr_ids):,} val_toks={len(va_ids):,}",
            flush=True,
        )

    best_val = float("inf")
    best_params = {k: v.copy() for k, v in params.items()}
    best_step = 0
    history = []
    t0 = time.time()
    max_start = len(tr_ids) - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"Training corpus too short ({len(tr_ids)} tokens) for seq_len={seq_len}")

    for step in range(steps):
        starts = rng.integers(0, max_start, size=batch_size)
        offsets = np.arange(seq_len)[None, :]
        xb = tr_ids[starts[:, None] + offsets]
        yb = tr_ids[starts[:, None] + offsets + 1]

        lg, back = model.forward(params, xb, all_positions=True)
        sh = lg.astype(np.float64)
        sh -= sh.max(axis=-1, keepdims=True)
        ex = np.exp(sh)
        sum_ex = ex.sum(axis=-1, keepdims=True)
        pr = ex / sum_ex

        B, T, _ = pr.shape
        tr_nll = -float(np.mean(np.log(np.maximum(pr[np.arange(B)[:, None], np.arange(T)[None, :], yb], 1e-12))))
        pr[np.arange(B)[:, None], np.arange(T)[None, :], yb] -= 1.0
        dlg = pr / (B * T)

        grads = back(dlg)
        warm = min(1.0, (step + 1) / max(1.0, 0.05 * steps))
        cos_d = 0.05 + 0.95 * (math.cos(0.5 * math.pi * step / steps) ** 2)
        opt.update(params, grads, lr * warm * cos_d)

        if (step + 1) % log_every == 0 or (step + 1) == steps:
            va_nats, va_bpt = eval_lm_bpb(model, params, va_ids, seq_len=seq_len, max_chunks=48)
            elapsed = time.time() - t0
            tok_s = ((step + 1) * batch_size * seq_len) / max(elapsed, 1e-9)
            rec = {
                "step": step + 1,
                "train_bpt": tr_nll / math.log(2.0),
                "val_nats": va_nats,
                "val_bpt": va_bpt,
                "val_ppl": math.exp(min(va_nats, 20.0)),
                "elapsed_s": elapsed,
            }
            history.append(rec)
            if va_nats < best_val:
                best_val = va_nats
                best_params = {k: v.copy() for k, v in params.items()}
                best_step = step + 1
            if verbose:
                print(
                    f"  step {step+1:5d}/{steps} | train_bpt={rec['train_bpt']:.3f} | "
                    f"val_bpt={va_bpt:.3f} (ppl={rec['val_ppl']:.2f}) | {tok_s:,.0f} tok/s | {elapsed:.1f}s",
                    flush=True,
                )

    meta = {
        "tokenizer": tok.to_dict(),
        "params": n_params,
        "state_bytes": state_bytes(cfg),
        "best_step": best_step,
        "best_val_nats": best_val,
        "best_val_bpt": best_val / math.log(2.0),
        "best_val_ppl": math.exp(min(best_val, 20.0)),
        "seq_len_train": seq_len,
        "history": history,
    }
    return model, best_params, meta


def _sample_next(logits: np.ndarray, temp: float, top_k: int, rng: np.random.Generator) -> int:
    lg = logits.astype(np.float64)
    if temp <= 0.0:
        return int(np.argmax(lg))
    lg = lg / temp
    if 0 < top_k < len(lg):
        thresh = np.partition(lg, -top_k)[-top_k]
        lg = np.where(lg < thresh, -1e9, lg)
    lg -= lg.max()
    probs = np.exp(lg)
    probs /= probs.sum()
    return int(rng.choice(len(probs), p=probs))


def cmd_train(args):
    text = load_corpus_text(Path(args.data), glob_pattern=args.glob)
    model, best_params, meta = train_lm(
        text=text,
        tokenizer_kind=args.tokenizer,
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_layers=args.layers,
        n_heads=args.heads,
        d_key=args.d_key,
        d_val=args.d_val,
        n_householder=args.householder,
        conv_kernel=args.conv_kernel,
        d_ff=args.d_ff,
        swa_every=args.swa_every,
        swa_window=args.swa_window,
        tie_embeddings=not args.untied,
        seq_len=args.seq_len,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        log_every=args.log_every,
        verbose=True,
    )
    meta["source"] = str(args.data)
    save_checkpoint(args.out, model.cfg, best_params, meta=meta)
    print(f"Saved checkpoint: {args.out} (best val_bpt={meta['best_val_bpt']:.3f}, ppl={meta['best_val_ppl']:.2f})")
    if args.export_cpp:
        export_gfbin(args.export_cpp, model.cfg, best_params, meta["tokenizer"])
        print(f"Exported C++17 binary: {args.export_cpp}")


def cmd_generate(args):
    model, params, meta = load_checkpoint(args.ckpt)
    tok = tokenizer_from_dict(meta["tokenizer"])
    rng = np.random.default_rng(args.seed)
    state = model.init_state(params=params, batch_size=1)
    ptoks = tok.encode(args.prompt) or [1]

    sys.stdout.write(args.prompt)
    sys.stdout.flush()
    t0 = time.time()
    logits = None
    for t in ptoks:
        logits, state = model.step(params, np.array([t], dtype=np.int64), state)
    for _ in range(args.max_tokens):
        nxt = _sample_next(logits[0], args.temp, args.top_k, rng)
        sys.stdout.write(tok.decode_token(nxt))
        sys.stdout.flush()
        logits, state = model.step(params, np.array([nxt], dtype=np.int64), state)
    dt = time.time() - t0
    total = len(ptoks) + args.max_tokens
    sys.stderr.write(
        f"\n\n[GeoField Python | {total} toks in {dt:.2f}s ({total/max(dt,1e-9):.0f} tok/s) | "
        f"constant state: {state_bytes(model.cfg)/1024:.2f} KB]\n"
    )


def cmd_chat(args):
    model, params, meta = load_checkpoint(args.ckpt)
    tok = tokenizer_from_dict(meta["tokenizer"])
    rng = np.random.default_rng(args.seed)
    state = model.init_state(params=params, batch_size=1)
    temp = args.temp
    seen = 0

    print(
        f"GeoField Interactive Streaming REPL | params={count_params(params):,} | "
        f"constant O(1) state={state_bytes(model.cfg)/1024:.2f} KB"
    )
    print("Commands: /reset, /temp <float>, /stats, /quit")
    while True:
        try:
            line = input("\n> ")
        except EOFError:
            break
        if line.strip() in ("/quit", "/exit"):
            break
        if line.strip() == "/reset":
            state = model.init_state(params=params, batch_size=1)
            seen = 0
            print("[state cleared]")
            continue
        if line.strip().startswith("/temp "):
            temp = float(line.strip().split()[1])
            print(f"[temperature = {temp}]")
            continue
        if line.strip() == "/stats":
            print(f"[tokens processed in current O(1) state: {seen} | state memory: {state_bytes(model.cfg)/1024:.2f} KB]")
            continue

        ptoks = tok.encode(line + "\n")
        logits = None
        for t in ptoks:
            logits, state = model.step(params, np.array([t], dtype=np.int64), state)
            seen += 1
        for _ in range(args.max_tokens):
            nxt = _sample_next(logits[0], temp, args.top_k, rng)
            sys.stdout.write(tok.decode_token(nxt))
            sys.stdout.flush()
            logits, state = model.step(params, np.array([nxt], dtype=np.int64), state)
            seen += 1
        print()


def cmd_info(args):
    model, params, meta = load_checkpoint(args.ckpt)
    c = model.cfg
    print(f"Checkpoint: {args.ckpt}")
    print(f"  Config:     L={c.n_layers}, D={c.d_model}, H={c.n_heads}, d_key={c.d_key}, d_val={c.d_val}, "
          f"R={c.n_householder}, conv={c.conv_kernel}, d_ff={c.d_ff}, vocab={c.vocab_size}, tied={c.tie_embeddings}")
    print(f"  Parameters: {count_params(params):,}")
    print(f"  O(1) State: {state_bytes(c):,} bytes ({state_bytes(c)/1024:.2f} KB, constant at any context length)")
    if "best_val_bpt" in meta:
        print(f"  Val Metric: {meta['best_val_bpt']:.3f} bits/char (ppl={meta['best_val_ppl']:.2f} @ step {meta['best_step']})")


def cmd_export_cpp(args):
    model, params, meta = load_checkpoint(args.ckpt)
    out = export_gfbin(args.out, model.cfg, params, meta.get("tokenizer"))
    print(f"Exported {out} ({out.stat().st_size:,} bytes) for geofield/geofield_cli")


def main():
    ap = argparse.ArgumentParser(prog="python3 -m geofield.cli", description="GeoField Geometric Language Model CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("train", help="Train a GeoFieldLM on any text file or directory")
    p_tr.add_argument("--data", required=True, help="Input text file or directory")
    p_tr.add_argument("--glob", default="*.md", help="Glob pattern if --data is a directory")
    p_tr.add_argument("--out", required=True, help="Output .npz checkpoint path")
    p_tr.add_argument("--export-cpp", default="", help="Optional .gfbin path for C++17 engine")
    p_tr.add_argument("--tokenizer", choices=["char", "byte", "bpe"], default="bpe")
    p_tr.add_argument("--vocab-size", type=int, default=1024, help="BPE vocab size (>=256)")
    p_tr.add_argument("--d-model", type=int, default=128)
    p_tr.add_argument("--layers", type=int, default=4)
    p_tr.add_argument("--heads", type=int, default=4)
    p_tr.add_argument("--d-key", type=int, default=6)
    p_tr.add_argument("--d-val", type=int, default=24)
    p_tr.add_argument("--householder", type=int, default=2)
    p_tr.add_argument("--conv-kernel", type=int, default=4)
    p_tr.add_argument("--d-ff", type=int, default=256)
    p_tr.add_argument("--swa-every", type=int, default=0, help="Hybrid SWA every k-th layer (0 = pure GeoField)")
    p_tr.add_argument("--swa-window", type=int, default=64, help="Constant-memory SWA window size")
    p_tr.add_argument("--untied", action="store_true")
    p_tr.add_argument("--seq-len", type=int, default=64)
    p_tr.add_argument("--steps", type=int, default=2500)
    p_tr.add_argument("--batch-size", type=int, default=32)
    p_tr.add_argument("--lr", type=float, default=0.006)
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--log-every", type=int, default=200)
    p_tr.set_defaults(func=cmd_train)

    p_gen = sub.add_parser("generate", help="Stream text generation from a checkpoint")
    p_gen.add_argument("--ckpt", required=True)
    p_gen.add_argument("--prompt", default="# GeoField")
    p_gen.add_argument("--max-tokens", type=int, default=200)
    p_gen.add_argument("--temp", type=float, default=0.7)
    p_gen.add_argument("--top-k", type=int, default=20)
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.set_defaults(func=cmd_generate)

    p_chat = sub.add_parser("chat", help="Interactive streaming REPL with persistent O(1) state")
    p_chat.add_argument("--ckpt", required=True)
    p_chat.add_argument("--max-tokens", type=int, default=180)
    p_chat.add_argument("--temp", type=float, default=0.7)
    p_chat.add_argument("--top-k", type=int, default=20)
    p_chat.add_argument("--seed", type=int, default=42)
    p_chat.set_defaults(func=cmd_chat)

    p_info = sub.add_parser("info", help="Inspect a checkpoint")
    p_info.add_argument("--ckpt", required=True)
    p_info.set_defaults(func=cmd_info)

    p_exp = sub.add_parser("export-cpp", help="Export .npz checkpoint to C++17 .gfbin binary")
    p_exp.add_argument("--ckpt", required=True)
    p_exp.add_argument("--out", required=True)
    p_exp.set_defaults(func=cmd_export_cpp)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
