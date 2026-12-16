"""GeoField v2 Controlled Scaling & Hybrid Ablation Benchmark (BPE-1024, ~1M params).

Compares four parameter-matched (~950k param) architectures on the full 2.16 MB
repository Markdown + Python codebase (~923k BPE-1024 tokens, strict 90% train /
10% held-out validation split) trained at T_train = 64 (~150 chars) and evaluated
out-of-distribution up to T = 512 (8x training window, ~1,200 chars!):

  1. GeoField-H (3:1 Hybrid: 3x Exact-O(d) Householder-Delta + 1x Relative-Bias SWA-64)
  2. GeoField   (Pure 4x Exact-O(d) Householder-Delta, R=2)
  3. DeltaNet   (Pure 4x DeltaNet ablation, R=0)
  4. RoPE Transformer (4-layer causal RoPE + RMSNorm)

Reports BOTH token perplexity (BPE-1024) AND exact bits-per-byte (BPB, directly
comparable across any tokenizer!) across T = 64, 128, 256, 512.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
import numpy as np

from .bpe import ByteBPETokenizer
from .cli import eval_lm_bpb, state_bytes, train_lm
from .model import AdamW, GeoFieldConfig, GeoFieldLM, count_params
from torus_transformer.model import StandardTransformer

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "geofield"


def load_full_repo_corpus() -> str:
    chunks = []
    for p in sorted(ROOT.glob("*.md")):
        chunks.append(f"\n\n=== FILE: {p.name} ===\n" + p.read_text(encoding="utf-8", errors="replace"))
    for p in sorted(ROOT.rglob("*.py")):
        if "__pycache__" in str(p):
            continue
        rel = p.relative_to(ROOT)
        chunks.append(f"\n\n=== FILE: {rel} ===\n" + p.read_text(encoding="utf-8", errors="replace"))
    return "".join(chunks)


def eval_tf_bpt(model: StandardTransformer, params, tokens: np.ndarray, seq_len: int, max_chunks: int = 32, batch_size: int = 8):
    n_avail = (len(tokens) - 1) // seq_len
    n_chunks = min(max_chunks, n_avail)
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
    return nats, nats / math.log(2.0)


def train_tf_bpe(tr_ids, va_ids, vocab_size, d_model=128, d_ff=272, n_heads=4, n_layers=4, seq_len=64, steps=1500, batch_size=32, lr=0.004, seed=42):
    model = StandardTransformer(
        vocab_size=vocab_size, d_model=d_model, d_ff=d_ff,
        n_heads=n_heads, n_layers=n_layers, n_classes=vocab_size, causal=True, seed=seed,
    )
    params = model.init_params(seed=seed)
    opt = AdamW(params, weight_decay=0.01, grad_clip=1.0)
    rng = np.random.default_rng(seed + 1000)
    max_start = len(tr_ids) - seq_len - 1
    best_val = float("inf")
    best_params = {k: v.copy() for k, v in params.items()}
    t0 = time.time()
    print(f"Training RoPE Transformer | params={count_params(params):,} | L={n_layers} D={d_model} d_ff={d_ff}", flush=True)

    for step in range(steps):
        starts = rng.integers(0, max_start, size=batch_size)
        offsets = np.arange(seq_len)[None, :]
        xb = tr_ids[starts[:, None] + offsets]
        yb = tr_ids[starts[:, None] + offsets + 1]
        lg, back = model.forward(params, xb, all_positions=True)
        sh = lg.astype(np.float64)
        sh -= sh.max(axis=-1, keepdims=True)
        ex = np.exp(sh)
        pr = ex / ex.sum(axis=-1, keepdims=True)
        B, T, _ = pr.shape
        pr[np.arange(B)[:, None], np.arange(T)[None, :], yb] -= 1.0
        dlg = (pr / (B * T)).astype(lg.dtype, copy=False)
        grads = back(dlg)
        warm = min(1.0, (step + 1) / max(1.0, 0.05 * steps))
        cos_d = 0.05 + 0.95 * (math.cos(0.5 * math.pi * step / steps) ** 2)
        opt.update(params, grads, lr * warm * cos_d)

        if (step + 1) % 300 == 0 or (step + 1) == steps:
            va_nats, va_bpt = eval_tf_bpt(model, params, va_ids, seq_len=seq_len, max_chunks=48)
            if va_nats < best_val:
                best_val = va_nats
                best_params = {k: v.copy() for k, v in params.items()}
            print(f"  [TF] step {step+1:4d}/{steps} | val_bpt={va_bpt:.3f} (ppl={math.exp(min(va_nats,20)):.2f}) | {time.time()-t0:.1f}s", flush=True)

    return model, best_params, {"params": count_params(best_params), "elapsed_s": time.time() - t0}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    text = load_full_repo_corpus()
    tok = ByteBPETokenizer.train(text, vocab_size=1024)
    ids = np.array(tok.encode(text), dtype=np.int64)
    split = int(len(ids) * 0.9)
    tr_ids, va_ids = ids[:split], ids[split:]
    va_text = tok.decode(va_ids)
    bytes_per_tok = len(va_text.encode("utf-8")) / len(va_ids)

    print(
        f"=== GEOFIELD V2 BENCHMARK (2.16 MB Repo Docs+Code, BPE-1024, {len(ids):,} toks, "
        f"{bytes_per_tok:.2f} bytes/tok) ===",
        flush=True,
    )

    steps = 1500
    seq_lens = [64, 128, 256, 512]
    results = []

    geo_configs = [
        (
            "geofield_H_3to1_swa64",
            GeoFieldConfig(
                vocab_size=tok.vocab_size, d_model=128, n_layers=4, n_heads=4,
                d_key=8, d_val=32, n_householder=2, conv_kernel=4, d_ff=256,
                swa_every=4, swa_window=64, tie_embeddings=True,
            ),
        ),
        (
            "geofield_pure_R2",
            GeoFieldConfig(
                vocab_size=tok.vocab_size, d_model=128, n_layers=4, n_heads=4,
                d_key=8, d_val=32, n_householder=2, conv_kernel=4, d_ff=256,
                swa_every=0, tie_embeddings=True,
            ),
        ),
        (
            "deltanet_pure_R0",
            GeoFieldConfig(
                vocab_size=tok.vocab_size, d_model=128, n_layers=4, n_heads=4,
                d_key=8, d_val=38, n_householder=0, conv_kernel=4, d_ff=256,
                swa_every=0, tie_embeddings=True,
            ),
        ),
    ]

    for name, cfg in geo_configs:
        print(f"\n--- {name} ---", flush=True)
        t0 = time.time()
        model, bp, meta = train_lm(
            text=text, cfg=cfg, tok=tok, seq_len=64, steps=steps,
            batch_size=32, lr=0.005, val_frac=0.1, seed=42, log_every=300, verbose=True,
        )
        extrap = {}
        for T in seq_lens:
            nats, bpt = eval_lm_bpb(model, bp, va_ids, seq_len=T, max_chunks=max(12, 3072 // T), batch_size=8)
            extrap[f"T{T}"] = {
                "bpt": bpt,
                "bpb": bpt / bytes_per_tok,
                "ppl": math.exp(min(nats, 20.0)),
            }
        results.append({
            "name": name,
            "params": meta["params"],
            "state_bytes": state_bytes(cfg),
            "elapsed_s": time.time() - t0,
            "extrap": extrap,
        })

    print("\n--- transformer_rope ---", flush=True)
    t0 = time.time()
    tf_m, tf_p, tf_info = train_tf_bpe(
        tr_ids, va_ids, vocab_size=tok.vocab_size,
        d_model=128, d_ff=272, n_heads=4, n_layers=4,
        seq_len=64, steps=steps, batch_size=32, lr=0.004, seed=42,
    )
    extrap = {}
    for T in seq_lens:
        nats, bpt = eval_tf_bpt(tf_m, tf_p, va_ids, seq_len=T, max_chunks=max(12, 3072 // T), batch_size=4)
        extrap[f"T{T}"] = {
            "bpt": bpt,
            "bpb": bpt / bytes_per_tok,
            "ppl": math.exp(min(nats, 20.0)),
        }
    results.append({
        "name": "transformer_rope",
        "params": tf_info["params"],
        "state_bytes": -1,
        "elapsed_s": time.time() - t0,
        "extrap": extrap,
    })

    print("\n=== SUMMARY: Validation Bits-Per-Byte (BPB) & Token PPL (lower is better) ===")
    hdr = f"{'Model':24s} {'Params':>9s} {'State':>9s} | {'T=64 (ID)':>15s} | {'T=128 (2x)':>15s} | {'T=256 (4x)':>15s} | {'T=512 (8x)':>15s}"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        st = f"{r['state_bytes']/1024:.1f} KB" if r["state_bytes"] > 0 else "O(T) KV"
        cols = [
            f"{r['extrap'][f'T{T}']['bpb']:.3f} ({r['extrap'][f'T{T}']['ppl']:5.1f})"
            for T in seq_lens
        ]
        print(f"{r['name']:24s} {r['params']:9,d} {st:>9s} | " + " | ".join(f"{c:>15s}" for c in cols))

    (OUT / "lm_v2_benchmark.json").write_text(json.dumps({"bytes_per_tok": bytes_per_tok, "results": results}, indent=2))
    print(f"\nSaved {OUT / 'lm_v2_benchmark.json'}")


if __name__ == "__main__":
    main()
