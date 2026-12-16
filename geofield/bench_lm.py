"""Real Language Modeling & Long-Context Extrapolation Benchmark for GeoFieldLM.

Trains parameter-matched (~140k param) models on the repository's real technical
Markdown corpus (~515 KB of English, math, tables, and code, strictly contiguous
90% train / 10% held-out validation split) at training sequence length T_train = 64:
  1. GeoFieldLM (R=2, exact-O(d) Householder-Delta)
  2. DeltaNet ablation (GeoFieldLM with R=0)
  3. RoPE Transformer (StandardTransformer, matched params)

Evaluates:
  - Held-out validation bits-per-char (BPC) & perplexity at T = 64 (in-dist)
  - Out-of-distribution long-context extrapolation at T = 128, 256, 512 (2x-8x longer!)
  - Saves ready-to-use checkpoint `results/geofield/geofield_lm.npz` and exports
    C++17 streaming binary `results/geofield/geofield_lm.gfbin`.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import time
import numpy as np

from .cli import eval_lm_bpb, load_corpus_text, state_bytes, train_lm
from .export_cpp import export_gfbin
from .model import AdamW, GeoFieldConfig, GeoFieldLM, count_params, save_checkpoint
from .tokenizer import CharTokenizer
from torus_transformer.model import StandardTransformer

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "geofield"


def eval_tf_bpb(model: StandardTransformer, params, tokens: np.ndarray, seq_len: int, max_chunks: int = 32, batch_size: int = 8):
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


def _train_tf_lm(tr_ids, va_ids, vocab_size, d_model=64, d_ff=168, n_heads=4, n_layers=3, seq_len=64, steps=2000, batch_size=32, lr=0.005, seed=42):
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
    best_step = 0
    t0 = time.time()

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

        if (step + 1) % 250 == 0 or (step + 1) == steps:
            va_nats, va_bpt = eval_tf_bpb(model, params, va_ids, seq_len=seq_len, max_chunks=48)
            if va_nats < best_val:
                best_val = va_nats
                best_params = {k: v.copy() for k, v in params.items()}
                best_step = step + 1
            print(f"  [TF] step {step+1:4d}/{steps} | val_bpc={va_bpt:.3f} (ppl={math.exp(min(va_nats,20)):.2f}) | {time.time()-t0:.1f}s", flush=True)

    return model, best_params, {"params": count_params(best_params), "best_step": best_step, "elapsed_s": time.time() - t0}


def _run_lm_job(job):
    name, kind, steps, seed = job
    text = load_corpus_text(ROOT, glob_pattern="*.md")
    tok = CharTokenizer.from_text(text)
    ids = np.array(tok.encode(text), dtype=np.int64)
    split = int(len(ids) * 0.9)
    tr_ids, va_ids = ids[:split], ids[split:]

    seq_lens = [64, 128, 256, 512]
    t0 = time.time()
    if kind in ("geofield", "deltanet"):
        R = 2 if kind == "geofield" else 0
        dv = 16 if kind == "geofield" else 20
        cfg = GeoFieldConfig(
            vocab_size=tok.vocab_size,
            d_model=64,
            n_layers=3,
            n_heads=4,
            d_key=6,
            d_val=dv,
            n_householder=R,
            conv_kernel=4,
            d_ff=128,
            tie_embeddings=True,
            learn_init_state=True,
            use_out_gate=False,
        )
        model, bp, meta = train_lm(
            text=text, cfg=cfg, tokenizer_kind="char",
            seq_len=64, steps=steps, batch_size=32, lr=0.006,
            val_frac=0.1, seed=seed, log_every=400, verbose=True,
        )
        extrap = {}
        for T in seq_lens:
            nats, bpc = eval_lm_bpb(model, bp, va_ids, seq_len=T, max_chunks=max(8, 2048 // T), batch_size=8)
            extrap[f"T{T}"] = {"bpc": bpc, "ppl": math.exp(min(nats, 20.0))}
        if kind == "geofield":
            meta["source"] = "repo_markdown_corpus"
            meta["extrapolation"] = extrap
            save_checkpoint(OUT / "geofield_lm.npz", cfg, bp, meta=meta)
            export_gfbin(OUT / "geofield_lm.gfbin", cfg, bp, meta["tokenizer"])
        return {
            "name": name,
            "params": meta["params"],
            "state_bytes": state_bytes(cfg),
            "elapsed_s": time.time() - t0,
            "extrap": extrap,
        }
    else:
        model, bp, info = _train_tf_lm(
            tr_ids, va_ids, vocab_size=tok.vocab_size,
            d_model=64, d_ff=168, n_heads=4, n_layers=3,
            seq_len=64, steps=steps, batch_size=32, lr=0.005, seed=seed,
        )
        extrap = {}
        for T in seq_lens:
            nats, bpc = eval_tf_bpb(model, bp, va_ids, seq_len=T, max_chunks=max(8, 2048 // T), batch_size=4)
            extrap[f"T{T}"] = {"bpc": bpc, "ppl": math.exp(min(nats, 20.0))}
        return {
            "name": name,
            "params": info["params"],
            "state_bytes": -1,  # O(T) KV cache grows linearly with context!
            "elapsed_s": time.time() - t0,
            "extrap": extrap,
        }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("geofield_R2_lm", "geofield", 2000, 42),
        ("deltanet_R0_lm", "deltanet", 2000, 42),
        ("transformer_rope_lm", "tf", 2000, 42),
    ]
    print("=== REAL LANGUAGE MODELING BENCHMARK (515 KB Repo Markdown, T_train=64 -> OOD T=512) ===", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(_run_lm_job, jobs))

    print("\nSummary (Validation Bits-Per-Character & Perplexity — lower is better):")
    header = f"{'Model':22s} {'Params':>8s} {'State':>9s} | {'T=64 (ID)':>13s} | {'T=128 (2x)':>13s} | {'T=256 (4x)':>13s} | {'T=512 (8x)':>13s}"
    print(header)
    print("-" * len(header))
    for r in rows:
        st = f"{r['state_bytes']/1024:.1f} KB" if r["state_bytes"] > 0 else "O(T) KV"
        cols = [f"{r['extrap'][f'T{T}']['bpc']:.3f} ({r['extrap'][f'T{T}']['ppl']:4.2f})" for T in (64, 128, 256, 512)]
        print(f"{r['name']:22s} {r['params']:8,d} {st:>9s} | " + " | ".join(f"{c:>13s}" for c in cols))

    (OUT / "lm_benchmark.json").write_text(json.dumps(rows, indent=2))
    print(f"\nSaved {OUT / 'lm_benchmark.json'}, {OUT / 'geofield_lm.npz'}, and {OUT / 'geofield_lm.gfbin'}")


if __name__ == "__main__":
    main()
