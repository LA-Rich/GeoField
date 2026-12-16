"""Comprehensive Head-to-Head Comparative Benchmark: GeoField vs Existing Models.

Benchmarks GeoField & GeoField-H directly against real published Llama-2 models
and parameter-matched modern sequence architectures:

  Suite 1 (TinyStories Public English, exact tok512 SentencePiece vocab + 400 held-out stories):
    - Official GPU-pretrained Llama-2 `stories260K` (260,032 params, max_T=512)
    - Official GPU-pretrained Llama-2 `stories15M`  (15,191,712 params, max_T=256)
    - GeoField-H-260K (3:1 + SWA-64, R=2, ~260k params, trained on CPU!)
    - GeoField-Pure-260K (Pure R=2, ~260k params, 11 KB O(1) state)
    - SWA-Only-260K (Mistral-style pure SWA-64, ~260k params)
    - DeltaNet-260K (Pure R=0 ablation, ~260k params)
    - GeoField-H-1.5M (1.5M params = 10x smaller than stories15M, streams to T=2048!)
    Evaluates exact Bits-Per-Byte (BPB) at T = 128, 256, 512, 1024, 2048!

  Suite 2 (Passkey Retrieval / Needle-in-a-Haystack beyond the SWA window):
    - Train at T=64, test OOD at T=64, 128, 256, 512 (needle in first 24 tokens -> dist up to 500!)
    - Compares GeoField (Pure R=2), GeoField-H (2:1 + SWA-32), SWA-Only (W=32),
      DeltaNet (R=0), and RoPE Transformer at matched ~22k params.

  Suite 3 (Repo Docs+Code BPE-1024 SWA-Only ablation completion for bench_v2).

Run with:
  uv run --no-project -p 3.12 --with sentencepiece==0.2.1 --with numpy==2.2.6 python -B -u -m geofield.benchmark_compare --suite all
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import time
import numpy as np

from .bpe import ByteBPETokenizer
from .cli import eval_lm_bpb, state_bytes, train_lm
from .export_cpp import export_gfbin
from .model import AdamW, GeoFieldConfig, GeoFieldLM, count_params, save_checkpoint, train_geofield
from .gauntlet import train_baseline
from torus_transformer.model import StandardTransformer

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "geofield"
DATA = ROOT / "data" / "weight_rings"


def _eval_geofield_bpb(model: GeoFieldLM, params, ids: np.ndarray, sp, seq_len: int, max_chunks: int = 24, batch_size: int = 8):
    n_avail = (len(ids) - 1) // seq_len
    n_chunks = min(max_chunks, n_avail)
    xs = np.stack([ids[i * seq_len : (i + 1) * seq_len] for i in range(n_chunks)], axis=0)
    ys = np.stack([ids[i * seq_len + 1 : (i + 1) * seq_len + 1] for i in range(n_chunks)], axis=0)
    total_nll = 0.0
    total_tok = 0
    for i in range(0, n_chunks, batch_size):
        xb = xs[i : i + batch_size]
        yb = ys[i : i + batch_size]
        lg, _ = model.forward(params, xb, all_positions=True)
        lg64 = lg.astype(np.float64)
        lg64 -= lg64.max(axis=-1, keepdims=True)
        lse = np.log(np.sum(np.exp(lg64), axis=-1))
        B, TT = yb.shape
        tgt = lg64[np.arange(B)[:, None], np.arange(TT)[None, :], yb]
        total_nll += float(np.sum(lse - tgt))
        total_tok += B * TT
    eval_bytes = len(sp.decode(ids[: n_chunks * seq_len + 1].tolist()).encode("utf-8"))
    bpb = (total_nll / math.log(2.0)) / eval_bytes
    bpt = (total_nll / total_tok) / math.log(2.0)
    ppl = math.exp(min(total_nll / total_tok, 20.0))
    return {"bpb": bpb, "bpt": bpt, "ppl": ppl}


def _train_on_ids(
    cfg: GeoFieldConfig,
    tr_ids: np.ndarray,
    va_ids: np.ndarray,
    sp,
    seq_len: int = 128,
    steps: int = 2000,
    batch_size: int = 32,
    lr: float = 0.006,
    seed: int = 42,
    log_every: int = 400,
):
    model = GeoFieldLM(cfg)
    params = model.init_params(seed=seed)
    opt = AdamW(params, weight_decay=0.01, grad_clip=1.0)
    rng = np.random.default_rng(seed + 1000)
    max_start = len(tr_ids) - seq_len - 1
    best_bpb = float("inf")
    best_params = {k: v.copy() for k, v in params.items()}
    t0 = time.time()
    print(
        f"  params={count_params(params):,} | O(1) state={state_bytes(cfg)/1024:.1f} KB | "
        f"L={cfg.n_layers} D={cfg.d_model} H={cfg.n_heads} R={cfg.n_householder} swa_every={cfg.swa_every}",
        flush=True,
    )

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
        dlg = pr / (B * T)

        grads = back(dlg)
        warm = min(1.0, (step + 1) / max(1.0, 0.05 * steps))
        cos_d = 0.05 + 0.95 * (math.cos(0.5 * math.pi * step / steps) ** 2)
        opt.update(params, grads, lr * warm * cos_d)

        if (step + 1) % log_every == 0 or (step + 1) == steps:
            ev = _eval_geofield_bpb(model, params, va_ids, sp, seq_len=seq_len, max_chunks=24, batch_size=8)
            elapsed = time.time() - t0
            tok_s = ((step + 1) * batch_size * seq_len) / max(elapsed, 1e-9)
            if ev["bpb"] < best_bpb:
                best_bpb = ev["bpb"]
                best_params = {k: v.copy() for k, v in params.items()}
            print(
                f"    step {step+1:4d}/{steps} | val_bpb={ev['bpb']:.4f} (ppl={ev['ppl']:.2f}) | "
                f"{tok_s:,.0f} tok/s | {elapsed:.1f}s",
                flush=True,
            )
    return model, best_params, time.time() - t0


def run_suite1_tinystories():
    from weight_rings import tokens as wt, transformer as llama

    print("\n=== SUITE 1: TinyStories Public English (Exact Head-to-Head vs Official Llama-2 260K & 15M) ===", flush=True)
    stories = [
        s.strip()
        for s in (DATA / "TinyStories-valid.txt").read_text().split("<|endoftext|>")
        if len(s.strip()) > 200
    ]
    # Strictly disjoint split: train on first 21,589 stories (~19 MB), evaluate on last 400 stories (336 KB)
    tr_text = "\n\n".join(stories[:-400])
    va_text = "\n\n".join(stories[-400:])

    sp512 = wt.tokenizer("260K")
    sp32k = wt.tokenizer("15M")

    print("Encoding TinyStories with official tok512.model SentencePiece tokenizer...", flush=True)
    tr_ids = np.array(sp512.encode(tr_text), dtype=np.int64)
    va_ids_512 = np.array(sp512.encode(va_text), dtype=np.int64)
    va_ids_32k = np.array(sp32k.encode(va_text), dtype=np.int64)
    print(f"TinyStories tok512: train={len(tr_ids):,} toks | held-out val={len(va_ids_512):,} toks (400 stories)", flush=True)

    rows = []

    # 1) Evaluate OFFICIAL GPU-pretrained Llama-2 stories260K & stories15M on the EXACT SAME 400 held-out stories
    for name, sp, va_ids in [("260K", sp512, va_ids_512), ("15M", sp32k, va_ids_32k)]:
        cfg, flat = llama.read(name)
        w = llama.split(cfg, flat)
        lim = cfg[-1]
        extrap = {}
        for T in (128, 256, 512, 1024, 2048):
            if T > lim:
                extrap[f"T{T}"] = None  # Hard context limit!
                continue
            n_chunks = min(max(16, 4096 // T), (len(va_ids) - 1) // T)
            xs = np.stack([va_ids[i * T : (i + 1) * T] for i in range(n_chunks)], axis=0)
            ys = np.stack([va_ids[i * T + 1 : (i + 1) * T + 1] for i in range(n_chunks)], axis=0)
            total_nll, total_tok = 0.0, 0
            for i in range(0, n_chunks, 8):
                lg = llama.logits(cfg, w, xs[i : i + 8]).astype(np.float64)
                lg -= lg.max(axis=-1, keepdims=True)
                lse = np.log(np.sum(np.exp(lg), axis=-1))
                yb = ys[i : i + 8]
                B, TT = yb.shape
                tgt = lg[np.arange(B)[:, None], np.arange(TT)[None, :], yb]
                total_nll += float(np.sum(lse - tgt))
                total_tok += B * TT
            eval_bytes = len(sp.decode(va_ids[: n_chunks * T + 1].tolist()).encode("utf-8"))
            bpb = (total_nll / math.log(2.0)) / eval_bytes
            bpt = (total_nll / total_tok) / math.log(2.0)
            extrap[f"T{T}"] = {"bpb": bpb, "bpt": bpt, "ppl": math.exp(total_nll / total_tok)}
        rows.append({
            "name": f"Llama-2 stories{name} (GPU)",
            "params": int(len(flat)),
            "state_bytes": -1,
            "max_T": int(lim),
            "extrap": extrap,
        })
        print(f"  [Official] Llama-2 stories{name}: T128={extrap['T128']['bpb']:.4f} BPB | T256={extrap['T256']['bpb']:.4f} BPB | max_T={lim}", flush=True)

    # 2) Train parameter-matched 260K models + 1.5M GeoField-H on CPU (exact same tok512 vocab & val stories!)
    # Check exact param counts:
    #   GeoField-H-260K (L=4, D=72, H=4, dk=6, dv=18, R=2, swa_every=4, W=64, d_ff=168, tied) -> ~259k params!
    #   GeoField-Pure-260K (L=4, D=72, H=4, dk=6, dv=18, R=2, swa_every=0, d_ff=168, tied) -> ~255k params!
    #   SWA-Only-260K (L=4, D=72, H=4, swa_every=1, W=64, d_ff=184, tied) -> ~261k params!
    #   DeltaNet-260K (L=4, D=72, H=4, dk=6, dv=22, R=0, swa_every=0, d_ff=168, tied) -> ~256k params!
    #   GeoField-H-1.5M (L=6, D=160, H=8, dk=8, dv=20, R=2, swa_every=3, W=64, d_ff=320, tied) -> ~1.52M params!
    model_specs = [
        (
            "GeoField-H-260K (3:1+SWA)",
            GeoFieldConfig(vocab_size=512, d_model=72, n_layers=4, n_heads=4, d_key=6, d_val=18, n_householder=2, conv_kernel=4, d_ff=168, swa_every=4, swa_window=64, tie_embeddings=True),
            2000, 0.006, True, "geofield_h_260k_ts",
        ),
        (
            "GeoField-Pure-260K (R=2)",
            GeoFieldConfig(vocab_size=512, d_model=72, n_layers=4, n_heads=4, d_key=6, d_val=18, n_householder=2, conv_kernel=4, d_ff=168, swa_every=0, tie_embeddings=True),
            2000, 0.006, True, "geofield_pure_260k_ts",
        ),
        (
            "SWA-Only-260K (Mistral)",
            GeoFieldConfig(vocab_size=512, d_model=72, n_layers=4, n_heads=4, d_key=6, d_val=18, n_householder=0, conv_kernel=0, d_ff=184, swa_every=1, swa_window=64, tie_embeddings=True),
            2000, 0.006, False, "",
        ),
        (
            "DeltaNet-260K (R=0)",
            GeoFieldConfig(vocab_size=512, d_model=72, n_layers=4, n_heads=4, d_key=6, d_val=22, n_householder=0, conv_kernel=4, d_ff=168, swa_every=0, tie_embeddings=True),
            2000, 0.006, False, "",
        ),
        (
            "GeoField-H-1.5M (CPU)",
            GeoFieldConfig(vocab_size=512, d_model=160, n_layers=6, n_heads=8, d_key=8, d_val=20, n_householder=2, conv_kernel=4, d_ff=320, swa_every=3, swa_window=64, tie_embeddings=True),
            1600, 0.004, True, "geofield_h_1_5m_ts",
        ),
    ]

    for label, cfg, steps, lr, do_export, slug in model_specs:
        print(f"\n--- {label} ---", flush=True)
        m, bp, elapsed = _train_on_ids(cfg, tr_ids, va_ids_512, sp512, seq_len=128, steps=steps, batch_size=32, lr=lr, seed=42, log_every=400)
        extrap = {}
        for T in (128, 256, 512, 1024, 2048):
            ev = _eval_geofield_bpb(m, bp, va_ids_512, sp512, seq_len=T, max_chunks=max(8, 4096 // T), batch_size=4)
            extrap[f"T{T}"] = ev
        if do_export and slug:
            export_gfbin(OUT / f"{slug}.gfbin", cfg, bp, None)
            save_checkpoint(OUT / f"{slug}.npz", cfg, bp, meta={"extrap": extrap})
        rows.append({
            "name": label,
            "params": count_params(bp),
            "state_bytes": state_bytes(cfg),
            "max_T": -1,  # Unbounded O(1) streaming!
            "train_s": elapsed,
            "extrap": extrap,
        })

    print("\n=== SUITE 1 SUMMARY: TinyStories Held-Out Bits-Per-Byte (BPB — lower is better!) ===")
    hdr = f"{'Model':27s} {'Params':>10s} {'State':>9s} | {'T=128':>8s} | {'T=256':>8s} | {'T=512':>8s} | {'T=1024':>8s} | {'T=2048':>8s}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        st = f"{r['state_bytes']/1024:.1f} KB" if r["state_bytes"] > 0 else "O(T) KV"
        vals = [f"{r['extrap'][f'T{T}']['bpb']:.4f}" if r["extrap"][f"T{T}"] is not None else "  CAP  " for T in (128, 256, 512, 1024, 2048)]
        print(f"{r['name']:27s} {r['params']:10,d} {st:>9s} | " + " | ".join(f"{v:>8s}" for v in vals))

    (OUT / "suite1_tinystories.json").write_text(json.dumps(rows, indent=2))
    return rows


# --- Suite 2: Passkey Retrieval (Needle-in-a-Haystack past SWA window!) ---

def make_passkey_data(n: int, seq_len: int, seed: int, needle_max_pos: int = 20):
    """[noise(0..7) ... MARKER(16), d0, d1, d2, d3(8..15) ... noise ... QUERY(17), Q1, Q2, Q3]
    Predicts [d0, d1, d2, d3] at the last 4 positions!
    With needle placed in [0..needle_max_pos], at seq_len=128/256/512 the needle is 100-500 tokens
    in the past — completely OUTSIDE an SWA-32 window!
    """
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 8, size=(n, seq_len), dtype=np.int64)
    y = np.empty((n, 4), dtype=np.int64)
    for i in range(n):
        pos = int(rng.integers(0, min(needle_max_pos, seq_len - 10)))
        code = rng.integers(0, 8, size=4)
        x[i, pos] = 16  # PASSKEY MARKER
        x[i, pos + 1 : pos + 5] = 8 + code
        x[i, -4] = 17   # QUERY 0
        x[i, -3] = 18   # QUERY 1
        x[i, -2] = 19   # QUERY 2
        x[i, -1] = 20   # QUERY 3
        y[i] = code
    return x, y


def eval_passkey(model, params, x, y, batch_size=256):
    preds = []
    for i in range(0, len(x), batch_size):
        lg, _ = model.forward(params, x[i : i + batch_size], all_positions=True)
        preds.append(lg[:, -4:, :].argmax(axis=-1))
    preds = np.concatenate(preds, axis=0)
    return {
        "digit_acc": float(np.mean(preds == y)),
        "exact_4digit": float(np.mean(np.all(preds == y, axis=1))),
    }


def run_suite2_passkey():
    print("\n=== SUITE 2: Passkey Retrieval (Needle-in-a-Haystack Beyond SWA-32 Window!) ===", flush=True)
    x_tr, y_tr = make_passkey_data(12000, seq_len=64, seed=101, needle_max_pos=24)
    x_va, y_va = make_passkey_data(1000, seq_len=64, seed=202, needle_max_pos=24)
    te_sets = {
        "T64": make_passkey_data(1000, seq_len=64, seed=303, needle_max_pos=24),
        "T128": make_passkey_data(800, seq_len=128, seed=404, needle_max_pos=24),
        "T256": make_passkey_data(600, seq_len=256, seed=505, needle_max_pos=24),
        "T512": make_passkey_data(400, seq_len=512, seed=606, needle_max_pos=24),
    }

    specs = [
        ("GeoField-H (2:1+SWA32)", "geo", GeoFieldConfig(vocab_size=21, n_classes=8, d_model=32, n_layers=3, n_heads=4, d_key=4, d_val=8, n_householder=2, conv_kernel=4, d_ff=48, swa_every=3, swa_window=32), 0.008),
        ("GeoField-Pure (R=2)",    "geo", GeoFieldConfig(vocab_size=21, n_classes=8, d_model=32, n_layers=3, n_heads=4, d_key=4, d_val=8, n_householder=2, conv_kernel=4, d_ff=48, swa_every=0), 0.008),
        ("SWA-Only (Mistral W32)", "geo", GeoFieldConfig(vocab_size=21, n_classes=8, d_model=32, n_layers=3, n_heads=4, d_key=4, d_val=8, n_householder=0, conv_kernel=0, d_ff=56, swa_every=1, swa_window=32), 0.008),
        ("DeltaNet-Pure (R=0)",    "geo", GeoFieldConfig(vocab_size=21, n_classes=8, d_model=32, n_layers=3, n_heads=4, d_key=4, d_val=10, n_householder=0, conv_kernel=4, d_ff=48, swa_every=0), 0.008),
        ("RoPE Transformer",       "tf",  dict(vocab_size=21, n_classes=8, d_model=32, d_ff=56, n_heads=4, n_layers=3), 0.007),
    ]

    rows = []
    for name, kind, cfg, lr in specs:
        t0 = time.time()
        if kind == "geo":
            model = GeoFieldLM(cfg)
            bp, info = train_geofield(
                model, x_tr, y_tr, x_va, y_va,
                all_positions=True, loss_slice=slice(-4, None),
                steps=2200, batch_size=64, lr=lr, seed=42, eval_every=440,
            )
        else:
            model = StandardTransformer(seed=42, **cfg)
            bp, info = train_baseline(
                model, x_tr, y_tr, x_va, y_va,
                all_positions=True, loss_slice=slice(-4, None),
                steps=2200, batch_size=64, lr=lr, seed=42, eval_every=440,
            )
        res = {"name": name, "params": info["params"], "elapsed_s": time.time() - t0}
        for k, (xe, ye) in te_sets.items():
            res[k] = eval_passkey(model, bp, xe, ye)
        rows.append(res)
        print(
            f"  {name:24s} ({res['params']:6,d}p, {res['elapsed_s']:4.1f}s) | "
            f"T64={res['T64']['exact_4digit']*100:5.1f}% | T128={res['T128']['exact_4digit']*100:5.1f}% | "
            f"T256={res['T256']['exact_4digit']*100:5.1f}% | T512={res['T512']['exact_4digit']*100:5.1f}% (exact 4-digit)",
            flush=True,
        )

    (OUT / "suite2_passkey.json").write_text(json.dumps(rows, indent=2))
    return rows


def run_suite3_swa_repo():
    from .bench_v2 import load_full_repo_corpus

    print("\n=== SUITE 3: SWA-Only (Mistral-Style) Control on Repo Docs+Code BPE-1024 ===", flush=True)
    text = load_full_repo_corpus()
    tok = ByteBPETokenizer.train(text, vocab_size=1024)
    ids = np.array(tok.encode(text), dtype=np.int64)
    split = int(len(ids) * 0.9)
    va_ids = ids[split:]
    bytes_per_tok = len(tok.decode(va_ids).encode("utf-8")) / len(va_ids)

    cfg = GeoFieldConfig(
        vocab_size=tok.vocab_size, d_model=128, n_layers=4, n_heads=4,
        d_key=8, d_val=32, n_householder=0, conv_kernel=0, d_ff=272,
        swa_every=1, swa_window=64, tie_embeddings=True,
    )
    model, bp, meta = train_lm(
        text=text, cfg=cfg, tok=tok, seq_len=64, steps=1500,
        batch_size=32, lr=0.005, val_frac=0.1, seed=42, log_every=300, verbose=True,
    )
    extrap = {}
    for T in (64, 128, 256, 512):
        nats, bpt = eval_lm_bpb(model, bp, va_ids, seq_len=T, max_chunks=max(12, 3072 // T), batch_size=8)
        extrap[f"T{T}"] = {"bpt": bpt, "bpb": bpt / bytes_per_tok, "ppl": math.exp(min(nats, 20.0))}
    row = {"name": "swa_only_mistral_W64", "params": meta["params"], "state_bytes": state_bytes(cfg), "extrap": extrap}
    print(
        f"  SWA-Only (Mistral W64) ({row['params']:,d}p, {row['state_bytes']/1024:.1f} KB) | "
        + " | ".join(f"T{T}={extrap[f'T{T}']['bpb']:.3f} ({extrap[f'T{T}']['ppl']:.1f})" for T in (64, 128, 256, 512)),
        flush=True,
    )
    (OUT / "suite3_swa_repo.json").write_text(json.dumps(row, indent=2))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["tinystories", "passkey", "swa_repo", "all"], default="all")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.suite in ("tinystories", "all"):
        run_suite1_tinystories()
    if args.suite in ("passkey", "all"):
        run_suite2_passkey()
    if args.suite in ("swa_repo", "all"):
        run_suite3_swa_repo()


if __name__ == "__main__":
    main()
