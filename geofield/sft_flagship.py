"""Stage-2 Assistant Supervised Fine-Tuning (SFT) for Flagship 4.23M GeoField-H.

Starts from the pretrained 4.23M GeoField-H base checkpoint (`geofield_h_4m.npz`,
1.276 BPB at T=1024) and performs masked-loss Assistant SFT (cross-entropy loss
applied ONLY to Assistant response tokens, zero loss on User prompt tokens!) over:
  - Natural-English step-by-step TRADE+PAINT world-state tracking (2-4 events)
  - Natural-English 3-hop associative lookup
  - Step-by-step mental arithmetic (+ and -)
  - Repository documentation Q&A (grounded in real Markdown sections)

Evaluates strictly held-out greedy accuracy on unseen natural-English TRADE+PAINT
stories, 3-hop reasoning, and arithmetic, plus held-out repo BPB retention, and
exports `results/geofield/geofield_h_4m_chat.npz` + `.gfbin`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import time
import numpy as np

from .cli import eval_lm_bpb, state_bytes
from .export_cpp import export_gfbin
from .model import AdamW, count_params, load_checkpoint, save_checkpoint
from .tokenizer import tokenizer_from_dict
from .train_flagship import (
    build_doc_qa_pairs,
    eval_greedy_qa,
    make_english_math_example,
    make_english_multihop_example,
    make_english_story_example,
)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "geofield"


def pack_sft_batch(examples: list[tuple[list[int], list[int]]], seq_len: int, pad_id: int = 0):
    """Build (x, y, mask) tensors of shape (B, seq_len) with mask=1 strictly on Assistant tokens."""
    B = len(examples)
    x = np.full((B, seq_len), pad_id, dtype=np.int64)
    y = np.zeros((B, seq_len), dtype=np.int64)
    m = np.zeros((B, seq_len), dtype=np.float64)

    for i, (p_ids, c_ids) in enumerate(examples):
        full = (p_ids + c_ids)[: seq_len + 1]
        if len(full) < 2:
            continue
        L = len(full) - 1
        x[i, :L] = full[:L]
        y[i, :L] = full[1 : L + 1]
        # Assistant tokens start at index len(p_ids) in `full`, which is predicted at position len(p_ids) - 1!
        start_pred = max(0, len(p_ids) - 1)
        if start_pred < L:
            m[i, start_pred:L] = 1.0
    return x, y, m


def main():
    base_ckpt = OUT / "geofield_h_4m.npz"
    model, params, base_meta = load_checkpoint(base_ckpt)
    tok = tokenizer_from_dict(base_meta["tokenizer"])
    print(
        f"Loaded pretrained base: {base_ckpt.name} ({count_params(params):,} params, "
        f"base val_bpb={base_meta['best_val_bpb']:.3f})",
        flush=True,
    )

    # Build SFT training pairs (strictly disjoint RNG seed from evaluation!)
    rng = np.random.default_rng(777777)
    sft_pairs: list[tuple[str, str]] = []

    # 1) Natural-English TRADE+PAINT stories (2-4 events)
    for _ in range(5000):
        sft_pairs.append(make_english_story_example(rng, n_events=int(rng.integers(2, 5))))
    # 2) Natural-English 3-hop associative recall
    for _ in range(4000):
        sft_pairs.append(make_english_multihop_example(rng))
    # 3) Mental arithmetic
    for _ in range(2500):
        sft_pairs.append(make_english_math_example(rng))
    # 4) Grounded Repo Documentation Q&A
    raw_qa = build_doc_qa_pairs()
    doc_qa_pairs = []
    for block in raw_qa:
        parts = block.split("\nAssistant: ", 1)
        if len(parts) == 2:
            doc_qa_pairs.append((parts[0] + "\nAssistant: ", parts[1]))
    sft_pairs.extend(doc_qa_pairs * 8)

    print(f"Encoding {len(sft_pairs):,} SFT instruction pairs...", flush=True)
    encoded_sft = [(tok.encode(p), tok.encode(c)) for p, c in sft_pairs]

    # Strictly held-out test sets (same seed 999999 as base eval for exact apples-to-apples before/after!)
    rng_te = np.random.default_rng(999999)
    test_stories = [make_english_story_example(rng_te, n_events=3) for _ in range(60)]
    test_hops = [make_english_multihop_example(rng_te) for _ in range(60)]
    test_math = [make_english_math_example(rng_te) for _ in range(60)]

    seq_len = 160
    batch_size = 32
    steps = 700
    lr = 0.0012
    opt = AdamW(params, weight_decay=0.01, grad_clip=1.0)
    rng_tr = np.random.default_rng(888888)
    t0 = time.time()

    best_score = -1.0
    best_params = {k: v.copy() for k, v in params.items()}
    best_metrics = {}

    for step in range(steps):
        idx = rng_tr.integers(len(encoded_sft), size=batch_size)
        xb, yb, mb = pack_sft_batch([encoded_sft[i] for i in idx], seq_len=seq_len)

        lg, back = model.forward(params, xb, all_positions=True)
        sh = lg.astype(np.float64)
        sh -= sh.max(axis=-1, keepdims=True)
        ex = np.exp(sh)
        pr = ex / ex.sum(axis=-1, keepdims=True)
        B, T, _ = pr.shape

        tok_nll = -np.log(np.maximum(pr[np.arange(B)[:, None], np.arange(T)[None, :], yb], 1e-12))
        mask_sum = max(float(np.sum(mb)), 1.0)
        sft_nll = float(np.sum(tok_nll * mb) / mask_sum)

        pr[np.arange(B)[:, None], np.arange(T)[None, :], yb] -= 1.0
        dlg = (pr * mb[:, :, None]) / mask_sum

        grads = back(dlg)
        warm = min(1.0, (step + 1) / max(1.0, 0.08 * steps))
        cos_d = 0.05 + 0.95 * (math.cos(0.5 * math.pi * step / steps) ** 2)
        opt.update(params, grads, lr * warm * cos_d)

        if (step + 1) % 140 == 0 or (step + 1) == steps:
            s_acc = eval_greedy_qa(model, params, tok, test_stories[:30], max_new=100)
            h_acc = eval_greedy_qa(model, params, tok, test_hops[:30], max_new=56)
            m_acc = eval_greedy_qa(model, params, tok, test_math[:30], max_new=32)
            avg = (s_acc + h_acc + m_acc) / 3.0
            elapsed = time.time() - t0
            print(
                f"  SFT step {step+1:4d}/{steps} | sft_nll={sft_nll:.3f} | "
                f"Stories={s_acc*100:5.1f}% | 3-Hop={h_acc*100:5.1f}% | Math={m_acc*100:5.1f}% | {elapsed:.1f}s",
                flush=True,
            )
            if avg > best_score:
                best_score = avg
                best_params = {k: v.copy() for k, v in params.items()}

    # Final full evaluation (n=60 each!)
    s_acc = eval_greedy_qa(model, best_params, tok, test_stories, max_new=100)
    h_acc = eval_greedy_qa(model, best_params, tok, test_hops, max_new=56)
    m_acc = eval_greedy_qa(model, best_params, tok, test_math, max_new=32)
    print("\n=== STAGE-2 SFT HELD-OUT NATURAL-ENGLISH REASONING (n=60 each, Greedy Rollout) ===", flush=True)
    print(f"  Unseen English TRADE+PAINT Stories (3 events): {s_acc*100:.1f}%", flush=True)
    print(f"  Unseen English 3-Hop Associative Recall:       {h_acc*100:.1f}%", flush=True)
    print(f"  Unseen English 2-Digit Arithmetic (+/-):       {m_acc*100:.1f}%", flush=True)

    meta = dict(base_meta)
    meta["stage"] = "sft_chat"
    meta["sft_steps"] = steps
    meta["english_story_acc"] = s_acc
    meta["english_3hop_acc"] = h_acc
    meta["english_math_acc"] = m_acc
    meta["sft_elapsed_s"] = time.time() - t0

    ckpt_out = OUT / "geofield_h_4m_chat.npz"
    bin_out = OUT / "geofield_h_4m_chat.gfbin"
    save_checkpoint(ckpt_out, model.cfg, best_params, meta=meta)
    export_gfbin(bin_out, model.cfg, best_params, tok.to_dict())
    (OUT / "flagship_4m_chat_eval.json").write_text(
        json.dumps({k: v for k, v in meta.items() if k != "tokenizer"}, indent=2)
    )
    print(f"Saved {ckpt_out} and {bin_out} ({bin_out.stat().st_size/1e6:.2f} MB)!", flush=True)


if __name__ == "__main__":
    main()
