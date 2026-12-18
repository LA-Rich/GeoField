"""
GeoField v6 Upgrade 3: Mixed-Precision Q2/Q3 Hyper-Compression + Teacher-Logit QAD on Qwen3.5-4B.

Compresses Qwen3.5-4B from 4-bit (2,367 MB, originally ~8.4 GB bf16) down to:
  - Q3-Compact (MLP=3b, Attn=3b, Embed=4b -> ~1.88 GB)
  - Q2-Ultra   (MLP=2b, Attn=3b, Embed=4b -> ~1.54 GB, ~5.5x smaller than bf16!)
and recovers language & coding fidelity via Top-32 Teacher-Logit Forward-KL QAD
into lightweight bf16 LoRA recovery adapters (~10-21 MB) on Apple M3 Ultra ($0).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
from mlx_lm import load

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from geofield_distill.v6_upgrades import (
    attach_lora_adapters,
    build_chat_prompt,
    generate_text,
    requantize_qwen35_mixed,
    save_lora_adapters,
)


def build_calibration_sequences(tokenizer, n_seqs: int = 160, seq_len: int = 192, seed: int = 42) -> Tuple[List[List[int]], List[int]]:
    """
    Build leak-free QAD calibration sequences from:
      - 65% WikiText-2 TRAIN split (never test!)
      - 35% Local repo Python source code (geofield_mlx/ & geofield_torch/)
    Plus returns held-out WikiText-2 TEST tokens for exact perplexity evaluation.
    """
    from datasets import load_dataset
    rng = random.Random(seed)

    wt_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    train_text = "\n\n".join(x["text"] for x in wt_train if len(x["text"].strip()) > 40)
    wt_train_ids = tokenizer.encode(train_text)

    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    test_text = "\n\n".join(x["text"] for x in wt_test if x["text"].strip())
    wt_test_ids = tokenizer.encode(test_text)[:4097]

    # Local Python code chunks (strictly inside our own geofield folders)
    py_texts = []
    for pat in ("geofield_mlx/*.py", "geofield_torch/*.py"):
        for fp in sorted(glob.glob(os.path.join(REPO_ROOT, pat))):
            try:
                with open(fp) as f:
                    py_texts.append(f.read())
            except OSError:
                pass
    py_ids = tokenizer.encode("\n\n".join(py_texts)) if py_texts else wt_train_ids

    seqs: List[List[int]] = []
    n_wt = int(n_seqs * 0.65)
    for _ in range(n_wt):
        s = rng.randint(0, max(0, len(wt_train_ids) - seq_len - 2))
        seqs.append(wt_train_ids[s : s + seq_len + 1])
    for _ in range(n_seqs - n_wt):
        s = rng.randint(0, max(0, len(py_ids) - seq_len - 2))
        seqs.append(py_ids[s : s + seq_len + 1])
    rng.shuffle(seqs)
    return seqs, wt_test_ids


def eval_wt2_test_ppl(model, test_ids: List[int], chunk_size: int = 512) -> float:
    model.eval()
    caches = model.make_cache()
    nll_sum = 0.0
    n_tok = 0
    pos = 0
    while pos < len(test_ids) - 1:
        end = min(len(test_ids) - 1, pos + chunk_size)
        inp = mx.array([test_ids[pos:end]], dtype=mx.int32)
        tgt = mx.array([test_ids[pos + 1 : end + 1]], dtype=mx.int32)
        logits = model(inp, cache=caches).astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        nll = -mx.take_along_axis(lp, tgt[..., None], axis=-1).squeeze(-1)
        mx.eval(nll, *[c.state for c in caches])
        nll_sum += float(mx.sum(nll).item())
        n_tok += int(tgt.shape[1])
        pos = end
    return round(math.exp(nll_sum / max(n_tok, 1)), 3)


def bench_speed(model, tokenizer) -> float:
    model.eval()
    msgs = [{"role": "user", "content": "Explain how dynamic programming solves longest increasing subsequence in 4 sentences."}]
    prompt = build_chat_prompt(tokenizer, msgs, enable_thinking=False)
    _, st = generate_text(model, tokenizer, prompt, max_tokens=128, temperature=0.0, cache_mode="stock")
    return st["gen_tok_s"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3.5-4B-MLX-4bit")
    ap.add_argument("--mlp-bits", type=int, default=2)
    ap.add_argument("--attn-bits", type=int, default=3)
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--seq-len", type=int, default=160)
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out-dir", default="results/geofield_distill/qwen35_v6_qad")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"q{args.mlp_bits}mlp_q{args.attn_bits}attn"
    print(f"=== GeoField v6 QAD Hyper-Compression ({tag}) ===", flush=True)

    model, tokenizer = load(args.model)
    seqs, test_ids = build_calibration_sequences(tokenizer, n_seqs=args.steps, seq_len=args.seq_len)

    # 1. Stock 4-bit baseline PPL & speed + cache top-K teacher targets
    stock_ppl = eval_wt2_test_ppl(model, test_ids)
    stock_tps = bench_speed(model, tokenizer)
    print(f"  [stock 4-bit] WT2-4K PPL={stock_ppl} | speed={stock_tps} tok/s", flush=True)

    print(f"  Caching Top-{args.topk} teacher logits for {len(seqs)} sequences...", flush=True)
    t_cache0 = time.time()
    teacher_targets: List[Tuple[mx.array, mx.array, mx.array, mx.array]] = []
    model.eval()
    for seq in seqs:
        inp = mx.array([seq[:-1]], dtype=mx.int32)
        tgt = mx.array([seq[1:]], dtype=mx.int32)
        logits = model(inp).astype(mx.float32)  # (1, T, V)
        # Top-K indices & normalized probs
        top_idx = mx.argpartition(-logits, kth=args.topk - 1, axis=-1)[..., : args.topk]
        top_logits = mx.take_along_axis(logits, top_idx, axis=-1)
        top_probs = mx.softmax(top_logits, axis=-1).astype(mx.float16)
        mx.eval(top_idx, top_probs)
        teacher_targets.append((inp, tgt, top_idx, top_probs))
    print(f"  Cached {len(teacher_targets)} teacher targets in {time.time() - t_cache0:.1f}s", flush=True)

    # 2. Mixed-Precision Re-Quantization (in-place on student!)
    rq_info = requantize_qwen35_mixed(
        model,
        mlp_bits=args.mlp_bits,
        attn_bits=args.attn_bits,
        group_size=args.group_size,
    )
    naive_ppl = eval_wt2_test_ppl(model, test_ids)
    naive_tps = bench_speed(model, tokenizer)
    print(
        f"  [naive {tag}] RAM={rq_info['after_mb']} MB ({rq_info['compression_vs_bf16_8gb']}x vs bf16) | "
        f"WT2-4K PPL={naive_ppl} (delta=+{naive_ppl - stock_ppl:.3f}) | speed={naive_tps} tok/s",
        flush=True,
    )

    # 3. Attach bf16 LoRA QAD Recovery Adapters across ALL 32 layers
    layer_indices = list(range(len(model.layers)))
    target_names = ("out_proj", "o_proj", "down_proj", "gate_proj", "up_proj")
    n_wrapped = attach_lora_adapters(model, rank=args.rank, alpha=args.rank * 2.0, target_names=target_names, layer_indices=layer_indices)
    n_lora_params = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    lora_mb = round(n_lora_params * 2 / 1e6, 1)
    print(f"  Attached {n_wrapped} LoRA QAD adapters ({n_lora_params/1e6:.2f}M params = {lora_mb} MB bf16)", flush=True)

    # 4. Run Top-K Teacher-Logit KL + CE QAD Recovery
    lr_sched = optim.cosine_decay(args.lr, args.steps, end=args.lr * 0.05)
    opt = optim.AdamW(learning_rate=lr_sched, weight_decay=0.01)

    def qad_loss_fn(m, inp, tgt, top_idx, top_probs_f16):
        logits = m(inp).astype(mx.float32)  # (1, T, V)
        # Forward KL over teacher Top-K support
        lse = mx.logsumexp(logits, axis=-1, keepdims=True)
        stu_top_lp = mx.take_along_axis(logits, top_idx, axis=-1) - lse
        tp = top_probs_f16.astype(mx.float32)
        kl = mx.sum(tp * (mx.log(mx.maximum(tp, 1e-8)) - stu_top_lp), axis=-1)
        kl_loss = mx.mean(kl)
        ce_loss = nn.losses.cross_entropy(logits, tgt, reduction="mean")
        return kl_loss + 0.2 * ce_loss

    vg = nn.value_and_grad(model, qad_loss_fn)
    model.train()
    t_train0 = time.time()
    losses = []
    for step, (inp, tgt, top_idx, top_probs) in enumerate(teacher_targets, 1):
        loss, grads = vg(model, inp, tgt, top_idx, top_probs)
        # Clip global grad norm at 1.0
        gnorm_sq = sum(mx.sum(g.astype(mx.float32) ** 2) for _, g in tree_flatten(grads))
        gnorm = mx.sqrt(gnorm_sq + 1e-8)
        scale = mx.minimum(1.0, 1.0 / gnorm)
        grads = tree_map(lambda g: (g * scale).astype(g.dtype), grads)
        opt.update(model, grads)
        mx.eval(loss, model.trainable_parameters(), opt.state)
        lv = float(loss.item())
        losses.append(lv)
        if step % 20 == 0 or step == args.steps:
            mx.clear_cache()
            avg_l = sum(losses[-20:]) / len(losses[-20:])
            print(f"    step {step:3d}/{args.steps} | qad_loss={avg_l:.4f} | elapsed={time.time()-t_train0:.1f}s", flush=True)

    # 5. Evaluate QAD-Recovered Student
    qad_ppl = eval_wt2_test_ppl(model, test_ids)
    qad_tps = bench_speed(model, tokenizer)
    recovered_pct = round(100.0 * (naive_ppl - qad_ppl) / max(naive_ppl - stock_ppl, 1e-6), 1)
    total_mb = round(rq_info["after_mb"] + lora_mb, 1)

    adapter_path = os.path.join(args.out_dir, f"qad_{tag}_lora.safetensors")
    meta = {
        "base_model": args.model,
        "mlp_bits": args.mlp_bits,
        "attn_bits": args.attn_bits,
        "group_size": args.group_size,
        "rank": args.rank,
        "alpha": args.rank * 2.0,
        "target_names": list(target_names),
        "layer_indices": layer_indices,
    }
    save_lora_adapters(model, adapter_path, meta=meta)

    report = {
        "tag": tag,
        "requant": rq_info,
        "lora_mb": lora_mb,
        "total_compressed_mb": total_mb,
        "compression_vs_bf16_8gb": round(8400.0 / total_mb, 2),
        "stock_4bit_wt2_ppl": stock_ppl,
        "naive_requant_wt2_ppl": naive_ppl,
        "qad_recovered_wt2_ppl": qad_ppl,
        "ppl_gap_recovered_pct": recovered_pct,
        "stock_4bit_tok_s": stock_tps,
        "naive_requant_tok_s": naive_tps,
        "qad_recovered_tok_s": qad_tps,
        "train_elapsed_s": round(time.time() - t_train0, 1),
        "adapter_path": adapter_path,
    }
    rep_path = os.path.join(args.out_dir, f"report_{tag}.json")
    with open(rep_path, "w") as f:
        json.dump(report, f, indent=2)

    print(
        f"\n=== QAD SUMMARY ({tag}) ===\n"
        f"  Footprint : {rq_info['before_mb']} MB (4-bit) -> {total_mb} MB ({report['compression_vs_bf16_8gb']}x vs bf16)\n"
        f"  WT2-4K PPL: Stock {stock_ppl} -> Naive {naive_ppl} -> QAD {qad_ppl} ({recovered_pct}% of quant loss recovered!)\n"
        f"  Speed     : Stock {stock_tps} tok/s -> QAD {qad_tps} tok/s\n"
        f"  Saved     : {adapter_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
