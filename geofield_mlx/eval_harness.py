"""Standard Public Zero-Shot LLM Evaluation Harness for GeoField-MLX Models.

Evaluates any saved GeoFieldMLX (or RoPE Transformer) checkpoint on real community
benchmarks directly comparable to GPT-2 Small (124M), SmolLM-135M, and Llama-2:
  1. Official WikiText-2 Test (BPB & PPL)
  2. FineWeb-Edu 1x -> 8x Long-Context Extrapolation (T=512, 1024, 2048, 4096)
  3. TinyStories Held-Out 400 Stories (BPB & PPL)
  4. HellaSwag (zero-shot 4-way normalized completion accuracy)
  5. PIQA (zero-shot 2-way physical commonsense accuracy)
  6. ARC-Easy (zero-shot 4-way science QA accuracy)
  7. LAMBADA OpenAI (zero-shot last-word exact-match accuracy & perplexity)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
import mlx.core as mx
import mlx.nn as nn
import numpy as np
import sentencepiece as sp

from .model import GeoFieldMLX, count_mlx_params
from .train import eval_shard

ROOT = Path(__file__).resolve().parent.parent
_PKG_TOK = Path(__file__).resolve().parent / "tokenizer.model"
_DATA_TOK = ROOT / "data" / "weight_rings" / "tokenizer.model"
TOK_PATH = _PKG_TOK if _PKG_TOK.exists() else _DATA_TOK
DATA_V2 = ROOT / "data" / "geofield_mlx"


def _score_continuation(model: GeoFieldMLX, prompt_ids: list[int], cont_ids: list[int], max_len: int = 512) -> float:
    """Return sum of log-probabilities of `cont_ids` given `prompt_ids`."""
    full = prompt_ids + cont_ids
    if len(full) > max_len:
        trim = len(full) - max_len
        full = full[trim:]
        p_len = max(1, len(prompt_ids) - trim)
    else:
        p_len = len(prompt_ids)
    x = mx.array([full[:-1]], dtype=mx.int32)
    y = mx.array([full[1:]], dtype=mx.int32)
    lg = model(x).astype(mx.float32)
    # Cross-entropy per position -> negative log-prob
    nll = nn.losses.cross_entropy(lg, y, reduction="none")[0]
    mx.eval(nll)
    # Continuation tokens are predicted at positions [p_len - 1 .. len(full) - 2]
    start = max(0, p_len - 1)
    return -float(mx.sum(nll[start:]).item())


def eval_mc_task(model: GeoFieldMLX, tok, items: list[tuple[str, list[str], int]], max_items: int = 400) -> dict:
    """Evaluate zero-shot multiple choice using both raw and byte-length-normalized log-likelihood."""
    raw_ok = 0
    norm_ok = 0
    bos = tok.bos_id()
    sub = items[:max_items]
    for ctx, choices, gold in sub:
        p_ids = [bos] + tok.encode(ctx)
        raw_scores = []
        norm_scores = []
        for ch in choices:
            c_ids = tok.encode(ch.strip())
            if not c_ids:
                c_ids = [tok.unk_id()]
            ll = _score_continuation(model, p_ids, c_ids)
            raw_scores.append(ll)
            norm_scores.append(ll / max(1, len(ch.strip())))
        if int(np.argmax(raw_scores)) == gold:
            raw_ok += 1
        if int(np.argmax(norm_scores)) == gold:
            norm_ok += 1
    n = max(1, len(sub))
    return {"acc": raw_ok / n, "acc_norm": norm_ok / n, "n": n}


def eval_lambada(model: GeoFieldMLX, tok, texts: list[str], max_items: int = 400) -> dict:
    """Zero-shot LAMBADA: predict the final word of each passage greedily."""
    bos = tok.bos_id()
    exact = 0
    total_nll = 0.0
    total_toks = 0
    sub = texts[:max_items]
    for txt in sub:
        parts = txt.strip().rsplit(" ", 1)
        if len(parts) != 2:
            continue
        ctx, target_word = parts[0], parts[1]
        p_ids = [bos] + tok.encode(ctx)
        t_ids = tok.encode(target_word)
        if not t_ids:
            continue
        full = p_ids + t_ids
        x = mx.array([full[:-1]], dtype=mx.int32)
        y = mx.array([full[1:]], dtype=mx.int32)
        lg = model(x).astype(mx.float32)[0]
        start = len(p_ids) - 1
        preds = np.array(mx.argmax(lg[start:], axis=-1)).tolist()
        nll = nn.losses.cross_entropy(lg[start:], y[0, start:], reduction="sum")
        mx.eval(nll)
        total_nll += float(nll.item())
        total_toks += len(t_ids)
        if preds == t_ids:
            exact += 1
    n = max(1, len(sub))
    return {
        "exact_acc": exact / n,
        "ppl": math.exp(min(total_nll / max(1, total_toks), 20.0)),
        "n": n,
    }


def run_eval_harness(model_dir: Path, max_items: int = 400, save_json: Path | None = None):
    from datasets import load_dataset

    t0 = time.time()
    from .fast_infer import load_geofield_any
    model, _, _, meta, qcfg = load_geofield_any(model_dir)
    tok = sp.SentencePieceProcessor(model_file=str(TOK_PATH))
    n_params = count_mlx_params(model)
    q_tag = f" | {qcfg['recipe']}" if (qcfg and "recipe" in qcfg) else (f" | q{qcfg['bits']}_g{qcfg['group_size']}" if qcfg else " | bf16")
    print(f"=== OFFICIAL LLM EVAL HARNESS: {model_dir.name} ({n_params:,} raw tensors{q_tag}) ===", flush=True)

    results = {"model": str(model_dir), "params": n_params}

    # 1) Perplexity & 8x Extrapolation (WikiText-2, TinyStories, FineWeb-Edu)
    if (DATA_V2 / "val_wikitext2.bin").exists():
        wt_va = np.fromfile(DATA_V2 / "val_wikitext2.bin", dtype=np.uint16)
        wt_bpt = json.loads((DATA_V2 / "val_wikitext2.json").read_text())["bytes_per_tok"]
        ev_wt = eval_shard(model, wt_va, wt_bpt, seq_len=512, max_chunks=200, batch_size=4)
        results["wikitext2"] = ev_wt
        print(f"  WikiText-2 Test (T=512):    BPB={ev_wt['bpb']:.4f} | PPL={ev_wt['ppl']:.2f}", flush=True)

    if (DATA_V2 / "val_tinystories.bin").exists():
        ts_va = np.fromfile(DATA_V2 / "val_tinystories.bin", dtype=np.uint16)
        ts_bpt = json.loads((DATA_V2 / "val_tinystories.json").read_text())["bytes_per_tok"]
        ev_ts = eval_shard(model, ts_va, ts_bpt, seq_len=256, max_chunks=80, batch_size=4)
        results["tinystories"] = ev_ts
        print(f"  TinyStories Held-Out (256): BPB={ev_ts['bpb']:.4f} | PPL={ev_ts['ppl']:.2f}", flush=True)

    if (DATA_V2 / "val_fineweb.bin").exists():
        fw_va = np.fromfile(DATA_V2 / "val_fineweb.bin", dtype=np.uint16)
        fw_bpt = json.loads((DATA_V2 / "val_fineweb.json").read_text())["bytes_per_tok"]
        ext = {}
        for T in (512, 1024, 2048, 4096):
            ev = eval_shard(model, fw_va, fw_bpt, seq_len=T, max_chunks=max(8, 16384 // T), batch_size=max(1, 4 // (T // 512)))
            ext[f"T{T}"] = ev
        results["fineweb_extrap"] = ext
        print(
            "  FineWeb-Edu Extrap:         "
            + " | ".join(f"T{T}={ext[f'T{T}']['bpb']:.3f} ({ext[f'T{T}']['ppl']:.1f})" for T in (512, 1024, 2048, 4096)),
            flush=True,
        )

    # 2) Zero-Shot HellaSwag (chance = 25%)
    ds_hs = load_dataset("Rowan/hellaswag", split="validation")
    hs_items = [(r["ctx"], r["endings"], int(r["label"])) for r in ds_hs if str(r["label"]).isdigit()]
    res_hs = eval_mc_task(model, tok, hs_items, max_items=max_items)
    results["hellaswag"] = res_hs
    print(f"  HellaSwag (n={res_hs['n']}, chance=25%): acc={res_hs['acc']*100:.1f}% | acc_norm={res_hs['acc_norm']*100:.1f}%", flush=True)

    # 3) Zero-Shot PIQA (chance = 50%)
    ds_pq = load_dataset("baber/piqa", split="validation")
    pq_items = [(f"Goal: {r['goal']}\nSolution:", [r["sol1"], r["sol2"]], int(r["label"])) for r in ds_pq]
    res_pq = eval_mc_task(model, tok, pq_items, max_items=max_items)
    results["piqa"] = res_pq
    print(f"  PIQA      (n={res_pq['n']}, chance=50%): acc={res_pq['acc']*100:.1f}% | acc_norm={res_pq['acc_norm']*100:.1f}%", flush=True)

    # 4) Zero-Shot ARC-Easy (chance = 25%)
    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    arc_items = []
    for r in ds_arc:
        labels = r["choices"]["label"]
        texts = r["choices"]["text"]
        if r["answerKey"] in labels:
            arc_items.append((f"Question: {r['question']}\nAnswer:", texts, labels.index(r["answerKey"])))
    res_arc = eval_mc_task(model, tok, arc_items, max_items=max_items)
    results["arc_easy"] = res_arc
    print(f"  ARC-Easy  (n={res_arc['n']}, chance=25%): acc={res_arc['acc']*100:.1f}% | acc_norm={res_arc['acc_norm']*100:.1f}%", flush=True)

    # 5) Zero-Shot LAMBADA OpenAI
    ds_lm = load_dataset("EleutherAI/lambada_openai", "en", split="test")
    lm_texts = [r["text"] for r in ds_lm]
    res_lm = eval_lambada(model, tok, lm_texts, max_items=max_items)
    results["lambada"] = res_lm
    print(f"  LAMBADA   (n={res_lm['n']}):             exact={res_lm['exact_acc']*100:.1f}% | ppl={res_lm['ppl']:.2f}", flush=True)

    results["elapsed_s"] = time.time() - t0
    out_p = save_json or (model_dir / "eval_harness.json")
    out_p.write_text(json.dumps(results, indent=2))
    print(f"Saved full harness report to {out_p} ({results['elapsed_s']:.1f}s)!", flush=True)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-items", type=int, default=400)
    args = ap.parse_args()
    run_eval_harness(Path(args.model), max_items=args.max_items)
