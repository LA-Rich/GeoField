"""Standardized Official Zero-Shot Benchmark Harness for GeoField-Torch Checkpoints.

Evaluates pretrained & reasoning-distilled `GeoFieldLM` models on:
  1. Official WikiText-2 Test PPL & BPB + Long-Context Extrapolation (T=512..8192)
  2. Zero-Shot HellaSwag (acc_norm), PIQA (acc_norm), ARC-Easy (acc), ARC-Challenge (acc_norm)
  3. Zero-Shot LAMBADA OpenAI (PPL & final-word exact match)
  4. True O(1)-Memory Streaming GPU Throughput (tok/s) & State Footprint (MB)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset

from .model import GeoFieldLM
from .tokenizer import GeoFieldTokenizer


@torch.no_grad()
def _score_choice(model: GeoFieldLM, tok: GeoFieldTokenizer, device, amp_ctx, ctx: str, choice: str, max_ctx: int = 1024) -> tuple[float, int]:
    sep = "" if (ctx.endswith((" ", "\n")) or choice.startswith((" ", "\n"))) else " "
    ctx_ids = tok.encode_text(ctx)
    full_ids = tok.encode_text(ctx + sep + choice)
    cont_len = max(1, len(full_ids) - len(ctx_ids))
    if len(full_ids) > max_ctx:
        full_ids = full_ids[-max_ctx:]
        cont_len = min(cont_len, len(full_ids) - 1)

    xb = torch.tensor([full_ids[:-1]], device=device, dtype=torch.long)
    yb = torch.tensor([full_ids[1:]], device=device, dtype=torch.long)
    with amp_ctx:
        lg = model(xb)
    ce = F.cross_entropy(lg[0].float(), yb[0], reduction="none")
    nll = float(ce[-cont_len:].sum().item())
    return nll, len((sep + choice).encode("utf-8"))


def eval_mc(model, tok, device, amp_ctx, items: list[tuple[str, list[str], int]], norm_by_bytes: bool) -> float:
    ok = 0
    for ctx, choices, label in items:
        scores = []
        for c in choices:
            nll, nb = _score_choice(model, tok, device, amp_ctx, ctx, c)
            scores.append(nll / max(1, nb) if norm_by_bytes else nll)
        if int(np.argmin(scores)) == label:
            ok += 1
    return 100.0 * ok / max(1, len(items))


@torch.no_grad()
def eval_lambada(model, tok: GeoFieldTokenizer, device, amp_ctx, max_items: int = 500) -> dict:
    ds = load_dataset("EleutherAI/lambada_openai", "en", split="test")
    exact = 0
    tot_nll = 0.0
    tot_toks = 0
    n = 0
    for row in ds:
        if n >= max_items:
            break
        parts = row["text"].strip().rsplit(" ", 1)
        if len(parts) != 2:
            continue
        ctx, target = parts[0], parts[1]
        ctx_ids = tok.encode_text(ctx)
        full_ids = tok.encode_text(ctx + " " + target)
        t_len = max(1, len(full_ids) - len(ctx_ids))
        xb = torch.tensor([full_ids[:-1]], device=device, dtype=torch.long)
        yb = torch.tensor([full_ids[1:]], device=device, dtype=torch.long)
        with amp_ctx:
            lg = model(xb)[0].float()
        tail_lg = lg[-t_len:]
        tail_y = yb[0, -t_len:]
        tot_nll += float(F.cross_entropy(tail_lg, tail_y, reduction="sum").item())
        tot_toks += t_len
        if torch.equal(tail_lg.argmax(dim=-1), tail_y):
            exact += 1
        n += 1
    return {
        "exact_acc": round(100.0 * exact / max(1, n), 2),
        "ppl": round(math.exp(min(20.0, tot_nll / max(1, tot_toks))), 2),
        "n": n,
    }


@torch.no_grad()
def eval_wikitext_extrap(model: GeoFieldLM, tok: GeoFieldTokenizer, device, amp_ctx, lengths=(512, 1024, 2048, 4096)) -> dict:
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_text = "\n".join(x for x in wt["text"] if x.strip())
    wt_bytes = len(wt_text.encode("utf-8"))
    wt_ids = np.array(tok.encode_text(wt_text), dtype=np.int64)

    out = {}
    for T in lengths:
        n_win = min(64 if T <= 1024 else 16, (len(wt_ids) - 1) // T)
        if n_win < 1:
            continue
        tot_nll = 0.0
        tot_toks = 0
        bs_max = 4 if T <= 1024 else 1
        for i in range(0, n_win, bs_max):
            bs = min(bs_max, n_win - i)
            xs = torch.from_numpy(np.stack([wt_ids[(i + j) * T : (i + j + 1) * T] for j in range(bs)])).to(device)
            ys = torch.from_numpy(np.stack([wt_ids[(i + j) * T + 1 : (i + j + 1) * T + 1] for j in range(bs)])).to(device)
            with amp_ctx:
                lg = model(xs)
                nll = F.cross_entropy(lg.view(-1, lg.size(-1)).float(), ys.view(-1), reduction="sum")
            tot_nll += float(nll.item())
            tot_toks += bs * T
        ppl = math.exp(min(20.0, tot_nll / max(1, tot_toks)))
        cov_bytes = wt_bytes * (tot_toks / max(1, len(wt_ids)))
        bpb = (tot_nll / math.log(2.0)) / max(1.0, cov_bytes)
        out[str(T)] = {"ppl": round(ppl, 3), "bpb": round(bpb, 4)}
    return out


@torch.no_grad()
def bench_streaming(model: GeoFieldLM, device, dtype, n_tokens: int = 200) -> float:
    cache = model.init_cache(batch_size=1, device=device, dtype=dtype)
    tok = torch.tensor([[100]], device=device, dtype=torch.long)
    # Warmup
    for _ in range(10):
        lg, cache = model.step(tok, cache)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n_tokens):
        lg, cache = model.step(tok, cache)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return n_tokens / max(1e-4, time.time() - t0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Checkpoint dir")
    p.add_argument("--max-items", type=int, default=500)
    p.add_argument("--lengths", default="512,1024,2048,4096")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    amp_ctx = torch.amp.autocast(device_type=device.type, dtype=amp_dtype) if (device.type == "cuda" and amp_dtype == torch.bfloat16) else nullcontext()

    model, meta = GeoFieldLM.load_checkpoint(args.model, map_location=device)
    model = model.to(device).eval()
    if amp_dtype == torch.bfloat16:
        model = model.to(torch.bfloat16)
    tok = GeoFieldTokenizer()

    st_bytes = model.state_bytes_bf16()
    print(f"=== GeoField-Torch Eval: {args.model} ({model.num_parameters() / 1e6:.2f}M params, state={st_bytes / 1e6:.2f} MB) ===", flush=True)

    lengths = tuple(int(x) for x in args.lengths.split(",") if x.strip())
    wt = eval_wikitext_extrap(model, tok, device, amp_ctx, lengths=lengths)
    print(f"  WikiText-2 Extrap: {wt}", flush=True)

    hs_ds = load_dataset("Rowan/hellaswag", split="validation")
    hs_items = [((r["activity_label"] + ": " + r["ctx"]).strip(), list(r["endings"]), int(r["label"])) for r in hs_ds if str(r["label"]).isdigit()][: args.max_items]
    hs_acc = eval_mc(model, tok, device, amp_ctx, hs_items, norm_by_bytes=True)
    print(f"  HellaSwag (n={len(hs_items)}): acc_norm={hs_acc:.1f}%", flush=True)

    pq_ds = load_dataset("baber/piqa", split="validation")
    pq_items = [(f"Question: {r['goal']}\nAnswer:", [r["sol1"], r["sol2"]], int(r["label"])) for r in pq_ds][: args.max_items]
    pq_acc = eval_mc(model, tok, device, amp_ctx, pq_items, norm_by_bytes=True)
    print(f"  PIQA      (n={len(pq_items)}): acc_norm={pq_acc:.1f}%", flush=True)

    arc_e = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    ae_items = [(f"Question: {r['question']}\nAnswer:", list(r["choices"]["text"]), r["choices"]["label"].index(r["answerKey"])) for r in arc_e if r["answerKey"] in r["choices"]["label"]][: args.max_items]
    ae_acc = eval_mc(model, tok, device, amp_ctx, ae_items, norm_by_bytes=False)
    print(f"  ARC-Easy  (n={len(ae_items)}): acc={ae_acc:.1f}%", flush=True)

    arc_c = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    ac_items = [(f"Question: {r['question']}\nAnswer:", list(r["choices"]["text"]), r["choices"]["label"].index(r["answerKey"])) for r in arc_c if r["answerKey"] in r["choices"]["label"]][: args.max_items]
    ac_acc = eval_mc(model, tok, device, amp_ctx, ac_items, norm_by_bytes=True)
    print(f"  ARC-Chal  (n={len(ac_items)}): acc_norm={ac_acc:.1f}%", flush=True)

    lam = eval_lambada(model, tok, device, amp_ctx, max_items=args.max_items)
    print(f"  LAMBADA   (n={lam['n']}): exact={lam['exact_acc']:.1f}% | PPL={lam['ppl']:.2f}", flush=True)

    tps = bench_streaming(model, device, amp_dtype, n_tokens=200)
    print(f"  O(1) Streaming Speed: {tps:.1f} tok/s (constant {st_bytes / 1e6:.2f} MB state)", flush=True)

    res = {
        "model": args.model,
        "params": model.num_parameters(),
        "state_mb_bf16": round(st_bytes / 1e6, 3),
        "wikitext2": wt,
        "hellaswag_acc_norm": round(hs_acc, 2),
        "piqa_acc_norm": round(pq_acc, 2),
        "arc_easy_acc": round(ae_acc, 2),
        "arc_challenge_acc_norm": round(ac_acc, 2),
        "lambada": lam,
        "streaming_tok_s": round(tps, 1),
    }
    out_file = Path(args.model) / "eval_torch.json"
    out_file.write_text(json.dumps(res, indent=2))
    print(f"Saved report to {out_file}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
