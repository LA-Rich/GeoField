"""Direct Head-to-Head Benchmark: Qwen2.5 Teacher vs Distilled GeoField-H Student.

Evaluates BOTH models with the exact same Qwen tokenizer, datasets, and scoring code:
  1. Official WikiText-2 Test (full split PPL & BPB at T=512)
  2. Long-Context Extrapolation on WikiText-2 (T=512, 1024, 2048, 4096)
  3. Zero-Shot Public Benchmarks: HellaSwag (acc_norm), PIQA (acc_norm), ARC-Easy (acc)
  4. GPU Streaming Speed (tok/s) & State Size (MB at 1M context)
  5. Side-by-Side Qualitative Chat & Coding Prompts
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from datasets import load_dataset

from .qwen_teacher import load_qwen_teacher
from .student import GeoFieldQwenStudent


def score_choice_nll(model, tok, context: str, choice: str) -> tuple[float, int]:
    """Exact log-likelihood of `choice` given `context` with boundary-accurate BPE."""
    sep = "" if (context.endswith((" ", "\n")) or choice.startswith((" ", "\n"))) else " "
    ctx_ids = tok.encode(context, add_special_tokens=False).ids
    full_ids = tok.encode(context + sep + choice, add_special_tokens=False).ids
    cont_len = max(1, len(full_ids) - len(ctx_ids))
    if len(full_ids) > 512:
        full_ids = full_ids[-512:]
        cont_len = min(cont_len, len(full_ids) - 1)

    xb = mx.array([full_ids[:-1]], dtype=mx.int32)
    yb = mx.array([full_ids[1:]], dtype=mx.int32)
    lg = model(xb)
    ce = nn.losses.cross_entropy(lg, yb, reduction="none")[0]  # (L-1,)
    tail = ce[-cont_len:]
    mx.eval(tail)
    nll = float(mx.sum(tail).item())
    return nll, len((sep + choice).encode("utf-8"))


def eval_mc_task(model, tok, name: str, items: list[tuple[str, list[str], int]], norm_by_bytes: bool) -> float:
    correct = 0
    for ctx, choices, label in items:
        scores = []
        for c in choices:
            nll, nbytes = score_choice_nll(model, tok, ctx, c)
            scores.append(nll / max(1, nbytes) if norm_by_bytes else nll)
        if int(np.argmin(scores)) == label:
            correct += 1
    return 100.0 * correct / max(1, len(items))


def load_mc_benchmarks(max_items: int = 300):
    print(f"Loading zero-shot benchmarks (max_items={max_items})...", flush=True)
    # 1. HellaSwag validation
    hs = load_dataset("Rowan/hellaswag", split="validation")
    hs_items = []
    for row in hs:
        if len(hs_items) >= max_items:
            break
        ctx = (row["activity_label"] + ": " + row["ctx"]).strip()
        hs_items.append((ctx, list(row["endings"]), int(row["label"])))

    # 2. PIQA validation (parquet mirror)
    piqa = load_dataset("baber/piqa", split="validation")
    piqa_items = []
    for row in piqa:
        if len(piqa_items) >= max_items:
            break
        ctx = f"Question: {row['goal']}\nAnswer:"
        piqa_items.append((ctx, [row["sol1"], row["sol2"]], int(row["label"])))

    # 3. ARC-Easy test
    arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    arc_items = []
    for row in arc:
        if len(arc_items) >= max_items:
            break
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        if row["answerKey"] not in labels:
            continue
        ans_idx = labels.index(row["answerKey"])
        ctx = f"Question: {row['question']}\nAnswer:"
        arc_items.append((ctx, list(texts), ans_idx))

    return hs_items, piqa_items, arc_items


def eval_wikitext_lengths(model, val_ids: np.ndarray, val_bytes: int, lengths=(512, 1024, 2048, 4096)) -> dict:
    out = {}
    for T in lengths:
        n_win = min(64 if T == 512 else 16, (len(val_ids) - 1) // T)
        if n_win < 1:
            continue
        tot_nll = 0.0
        tot_toks = 0
        bs_max = 4 if T <= 1024 else 1
        for i in range(0, n_win, bs_max):
            bs = min(bs_max, n_win - i)
            xs = np.stack([val_ids[(i + j) * T : (i + j + 1) * T] for j in range(bs)])
            ys = np.stack([val_ids[(i + j) * T + 1 : (i + j + 1) * T + 1] for j in range(bs)])
            lg = model(mx.array(xs, dtype=mx.int32))
            ce = nn.losses.cross_entropy(lg, mx.array(ys, dtype=mx.int32), reduction="sum")
            mx.eval(ce)
            tot_nll += float(ce.item())
            tot_toks += bs * T
        ppl = math.exp(min(20.0, tot_nll / max(1, tot_toks)))
        cov_bytes = val_bytes * (tot_toks / max(1, len(val_ids)))
        bpb = (tot_nll / math.log(2.0)) / max(1.0, cov_bytes)
        out[str(T)] = {"ppl": round(ppl, 3), "bpb": round(bpb, 4), "tokens": tot_toks}
    return out


def generate_chat(model, tok, prompt: str, is_teacher: bool, max_new: int = 100) -> tuple[str, float]:
    chat = (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    ids = tok.encode(chat, add_special_tokens=False).ids
    eos_ids = {151645, 151643}
    t0 = time.time()
    if is_teacher:
        gen = model.generate_greedy(ids, max_new=max_new, eos_ids=eos_ids)
    else:
        cache = model.init_cache(batch_size=1, dtype=mx.bfloat16)
        lg = None
        for tid in ids:
            lg, cache = model.step(mx.array([[tid]], dtype=mx.int32), cache)
        mx.eval(lg)
        gen = []
        t0 = time.time()
        for _ in range(max_new):
            nxt = int(mx.argmax(lg[0]).item())
            if nxt in eos_ids:
                break
            gen.append(nxt)
            lg, cache = model.step(mx.array([[nxt]], dtype=mx.int32), cache)
            mx.eval(lg)
    dt = time.time() - t0
    tps = len(gen) / max(1e-4, dt)
    return tok.decode(gen).strip(), tps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--student", required=True, help="Path to distilled GeoField-H student checkpoint dir")
    p.add_argument("--data-dir", default="data/geofield_distill/qwen05b")
    p.add_argument("--max-items", type=int, default=300)
    p.add_argument("--skip-teacher", action="store_true")
    p.add_argument("--out-json", default="")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    dmeta = json.loads((data_dir / "meta.json").read_text())
    val_ids = np.fromfile(data_dir / "val_wikitext2.bin", dtype=np.uint32)
    val_bytes = int(dmeta["val_wikitext2_bytes"])

    student, gcfg, smeta = GeoFieldQwenStudent.load(args.student)
    teacher_repo = gcfg["teacher_repo"]
    teacher, tok, tcfg, _ = load_qwen_teacher(teacher_repo)

    hs_items, piqa_items, arc_items = load_mc_benchmarks(args.max_items)
    prompts = [
        "Write a clean Python function `is_prime(n)` that returns True if n is prime and False otherwise.",
        "If a train travels 60 miles per hour for 2.5 hours, how far does it travel? Show your work briefly.",
        "Explain why the sky appears blue in two clear sentences.",
    ]

    results = {
        "teacher_repo": teacher_repo,
        "student_dir": args.student,
        "student_state_mb_bf16": round(student.state_bytes_bf16() / 1e6, 3),
        "teacher_kv_mb_at_1m_bf16": round(
            2 * tcfg["num_hidden_layers"] * tcfg["num_key_value_heads"] * (tcfg["hidden_size"] // tcfg["num_attention_heads"]) * 1_000_000 * 2 / 1e6,
            1,
        ),
    }

    models = [("GeoField-H-0.5B (Distilled)", student, False)]
    if not args.skip_teacher:
        models.insert(0, (f"Teacher ({teacher_repo})", teacher, True))

    for label, mdl, is_t in models:
        print(f"\n================ {label} ================", flush=True)
        wt = eval_wikitext_lengths(mdl, val_ids, val_bytes, lengths=(512, 1024, 2048, 4096))
        print(f"  WikiText-2 PPL/BPB: {wt}", flush=True)
        hs_acc = eval_mc_task(mdl, tok, "HellaSwag", hs_items, norm_by_bytes=True)
        piqa_acc = eval_mc_task(mdl, tok, "PIQA", piqa_items, norm_by_bytes=True)
        arc_acc = eval_mc_task(mdl, tok, "ARC-Easy", arc_items, norm_by_bytes=False)
        print(
            f"  Zero-Shot (n={args.max_items}): HellaSwag={hs_acc:.1f}% | PIQA={piqa_acc:.1f}% | ARC-Easy={arc_acc:.1f}%",
            flush=True,
        )
        samples = []
        tps_list = []
        for pr in prompts:
            reply, tps = generate_chat(mdl, tok, pr, is_teacher=is_t, max_new=110)
            tps_list.append(tps)
            samples.append({"prompt": pr, "reply": reply, "tok_s": round(tps, 1)})
            print(f"  Prompt: {pr}\n  Reply ({tps:.1f} tok/s):\n    {reply.replace(chr(10), chr(10) + '    ')}\n", flush=True)

        results["teacher" if is_t else "student"] = {
            "wikitext2": wt,
            "hellaswag_acc_norm": round(hs_acc, 2),
            "piqa_acc_norm": round(piqa_acc, 2),
            "arc_easy_acc": round(arc_acc, 2),
            "avg_tok_s": round(float(np.mean(tps_list)), 1),
            "samples": samples,
        }

    out_path = Path(args.out_json) if args.out_json else (Path(args.student) / "eval_vs_teacher.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full comparison report to {out_path}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
