"""Train and evaluate the Flagship ~4.2M-parameter GeoField-H (v2) Interactive Model.

Architecture:
  GeoField-H: 6 layers ([Geo, Geo, SWA-64, Geo, Geo, SWA-64]), D=256, H=8,
  d_key=8, d_val=32, R=2 exact-orthogonal Householder pairs, conv_kernel=4,
  d_ff=512, Byte-Level BPE-2048, tied embeddings.
  Total parameters: ~4.1M | Constant O(1) streaming state: ~312 KB (zero KV growth!).

Training Corpus (~3.6 MB combined):
  1. All 36 Markdown docs & 302 Python files from this repository (~2.16 MB)
  2. Natural-English Q&A derived from repository documentation headings & sections
  3. Natural-English step-by-step reasoning episodes (TRADE+PAINT world-state tracking,
     3-hop associative lookup, and mental arithmetic) in clean User:/Assistant: format!

Evaluates (strictly held-out):
  - Held-out validation BPB & token PPL from T=128 (1x) to T=1024 (8x OOD!)
  - Unseen natural-English TRADE+PAINT world-state tracking accuracy (greedy generation!)
  - Unseen natural-English 3-hop associative reasoning accuracy (greedy generation!)
  - Exports `results/geofield/geofield_h_4m.npz` and `results/geofield/geofield_h_4m.gfbin`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import time
import numpy as np

from .bpe import ByteBPETokenizer
from .cli import eval_lm_bpb, state_bytes
from .export_cpp import export_gfbin
from .model import AdamW, GeoFieldConfig, GeoFieldLM, count_params, save_checkpoint

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "geofield"

NAMES = ["Alice", "Bob", "Carol", "Dave"]
VEHICLES = ["car", "truck", "bike", "van"]
COLORS = ["red", "blue", "green", "yellow"]
KEYS = ["A", "B", "C", "D", "E", "F", "G", "H"]


def make_english_story_example(rng: np.random.Generator, n_events: int = 3) -> tuple[str, str]:
    """Generate a natural-English TRADE+PAINT story + step-by-step Assistant answer."""
    objs = rng.permutation(4)
    cols = rng.permutation(4)
    owner_of = objs.copy()  # owner_of[p] = vehicle idx
    color_of = np.empty(4, dtype=int)
    for p in range(4):
        color_of[objs[p]] = cols[p]

    order = rng.permutation(4)
    lines = []
    for p in order:
        lines.append(f"{NAMES[p]} has a {COLORS[cols[p]]} {VEHICLES[objs[p]]}.")

    trace = []
    for _ in range(n_events):
        if rng.random() < 0.55:
            pa, pb = rng.choice(4, size=2, replace=False)
            lines.append(f"{NAMES[pa]} and {NAMES[pb]} trade vehicles.")
            owner_of[pa], owner_of[pb] = owner_of[pb], owner_of[pa]
            trace.append(
                f"After {NAMES[pa]} and {NAMES[pb]} trade, "
                f"{NAMES[pa]} has the {COLORS[color_of[owner_of[pa]]]} {VEHICLES[owner_of[pa]]} and "
                f"{NAMES[pb]} has the {COLORS[color_of[owner_of[pb]]]} {VEHICLES[owner_of[pb]]}."
            )
        else:
            pa = int(rng.integers(4))
            obj = int(owner_of[pa])
            cnew = int(rng.choice([c for c in range(4) if c != color_of[obj]]))
            lines.append(f"{NAMES[pa]} paints their vehicle {COLORS[cnew]}.")
            color_of[obj] = cnew
            trace.append(f"{NAMES[pa]}'s {VEHICLES[obj]} is now {COLORS[cnew]}.")

    pq = int(rng.integers(4))
    ans_color = COLORS[color_of[owner_of[pq]]]
    ans_veh = VEHICLES[owner_of[pq]]
    prompt = (
        "User: " + " ".join(lines) + f" What color is {NAMES[pq]}'s vehicle?\n"
        "Assistant: "
    )
    completion = " ".join(trace) + f" Therefore {NAMES[pq]}'s {ans_veh} is {ans_color}. Answer: {ans_color}\n\n"
    return prompt, completion


def make_english_multihop_example(rng: np.random.Generator) -> tuple[str, str]:
    perm = rng.permutation(6)
    order = rng.permutation(6)
    pairs = ", ".join(f"{KEYS[k]}->{KEYS[perm[k]]}" for k in order)
    s = int(rng.integers(6))
    h1 = int(perm[s])
    h2 = int(perm[h1])
    h3 = int(perm[h2])
    prompt = f"User: Mapping: {pairs}. Follow 3 hops starting from {KEYS[s]}.\nAssistant: "
    completion = f"Hop 1: {KEYS[s]}->{KEYS[h1]}. Hop 2: {KEYS[h1]}->{KEYS[h2]}. Hop 3: {KEYS[h2]}->{KEYS[h3]}. Answer: {KEYS[h3]}\n\n"
    return prompt, completion


def make_english_math_example(rng: np.random.Generator) -> tuple[str, str]:
    a = int(rng.integers(10, 99))
    b = int(rng.integers(10, 99))
    op = int(rng.integers(2))
    if op == 0:
        ans = a + b
        prompt = f"User: Compute {a} + {b}.\nAssistant: "
        completion = f"{a} + {b} = {ans}. Answer: {ans}\n\n"
    else:
        if a < b:
            a, b = b, a
        ans = a - b
        prompt = f"User: Compute {a} - {b}.\nAssistant: "
        completion = f"{a} - {b} = {ans}. Answer: {ans}\n\n"
    return prompt, completion


def build_doc_qa_pairs() -> list[str]:
    """Extract clean User:/Assistant: Q&A pairs from repository Markdown sections."""
    qa = []
    for p in sorted(ROOT.glob("*.md")):
        txt = p.read_text(encoding="utf-8", errors="replace")
        # Split by ## headings
        secs = re.split(r"\n(?=## )", txt)
        title = p.stem.replace("_", " ")
        for sec in secs[:12]:
            lines = sec.strip().splitlines()
            if len(lines) < 3:
                continue
            hdr = lines[0].lstrip("# ").strip()
            body = "\n".join(lines[1:]).strip()
            if len(body) < 80 or len(body) > 1200:
                continue
            qa.append(f"User: Explain {hdr} ({title}).\nAssistant: {body}\n\n")
    return qa


def build_training_and_val_corpora():
    # 1) Repo Markdown + Python
    doc_chunks = []
    for p in sorted(ROOT.glob("*.md")):
        doc_chunks.append(f"\n\n=== DOC: {p.name} ===\n" + p.read_text(encoding="utf-8", errors="replace"))
    py_chunks = []
    for p in sorted(ROOT.rglob("*.py")):
        if "__pycache__" in str(p):
            continue
        rel = p.relative_to(ROOT)
        py_chunks.append(f"\n\n=== CODE: {rel} ===\n" + p.read_text(encoding="utf-8", errors="replace"))

    raw_repo = "".join(doc_chunks + py_chunks)
    split_char = int(len(raw_repo) * 0.92)
    repo_tr = raw_repo[:split_char]
    repo_va = raw_repo[split_char:]

    # 2) Interactive Q&A + Reasoning episodes (strictly separate RNG seeds for train vs test!)
    rng_tr = np.random.default_rng(202601)
    qa_blocks = build_doc_qa_pairs()
    reasoning_tr = []
    for _ in range(2800):
        p, c = make_english_story_example(rng_tr, n_events=int(rng_tr.integers(2, 5)))
        reasoning_tr.append(p + c)
    for _ in range(2200):
        p, c = make_english_multihop_example(rng_tr)
        reasoning_tr.append(p + c)
    for _ in range(1500):
        p, c = make_english_math_example(rng_tr)
        reasoning_tr.append(p + c)
    # Interleave Q&A + reasoning cleanly
    all_dialog = qa_blocks * 3 + reasoning_tr
    rng_tr.shuffle(all_dialog)
    dialog_tr = "".join(all_dialog)

    # Strictly held-out test prompts for greedy reasoning accuracy evaluation
    rng_te = np.random.default_rng(999999)
    test_stories = [make_english_story_example(rng_te, n_events=3) for _ in range(60)]
    test_hops = [make_english_multihop_example(rng_te) for _ in range(60)]

    train_text = repo_tr + "\n\n" + dialog_tr
    return train_text, repo_va, test_stories, test_hops


def eval_greedy_qa(model: GeoFieldLM, params, tok: ByteBPETokenizer, examples: list[tuple[str, str]], max_new: int = 96) -> float:
    correct = 0
    for prompt, gold_comp in examples:
        m_gold = re.search(r"Answer:\s*([A-Za-z0-9]+)", gold_comp)
        gold = m_gold.group(1).strip().lower() if m_gold else ""
        ptoks = tok.encode(prompt)
        gen = model.generate(params, ptoks, max_new_tokens=max_new, temperature=0.0)
        out = tok.decode(gen)
        m_pred = re.search(r"Answer:\s*([A-Za-z0-9]+)", out)
        pred = m_pred.group(1).strip().lower() if m_pred else ""
        if pred == gold and gold != "":
            correct += 1
    return correct / max(1, len(examples))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    print("Building multi-skill training corpus (Docs + Python + Natural-English Reasoning & QA)...", flush=True)
    train_text, val_repo_text, test_stories, test_hops = build_training_and_val_corpora()
    print(f"Train text: {len(train_text):,} chars | Held-out Repo Val: {len(val_repo_text):,} chars", flush=True)

    tok = ByteBPETokenizer.train(train_text, vocab_size=2048)
    tr_ids = np.array(tok.encode(train_text), dtype=np.int64)
    va_ids = np.array(tok.encode(val_repo_text), dtype=np.int64)
    bytes_per_tok = len(val_repo_text.encode("utf-8")) / len(va_ids)
    print(f"BPE-2048 ready: train_toks={len(tr_ids):,}, val_toks={len(va_ids):,} ({bytes_per_tok:.2f} bytes/tok)", flush=True)

    cfg = GeoFieldConfig(
        vocab_size=tok.vocab_size,
        d_model=256,
        n_layers=6,
        n_heads=8,
        d_key=8,
        d_val=32,
        n_householder=2,
        conv_kernel=4,
        d_ff=512,
        swa_every=3,      # [Geo, Geo, SWA-64, Geo, Geo, SWA-64]
        swa_window=64,
        tie_embeddings=True,
        learn_init_state=True,
        use_out_gate=False,
    )
    model = GeoFieldLM(cfg)
    params = model.init_params(seed=42)
    n_params = count_params(params)
    st_kb = state_bytes(cfg) / 1024.0
    print(
        f"Flagship GeoField-H | params={n_params:,} | L=6 (4 Geo + 2 SWA-64) D=256 H=8 | "
        f"constant O(1) state={st_kb:.1f} KB",
        flush=True,
    )

    seq_len = 128
    batch_size = 32
    steps = 1600
    lr = 0.003
    opt = AdamW(params, weight_decay=0.01, grad_clip=1.0)
    rng = np.random.default_rng(4242)
    max_start = len(tr_ids) - seq_len - 1

    best_val = float("inf")
    best_params = {k: v.copy() for k, v in params.items()}
    best_step = 0
    history = []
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
        tr_nll = -float(np.mean(np.log(np.maximum(pr[np.arange(B)[:, None], np.arange(T)[None, :], yb], 1e-12))))
        pr[np.arange(B)[:, None], np.arange(T)[None, :], yb] -= 1.0
        dlg = pr / (B * T)

        grads = back(dlg)
        warm = min(1.0, (step + 1) / max(1.0, 0.06 * steps))
        cos_d = 0.05 + 0.95 * (math.cos(0.5 * math.pi * step / steps) ** 2)
        opt.update(params, grads, lr * warm * cos_d)

        if (step + 1) % 200 == 0 or (step + 1) == steps:
            va_nats, va_bpt = eval_lm_bpb(model, params, va_ids, seq_len=seq_len, max_chunks=32, batch_size=8)
            va_bpb = va_bpt / bytes_per_tok
            elapsed = time.time() - t0
            tok_s = ((step + 1) * batch_size * seq_len) / max(elapsed, 1e-9)
            rec = {
                "step": step + 1,
                "train_bpt": tr_nll / math.log(2.0),
                "val_bpt": va_bpt,
                "val_bpb": va_bpb,
                "val_ppl": math.exp(min(va_nats, 20.0)),
                "elapsed_s": elapsed,
            }
            history.append(rec)
            if va_nats < best_val:
                best_val = va_nats
                best_params = {k: v.copy() for k, v in params.items()}
                best_step = step + 1
            print(
                f"  step {step+1:4d}/{steps} | train_bpt={rec['train_bpt']:.3f} | "
                f"val_bpb={va_bpb:.3f} (ppl={rec['val_ppl']:.2f}) | {tok_s:,.0f} tok/s | {elapsed:.1f}s",
                flush=True,
            )

    # Evaluate 8x context extrapolation (T = 128, 256, 512, 1024!) on held-out repo code/docs
    extrap = {}
    print("\nHeld-Out 8x Long-Context Extrapolation (T_train=128 -> T=1024):", flush=True)
    for T in (128, 256, 512, 1024):
        nats, bpt = eval_lm_bpb(model, best_params, va_ids, seq_len=T, max_chunks=max(8, 4096 // T), batch_size=4)
        extrap[f"T{T}"] = {
            "bpt": bpt,
            "bpb": bpt / bytes_per_tok,
            "ppl": math.exp(min(nats, 20.0)),
        }
        print(f"  T={T:4d} ({T//128}x): BPB={bpt/bytes_per_tok:.3f} | token_ppl={math.exp(min(nats,20)):.2f}", flush=True)

    # Evaluate unseen natural-English reasoning accuracy (greedy rollout!)
    story_acc = eval_greedy_qa(model, best_params, tok, test_stories, max_new=90)
    hop_acc = eval_greedy_qa(model, best_params, tok, test_hops, max_new=48)
    print(f"\nHeld-Out Natural-English Reasoning Accuracy (Greedy Rollout, n=60 each):", flush=True)
    print(f"  Unseen English TRADE+PAINT Stories (3 events): {story_acc*100:.1f}%", flush=True)
    print(f"  Unseen English 3-Hop Associative Recall:       {hop_acc*100:.1f}%", flush=True)

    meta = {
        "tokenizer": tok.to_dict(),
        "params": n_params,
        "state_bytes": state_bytes(cfg),
        "bytes_per_tok": bytes_per_tok,
        "best_step": best_step,
        "best_val_bpt": best_val / math.log(2.0),
        "best_val_bpb": (best_val / math.log(2.0)) / bytes_per_tok,
        "best_val_ppl": math.exp(min(best_val, 20.0)),
        "extrapolation": extrap,
        "english_story_acc": story_acc,
        "english_3hop_acc": hop_acc,
        "elapsed_s": time.time() - t_start,
        "history": history,
    }
    ckpt_path = OUT / "geofield_h_4m.npz"
    bin_path = OUT / "geofield_h_4m.gfbin"
    save_checkpoint(ckpt_path, cfg, best_params, meta=meta)
    export_gfbin(bin_path, cfg, best_params, tok.to_dict())
    (OUT / "flagship_4m_eval.json").write_text(json.dumps({k: v for k, v in meta.items() if k != "tokenizer"}, indent=2))
    print(f"\nSaved {ckpt_path} and {bin_path} ({bin_path.stat().st_size/1e6:.2f} MB) in {time.time()-t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
