"""3-Stage MOHAWK/RADLADS Distillation: Qwen2.5-Instruct -> GeoField-H (Constant O(1) Memory).

Stage 1 (--stage 1): Parallel Layerwise Attention Alignment
  - Freezes Teacher + Student embeddings/norms/FFNs/SWA layers.
  - Trains ONLY the 18 GeoFieldAttnReplacement layers simultaneously to match
    Qwen's exact per-layer attention outputs (scale-invariant nMSE + cosine).

Stage 2 (--stage 2): End-to-End Hidden-State + Top-64 Teacher Logit KL + CE
  - Keeps embed_tokens frozen (preserving Qwen's exact 151,936-vocab alignment).
  - Unfreezes all 24 layers (18 GeoField + 6 SWA + 24 SwiGLU FFNs + norms).
  - Matches intermediate + final hidden states + Top-64 teacher logit KL + CE.

Stage 3 (--stage 3): Assistant-Masked Chat & Coding Polish
  - Polishes Stage-2 student on packed Qwen-formatted SmolTalk conversations
    with assistant-only Top-64 Teacher KL + CE so <|im_end|> & coding are crisp.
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
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map

from .qwen_teacher import Qwen2Teacher, load_qwen_teacher
from .student import GeoFieldQwenStudent


def _nmse_cos(pred: mx.array, target: mx.array, mask: mx.array | None = None) -> tuple[mx.array, mx.array]:
    """Scale-invariant normalized MSE and mean cosine similarity in float32."""
    p = pred.astype(mx.float32)
    t = target.astype(mx.float32)
    diff_sq = mx.mean((p - t) * (p - t), axis=-1)  # (B, T)
    t_sq = mx.mean(t * t, axis=-1)                 # (B, T)
    dot = mx.sum(p * t, axis=-1)
    p_norm = mx.sqrt(mx.sum(p * p, axis=-1) + 1e-6)
    t_norm = mx.sqrt(mx.sum(t * t, axis=-1) + 1e-6)
    cos = dot / (p_norm * t_norm)
    if mask is not None:
        m = mask.astype(mx.float32)
        denom_m = mx.maximum(mx.sum(m), 1.0)
        nmse = mx.sum(diff_sq * m) / (mx.sum(t_sq * m) + 1e-5)
        mean_cos = mx.sum(cos * m) / denom_m
    else:
        nmse = mx.mean(diff_sq) / (mx.mean(t_sq) + 1e-5)
        mean_cos = mx.mean(cos)
    return nmse, mean_cos


def _clip_grads(grads, max_norm: float = 1.0):
    leaves = [g for _, g in tree_flatten(grads) if g is not None]
    total_sq = mx.array(0.0, dtype=mx.float32)
    for g in leaves:
        total_sq = total_sq + mx.sum(g.astype(mx.float32) * g.astype(mx.float32))
    norm = mx.sqrt(total_sq)
    scale = mx.minimum(mx.array(1.0, dtype=mx.float32), mx.array(max_norm, dtype=mx.float32) / (norm + 1e-6))
    return tree_map(lambda g: g * scale.astype(g.dtype), grads), norm


def _cosine_lr(step: int, total_steps: int, peak_lr: float, min_lr: float, warmup: int) -> float:
    if step < warmup:
        return peak_lr * (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, total_steps - warmup)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))


def eval_wikitext_ppl(model, val_ids: np.ndarray, val_bytes: int, seq_len: int = 512, max_windows: int = 32) -> tuple[float, float]:
    """Evaluate exact cross-entropy PPL & BPB on non-overlapping WikiText-2 windows."""
    n_win = min(max_windows, (len(val_ids) - 1) // seq_len)
    total_nll = 0.0
    total_toks = 0
    for i in range(0, n_win, 4):
        bs = min(4, n_win - i)
        xs = np.stack([val_ids[(i + j) * seq_len : (i + j + 1) * seq_len] for j in range(bs)])
        ys = np.stack([val_ids[(i + j) * seq_len + 1 : (i + j + 1) * seq_len + 1] for j in range(bs)])
        lg = model(mx.array(xs, dtype=mx.int32))
        ce = nn.losses.cross_entropy(lg, mx.array(ys, dtype=mx.int32), reduction="sum")
        mx.eval(ce)
        total_nll += float(ce.item())
        total_toks += bs * seq_len
    avg_nll = total_nll / max(1, total_toks)
    ppl = math.exp(min(20.0, avg_nll))
    # Approximate UTF-8 bytes covered proportionally by evaluated tokens
    covered_bytes = val_bytes * (total_toks / max(1, len(val_ids)))
    bpb = (total_nll / math.log(2.0)) / max(1.0, covered_bytes)
    return ppl, bpb


def sample_student_reply(student: GeoFieldQwenStudent, tok, prompt: str, max_new: int = 64) -> str:
    """Fast O(1)-memory greedy streaming sample from the student."""
    chat = (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    ids = tok.encode(chat, add_special_tokens=False).ids
    cache = student.init_cache(batch_size=1, dtype=mx.bfloat16)
    lg = None
    for tid in ids:
        lg, cache = student.step(mx.array([[tid]], dtype=mx.int32), cache)
    mx.eval(lg)
    eos_ids = {151645, 151643}
    gen = []
    for _ in range(max_new):
        nxt = int(mx.argmax(lg[0]).item())
        if nxt in eos_ids:
            break
        gen.append(nxt)
        lg, cache = student.step(mx.array([[nxt]], dtype=mx.int32), cache)
        mx.eval(lg)
    return tok.decode(gen).replace("\n", " \\n ")


def run_stage1(
    teacher: Qwen2Teacher,
    student: GeoFieldQwenStudent,
    tok,
    train_ids: np.ndarray,
    val_ids: np.ndarray,
    val_bytes: int,
    out_dir: Path,
    args,
):
    print(f"\n=== STAGE 1: Parallel Layerwise Attention Alignment ({args.steps} steps, B={args.batch_size}, T={args.seq_len}) ===", flush=True)
    geo_indices = [i for i, l in enumerate(student.model.layers) if not l.is_swa]
    student.freeze()
    for idx in geo_indices:
        student.model.layers[idx].self_attn.unfreeze()

    n_train = sum(p.size for _, p in tree_flatten(student.trainable_parameters()))
    print(f"  GeoField layers ({len(geo_indices)}/{len(student.model.layers)}): {geo_indices} | Trainable: {n_train / 1e6:.2f}M params", flush=True)

    opt = optim.AdamW(learning_rate=args.lr, betas=[0.9, 0.95], weight_decay=0.01)

    def loss_fn(model, taps):
        tot_loss = mx.array(0.0, dtype=mx.float32)
        tot_nmse = mx.array(0.0, dtype=mx.float32)
        tot_cos = mx.array(0.0, dtype=mx.float32)
        for idx in geo_indices:
            x_n1, tgt = taps[idx]
            pred = model.model.layers[idx].self_attn(x_n1)
            nmse, cos = _nmse_cos(pred, tgt)
            tot_loss = tot_loss + (nmse + 0.25 * (1.0 - cos))
            tot_nmse = tot_nmse + nmse
            tot_cos = tot_cos + cos
        n = float(len(geo_indices))
        return tot_loss / n, (tot_nmse / n, tot_cos / n)

    val_and_grad = nn.value_and_grad(student, loss_fn)
    rng = np.random.default_rng(args.seed)
    max_start = len(train_ids) - args.seq_len - 2
    t0 = time.time()
    best_nmse = 1e9

    for step in range(args.steps):
        lr = _cosine_lr(step, args.steps, args.lr, args.lr * 0.1, warmup=min(60, args.steps // 10))
        opt.learning_rate = lr

        starts = rng.integers(0, max_start, size=args.batch_size)
        xb = mx.array(np.stack([train_ids[s : s + args.seq_len] for s in starts]), dtype=mx.int32)

        taps, _ = teacher.collect_layer_taps(xb)
        taps = [(mx.stop_gradient(a), mx.stop_gradient(b)) for a, b in taps]
        mx.eval([x for pair in taps for x in pair])

        (loss, (nmse, cos)), grads = val_and_grad(student, taps)
        grads, gnorm = _clip_grads(grads, max_norm=1.0)
        opt.update(student, grads)
        mx.eval(student.parameters(), opt.state, loss, nmse, cos, gnorm)

        if (step + 1) % args.log_every == 0 or step == 0 or (step + 1) == args.steps:
            dt = time.time() - t0
            toks_s = ((step + 1) * args.batch_size * args.seq_len) / max(1e-3, dt)
            print(
                f"  [S1 {step + 1:4d}/{args.steps}] loss={float(loss.item()):.4f} "
                f"nMSE={float(nmse.item()):.4f} cos={float(cos.item()):.4f} "
                f"gnorm={float(gnorm.item()):.2f} lr={lr:.2e} {toks_s / 1e3:.1f}k tok/s ({dt:.0f}s)",
                flush=True,
            )

        if (step + 1) % args.save_every == 0 or (step + 1) == args.steps:
            ppl, bpb = eval_wikitext_ppl(student, val_ids, val_bytes, seq_len=args.seq_len, max_windows=24)
            sample = sample_student_reply(student, tok, "Write a short Python function to check if a number is prime.", max_new=56)
            print(f"    -> WikiText-2 PPL={ppl:.2f} (BPB={bpb:.4f}) | Sample: {sample[:160]}", flush=True)
            meta = {
                "stage": 1,
                "step": step + 1,
                "tokens_seen": int((step + 1) * args.batch_size * args.seq_len),
                "nmse": float(nmse.item()),
                "cos": float(cos.item()),
                "val_wikitext2_ppl": ppl,
                "val_wikitext2_bpb": bpb,
            }
            student.save(out_dir, teacher_repo=args.teacher, meta=meta)
            best_nmse = min(best_nmse, float(nmse.item()))


def run_stage2(
    teacher: Qwen2Teacher,
    student: GeoFieldQwenStudent,
    tok,
    train_ids: np.ndarray,
    val_ids: np.ndarray,
    val_bytes: int,
    out_dir: Path,
    args,
):
    print(
        f"\n=== STAGE 2: End-to-End Hidden + Top-{args.topk} Logit KL + CE ({args.steps} steps, "
        f"B={args.batch_size}x{args.grad_acc}, T={args.seq_len}) ===",
        flush=True,
    )
    student.unfreeze()
    # Keep Qwen's 151,936-vocab embedding/LM-head frozen so vocabulary geometry stays locked to Teacher!
    student.model.embed_tokens.freeze()
    if not student.tie_word_embeddings:
        student.lm_head.freeze()

    n_train = sum(p.size for _, p in tree_flatten(student.trainable_parameters()))
    print(f"  Trainable params (body unfrozen, embed_tokens frozen): {n_train / 1e6:.2f}M", flush=True)

    tap_set = {5, 11, 17, 23}
    opt = optim.AdamW(learning_rate=args.lr, betas=[0.9, 0.95], weight_decay=0.01)

    def micro_loss_fn(model, xb, yb, h_t, t_taps, top_idx, t_log_p, t_p):
        h_s, s_taps = model.hidden_states_with_checkpoints(xb, tap_set)

        # 1. Intermediate hidden alignment
        inter = mx.array(0.0, dtype=mx.float32)
        for idx in tap_set:
            nm, cs = _nmse_cos(s_taps[idx], t_taps[idx])
            inter = inter + (nm + 0.25 * (1.0 - cs))
        inter = inter / float(len(tap_set))

        # 2. Final normalized hidden alignment
        fin_nm, fin_cs = _nmse_cos(h_s, h_t)
        fin_h = fin_nm + 0.25 * (1.0 - fin_cs)

        # 3. Top-K Teacher Logit KL + Ground-Truth CE
        lg_s = model.logits_from_hidden(h_s)
        s_top = mx.take_along_axis(lg_s, top_idx, axis=-1).astype(mx.float32)
        s_log_p = nn.log_softmax(s_top, axis=-1)
        kl = mx.mean(mx.sum(t_p * (t_log_p - s_log_p), axis=-1))
        ce = mx.mean(nn.losses.cross_entropy(lg_s, yb))

        total = 0.35 * inter + 0.65 * fin_h + 1.0 * kl + 0.20 * ce
        return total, (kl, ce, fin_cs, fin_nm)

    val_and_grad = nn.value_and_grad(student, micro_loss_fn)
    rng = np.random.default_rng(args.seed)
    max_start = len(train_ids) - args.seq_len - 2
    t0 = time.time()

    # Baseline eval at step 0
    ppl0, bpb0 = eval_wikitext_ppl(student, val_ids, val_bytes, seq_len=args.seq_len, max_windows=24)
    print(f"  [S2 init] WikiText-2 PPL={ppl0:.2f} (BPB={bpb0:.4f})", flush=True)

    for step in range(args.steps):
        lr = _cosine_lr(step, args.steps, args.lr, args.lr * 0.1, warmup=min(60, args.steps // 10))
        opt.learning_rate = lr

        acc_grads = None
        m_loss = m_kl = m_ce = m_cos = m_nmse = 0.0

        for _ in range(args.grad_acc):
            starts = rng.integers(0, max_start, size=args.batch_size)
            xb = mx.array(np.stack([train_ids[s : s + args.seq_len] for s in starts]), dtype=mx.int32)
            yb = mx.array(np.stack([train_ids[s + 1 : s + args.seq_len + 1] for s in starts]), dtype=mx.int32)

            # Teacher forward (freed right after top-K extraction!)
            h_t, t_taps = teacher.hidden_states_with_checkpoints(xb, tap_set)
            lg_t = teacher.logits_from_hidden(h_t)
            top_idx = mx.argpartition(-lg_t, kth=args.topk, axis=-1)[..., : args.topk]
            t_top = mx.take_along_axis(lg_t, top_idx, axis=-1).astype(mx.float32)
            t_log_p = nn.log_softmax(t_top, axis=-1)
            t_p = mx.exp(t_log_p)

            h_t = mx.stop_gradient(h_t)
            t_taps = {k: mx.stop_gradient(v) for k, v in t_taps.items()}
            top_idx = mx.stop_gradient(top_idx)
            t_log_p = mx.stop_gradient(t_log_p)
            t_p = mx.stop_gradient(t_p)
            del lg_t
            mx.eval(h_t, top_idx, t_log_p, t_p, *t_taps.values())

            (loss, (kl, ce, fcos, fnmse)), grads = val_and_grad(student, xb, yb, h_t, t_taps, top_idx, t_log_p, t_p)
            if acc_grads is None:
                acc_grads = grads
            else:
                acc_grads = tree_map(lambda a, b: a + b, acc_grads, grads)
            mx.eval(acc_grads, loss, kl, ce, fcos, fnmse)
            m_loss += float(loss.item())
            m_kl += float(kl.item())
            m_ce += float(ce.item())
            m_cos += float(fcos.item())
            m_nmse += float(fnmse.item())

        inv = 1.0 / args.grad_acc
        acc_grads = tree_map(lambda g: g * inv, acc_grads)
        acc_grads, gnorm = _clip_grads(acc_grads, max_norm=1.0)
        opt.update(student, acc_grads)
        mx.eval(student.parameters(), opt.state, gnorm)

        if (step + 1) % args.log_every == 0 or step == 0 or (step + 1) == args.steps:
            dt = time.time() - t0
            toks_s = ((step + 1) * args.batch_size * args.grad_acc * args.seq_len) / max(1e-3, dt)
            print(
                f"  [S2 {step + 1:4d}/{args.steps}] loss={m_loss * inv:.4f} KL={m_kl * inv:.4f} "
                f"CE={m_ce * inv:.4f} hCos={m_cos * inv:.4f} hNMSE={m_nmse * inv:.4f} "
                f"gnorm={float(gnorm.item()):.2f} lr={lr:.2e} {toks_s / 1e3:.1f}k tok/s ({dt:.0f}s)",
                flush=True,
            )

        if (step + 1) % args.save_every == 0 or (step + 1) == args.steps:
            ppl, bpb = eval_wikitext_ppl(student, val_ids, val_bytes, seq_len=args.seq_len, max_windows=24)
            sample = sample_student_reply(student, tok, "Write a Python function to check if a number is prime.", max_new=72)
            print(f"    -> WikiText-2 PPL={ppl:.2f} (BPB={bpb:.4f}) | Sample: {sample[:180]}", flush=True)
            meta = {
                "stage": 2,
                "step": step + 1,
                "tokens_seen": int((step + 1) * args.batch_size * args.grad_acc * args.seq_len),
                "kl": m_kl * inv,
                "ce": m_ce * inv,
                "h_cos": m_cos * inv,
                "val_wikitext2_ppl": ppl,
                "val_wikitext2_bpb": bpb,
            }
            student.save(out_dir, teacher_repo=args.teacher, meta=meta)


def run_stage3(
    teacher: Qwen2Teacher,
    student: GeoFieldQwenStudent,
    tok,
    chat_toks: np.ndarray,
    chat_msks: np.ndarray,
    val_ids: np.ndarray,
    val_bytes: int,
    out_dir: Path,
    args,
):
    print(
        f"\n=== STAGE 3: Assistant-Masked Chat & Coding Polish ({args.steps} steps, "
        f"B={args.batch_size}x{args.grad_acc}, T={chat_toks.shape[1] - 1}) ===",
        flush=True,
    )
    student.unfreeze()
    student.model.embed_tokens.freeze()
    if not student.tie_word_embeddings:
        student.lm_head.freeze()

    opt = optim.AdamW(learning_rate=args.lr, betas=[0.9, 0.95], weight_decay=0.01)

    def micro_loss_fn(model, xb, yb, mb, h_t, top_idx, t_log_p, t_p):
        h_s = model.hidden_states(xb)
        fin_nm, fin_cs = _nmse_cos(h_s, h_t, mask=mb)
        lg_s = model.logits_from_hidden(h_s)

        s_top = mx.take_along_axis(lg_s, top_idx, axis=-1).astype(mx.float32)
        s_log_p = nn.log_softmax(s_top, axis=-1)
        kl_tok = mx.sum(t_p * (t_log_p - s_log_p), axis=-1)  # (B, T)
        ce_tok = nn.losses.cross_entropy(lg_s, yb, reduction="none")  # (B, T)

        m = mb.astype(mx.float32)
        denom = mx.maximum(mx.sum(m), 1.0)
        kl = mx.sum(kl_tok * m) / denom
        ce = mx.sum(ce_tok * m) / denom
        total = 1.0 * kl + 0.35 * ce + 0.25 * (fin_nm + 0.25 * (1.0 - fin_cs))
        return total, (kl, ce, fin_cs)

    val_and_grad = nn.value_and_grad(student, micro_loss_fn)
    rng = np.random.default_rng(args.seed)
    n_seqs = len(chat_toks)
    t0 = time.time()

    for step in range(args.steps):
        lr = _cosine_lr(step, args.steps, args.lr, args.lr * 0.1, warmup=min(30, args.steps // 10))
        opt.learning_rate = lr

        acc_grads = None
        m_loss = m_kl = m_ce = m_cos = 0.0

        for _ in range(args.grad_acc):
            idxs = rng.integers(0, n_seqs, size=args.batch_size)
            batch_t = chat_toks[idxs]
            batch_m = chat_msks[idxs]
            xb = mx.array(batch_t[:, :-1], dtype=mx.int32)
            yb = mx.array(batch_t[:, 1:], dtype=mx.int32)
            mb = mx.array(batch_m[:, 1:], dtype=mx.float32)

            h_t = teacher.hidden_states(xb)
            lg_t = teacher.logits_from_hidden(h_t)
            top_idx = mx.argpartition(-lg_t, kth=args.topk, axis=-1)[..., : args.topk]
            t_top = mx.take_along_axis(lg_t, top_idx, axis=-1).astype(mx.float32)
            t_log_p = nn.log_softmax(t_top, axis=-1)
            t_p = mx.exp(t_log_p)

            h_t = mx.stop_gradient(h_t)
            top_idx = mx.stop_gradient(top_idx)
            t_log_p = mx.stop_gradient(t_log_p)
            t_p = mx.stop_gradient(t_p)
            del lg_t
            mx.eval(h_t, top_idx, t_log_p, t_p)

            (loss, (kl, ce, fcos)), grads = val_and_grad(student, xb, yb, mb, h_t, top_idx, t_log_p, t_p)
            if acc_grads is None:
                acc_grads = grads
            else:
                acc_grads = tree_map(lambda a, b: a + b, acc_grads, grads)
            mx.eval(acc_grads, loss, kl, ce, fcos)
            m_loss += float(loss.item())
            m_kl += float(kl.item())
            m_ce += float(ce.item())
            m_cos += float(fcos.item())

        inv = 1.0 / args.grad_acc
        acc_grads = tree_map(lambda g: g * inv, acc_grads)
        acc_grads, gnorm = _clip_grads(acc_grads, max_norm=1.0)
        opt.update(student, acc_grads)
        mx.eval(student.parameters(), opt.state, gnorm)

        if (step + 1) % args.log_every == 0 or step == 0 or (step + 1) == args.steps:
            dt = time.time() - t0
            print(
                f"  [S3 {step + 1:4d}/{args.steps}] loss={m_loss * inv:.4f} KL={m_kl * inv:.4f} "
                f"CE={m_ce * inv:.4f} hCos={m_cos * inv:.4f} gnorm={float(gnorm.item()):.2f} lr={lr:.2e} ({dt:.0f}s)",
                flush=True,
            )

        if (step + 1) % args.save_every == 0 or (step + 1) == args.steps:
            ppl, bpb = eval_wikitext_ppl(student, val_ids, val_bytes, seq_len=512, max_windows=24)
            s1 = sample_student_reply(student, tok, "Write a Python function to check if a number is prime.", max_new=80)
            s2 = sample_student_reply(student, tok, "Explain why the sky is blue in two clear sentences.", max_new=64)
            print(f"    -> WikiText-2 PPL={ppl:.2f} (BPB={bpb:.4f})", flush=True)
            print(f"    -> Code : {s1[:180]}", flush=True)
            print(f"    -> Fact : {s2[:180]}", flush=True)
            meta = {
                "stage": 3,
                "step": step + 1,
                "tokens_seen": int((step + 1) * args.batch_size * args.grad_acc * (chat_toks.shape[1] - 1)),
                "kl": m_kl * inv,
                "ce": m_ce * inv,
                "h_cos": m_cos * inv,
                "val_wikitext2_ppl": ppl,
                "val_wikitext2_bpb": bpb,
            }
            student.save(out_dir, teacher_repo=args.teacher, meta=meta)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", type=int, required=True, choices=[1, 2, 3])
    p.add_argument("--teacher", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--data-dir", default="data/geofield_distill/qwen05b")
    p.add_argument("--init-from", default="", help="Checkpoint dir to initialize student from (required for stage 2/3)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--swa-every", type=int, default=4)
    p.add_argument("--swa-window", type=int, default=512)
    p.add_argument("--d-key", type=int, default=16)
    p.add_argument("--rot-deadzone", type=float, default=0.05)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-acc", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--topk", type=int, default=64)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    mx.random.seed(args.seed)
    data_dir = Path(args.data_dir)
    dmeta = json.loads((data_dir / "meta.json").read_text())
    val_ids = np.fromfile(data_dir / "val_wikitext2.bin", dtype=np.uint32)
    val_bytes = int(dmeta["val_wikitext2_bytes"])

    print(f"Loading Teacher: {args.teacher} ...", flush=True)
    teacher, tok, cfg, _ = load_qwen_teacher(args.teacher)
    teacher.freeze()

    if args.init_from:
        print(f"Loading Student checkpoint from: {args.init_from} ...", flush=True)
        student, _, _ = GeoFieldQwenStudent.load(args.init_from)
    else:
        print(f"Transplanting fresh GeoField-H Student from Teacher (swa_every={args.swa_every}, W={args.swa_window}, dk={args.d_key})...", flush=True)
        student = GeoFieldQwenStudent.from_teacher(
            teacher,
            swa_every=args.swa_every,
            swa_window=args.swa_window,
            d_key=args.d_key,
            rot_deadzone=args.rot_deadzone,
        )

    print(f"Student O(1) bf16 streaming state: {student.state_bytes_bf16() / 1e6:.3f} MB", flush=True)
    out_dir = Path(args.out_dir)

    if args.stage == 1:
        train_ids = np.fromfile(data_dir / "train_mix.bin", dtype=np.uint32)
        run_stage1(teacher, student, tok, train_ids, val_ids, val_bytes, out_dir, args)
    elif args.stage == 2:
        train_ids = np.fromfile(data_dir / "train_mix.bin", dtype=np.uint32)
        run_stage2(teacher, student, tok, train_ids, val_ids, val_bytes, out_dir, args)
    elif args.stage == 3:
        seq_len = int(dmeta["chat_sft_seq_len"])
        n_seqs = int(dmeta["chat_sft_seqs"])
        chat_toks = np.fromfile(data_dir / "chat_tokens.bin", dtype=np.uint32).reshape(n_seqs, seq_len + 1)
        chat_msks = np.fromfile(data_dir / "chat_masks.bin", dtype=np.uint8).reshape(n_seqs, seq_len + 1)
        run_stage3(teacher, student, tok, chat_toks, chat_msks, val_ids, val_bytes, out_dir, args)

    os._exit(0)


if __name__ == "__main__":
    main()
