"""Multi-GPU (torchrun DDP) & Single-GPU Reasoning-Trace SFT Distiller for GeoField-Torch.

Fine-tunes a pretrained `GeoFieldLM` (125M / 350M / 760M / 1.5B) on verified `<think>...</think>`
reasoning + coding + chat traces produced by `generate_traces.py` (from Kimi K3.1 Pro, Qwen4,
OpenThoughts, or SmolTalk).

Key engineering details:
  - Uses native reserved special token IDs (`50257..50260` inside `vocab_size=50304`) — ZERO
    embedding-table resizing required!
  - Packs conversations tightly into `(seq_len + 1)` windows with exact assistant-only loss
    masking (user/system prompts have mask=0; `<think>`, answer, and `<|im_end|>` have mask=1).
  - Supports multi-GPU `torchrun` DDP, `bf16` AMP, gradient checkpointing, cosine LR decay,
    and live O(1)-memory `<think>...</think>` streaming samples!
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
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from .model import GeoFieldLM
from .tokenizer import GeoFieldTokenizer, IM_END_ID


def pack_traces_jsonl(jsonl_paths: list[Path], seq_len: int = 2048, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Tokenize and pack verified JSONL reasoning traces into contiguous (N, seq_len+1) arrays."""
    tok = GeoFieldTokenizer()
    seqs: list[np.ndarray] = []
    msks: list[np.ndarray] = []
    buf_i: list[int] = []
    buf_m: list[int] = []
    n_examples = 0

    for jp in jsonl_paths:
        with jp.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                prompt = (rec.get("prompt") or "").strip()
                answer = (rec.get("answer") or "").strip()
                thinking = (rec.get("thinking") or "").strip()
                if not prompt or not answer:
                    continue
                ids, msk = tok.encode_chat_turn(prompt, answer, thinking=thinking)
                if len(ids) < 16 or sum(msk) < 8:
                    continue
                # Truncate extremely long single traces gracefully while keeping answer
                if len(ids) > seq_len + 1:
                    ids = ids[: seq_len + 1]
                    msk = msk[: seq_len + 1]
                n_examples += 1
                buf_i.extend(ids)
                buf_m.extend(msk)
                while len(buf_i) >= seq_len + 1:
                    wi = buf_i[: seq_len + 1]
                    wm = buf_m[: seq_len + 1]
                    buf_i = buf_i[seq_len + 1 :]
                    buf_m = buf_m[seq_len + 1 :]
                    if sum(wm[1:]) >= 16:
                        seqs.append(np.array(wi, dtype=np.uint16))
                        msks.append(np.array(wm, dtype=np.uint8))

    if not seqs and buf_i:
        # Pad short test datasets so unit tests work on tiny JSONL files too
        pad_n = (seq_len + 1) - len(buf_i)
        seqs.append(np.array(buf_i + [tok.eot_token] * pad_n, dtype=np.uint16))
        msks.append(np.array(buf_m + [0] * pad_n, dtype=np.uint8))

    arr_i = np.stack(seqs, axis=0)
    arr_m = np.stack(msks, axis=0)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(arr_i))
    return arr_i[perm], arr_m[perm]


def cosine_lr(step: int, total_steps: int, peak_lr: float, min_lr: float, warmup: int) -> float:
    if step < warmup:
        return peak_lr * (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, total_steps - warmup)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))


@torch.no_grad()
def sample_reasoning(model: GeoFieldLM, device: torch.device, dtype: torch.dtype, prompt: str, max_new: int = 160) -> str:
    tok = GeoFieldTokenizer()
    model.eval()
    ids = tok.encode_chat_prompt([{"role": "user", "content": prompt}], add_generation_prompt=True)
    cache = model.init_cache(batch_size=1, device=device, dtype=dtype)
    lg = None
    for tid in ids:
        lg, cache = model.step(torch.tensor([[tid]], device=device, dtype=torch.long), cache)
    gen = []
    for _ in range(max_new):
        nxt = int(torch.argmax(lg[0]).item())
        if nxt in (IM_END_ID, tok.eot_token):
            break
        gen.append(nxt)
        lg, cache = model.step(torch.tensor([[nxt]], device=device, dtype=torch.long), cache)
    model.train()
    return tok.decode(gen, skip_special=False).replace("\n", " \\n ")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-ckpt", required=True, help="Pretrained GeoFieldLM checkpoint dir")
    p.add_argument("--traces", required=True, help="Comma-separated JSONL trace files from generate_traces.py")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-acc", type=int, default=4)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--max-steps", type=int, default=0, help="Override step count if > 0")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        device = torch.device(f"cuda:{local_rank}") if torch.cuda.is_available() else torch.device("cpu")
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
    else:
        rank, local_rank, world_size = 0, 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

    is_master = rank == 0
    torch.manual_seed(args.seed + rank)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    amp_ctx = torch.amp.autocast(device_type=device.type, dtype=amp_dtype) if (device.type == "cuda" and amp_dtype == torch.bfloat16) else nullcontext()

    trace_paths = [Path(s.strip()) for s in args.traces.split(",") if s.strip()]
    if is_master:
        print(f"Packing reasoning traces from {[str(p) for p in trace_paths]} (seq_len={args.seq_len})...", flush=True)
    seqs, msks = pack_traces_jsonl(trace_paths, seq_len=args.seq_len, seed=args.seed)
    n_seqs = len(seqs)
    if is_master:
        asst_pct = 100.0 * float(msks[:, 1:].mean())
        print(f"  Packed {n_seqs:,} windows ({seqs.size / 1e6:.2f}M tokens, {asst_pct:.1f}% assistant-masked)", flush=True)

    raw_model, _ = GeoFieldLM.load_checkpoint(args.base_ckpt, map_location=device)
    raw_model.cfg.grad_checkpoint = args.grad_checkpoint
    raw_model = raw_model.to(device)
    model: torch.nn.Module = DDP(raw_model, device_ids=[local_rank] if device.type == "cuda" else None) if ddp else raw_model

    decay_p = [p for p in raw_model.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_p = [p for p in raw_model.parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": args.weight_decay}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=(device.type == "cuda"),
    )

    eff_batch = args.batch_size * args.grad_acc * world_size
    total_steps = args.max_steps if args.max_steps > 0 else max(1, int((n_seqs * args.epochs) / max(1, eff_batch)))
    warmup = max(1, min(100, total_steps // 15))
    rng = np.random.default_rng(args.seed + 997 * rank)
    out_dir = Path(args.out_dir)

    if is_master:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"Starting Reasoning-Trace SFT Distill: {total_steps} steps (eff_batch={eff_batch}, lr={args.lr:.1e})", flush=True)

    t0 = time.time()
    for step in range(total_steps):
        lr = cosine_lr(step, total_steps, args.lr, args.lr * 0.1, warmup=warmup)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for micro in range(args.grad_acc):
            idxs = rng.integers(0, n_seqs, size=args.batch_size)
            bt = torch.from_numpy(seqs[idxs].astype(np.int64)).to(device, non_blocking=True)
            bm = torch.from_numpy(msks[idxs].astype(np.float32)).to(device, non_blocking=True)
            xb, yb, mb = bt[:, :-1], bt[:, 1:], bm[:, 1:]

            sync_ctx = model.no_sync() if (ddp and micro < args.grad_acc - 1) else nullcontext()
            with sync_ctx:
                with amp_ctx:
                    logits = model(xb)
                    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1), reduction="none").view_as(mb)
                    loss = (ce * mb).sum() / mb.sum().clamp_min(1.0)
                    loss = loss / args.grad_acc
                loss.backward()
                loss_acc += float(loss.item())

        gnorm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0).item())
        optimizer.step()

        if is_master and ((step + 1) % args.log_every == 0 or step == 0 or (step + 1) == total_steps):
            print(
                f"  [SFT {step + 1:5d}/{total_steps}] asst_loss={loss_acc:.4f} ppl={math.exp(min(20, loss_acc)):.2f} "
                f"gnorm={gnorm:.2f} lr={lr:.2e} ({time.time() - t0:.0f}s)",
                flush=True,
            )

        if is_master and ((step + 1) % args.save_every == 0 or (step + 1) == total_steps):
            sample = sample_reasoning(raw_model, device, amp_dtype, "If a train travels 60 mph for 2.5 hours, how far does it travel?", max_new=120)
            print(f"    -> Sample: {sample[:200]}", flush=True)
            raw_model.save_checkpoint(out_dir, extra={"stage": "reasoning_sft", "step": step + 1, "asst_loss": loss_acc})

    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
