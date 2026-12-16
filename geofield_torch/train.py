"""Multi-GPU (torchrun DDP) & Single-GPU From-Scratch Pretrainer for GeoField-H (PyTorch + Triton).

Features:
  - Presets: --preset 125m | 350m | 760m | 1.5b (plus --arch transformer for controlled baselines!)
  - Native bfloat16 AMP, fused AdamW, WSD (Warmup-Stable-Decay) LR schedule, gradient checkpointing
  - Seamless --resume (restores weights, optimizer state, step counter, and tokens seen)
  - Periodic official WikiText-2 PPL & BPB evaluation + live O(1)-memory streaming samples
  - Optional Weights & Biases (--wandb-project) logging

Examples:
  # 1x H100 (350M model, 7B tokens, ~7 hours, ~$20):
  python -m geofield_torch.train --preset 350m --data-dir data/fineweb10b --out-dir runs/gf_350m \
    --seq-len 2048 --batch-size 16 --grad-acc 8 --steps 27000 --lr 4e-4

  # 8x H100 DDP (1.5B model, 30B tokens, ~11 hours, ~$250):
  torchrun --standalone --nproc_per_node=8 -m geofield_torch.train --preset 1.5b \
    --data-dir data/fineweb30b --out-dir runs/gf_1b5 --grad-checkpoint \
    --seq-len 2048 --batch-size 8 --grad-acc 4 --steps 57000 --lr 3e-4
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

from .data import ShardedMemmapLoader, get_tokenizer
from .kernels import TRITON_AVAILABLE
from .model import GeoFieldConfig, GeoFieldLM, PRESETS
from .muon import MuonAdamW


def wsd_lr(step: int, total_steps: int, peak_lr: float, min_lr: float, warmup: int, decay_frac: float = 0.15) -> float:
    """Warmup-Stable-Decay schedule (enables clean mid-run continuation & context annealing)."""
    if step < warmup:
        return peak_lr * (step + 1) / max(1, warmup)
    decay_steps = max(1, int(total_steps * decay_frac))
    stable_end = max(warmup, total_steps - decay_steps)
    if step < stable_end:
        return peak_lr
    prog = (step - stable_end) / max(1, decay_steps)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))


@torch.no_grad()
def eval_wikitext2(model: GeoFieldLM, data_dir: Path, device: torch.device, amp_ctx, seq_len: int = 1024, max_windows: int = 64):
    val_path = data_dir / "val_wikitext2.bin"
    val_meta_path = data_dir / "val_meta.json"
    if not val_path.exists():
        return None, None
    val_ids = np.fromfile(val_path, dtype=np.uint16).astype(np.int64)
    val_bytes = json.loads(val_meta_path.read_text())["bytes"] if val_meta_path.exists() else len(val_ids) * 4
    n_win = min(max_windows, (len(val_ids) - 1) // seq_len)
    if n_win < 1:
        return None, None

    model.eval()
    tot_nll = 0.0
    tot_toks = 0
    for i in range(0, n_win, 4):
        bs = min(4, n_win - i)
        xs = torch.from_numpy(np.stack([val_ids[(i + j) * seq_len : (i + j + 1) * seq_len] for j in range(bs)])).to(device)
        ys = torch.from_numpy(np.stack([val_ids[(i + j) * seq_len + 1 : (i + j + 1) * seq_len + 1] for j in range(bs)])).to(device)
        with amp_ctx:
            logits = model(xs)
            nll = F.cross_entropy(logits.view(-1, logits.size(-1)), ys.view(-1), reduction="sum")
        tot_nll += float(nll.item())
        tot_toks += bs * seq_len
    model.train()

    ppl = math.exp(min(20.0, tot_nll / max(1, tot_toks)))
    cov_bytes = val_bytes * (tot_toks / max(1, len(val_ids)))
    bpb = (tot_nll / math.log(2.0)) / max(1.0, cov_bytes)
    return ppl, bpb


@torch.no_grad()
def sample_streaming(model: GeoFieldLM, device: torch.device, dtype: torch.dtype, prompt: str = "In mathematics, the golden ratio", max_new: int = 64) -> str:
    try:
        enc = get_tokenizer()
    except Exception:
        return "(tiktoken unavailable)"
    model.eval()
    ids = enc.encode_ordinary(prompt)
    cache = model.init_cache(batch_size=1, device=device, dtype=dtype)
    lg = None
    for tid in ids:
        lg, cache = model.step(torch.tensor([[tid]], device=device, dtype=torch.long), cache)
    gen = []
    for _ in range(max_new):
        nxt = int(torch.argmax(lg[0]).item())
        if nxt == enc.eot_token:
            break
        gen.append(nxt)
        lg, cache = model.step(torch.tensor([[nxt]], device=device, dtype=torch.long), cache)
    model.train()
    return (prompt + enc.decode(gen)).replace("\n", " \\n ")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="350m", choices=list(PRESETS.keys()))
    p.add_argument("--arch", default="geofield", choices=["geofield", "transformer"])
    p.add_argument("--swa-every", type=int, default=None)
    p.add_argument("--swa-window", type=int, default=None)
    p.add_argument("--d-key", type=int, default=None)
    p.add_argument("--rot-deadzone", type=float, default=None)
    p.add_argument("--surprise-gate", action="store_true", default=None, help="Enable GeoField v4/v5 surprise-gated writes")
    p.add_argument("--loop-k", type=int, default=None, help="v4/v5 looped recursive core depth (1=flat, 3=looped)")
    p.add_argument("--n-core", type=int, default=None, help="Shared core blocks when --loop-k > 1")
    p.add_argument("--mtp-k", type=int, default=None, help="v4/v5 Multi-Token Prediction heads (1=off, 4=predict t+1..t+4)")
    p.add_argument("--save-bf16", action="store_true", help="Save compact bf16 model.pt (keeps FP32 in trainer_state.pt)")
    p.add_argument("--opt", default="muon", choices=["muon", "adamw"], help="Optimizer (v4 default: muon)")
    p.add_argument("--muon-lr-mult", type=float, default=4.0)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile on model")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--init-from", default="", help="Optional base checkpoint dir (e.g. for T=2048->4096 context annealing)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-acc", type=int, default=4)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--wandb-project", default="")
    args = p.parse_args()

    # Distributed setup (works seamlessly with 1 GPU or torchrun multi-GPU)
    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
    else:
        rank, local_rank, world_size = 0, 0, 1
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

    is_master = rank == 0
    torch.manual_seed(args.seed + rank)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    amp_ctx = torch.amp.autocast(device_type=device.type, dtype=amp_dtype) if (device.type == "cuda" and amp_dtype == torch.bfloat16) else nullcontext()

    out_dir = Path(args.out_dir)
    if is_master:
        out_dir.mkdir(parents=True, exist_ok=True)

    if args.init_from and not (args.resume and (out_dir / "trainer_state.pt").exists()):
        raw_model, _ = GeoFieldLM.load_checkpoint(args.init_from, map_location=device)
        raw_model.cfg.grad_checkpoint = args.grad_checkpoint
        raw_model = raw_model.to(device)
        cfg = raw_model.cfg
        if is_master:
            print(f"Initialized weights from {args.init_from} (grad_checkpoint={args.grad_checkpoint})", flush=True)
    else:
        overrides = {"arch": args.arch, "grad_checkpoint": args.grad_checkpoint}
        for k, v in [
            ("swa_every", args.swa_every),
            ("swa_window", args.swa_window),
            ("d_key", args.d_key),
            ("rot_deadzone", args.rot_deadzone),
            ("surprise_gate", args.surprise_gate),
            ("loop_k", args.loop_k),
            ("n_core", args.n_core),
            ("mtp_k", args.mtp_k),
        ]:
            if v is not None:
                overrides[k] = v
        cfg = PRESETS[args.preset](**overrides)
        raw_model = GeoFieldLM(cfg).to(device)

    if args.opt == "muon":
        optimizer = MuonAdamW(
            raw_model.named_parameters(),
            lr=args.lr,
            muon_lr_mult=args.muon_lr_mult,
            weight_decay=args.weight_decay,
        )
    else:
        decay_params = [p for n, p in raw_model.named_parameters() if p.requires_grad and p.ndim >= 2]
        nodecay_params = [p for n, p in raw_model.named_parameters() if p.requires_grad and p.ndim < 2]
        optimizer = torch.optim.AdamW(
            [{"params": decay_params, "weight_decay": args.weight_decay}, {"params": nodecay_params, "weight_decay": 0.0}],
            lr=args.lr,
            betas=(0.9, 0.95),
            fused=(device.type == "cuda"),
        )

    start_step = 0
    tokens_seen = 0
    resume_file = out_dir / "trainer_state.pt"
    if args.resume and resume_file.exists():
        ckpt = torch.load(resume_file, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"])
        tokens_seen = int(ckpt["tokens_seen"])
        if is_master:
            print(f"Resumed from {resume_file} at step {start_step} ({tokens_seen / 1e9:.3f}B tokens)", flush=True)

    if is_master:
        st_bytes = raw_model.state_bytes_bf16()
        st_str = f"{st_bytes / 1e6:.2f} MB O(1)" if st_bytes > 0 else "O(T) quadratic KV"
        act_p, tot_p = raw_model.active_param_count()
        print(
            f"GeoField-Torch Pretraining | preset={args.preset} arch={args.arch} "
            f"active={act_p / 1e6:.2f}M total={tot_p / 1e6:.2f}M (all={raw_model.num_parameters() / 1e6:.2f}M) | "
            f"loop_k={cfg.loop_k} experts={cfg.n_experts} engram={cfg.use_engram} mtp_k={cfg.mtp_k} | "
            f"state={st_str} | device={device} world={world_size} triton={TRITON_AVAILABLE} amp={amp_dtype}",
            flush=True,
        )

    model: torch.nn.Module = raw_model
    if args.compile and device.type == "cuda":
        model = torch.compile(model)
    if ddp:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)

    loader = ShardedMemmapLoader(args.data_dir, seq_len=args.seq_len + max(0, cfg.mtp_k - 1), batch_size=args.batch_size, rank=rank, world_size=world_size, seed=args.seed)
    toks_per_step = args.batch_size * args.grad_acc * args.seq_len * world_size

    wandb_run = None
    if is_master and args.wandb_project:
        import wandb
        wandb_run = wandb.init(project=args.wandb_project, name=out_dir.name, config={**vars(args), **cfg.to_dict()})

    t0 = time.time()
    step_t0 = time.time()
    for step in range(start_step, args.steps):
        lr = wsd_lr(step, args.steps, args.lr, args.lr * args.min_lr_ratio, warmup=args.warmup)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for micro in range(args.grad_acc):
            xb, yb = loader.next_batch()
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            sync_ctx = model.no_sync() if (ddp and micro < args.grad_acc - 1) else nullcontext()
            with sync_ctx:
                with amp_ctx:
                    if cfg.mtp_k > 1:
                        full_t = torch.cat([xb, yb[:, -1:]], dim=1)
                        loss, ce1 = model(xb, mtp_tokens=full_t)
                    else:
                        _, loss = model(xb, yb)
                    loss = loss / args.grad_acc
                loss.backward()
                loss_accum += float(loss.item())

        gnorm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip).item())
        optimizer.step()
        if getattr(cfg, "n_experts", 0) > 0:
            raw_model.update_moe_balances(gamma=1e-3)
        tokens_seen += toks_per_step

        if is_master and ((step + 1) % args.log_every == 0 or step == start_step or (step + 1) == args.steps):
            dt = time.time() - step_t0
            steps_done = 1 if step == start_step else args.log_every
            tps = (toks_per_step * steps_done) / max(1e-4, dt)
            print(
                f"  [step {step + 1:6d}/{args.steps}] loss={loss_accum:.4f} ppl={math.exp(min(20, loss_accum)):.2f} "
                f"gnorm={gnorm:.2f} lr={lr:.2e} {tps / 1e3:.1f}k tok/s | total={tokens_seen / 1e9:.3f}B ({time.time() - t0:.0f}s)",
                flush=True,
            )
            if wandb_run is not None:
                wandb_run.log({"train/loss": loss_accum, "train/gnorm": gnorm, "train/lr": lr, "train/tok_s": tps, "tokens": tokens_seen}, step=step + 1)
            step_t0 = time.time()

        if is_master and ((step + 1) % args.eval_every == 0 or (step + 1) == args.steps):
            ppl, bpb = eval_wikitext2(raw_model, Path(args.data_dir), device, amp_ctx, seq_len=min(1024, args.seq_len))
            sample = sample_streaming(raw_model, device, amp_dtype)
            if ppl is not None:
                print(f"    -> WikiText-2 PPL={ppl:.2f} (BPB={bpb:.4f}) | Sample: {sample[:160]}", flush=True)
                if wandb_run is not None:
                    wandb_run.log({"val/wikitext2_ppl": ppl, "val/wikitext2_bpb": bpb}, step=step + 1)

        if is_master and ((step + 1) % args.save_every == 0 or (step + 1) == args.steps):
            act_p, tot_p = raw_model.active_param_count()
            meta = {
                "step": step + 1,
                "tokens_seen": tokens_seen,
                "loss": loss_accum,
                "active_params": act_p,
                "total_params": tot_p,
            }
            raw_model.save_checkpoint(out_dir, extra=meta, save_bf16=args.save_bf16)
            tmp_st = out_dir / "trainer_state.pt.tmp"
            torch.save(
                {"model": raw_model.state_dict(), "optimizer": optimizer.state_dict(), "step": step + 1, "tokens_seen": tokens_seen},
                tmp_st,
            )
            os.replace(tmp_st, resume_file)
            print(f"    [ckpt saved atomically @ step {step + 1} -> {out_dir}]", flush=True)

    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
