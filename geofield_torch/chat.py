"""Interactive O(1)-Memory Streaming Chat & Reasoning CLI for GeoField-Torch.

Runs constant-memory multi-turn inference with live `<think>...</think>` display on CUDA,
Apple MPS, or CPU!

Usage:
  python3 -m geofield_torch.chat --model results/geofield_torch/geofield_1.5b_reasoner --interactive
"""

from __future__ import annotations

import argparse
import sys
import time
import torch

from .model import GeoFieldLM
from .tokenizer import GeoFieldTokenizer, IM_END_ID, IM_START_ID


def sample_next(logits: torch.Tensor, temp: float = 0.6, top_p: float = 0.9, rep_pen: float = 1.08, seen: list[int] | None = None) -> int:
    lg = logits.float().clone()
    if seen and rep_pen != 1.0:
        for tid in set(seen[-64:]):
            lg[tid] = lg[tid] / rep_pen if lg[tid] > 0 else lg[tid] * rep_pen
    if temp <= 0.0:
        return int(lg.argmax().item())
    probs = torch.softmax(lg / temp, dim=-1)
    sorted_p, sorted_i = torch.sort(probs, descending=True)
    cum = torch.cumsum(sorted_p, dim=-1)
    keep = cum <= top_p
    keep[0] = True
    p_kept = sorted_p[keep]
    p_kept = p_kept / p_kept.sum()
    idx = int(torch.multinomial(p_kept, 1).item())
    return int(sorted_i[keep][idx].item())


@torch.no_grad()
def stream_turn(model: GeoFieldLM, tok: GeoFieldTokenizer, device, cache: list[dict], chunk_ids: list[int], max_new: int, temp: float, top_p: float):
    lg = None
    for tid in chunk_ids:
        lg, cache = model.step(torch.tensor([[tid]], device=device, dtype=torch.long), cache)
    gen: list[int] = []
    printed = ""
    t0 = time.time()
    for _ in range(max_new):
        nxt = sample_next(lg[0], temp=temp, top_p=top_p, seen=gen)
        if nxt in (IM_END_ID, tok.eot_token):
            for et in [IM_END_ID] + tok.encode_text("\n"):
                _, cache = model.step(torch.tensor([[et]], device=device, dtype=torch.long), cache)
            break
        gen.append(nxt)
        full = tok.decode(gen, skip_special=False)
        delta = full[len(printed) :]
        if delta and "\ufffd" not in delta:
            sys.stdout.write(delta)
            sys.stdout.flush()
            printed = full
        lg, cache = model.step(torch.tensor([[nxt]], device=device, dtype=torch.long), cache)
    dt = time.time() - t0
    full = tok.decode(gen, skip_special=False)
    if len(full) > len(printed):
        sys.stdout.write(full[len(printed) :])
        sys.stdout.flush()
    print()
    return full, cache, len(gen), dt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--prompt", default="")
    p.add_argument("--interactive", action="store_true")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--temp", type=float, default=0.5)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--system", default="You are GeoField, a helpful and rigorous AI assistant.")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    model, _ = GeoFieldLM.load_checkpoint(args.model, map_location=device)
    model = model.to(device=device, dtype=dtype).eval()
    tok = GeoFieldTokenizer()

    st_mb = model.state_bytes_bf16() / 1e6
    print(f"Loaded GeoField-Torch ({model.num_parameters() / 1e6:.2f}M params | constant O(1) state: {st_mb:.2f} MB | device={device})")

    def fresh_cache():
        c = model.init_cache(batch_size=1, device=device, dtype=dtype)
        sys_ids = [IM_START_ID] + tok.encode_text(f"system\n{args.system}") + [IM_END_ID] + tok.encode_text("\n")
        for tid in sys_ids:
            _, c = model.step(torch.tensor([[tid]], device=device, dtype=torch.long), c)
        return c

    cache = fresh_cache()

    if args.prompt:
        turn_ids = [IM_START_ID] + tok.encode_text(f"user\n{args.prompt}") + [IM_END_ID] + tok.encode_text("\n") + [IM_START_ID] + tok.encode_text("assistant\n")
        _, cache, n_tok, dt = stream_turn(model, tok, device, cache, turn_ids, args.max_tokens, args.temp, args.top_p)
        print(f"[{n_tok} tokens in {dt:.2f}s = {n_tok / max(1e-4, dt):.1f} tok/s | state = {st_mb:.2f} MB O(1)]")
        return

    if args.interactive:
        print("Interactive O(1)-memory reasoning chat ready! Type 'exit' to quit or '/reset' to clear state.\n")
        while True:
            try:
                user = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user or user.lower() in {"exit", "quit"}:
                break
            if user == "/reset":
                cache = fresh_cache()
                print(f"[State reset to {st_mb:.2f} MB fresh O(1) memory]\n")
                continue
            sys.stdout.write("GeoField> ")
            sys.stdout.flush()
            turn_ids = [IM_START_ID] + tok.encode_text(f"user\n{user}") + [IM_END_ID] + tok.encode_text("\n") + [IM_START_ID] + tok.encode_text("assistant\n")
            _, cache, n_tok, dt = stream_turn(model, tok, device, cache, turn_ids, args.max_tokens, args.temp, args.top_p)
            print(f"  [{n_tok} tok @ {n_tok / max(1e-4, dt):.1f} tok/s | constant {st_mb:.2f} MB O(1)]\n")


if __name__ == "__main__":
    main()
