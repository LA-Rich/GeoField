"""Interactive Apple Silicon GPU Streaming Chat CLI for Distilled GeoField-H-0.5B.

Runs true O(1)-memory streaming inference (constant 2.18 MB state even at 1M tokens!)
using Qwen2.5's exact `<|im_start|>`/`<|im_end|>` chat format.

Usage:
  uv run --no-project -p 3.12 --with mlx --with tokenizers --with huggingface_hub --with safetensors \
    python -B -m geofield_distill.chat --model results/geofield_distill/qwen05b_geofield_h_chat --interactive
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
import mlx.core as mx
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

from .student import GeoFieldQwenStudent


def sample_next(logits_1d: mx.array, temp: float = 0.6, top_p: float = 0.9, rep_pen: float = 1.08, seen: list[int] | None = None) -> int:
    lg = logits_1d.astype(mx.float32)
    if seen and rep_pen != 1.0:
        uniq = list(set(seen[-64:]))
        vals = lg[mx.array(uniq, dtype=mx.int32)]
        pen = mx.where(vals > 0, vals / rep_pen, vals * rep_pen)
        lg = lg.at[mx.array(uniq, dtype=mx.int32)].add(pen - vals)
    if temp <= 0.0:
        return int(mx.argmax(lg).item())
    probs = mx.softmax(lg / temp, axis=-1)
    mx.eval(probs)
    # Fast top-p sampling on top-64 candidates
    k = 64
    top_idx = mx.argpartition(-probs, kth=k)[:k]
    top_p_vals = probs[top_idx]
    order = mx.argsort(-top_p_vals)
    top_idx = top_idx[order]
    top_p_vals = top_p_vals[order]
    mx.eval(top_idx, top_p_vals)
    p_list = top_p_vals.tolist()
    i_list = top_idx.tolist()
    cum = 0.0
    kept_p, kept_i = [], []
    for pi, ii in zip(p_list, i_list):
        kept_p.append(pi)
        kept_i.append(ii)
        cum += pi
        if cum >= top_p:
            break
    s = sum(kept_p)
    probs_k = mx.array([x / s for x in kept_p], dtype=mx.float32)
    pick = int(mx.random.categorical(mx.log(probs_k + 1e-12)).item())
    return int(kept_i[pick])


def stream_reply(
    engine,
    tok: Tokenizer,
    cache: list[dict],
    prompt_chunk: str,
    max_new: int = 256,
    temp: float = 0.6,
    top_p: float = 0.9,
) -> tuple[str, list[dict], int, float]:
    ids = tok.encode(prompt_chunk, add_special_tokens=False).ids
    lg, _, cache = engine.prefill(ids, cache=cache)

    eos_ids = {151645, 151643}
    gen: list[int] = []
    printed = ""
    t0 = time.perf_counter()
    for _ in range(max_new):
        nxt = sample_next(lg[0], temp=temp, top_p=top_p, seen=gen)
        if nxt in eos_ids:
            end_ids = tok.encode("<|im_end|>\n", add_special_tokens=False).ids
            _, _, cache = engine.prefill(end_ids, cache=cache)
            break
        gen.append(nxt)
        full = tok.decode(gen)
        delta = full[len(printed) :]
        if delta and "\ufffd" not in delta:
            sys.stdout.write(delta)
            sys.stdout.flush()
            printed = full
        lg, cache = engine.step(nxt, cache)
        mx.async_eval(lg, cache)
    mx.eval(cache)
    dt = time.perf_counter() - t0
    full = tok.decode(gen)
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
    p.add_argument("--bench", type=int, default=0)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--temp", type=float, default=0.4)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--system", default="You are a helpful assistant.")
    args = p.parse_args()

    from geofield_mlx.fast_infer import GeoFieldTurboEngine, load_geofield_any
    student, _, gcfg, meta, qcfg = load_geofield_any(args.model)
    engine = GeoFieldTurboEngine(student, fuse=True)
    q_tag = qcfg["recipe"] if (qcfg and "recipe" in qcfg) else (f"q{qcfg['bits']}-g{qcfg['group_size']}" if qcfg else "bf16")
    disk_mb = (Path(args.model) / "model.safetensors").stat().st_size / (1024 * 1024)

    if args.bench > 0:
        st = engine.bench(n_tokens=args.bench, warmup=24, use_mtp=False)
        print(
            f"GeoField-H-0.5B Turbo GPU Streaming ({q_tag}, {disk_mb:.1f} MB SSD, O(1) state={student.state_bytes_bf16() / 1e6:.2f} MB):\n"
            f"  Latency:    {st['ms_per_tok']:.2f} ms/token\n"
            f"  Throughput: {st['tok_per_s']:.1f} tokens/sec"
        )
        return

    tok_dir = Path(snapshot_download(gcfg["teacher_repo"], allow_patterns=["tokenizer.json"]))
    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))

    print(
        f"Loaded GeoField-H-0.5B ({q_tag}, {disk_mb:.1f} MB SSD) from {args.model} "
        f"(O(1) constant state: {student.state_bytes_bf16() / 1e6:.2f} MB | Teacher: {gcfg['teacher_repo']})"
    )

    cache = engine.init_cache(batch_size=1)
    sys_prefix = f"<|im_start|>system\n{args.system}<|im_end|>\n"
    _, _, cache = engine.prefill(tok.encode(sys_prefix, add_special_tokens=False).ids, cache=cache)

    if args.prompt:
        turn = f"<|im_start|>user\n{args.prompt}<|im_end|>\n<|im_start|>assistant\n"
        _, cache, n_tok, dt = stream_reply(engine, tok, cache, turn, max_new=args.max_tokens, temp=args.temp, top_p=args.top_p)
        print(f"[{n_tok} tokens in {dt:.2f}s = {n_tok / max(1e-4, dt):.1f} tok/s | state = {student.state_bytes_bf16() / 1e6:.2f} MB O(1)]")
        return

    if args.interactive:
        print("Multi-turn O(1)-memory Turbo chat ready! Type 'exit' to quit or '/reset' to clear state.\n")
        while True:
            try:
                user_msg = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_msg or user_msg.lower() in {"exit", "quit"}:
                break
            if user_msg == "/reset":
                cache = engine.init_cache(batch_size=1)
                _, _, cache = engine.prefill(tok.encode(sys_prefix, add_special_tokens=False).ids, cache=cache)
                print("[State reset to 2.18 MB fresh O(1) memory]\n")
                continue
            sys.stdout.write("GeoField> ")
            sys.stdout.flush()
            turn = f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n"
            _, cache, n_tok, dt = stream_reply(engine, tok, cache, turn, max_new=args.max_tokens, temp=args.temp, top_p=args.top_p)
            print(f"  [{n_tok} tok @ {n_tok / max(1e-4, dt):.1f} tok/s | constant {student.state_bytes_bf16() / 1e6:.2f} MB]\n")


if __name__ == "__main__":
    main()
