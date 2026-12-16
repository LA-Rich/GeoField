"""Interactive Apple Silicon GPU Streaming Chat & Completion CLI for GeoField-MLX.

Runs true O(1)-memory streaming inference on the M3 Ultra GPU (constant 1.21 MB state
for a 62.4M model at any context length!).

Examples:
  # Single prompt
  uv run --no-project -p 3.12 --with mlx --with sentencepiece==0.2.1 python -B -m geofield_mlx.chat \
    --model results/geofield_mlx/geofield_h_62m_chat --prompt "Explain how gravity works in simple terms."

  # Interactive chat REPL (persistent O(1) GPU state!)
  uv run --no-project -p 3.12 --with mlx --with sentencepiece==0.2.1 python -B -m geofield_mlx.chat \
    --model results/geofield_mlx/geofield_h_62m_chat --interactive

  # Benchmark streaming tokens/sec on M3 Ultra GPU
  uv run --no-project -p 3.12 --with mlx --with sentencepiece==0.2.1 python -B -m geofield_mlx.chat \
    --model results/geofield_mlx/geofield_h_62m_chat --bench 256
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import mlx.core as mx
import sentencepiece as sp

from .model import GeoFieldMLX, count_mlx_params

_PKG_TOK = Path(__file__).resolve().parent / "tokenizer.model"
_DATA_TOK = Path(__file__).resolve().parent.parent / "data" / "weight_rings" / "tokenizer.model"
TOK_PATH = _PKG_TOK if _PKG_TOK.exists() else _DATA_TOK


def load_tokenizer() -> sp.SentencePieceProcessor:
    return sp.SentencePieceProcessor(model_file=str(TOK_PATH))


def sample_next(logits: mx.array, temp: float = 0.7, top_p: float = 0.9, top_k: int = 40) -> int:
    lg = logits.astype(mx.float32)
    if temp <= 0.0:
        return int(mx.argmax(lg).item())
    lg = lg / temp
    if top_k > 0 and top_k < lg.shape[0]:
        idx = mx.argpartition(lg, -top_k)[-top_k:]
        vals = lg[idx]
        probs = mx.softmax(vals)
        if top_p < 1.0:
            order = mx.argsort(probs)[::-1]
            s_probs = probs[order]
            s_idx = idx[order]
            csum = mx.cumsum(s_probs)
            keep = mx.concatenate([mx.array([True]), csum[:-1] < top_p])
            s_probs = mx.where(keep, s_probs, 0.0)
            s_probs = s_probs / mx.sum(s_probs)
            pick = int(mx.random.categorical(mx.log(s_probs + 1e-12)).item())
            return int(s_idx[pick].item())
        pick = int(mx.random.categorical(mx.log(probs + 1e-12)).item())
        return int(idx[pick].item())
    return int(mx.random.categorical(lg).item())


def stream_reply(engine, tok, prompt_ids: list[int], cache, max_tokens: int, temp: float, top_p: float, top_k: int, rep_penalty: float = 1.12):
    eos = tok.eos_id()
    logits, _, cache = engine.prefill(prompt_ids, cache=cache)

    gen_ids: list[int] = []
    prev_text = ""
    t0 = time.perf_counter()
    for _ in range(max_tokens):
        lg = logits[0]
        if rep_penalty != 1.0 and gen_ids:
            recent = list(set(gen_ids[-48:]))
            idx_r = mx.array(recent, dtype=mx.int32)
            vals = lg[idx_r]
            pen = mx.where(vals > 0, vals / rep_penalty, vals * rep_penalty)
            lg = lg.at[idx_r].add(pen - vals)
        nxt = sample_next(lg, temp=temp, top_p=top_p, top_k=top_k)
        if nxt == eos:
            break
        gen_ids.append(nxt)
        full_text = tok.decode(gen_ids)
        delta = full_text[len(prev_text):]
        if "\nUser:" in full_text:
            break
        sys.stdout.write(delta)
        sys.stdout.flush()
        prev_text = full_text
        logits, cache = engine.step(nxt, cache)
        mx.async_eval(logits, cache)

    mx.eval(cache)
    dt = time.perf_counter() - t0
    return gen_ids, cache, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Checkpoint directory (bf16, q8, or q4)")
    ap.add_argument("--prompt", default="", help="Single prompt to run")
    ap.add_argument("--raw", action="store_true", help="Do not wrap prompt in User:/Assistant: chat template")
    ap.add_argument("--max-tokens", type=int, default=180)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--bench", type=int, default=0)
    args = ap.parse_args()

    mx.random.seed(args.seed)
    from .fast_infer import GeoFieldTurboEngine, load_geofield_any
    model, kind, _, meta, qcfg = load_geofield_any(args.model)
    engine = GeoFieldTurboEngine(model, fuse=True)
    st_kb = (model.state_bytes_bf16() if hasattr(model, "state_bytes_bf16") else model.cfg.state_bytes_bf16()) / 1024.0
    q_tag = qcfg["recipe"] if (qcfg and "recipe" in qcfg) else (f"q{qcfg['bits']}-g{qcfg['group_size']}" if qcfg else "bf16")
    disk_mb = (Path(args.model) / "model.safetensors").stat().st_size / (1024 * 1024)
    tok = load_tokenizer()

    if args.bench > 0:
        st = engine.bench(n_tokens=args.bench, warmup=24, use_mtp=False)
        print(
            f"GeoField-MLX Turbo GPU Streaming ({q_tag}, {disk_mb:.1f} MB SSD, O(1) state={st_kb:.1f} KB):\n"
            f"  Latency:    {st['ms_per_tok']:.2f} ms/token\n"
            f"  Throughput: {st['tok_per_s']:.1f} tokens/sec"
        )
        return

    if args.interactive:
        print(
            f"GeoField-H Turbo GPU Chat ({q_tag} | {disk_mb:.1f} MB SSD | constant O(1) state={st_kb:.1f} KB)\n"
            f"Commands: /reset, /temp <float>, /quit"
        )
        cache = engine.init_cache(batch_size=1)
        temp = args.temp
        first = True
        while True:
            try:
                line = input("\nYou> ").strip()
            except EOFError:
                break
            if not line:
                continue
            if line in ("/quit", "/exit"):
                break
            if line == "/reset":
                cache = engine.init_cache(batch_size=1)
                first = True
                print("[state cleared]")
                continue
            if line.startswith("/temp "):
                temp = float(line.split()[1])
                print(f"[temperature = {temp}]")
                continue
            prefix = ([tok.bos_id()] if first else []) + tok.encode(f"User: {line}\nAssistant:")
            first = False
            sys.stdout.write("GeoField> ")
            sys.stdout.flush()
            gen, cache, dt = stream_reply(engine, tok, prefix, cache, args.max_tokens, temp, args.top_p, args.top_k)
            sys.stdout.write(f"\n[{len(gen)} toks, {len(gen)/max(dt,1e-9):.1f} tok/s | state={st_kb:.1f} KB]\n")
        return

    prompt = args.prompt or "Explain what makes geometric sequence models memory-efficient."
    cache = engine.init_cache(batch_size=1)
    if args.raw:
        p_ids = [tok.bos_id()] + tok.encode(prompt)
        sys.stdout.write(prompt)
    else:
        p_ids = [tok.bos_id()] + tok.encode(f"User: {prompt}\nAssistant:")
    sys.stdout.flush()
    gen, _, dt = stream_reply(engine, tok, p_ids, cache, args.max_tokens, args.temp, args.top_p, args.top_k)
    sys.stderr.write(f"\n\n[GeoField-MLX Turbo GPU ({q_tag}) | {len(gen)} toks in {dt:.2f}s ({len(gen)/max(dt,1e-9):.1f} tok/s) | O(1) state={st_kb:.1f} KB]\n")


if __name__ == "__main__":
    main()
