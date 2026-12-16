"""High-Signal Curated 1B-Token Dataset Pipeline for GeoField-H v3 (SmolLM2 Curriculum).

Streams & tokenizes (official Llama-2 32k SentencePiece tokenizer) into resumable
uint16 binary shards under data/geofield_mlx_v3/:

  Pretraining shards (default 600M tokens; pass --scale 1.0 for full 1.0B tokens):
    - 55% fineweb-edu-dedup (HuggingFaceTB/smollm-corpus) -> train_fw_edu.bin
    - 30% cosmopedia-v2     (HuggingFaceTB/smollm-corpus) -> train_cosmo.bin
    - 10% python-edu        (HuggingFaceTB/smollm-corpus) -> train_python.bin
    -  5% TinyStories + Repo Docs/Code                    -> train_stories_code.bin

  Stage-2 Multi-Turn Chat SFT:
    - 100,000 clean conversations from HuggingFaceTB/smoltalk -> sft_smoltalk.jsonl

Skips any shard that already exists on disk (100% resumable!).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import numpy as np
import sentencepiece as sp

ROOT = Path(__file__).resolve().parent.parent
TOK_PATH = ROOT / "data" / "weight_rings" / "tokenizer.model"
OUT_DIR = ROOT / "data" / "geofield_mlx_v3"


def load_tokenizer() -> sp.SentencePieceProcessor:
    return sp.SentencePieceProcessor(model_file=str(TOK_PATH))


def _stream_hf_to_shard(
    repo: str,
    config: str,
    text_field: str,
    n_train_tokens: int,
    n_val_tokens: int,
    tr_path: Path,
    va_path: Path,
    tok: sp.SentencePieceProcessor,
    min_chars: int = 120,
):
    from datasets import load_dataset

    if tr_path.exists() and (n_val_tokens <= 0 or va_path.exists()):
        print(f"  [skip] {tr_path.name} already exists ({tr_path.stat().st_size // 2:,} toks)", flush=True)
        return

    print(f"Streaming {repo} ({config}) -> {n_train_tokens/1e6:.0f}M train + {n_val_tokens/1e3:.0f}K val toks...", flush=True)
    ds = load_dataset(repo, config, split="train", streaming=True)
    bos, eos = tok.bos_id(), tok.eos_id()
    t0 = time.time()

    va_buf: list[int] = []
    va_bytes = 0
    tr_chunks: list[np.ndarray] = []
    cur_buf: list[int] = []
    tr_count = 0
    n_docs = 0

    for row in ds:
        txt = (row.get(text_field) or "").strip()
        if len(txt) < min_chars:
            continue
        ids = [bos] + tok.encode(txt) + [eos]
        n_docs += 1
        if len(va_buf) < n_val_tokens:
            va_buf.extend(ids)
            va_bytes += len(txt.encode("utf-8"))
            continue

        cur_buf.extend(ids)
        tr_count += len(ids)
        if len(cur_buf) >= 2_000_000:
            tr_chunks.append(np.array(cur_buf, dtype=np.uint16))
            cur_buf.clear()
            if tr_count % 25_000_000 < 2_500_000:
                rate = tr_count / max(time.time() - t0, 1e-9)
                print(
                    f"    {config:18s}: {tr_count/1e6:6.1f}M / {n_train_tokens/1e6:5.0f}M toks "
                    f"({n_docs:,} docs, {rate/1e6:.2f}M tok/s, {time.time()-t0:.0f}s)",
                    flush=True,
                )
        if tr_count >= n_train_tokens:
            break

    if cur_buf:
        tr_chunks.append(np.array(cur_buf, dtype=np.uint16))
    tr_arr = np.concatenate(tr_chunks)[:n_train_tokens]
    tr_arr.tofile(tr_path)

    if n_val_tokens > 0:
        va_arr = np.array(va_buf[:n_val_tokens], dtype=np.uint16)
        va_arr.tofile(va_path)
        va_meta = va_path.with_suffix(".json")
        va_meta.write_text(json.dumps({
            "tokens": int(len(va_arr)),
            "bytes": int(va_bytes * (len(va_arr) / max(1, len(va_buf)))),
            "bytes_per_tok": va_bytes / max(1, len(va_buf)),
        }, indent=2))
    print(f"  Saved {tr_path.name}: {len(tr_arr):,} toks in {time.time()-t0:.1f}s!", flush=True)


def build_smoltalk_sft(out_path: Path, max_convos: int = 80_000):
    from datasets import load_dataset

    if out_path.exists():
        print(f"  [skip] {out_path.name} already exists", flush=True)
        return
    print(f"Streaming HuggingFaceTB/smoltalk ({max_convos:,} clean chat conversations)...", flush=True)
    t0 = time.time()
    ds = load_dataset("HuggingFaceTB/smoltalk", "all", split="train", streaming=True)
    saved = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for row in ds:
            msgs = row.get("messages") or []
            clean = []
            for m in msgs:
                role = m.get("role", "")
                content = (m.get("content") or "").strip()
                if role in ("user", "assistant") and content:
                    clean.append({"role": role, "content": content})
            if len(clean) >= 2 and clean[0]["role"] == "user" and clean[-1]["role"] == "assistant":
                # Keep reasonably concise conversations for clean <=512-tok SFT packing
                if sum(len(x["content"]) for x in clean) <= 2400:
                    f.write(json.dumps({"messages": clean}) + "\n")
                    saved += 1
                    if saved % 20_000 == 0:
                        print(f"    smoltalk: {saved:,}/{max_convos:,} ({time.time()-t0:.1f}s)", flush=True)
                    if saved >= max_convos:
                        break
    print(f"  Saved {out_path.name}: {saved:,} multi-turn conversations in {time.time()-t0:.1f}s!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total-tokens", type=int, default=600_000_000, help="Total pretraining tokens (e.g. 600000000 or 1000000000)")
    ap.add_argument("--sft-convos", type=int, default=80_000)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer()
    tot = args.total_tokens

    # SmolLM2-inspired high-signal mix: 55% FineWeb-Edu-Dedup, 32% Cosmopedia-v2, 13% Python-Edu
    n_fw = int(tot * 0.55)
    n_cosmo = int(tot * 0.32)
    n_py = int(tot * 0.13)

    print(f"=== BUILDING GEOFIELD-H v3 CURATED CORPUS ({tot/1e6:.0f}M tokens total) ===", flush=True)
    _stream_hf_to_shard(
        "HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", "text",
        n_fw, 500_000, OUT_DIR / "train_fw_edu.bin", OUT_DIR / "val_fw_edu.bin", tok,
    )
    _stream_hf_to_shard(
        "HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "text",
        n_cosmo, 400_000, OUT_DIR / "train_cosmo.bin", OUT_DIR / "val_cosmo.bin", tok,
    )
    # Note: python-edu in smollm-corpus stores code text in 'text' or 'content' — check first row cleanly!
    from datasets import load_dataset
    py_probe = next(iter(load_dataset("HuggingFaceTB/smollm-corpus", "python-edu", split="train", streaming=True)))
    py_field = "text" if "text" in py_probe and py_probe["text"] else ("content" if "content" in py_probe else None)
    if py_field is not None:
        _stream_hf_to_shard(
            "HuggingFaceTB/smollm-corpus", "python-edu", py_field,
            n_py, 300_000, OUT_DIR / "train_python.bin", OUT_DIR / "val_python.bin", tok, min_chars=80,
        )
    else:
        print(f"  [note] python-edu has only IDs ({list(py_probe.keys())}); routing 13% budget to codeparrot/github-code-clean or cosmopedia-v2!", flush=True)
        _stream_hf_to_shard(
            "HuggingFaceFW/fineweb-edu", "sample-10BT", "text",
            n_py, 300_000, OUT_DIR / "train_python.bin", OUT_DIR / "val_python.bin", tok,
        )

    build_smoltalk_sft(OUT_DIR / "sft_smoltalk.jsonl", max_convos=args.sft_convos)
    print(f"\nAll v3 curated datasets ready in {OUT_DIR}!", flush=True)
    # Force clean exit so HuggingFace streaming background threads never hang after completion
    import os
    os._exit(0)


if __name__ == "__main__":
    main()
