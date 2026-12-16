"""Dataset builder for GeoField-MLX GPU Pretraining, Evaluation, and SFT.

Downloads and tokenizes (using the official Llama-2 32,000-vocab SentencePiece
tokenizer already in data/weight_rings/tokenizer.model) into fast memory-mapped
uint16 binary shards under data/geofield_mlx/:

  1. Pretraining shards (~35M tokens total):
     - FineWeb-Edu (HuggingFaceFW/fineweb-edu, sample-10BT streaming): ~30M tokens
     - TinyStories (local data/weight_rings/TinyStories-valid.txt train split): ~4.5M tokens
     - Repo technical docs & Python code: ~0.6M tokens
  2. Strictly held-out evaluation benchmarks:
     - val_fineweb.bin (~500K tokens from separate FineWeb-Edu documents)
     - val_wikitext2.bin (official Salesforce/wikitext wikitext-2-raw-v1 test split!)
     - val_tinystories.bin (exact 400 held-out stories matching BENCHMARK.md Suite 1!)
  3. Stage-2 General Instruction/Chat SFT dataset:
     - sft_alpaca.jsonl (yahma/alpaca-cleaned, real general-purpose English Q&A + coding)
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
OUT_DIR = ROOT / "data" / "geofield_mlx"


def load_tokenizer() -> sp.SentencePieceProcessor:
    return sp.SentencePieceProcessor(model_file=str(TOK_PATH))


def build_datasets(fineweb_tokens: int = 30_000_000, val_fineweb_tokens: int = 500_000):
    from datasets import load_dataset

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer()
    bos = tok.bos_id()
    eos = tok.eos_id()
    t0 = time.time()

    # 1) Official WikiText-2 test split (universal public LLM benchmark!)
    wt_path = OUT_DIR / "val_wikitext2.bin"
    wt_meta = OUT_DIR / "val_wikitext2.json"
    if not wt_path.exists():
        print("Downloading official WikiText-2 test split (Salesforce/wikitext)...", flush=True)
        ds_wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        wt_text = "\n".join(row["text"] for row in ds_wt if row["text"].strip())
        wt_ids = np.array(tok.encode(wt_text), dtype=np.uint16)
        wt_ids.tofile(wt_path)
        wt_meta.write_text(json.dumps({
            "tokens": int(len(wt_ids)),
            "bytes": len(wt_text.encode("utf-8")),
            "bytes_per_tok": len(wt_text.encode("utf-8")) / len(wt_ids),
        }, indent=2))
        print(f"  Saved {wt_path.name}: {len(wt_ids):,} toks ({len(wt_text.encode('utf-8')):,} bytes)", flush=True)

    # 2) TinyStories train + exact 400 held-out val split
    ts_tr_path = OUT_DIR / "train_tinystories.bin"
    ts_va_path = OUT_DIR / "val_tinystories.bin"
    ts_meta = OUT_DIR / "val_tinystories.json"
    if not ts_va_path.exists() or not ts_tr_path.exists():
        print("Tokenizing local TinyStories (train + exact 400 held-out val stories)...", flush=True)
        stories = [
            s.strip()
            for s in (ROOT / "data" / "weight_rings" / "TinyStories-valid.txt").read_text().split("<|endoftext|>")
            if len(s.strip()) > 200
        ]
        tr_ids = []
        for s in stories[:-400]:
            tr_ids.append(bos)
            tr_ids.extend(tok.encode(s))
            tr_ids.append(eos)
        np.array(tr_ids, dtype=np.uint16).tofile(ts_tr_path)

        va_text = "\n\n".join(stories[-400:])
        va_ids = np.array(tok.encode(va_text), dtype=np.uint16)
        va_ids.tofile(ts_va_path)
        ts_meta.write_text(json.dumps({
            "tokens": int(len(va_ids)),
            "bytes": len(va_text.encode("utf-8")),
            "bytes_per_tok": len(va_text.encode("utf-8")) / len(va_ids),
        }, indent=2))
        print(f"  Saved train_tinystories.bin ({len(tr_ids):,} toks) & val_tinystories.bin ({len(va_ids):,} toks)", flush=True)

    # 3) FineWeb-Edu streaming (high-quality educational web text, science, tech, history, code)
    fw_tr_path = OUT_DIR / "train_fineweb.bin"
    fw_va_path = OUT_DIR / "val_fineweb.bin"
    fw_meta = OUT_DIR / "val_fineweb.json"
    if not fw_tr_path.exists() or not fw_va_path.exists():
        print(f"Streaming FineWeb-Edu ({fineweb_tokens/1e6:.1f}M train + {val_fineweb_tokens/1e3:.0f}K val tokens)...", flush=True)
        ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        va_buf: list[int] = []
        va_bytes = 0
        tr_buf: list[int] = []
        n_docs = 0
        for row in ds_fw:
            txt = row.get("text", "").strip()
            if len(txt) < 120:
                continue
            ids = [bos] + tok.encode(txt) + [eos]
            n_docs += 1
            if len(va_buf) < val_fineweb_tokens:
                va_buf.extend(ids)
                va_bytes += len(txt.encode("utf-8"))
            else:
                tr_buf.extend(ids)
                if len(tr_buf) % 5_000_000 < len(ids):
                    print(f"    FineWeb-Edu: {len(tr_buf):,}/{fineweb_tokens:,} toks ({n_docs:,} docs, {time.time()-t0:.1f}s)", flush=True)
                if len(tr_buf) >= fineweb_tokens:
                    break
        va_arr = np.array(va_buf[:val_fineweb_tokens], dtype=np.uint16)
        tr_arr = np.array(tr_buf[:fineweb_tokens], dtype=np.uint16)
        va_arr.tofile(fw_va_path)
        tr_arr.tofile(fw_tr_path)
        fw_meta.write_text(json.dumps({
            "tokens": int(len(va_arr)),
            "bytes": int(va_bytes * (len(va_arr) / max(1, len(va_buf)))),
            "bytes_per_tok": va_bytes / max(1, len(va_buf)),
        }, indent=2))
        print(f"  Saved train_fineweb.bin ({len(tr_arr):,} toks) & val_fineweb.bin ({len(va_arr):,} toks)", flush=True)

    # 4) Stage-2 General Instruction / Chat SFT dataset (yahma/alpaca-cleaned)
    sft_path = OUT_DIR / "sft_alpaca.jsonl"
    if not sft_path.exists():
        print("Downloading Alpaca-Cleaned general instruction/chat SFT dataset...", flush=True)
        ds_sft = load_dataset("yahma/alpaca-cleaned", split="train")
        count = 0
        with open(sft_path, "w", encoding="utf-8") as f:
            for row in ds_sft:
                inst = (row.get("instruction") or "").strip()
                inp = (row.get("input") or "").strip()
                out = (row.get("output") or "").strip()
                if not inst or not out or len(out) > 1500:
                    continue
                user_msg = f"{inst}\n{inp}" if inp else inst
                f.write(json.dumps({"user": user_msg, "assistant": out}) + "\n")
                count += 1
        print(f"  Saved {sft_path.name}: {count:,} general-purpose chat pairs", flush=True)

    print(f"All datasets ready in {OUT_DIR} ({time.time()-t0:.1f}s)!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fineweb-tokens", type=int, default=30_000_000)
    ap.add_argument("--val-fineweb-tokens", type=int, default=500_000)
    args = ap.parse_args()
    build_datasets(fineweb_tokens=args.fineweb_tokens, val_fineweb_tokens=args.val_fineweb_tokens)
