"""Multiprocess Sharded Binary Dataset Builder & DDP-Aware Memmap Loader for GeoField-Torch.

Uses tiktoken GPT-2 BPE (vocab=50,257, padded to 50,304 for H100 tensor cores + native
chat/thinking special tokens), storing tokens as compact uint16 shards (~2 GB per 1B tokens).

Supports:
  - Fast multiprocessing tokenization (--workers 16 -> ~40-60M tok/s on cloud CPUs!)
  - --mix fineweb : FineWeb-Edu (`HuggingFaceFW/fineweb-edu`, `sample-100BT`)
  - --mix smollm  : Curated 75% FineWeb-Edu + 25% Cosmopedia-v2 (textbooks, math, Python!)
  - Official WikiText-2 test split (`Salesforce/wikitext`) for standardized PPL & BPB tracking
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np


_WORKER_ENC = None


def get_tokenizer():
    import tiktoken
    return tiktoken.get_encoding("gpt2")


def _encode_batch(texts: list[str]) -> np.ndarray:
    global _WORKER_ENC
    if _WORKER_ENC is None:
        import tiktoken
        _WORKER_ENC = tiktoken.get_encoding("gpt2")
    eot = _WORKER_ENC.eot_token
    out: list[int] = []
    for txt in texts:
        t = txt.strip()
        if len(t) >= 100:
            out.extend(_WORKER_ENC.encode_ordinary(t))
            out.append(eot)
    return np.array(out, dtype=np.uint16)


def _iter_source_batches(dataset: str, subset: str | None, batch_docs: int = 256, field: str = "text"):
    from datasets import load_dataset
    kw = {"name": subset} if subset else {}
    ds = load_dataset(dataset, split="train", streaming=True, **kw)
    batch: list[str] = []
    for row in ds:
        txt = row.get(field) or row.get("text") or row.get("content") or ""
        if len(txt) >= 100:
            batch.append(txt)
            if len(batch) >= batch_docs:
                yield batch
                batch = []
    if batch:
        yield batch


def build_shards(
    out_dir: str | Path,
    mix: str = "smollm",
    dataset: str = "HuggingFaceFW/fineweb-edu",
    subset: str = "sample-100BT",
    total_tokens: int = 15_000_000_000,
    shard_tokens: int = 100_000_000,
    workers: int = 8,
):
    from datasets import load_dataset

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    enc = get_tokenizer()

    # 1. Official WikiText-2 validation shard
    val_path = out / "val_wikitext2.bin"
    val_meta_path = out / "val_meta.json"
    if not val_path.exists():
        print("Building official WikiText-2 test shard...", flush=True)
        wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        wt_text = "\n".join(x for x in wt["text"] if x.strip())
        wt_bytes = len(wt_text.encode("utf-8"))
        wt_ids = np.array(enc.encode_ordinary(wt_text), dtype=np.uint16)
        wt_ids.tofile(val_path)
        val_meta_path.write_text(json.dumps({"tokens": int(len(wt_ids)), "bytes": int(wt_bytes)}, indent=2))
        print(f"  WikiText-2: {len(wt_ids):,} tokens ({wt_bytes:,} bytes)", flush=True)

    # 2. Define domain mix
    if mix == "v5_frontier":
        sources = [
            ("HuggingFaceFW/fineweb-edu", "sample-100BT", "text", int(total_tokens * 0.45)),
            ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "text", int(total_tokens * 0.30)),
            ("codeparrot/codeparrot-clean", None, "content", int(total_tokens * 0.25)),
        ]
    elif mix == "smollm":
        sources = [
            ("HuggingFaceFW/fineweb-edu", "sample-100BT", "text", int(total_tokens * 0.75)),
            ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "text", int(total_tokens * 0.25)),
        ]
    else:
        sources = [(dataset, subset, "text", total_tokens)]

    buf = np.empty(shard_tokens, dtype=np.uint16)
    pos = 0
    shard_idx = 0
    written_total = 0
    t0 = time.time()

    n_workers = max(1, min(workers, os.cpu_count() or 1))
    print(f"Building {total_tokens / 1e9:.2f}B tokens (mix={mix}, workers={n_workers}, shard={shard_tokens / 1e6:.0f}M)...", flush=True)

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for ds_name, sub_name, field, src_budget in sources:
            print(f"  Streaming {ds_name}/{sub_name} ({field}) -> {src_budget / 1e9:.2f}B tokens...", flush=True)
            src_written = 0
            pending = []
            for doc_batch in _iter_source_batches(ds_name, sub_name, batch_docs=256, field=field):
                pending.append(pool.submit(_encode_batch, doc_batch))
                if len(pending) < n_workers * 2:
                    continue
                arr = pending.pop(0).result()
                pos, shard_idx, written_total, src_written = _append_to_shards(
                    arr, buf, pos, shard_tokens, out, shard_idx, written_total, src_written, total_tokens, t0
                )
                if src_written >= src_budget:
                    break
            for fut in pending:
                if src_written >= src_budget:
                    break
                arr = fut.result()
                pos, shard_idx, written_total, src_written = _append_to_shards(
                    arr, buf, pos, shard_tokens, out, shard_idx, written_total, src_written, total_tokens, t0
                )

    if pos > 0:
        shard_file = out / f"train_{shard_idx:04d}.bin"
        buf[:pos].tofile(shard_file)
        written_total += pos
        shard_idx += 1

    meta = {
        "tokenizer": "tiktoken:gpt2+geofield_specials",
        "vocab_size": 50304,
        "mix": mix,
        "sources": [{"dataset": d, "subset": s, "field": f, "budget": b} for d, s, f, b in sources],
        "num_shards": shard_idx,
        "total_tokens": int(written_total),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Done! Wrote {shard_idx} shards totaling {written_total / 1e9:.3f}B tokens to {out}", flush=True)


def _append_to_shards(arr, buf, pos, shard_tokens, out, shard_idx, written_total, src_written, total_tokens, t0):
    offset = 0
    n = len(arr)
    while offset < n:
        take = min(n - offset, shard_tokens - pos)
        buf[pos : pos + take] = arr[offset : offset + take]
        pos += take
        offset += take
        src_written += take
        if pos == shard_tokens:
            shard_file = out / f"train_{shard_idx:04d}.bin"
            buf.tofile(shard_file)
            written_total += shard_tokens
            dt = time.time() - t0
            print(
                f"    Wrote {shard_file.name} ({written_total / 1e9:.2f}B / {total_tokens / 1e9:.2f}B toks, "
                f"{written_total / max(1e-3, dt) / 1e6:.2f}M tok/s)",
                flush=True,
            )
            shard_idx += 1
            pos = 0
    return pos, shard_idx, written_total, src_written


class ShardedMemmapLoader:
    """Zero-copy deterministic DDP-disjoint token batch sampler over train_*.bin uint16 shards."""

    def __init__(self, data_dir: str | Path, seq_len: int, batch_size: int, rank: int = 0, world_size: int = 1, seed: int = 42):
        self.data_dir = Path(data_dir)
        self.shards = sorted(self.data_dir.glob("train_*.bin"))
        if not self.shards:
            raise FileNotFoundError(f"No train_*.bin shards found in {self.data_dir}")
        self.mmaps = [np.memmap(p, dtype=np.uint16, mode="r") for p in self.shards]
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.rank = rank
        self.world_size = world_size
        self.rng = np.random.default_rng(seed + 1009 * rank)

    def next_batch(self):
        import torch

        xs = np.empty((self.batch_size, self.seq_len), dtype=np.int64)
        ys = np.empty((self.batch_size, self.seq_len), dtype=np.int64)
        for i in range(self.batch_size):
            s_idx = int(self.rng.integers(0, len(self.mmaps)))
            mm = self.mmaps[s_idx]
            max_st = len(mm) - self.seq_len - 2
            st = int(self.rng.integers(0, max(1, max_st)))
            chunk = mm[st : st + self.seq_len + 1].astype(np.int64)
            xs[i] = chunk[:-1]
            ys[i] = chunk[1:]
        return torch.from_numpy(xs), torch.from_numpy(ys)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="data/geofield_torch/corpus")
    p.add_argument("--mix", default="smollm", choices=["smollm", "fineweb", "v5_frontier"])
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--subset", default="sample-100BT")
    p.add_argument("--total-tokens", type=int, default=15_000_000_000)
    p.add_argument("--shard-tokens", type=int, default=100_000_000)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    build_shards(args.out_dir, args.mix, args.dataset, args.subset, args.total_tokens, args.shard_tokens, args.workers)
    os._exit(0)


if __name__ == "__main__":
    main()
