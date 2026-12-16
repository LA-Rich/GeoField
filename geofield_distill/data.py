"""Dataset builder for GeoField-H Qwen2.5 Distillation (uint32 shards for 151,936 vocab).

Builds a fast, balanced ~25M-token distillation mix under `data/geofield_distill/qwen05b/`:
  - train_mix.bin     (uint32): shuffled mix of FineWeb-Edu (40%) + Cosmopedia-v2 (24%) +
                                Qwen-formatted SmolTalk chat/coding/math (36%)
  - val_wikitext2.bin (uint32): official WikiText-2 test split + exact byte count for BPB
  - chat_tokens.bin   (uint32): packed T=512 Qwen-formatted SmolTalk multi-turn conversations
  - chat_masks.bin    (uint8) : 1 strictly on assistant tokens (including <|im_end|>), 0 elsewhere
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
from datasets import load_dataset
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer


DEFAULT_SYSTEM = "You are a helpful assistant."


def format_qwen_chat(messages: list[dict], system: str = DEFAULT_SYSTEM) -> tuple[list[int], list[int]]:
    """Format a list of {role, content} dicts into Qwen2.5 token IDs and assistant mask."""
    raise RuntimeError("Use format_qwen_chat_tok(tok, messages)")


def format_qwen_chat_tok(tok: Tokenizer, messages: list[dict], system: str = DEFAULT_SYSTEM) -> tuple[list[int], list[int]]:
    """Tokenize multi-turn chat with exact Qwen2.5 `<|im_start|>`/`<|im_end|>` tokens + assistant mask."""
    ids: list[int] = []
    mask: list[int] = []

    has_sys = bool(messages and messages[0].get("role") == "system")
    if not has_sys and system:
        s_txt = f"<|im_start|>system\n{system}<|im_end|>\n"
        s_ids = tok.encode(s_txt, add_special_tokens=False).ids
        ids.extend(s_ids)
        mask.extend([0] * len(s_ids))

    for m in messages:
        role = m.get("role", "user")
        content = (m.get("content") or "").strip()
        if not content:
            continue
        hdr_ids = tok.encode(f"<|im_start|>{role}\n", add_special_tokens=False).ids
        body_ids = tok.encode(f"{content}<|im_end|>\n", add_special_tokens=False).ids
        ids.extend(hdr_ids)
        mask.extend([0] * len(hdr_ids))
        ids.extend(body_ids)
        mask.extend([1 if role == "assistant" else 0] * len(body_ids))

    return ids, mask


def _stream_hf_tokens(tok: Tokenizer, dataset_name: str, subset: str, target_tokens: int, eos_id: int) -> list[np.ndarray]:
    print(f"  Streaming {dataset_name}/{subset} -> {target_tokens / 1e6:.1f}M tokens...", flush=True)
    ds = load_dataset(dataset_name, subset, split="train", streaming=True)
    chunks: list[np.ndarray] = []
    cur: list[int] = []
    total = 0
    t0 = time.time()
    for row in ds:
        txt = (row.get("text") or "").strip()
        if len(txt) < 80:
            continue
        tids = tok.encode(txt, add_special_tokens=False).ids
        if not tids:
            continue
        cur.extend(tids)
        cur.append(eos_id)
        total += len(tids) + 1
        if len(cur) >= 65536:
            chunks.append(np.array(cur, dtype=np.uint32))
            cur = []
        if total >= target_tokens:
            break
    if cur:
        chunks.append(np.array(cur, dtype=np.uint32))
    print(f"    Collected {total / 1e6:.2f}M tokens in {time.time() - t0:.1f}s", flush=True)
    return chunks


def _build_chat_shards(
    tok: Tokenizer,
    sft_jsonl: Path,
    target_mix_tokens: int,
    target_sft_seqs: int,
    seq_len: int = 512,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    print(f"  Tokenizing local SmolTalk chat/coding ({sft_jsonl})...", flush=True)
    mix_chunks: list[np.ndarray] = []
    mix_cur: list[int] = []
    mix_total = 0

    sft_tok_seqs: list[np.ndarray] = []
    sft_msk_seqs: list[np.ndarray] = []
    pack_ids: list[int] = []
    pack_msk: list[int] = []

    eos_id = tok.token_to_id("<|im_end|>") or 151645
    t0 = time.time()
    with sft_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if mix_total >= target_mix_tokens and len(sft_tok_seqs) >= target_sft_seqs:
                break
            try:
                obj = json.loads(line)
            except Exception:
                continue
            msgs = obj.get("messages") or []
            if len(msgs) < 2:
                continue
            ids, msk = format_qwen_chat_tok(tok, msgs)
            if len(ids) < 24 or sum(msk) < 8:
                continue

            if mix_total < target_mix_tokens:
                mix_cur.extend(ids)
                mix_cur.append(eos_id)
                mix_total += len(ids) + 1
                if len(mix_cur) >= 65536:
                    mix_chunks.append(np.array(mix_cur, dtype=np.uint32))
                    mix_cur = []

            if len(sft_tok_seqs) < target_sft_seqs:
                # Pack into contiguous (seq_len + 1) windows for next-token prediction
                pack_ids.extend(ids)
                pack_msk.extend(msk)
                while len(pack_ids) >= seq_len + 1 and len(sft_tok_seqs) < target_sft_seqs:
                    win_i = pack_ids[: seq_len + 1]
                    win_m = pack_msk[: seq_len + 1]
                    pack_ids = pack_ids[seq_len + 1 :]
                    pack_msk = pack_msk[seq_len + 1 :]
                    if sum(win_m[1:]) >= 16:
                        sft_tok_seqs.append(np.array(win_i, dtype=np.uint32))
                        sft_msk_seqs.append(np.array(win_m, dtype=np.uint8))

    if mix_cur:
        mix_chunks.append(np.array(mix_cur, dtype=np.uint32))

    sft_toks = np.stack(sft_tok_seqs, axis=0) if sft_tok_seqs else np.zeros((0, seq_len + 1), dtype=np.uint32)
    sft_msks = np.stack(sft_msk_seqs, axis=0) if sft_msk_seqs else np.zeros((0, seq_len + 1), dtype=np.uint8)
    print(
        f"    Chat mix: {mix_total / 1e6:.2f}M tokens | SFT packed seqs: {len(sft_toks)} ({sft_toks.size / 1e6:.2f}M toks) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return mix_chunks, sft_toks, sft_msks


def build_distill_data(
    teacher_repo: str = "Qwen/Qwen2.5-0.5B-Instruct",
    out_dir: str = "data/geofield_distill/qwen05b",
    fineweb_tokens: int = 10_000_000,
    cosmo_tokens: int = 6_000_000,
    chat_mix_tokens: int = 9_000_000,
    sft_seqs: int = 12_000,
    seq_len: int = 512,
    seed: int = 42,
):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    meta_file = out_path / "meta.json"
    if meta_file.exists():
        print(f"Dataset already exists at {out_path} ({meta_file}). Skipping rebuild.", flush=True)
        return

    local_dir = Path(snapshot_download(teacher_repo, allow_patterns=["tokenizer.json", "config.json"]))
    tok = Tokenizer.from_file(str(local_dir / "tokenizer.json"))
    eos_id = tok.token_to_id("<|endoftext|>") or 151643

    print(f"Building Qwen distillation dataset for {teacher_repo} -> {out_path}", flush=True)

    # 1. Official WikiText-2 test split for exact BPB & PPL comparison vs Teacher
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_text = "\n".join(x for x in wt["text"] if x.strip())
    wt_bytes = len(wt_text.encode("utf-8"))
    wt_ids = np.array(tok.encode(wt_text, add_special_tokens=False).ids, dtype=np.uint32)
    wt_ids.tofile(out_path / "val_wikitext2.bin")
    print(f"  WikiText-2 test: {len(wt_ids):,} tokens ({wt_bytes:,} UTF-8 bytes)", flush=True)

    # 2. Gather FineWeb-Edu + Cosmopedia-v2 + Local SmolTalk chat/coding
    all_chunks: list[np.ndarray] = []
    if fineweb_tokens > 0:
        all_chunks.extend(_stream_hf_tokens(tok, "HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", fineweb_tokens, eos_id))
    if cosmo_tokens > 0:
        all_chunks.extend(_stream_hf_tokens(tok, "HuggingFaceTB/smollm-corpus", "cosmopedia-v2", cosmo_tokens, eos_id))

    sft_jsonl = Path("data/geofield_mlx_v3/sft_smoltalk.jsonl")
    if sft_jsonl.exists():
        c_chunks, sft_toks, sft_msks = _build_chat_shards(tok, sft_jsonl, chat_mix_tokens, sft_seqs, seq_len=seq_len)
        all_chunks.extend(c_chunks)
    else:
        raise FileNotFoundError(f"Expected local SmolTalk JSONL at {sft_jsonl}")

    # Split into 4096-token blocks and shuffle deterministically so every batch mixes all 3 domains!
    flat = np.concatenate(all_chunks)
    blk = 4096
    n_blk = len(flat) // blk
    blocks = flat[: n_blk * blk].reshape(n_blk, blk)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_blk)
    shuffled = blocks[perm].reshape(-1)
    shuffled.tofile(out_path / "train_mix.bin")

    # Shuffle SFT packed windows
    sft_perm = rng.permutation(len(sft_toks))
    sft_toks = sft_toks[sft_perm]
    sft_msks = sft_msks[sft_perm]
    sft_toks.tofile(out_path / "chat_tokens.bin")
    sft_msks.tofile(out_path / "chat_masks.bin")

    meta = {
        "teacher_repo": teacher_repo,
        "vocab_size": tok.get_vocab_size(),
        "train_mix_tokens": int(len(shuffled)),
        "val_wikitext2_tokens": int(len(wt_ids)),
        "val_wikitext2_bytes": int(wt_bytes),
        "chat_sft_seqs": int(len(sft_toks)),
        "chat_sft_seq_len": int(seq_len),
    }
    meta_file.write_text(json.dumps(meta, indent=2))
    print(f"Done! Saved {meta}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--out-dir", default="data/geofield_distill/qwen05b")
    p.add_argument("--fineweb-tokens", type=int, default=10_000_000)
    p.add_argument("--cosmo-tokens", type=int, default=6_000_000)
    p.add_argument("--chat-mix-tokens", type=int, default=9_000_000)
    p.add_argument("--sft-seqs", type=int, default=12_000)
    p.add_argument("--seq-len", type=int, default=512)
    args = p.parse_args()
    build_distill_data(
        teacher_repo=args.teacher,
        out_dir=args.out_dir,
        fineweb_tokens=args.fineweb_tokens,
        cosmo_tokens=args.cosmo_tokens,
        chat_mix_tokens=args.chat_mix_tokens,
        sft_seqs=args.sft_seqs,
        seq_len=args.seq_len,
    )
    os._exit(0)  # avoid HF datasets streaming background thread hang on exit


if __name__ == "__main__":
    main()
