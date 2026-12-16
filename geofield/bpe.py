"""Fast, zero-dependency Byte-Level BPE Tokenizer for GeoFieldLM.

Features:
  - Base vocabulary 0..255 = raw UTF-8 bytes (zero <unk> tokens, lossless UTF-8 round-trip)
  - Learned merges 256..vocab_size-1 trained over pre-tokenized chunk frequencies
  - Serializes cleanly to JSON (inside .npz checkpoints) and binary (.gfbin for C++17)
"""

from __future__ import annotations

from collections import Counter
import re
import numpy as np

# Lightweight GPT-style pre-tokenization regex (splits words, numbers, punctuation, whitespace)
_CHUNK_RE = re.compile(r""" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+""")


class ByteBPETokenizer:
    """Lossless Byte-Level BPE tokenizer with fast chunk-cached encoding."""

    def __init__(self, merges: list[tuple[int, int]]):
        self.merges: list[tuple[int, int]] = [(int(a), int(b)) for a, b in merges]
        self.pair_to_id: dict[tuple[int, int], int] = {
            pair: 256 + i for i, pair in enumerate(self.merges)
        }
        self.vocab_bytes: list[bytes] = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.vocab_bytes.append(self.vocab_bytes[a] + self.vocab_bytes[b])
        self._chunk_cache: dict[bytes, tuple[int, ...]] = {}

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges)

    @classmethod
    def train(cls, text: str, vocab_size: int = 1024, min_freq: int = 2) -> "ByteBPETokenizer":
        assert vocab_size >= 256
        n_merges = vocab_size - 256

        # Count unique pre-tokenized byte chunks (dramatically faster than flat-array BPE!)
        chunk_counts: Counter[tuple[int, ...]] = Counter()
        for m in _CHUNK_RE.finditer(text):
            b = m.group(0).encode("utf-8")
            if b:
                chunk_counts[tuple(b)] += 1

        # Represent active chunks as list of [seq_tuple, freq]
        seqs: list[tuple[int, ...]] = list(chunk_counts.keys())
        freqs: list[int] = [chunk_counts[s] for s in seqs]

        # Build initial pair counts & inverted index pair -> set of chunk indices
        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_to_chunks: dict[tuple[int, int], set[int]] = {}
        for idx, seq in enumerate(seqs):
            f = freqs[idx]
            for i in range(len(seq) - 1):
                p = (seq[i], seq[i + 1])
                pair_counts[p] += f
                s = pair_to_chunks.get(p)
                if s is None:
                    pair_to_chunks[p] = {idx}
                else:
                    s.add(idx)

        merges: list[tuple[int, int]] = []
        for step in range(n_merges):
            if not pair_counts:
                break
            best_pair, best_freq = max(pair_counts.items(), key=lambda kv: kv[1])
            if best_freq < min_freq:
                break
            new_id = 256 + step
            merges.append(best_pair)
            a, b = best_pair

            affected = list(pair_to_chunks.pop(best_pair, ()))
            pair_counts.pop(best_pair, None)

            for idx in affected:
                seq = seqs[idx]
                f = freqs[idx]
                if len(seq) < 2:
                    continue
                # Subtract old pairs for this chunk
                for i in range(len(seq) - 1):
                    p = (seq[i], seq[i + 1])
                    if p != best_pair:
                        c = pair_counts.get(p, 0) - f
                        if c <= 0:
                            pair_counts.pop(p, None)
                            pair_to_chunks.pop(p, None)
                        else:
                            pair_counts[p] = c
                # Merge occurrences of (a, b) -> new_id
                out = []
                i = 0
                L = len(seq)
                while i < L:
                    if i + 1 < L and seq[i] == a and seq[i + 1] == b:
                        out.append(new_id)
                        i += 2
                    else:
                        out.append(seq[i])
                        i += 1
                new_seq = tuple(out)
                seqs[idx] = new_seq
                # Add new pairs for this chunk
                for i in range(len(new_seq) - 1):
                    p = (new_seq[i], new_seq[i + 1])
                    pair_counts[p] += f
                    s = pair_to_chunks.get(p)
                    if s is None:
                        pair_to_chunks[p] = {idx}
                    else:
                        s.add(idx)

        return cls(merges)

    def _encode_chunk(self, raw: bytes) -> tuple[int, ...]:
        cached = self._chunk_cache.get(raw)
        if cached is not None:
            return cached
        ids = list(raw)
        p2i = self.pair_to_id
        while len(ids) >= 2:
            best_rank = 1_000_000_000
            best_pos = -1
            for i in range(len(ids) - 1):
                nid = p2i.get((ids[i], ids[i + 1]))
                if nid is not None and nid < best_rank:
                    best_rank = nid
                    best_pos = i
            if best_pos < 0:
                break
            a, b = ids[best_pos], ids[best_pos + 1]
            # Merge all non-overlapping occurrences of (a, b) in this chunk
            out = []
            i = 0
            L = len(ids)
            while i < L:
                if i + 1 < L and ids[i] == a and ids[i + 1] == b:
                    out.append(best_rank)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        res = tuple(ids)
        if len(self._chunk_cache) < 65536:
            self._chunk_cache[raw] = res
        return res

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for m in _CHUNK_RE.finditer(text):
            b = m.group(0).encode("utf-8")
            if b:
                out.extend(self._encode_chunk(b))
        return out

    def decode(self, ids: list[int] | np.ndarray) -> str:
        vb = self.vocab_bytes
        n = len(vb)
        raw = b"".join(vb[int(i)] for i in ids if 0 <= int(i) < n)
        return raw.decode("utf-8", errors="replace")

    def decode_token(self, token_id: int) -> str:
        ii = int(token_id)
        if 0 <= ii < len(self.vocab_bytes):
            return self.vocab_bytes[ii].decode("utf-8", errors="replace")
        return ""

    def to_dict(self) -> dict:
        return {"kind": "bpe", "merges": [list(p) for p in self.merges]}

    @classmethod
    def from_dict(cls, d: dict) -> "ByteBPETokenizer":
        return cls([(a, b) for a, b in d["merges"]])
