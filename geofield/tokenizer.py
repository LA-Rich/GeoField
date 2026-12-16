"""Self-contained tokenizers for GeoFieldLM (zero external dependencies).

Supports:
  - CharTokenizer: compact character vocabulary built from any corpus (with UTF-8
    serialization stored directly inside checkpoints and C++ .gfbin exports).
  - ByteTokenizer: universal 256-token UTF-8 byte tokenizer (zero <unk> tokens).
"""

from __future__ import annotations

import numpy as np


class CharTokenizer:
    """Compact character-level tokenizer with index 0 reserved for unknown chars."""

    def __init__(self, chars: list[str]):
        # chars[0] is "<unk>" sentinel (mapped to "?" on decode if ever sampled)
        self.id_to_str: list[str] = list(chars)
        self.str_to_id: dict[str, int] = {ch: i for i, ch in enumerate(self.id_to_str)}

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_str)

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        uniq = sorted(set(text))
        return cls(["\x00"] + uniq)

    def encode(self, text: str) -> list[int]:
        s2i = self.str_to_id
        return [s2i.get(ch, 0) for ch in text]

    def decode(self, ids: list[int] | np.ndarray) -> str:
        out = []
        n = len(self.id_to_str)
        for i in ids:
            ii = int(i)
            if 0 < ii < n:
                out.append(self.id_to_str[ii])
        return "".join(out)

    def decode_token(self, token_id: int) -> str:
        ii = int(token_id)
        if 0 < ii < len(self.id_to_str):
            return self.id_to_str[ii]
        return ""

    def to_dict(self) -> dict:
        return {"kind": "char", "chars": self.id_to_str}

    @classmethod
    def from_dict(cls, d: dict) -> "CharTokenizer":
        return cls(d["chars"])


class ByteTokenizer:
    """Universal 256-token UTF-8 byte tokenizer (handles any text, code, or Unicode)."""

    @property
    def vocab_size(self) -> int:
        return 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int] | np.ndarray) -> str:
        return bytes(int(i) & 0xFF for i in ids).decode("utf-8", errors="replace")

    def decode_token(self, token_id: int) -> str:
        return bytes([int(token_id) & 0xFF]).decode("utf-8", errors="replace")

    def to_dict(self) -> dict:
        return {"kind": "byte"}

    @classmethod
    def from_dict(cls, _d: dict) -> "ByteTokenizer":
        return cls()


from .bpe import ByteBPETokenizer


def tokenizer_from_dict(d: dict) -> CharTokenizer | ByteTokenizer | ByteBPETokenizer:
    kind = d.get("kind")
    if kind == "byte":
        return ByteTokenizer.from_dict(d)
    if kind == "bpe":
        return ByteBPETokenizer.from_dict(d)
    return CharTokenizer.from_dict(d)
