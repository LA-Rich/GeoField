"""Unified Tokenizer & Special-Token Codec for GeoField-Torch (vocab_size = 50,304).

GPT-2 tiktoken uses IDs 0..50,256 (50,257 tokens). GeoField-Torch pads vocab_size to
50,304 (a multiple of 64 for H100 Tensor Cores), giving 47 clean native special-token
slots (50,257..50,303) with ZERO embedding resizing between Pretraining and Reasoning SFT!

Reserved Special Token IDs:
  50256 : <|endoftext|>
  50257 : <|im_start|>
  50258 : <|im_end|>
  50259 : <think>
  50260 : </think>
"""

from __future__ import annotations

import tiktoken

EOT_ID = 50256
IM_START_ID = 50257
IM_END_ID = 50258
THINK_START_ID = 50259
THINK_END_ID = 50260

SPECIAL_TOKENS = {
    "<|im_start|>": IM_START_ID,
    "<|im_end|>": IM_END_ID,
    "<think>": THINK_START_ID,
    "</think>": THINK_END_ID,
}
ID_TO_SPECIAL = {v: k for k, v in SPECIAL_TOKENS.items()}


class GeoFieldTokenizer:
    """Fast GPT-2 BPE + native chat/reasoning special tokens inside 50,304 vocab."""

    def __init__(self):
        self.enc = tiktoken.get_encoding("gpt2")
        self.eot_token = EOT_ID
        self.vocab_size = 50304

    def encode_text(self, text: str) -> list[int]:
        return self.enc.encode_ordinary(text)

    def decode(self, ids: list[int], skip_special: bool = False) -> str:
        out = []
        buf: list[int] = []
        for tid in ids:
            if tid in ID_TO_SPECIAL or tid == EOT_ID:
                if buf:
                    out.append(self.enc.decode(buf))
                    buf = []
                if not skip_special:
                    out.append("<|endoftext|>" if tid == EOT_ID else ID_TO_SPECIAL[tid])
            elif 0 <= tid < EOT_ID:
                buf.append(tid)
        if buf:
            out.append(self.enc.decode(buf))
        return "".join(out)

    def encode_chat_turn(
        self,
        user: str,
        assistant: str,
        thinking: str = "",
        system: str = "You are GeoField, a helpful and rigorous AI assistant.",
    ) -> tuple[list[int], list[int]]:
        """Encode one turn into (token_ids, assistant_loss_mask)."""
        ids: list[int] = []
        mask: list[int] = []

        def add_seg(tids: list[int], m: int):
            ids.extend(tids)
            mask.extend([m] * len(tids))

        if system:
            add_seg([IM_START_ID] + self.encode_text(f"system\n{system}") + [IM_END_ID] + self.encode_text("\n"), 0)

        add_seg([IM_START_ID] + self.encode_text(f"user\n{user.strip()}") + [IM_END_ID] + self.encode_text("\n"), 0)
        add_seg([IM_START_ID] + self.encode_text("assistant\n"), 0)

        if thinking.strip():
            add_seg([THINK_START_ID] + self.encode_text(f"\n{thinking.strip()}\n") + [THINK_END_ID] + self.encode_text("\n"), 1)

        add_seg(self.encode_text(assistant.strip()) + [IM_END_ID] + self.encode_text("\n"), 1)
        return ids, mask

    def encode_chat_prompt(
        self,
        messages: list[dict],
        system: str = "You are GeoField, a helpful and rigorous AI assistant.",
        add_generation_prompt: bool = True,
    ) -> list[int]:
        ids: list[int] = []
        if system and (not messages or messages[0].get("role") != "system"):
            ids.extend([IM_START_ID] + self.encode_text(f"system\n{system}") + [IM_END_ID] + self.encode_text("\n"))
        for m in messages:
            role = m.get("role", "user")
            content = (m.get("content") or "").strip()
            thinking = (m.get("thinking") or "").strip()
            ids.extend([IM_START_ID] + self.encode_text(f"{role}\n"))
            if role == "assistant" and thinking:
                ids.extend([THINK_START_ID] + self.encode_text(f"\n{thinking}\n") + [THINK_END_ID] + self.encode_text("\n"))
            ids.extend(self.encode_text(content) + [IM_END_ID] + self.encode_text("\n"))
        if add_generation_prompt:
            ids.extend([IM_START_ID] + self.encode_text("assistant\n"))
        return ids
