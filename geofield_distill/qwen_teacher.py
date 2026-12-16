"""Exact pure-MLX Qwen2.5 Teacher Loader & Reference Inference (supports 0.5B / 1.5B / 3B).

Loads official HuggingFace safetensors weights & tokenizer directly without requiring
mlx-lm or transformers, and exposes per-layer (input_norm_x, attn_out, block_out) taps
for fast Stage-1 layerwise alignment and Stage-2 end-to-end distillation.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from huggingface_hub import snapshot_download
import mlx.core as mx
import mlx.nn as nn
from tokenizers import Tokenizer


class Qwen2MLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        if hasattr(self, "_gate_up_proj") and self._gate_up_proj is not None:
            gu = self._gate_up_proj(x)
            g, u = mx.split(gu, 2, axis=-1)
            return self.down_proj(nn.silu(g) * u)
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen2Attention(nn.Module):
    """Exact Qwen2.5 GQA Attention with Q/K/V biases and RoPE (optionally sliding-window!)."""

    def __init__(self, cfg: dict, swa_window: int = 0):
        super().__init__()
        D = cfg["hidden_size"]
        self.n_heads = cfg["num_attention_heads"]
        self.n_kv_heads = cfg["num_key_value_heads"]
        self.dh = D // self.n_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.scale = 1.0 / math.sqrt(self.dh)
        self.swa_window = swa_window

        self.q_proj = nn.Linear(D, self.n_heads * self.dh, bias=True)
        self.k_proj = nn.Linear(D, self.n_kv_heads * self.dh, bias=True)
        self.v_proj = nn.Linear(D, self.n_kv_heads * self.dh, bias=True)
        self.o_proj = nn.Linear(self.n_heads * self.dh, D, bias=False)
        self.rope = nn.RoPE(self.dh, traditional=False, base=float(cfg.get("rope_theta", 1000000.0)))

    def __call__(self, x: mx.array) -> mx.array:
        B, T, D = x.shape
        q = self.rope(self.q_proj(x).reshape(B, T, self.n_heads, self.dh).transpose(0, 2, 1, 3))
        k = self.rope(self.k_proj(x).reshape(B, T, self.n_kv_heads, self.dh).transpose(0, 2, 1, 3))
        v = self.v_proj(x).reshape(B, T, self.n_kv_heads, self.dh).transpose(0, 2, 1, 3)

        if self.swa_window > 0 and T > self.swa_window:
            pos = mx.arange(T)
            dist = pos[:, None] - pos[None, :]
            mask = ((dist >= 0) & (dist < self.swa_window))[None, None, :, :]
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        else:
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask="causal")
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, T, D))

    def init_cache(self, batch_size: int = 1, dtype=mx.bfloat16) -> dict:
        if self.swa_window > 0:
            Wp = max(0, self.swa_window - 1)
            return {
                "k_buf": mx.zeros((batch_size, self.n_kv_heads, Wp, self.dh), dtype=dtype),
                "v_buf": mx.zeros((batch_size, self.n_kv_heads, Wp, self.dh), dtype=dtype),
                "filled": mx.array(0, dtype=mx.int32),
                "offset": mx.array(0, dtype=mx.int32),
            }
        return {"k_buf": None, "v_buf": None, "offset": mx.array(0, dtype=mx.int32)}

    def step(self, x: mx.array, cache: dict) -> tuple[mx.array, dict]:
        B, T, D = x.shape
        offset = cache["offset"]
        if not isinstance(offset, mx.array):
            offset = mx.array(int(offset), dtype=mx.int32)
        if hasattr(self, "_qkv_proj") and self._qkv_proj is not None:
            qkv = self._qkv_proj(x)
            qd = self.n_heads * self.dh
            kvd = self.n_kv_heads * self.dh
            q_raw = qkv[..., :qd]
            k_raw = qkv[..., qd : qd + kvd]
            v_raw = qkv[..., qd + kvd :]
            q = self.rope(q_raw.reshape(B, T, self.n_heads, self.dh).transpose(0, 2, 1, 3), offset=offset)
            k = self.rope(k_raw.reshape(B, T, self.n_kv_heads, self.dh).transpose(0, 2, 1, 3), offset=offset)
            v = v_raw.reshape(B, T, self.n_kv_heads, self.dh).transpose(0, 2, 1, 3)
        else:
            q = self.rope(self.q_proj(x).reshape(B, T, self.n_heads, self.dh).transpose(0, 2, 1, 3), offset=offset)
            k = self.rope(self.k_proj(x).reshape(B, T, self.n_kv_heads, self.dh).transpose(0, 2, 1, 3), offset=offset)
            v = self.v_proj(x).reshape(B, T, self.n_kv_heads, self.dh).transpose(0, 2, 1, 3)

        if self.swa_window > 0:
            W = self.swa_window
            Wp = max(0, W - 1)
            filled = cache["filled"]
            if not isinstance(filled, mx.array):
                filled = mx.array(int(filled), dtype=mx.int32)
            kb, vb = cache["k_buf"], cache["v_buf"]
            k_win = mx.concatenate([kb, k], axis=2) if Wp > 0 else k
            v_win = mx.concatenate([vb, v], axis=2) if Wp > 0 else v
            if T == 1:
                k_pos = mx.arange(0, W, dtype=mx.int32)
                mask = (k_pos >= (Wp - filled))[None, None, None, :]
            else:
                q_pos = mx.arange(Wp, Wp + T, dtype=mx.int32)[:, None]
                k_pos = mx.arange(0, Wp + T, dtype=mx.int32)[None, :]
                dist = q_pos - k_pos
                mask = ((dist >= 0) & (dist < W) & (k_pos >= (Wp - filled)))[None, None, :, :]
            out = mx.fast.scaled_dot_product_attention(q, k_win, v_win, scale=self.scale, mask=mask)
            if Wp > 0:
                nk = k_win[:, :, -Wp:, :]
                nv = v_win[:, :, -Wp:, :]
            else:
                nk, nv = kb, vb
            new_cache = {
                "k_buf": nk,
                "v_buf": nv,
                "filled": mx.minimum(mx.array(Wp, dtype=mx.int32), filled + T),
                "offset": offset + T,
            }
        else:
            if cache["k_buf"] is None:
                k_all, v_all = k, v
            else:
                k_all = mx.concatenate([cache["k_buf"], k], axis=2)
                v_all = mx.concatenate([cache["v_buf"], v], axis=2)
            mask = "causal" if T > 1 else None
            out = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=self.scale, mask=mask)
            new_cache = {"k_buf": k_all, "v_buf": v_all, "offset": offset + T}

        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, T, D)), new_cache


class Qwen2DecoderLayer(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        D = cfg["hidden_size"]
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.input_layernorm = nn.RMSNorm(D, eps=eps)
        self.self_attn = Qwen2Attention(cfg, swa_window=0)
        self.post_attention_layernorm = nn.RMSNorm(D, eps=eps)
        self.mlp = Qwen2MLP(D, cfg["intermediate_size"])

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x

    def forward_with_taps(self, x: mx.array):
        x_n1 = self.input_layernorm(x)
        attn_out = self.self_attn(x_n1)
        x_mid = x + attn_out
        x_out = x_mid + self.mlp(self.post_attention_layernorm(x_mid))
        return x_out, x_n1, attn_out


class Qwen2ModelBody(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        self.layers = [Qwen2DecoderLayer(cfg) for _ in range(cfg["num_hidden_layers"])]
        self.norm = nn.RMSNorm(cfg["hidden_size"], eps=float(cfg.get("rms_norm_eps", 1e-6)))


class Qwen2Teacher(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        self.model = Qwen2ModelBody(cfg)
        self.tie_word_embeddings = bool(cfg.get("tie_word_embeddings", True))
        if not self.tie_word_embeddings:
            self.lm_head = nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)

    def hidden_states(self, tokens: mx.array) -> mx.array:
        x = self.model.embed_tokens(tokens)
        for layer in self.model.layers:
            x = layer(x)
        return self.model.norm(x)

    def hidden_states_with_checkpoints(self, tokens: mx.array, tap_indices: set[int]):
        x = self.model.embed_tokens(tokens)
        taps = {}
        for i, layer in enumerate(self.model.layers):
            x = layer(x)
            if i in tap_indices:
                taps[i] = x
        return self.model.norm(x), taps

    def logits_from_hidden(self, h: mx.array) -> mx.array:
        if self.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(h)
        return self.lm_head(h)

    def __call__(self, tokens: mx.array) -> mx.array:
        return self.logits_from_hidden(self.hidden_states(tokens))

    def collect_layer_taps(self, tokens: mx.array):
        """Return list of (x_n1, attn_out) per layer plus final normalized hidden state."""
        x = self.model.embed_tokens(tokens)
        taps = []
        for layer in self.model.layers:
            x, x_n1, attn_out = layer.forward_with_taps(x)
            taps.append((x_n1, attn_out))
        return taps, self.model.norm(x)

    def generate_greedy(self, token_ids: list[int], max_new: int = 80, eos_ids: set[int] | None = None) -> list[int]:
        eos_ids = eos_ids or {151645, 151643}
        caches = [l.self_attn.init_cache(batch_size=1, dtype=mx.bfloat16) for l in self.model.layers]

        def run_step(toks_arr):
            x = self.model.embed_tokens(toks_arr)
            for i, layer in enumerate(self.model.layers):
                a_out, caches[i] = layer.self_attn.step(layer.input_layernorm(x), caches[i])
                x = x + a_out
                x = x + layer.mlp(layer.post_attention_layernorm(x))
            return self.logits_from_hidden(self.model.norm(x)[:, -1:, :])[:, 0, :]

        lg = run_step(mx.array([token_ids], dtype=mx.int32))
        mx.eval(lg)
        gen = []
        for _ in range(max_new):
            nxt = int(mx.argmax(lg[0]).item())
            if nxt in eos_ids:
                break
            gen.append(nxt)
            lg = run_step(mx.array([[nxt]], dtype=mx.int32))
            mx.eval(lg)
        return gen


def load_qwen_teacher(repo_id: str = "Qwen/Qwen2.5-0.5B-Instruct") -> tuple[Qwen2Teacher, Tokenizer, dict, Path]:
    local_dir = Path(snapshot_download(
        repo_id,
        allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json", "*.safetensors", "model.safetensors.index.json"],
    ))
    cfg = json.loads((local_dir / "config.json").read_text())
    tok = Tokenizer.from_file(str(local_dir / "tokenizer.json"))
    teacher = Qwen2Teacher(cfg)

    # Load single or sharded safetensors
    weights = {}
    for sf in sorted(local_dir.glob("*.safetensors")):
        weights.update(mx.load(str(sf)))
    if cfg.get("tie_word_embeddings", True) and "lm_head.weight" in weights:
        weights.pop("lm_head.weight")
    teacher.load_weights(list(weights.items()))
    teacher.set_dtype(mx.bfloat16)
    mx.eval(teacher.parameters())
    return teacher, tok, cfg, local_dir
