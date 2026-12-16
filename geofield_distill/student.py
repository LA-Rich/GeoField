"""GeoField-H Surgical Student Model Transplanted from Qwen2.5 Teacher.

Keeps 100% of Qwen2.5's pretrained Embeddings, RMSNorms, SwiGLU FFNs, and 1-in-4
Attention layers (clamped to constant-memory Sliding-Window Attention W=512).
Replaces 75% of quadratic attention layers (18 of 24 in Qwen2.5-0.5B) with
Exact-O(d) Householder-Delta GeoField layers (H=14, dk=16, dv=64, R=2, rot_deadzone=0.05),
surgically transplanting Qwen's pretrained `v_proj` and `o_proj` weights on step 0!

Total constant O(1) streaming state at ANY context length (even 1,000,000 tokens):
  18 GeoField layers (0.59 MB) + 6 SWA-512 layers (1.50 MB) = 2.09 MB (bf16)!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from geofield_mlx.kernels import householder_delta_metal
from geofield_mlx.kernels_v4 import householder_delta_step_metal, householder_delta_fused_proj_step_metal
from .qwen_teacher import Qwen2Attention, Qwen2MLP, Qwen2Teacher


def _unit_norm(x: mx.array, eps: float = 1e-6) -> mx.array:
    x32 = x.astype(mx.float32)
    return (x32 * mx.rsqrt(mx.sum(x32 * x32, axis=-1, keepdims=True) + eps)).astype(x.dtype)


class GeoFieldAttnReplacement(nn.Module):
    """Drop-in O(d) Householder-Delta replacement for a Qwen2Attention sub-block.

    Uses separate projections so Qwen's pretrained `v_proj` and `o_proj` transplant
    cleanly without shape distortion, and keeps exact O(1) streaming parity with
    our fused Metal GPU register kernel (dk=16, dv=64, R=2, rot_deadzone=0.05).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_key: int = 16,
        d_val: int = 64,
        n_householder: int = 2,
        conv_kernel: int = 4,
        rot_init: float = -3.0,
        alpha_init: float = -1.5,
        rot_deadzone: float = 0.05,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_key = d_key
        self.d_val = d_val
        self.n_householder = n_householder
        self.n_pairs = n_householder // 2
        self.conv_kernel = conv_kernel
        self.rot_deadzone = rot_deadzone

        if conv_kernel > 1:
            self.conv_w = mx.random.normal((conv_kernel, d_model)) * math.sqrt(1.0 / conv_kernel)
            self.conv_b = mx.zeros((d_model,))
            self.conv_scale = mx.full((d_model,), 0.05)

        # Geometric routing & transport projections (p1, p2, g, k, alpha, q)
        self.route_per_head = n_householder * d_key + self.n_pairs + 2 * d_key + 1
        self.route_proj = nn.Linear(d_model, n_heads * self.route_per_head, bias=True)
        b_init = mx.zeros((n_heads, self.route_per_head))
        if self.n_pairs > 0:
            b_init = b_init.at[:, n_householder * d_key : n_householder * d_key + self.n_pairs].add(rot_init)
        off_a = n_householder * d_key + self.n_pairs + d_key
        b_init = b_init.at[:, off_a].add(alpha_init)
        self.route_proj.bias = b_init.reshape(-1)

        # Value & Output projections (surgically transplanted from Qwen's v_proj & o_proj!)
        self.v_proj = nn.Linear(d_model, n_heads * d_val, bias=True)
        self.o_proj = nn.Linear(n_heads * d_val, d_model, bias=False)
        self.s0 = mx.zeros((n_heads, d_key, d_val))

    def _build_route(self, u: mx.array):
        B, T, _ = u.shape
        H, dk, R = self.n_heads, self.d_key, self.n_householder
        rh = self.route_proj(u).reshape(B, T, H, self.route_per_head)

        off = 0
        p_raw = []
        for _ in range(R):
            p_raw.append(rh[..., off : off + dk])
            off += dk
        g_raw = []
        for _ in range(self.n_pairs):
            g_raw.append(rh[..., off : off + 1])
            off += 1
        k_raw = rh[..., off : off + dk]; off += dk
        a_raw = rh[..., off]; off += 1
        q_raw = rh[..., off : off + dk]

        n_list = []
        dz = float(self.rot_deadzone)
        for idx in range(self.n_pairs):
            n1 = _unit_norm(p_raw[2 * idx])
            sig = mx.sigmoid(g_raw[idx].astype(mx.float32))
            gamma = (mx.clip((sig - dz) / (1.0 - dz), 0.0, 1.0) if dz > 0.0 else sig).astype(u.dtype)
            n2 = _unit_norm(n1 + (2.0 * gamma) * p_raw[2 * idx + 1])
            n_list.append(n1)
            n_list.append(n2)
        n_all = mx.stack(n_list, axis=0) if R > 0 else mx.zeros((1, B, T, H, dk), dtype=u.dtype)
        k_hat = _unit_norm(k_raw)
        alpha = mx.sigmoid(a_raw.astype(mx.float32)).astype(u.dtype)
        q_hat = _unit_norm(q_raw)
        return n_all, k_hat, alpha, q_hat

    def __call__(self, x_n1: mx.array) -> mx.array:
        B, T, D = x_n1.shape
        if self.conv_kernel > 1:
            K = self.conv_kernel
            pad = mx.zeros((B, K - 1, D), dtype=x_n1.dtype)
            x_pad = mx.concatenate([pad, x_n1], axis=1)
            acc = self.conv_b.astype(x_n1.dtype)
            for j in range(K):
                acc = acc + x_pad[:, j : j + T, :] * self.conv_w[j].astype(x_n1.dtype)
            u = x_n1 + self.conv_scale.astype(x_n1.dtype) * nn.silu(acc)
        else:
            u = x_n1

        n_all, k_hat, alpha, q_hat = self._build_route(u)
        v_raw = self.v_proj(x_n1).reshape(B, T, self.n_heads, self.d_val)
        s0_b = mx.broadcast_to(self.s0.astype(x_n1.dtype)[None], (B, self.n_heads, self.d_key, self.d_val))
        y_seq = householder_delta_metal(s0_b, n_all, k_hat, alpha, v_raw, q_hat, R=self.n_householder)
        return self.o_proj(y_seq.reshape(B, T, self.n_heads * self.d_val))

    def init_cache(self, batch_size: int = 1, dtype=mx.bfloat16) -> dict:
        # Keep geometric state S in float32 to match the fused Metal register kernel with zero drift!
        st = {"S": mx.broadcast_to(self.s0.astype(mx.float32)[None], (batch_size, self.n_heads, self.d_key, self.d_val))}
        if self.conv_kernel > 1:
            st["conv_buf"] = mx.zeros((batch_size, self.conv_kernel - 1, self.d_model), dtype=dtype)
        return st

    def step(self, x_n1: mx.array, cache: dict) -> tuple[mx.array, dict]:
        """Fused Metal O(1)-memory streaming step/chunk (x_n1: (B, T, D), T >= 1)."""
        B, T, D = x_n1.shape
        if self.conv_kernel > 1:
            K = self.conv_kernel
            win = mx.concatenate([cache["conv_buf"], x_n1], axis=1)
            if T == 1:
                acc = self.conv_b.astype(x_n1.dtype) + mx.sum(win * self.conv_w.astype(x_n1.dtype)[None], axis=1, keepdims=True)
            else:
                acc = self.conv_b.astype(x_n1.dtype)
                for j in range(K):
                    acc = acc + win[:, j : j + T, :] * self.conv_w[j].astype(x_n1.dtype)
            u = x_n1 + self.conv_scale.astype(x_n1.dtype) * nn.silu(acc)
            next_buf = win[:, -(K - 1) :, :]
        else:
            u = x_n1
            next_buf = None

        v_raw = self.v_proj(x_n1).reshape(B, T, self.n_heads, self.d_val)
        if self.n_householder <= 2 and self.d_key <= 16:
            route_h = self.route_proj(u).reshape(B, T, self.n_heads, self.route_per_head)
            y, S_next = householder_delta_fused_proj_step_metal(
                cache["S"],
                route_h,
                v_in=v_raw,
                R=self.n_householder,
                rot_deadzone=float(self.rot_deadzone),
                surprise=False,
                return_states=False,
            )
        else:
            n_all, k_hat, alpha, q_hat = self._build_route(u)
            y, S_next = householder_delta_step_metal(
                cache["S"], n_all, k_hat, alpha, v_raw, q_hat, R=self.n_householder, surprise=False, return_states=False
            )
        out = self.o_proj(y.reshape(B, T, self.n_heads * self.d_val))
        nst = {"S": S_next}
        if next_buf is not None:
            nst["conv_buf"] = next_buf
        return out, nst


class GeoFieldQwenLayer(nn.Module):
    def __init__(self, cfg: dict, is_swa: bool, d_key: int = 16, swa_window: int = 512, rot_deadzone: float = 0.05):
        super().__init__()
        D = cfg["hidden_size"]
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.is_swa = is_swa
        self.input_layernorm = nn.RMSNorm(D, eps=eps)
        if is_swa:
            self.self_attn = Qwen2Attention(cfg, swa_window=swa_window)
        else:
            H = cfg["num_attention_heads"]
            self.self_attn = GeoFieldAttnReplacement(
                d_model=D, n_heads=H, d_key=d_key, d_val=D // H,
                n_householder=2, conv_kernel=4, rot_deadzone=rot_deadzone,
            )
        self.post_attention_layernorm = nn.RMSNorm(D, eps=eps)
        self.mlp = Qwen2MLP(D, cfg["intermediate_size"])

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class GeoFieldQwenBody(nn.Module):
    def __init__(self, cfg: dict, swa_every: int = 4, swa_window: int = 512, d_key: int = 16, rot_deadzone: float = 0.05):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        self.layers = [
            GeoFieldQwenLayer(
                cfg,
                is_swa=(swa_every > 0 and ((l + 1) % swa_every == 0)),
                d_key=d_key,
                swa_window=swa_window,
                rot_deadzone=rot_deadzone,
            )
            for l in range(cfg["num_hidden_layers"])
        ]
        self.norm = nn.RMSNorm(cfg["hidden_size"], eps=float(cfg.get("rms_norm_eps", 1e-6)))


class GeoFieldQwenStudent(nn.Module):
    def __init__(self, cfg: dict, swa_every: int = 4, swa_window: int = 512, d_key: int = 16, rot_deadzone: float = 0.05):
        super().__init__()
        self.cfg = dict(cfg)
        self.swa_every = swa_every
        self.swa_window = swa_window
        self.d_key = d_key
        self.rot_deadzone = rot_deadzone
        self.model = GeoFieldQwenBody(cfg, swa_every=swa_every, swa_window=swa_window, d_key=d_key, rot_deadzone=rot_deadzone)
        self.tie_word_embeddings = bool(cfg.get("tie_word_embeddings", True))
        if not self.tie_word_embeddings:
            self.lm_head = nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)

    def state_bytes_bf16(self) -> int:
        D = self.cfg["hidden_size"]
        H = self.cfg["num_attention_heads"]
        H_kv = self.cfg["num_key_value_heads"]
        dh = D // H
        total = 0
        for layer in self.model.layers:
            if layer.is_swa:
                total += 2 * max(0, self.swa_window - 1) * H_kv * dh * 2
            else:
                total += (H * self.d_key * dh + 3 * D) * 2
        return total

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

    def init_cache(self, batch_size: int = 1, dtype=mx.bfloat16) -> list[dict]:
        return [l.self_attn.init_cache(batch_size=batch_size, dtype=dtype) for l in self.model.layers]

    def step(self, token_ids: mx.array, cache: list[dict]) -> tuple[mx.array, list[dict]]:
        """O(1)-memory streaming step or chunk prefill (token_ids: (B, T), T >= 1)."""
        x = self.model.embed_tokens(token_ids)
        new_cache = []
        for layer, st in zip(self.model.layers, cache):
            a_out, nst = layer.self_attn.step(layer.input_layernorm(x), st)
            x = x + a_out
            x = x + layer.mlp(layer.post_attention_layernorm(x))
            new_cache.append(nst)
        lg = self.logits_from_hidden(self.model.norm(x))
        return lg[:, -1, :], new_cache

    @classmethod
    def from_teacher(
        cls,
        teacher: Qwen2Teacher,
        swa_every: int = 4,
        swa_window: int = 512,
        d_key: int = 16,
        rot_deadzone: float = 0.05,
    ) -> "GeoFieldQwenStudent":
        """Surgically transplant Embeddings, Norms, SwiGLU FFNs, SWA layers, and v_proj/o_proj."""
        student = cls(teacher.cfg, swa_every=swa_every, swa_window=swa_window, d_key=d_key, rot_deadzone=rot_deadzone)
        student.model.embed_tokens.weight = teacher.model.embed_tokens.weight
        student.model.norm.weight = teacher.model.norm.weight
        if not student.tie_word_embeddings:
            student.lm_head.weight = teacher.lm_head.weight

        H = teacher.cfg["num_attention_heads"]
        H_kv = teacher.cfg["num_key_value_heads"]
        dh = teacher.cfg["hidden_size"] // H
        n_rep = H // H_kv

        for l_idx, (t_l, s_l) in enumerate(zip(teacher.model.layers, student.model.layers)):
            s_l.input_layernorm.weight = t_l.input_layernorm.weight
            s_l.post_attention_layernorm.weight = t_l.post_attention_layernorm.weight
            s_l.mlp.gate_proj.weight = t_l.mlp.gate_proj.weight
            s_l.mlp.up_proj.weight = t_l.mlp.up_proj.weight
            s_l.mlp.down_proj.weight = t_l.mlp.down_proj.weight

            if s_l.is_swa:
                # Copy exact pretrained Q/K/V/O weights & biases verbatim!
                s_l.self_attn.q_proj.weight = t_l.self_attn.q_proj.weight
                s_l.self_attn.q_proj.bias = t_l.self_attn.q_proj.bias
                s_l.self_attn.k_proj.weight = t_l.self_attn.k_proj.weight
                s_l.self_attn.k_proj.bias = t_l.self_attn.k_proj.bias
                s_l.self_attn.v_proj.weight = t_l.self_attn.v_proj.weight
                s_l.self_attn.v_proj.bias = t_l.self_attn.v_proj.bias
                s_l.self_attn.o_proj.weight = t_l.self_attn.o_proj.weight
            else:
                # Transplant exact pretrained o_proj and GQA-expanded v_proj into GeoField!
                s_l.self_attn.o_proj.weight = t_l.self_attn.o_proj.weight
                vw = t_l.self_attn.v_proj.weight.reshape(H_kv, dh, -1)  # (H_kv, dh, D)
                vb = t_l.self_attn.v_proj.bias.reshape(H_kv, dh)        # (H_kv, dh)
                vw_exp = mx.repeat(vw, n_rep, axis=0).reshape(H * dh, -1)
                vb_exp = mx.repeat(vb, n_rep, axis=0).reshape(H * dh)
                s_l.self_attn.v_proj.weight = vw_exp
                s_l.self_attn.v_proj.bias = vb_exp

        student.set_dtype(mx.bfloat16)
        mx.eval(student.parameters())
        return student

    def save(self, out_dir: str | Path, teacher_repo: str, meta: dict | None = None):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        weights = dict(tree_flatten(self.parameters()))
        mx.save_safetensors(str(out_dir / "model.safetensors"), weights)
        (out_dir / "geofield_cfg.json").write_text(json.dumps({
            "teacher_repo": teacher_repo,
            "qwen_cfg": self.cfg,
            "swa_every": self.swa_every,
            "swa_window": self.swa_window,
            "d_key": self.d_key,
            "rot_deadzone": self.rot_deadzone,
        }, indent=2))
        if meta is not None:
            (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, model_dir: str | Path) -> tuple["GeoFieldQwenStudent", dict, dict]:
        from geofield_mlx.fast_infer import load_geofield_any
        student, _, gcfg, meta, _ = load_geofield_any(model_dir)
        return student, gcfg, meta
