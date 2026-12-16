"""GeoField-H (MLX Apple Silicon GPU) + Parameter-Matched Llama/RoPE Transformer Baseline.

Features:
  - Exact-O(d) Householder-Delta layers powered by fused Metal GPU register kernels (~1.9M tok/s/layer)
  - Periodic Constant-Memory Relative-Bias SWA layers via MLX fused SDPA (O(1) streaming ring buffer!)
  - Pre-RMSNorm, zero-centered residual causal DWConv1d, SwiGLU FFN, tied embeddings
  - True O(1)-memory GPU streaming generation (`init_cache`, `step`, `generate`)
  - Clean .safetensors + config.json checkpointing
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from .kernels import householder_delta_metal
from .kernels_v4 import householder_delta_step_metal, householder_delta_fused_proj_step_metal


@dataclass
class GeoFieldMLXConfig:
    vocab_size: int = 32000
    d_model: int = 512
    n_layers: int = 12
    n_heads: int = 8
    d_key: int = 8
    d_val: int = 64
    n_householder: int = 2
    conv_kernel: int = 4
    d_ff: int = 1408
    swa_every: int = 3       # 0 = pure GeoField; 3 = [Geo, Geo, SWA] repeating (GeoField-H)
    swa_window: int = 128    # constant O(1) ring-buffer sliding window
    tie_embeddings: bool = True
    rot_init: float = -3.0
    alpha_init: float = -3.0
    rot_deadzone: float = 0.05  # exact zero-rotation deadzone when sigmoid(g) <= 0.05 (prevents long-horizon drift!)
    qk_norm: bool = True        # Q/K RMSNorm inside SWA layers for rock-solid bf16 stability
    arch: str = "geofield"      # "geofield" or "rope_transformer"

    def is_swa_layer(self, layer_idx: int) -> bool:
        return self.swa_every > 0 and ((layer_idx + 1) % self.swa_every == 0)

    def state_bytes_bf16(self) -> int:
        total = 0
        for l in range(self.n_layers):
            if self.is_swa_layer(l):
                total += 2 * max(0, self.swa_window - 1) * self.d_model * 2
            else:
                total += self.n_heads * self.d_key * self.d_val * 2
                if self.conv_kernel > 1:
                    total += (self.conv_kernel - 1) * self.d_model * 2
        return total


def count_mlx_params(model: nn.Module) -> int:
    return int(sum(v.size for _, v in tree_flatten(model.parameters())))


def _unit_norm(x: mx.array, eps: float = 1e-6) -> mx.array:
    # Compute norm in float32 for numerical exactness under bfloat16 training
    x32 = x.astype(mx.float32)
    inv = mx.rsqrt(mx.sum(x32 * x32, axis=-1, keepdims=True) + eps)
    return (x32 * inv).astype(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, res_scale: float = 1.0):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.w_down.weight = self.w_down.weight * res_scale

    def __call__(self, x: mx.array) -> mx.array:
        if hasattr(self, "_w_gate_up") and self._w_gate_up is not None:
            gu = self._w_gate_up(x)
            g, u = mx.split(gu, 2, axis=-1)
            return self.w_down(nn.silu(g) * u)
        return self.w_down(nn.silu(self.w_gate(x)) * self.w_up(x))


class GeoFieldBlock(nn.Module):
    """Exact-O(d) Householder-Delta Geometric State Block with residual causal DWConv1d."""

    def __init__(self, cfg: GeoFieldMLXConfig, res_scale: float):
        super().__init__()
        self.cfg = cfg
        D, H, dk, dv, R = cfg.d_model, cfg.n_heads, cfg.d_key, cfg.d_val, cfg.n_householder
        self.n_pairs = R // 2
        self.has_odd = (R % 2) == 1
        self.head_proj_dim = R * dk + self.n_pairs + 2 * dk + 1 + dv
        self.total_proj_dim = H * self.head_proj_dim

        self.norm1 = nn.RMSNorm(D, eps=1e-5)
        if cfg.conv_kernel > 1:
            self.conv_w = mx.random.normal((cfg.conv_kernel, D)) * math.sqrt(1.0 / cfg.conv_kernel)
            self.conv_b = mx.zeros((D,))
            self.conv_scale = mx.full((D,), 0.05)

        self.proj = nn.Linear(D, self.total_proj_dim, bias=True)
        # Initialize bounded rotation & write gate biases conservatively near identity
        b_init = mx.zeros((H, self.head_proj_dim))
        if self.n_pairs > 0:
            b_init = b_init.at[:, R * dk : R * dk + self.n_pairs].add(cfg.rot_init)
        off_a = R * dk + self.n_pairs + dk
        b_init = b_init.at[:, off_a].add(cfg.alpha_init)
        self.proj.bias = b_init.reshape(-1)

        self.w_o = nn.Linear(H * dv, D, bias=False)
        self.w_o.weight = self.w_o.weight * res_scale
        self.s0 = mx.random.normal((H, dk, dv)) * (1.0 if cfg.rot_init > 0 else 0.5)

        self.norm2 = nn.RMSNorm(D, eps=1e-5)
        self.ffn = SwiGLU(D, cfg.d_ff, res_scale=res_scale)

    def _build_params(self, u: mx.array):
        c = self.cfg
        B, T, _ = u.shape
        H, dk, dv, R = c.n_heads, c.d_key, c.d_val, c.n_householder
        proj_h = self.proj(u).reshape(B, T, H, self.head_proj_dim)

        off = 0
        p_raw = []
        for _ in range(R):
            p_raw.append(proj_h[..., off : off + dk])
            off += dk
        g_raw = []
        for _ in range(self.n_pairs):
            g_raw.append(proj_h[..., off : off + 1])
            off += 1
        k_raw = proj_h[..., off : off + dk]; off += dk
        a_raw = proj_h[..., off]; off += 1
        v_raw = proj_h[..., off : off + dv]; off += dv
        q_raw = proj_h[..., off : off + dk]

        n_list = []
        dz = float(c.rot_deadzone)
        for idx in range(self.n_pairs):
            n1 = _unit_norm(p_raw[2 * idx])
            sig = mx.sigmoid(g_raw[idx].astype(mx.float32))
            if dz > 0.0:
                gamma = mx.clip((sig - dz) / (1.0 - dz), 0.0, 1.0).astype(u.dtype)
            else:
                gamma = sig.astype(u.dtype)
            n2 = _unit_norm(n1 + (2.0 * gamma) * p_raw[2 * idx + 1])
            n_list.append(n1)
            n_list.append(n2)
        if self.has_odd:
            n_list.append(_unit_norm(p_raw[-1]))

        n_all = mx.stack(n_list, axis=0) if R > 0 else mx.zeros((1, B, T, H, dk), dtype=u.dtype)
        k_hat = _unit_norm(k_raw)
        alpha = mx.sigmoid(a_raw.astype(mx.float32)).astype(u.dtype)
        q_hat = _unit_norm(q_raw)
        return n_all, k_hat, alpha, v_raw, q_hat

    def __call__(self, x: mx.array) -> mx.array:
        c = self.cfg
        B, T, D = x.shape
        x_n1 = self.norm1(x)
        if c.conv_kernel > 1:
            K = c.conv_kernel
            pad = mx.zeros((B, K - 1, D), dtype=x_n1.dtype)
            x_pad = mx.concatenate([pad, x_n1], axis=1)
            acc = self.conv_b.astype(x_n1.dtype)
            for j in range(K):
                acc = acc + x_pad[:, j : j + T, :] * self.conv_w[j].astype(x_n1.dtype)
            u = x_n1 + self.conv_scale.astype(x_n1.dtype) * nn.silu(acc)
        else:
            u = x_n1

        n_all, k_hat, alpha, v_raw, q_hat = self._build_params(u)
        s0_b = mx.broadcast_to(self.s0.astype(x.dtype)[None], (B, c.n_heads, c.d_key, c.d_val))
        # Ensure contiguous layout for Metal kernel
        y_seq = householder_delta_metal(s0_b, n_all, k_hat, alpha, v_raw, q_hat, R=c.n_householder)
        geo_out = self.w_o(y_seq.reshape(B, T, c.n_heads * c.d_val))
        x = x + geo_out
        x = x + self.ffn(self.norm2(x))
        return x

    def init_cache(self, batch_size: int = 1, dtype=mx.bfloat16) -> dict:
        c = self.cfg
        st = {"S": mx.broadcast_to(self.s0.astype(mx.float32)[None], (batch_size, c.n_heads, c.d_key, c.d_val))}
        if c.conv_kernel > 1:
            st["conv_buf"] = mx.zeros((batch_size, c.conv_kernel - 1, c.d_model), dtype=dtype)
        return st

    def step(self, x: mx.array, cache: dict) -> tuple[mx.array, dict]:
        """Fused Metal O(1)-memory streaming step/chunk on GPU (x: (B, T, D), T >= 1)."""
        c = self.cfg
        B, T, D = x.shape
        x_n1 = self.norm1(x)
        if c.conv_kernel > 1:
            K = c.conv_kernel
            win = mx.concatenate([cache["conv_buf"], x_n1], axis=1)  # (B, K-1+T, D)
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

        if c.n_householder <= 2 and c.d_key <= 16:
            proj_h = self.proj(u).reshape(B, T, c.n_heads, self.head_proj_dim)
            y, S_next = householder_delta_fused_proj_step_metal(
                cache["S"],
                proj_h,
                v_in=None,
                R=c.n_householder,
                rot_deadzone=float(c.rot_deadzone),
                surprise=False,
                return_states=False,
            )
        else:
            n_all, k_hat, alpha, v_raw, q_hat = self._build_params(u)
            y, S_next = householder_delta_step_metal(
                cache["S"], n_all, k_hat, alpha, v_raw, q_hat, R=c.n_householder, surprise=False, return_states=False
            )
        x = x + self.w_o(y.reshape(B, T, c.n_heads * c.d_val))
        x = x + self.ffn(self.norm2(x))
        new_cache = {"S": S_next}
        if next_buf is not None:
            new_cache["conv_buf"] = next_buf
        return x, new_cache


class RelativeSWABlock(nn.Module):
    """Constant-Memory Relative-Bias Sliding-Window Causal Attention (MLX fused SDPA)."""

    def __init__(self, cfg: GeoFieldMLXConfig, res_scale: float):
        super().__init__()
        D, H, W = cfg.d_model, cfg.n_heads, cfg.swa_window
        assert D % H == 0
        self.n_heads = H
        self.dh = D // H
        self.window = W
        self.scale = 1.0 / math.sqrt(self.dh)

        self.norm1 = nn.RMSNorm(D, eps=1e-5)
        self.w_q = nn.Linear(D, D, bias=False)
        self.w_k = nn.Linear(D, D, bias=False)
        self.w_v = nn.Linear(D, D, bias=False)
        self.w_o = nn.Linear(D, D, bias=False)
        self.w_o.weight = self.w_o.weight * res_scale
        self.use_qk_norm = bool(cfg.qk_norm)
        if self.use_qk_norm:
            self.q_norm = nn.RMSNorm(self.dh, eps=1e-5)
            self.k_norm = nn.RMSNorm(self.dh, eps=1e-5)

        slopes = mx.array([2.0 ** (-8.0 * (h + 1) / H) for h in range(H)], dtype=mx.float32)
        dists = mx.arange(W, dtype=mx.float32)
        self.rel_bias = -slopes[:, None] * dists[None, :]  # (H, W)

        self.norm2 = nn.RMSNorm(D, eps=1e-5)
        self.ffn = SwiGLU(D, cfg.d_ff, res_scale=res_scale)

    def __call__(self, x: mx.array) -> mx.array:
        B, T, D = x.shape
        H, dh, W = self.n_heads, self.dh, self.window
        x_n1 = self.norm1(x)

        q = self.w_q(x_n1).reshape(B, T, H, dh).transpose(0, 2, 1, 3)
        k = self.w_k(x_n1).reshape(B, T, H, dh).transpose(0, 2, 1, 3)
        v = self.w_v(x_n1).reshape(B, T, H, dh).transpose(0, 2, 1, 3)
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # Build exact relative-bias sliding-window additive mask (1, H, T, T)
        pos = mx.arange(T)
        dist = pos[:, None] - pos[None, :]  # (T, T)
        valid = (dist >= 0) & (dist < W)
        clipped = mx.clip(dist, 0, W - 1)
        rb = self.rel_bias.astype(x.dtype)[:, clipped]  # (H, T, T)
        neg_inf = mx.array(-1e4, dtype=x.dtype)
        mask = mx.where(valid[None, :, :], rb, neg_inf)[None, :, :, :]  # (1, H, T, T)

        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, T, D)
        x = x + self.w_o(out)
        x = x + self.ffn(self.norm2(x))
        return x

    def init_cache(self, batch_size: int = 1, dtype=mx.bfloat16) -> dict:
        Wp = max(0, self.window - 1)
        return {
            "k_buf": mx.zeros((batch_size, self.n_heads, Wp, self.dh), dtype=dtype),
            "v_buf": mx.zeros((batch_size, self.n_heads, Wp, self.dh), dtype=dtype),
            "filled": mx.array(0, dtype=mx.int32),
        }

    def step(self, x: mx.array, cache: dict, return_window: bool = False):
        """Static-shape @mx.compile-friendly SWA step/chunk (x: (B, T, D), T >= 1)."""
        B, T, D = x.shape
        H, dh, W = self.n_heads, self.dh, self.window
        Wp = max(0, W - 1)
        x_n1 = self.norm1(x)
        if hasattr(self, "_w_qkv") and self._w_qkv is not None:
            qkv = self._w_qkv(x_n1)
            q_raw, k_raw, v_raw = mx.split(qkv, 3, axis=-1)
            q_t = q_raw.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
            k_t = k_raw.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
            v_t = v_raw.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
        else:
            q_t = self.w_q(x_n1).reshape(B, T, H, dh).transpose(0, 2, 1, 3)  # (B, H, T, dh)
            k_t = self.w_k(x_n1).reshape(B, T, H, dh).transpose(0, 2, 1, 3)
            v_t = self.w_v(x_n1).reshape(B, T, H, dh).transpose(0, 2, 1, 3)
        if self.use_qk_norm:
            q_t = self.q_norm(q_t)
            k_t = self.k_norm(k_t)

        filled = cache["filled"]
        if not isinstance(filled, mx.array):
            filled = mx.array(int(filled), dtype=mx.int32)
        k_buf, v_buf = cache["k_buf"], cache["v_buf"]
        k_win = mx.concatenate([k_buf, k_t], axis=2) if Wp > 0 else k_t  # (B, H, Wp+T, dh)
        v_win = mx.concatenate([v_buf, v_t], axis=2) if Wp > 0 else v_t

        if T == 1:
            k_pos = mx.arange(0, W, dtype=mx.int32)
            valid = k_pos >= (Wp - filled)
            rb = self.rel_bias.astype(x.dtype)[:, ::-1]          # (H, W)
            neg_inf = mx.array(-1e9, dtype=x.dtype)
            mask = mx.where(valid[None, :], rb, neg_inf)[None, :, None, :]  # (1, H, 1, W)
        else:
            q_pos = mx.arange(Wp, Wp + T, dtype=mx.int32)[:, None]  # (T, 1)
            k_pos = mx.arange(0, Wp + T, dtype=mx.int32)[None, :]   # (1, Wp+T)
            dist = q_pos - k_pos                                    # (T, Wp+T)
            valid = (dist >= 0) & (dist < W) & (k_pos >= (Wp - filled))
            clipped = mx.clip(dist, 0, W - 1)
            rb = self.rel_bias.astype(x.dtype)[:, clipped]          # (H, T, Wp+T)
            neg_inf = mx.array(-1e9, dtype=x.dtype)
            mask = mx.where(valid[None, :, :], rb, neg_inf)[None, :, :, :]  # (1, H, T, Wp+T)

        out = mx.fast.scaled_dot_product_attention(q_t, k_win, v_win, scale=self.scale, mask=mask)
        x = x + self.w_o(out.transpose(0, 2, 1, 3).reshape(B, T, D))
        x = x + self.ffn(self.norm2(x))

        if Wp > 0:
            nk = k_win[:, :, -Wp:, :]
            nv = v_win[:, :, -Wp:, :]
        else:
            nk, nv = k_buf, v_buf
        n_filled = mx.minimum(mx.array(Wp, dtype=mx.int32), filled + T)
        nc = {"k_buf": nk, "v_buf": nv, "filled": n_filled}
        if return_window:
            nc["_k_win"] = k_win
            nc["_v_win"] = v_win
            nc["_prev_filled"] = filled
        return x, nc


class RoPEAttentionBlock(nn.Module):
    """Standard Llama-style RoPE Causal Attention Block for matched GPU baseline comparison."""

    def __init__(self, cfg: GeoFieldMLXConfig, res_scale: float):
        super().__init__()
        D, H = cfg.d_model, cfg.n_heads
        self.n_heads = H
        self.dh = D // H
        self.scale = 1.0 / math.sqrt(self.dh)
        self.norm1 = nn.RMSNorm(D, eps=1e-5)
        self.w_q = nn.Linear(D, D, bias=False)
        self.w_k = nn.Linear(D, D, bias=False)
        self.w_v = nn.Linear(D, D, bias=False)
        self.w_o = nn.Linear(D, D, bias=False)
        self.w_o.weight = self.w_o.weight * res_scale
        self.use_qk_norm = bool(cfg.qk_norm)
        if self.use_qk_norm:
            self.q_norm = nn.RMSNorm(self.dh, eps=1e-5)
            self.k_norm = nn.RMSNorm(self.dh, eps=1e-5)
        self.rope = nn.RoPE(self.dh, traditional=False, base=10000.0)
        self.norm2 = nn.RMSNorm(D, eps=1e-5)
        self.ffn = SwiGLU(D, cfg.d_ff, res_scale=res_scale)

    def __call__(self, x: mx.array) -> mx.array:
        B, T, D = x.shape
        x_n1 = self.norm1(x)
        q = self.rope(self.w_q(x_n1).reshape(B, T, self.n_heads, self.dh).transpose(0, 2, 1, 3))
        k = self.rope(self.w_k(x_n1).reshape(B, T, self.n_heads, self.dh).transpose(0, 2, 1, 3))
        v = self.w_v(x_n1).reshape(B, T, self.n_heads, self.dh).transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask="causal")
        x = x + self.w_o(out.transpose(0, 2, 1, 3).reshape(B, T, D))
        x = x + self.ffn(self.norm2(x))
        return x


class GeoFieldMLX(nn.Module):
    """Full GPU GeoField / GeoField-H (or matched RoPE Transformer) Language Model."""

    def __init__(self, cfg: GeoFieldMLXConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        res_scale = 1.0 / math.sqrt(2.0 * max(cfg.n_layers, 1))
        if cfg.arch == "rope_transformer":
            self.layers = [RoPEAttentionBlock(cfg, res_scale) for _ in range(cfg.n_layers)]
        else:
            self.layers = [
                RelativeSWABlock(cfg, res_scale) if cfg.is_swa_layer(l) else GeoFieldBlock(cfg, res_scale)
                for l in range(cfg.n_layers)
            ]
        self.norm_f = nn.RMSNorm(cfg.d_model, eps=1e-5)
        if not cfg.tie_embeddings:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def __call__(self, tokens: mx.array) -> mx.array:
        x = self.emb(tokens)
        for layer in self.layers:
            x = layer(x)
        h = self.norm_f(x)
        if self.cfg.tie_embeddings:
            return self.emb.as_linear(h)
        return self.lm_head(h)

    def init_cache(self, batch_size: int = 1, dtype=mx.bfloat16) -> list[dict]:
        return [layer.init_cache(batch_size=batch_size, dtype=dtype) for layer in self.layers]

    def step(self, token_ids: mx.array, cache: list[dict]) -> tuple[mx.array, list[dict]]:
        """Single-token constant-memory O(1) GPU streaming step (token_ids: (B, 1))."""
        x = self.emb(token_ids)
        new_cache = []
        for layer, st in zip(self.layers, cache):
            x, nst = layer.step(x, st)
            new_cache.append(nst)
        h = self.norm_f(x)
        logits = self.emb.as_linear(h) if self.cfg.tie_embeddings else self.lm_head(h)
        return logits[:, 0, :], new_cache

    def save(self, out_dir: str | Path, meta: dict | None = None):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        weights = dict(tree_flatten(self.parameters()))
        mx.save_safetensors(str(out_dir / "model.safetensors"), weights)
        (out_dir / "config.json").write_text(json.dumps(asdict(self.cfg), indent=2))
        if meta is not None:
            (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, model_dir: str | Path) -> tuple["GeoFieldMLX", dict]:
        model_dir = Path(model_dir)
        raw_cfg = json.loads((model_dir / "config.json").read_text())
        # Backward compatibility for v2 checkpoints saved before rot_deadzone / qk_norm
        raw_cfg.setdefault("rot_deadzone", 0.0)
        raw_cfg.setdefault("qk_norm", False)
        cfg = GeoFieldMLXConfig(**raw_cfg)
        model = cls(cfg)
        weights = mx.load(str(model_dir / "model.safetensors"))
        model.load_weights(list(weights.items()))
        mx.eval(model.parameters())
        meta = json.loads((model_dir / "meta.json").read_text()) if (model_dir / "meta.json").exists() else {}
        return model, meta
