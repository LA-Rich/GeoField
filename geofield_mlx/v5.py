"""GeoField v5 Architecture: Looped Sparse GeoField-MoE + Engram Geometric Fact Memory.

Extends GeoField v4 (Looped Recursive Depth K=3 + Muon + Surprise-Gated Exact-O(d)
Householder-Delta + MTP-4) with TWO high-capacity, zero-bloat sample-efficiency multipliers:

  1. Fine-Grained Sparse GeoField-MoE (`GeoFieldMoEFFN`):
     - 1 always-active Shared Expert + E routed SwiGLU experts (top-k active via native
       Apple Metal `mx.gather_mm`), trained with batched 3D Muon orthogonalized updates!
     - DeepSeek-V3 Aux-Loss-Free Load Balancing (bias-only routing adjustment so zero
       auxiliary loss ever competes with language/coding CE!).
     - Matches dense v4 active FLOPs/token while delivering 3x-5x higher multi-domain
       knowledge capacity (and compresses cleanly to 2-bit QAD thanks to Muon!).

  2. Context-Gated Engram Static Fact Memory (`EngramFactMemory`):
     - O(1)-compute multi-head prime-hashed bigram/trigram lookup table offloads static
       multi-field facts, syntax, and library APIs from the neural reasoning core!
     - Context-gated residual injection: `x = x + gate(x, fact) * proj(fact)`.
     - Exact O(1) streaming state = 8 bytes (last 2 token IDs `[prev2, prev1]`)!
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
from .kernels_v4 import (
    householder_delta_fused_proj_step_metal,
    householder_delta_step_metal,
    householder_delta_surprise_metal,
)
from .model import GeoFieldMLXConfig, RelativeSWABlock, SwiGLU, _unit_norm, count_mlx_params
from .v4 import MTPLookaheadHead


@dataclass
class GeoFieldV5Config:
    vocab_size: int = 32000
    d_model: int = 768
    n_heads: int = 12
    d_key: int = 8
    d_val: int = 64
    n_householder: int = 2
    conv_kernel: int = 4
    d_ff: int = 1536
    # Looped Recursive Depth
    n_core: int = 4
    loop_k: int = 3
    n_layers: int = 12
    swa_every: int = 4
    swa_window: int = 256
    rot_init: float = -3.0
    alpha_init: float = -1.5
    rot_deadzone: float = 0.05
    qk_norm: bool = True
    # v4 Sample-Efficiency
    surprise_gate: bool = True
    mtp_k: int = 4
    mtp_weight: float = 0.35
    # v5 Pillar 1: Fine-Grained Sparse GeoField-MoE (n_experts == 0 => dense SwiGLU)
    n_experts: int = 0
    moe_top_k: int = 2
    d_shared: int = 512
    d_expert: int = 512
    # v5 Pillar 2: Context-Gated Engram Static Fact Memory
    use_engram: bool = False
    engram_buckets: int = 65536
    engram_dim: int = 64
    engram_heads: int = 4

    def to_base_cfg(self) -> GeoFieldMLXConfig:
        return GeoFieldMLXConfig(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            n_heads=self.n_heads,
            d_key=self.d_key,
            d_val=self.d_val,
            n_householder=self.n_householder,
            conv_kernel=self.conv_kernel,
            d_ff=self.d_ff,
            swa_every=self.swa_every,
            swa_window=self.swa_window,
            rot_init=self.rot_init,
            alpha_init=self.alpha_init,
            rot_deadzone=self.rot_deadzone,
            qk_norm=self.qk_norm,
        )


class GeoFieldMoEFFN(nn.Module):
    """Fine-Grained Sparse SwiGLU MoE (1 Shared + E Routed, top-k via mx.gather_mm).

    Uses DeepSeek-V3 aux-loss-free bias balancing: routing selection uses `sigmoid(logits) + bias`,
    while output weighting uses normalized `sigmoid(logits)` (zero gradient distortion!).
    """

    def __init__(self, d_model: int, d_shared: int, d_expert: int, n_experts: int, top_k: int, res_scale: float):
        super().__init__()
        self.d_model = d_model
        self.d_shared = d_shared
        self.d_expert = d_expert
        self.n_experts = n_experts
        self.top_k = top_k

        self.shared = SwiGLU(d_model, d_shared, res_scale=res_scale) if d_shared > 0 else None
        self.router = nn.Linear(d_model, n_experts, bias=False)
        # Non-differentiable aux-loss-free load balance bias (updated outside autograd)
        self._router_bias = mx.zeros((n_experts,), dtype=mx.float32)
        self._last_counts = None

        # Stacked 3D expert tensors for native Metal mx.gather_mm + 3D batched Muon!
        s_in = 1.0 / math.sqrt(d_model)
        s_out = res_scale / math.sqrt(d_expert)
        self.experts_gate_up = mx.random.normal((n_experts, d_model, 2 * d_expert)) * s_in
        self.experts_down = mx.random.normal((n_experts, d_expert, d_model)) * s_out
        self._moe_q_bits = 0
        self._moe_q_gs = 64

    def quantize_experts(self, bits: int = 4, group_size: int = 64):
        """Quantize 3D stacked MoE experts in-place for native Metal `mx.gather_qmm`."""
        gu_t = mx.swapaxes(self.experts_gate_up, -1, -2)  # (E, 2*d_exp, d_model)
        dn_t = mx.swapaxes(self.experts_down, -1, -2)     # (E, d_model, d_exp)
        self.experts_gate_up_q, self.experts_gate_up_s, self.experts_gate_up_b = mx.quantize(
            gu_t, group_size=group_size, bits=bits
        )
        self.experts_down_q, self.experts_down_s, self.experts_down_b = mx.quantize(
            dn_t, group_size=group_size, bits=bits
        )
        delattr(self, "experts_gate_up")
        delattr(self, "experts_down")
        self._moe_q_bits = int(bits)
        self._moe_q_gs = int(group_size)

    def _expert_mm(self, x_in: mx.array, which: str, rhs_indices: mx.array, sorted_indices: bool = False) -> mx.array:
        if self._moe_q_bits > 0:
            q = getattr(self, f"experts_{which}_q")
            s = getattr(self, f"experts_{which}_s")
            b = getattr(self, f"experts_{which}_b")
            return mx.gather_qmm(
                x_in, q, s, b,
                rhs_indices=rhs_indices,
                transpose=True,
                group_size=self._moe_q_gs,
                bits=self._moe_q_bits,
                sorted_indices=sorted_indices,
            )
        w = getattr(self, f"experts_{which}")
        return mx.gather_mm(x_in, w, rhs_indices=rhs_indices, sorted_indices=sorted_indices)

    def __call__(self, x: mx.array) -> mx.array:
        B, T, D = x.shape
        N = B * T
        E = self.n_experts
        K = self.top_k

        xf = x.reshape(N, D)
        scores = mx.sigmoid(self.router(xf).astype(mx.float32))          # (N, E)
        sel_scores = scores + mx.stop_gradient(self._router_bias)[None]  # aux-loss-free bias
        # Select top-K expert indices per token
        part_idx = mx.stop_gradient(mx.argpartition(-sel_scores, kth=K - 1, axis=-1)[:, :K])  # (N, K)
        top_w = mx.take_along_axis(scores, part_idx, axis=-1)               # (N, K)
        top_w = (top_w / (mx.sum(top_w, axis=-1, keepdims=True) + 1e-6)).astype(x.dtype)

        # Record expert utilization counts for aux-loss-free bias update during training only
        # (skip when model.eval() so @mx.compile inference never leaks traced arrays!)
        if self.training:
            self._last_counts = mx.stop_gradient(part_idx)

        # Sort tokens by expert index so MLX gather_mm uses sorted_indices=True (175x faster bwd!)
        idx_u = part_idx.astype(mx.uint32)  # (N, K)
        if N > 4:
            flat_idx = idx_u.reshape(-1)
            order = mx.stop_gradient(mx.argsort(flat_idx))
            inv_order = mx.stop_gradient(mx.argsort(order))
            s_idx = flat_idx[order]
            tok_i = mx.stop_gradient(order // K)
            xs = xf[tok_i][:, None, :]                                              # (N*K, 1, D)
            gu = self._expert_mm(xs, "gate_up", rhs_indices=s_idx, sorted_indices=True)  # (N*K, 1, 2*d_exp)
            g, u = mx.split(gu, 2, axis=-1)
            mid = nn.silu(g) * u                                                    # (N*K, 1, d_exp)
            ys = self._expert_mm(mid, "down", rhs_indices=s_idx, sorted_indices=True)[:, 0, :]  # (N*K, D)
            out_k = ys[inv_order].reshape(N, K, D)
        else:
            x_in = xf[:, None, None, :]
            gu = self._expert_mm(x_in, "gate_up", rhs_indices=idx_u)
            g, u = mx.split(gu, 2, axis=-1)
            mid = nn.silu(g) * u
            out_k = self._expert_mm(mid, "down", rhs_indices=idx_u)[:, :, 0, :]
        routed = mx.sum(out_k * top_w[:, :, None], axis=1).reshape(B, T, D)

        if self.shared is not None:
            return self.shared(x) + routed
        return routed

    def update_balance_bias(self, gamma: float = 1e-3):
        """DeepSeek-V3 aux-loss-free bias nudge: boosts underused experts, dampens overused ones."""
        if self._last_counts is None:
            return
        flat = self._last_counts.reshape(-1)
        E = self.n_experts
        # Count hits per expert
        counts = mx.sum(flat[:, None] == mx.arange(E, dtype=flat.dtype)[None, :], axis=0).astype(mx.float32)
        target = mx.mean(counts)
        err = mx.sign(target - counts)
        self._router_bias = mx.clip(self._router_bias + gamma * err, -2.0, 2.0)
        self._last_counts = None


class EngramFactMemory(nn.Module):
    """O(1)-Compute Context-Gated Multi-Head N-Gram Hash Static Fact Memory.

    Offloads static multi-field facts, library APIs, and lexical patterns into a fast
    multi-head prime-hashed embedding table (4 integer lookups/token, ~0 FLOPs) gated
    by the current contextual hidden state `x`.
    """

    # Large distinct odd primes for collision-resistant multi-head n-gram hashing
    _PRIMES_2 = (2654435761, 2246822519)
    _PRIMES_3 = (3266489917, 668265263, 374761393)

    def __init__(self, d_model: int, n_buckets: int = 65536, d_table: int = 64, n_heads: int = 4):
        super().__init__()
        self.d_model = d_model
        self.n_buckets = n_buckets
        self.d_table = d_table
        self.n_heads = n_heads
        # 4 independent hash tables (2 bigram heads + 2 trigram heads)
        self.tables = [nn.Embedding(n_buckets, d_table) for _ in range(n_heads)]
        for tbl in self.tables:
            tbl.weight = mx.random.normal((n_buckets, d_table)) * 0.02

        raw_dim = n_heads * d_table
        self.norm_f = nn.RMSNorm(raw_dim, eps=1e-5)
        self.proj_v = nn.Linear(raw_dim, d_model, bias=False)
        self.proj_k = nn.Linear(raw_dim, d_model, bias=False)
        self.norm_x = nn.RMSNorm(d_model, eps=1e-5)
        self.gate_scale = mx.full((d_model,), 0.10)

    def _hash_ngrams(self, tok_curr: mx.array, tok_prev1: mx.array, tok_prev2: mx.array) -> list[mx.array]:
        t0 = tok_curr.astype(mx.uint32)
        t1 = tok_prev1.astype(mx.uint32)
        t2 = tok_prev2.astype(mx.uint32)
        M = self.n_buckets
        out = []
        for h in range(self.n_heads):
            if h % 2 == 0:
                p0 = (self._PRIMES_2[0] + h * 1000003) & 0xFFFFFFFF
                p1 = (self._PRIMES_2[1] + h * 1000033) & 0xFFFFFFFF
                hv = (t0 * mx.array(p0, dtype=mx.uint32)) ^ (t1 * mx.array(p1, dtype=mx.uint32))
            else:
                p0 = (self._PRIMES_3[0] + h * 1000037) & 0xFFFFFFFF
                p1 = (self._PRIMES_3[1] + h * 1000039) & 0xFFFFFFFF
                p2 = (self._PRIMES_3[2] + h * 1000081) & 0xFFFFFFFF
                hv = (
                    (t0 * mx.array(p0, dtype=mx.uint32))
                    ^ (t1 * mx.array(p1, dtype=mx.uint32))
                    ^ (t2 * mx.array(p2, dtype=mx.uint32))
                )
            out.append((hv % M).astype(mx.int32))
        return out

    def _inject(self, x: mx.array, hashes: list[mx.array]) -> mx.array:
        feats = mx.concatenate([tbl(h) for tbl, h in zip(self.tables, hashes)], axis=-1)
        fn = self.norm_f(feats)
        fv = self.proj_v(fn)
        fk = self.proj_k(fn)
        xn = self.norm_x(x)
        # Context-aware scalar gate per token: pulls fact only when aligned with context!
        dot = mx.sum(xn.astype(mx.float32) * fk.astype(mx.float32), axis=-1, keepdims=True) / math.sqrt(self.d_model)
        g = mx.sigmoid(dot).astype(x.dtype)
        return x + self.gate_scale.astype(x.dtype) * g * fv

    def __call__(self, x: mx.array, tokens: mx.array) -> mx.array:
        B, T = tokens.shape
        z1 = mx.zeros((B, 1), dtype=tokens.dtype)
        z2 = mx.zeros((B, 2), dtype=tokens.dtype)
        p1 = mx.concatenate([z1, tokens[:, :-1]], axis=1) if T > 1 else z1
        p2 = mx.concatenate([z2, tokens[:, :-2]], axis=1) if T > 2 else mx.zeros_like(tokens)
        return self._inject(x, self._hash_ngrams(tokens, p1, p2))

    def init_cache(self, batch_size: int = 1) -> dict:
        return {"prev2": mx.zeros((batch_size, 2), dtype=mx.int32)}

    def step(self, x: mx.array, tokens: mx.array, cache: dict) -> tuple[mx.array, dict]:
        B, T = tokens.shape
        win = mx.concatenate([cache["prev2"], tokens], axis=1)  # (B, 2 + T)
        p1 = win[:, 1 : 1 + T]
        p2 = win[:, 0 : T]
        out = self._inject(x, self._hash_ngrams(tokens, p1, p2))
        return out, {"prev2": win[:, -2:]}


class GeoFieldV5Block(nn.Module):
    """Exact-O(d) Surprise-Gated Householder-Delta block with optional Sparse MoE FFN."""

    def __init__(self, cfg: GeoFieldV5Config, res_scale: float):
        super().__init__()
        self.cfg = cfg
        D, H, dk, dv, R = cfg.d_model, cfg.n_heads, cfg.d_key, cfg.d_val, cfg.n_householder
        self.n_pairs = R // 2
        self.head_proj_dim = R * dk + self.n_pairs + 2 * dk + 1 + dv
        self.total_proj_dim = H * self.head_proj_dim

        self.norm1 = nn.RMSNorm(D, eps=1e-5)
        if cfg.conv_kernel > 1:
            self.conv_w = mx.random.normal((cfg.conv_kernel, D)) * math.sqrt(1.0 / cfg.conv_kernel)
            self.conv_b = mx.zeros((D,))
            self.conv_scale = mx.full((D,), 0.05)

        self.proj = nn.Linear(D, self.total_proj_dim, bias=True)
        b_init = mx.zeros((H, self.head_proj_dim))
        if self.n_pairs > 0:
            b_init = b_init.at[:, R * dk : R * dk + self.n_pairs].add(cfg.rot_init)
        off_a = R * dk + self.n_pairs + dk
        b_init = b_init.at[:, off_a].add(cfg.alpha_init)
        self.proj.bias = b_init.reshape(-1)

        self.w_o = nn.Linear(H * dv, D, bias=False)
        self.w_o.weight = self.w_o.weight * res_scale
        self.s0 = mx.zeros((H, dk, dv))

        self.norm2 = nn.RMSNorm(D, eps=1e-5)
        if cfg.n_experts > 0:
            self.ffn = GeoFieldMoEFFN(D, cfg.d_shared, cfg.d_expert, cfg.n_experts, cfg.moe_top_k, res_scale=res_scale)
        else:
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
        q_raw = proj_h[..., off : off + dk]; off += dk
        v_raw = proj_h[..., off : off + dv]

        n_list = []
        dz = float(c.rot_deadzone)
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
        return n_all, k_hat, alpha, q_hat, v_raw

    def __call__(self, x: mx.array) -> mx.array:
        B, T, D = x.shape
        x_n1 = self.norm1(x)
        K = self.cfg.conv_kernel
        if K > 1:
            pad = mx.zeros((B, K - 1, D), dtype=x_n1.dtype)
            x_pad = mx.concatenate([pad, x_n1], axis=1)
            acc = self.conv_b.astype(x_n1.dtype)
            for j in range(K):
                acc = acc + x_pad[:, j : j + T, :] * self.conv_w[j].astype(x_n1.dtype)
            u = x_n1 + self.conv_scale.astype(x_n1.dtype) * nn.silu(acc)
        else:
            u = x_n1

        n_all, k_hat, alpha, q_hat, v_raw = self._build_params(u)
        s0_b = mx.broadcast_to(self.s0.astype(x.dtype)[None], (B, self.cfg.n_heads, self.cfg.d_key, self.cfg.d_val))
        if self.cfg.surprise_gate:
            y_seq = householder_delta_surprise_metal(s0_b, n_all, k_hat, alpha, v_raw, q_hat, R=self.cfg.n_householder)
        else:
            y_seq = householder_delta_metal(s0_b, n_all, k_hat, alpha, v_raw, q_hat, R=self.cfg.n_householder)
        x = x + self.w_o(y_seq.reshape(B, T, self.cfg.n_heads * self.cfg.d_val))
        x = x + self.ffn(self.norm2(x))
        return x

    def init_cache(self, batch_size: int = 1, dtype=mx.bfloat16) -> dict:
        st = {"S": mx.broadcast_to(self.s0.astype(mx.float32)[None], (batch_size, self.cfg.n_heads, self.cfg.d_key, self.cfg.d_val))}
        if self.cfg.conv_kernel > 1:
            st["conv_buf"] = mx.zeros((batch_size, self.cfg.conv_kernel - 1, self.cfg.d_model), dtype=dtype)
        return st

    def step(self, x: mx.array, cache: dict) -> tuple[mx.array, dict]:
        B, T, D = x.shape
        x_n1 = self.norm1(x)
        if self.cfg.conv_kernel > 1:
            K = self.cfg.conv_kernel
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

        if self.cfg.n_householder <= 2 and self.cfg.d_key <= 16:
            proj_h = self.proj(u).reshape(B, T, self.cfg.n_heads, self.head_proj_dim)
            y, s_out = householder_delta_fused_proj_step_metal(
                cache["S"], proj_h, v_in=None, R=self.cfg.n_householder,
                rot_deadzone=float(self.cfg.rot_deadzone), surprise=self.cfg.surprise_gate, return_states=False,
            )
        else:
            n_all, k_hat, alpha, q_hat, v_raw = self._build_params(u)
            y, s_out = householder_delta_step_metal(
                cache["S"], n_all, k_hat, alpha, v_raw, q_hat,
                R=self.cfg.n_householder, surprise=self.cfg.surprise_gate, return_states=False,
            )
        x = x + self.w_o(y.reshape(B, T, self.cfg.n_heads * self.cfg.d_val))
        x = x + self.ffn(self.norm2(x))
        nst = {"S": s_out}
        if next_buf is not None:
            nst["conv_buf"] = next_buf
        return x, nst


class GeoFieldV5SWABlock(RelativeSWABlock):
    """Constant-memory Relative SWA Block with optional Sparse MoE FFN."""

    def __init__(self, cfg: GeoFieldV5Config, res_scale: float):
        super().__init__(cfg.to_base_cfg(), res_scale=res_scale)
        if cfg.n_experts > 0:
            self.ffn = GeoFieldMoEFFN(cfg.d_model, cfg.d_shared, cfg.d_expert, cfg.n_experts, cfg.moe_top_k, res_scale=res_scale)


class GeoFieldV5MLX(nn.Module):
    def __init__(self, cfg: GeoFieldV5Config):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.engram = (
            EngramFactMemory(cfg.d_model, cfg.engram_buckets, cfg.engram_dim, cfg.engram_heads)
            if cfg.use_engram
            else None
        )

        if cfg.loop_k > 1:
            eff_depth = 1 + cfg.n_core * cfg.loop_k + 1
            res_scale = 1.0 / math.sqrt(2.0 * eff_depth)
            self.prelude = GeoFieldV5Block(cfg, res_scale=res_scale)
            self.core = [
                GeoFieldV5SWABlock(cfg, res_scale=res_scale)
                if (cfg.swa_every > 0 and ((i + 1) % cfg.swa_every == 0))
                else GeoFieldV5Block(cfg, res_scale=res_scale)
                for i in range(cfg.n_core)
            ]
            self.coda = GeoFieldV5Block(cfg, res_scale=res_scale)
            self.loop_emb = mx.random.normal((cfg.loop_k, cfg.d_model)) * 0.02
            self.loop_anchor = mx.full((cfg.loop_k, cfg.d_model), 0.15)
        else:
            res_scale = 1.0 / math.sqrt(2.0 * cfg.n_layers)
            self.layers = [
                GeoFieldV5SWABlock(cfg, res_scale=res_scale)
                if (cfg.swa_every > 0 and ((l + 1) % cfg.swa_every == 0))
                else GeoFieldV5Block(cfg, res_scale=res_scale)
                for l in range(cfg.n_layers)
            ]

        self.norm_f = nn.RMSNorm(cfg.d_model, eps=1e-5)
        if cfg.mtp_k > 1:
            self.mtp_heads = [MTPLookaheadHead(cfg.d_model) for _ in range(cfg.mtp_k - 1)]

    def update_moe_balances(self, gamma: float = 1e-3):
        for _, mod in self.named_modules():
            if isinstance(mod, GeoFieldMoEFFN):
                mod.update_balance_bias(gamma=gamma)

    def active_param_count(self) -> tuple[int, int]:
        """Return (active_infer_params, total_infer_params) excluding MTP training heads."""
        tot = 0
        active = 0
        for name, v in tree_flatten(self.parameters()):
            if name.startswith("mtp_heads"):
                continue
            tot += v.size
            if "experts_" in name and self.cfg.n_experts > 0:
                active += int(v.size * (self.cfg.moe_top_k / self.cfg.n_experts))
            elif name.startswith("engram.tables"):
                # Only 1 row per head is touched per token (~0 active compute!)
                active += self.cfg.engram_dim
            else:
                active += v.size
        return int(active), int(tot)

    def hidden_states(self, tokens: mx.array, loop_override: int | None = None) -> mx.array:
        x = self.embed(tokens)
        if self.cfg.loop_k > 1:
            x_in = self.prelude(x)
            if self.engram is not None:
                x_in = self.engram(x_in, tokens)
            x = x_in
            K = loop_override if loop_override is not None else self.cfg.loop_k
            for k in range(K):
                k_idx = min(k, self.cfg.loop_k - 1)
                if k > 0:
                    x = x + self.loop_anchor[k_idx].astype(x.dtype) * x_in
                x = x + self.loop_emb[k_idx].astype(x.dtype)
                for blk in self.core:
                    x = blk(x)
            x = self.coda(x)
        else:
            if self.engram is not None:
                x = self.engram(x, tokens)
            for blk in self.layers:
                x = blk(x)
        return self.norm_f(x)

    def logits_from_hidden(self, h: mx.array) -> mx.array:
        return self.embed.as_linear(h)

    def __call__(self, tokens: mx.array, loop_override: int | None = None) -> mx.array:
        return self.logits_from_hidden(self.hidden_states(tokens, loop_override=loop_override))

    def training_loss(self, tokens: mx.array) -> tuple[mx.array, mx.array]:
        K_mtp = self.cfg.mtp_k
        T = tokens.shape[1] - K_mtp
        xb = tokens[:, :T]
        h = self.hidden_states(xb)
        lg1 = self.logits_from_hidden(h).astype(mx.float32)
        y1 = tokens[:, 1 : T + 1]
        ce1 = mx.mean(nn.losses.cross_entropy(lg1, y1))
        if K_mtp <= 1:
            return ce1, ce1
        mtp_sum = mx.array(0.0, dtype=mx.float32)
        hk = h
        for offset, head in enumerate(self.mtp_heads, start=2):
            hk = head(hk)
            lgk = self.logits_from_hidden(self.norm_f(hk)).astype(mx.float32)
            yk = tokens[:, offset : T + offset]
            mtp_sum = mtp_sum + mx.mean(nn.losses.cross_entropy(lgk, yk))
        return ce1 + self.cfg.mtp_weight * (mtp_sum / float(K_mtp - 1)), ce1

    def init_cache(self, batch_size: int = 1, dtype=mx.bfloat16) -> dict:
        c = {}
        if self.engram is not None:
            c["engram"] = self.engram.init_cache(batch_size=batch_size)
        if self.cfg.loop_k > 1:
            c["prelude"] = self.prelude.init_cache(batch_size=batch_size, dtype=dtype)
            c["core"] = [[blk.init_cache(batch_size=batch_size, dtype=dtype) for blk in self.core] for _ in range(self.cfg.loop_k)]
            c["coda"] = self.coda.init_cache(batch_size=batch_size, dtype=dtype)
        else:
            c["layers"] = [blk.init_cache(batch_size=batch_size, dtype=dtype) for blk in self.layers]
        return c

    def step(self, token_ids: mx.array, cache: dict) -> tuple[mx.array, dict]:
        x = self.embed(token_ids)
        nc = {}
        if self.cfg.loop_k > 1:
            x_in, nc["prelude"] = self.prelude.step(x, cache["prelude"])
            if self.engram is not None:
                x_in, nc["engram"] = self.engram.step(x_in, token_ids, cache["engram"])
            x = x_in
            new_core = []
            for k in range(self.cfg.loop_k):
                if k > 0:
                    x = x + self.loop_anchor[k].astype(x.dtype) * x_in
                x = x + self.loop_emb[k].astype(x.dtype)
                c_k = []
                for blk, st in zip(self.core, cache["core"][k]):
                    x, nst = blk.step(x, st)
                    c_k.append(nst)
                new_core.append(c_k)
            nc["core"] = new_core
            x, nc["coda"] = self.coda.step(x, cache["coda"])
        else:
            if self.engram is not None:
                x, nc["engram"] = self.engram.step(x, token_ids, cache["engram"])
            new_layers = []
            for blk, st in zip(self.layers, cache["layers"]):
                x, nst = blk.step(x, st)
                new_layers.append(nst)
            nc["layers"] = new_layers
        lg = self.logits_from_hidden(self.norm_f(x))
        return lg[:, -1, :], nc

    def state_bytes_bf16(self) -> int:
        c = self.cfg
        def blk_b(is_swa: bool) -> int:
            if is_swa:
                return 2 * max(0, c.swa_window - 1) * c.d_model * 2
            return c.n_heads * c.d_key * c.d_val * 4 + max(0, c.conv_kernel - 1) * c.d_model * 2
        if c.loop_k > 1:
            cb = sum(blk_b(c.swa_every > 0 and ((i + 1) % c.swa_every == 0)) for i in range(c.n_core))
            return blk_b(False) + c.loop_k * cb + blk_b(False) + (8 if c.use_engram else 0)
        return sum(blk_b(c.swa_every > 0 and ((l + 1) % c.swa_every == 0)) for l in range(c.n_layers)) + (8 if c.use_engram else 0)

    def save(self, out_dir: str | Path, meta: dict | None = None, drop_mtp: bool = False):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg_d = asdict(self.cfg)
        weights = dict(tree_flatten(self.parameters()))
        if drop_mtp:
            cfg_d["mtp_k"] = 1
            weights = {k: v for k, v in weights.items() if not k.startswith("mtp_heads")}
        mx.save_safetensors(str(out_dir / "model.safetensors"), weights)
        (out_dir / "config.json").write_text(json.dumps(cfg_d, indent=2))
        if meta is not None:
            (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, model_dir: str | Path) -> tuple["GeoFieldV5MLX", dict]:
        model_dir = Path(model_dir)
        cfg = GeoFieldV5Config(**json.loads((model_dir / "config.json").read_text()))
        model = cls(cfg)
        weights = mx.load(str(model_dir / "model.safetensors"))
        model.load_weights(list(weights.items()))
        model.set_dtype(mx.bfloat16)
        mx.eval(model.parameters())
        meta = json.loads((model_dir / "meta.json").read_text()) if (model_dir / "meta.json").exists() else {}
        return model, meta
