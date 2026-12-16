"""GeoField-H v3 PyTorch Language Model (Exact-O(d) Householder-Delta + SWA + RoPE Baseline).

Designed for clean, fast from-scratch pretraining on H100 / B200 / A100 GPUs via
fused Triton kernels + PyTorch FlashAttention SDPA + optional gradient checkpointing,
with bit-exact O(1)-memory streaming inference (`init_cache()` / `step()`).

Includes ready-to-train scaling presets:
  - geofield_125m : 118.61M params,  5.19 MB constant O(1) state
  - geofield_350m : 342.00M params, 13.85 MB constant O(1) state
  - geofield_760m : 716.34M params, 20.77 MB constant O(1) state
  - geofield_1b5  : 1457.49M params, 32.31 MB constant O(1) state
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .kernels import householder_delta_recurrence


@dataclass
class GeoFieldConfig:
    vocab_size: int = 50304          # GPT-2 50,257 padded to multiple of 64 for H100 tensor cores
    d_model: int = 1024
    n_layers: int = 24
    n_heads: int = 16
    d_key: int = 16
    d_ff: int = 2816
    arch: str = "geofield"           # "geofield" (GeoField-H) or "transformer" (matched RoPE baseline)
    n_householder: int = 2           # R=2 exact paired orthogonal reflections (beta === 1)
    conv_kernel: int = 4             # residual causal DWConv1d
    rot_init: float = -3.0           # near-identity conservative rotor init
    alpha_init: float = -1.5
    rot_deadzone: float = 0.05       # zero-drift rotation deadzone (100% 8x OOD Passkey!)
    swa_every: int = 4               # 1-in-4 layers use constant-memory SWA (0 = pure GeoField)
    swa_window: int = 512            # sliding window size for SWA layers
    qk_norm: bool = True             # Q/K RMSNorm inside attention layers for long-context stability
    rope_theta: float = 100000.0     # high-base RoPE for SWA / Transformer layers
    rms_norm_eps: float = 1e-6
    tie_embeddings: bool = True
    grad_checkpoint: bool = False    # per-layer activation checkpointing for large batch/context
    use_triton: bool = True
    surprise_gate: bool = False      # v4: predictive-coding surprise-gated orthogonal writes
    loop_k: int = 1                  # v4: >1 enables Looped Recursive-Depth (1 prelude + n_core*loop_k + 1 coda)
    n_core: int = 4                  # v4: number of shared core blocks when loop_k > 1
    mtp_k: int = 1                   # v4: >1 enables Multi-Token Prediction (t+1..t+mtp_k, dropped at inference)
    mtp_weight: float = 0.35
    # v5: Fine-Grained Sparse GeoField-MoE + Context-Gated Engram Static Fact Memory
    n_experts: int = 0               # >0 enables Sparse MoE FFNs (1 shared + n_experts routed)
    moe_top_k: int = 2
    d_shared: int = 512
    d_expert: int = 512
    use_engram: bool = False         # O(1)-compute prime-hashed n-gram fact table
    engram_buckets: int = 65536
    engram_dim: int = 64
    engram_heads: int = 4

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "GeoFieldConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def geofield_125m(**kw) -> GeoFieldConfig:
    base = dict(d_model=768, n_layers=12, n_heads=12, d_key=16, d_ff=2048, swa_every=4, swa_window=512)
    base.update(kw)
    return GeoFieldConfig(**base)


def geofield_350m(**kw) -> GeoFieldConfig:
    base = dict(d_model=1024, n_layers=24, n_heads=16, d_key=16, d_ff=2816, swa_every=4, swa_window=512)
    base.update(kw)
    return GeoFieldConfig(**base)


def geofield_760m(**kw) -> GeoFieldConfig:
    base = dict(d_model=1536, n_layers=24, n_heads=24, d_key=16, d_ff=4096, swa_every=4, swa_window=512)
    base.update(kw)
    return GeoFieldConfig(**base)


def geofield_1b5(**kw) -> GeoFieldConfig:
    base = dict(d_model=2048, n_layers=28, n_heads=32, d_key=16, d_ff=5632, swa_every=4, swa_window=512)
    base.update(kw)
    return GeoFieldConfig(**base)


def geofield_v5_moe_2b(**kw) -> GeoFieldConfig:
    """~315M active / ~1.52B total Looped K=3 32-Expert MoE + 262k Engram (~490 MB in Q2-MoE, ~14.8 MB O(1) state!)."""
    base = dict(
        d_model=1536, n_heads=24, d_key=16, d_ff=2048, n_core=6, loop_k=3,
        swa_every=3, swa_window=512, surprise_gate=True, mtp_k=4,
        n_experts=32, moe_top_k=2, d_shared=1024, d_expert=1024,
        use_engram=True, engram_buckets=262144, engram_dim=64, engram_heads=4,
    )
    base.update(kw)
    return GeoFieldConfig(**base)


def geofield_v5_moe_10b(**kw) -> GeoFieldConfig:
    """~1.5B active / ~9.5B total MoE + Engram (~3.2 GB in Q2.5-QAD for ANY home PC!)."""
    base = dict(
        d_model=2560, n_heads=32, d_key=16, d_ff=4096, n_core=6, loop_k=3,
        swa_every=4, swa_window=512, surprise_gate=True, mtp_k=4,
        n_experts=32, moe_top_k=2, d_shared=1536, d_expert=1536,
        use_engram=True, engram_buckets=262144, engram_dim=64, engram_heads=4,
    )
    base.update(kw)
    return GeoFieldConfig(**base)


PRESETS = {
    "125m": geofield_125m,
    "350m": geofield_350m,
    "760m": geofield_760m,
    "1.5b": geofield_1b5,
    "v5_moe_2b": geofield_v5_moe_2b,
    "v5_moe_10b": geofield_v5_moe_10b,
}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (self.weight.shape[0],), self.weight.to(x.dtype), self.eps)
        x32 = x.float()
        normed = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


def _unit_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x32 = x.float()
    return (x32 * torch.rsqrt((x32 * x32).sum(dim=-1, keepdim=True) + eps)).to(x.dtype)


def _apply_rope(x: torch.Tensor, offset: int = 0, theta: float = 100000.0) -> torch.Tensor:
    """Apply NeoX-style rotary positional embedding to x of shape (B, H, T, dh)."""
    B, H, T, dh = x.shape
    half = dh // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    pos = torch.arange(offset, offset + T, device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # (T, half)
    cos = freqs.cos()[None, None, :, :]
    sin = freqs.sin()[None, None, :, :]
    x32 = x.float()
    x1, x2 = x32[..., :half], x32[..., half:]
    out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return out.to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class GeoFieldMixer(nn.Module):
    """Exact-O(d) Householder-Delta Sequence Mixer with residual DWConv1d & deadzone."""

    def __init__(self, cfg: GeoFieldConfig):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.d_key = cfg.d_key
        self.d_val = cfg.d_model // cfg.n_heads
        self.n_householder = cfg.n_householder
        self.n_pairs = cfg.n_householder // 2
        self.conv_kernel = cfg.conv_kernel
        self.rot_deadzone = cfg.rot_deadzone
        self.use_triton = cfg.use_triton
        self.surprise_gate = cfg.surprise_gate

        if self.conv_kernel > 1:
            self.conv_w = nn.Parameter(torch.randn(self.conv_kernel, self.d_model) * math.sqrt(1.0 / self.conv_kernel))
            self.conv_b = nn.Parameter(torch.zeros(self.d_model))
            self.conv_scale = nn.Parameter(torch.full((self.d_model,), 0.05))

        # Pack (p1..pR, g1..g_pairs, k, alpha, q, v) in one fused GEMM
        self.per_head = self.n_householder * self.d_key + self.n_pairs + 2 * self.d_key + 1 + self.d_val
        self.in_proj = nn.Linear(self.d_model, self.n_heads * self.per_head, bias=True)
        with torch.no_grad():
            self.in_proj.bias.zero_()
            b_view = self.in_proj.bias.view(self.n_heads, self.per_head)
            if self.n_pairs > 0:
                b_view[:, self.n_householder * self.d_key : self.n_householder * self.d_key + self.n_pairs].fill_(cfg.rot_init)
            off_a = self.n_householder * self.d_key + self.n_pairs + self.d_key
            b_view[:, off_a].fill_(cfg.alpha_init)

        self.out_proj = nn.Linear(self.n_heads * self.d_val, self.d_model, bias=False)
        self.s0 = nn.Parameter(torch.zeros(self.n_heads, self.d_key, self.d_val))

    def _split_and_build(self, u: torch.Tensor):
        B, T, _ = u.shape
        H, dk, dv, R = self.n_heads, self.d_key, self.d_val, self.n_householder
        # Project and transpose to (B, H, T, per_head) for contiguous Triton layout
        proj = self.in_proj(u).view(B, T, H, self.per_head).transpose(1, 2).contiguous()

        off = 0
        p_raw = []
        for _ in range(R):
            p_raw.append(proj[..., off : off + dk])
            off += dk
        g_raw = []
        for _ in range(self.n_pairs):
            g_raw.append(proj[..., off : off + 1])
            off += 1
        k_raw = proj[..., off : off + dk]; off += dk
        a_raw = proj[..., off]; off += 1
        q_raw = proj[..., off : off + dk]; off += dk
        v_raw = proj[..., off : off + dv]

        n_list = []
        dz = float(self.rot_deadzone)
        for idx in range(self.n_pairs):
            n1 = _unit_norm(p_raw[2 * idx])
            sig = torch.sigmoid(g_raw[idx].float())
            gamma = (torch.clamp((sig - dz) / (1.0 - dz), 0.0, 1.0) if dz > 0.0 else sig).to(u.dtype)
            n2 = _unit_norm(n1 + (2.0 * gamma) * p_raw[2 * idx + 1])
            n_list.append(n1)
            n_list.append(n2)
        if R > 0:
            n_all = torch.stack(n_list, dim=0)  # (R, B, H, T, dk)
        else:
            n_all = torch.zeros((1, B, H, T, dk), device=u.device, dtype=u.dtype)
        k_hat = _unit_norm(k_raw)
        alpha = torch.sigmoid(a_raw.float()).to(u.dtype)
        q_hat = _unit_norm(q_raw)
        return n_all, k_hat, alpha, q_hat, v_raw

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        if self.conv_kernel > 1:
            K = self.conv_kernel
            x_pad = F.pad(x, (0, 0, K - 1, 0))
            acc = self.conv_b.to(x.dtype)
            for j in range(K):
                acc = acc + x_pad[:, j : j + T, :] * self.conv_w[j].to(x.dtype)
            u = x + self.conv_scale.to(x.dtype) * F.silu(acc)
        else:
            u = x

        n_all, k_hat, alpha, q_hat, v_raw = self._split_and_build(u)
        s0_b = self.s0.to(x.dtype).unsqueeze(0).expand(B, -1, -1, -1).contiguous()
        y_seq = householder_delta_recurrence(
            s0_b, n_all, k_hat, alpha, v_raw, q_hat,
            R=self.n_householder, use_triton=self.use_triton, surprise_gate=self.surprise_gate,
        )  # (B, H, T, dv)
        return self.out_proj(y_seq.transpose(1, 2).reshape(B, T, self.n_heads * self.d_val))

    def init_cache(self, batch_size: int = 1, device=None, dtype=torch.bfloat16) -> dict:
        st = {"S": self.s0.float().unsqueeze(0).expand(batch_size, -1, -1, -1).clone().to(device=device)}
        if self.conv_kernel > 1:
            st["conv_buf"] = torch.zeros((batch_size, self.conv_kernel - 1, self.d_model), device=device, dtype=dtype)
        return st

    def step(self, x: torch.Tensor, cache: dict) -> tuple[torch.Tensor, dict]:
        """Single-token O(1)-memory streaming step (x: (B, 1, D))."""
        B, _, D = x.shape
        if self.conv_kernel > 1:
            win = torch.cat([cache["conv_buf"], x], dim=1)  # (B, K, D)
            acc = self.conv_b.to(x.dtype) + (win * self.conv_w.to(x.dtype).unsqueeze(0)).sum(dim=1, keepdim=True)
            u = x + self.conv_scale.to(x.dtype) * F.silu(acc)
            next_buf = win[:, 1:, :]
        else:
            u = x
            next_buf = None

        n_all, k_hat, alpha, q_hat, v_raw = self._split_and_build(u)
        S = cache["S"].float()
        for r in range(self.n_householder):
            nr = n_all[r, :, :, 0, :].float()
            proj = torch.einsum("bhk,bhkv->bhv", nr, S)
            S = S - 2.0 * nr.unsqueeze(-1) * proj.unsqueeze(-2)

        kt = k_hat[:, :, 0, :].float()
        at = alpha[:, :, 0].float()
        vt = v_raw[:, :, 0, :].float()
        qt = q_hat[:, :, 0, :].float()
        w_old = torch.einsum("bhk,bhkv->bhv", kt, S)
        diff = vt - w_old
        if self.surprise_gate:
            rr = torch.sqrt((diff * diff).mean(dim=-1) + 1e-6)
            g_surp = rr / (rr + 1.0)
            a_eff = at * (0.25 + 0.75 * g_surp)
        else:
            a_eff = at
        S_next = S + (a_eff.unsqueeze(-1) * kt).unsqueeze(-1) * diff.unsqueeze(-2)
        yt = torch.einsum("bhk,bhkv->bhv", qt, S_next).to(x.dtype)

        out = self.out_proj(yt.reshape(B, 1, self.n_heads * self.d_val))
        nst = {"S": S_next}
        if next_buf is not None:
            nst["conv_buf"] = next_buf
        return out, nst


class SlidingWindowAttention(nn.Module):
    """RoPE Attention with Q/K RMSNorm and optional constant-memory Sliding Window."""

    def __init__(self, cfg: GeoFieldConfig, swa_window: int):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.dh = cfg.d_model // cfg.n_heads
        self.swa_window = swa_window
        self.rope_theta = cfg.rope_theta
        self.qk_norm = cfg.qk_norm

        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        if self.qk_norm:
            self.q_norm = RMSNorm(self.dh, eps=cfg.rms_norm_eps)
            self.k_norm = RMSNorm(self.dh, eps=cfg.rms_norm_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.dh).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.dh).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.dh).transpose(1, 2)
        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = _apply_rope(q, offset=0, theta=self.rope_theta)
        k = _apply_rope(k, offset=0, theta=self.rope_theta)

        if self.swa_window > 0 and T > self.swa_window:
            pos = torch.arange(T, device=x.device)
            dist = pos[:, None] - pos[None, :]
            mask = (dist >= 0) & (dist < self.swa_window)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out_proj(out.transpose(1, 2).reshape(B, T, D))

    def init_cache(self, batch_size: int = 1, device=None, dtype=torch.bfloat16) -> dict:
        if self.swa_window > 0:
            Wp = max(0, self.swa_window - 1)
            return {
                "k_buf": torch.zeros((batch_size, self.n_heads, Wp, self.dh), device=device, dtype=dtype),
                "v_buf": torch.zeros((batch_size, self.n_heads, Wp, self.dh), device=device, dtype=dtype),
                "filled": 0,
                "offset": 0,
            }
        return {"k_buf": None, "v_buf": None, "offset": 0}

    def step(self, x: torch.Tensor, cache: dict) -> tuple[torch.Tensor, dict]:
        B, T, D = x.shape
        offset = int(cache["offset"])
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.dh).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.dh).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.dh).transpose(1, 2)
        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = _apply_rope(q, offset=offset, theta=self.rope_theta)
        k = _apply_rope(k, offset=offset, theta=self.rope_theta)

        if self.swa_window > 0:
            W = self.swa_window
            Wp = max(0, W - 1)
            filled = int(cache["filled"])
            kb, vb = cache["k_buf"], cache["v_buf"]
            if filled > 0:
                k_win = torch.cat([kb[:, :, Wp - filled :, :], k], dim=2)
                v_win = torch.cat([vb[:, :, Wp - filled :, :], v], dim=2)
            else:
                k_win, v_win = k, v
            if T == 1:
                out = F.scaled_dot_product_attention(q, k_win, v_win, is_causal=False)
            else:
                q_pos = torch.arange(filled, filled + T, device=x.device)[:, None]
                k_pos = torch.arange(filled + T, device=x.device)[None, :]
                dist = q_pos - k_pos
                mask = (dist >= 0) & (dist < W)
                out = F.scaled_dot_product_attention(q, k_win, v_win, attn_mask=mask)
            if Wp > 0:
                nk = torch.cat([kb, k], dim=2)[:, :, -Wp:, :]
                nv = torch.cat([vb, v], dim=2)[:, :, -Wp:, :]
            else:
                nk, nv = kb, vb
            nst = {"k_buf": nk, "v_buf": nv, "filled": min(Wp, filled + T), "offset": offset + T}
        else:
            if cache["k_buf"] is None:
                k_all, v_all = k, v
            else:
                k_all = torch.cat([cache["k_buf"], k], dim=2)
                v_all = torch.cat([cache["v_buf"], v], dim=2)
            out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=(T > 1))
            nst = {"k_buf": k_all, "v_buf": v_all, "offset": offset + T}

        return self.out_proj(out.transpose(1, 2).reshape(B, T, D)), nst


class GeoFieldMoEFFN(nn.Module):
    """Fine-Grained Sparse SwiGLU MoE (1 Shared + E Routed, DeepSeek-V3 aux-loss-free balancing)."""

    def __init__(self, d_model: int, d_shared: int, d_expert: int, n_experts: int, top_k: int):
        super().__init__()
        self.d_model = d_model
        self.d_shared = d_shared
        self.d_expert = d_expert
        self.n_experts = n_experts
        self.top_k = top_k
        self.shared = SwiGLU(d_model, d_shared) if d_shared > 0 else None
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.register_buffer("router_bias", torch.zeros(n_experts, dtype=torch.float32))
        self.experts_gate_up = nn.Parameter(torch.randn(n_experts, d_model, 2 * d_expert) * (1.0 / math.sqrt(d_model)))
        self.experts_down = nn.Parameter(torch.randn(n_experts, d_expert, d_model) * (1.0 / math.sqrt(d_expert)))
        self._last_indices = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        N = B * T
        xf = x.reshape(N, D)
        scores = torch.sigmoid(self.router(xf).float())
        sel = scores + self.router_bias.unsqueeze(0)
        top_idx = torch.topk(sel, self.top_k, dim=-1).indices  # (N, K)
        top_w = scores.gather(-1, top_idx)
        top_w = (top_w / (top_w.sum(dim=-1, keepdim=True) + 1e-6)).to(x.dtype)
        if self.training:
            self._last_indices = top_idx.detach()

        # Fast sorted token-group dispatch: zero-sync Hopper torch._grouped_mm on CUDA bf16!
        flat_e = top_idx.reshape(-1)                        # (N*K,)
        order = torch.argsort(flat_e, stable=False)         # (N*K,)
        tok_idx = order // self.top_k                       # (N*K,)
        w_sorted = top_w.reshape(-1)[order].unsqueeze(-1)   # (N*K, 1)
        x_sorted = xf.index_select(0, tok_idx)              # (N*K, D)
        counts = torch.bincount(flat_e, minlength=self.n_experts)

        if x_sorted.is_cuda and (x_sorted.dtype == torch.bfloat16 or torch.is_autocast_enabled()) and hasattr(torch, "_grouped_mm"):
            x_bf = x_sorted.to(torch.bfloat16)
            w_bf = w_sorted.to(torch.bfloat16)
            # Filter out empty experts (PyTorch 2.8 CUTLASS _grouped_mm can hang on 0-row groups!)
            active_e = (counts > 0).nonzero(as_tuple=True)[0]
            offs = torch.cumsum(counts.index_select(0, active_e), dim=0, dtype=torch.int32)
            w1_use = self.experts_gate_up.index_select(0, active_e).to(torch.bfloat16)
            w2_use = self.experts_down.index_select(0, active_e).to(torch.bfloat16)
            gu = torch._grouped_mm(x_bf, w1_use, offs=offs)
            g, u = gu.chunk(2, dim=-1)
            y_sorted = (torch._grouped_mm(F.silu(g) * u, w2_use, offs=offs) * w_bf).to(x_sorted.dtype)
        else:
            y_sorted = torch.empty_like(x_sorted)
            offset = 0
            for e, c in enumerate(counts.tolist()):
                if c == 0:
                    continue
                xe = x_sorted[offset : offset + c]
                gu = xe @ self.experts_gate_up[e].to(x.dtype)
                g, u = gu.chunk(2, dim=-1)
                ye = (F.silu(g) * u) @ self.experts_down[e].to(x.dtype)
                y_sorted[offset : offset + c] = ye * w_sorted[offset : offset + c]
                offset += c

        routed = torch.zeros_like(xf)
        routed.index_add_(0, tok_idx, y_sorted)

        out = routed.reshape(B, T, D)
        return (self.shared(x) + out) if self.shared is not None else out

    @torch.no_grad()
    def update_balance_bias(self, gamma: float = 1e-3):
        if self._last_indices is None:
            return
        counts = torch.bincount(self._last_indices.reshape(-1), minlength=self.n_experts).float()
        err = torch.sign(counts.mean() - counts)
        self.router_bias.add_(gamma * err).clamp_(-2.0, 2.0)
        self._last_indices = None


class EngramFactMemory(nn.Module):
    """O(1)-Compute Context-Gated Multi-Head N-Gram Hash Static Fact Memory (8-byte O(1) cache)."""

    _P2 = (2654435761, 2246822519)
    _P3 = (3266489917, 668265263, 374761393)

    def __init__(self, d_model: int, n_buckets: int = 65536, d_table: int = 64, n_heads: int = 4, eps: float = 1e-6):
        super().__init__()
        self.d_model = d_model
        self.n_buckets = n_buckets
        self.d_table = d_table
        self.n_heads = n_heads
        self.tables = nn.ModuleList([nn.Embedding(n_buckets, d_table) for _ in range(n_heads)])
        for t in self.tables:
            nn.init.normal_(t.weight, mean=0.0, std=0.02)
        raw_d = n_heads * d_table
        self.norm_f = RMSNorm(raw_d, eps=eps)
        self.proj_v = nn.Linear(raw_d, d_model, bias=False)
        self.proj_k = nn.Linear(raw_d, d_model, bias=False)
        self.norm_x = RMSNorm(d_model, eps=eps)
        self.gate_scale = nn.Parameter(torch.full((d_model,), 0.10))

    def _hashes(self, t0: torch.Tensor, t1: torch.Tensor, t2: torch.Tensor) -> list[torch.Tensor]:
        a0, a1, a2 = t0.long(), t1.long(), t2.long()
        M = self.n_buckets
        out = []
        for h in range(self.n_heads):
            if h % 2 == 0:
                hv = ((a0 * (self._P2[0] + h * 1000003)) ^ (a1 * (self._P2[1] + h * 1000033))) & 0x7FFFFFFF
            else:
                hv = ((a0 * (self._P3[0] + h * 1000037)) ^ (a1 * (self._P3[1] + h * 1000039)) ^ (a2 * (self._P3[2] + h * 1000081))) & 0x7FFFFFFF
            out.append(hv % M)
        return out

    def _inject(self, x: torch.Tensor, hashes: list[torch.Tensor]) -> torch.Tensor:
        feats = torch.cat([tbl(h) for tbl, h in zip(self.tables, hashes)], dim=-1)
        fn = self.norm_f(feats)
        fv, fk = self.proj_v(fn), self.proj_k(fn)
        xn = self.norm_x(x)
        dot = (xn.float() * fk.float()).sum(dim=-1, keepdim=True) / math.sqrt(self.d_model)
        g = torch.sigmoid(dot).to(x.dtype)
        return x + self.gate_scale.to(x.dtype) * g * fv

    def forward(self, x: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        B, T = tokens.shape
        z1 = torch.zeros((B, 1), dtype=tokens.dtype, device=tokens.device)
        z2 = torch.zeros((B, 2), dtype=tokens.dtype, device=tokens.device)
        p1 = torch.cat([z1, tokens[:, :-1]], dim=1) if T > 1 else z1
        p2 = torch.cat([z2, tokens[:, :-2]], dim=1) if T > 2 else torch.zeros_like(tokens)
        return self._inject(x, self._hashes(tokens, p1, p2))

    def init_cache(self, batch_size: int = 1, device=None) -> dict:
        return {"prev2": torch.zeros((batch_size, 2), dtype=torch.long, device=device)}

    def step(self, x: torch.Tensor, tokens: torch.Tensor, cache: dict) -> tuple[torch.Tensor, dict]:
        B, T = tokens.shape
        win = torch.cat([cache["prev2"], tokens.long()], dim=1)
        out = self._inject(x, self._hashes(tokens, win[:, 1 : 1 + T], win[:, 0:T]))
        return out, {"prev2": win[:, -2:]}


class GeoFieldBlock(nn.Module):
    def __init__(self, cfg: GeoFieldConfig, is_attn: bool, swa_window: int):
        super().__init__()
        self.is_attn = is_attn
        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.mixer = SlidingWindowAttention(cfg, swa_window=swa_window) if is_attn else GeoFieldMixer(cfg)
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        if cfg.n_experts > 0:
            self.ffn = GeoFieldMoEFFN(cfg.d_model, cfg.d_shared, cfg.d_expert, cfg.n_experts, cfg.moe_top_k)
        else:
            self.ffn = SwiGLU(cfg.d_model, cfg.d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class MTPLookaheadHead(nn.Module):
    """Lightweight residual geometric lookahead head for Multi-Token Prediction (t+k)."""

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.norm = RMSNorm(d_model, eps=eps)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ffn = SwiGLU(d_model, d_model)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.ffn(self.norm(self.proj(h)))


class GeoFieldLM(nn.Module):
    def __init__(self, cfg: GeoFieldConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.engram = (
            EngramFactMemory(cfg.d_model, cfg.engram_buckets, cfg.engram_dim, cfg.engram_heads, eps=cfg.rms_norm_eps)
            if cfg.use_engram
            else None
        )
        if cfg.arch == "geofield" and cfg.loop_k > 1:
            self.prelude = GeoFieldBlock(cfg, is_attn=False, swa_window=0)
            core = []
            for i in range(cfg.n_core):
                is_swa = cfg.swa_every > 0 and ((i + 1) % cfg.swa_every == 0)
                core.append(GeoFieldBlock(cfg, is_attn=is_swa, swa_window=cfg.swa_window if is_swa else 0))
            self.core = nn.ModuleList(core)
            self.coda = GeoFieldBlock(cfg, is_attn=False, swa_window=0)
            self.loop_emb = nn.Parameter(torch.randn(cfg.loop_k, cfg.d_model) * 0.02)
            self.loop_anchor = nn.Parameter(torch.full((cfg.loop_k, cfg.d_model), 0.15))
            self.layers = nn.ModuleList([])
        else:
            layers = []
            for l in range(cfg.n_layers):
                if cfg.arch == "transformer":
                    layers.append(GeoFieldBlock(cfg, is_attn=True, swa_window=0))
                else:
                    is_swa = cfg.swa_every > 0 and ((l + 1) % cfg.swa_every == 0)
                    layers.append(GeoFieldBlock(cfg, is_attn=is_swa, swa_window=cfg.swa_window if is_swa else 0))
            self.layers = nn.ModuleList(layers)
        self.norm_f = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        if not cfg.tie_embeddings:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.mtp_k > 1:
            self.mtp_heads = nn.ModuleList([MTPLookaheadHead(cfg.d_model, eps=cfg.rms_norm_eps) for _ in range(cfg.mtp_k - 1)])
        self._init_weights()

    def _all_blocks(self):
        if self.cfg.arch == "geofield" and self.cfg.loop_k > 1:
            return [self.prelude, *list(self.core), self.coda]
        return list(self.layers)

    def _init_weights(self):
        std = 0.02
        eff_depth = (1 + self.cfg.n_core * self.cfg.loop_k + 1) if (self.cfg.arch == "geofield" and self.cfg.loop_k > 1) else self.cfg.n_layers
        resid_std = std / math.sqrt(2.0 * eff_depth)
        nn.init.normal_(self.embed.weight, mean=0.0, std=std)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=std)
        for blk in self._all_blocks():
            nn.init.normal_(blk.mixer.out_proj.weight, mean=0.0, std=resid_std)
            if isinstance(blk.ffn, GeoFieldMoEFFN):
                if blk.ffn.shared is not None:
                    nn.init.normal_(blk.ffn.shared.down_proj.weight, mean=0.0, std=resid_std)
                nn.init.normal_(blk.ffn.experts_down, mean=0.0, std=resid_std)
            else:
                nn.init.normal_(blk.ffn.down_proj.weight, mean=0.0, std=resid_std)

    @torch.no_grad()
    def update_moe_balances(self, gamma: float = 1e-3):
        for m in self.modules():
            if isinstance(m, GeoFieldMoEFFN):
                m.update_balance_bias(gamma=gamma)

    def num_parameters(self, exclude_mtp: bool = False) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if not (exclude_mtp and n.startswith("mtp_heads")))

    def state_bytes_bf16(self) -> int:
        """Exact constant O(1) streaming state bytes for GeoField-H (returns -1 for full Transformer)."""
        if self.cfg.arch == "transformer":
            return -1
        D = self.cfg.d_model
        H = self.cfg.n_heads
        dh = D // H

        def blk_bytes(blk: GeoFieldBlock) -> int:
            if blk.is_attn:
                return 2 * max(0, self.cfg.swa_window - 1) * H * dh * 2
            return H * self.cfg.d_key * dh * 4 + max(0, self.cfg.conv_kernel - 1) * D * 2

        if self.cfg.loop_k > 1:
            return blk_bytes(self.prelude) + self.cfg.loop_k * sum(blk_bytes(b) for b in self.core) + blk_bytes(self.coda)
        return sum(blk_bytes(b) for b in self.layers)

    def hidden_states(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed(tokens)
        if self.cfg.arch == "geofield" and self.cfg.loop_k > 1:
            x_in = checkpoint(self.prelude, x, use_reentrant=False) if (self.cfg.grad_checkpoint and self.training) else self.prelude(x)
            if self.engram is not None:
                x_in = self.engram(x_in, tokens)
            x = x_in
            for k in range(self.cfg.loop_k):
                if k > 0:
                    x = x + self.loop_anchor[k].to(x.dtype) * x_in
                x = x + self.loop_emb[k].to(x.dtype)
                for blk in self.core:
                    x = checkpoint(blk, x, use_reentrant=False) if (self.cfg.grad_checkpoint and self.training) else blk(x)
            x = checkpoint(self.coda, x, use_reentrant=False) if (self.cfg.grad_checkpoint and self.training) else self.coda(x)
        else:
            if self.engram is not None:
                x = self.engram(x, tokens)
            for blk in self.layers:
                if self.cfg.grad_checkpoint and self.training:
                    x = checkpoint(blk, x, use_reentrant=False)
                else:
                    x = blk(x)
        return self.norm_f(x)

    def logits_from_hidden(self, h: torch.Tensor) -> torch.Tensor:
        return F.linear(h, self.embed.weight) if self.cfg.tie_embeddings else self.lm_head(h)

    def forward(self, tokens: torch.Tensor, targets: torch.Tensor | None = None, mtp_tokens: torch.Tensor | None = None):
        if mtp_tokens is not None and self.cfg.mtp_k > 1:
            return self.training_loss_mtp(mtp_tokens)
        h = self.hidden_states(tokens)
        logits = self.logits_from_hidden(h)
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def training_loss_mtp(self, full_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute next-token CE (+ Multi-Token Prediction when cfg.mtp_k > 1). full_tokens: (B, T + mtp_k)."""
        K = self.cfg.mtp_k
        T = full_tokens.size(1) - K
        h = self.hidden_states(full_tokens[:, :T])
        lg1 = self.logits_from_hidden(h)
        ce1 = F.cross_entropy(lg1.reshape(-1, lg1.size(-1)), full_tokens[:, 1 : T + 1].reshape(-1))
        if K <= 1:
            return ce1, ce1
        mtp_sum = 0.0
        hk = h
        for off, head in enumerate(self.mtp_heads, start=2):
            hk = head(hk)
            lgk = self.logits_from_hidden(self.norm_f(hk))
            mtp_sum = mtp_sum + F.cross_entropy(lgk.reshape(-1, lgk.size(-1)), full_tokens[:, off : T + off].reshape(-1))
        return ce1 + (self.cfg.mtp_weight / (K - 1)) * mtp_sum, ce1

    def init_cache(self, batch_size: int = 1, device=None, dtype=torch.bfloat16):
        device = device or next(self.parameters()).device
        if self.cfg.arch == "geofield" and self.cfg.loop_k > 1:
            c = {
                "prelude": self.prelude.mixer.init_cache(batch_size=batch_size, device=device, dtype=dtype),
                "core": [[b.mixer.init_cache(batch_size=batch_size, device=device, dtype=dtype) for b in self.core] for _ in range(self.cfg.loop_k)],
                "coda": self.coda.mixer.init_cache(batch_size=batch_size, device=device, dtype=dtype),
            }
            if self.engram is not None:
                c["engram"] = self.engram.init_cache(batch_size=batch_size, device=device)
            return c
        layers_c = [blk.mixer.init_cache(batch_size=batch_size, device=device, dtype=dtype) for blk in self.layers]
        if self.engram is not None:
            return {"layers": layers_c, "engram": self.engram.init_cache(batch_size=batch_size, device=device)}
        return layers_c

    @torch.no_grad()
    def step(self, token_ids: torch.Tensor, cache):
        """Single-token O(1)-memory streaming step (token_ids: (B, 1))."""
        x = self.embed(token_ids)
        if self.cfg.arch == "geofield" and self.cfg.loop_k > 1:
            a_p, st_p = self.prelude.mixer.step(self.prelude.norm1(x), cache["prelude"])
            x_in = x + a_p
            x_in = x_in + self.prelude.ffn(self.prelude.norm2(x_in))
            engram_st = None
            if self.engram is not None:
                x_in, engram_st = self.engram.step(x_in, token_ids, cache["engram"])
            x = x_in
            new_core = []
            for k in range(self.cfg.loop_k):
                if k > 0:
                    x = x + self.loop_anchor[k].to(x.dtype) * x_in
                x = x + self.loop_emb[k].to(x.dtype)
                c_k = []
                for blk, st in zip(self.core, cache["core"][k]):
                    a_out, nst = blk.mixer.step(blk.norm1(x), st)
                    x = x + a_out
                    x = x + blk.ffn(blk.norm2(x))
                    c_k.append(nst)
                new_core.append(c_k)
            a_c, st_c = self.coda.mixer.step(self.coda.norm1(x), cache["coda"])
            x = x + a_c
            x = x + self.coda.ffn(self.coda.norm2(x))
            new_cache = {"prelude": st_p, "core": new_core, "coda": st_c}
            if engram_st is not None:
                new_cache["engram"] = engram_st
        else:
            engram_st = None
            layer_list = cache["layers"] if isinstance(cache, dict) else cache
            if self.engram is not None:
                x, engram_st = self.engram.step(x, token_ids, cache["engram"])
            new_layers = []
            for blk, st in zip(self.layers, layer_list):
                a_out, nst = blk.mixer.step(blk.norm1(x), st)
                x = x + a_out
                x = x + blk.ffn(blk.norm2(x))
                new_layers.append(nst)
            new_cache = {"layers": new_layers, "engram": engram_st} if engram_st is not None else new_layers
        logits = self.logits_from_hidden(self.norm_f(x))
        return logits[:, 0, :], new_cache

    def active_param_count(self) -> tuple[int, int]:
        """Return (active_infer_params, total_infer_params) excluding MTP training heads."""
        tot, act = 0, 0
        for n, p in self.named_parameters():
            if n.startswith("mtp_heads"):
                continue
            sz = p.numel()
            tot += sz
            if "experts_" in n and self.cfg.n_experts > 0:
                act += int(sz * self.cfg.moe_top_k / self.cfg.n_experts)
            elif n.startswith("engram.tables"):
                act += self.cfg.engram_dim
            else:
                act += sz
        return int(act), int(tot)

    def save_checkpoint(self, out_dir: str | Path, extra: dict | None = None, save_bf16: bool = False):
        import os
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(json.dumps(self.cfg.to_dict(), indent=2))
        sd = self.state_dict()
        if save_bf16:
            sd = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in sd.items()}
        tmp = out_dir / "model.pt.tmp"
        torch.save(sd, tmp)
        os.replace(tmp, out_dir / "model.pt")
        if extra is not None:
            (out_dir / "meta.json").write_text(json.dumps(extra, indent=2))

    @classmethod
    def load_checkpoint(cls, ckpt_dir: str | Path, map_location="cpu") -> tuple["GeoFieldLM", dict]:
        ckpt_dir = Path(ckpt_dir)
        cfg = GeoFieldConfig.from_dict(json.loads((ckpt_dir / "config.json").read_text()))
        model = cls(cfg)
        state = torch.load(ckpt_dir / "model.pt", map_location=map_location, weights_only=True)
        model.load_state_dict(state)
        meta = json.loads((ckpt_dir / "meta.json").read_text()) if (ckpt_dir / "meta.json").exists() else {}
        return model, meta
