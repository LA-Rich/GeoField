"""Fused Triton CUDA + Exact PyTorch Reference Kernels for Exact-O(d) Householder-Delta.

Mathematical recurrence per head h, step t = 0..T-1:
  1) Exact orthogonal transport (R in {0, 1, 2} unit-normal Householder reflections):
       S_tr = H_{R-1} ... H_0 S_{t},   where H_r = I - 2 n_r n_r^T   (beta === 1)
  2) Localized orthogonal Delta write along unit key k_hat:
       S_{t+1} = S_tr + alpha * k_hat * (v - k_hat^T S_tr)^T
  3) Query readout along unit query q_hat:
       y_t = q_hat^T S_{t+1}

On CUDA GPUs with Triton installed:
  - Forward keeps the (BLOCK_DK, BLOCK_DV) state matrix S 100% in float32 registers
    across the entire sequence T with zero bf16 state drift.
  - Backward recomputes S_hist per layer (FlashAttention-style) so multi-layer VRAM
    stays tiny even at 1.5B scale and T=4096.
On CPU / MPS (or when `use_triton=False`):
  - Uses exact float32 pure-PyTorch reference implementation with standard autograd
    for full numerical verification and macOS testing.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:
    triton = None
    tl = None
    TRITON_AVAILABLE = False


def householder_delta_ref(
    s0: torch.Tensor,
    n_all: torch.Tensor,
    k_hat: torch.Tensor,
    alpha: torch.Tensor,
    v: torch.Tensor,
    q_hat: torch.Tensor,
    R: int = 2,
    surprise_gate: bool = False,
) -> torch.Tensor:
    """Exact float32 PyTorch reference recurrence (differentiable via standard autograd).

    Shapes:
      s0    : (B, H, dk, dv)
      n_all : (R_buf, B, H, T, dk)   (R_buf >= max(1, R))
      k_hat : (B, H, T, dk)
      alpha : (B, H, T)
      v     : (B, H, T, dv)
      q_hat : (B, H, T, dk)
    Returns:
      y_out : (B, H, T, dv) in k_hat.dtype
    """
    orig_dtype = k_hat.dtype
    B, H, T, dk = k_hat.shape
    S = s0.float()
    n32 = n_all.float()
    k32 = k_hat.float()
    a32 = alpha.float()
    v32 = v.float()
    q32 = q_hat.float()

    ys = []
    for t in range(T):
        for r in range(R):
            nr = n32[r, :, :, t, :]  # (B, H, dk)
            proj = torch.einsum("bhk,bhkv->bhv", nr, S)
            S = S - 2.0 * nr.unsqueeze(-1) * proj.unsqueeze(-2)

        kt = k32[:, :, t, :]  # (B, H, dk)
        at = a32[:, :, t]     # (B, H)
        vt = v32[:, :, t, :]  # (B, H, dv)
        qt = q32[:, :, t, :]  # (B, H, dk)

        w_old = torch.einsum("bhk,bhkv->bhv", kt, S)
        diff = vt - w_old
        if surprise_gate:
            rr = torch.sqrt((diff * diff).mean(dim=-1) + 1e-6)
            g_surp = rr / (rr + 1.0)
            a_eff = at * (0.25 + 0.75 * g_surp)
        else:
            a_eff = at
        S = S + (a_eff.unsqueeze(-1) * kt).unsqueeze(-1) * diff.unsqueeze(-2)
        yt = torch.einsum("bhk,bhkv->bhv", qt, S)
        ys.append(yt)

    return torch.stack(ys, dim=2).to(orig_dtype)


if TRITON_AVAILABLE:

    @triton.jit
    def _hh_delta_fwd_kernel(
        s0_ptr,
        n_ptr,
        k_ptr,
        a_ptr,
        v_ptr,
        q_ptr,
        y_ptr,
        hist_ptr,
        T,
        BH,
        DK: tl.constexpr,
        DV: tl.constexpr,
        R_VAL: tl.constexpr,
        SAVE_HIST: tl.constexpr,
        SURPRISE_GATE: tl.constexpr,
        BLOCK_DK: tl.constexpr,
        BLOCK_DV: tl.constexpr,
    ):
        bh = tl.program_id(0)
        offs_k = tl.arange(0, BLOCK_DK)
        offs_v = tl.arange(0, BLOCK_DV)
        mask_k = offs_k < DK
        mask_v = offs_v < DV
        mask_kv = mask_k[:, None] & mask_v[None, :]

        # Load initial state s0[bh, dk, dv] into float32 registers
        s0_base = bh * DK * DV
        S = tl.load(s0_ptr + s0_base + offs_k[:, None] * DV + offs_v[None, :], mask=mask_kv, other=0.0).to(tl.float32)

        stride_r_n = BH * T * DK
        k_bh_base = bh * T * DK
        a_bh_base = bh * T
        v_bh_base = bh * T * DV
        hist_bh_base = bh * (T + 1) * DK * DV

        if SAVE_HIST:
            tl.store(
                hist_ptr + hist_bh_base + offs_k[:, None] * DV + offs_v[None, :],
                S.to(hist_ptr.dtype.element_ty),
                mask=mask_kv,
            )

        for t in range(0, T):
            # 1) R exact orthogonal Householder reflections (beta === 1)
            if R_VAL >= 1:
                n0 = tl.load(n_ptr + k_bh_base + t * DK + offs_k, mask=mask_k, other=0.0).to(tl.float32)
                proj0 = tl.sum(n0[:, None] * S, axis=0)
                S = S - (2.0 * n0)[:, None] * proj0[None, :]
            if R_VAL >= 2:
                n1 = tl.load(n_ptr + stride_r_n + k_bh_base + t * DK + offs_k, mask=mask_k, other=0.0).to(tl.float32)
                proj1 = tl.sum(n1[:, None] * S, axis=0)
                S = S - (2.0 * n1)[:, None] * proj1[None, :]

            # 2) Localized orthogonal Delta write
            kt = tl.load(k_ptr + k_bh_base + t * DK + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            vt = tl.load(v_ptr + v_bh_base + t * DV + offs_v, mask=mask_v, other=0.0).to(tl.float32)
            at = tl.load(a_ptr + a_bh_base + t).to(tl.float32)

            w_old = tl.sum(kt[:, None] * S, axis=0)
            diff = tl.where(mask_v, vt - w_old, 0.0)
            if SURPRISE_GATE:
                rr = tl.sqrt(tl.sum(diff * diff, axis=0) / DV + 1e-6)
                g_surp = rr / (rr + 1.0)
                a_eff = at * (0.25 + 0.75 * g_surp)
            else:
                a_eff = at
            S = S + (a_eff * kt)[:, None] * diff[None, :]

            if SAVE_HIST:
                h_off = hist_bh_base + (t + 1) * DK * DV
                tl.store(
                    hist_ptr + h_off + offs_k[:, None] * DV + offs_v[None, :],
                    S.to(hist_ptr.dtype.element_ty),
                    mask=mask_kv,
                )

            # 3) Query readout
            qt = tl.load(q_ptr + k_bh_base + t * DK + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            yt = tl.sum(qt[:, None] * S, axis=0)
            tl.store(y_ptr + v_bh_base + t * DV + offs_v, yt.to(y_ptr.dtype.element_ty), mask=mask_v)

    @triton.jit
    def _hh_delta_bwd_kernel(
        hist_ptr,
        n_ptr,
        k_ptr,
        a_ptr,
        v_ptr,
        q_ptr,
        dy_ptr,
        ds0_ptr,
        dn_ptr,
        dk_ptr,
        da_ptr,
        dv_ptr,
        dq_ptr,
        T,
        BH,
        DK: tl.constexpr,
        DV: tl.constexpr,
        R_VAL: tl.constexpr,
        SURPRISE_GATE: tl.constexpr,
        BLOCK_DK: tl.constexpr,
        BLOCK_DV: tl.constexpr,
    ):
        bh = tl.program_id(0)
        offs_k = tl.arange(0, BLOCK_DK)
        offs_v = tl.arange(0, BLOCK_DV)
        mask_k = offs_k < DK
        mask_v = offs_v < DV
        mask_kv = mask_k[:, None] & mask_v[None, :]

        stride_r_n = BH * T * DK
        k_bh_base = bh * T * DK
        a_bh_base = bh * T
        v_bh_base = bh * T * DV
        hist_bh_base = bh * (T + 1) * DK * DV

        dS = tl.zeros((BLOCK_DK, BLOCK_DV), dtype=tl.float32)

        for rev in range(0, T):
            t = T - 1 - rev
            prev_off = hist_bh_base + t * DK * DV
            next_off = hist_bh_base + (t + 1) * DK * DV

            S_hh0 = tl.load(hist_ptr + prev_off + offs_k[:, None] * DV + offs_v[None, :], mask=mask_kv, other=0.0).to(tl.float32)
            S_next = tl.load(hist_ptr + next_off + offs_k[:, None] * DV + offs_v[None, :], mask=mask_kv, other=0.0).to(tl.float32)

            # Recompute local Householder chain in registers
            if R_VAL >= 1:
                n0 = tl.load(n_ptr + k_bh_base + t * DK + offs_k, mask=mask_k, other=0.0).to(tl.float32)
                proj0 = tl.sum(n0[:, None] * S_hh0, axis=0)
                S_hh1 = S_hh0 - (2.0 * n0)[:, None] * proj0[None, :]
            else:
                S_hh1 = S_hh0

            if R_VAL >= 2:
                n1 = tl.load(n_ptr + stride_r_n + k_bh_base + t * DK + offs_k, mask=mask_k, other=0.0).to(tl.float32)
                proj1 = tl.sum(n1[:, None] * S_hh1, axis=0)
                S_tr = S_hh1 - (2.0 * n1)[:, None] * proj1[None, :]
            else:
                S_tr = S_hh1

            # 1) Backward through readout y = q_hat^T S_next
            qt = tl.load(q_ptr + k_bh_base + t * DK + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + v_bh_base + t * DV + offs_v, mask=mask_v, other=0.0).to(tl.float32)

            dq = tl.sum(S_next * dy[None, :], axis=1)
            tl.store(dq_ptr + k_bh_base + t * DK + offs_k, dq.to(dq_ptr.dtype.element_ty), mask=mask_k)
            dS = dS + qt[:, None] * dy[None, :]

            # 2) Backward through Delta write
            kt = tl.load(k_ptr + k_bh_base + t * DK + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            vt = tl.load(v_ptr + v_bh_base + t * DV + offs_v, mask=mask_v, other=0.0).to(tl.float32)
            at = tl.load(a_ptr + a_bh_base + t).to(tl.float32)

            w_old = tl.sum(kt[:, None] * S_tr, axis=0)
            dS_k = tl.sum(kt[:, None] * dS, axis=0)
            diff = tl.where(mask_v, vt - w_old, 0.0)
            d_a_eff = tl.sum(dS_k * diff, axis=0)
            if SURPRISE_GATE:
                rr = tl.sqrt(tl.sum(diff * diff, axis=0) / DV + 1e-6)
                g_surp = rr / (rr + 1.0)
                a_eff = at * (0.25 + 0.75 * g_surp)
                da = d_a_eff * (0.25 + 0.75 * g_surp)
                d_r = (d_a_eff * at * 0.75) / ((rr + 1.0) * (rr + 1.0))
                d_diff = a_eff * dS_k + (d_r / (DV * rr)) * diff
            else:
                a_eff = at
                da = d_a_eff
                d_diff = a_eff * dS_k
            tl.store(dv_ptr + v_bh_base + t * DV + offs_v, d_diff.to(dv_ptr.dtype.element_ty), mask=mask_v)
            tl.store(da_ptr + a_bh_base + t, da.to(da_ptr.dtype.element_ty))

            dk = tl.sum(dS * (a_eff * diff)[None, :] - S_tr * d_diff[None, :], axis=1)
            tl.store(dk_ptr + k_bh_base + t * DK + offs_k, dk.to(dk_ptr.dtype.element_ty), mask=mask_k)
            dS = dS - kt[:, None] * d_diff[None, :]

            # 3) Backward through Householder reflections in reverse order
            if R_VAL >= 2:
                dS_n1 = tl.sum(n1[:, None] * dS, axis=0)
                d_proj1 = -2.0 * dS_n1
                dn1 = tl.sum(-2.0 * dS * proj1[None, :] + S_hh1 * d_proj1[None, :], axis=1)
                tl.store(dn_ptr + stride_r_n + k_bh_base + t * DK + offs_k, dn1.to(dn_ptr.dtype.element_ty), mask=mask_k)
                dS = dS + n1[:, None] * d_proj1[None, :]

            if R_VAL >= 1:
                dS_n0 = tl.sum(n0[:, None] * dS, axis=0)
                d_proj0 = -2.0 * dS_n0
                dn0 = tl.sum(-2.0 * dS * proj0[None, :] + S_hh0 * d_proj0[None, :], axis=1)
                tl.store(dn_ptr + k_bh_base + t * DK + offs_k, dn0.to(dn_ptr.dtype.element_ty), mask=mask_k)
                dS = dS + n0[:, None] * d_proj0[None, :]

        # Store ds0[bh, dk, dv]
        s0_base = bh * DK * DV
        tl.store(ds0_ptr + s0_base + offs_k[:, None] * DV + offs_v[None, :], dS.to(ds0_ptr.dtype.element_ty), mask=mask_kv)


class _HouseholderDeltaTritonFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s0, n_all, k_hat, alpha, v, q_hat, R: int, surprise_gate: bool):
        s0 = s0.contiguous()
        n_all = n_all.contiguous()
        k_hat = k_hat.contiguous()
        alpha = alpha.contiguous()
        v = v.contiguous()
        q_hat = q_hat.contiguous()

        B, H, T, DK = k_hat.shape
        DV = v.shape[-1]
        BH = B * H
        BLOCK_DK = triton.next_power_of_2(DK)
        BLOCK_DV = triton.next_power_of_2(DV)

        y_out = torch.empty_like(v)
        dummy_hist = torch.empty((1,), device=v.device, dtype=torch.float32)

        _hh_delta_fwd_kernel[(BH,)](
            s0, n_all, k_hat, alpha, v, q_hat, y_out, dummy_hist,
            T, BH,
            DK=DK, DV=DV, R_VAL=R, SAVE_HIST=False, SURPRISE_GATE=surprise_gate,
            BLOCK_DK=BLOCK_DK, BLOCK_DV=BLOCK_DV,
        )
        ctx.save_for_backward(s0, n_all, k_hat, alpha, v, q_hat)
        ctx.R = R
        ctx.surprise_gate = surprise_gate
        return y_out

    @staticmethod
    def backward(ctx, dy):
        s0, n_all, k_hat, alpha, v, q_hat = ctx.saved_tensors
        R = ctx.R
        surprise_gate = ctx.surprise_gate
        dy = dy.contiguous()

        B, H, T, DK = k_hat.shape
        DV = v.shape[-1]
        BH = B * H
        BLOCK_DK = triton.next_power_of_2(DK)
        BLOCK_DV = triton.next_power_of_2(DV)

        # Recompute S_hist in float32 per layer (FlashAttention-style memory efficiency!)
        y_tmp = torch.empty_like(v)
        S_hist = torch.empty((B, H, T + 1, DK, DV), device=v.device, dtype=torch.float32)
        _hh_delta_fwd_kernel[(BH,)](
            s0, n_all, k_hat, alpha, v, q_hat, y_tmp, S_hist,
            T, BH,
            DK=DK, DV=DV, R_VAL=R, SAVE_HIST=True, SURPRISE_GATE=surprise_gate,
            BLOCK_DK=BLOCK_DK, BLOCK_DV=BLOCK_DV,
        )

        ds0 = torch.empty_like(s0)
        dn_all = torch.zeros_like(n_all)
        dk_hat = torch.empty_like(k_hat)
        dalpha = torch.empty_like(alpha)
        dv_out = torch.empty_like(v)
        dq_hat = torch.empty_like(q_hat)

        _hh_delta_bwd_kernel[(BH,)](
            S_hist, n_all, k_hat, alpha, v, q_hat, dy,
            ds0, dn_all, dk_hat, dalpha, dv_out, dq_hat,
            T, BH,
            DK=DK, DV=DV, R_VAL=R, SURPRISE_GATE=surprise_gate,
            BLOCK_DK=BLOCK_DK, BLOCK_DV=BLOCK_DV,
        )
        return ds0, dn_all, dk_hat, dalpha, dv_out, dq_hat, None, None


def householder_delta_recurrence(
    s0: torch.Tensor,
    n_all: torch.Tensor,
    k_hat: torch.Tensor,
    alpha: torch.Tensor,
    v: torch.Tensor,
    q_hat: torch.Tensor,
    R: int = 2,
    use_triton: bool = True,
    surprise_gate: bool = False,
) -> torch.Tensor:
    """Unified differentiable Exact-O(d) Householder-Delta recurrence (Triton CUDA or PyTorch ref)."""
    assert R in (0, 1, 2), f"Supported R in (0, 1, 2), got {R}"
    if use_triton and TRITON_AVAILABLE and k_hat.is_cuda:
        return _HouseholderDeltaTritonFn.apply(s0, n_all, k_hat, alpha, v, q_hat, R, surprise_gate)
    return householder_delta_ref(s0, n_all, k_hat, alpha, v, q_hat, R=R, surprise_gate=surprise_gate)
