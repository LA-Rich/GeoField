"""
Fused Triton W4A16 (4-bit affine g=64) MatVec & Routed MoE Decode Kernels for GeoField Q4-MoE.

Eliminates intermediate HBM weight materialization during autoregressive decode (N <= 8):
  - `triton_q4_linear(x, q, s, z, bias)` -> fused register-unpack + dot-product for Q4PackedLinear
  - `triton_q4_moe_gemv(x, top_k_idx, gu_q, gu_s, gu_z, ...)` -> single-grid fused gather+unpack+dot
    across all N*K active experts with ZERO `index_select` copies and ZERO HBM dequant buffers!
"""

from __future__ import annotations

from typing import Optional

import torch

HAS_TRITON = False
try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    triton = None
    tl = None


if HAS_TRITON:
    @triton.jit
    def _q4_matvec_kernel(
        X_ptr,       # (N, K) bf16/fp16
        Q_ptr,       # (M, K//2) uint8
        S_ptr,       # (M, K//64) fp16
        Z_ptr,       # (M, K//64) fp16
        Out_ptr,     # (N, M) bf16/fp16
        M, K,
        stride_xn, stride_xk,
        stride_qm, stride_qk,
        stride_sm, stride_sg,
        stride_on, stride_om,
        BLOCK_M: tl.constexpr,
    ):
        """
        Fused W4A16 matvec for group_size=64:
          - Each program computes BLOCK_M output rows for 1 token `n`.
          - Iterates over K in groups of 64 (32 packed uint8 bytes = 64 weights = 1 scale/zero!).
          - Zero HBM dequantized weight writes!
        """
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M

        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        offs_b = tl.arange(0, 32)  # 32 packed bytes = 64 weights (1 group of 64)
        n_groups = K // 64

        for g in range(n_groups):
            # Load scale & zero for this group (BLOCK_M,)
            s = tl.load(S_ptr + offs_m * stride_sm + g * stride_sg, mask=mask_m, other=0.0).to(tl.float32)
            z = tl.load(Z_ptr + offs_m * stride_sm + g * stride_sg, mask=mask_m, other=0.0).to(tl.float32)

            # Load 32 packed bytes per row: (BLOCK_M, 32)
            q_ptrs = Q_ptr + offs_m[:, None] * stride_qm + (g * 32 + offs_b[None, :]) * stride_qk
            packed = tl.load(q_ptrs, mask=mask_m[:, None], other=0)

            # Unpack low & high nibbles in registers -> exact interleaved even/odd positions!
            q_lo = (packed & 0x0F).to(tl.float32) * s[:, None] + z[:, None]
            q_hi = ((packed >> 4) & 0x0F).to(tl.float32) * s[:, None] + z[:, None]

            # Load matching even/odd activation elements: x[n, g*64 + 2*b] and x[n, g*64 + 2*b + 1]
            x_even = tl.load(X_ptr + pid_n * stride_xn + (g * 64 + 2 * offs_b) * stride_xk).to(tl.float32)
            x_odd = tl.load(X_ptr + pid_n * stride_xn + (g * 64 + 2 * offs_b + 1) * stride_xk).to(tl.float32)

            acc += tl.sum(q_lo * x_even[None, :] + q_hi * x_odd[None, :], axis=1)

        out_ptrs = Out_ptr + pid_n * stride_on + offs_m * stride_om
        tl.store(out_ptrs, acc.to(Out_ptr.dtype.element_ty), mask=mask_m)


    @triton.jit
    def _q4_moe_expert_matvec_kernel(
        X_ptr,        # (NK, K) bf16/fp16 (one input row per (token, expert_slot))
        E_idx_ptr,    # (NK,) int64/int32 expert id for each slot
        Q_ptr,        # (E, M, K//2) uint8
        S_ptr,        # (E, M, K//64) fp16
        Z_ptr,        # (E, M, K//64) fp16
        Out_ptr,      # (NK, M) bf16/fp16
        M, K,
        stride_xn, stride_xk,
        stride_qe, stride_qm, stride_qk,
        stride_se, stride_sm, stride_sg,
        stride_on, stride_om,
        BLOCK_M: tl.constexpr,
    ):
        """
        Single-launch fused gather + W4A16 dequant + dot-product across ALL N*K active experts!
          - Eliminates `index_select` copies AND intermediate dequantized weight buffers completely!
        """
        pid_m = tl.program_id(0)
        pid_nk = tl.program_id(1)
        eid = tl.load(E_idx_ptr + pid_nk)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M

        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        offs_b = tl.arange(0, 32)
        n_groups = K // 64
        q_base = Q_ptr + eid * stride_qe
        s_base = S_ptr + eid * stride_se
        z_base = Z_ptr + eid * stride_se

        for g in range(n_groups):
            s = tl.load(s_base + offs_m * stride_sm + g * stride_sg, mask=mask_m, other=0.0).to(tl.float32)
            z = tl.load(z_base + offs_m * stride_sm + g * stride_sg, mask=mask_m, other=0.0).to(tl.float32)
            packed = tl.load(q_base + offs_m[:, None] * stride_qm + (g * 32 + offs_b[None, :]) * stride_qk, mask=mask_m[:, None], other=0)
            q_lo = (packed & 0x0F).to(tl.float32) * s[:, None] + z[:, None]
            q_hi = ((packed >> 4) & 0x0F).to(tl.float32) * s[:, None] + z[:, None]
            x_even = tl.load(X_ptr + pid_nk * stride_xn + (g * 64 + 2 * offs_b) * stride_xk).to(tl.float32)
            x_odd = tl.load(X_ptr + pid_nk * stride_xn + (g * 64 + 2 * offs_b + 1) * stride_xk).to(tl.float32)
            acc += tl.sum(q_lo * x_even[None, :] + q_hi * x_odd[None, :], axis=1)

        tl.store(Out_ptr + pid_nk * stride_on + offs_m * stride_om, acc.to(Out_ptr.dtype.element_ty), mask=mask_m)


def triton_q4_linear(
    x: torch.Tensor,
    q: torch.Tensor,
    s: torch.Tensor,
    z: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1]).contiguous()
    N, K = x2d.shape
    M = q.shape[0]
    out = torch.empty((N, M), dtype=x.dtype, device=x.device)
    BLOCK_M = 32
    grid = (triton.cdiv(M, BLOCK_M), N)
    _q4_matvec_kernel[grid](
        x2d, q, s, z, out,
        M, K,
        x2d.stride(0), x2d.stride(1),
        q.stride(0), q.stride(1),
        s.stride(0), s.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=BLOCK_M,
        num_warps=4,
    )
    if bias is not None:
        out = out + bias
    return out.reshape(*orig_shape[:-1], M)


def triton_q4_moe_expert_gemv(
    x_nk: torch.Tensor,      # (NK, K)
    e_ids: torch.Tensor,     # (NK,)
    q: torch.Tensor,         # (E, M, K//2)
    s: torch.Tensor,         # (E, M, K//64)
    z: torch.Tensor,         # (E, M, K//64)
) -> torch.Tensor:
    x_nk = x_nk.contiguous()
    e_ids = e_ids.contiguous()
    NK, K = x_nk.shape
    M = q.shape[1]
    out = torch.empty((NK, M), dtype=x_nk.dtype, device=x_nk.device)
    BLOCK_M = 32
    grid = (triton.cdiv(M, BLOCK_M), NK)
    _q4_moe_expert_matvec_kernel[grid](
        x_nk, e_ids, q, s, z, out,
        M, K,
        x_nk.stride(0), x_nk.stride(1),
        q.stride(0), q.stride(1), q.stride(2),
        s.stride(0), s.stride(1), s.stride(2),
        out.stride(0), out.stride(1),
        BLOCK_M=BLOCK_M,
        num_warps=4,
    )
    return out
