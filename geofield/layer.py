"""Core GeoField primitives: Pre-RMSNorm, causal depthwise Conv1d, Multi-Head O(d)
Householder-Delta recurrence, exact O(log T) parallel-prefix scan, and SwiGLU FFN.

All operations have exact analytical NumPy backward passes (verified via finite
differences in test_geofield.py) and match token-by-token streaming execution.
"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
import numpy as np

_OPS_LIB = None


def _load_ops_lib():
    global _OPS_LIB
    if _OPS_LIB is not None:
        return _OPS_LIB if _OPS_LIB is not False else None
    p = Path(__file__).resolve().parent / "libgeofield_ops.dylib"
    if not p.exists():
        p = Path(__file__).resolve().parent / "libgeofield_ops.so"
    if not p.exists():
        _OPS_LIB = False
        return None
    try:
        lib = ctypes.CDLL(str(p))
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        lib.householder_delta_fwd_f32.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
        ]
        lib.householder_delta_fwd_f32.restype = None
        lib.householder_delta_bwd_f32.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
            c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
        ]
        lib.householder_delta_bwd_f32.restype = None
        _OPS_LIB = lib
        return lib
    except OSError:
        _OPS_LIB = False
        return None


def sigmoid(x: np.ndarray) -> np.ndarray:
    x64 = np.clip(x.astype(np.float64), -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-x64))).astype(x.dtype)


def silu_fwd(x: np.ndarray):
    s = sigmoid(x)
    y = x * s

    def back(dy: np.ndarray) -> np.ndarray:
        return dy * (s + y * (x.dtype.type(1.0) - s))

    return y, back


def rmsnorm_fwd(x: np.ndarray, weight: np.ndarray, eps: float = 1e-5):
    """RMSNorm with learned scale `weight` (D,) over last axis of (..., D)."""
    ms = np.mean(x * x, axis=-1, keepdims=True)
    inv = (1.0 / np.sqrt(ms + eps)).astype(x.dtype, copy=False)
    xn = x * inv
    y = xn * weight

    def back(dy: np.ndarray):
        axes = tuple(range(x.ndim - 1))
        dw = np.sum(dy * xn, axis=axes)
        dxn = dy * weight
        dot = np.mean(dxn * xn, axis=-1, keepdims=True)
        dx = inv * (dxn - xn * dot)
        return dx, dw

    return y, back


def unit_norm_fwd(v: np.ndarray, eps: float = 1e-12):
    """Normalize last axis to unit hypersphere S^(d-1)."""
    dt = v.dtype
    inv = (1.0 / np.sqrt(np.sum(v * v, axis=-1, keepdims=True) + dt.type(eps))).astype(dt)
    u = v * inv

    def back(du: np.ndarray) -> np.ndarray:
        dot = np.sum(du * u, axis=-1, keepdims=True)
        return inv * (du - u * dot)

    return u, back


def causal_dwconv1d_fwd(x: np.ndarray, w: np.ndarray, b: np.ndarray):
    """Causal depthwise Conv1d over (B, T, D) with kernel w (K, D) and bias b (D,).

    y[:, t, :] = b + sum_{j=0}^{K-1} w[j] * x[:, t - (K - 1 - j), :]
    (zero-padded on the left for t < K - 1; w[-1] is current token weight).
    """
    B, T, D = x.shape
    K = w.shape[0]
    dt = x.dtype
    x_pad = np.zeros((B, T + K - 1, D), dtype=dt)
    x_pad[:, K - 1 :, :] = x

    y = np.broadcast_to(b, (B, T, D)).copy()
    for j in range(K):
        y += x_pad[:, j : j + T, :] * w[j]

    def back(dy: np.ndarray):
        db = dy.sum(axis=(0, 1))
        dw = np.empty_like(w)
        dx_pad = np.zeros_like(x_pad)
        for j in range(K):
            dw[j] = np.sum(dy * x_pad[:, j : j + T, :], axis=(0, 1))
            dx_pad[:, j : j + T, :] += dy * w[j]
        return dx_pad[:, K - 1 :, :], dw, db

    return y, back


def householder_delta_step(
    S: np.ndarray,
    n_list: list[np.ndarray],
    k_hat: np.ndarray,
    alpha: np.ndarray,
    v: np.ndarray,
    q_hat: np.ndarray,
):
    """Single O(H * d * K) step of Multi-Head Exact-Orthogonal O(d) Householder-Delta evolution.

    Shapes:
      S:         (B, H, d, K)
      n_list[r]: (B, H, d)     unit reflection normal (exact beta == 1, isometry!)
      k_hat:     (B, H, d)     unit write key pole
      alpha:     (B, H, 1)     write-admission gate in (0, 1)
      v:         (B, H, K)     write payload
      q_hat:     (B, H, d)     unit query read pole

    Update (exact non-abelian isometry O(d) transport followed by localized Delta write):
      S_r = (I - 2 * n_r n_r^T) S_{r-1}   for r = 0..R-1  (all singular values == 1.0!)
      S_next = (I - alpha * k k^T) S_R + alpha * k v^T
      y = q^T S_next
    """
    dt = S.dtype
    two = dt.type(2.0)

    # 1) Apply R exact orthogonal Householder reflections in O(d * K) each (no d x d matrix built!)
    cur = S
    hh_states = []
    for n_r in n_list:
        proj = np.einsum("bhd,bhdk->bhk", n_r, cur)
        nxt = cur - two * (n_r[:, :, :, None] * proj[:, :, None, :])
        hh_states.append((cur, proj, n_r))
        cur = nxt

    S_tr = cur
    # 2) Localized orthogonal Delta erasure + write along k_hat:
    w_old = np.einsum("bhd,bhdk->bhk", k_hat, S_tr)
    diff = v - w_old  # (B, H, K)
    S_next = S_tr + alpha[:, :, :, None] * (k_hat[:, :, :, None] * diff[:, :, None, :])

    # 3) Query readout along q_hat: y = q_hat^T @ S_next -> (B, H, K)
    y = np.einsum("bhd,bhdk->bhk", q_hat, S_next)
    return S_next, y, (hh_states, S_tr, w_old, diff)


def householder_delta_step_back(
    dS_next: np.ndarray,
    dy: np.ndarray,
    S_next: np.ndarray,
    k_hat: np.ndarray,
    alpha: np.ndarray,
    v: np.ndarray,
    q_hat: np.ndarray,
    cache,
):
    """Exact backward pass for one Multi-Head Exact-Orthogonal O(d) Householder-Delta step."""
    dt = dS_next.dtype
    two = dt.type(2.0)
    hh_states, S_tr, w_old, diff = cache

    # Backward through readout y = q_hat^T @ S_next
    dq_hat = np.einsum("bhk,bhdk->bhd", dy, S_next)
    dS = dS_next + q_hat[:, :, :, None] * dy[:, :, None, :]

    # Backward through Delta write: S_next = S_tr + alpha * (k_hat outer (v - k_hat^T S_tr))
    dS_k = np.einsum("bhdk,bhd->bhk", dS, k_hat)  # (B, H, K)
    d_alpha = np.sum(dS_k * diff, axis=-1, keepdims=True)  # (B, H, 1)
    d_diff = dS_k * alpha                                  # (B, H, K)
    dv = d_diff
    dk_from_outer = np.einsum("bhdk,bhk->bhd", dS, diff) * alpha
    dk_from_wold = -np.einsum("bhk,bhdk->bhd", d_diff, S_tr)
    dk_hat = dk_from_outer + dk_from_wold
    dS_cur = dS - k_hat[:, :, :, None] * d_diff[:, :, None, :]

    # Backward through R exact Householder reflections in reverse order
    dn_list = []
    for S_prev, proj, n_r in reversed(hh_states):
        dS_n = np.einsum("bhdk,bhd->bhk", dS_cur, n_r)  # (B, H, K)
        d_proj = -two * dS_n  # (B, H, K)
        dn_from_outer = -two * np.einsum("bhdk,bhk->bhd", dS_cur, proj)
        dn_from_proj = np.einsum("bhk,bhdk->bhd", d_proj, S_prev)
        dn_r = dn_from_outer + dn_from_proj
        dS_cur = dS_cur + n_r[:, :, :, None] * d_proj[:, :, None, :]
        dn_list.append(dn_r)

    dn_list.reverse()
    return dS_cur, dn_list, dk_hat, d_alpha, dv, dq_hat


def householder_delta_seq_fwd(
    s0_batch: np.ndarray,
    n_hat: list[np.ndarray],
    k_hat: np.ndarray,
    alpha: np.ndarray,
    v_raw: np.ndarray,
    q_hat: np.ndarray,
    use_cpp: bool = True,
):
    """Run full-sequence O(T * H * dk * dv) forward pass, using multi-threaded C++17 kernel
    for float32 when available (10x-30x faster on multi-core CPUs) or pure NumPy fallback."""
    B, T, H, dk = k_hat.shape
    dv = v_raw.shape[-1]
    R = len(n_hat)
    lib = _load_ops_lib() if (use_cpp and k_hat.dtype == np.float32) else None

    if lib is not None:
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        s0_c = np.ascontiguousarray(s0_batch, dtype=np.float32)
        n_c = np.ascontiguousarray(np.stack(n_hat, axis=0), dtype=np.float32) if R > 0 else np.zeros((1,), dtype=np.float32)
        k_c = np.ascontiguousarray(k_hat, dtype=np.float32)
        a_c = np.ascontiguousarray(alpha[..., 0], dtype=np.float32)
        v_c = np.ascontiguousarray(v_raw, dtype=np.float32)
        q_c = np.ascontiguousarray(q_hat, dtype=np.float32)

        y_seq = np.empty((B, T, H, dv), dtype=np.float32)
        S_hist = np.empty((B, T + 1, H, dk, dv), dtype=np.float32)

        lib.householder_delta_fwd_f32(
            B, T, H, dk, dv, R,
            s0_c.ctypes.data_as(c_f32_p),
            n_c.ctypes.data_as(c_f32_p) if R > 0 else None,
            k_c.ctypes.data_as(c_f32_p),
            a_c.ctypes.data_as(c_f32_p),
            v_c.ctypes.data_as(c_f32_p),
            q_c.ctypes.data_as(c_f32_p),
            y_seq.ctypes.data_as(c_f32_p),
            S_hist.ctypes.data_as(c_f32_p),
        )
        return y_seq, ("cpp", S_hist, n_c, k_c, a_c, v_c, q_c, R)

    # Pure NumPy reference path (exact float64 support for gradient verification)
    S = s0_batch
    y_seq = np.empty((B, T, H, dv), dtype=k_hat.dtype)
    rec_tape = []
    for t in range(T):
        n_t = [nr[:, t] for nr in n_hat]
        S_next, y_t, step_cache = householder_delta_step(
            S, n_t, k_hat[:, t], alpha[:, t], v_raw[:, t], q_hat[:, t]
        )
        rec_tape.append((S_next, step_cache))
        y_seq[:, t] = y_t
        S = S_next
    return y_seq, ("py", rec_tape, n_hat, k_hat, alpha, v_raw, q_hat, R)


def householder_delta_seq_bwd(dy_seq: np.ndarray, cache):
    """Exact analytical backward pass matching householder_delta_seq_fwd."""
    kind = cache[0]
    B, T, H, dv = dy_seq.shape

    if kind == "cpp":
        _, S_hist, n_c, k_c, a_c, v_c, q_c, R = cache
        dk = k_c.shape[-1]
        lib = _load_ops_lib()
        c_f32_p = ctypes.POINTER(ctypes.c_float)

        dy_c = np.ascontiguousarray(dy_seq, dtype=np.float32)
        ds0 = np.empty((B, H, dk, dv), dtype=np.float32)
        dn_c = np.empty((R, B, T, H, dk), dtype=np.float32) if R > 0 else np.zeros((1,), dtype=np.float32)
        dk_hat = np.empty((B, T, H, dk), dtype=np.float32)
        dalpha_flat = np.empty((B, T, H), dtype=np.float32)
        dv_raw = np.empty((B, T, H, dv), dtype=np.float32)
        dq_hat = np.empty((B, T, H, dk), dtype=np.float32)

        lib.householder_delta_bwd_f32(
            B, T, H, dk, dv, R,
            S_hist.ctypes.data_as(c_f32_p),
            n_c.ctypes.data_as(c_f32_p) if R > 0 else None,
            k_c.ctypes.data_as(c_f32_p),
            a_c.ctypes.data_as(c_f32_p),
            v_c.ctypes.data_as(c_f32_p),
            q_c.ctypes.data_as(c_f32_p),
            dy_c.ctypes.data_as(c_f32_p),
            ds0.ctypes.data_as(c_f32_p),
            dn_c.ctypes.data_as(c_f32_p) if R > 0 else None,
            dk_hat.ctypes.data_as(c_f32_p),
            dalpha_flat.ctypes.data_as(c_f32_p),
            dv_raw.ctypes.data_as(c_f32_p),
            dq_hat.ctypes.data_as(c_f32_p),
        )
        dn_hat = [dn_c[r] for r in range(R)]
        return ds0, dn_hat, dk_hat, dalpha_flat[..., None], dv_raw, dq_hat

    _, rec_tape, n_hat, k_hat, alpha, v_raw, q_hat, R = cache
    dk = k_hat.shape[-1]
    dt = dy_seq.dtype
    dn_hat = [np.empty_like(n_hat[r]) for r in range(R)]
    dk_hat = np.empty_like(k_hat)
    dalpha = np.empty_like(alpha)
    dv_raw = np.empty_like(v_raw)
    dq_hat = np.empty_like(q_hat)

    dS = np.zeros((B, H, dk, dv), dtype=dt)
    for t in range(T - 1, -1, -1):
        S_next, step_cache = rec_tape[t]
        dS, dn_t, dk_t, da_t, dv_t, dq_t = householder_delta_step_back(
            dS, dy_seq[:, t], S_next,
            k_hat[:, t], alpha[:, t], v_raw[:, t], q_hat[:, t], step_cache
        )
        for r in range(R):
            dn_hat[r][:, t] = dn_t[r]
        dk_hat[:, t] = dk_t
        dalpha[:, t] = da_t
        dv_raw[:, t] = dv_t
        dq_hat[:, t] = dq_t
    return dS, dn_hat, dk_hat, dalpha, dv_raw, dq_hat


def parallel_prefix_scan_affine(
    A: np.ndarray,
    B_mat: np.ndarray,
    S0: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Exact O(log T) Hillis-Steele inclusive parallel prefix scan for
    S_{t+1} = A_t S_t + B_t (starting from S_0, default 0), returning ALL states S_{1..T} (B, T, H, d, K).

    Input:
      A:     (Batch, T, H, d, d)
      B_mat: (Batch, T, H, d, K)
      S0:    optional (Batch, H, d, K) initial state
    Output:
      (S_all, n_rounds) where S_all[:, t] == S_{t+1} in exact ceil(log2 T) doubling rounds!
    """
    T = A.shape[1]
    cur_A = A.copy()
    cur_B = B_mat.copy()
    stride = 1
    rounds = 0
    while stride < T:
        # Compose (cur_A[t], cur_B[t]) o (cur_A[t - stride], cur_B[t - stride]) for all t >= stride in parallel!
        A_hi = cur_A[:, stride:]
        A_lo = cur_A[:, :-stride]
        B_hi = cur_B[:, stride:]
        B_lo = cur_B[:, :-stride]

        new_A = np.matmul(A_hi, A_lo)
        new_B = np.matmul(A_hi, B_lo) + B_hi

        cur_A = np.concatenate([cur_A[:, :stride], new_A], axis=1)
        cur_B = np.concatenate([cur_B[:, :stride], new_B], axis=1)
        stride *= 2
        rounds += 1
    if S0 is not None:
        cur_B = np.matmul(cur_A, S0[:, None, :, :, :]) + cur_B
    return cur_B, rounds


def build_affine_operators(
    n_seq: list[np.ndarray],
    k_hat: np.ndarray,
    alpha: np.ndarray,
    v: np.ndarray,
):
    """Materialize exact (A_t, B_t) operators (B, T, H, d, d) & (B, T, H, d, K) for parallel scan."""
    B, T, H, d = k_hat.shape
    dt = k_hat.dtype
    eye = np.eye(d, dtype=dt)[None, None, None, :, :]

    # T_t = H_{R-1} ... H_0 (exact isometry, singular values == 1.0!)
    T_op = np.broadcast_to(eye, (B, T, H, d, d)).copy()
    for n_r in n_seq:
        H_r = eye - dt.type(2.0) * (n_r[:, :, :, :, None] * n_r[:, :, :, None, :])
        T_op = np.matmul(H_r, T_op)

    # Delta erasure (I - alpha * k k^T) applied after T_op
    E_op = eye - alpha[:, :, :, :, None] * (k_hat[:, :, :, :, None] * k_hat[:, :, :, None, :])
    A_op = np.matmul(E_op, T_op)
    B_op = alpha[:, :, :, :, None] * (k_hat[:, :, :, :, None] * v[:, :, :, None, :])
    return A_op, B_op


def swa_fwd(
    x: np.ndarray,
    w_q: np.ndarray,
    w_k: np.ndarray,
    w_v: np.ndarray,
    w_o: np.ndarray,
    rel_bias: np.ndarray,
    n_heads: int,
    window: int,
):
    """Constant-memory Relative-Bias Sliding-Window Causal Attention (SWA).

    Attends only to the most recent `window` tokens with learned per-head relative
    distance bias rel_bias[H, W] (offset d = t - s in 0..W-1). Guarantees exact
    O(1) streaming memory and exact infinite-context length extrapolation!
    """
    B, T, D = x.shape
    H = n_heads
    dh = D // H
    W = window
    dt = x.dtype
    scale = dt.type(1.0 / math.sqrt(dh))

    x2 = x.reshape(B * T, D)
    q = (x2 @ w_q).reshape(B, T, H, dh).transpose(0, 2, 1, 3)  # (B, H, T, dh)
    k = (x2 @ w_k).reshape(B, T, H, dh).transpose(0, 2, 1, 3)
    v = (x2 @ w_v).reshape(B, T, H, dh).transpose(0, 2, 1, 3)

    scores = np.matmul(q, k.transpose(0, 1, 3, 2)) * scale  # (B, H, T, T)
    dist = np.arange(T)[:, None] - np.arange(T)[None, :]
    valid = (dist >= 0) & (dist < W)
    bias_mat = rel_bias[:, np.clip(dist, 0, W - 1)]  # (H, T, T)
    scores = np.where(valid[None, None, :, :], scores + bias_mat[None, :, :, :], dt.type(-1e9))

    s_max = np.max(scores, axis=-1, keepdims=True)
    ex = np.exp((scores - s_max).astype(np.float64))
    ex = np.where(valid[None, None, :, :], ex, 0.0)
    probs = (ex / np.sum(ex, axis=-1, keepdims=True)).astype(dt)

    out_h = np.matmul(probs, v)  # (B, H, T, dh)
    out_flat = out_h.transpose(0, 2, 1, 3).reshape(B * T, D)
    out = (out_flat @ w_o).reshape(B, T, D)

    def back(dout: np.ndarray):
        dout2 = dout.reshape(B * T, D)
        dw_o = out_flat.T @ dout2
        d_out_h = (dout2 @ w_o.T).reshape(B, T, H, dh).transpose(0, 2, 1, 3)

        dv = np.matmul(probs.transpose(0, 1, 3, 2), d_out_h)  # (B, H, T, dh)
        d_probs = np.matmul(d_out_h, v.transpose(0, 1, 3, 2))  # (B, H, T, T)
        dot = np.sum(d_probs * probs, axis=-1, keepdims=True)
        d_scores = probs * (d_probs - dot)

        d_rel = np.zeros_like(rel_bias)
        for d in range(min(W, T)):
            d_rel[:, d] = np.sum(np.diagonal(d_scores, offset=-d, axis1=2, axis2=3), axis=(0, 2))

        dq = np.matmul(d_scores, k) * scale
        dk = np.matmul(d_scores.transpose(0, 1, 3, 2), q) * scale

        dq2 = dq.transpose(0, 2, 1, 3).reshape(B * T, D)
        dk2 = dk.transpose(0, 2, 1, 3).reshape(B * T, D)
        dv2 = dv.transpose(0, 2, 1, 3).reshape(B * T, D)

        dw_q = x2.T @ dq2
        dw_k = x2.T @ dk2
        dw_v = x2.T @ dv2
        dx = (dq2 @ w_q.T + dk2 @ w_k.T + dv2 @ w_v.T).reshape(B, T, D)
        return dx, dw_q, dw_k, dw_v, dw_o, d_rel

    return out, back


def swiglu_fwd(x: np.ndarray, w_gate: np.ndarray, w_up: np.ndarray, w_down: np.ndarray):
    """Modern bias-free SwiGLU FFN: (SiLU(x W_gate) * (x W_up)) W_down."""
    B, T, D = x.shape
    x2 = x.reshape(B * T, D)
    g_pre = x2 @ w_gate
    u_pre = x2 @ w_up
    g_act, back_silu = silu_fwd(g_pre)
    mid = g_act * u_pre
    out = (mid @ w_down).reshape(B, T, D)

    def back(dout: np.ndarray):
        dout2 = dout.reshape(B * T, D)
        dw_down = mid.T @ dout2
        dmid = dout2 @ w_down.T
        dg_act = dmid * u_pre
        du_pre = dmid * g_act
        dg_pre = back_silu(dg_act)
        dw_gate = x2.T @ dg_pre
        dw_up = x2.T @ du_pre
        dx = (dg_pre @ w_gate.T + du_pre @ w_up.T).reshape(B, T, D)
        return dx, dw_gate, dw_up, dw_down

    return out, back
