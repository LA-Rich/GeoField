"""GeoFieldLM: Stackable Multi-Head O(d) Orthogonal-Delta Sequence & Language Model.

Supports:
  - Sequence training with exact analytical backpropagation (O(T * H * d * K) time)
  - Exact O(log T) parallel-prefix inference mode (use_parallel_scan=True)
  - True O(1)-memory token-by-token streaming inference (`init_state`, `step`, `generate`)
  - Clean single-file checkpoint serialization (`save_checkpoint`, `load_checkpoint`)
  - Built-in ablation `n_householder=0` (pure DeltaNet without O(d) transport)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import numpy as np

from .layer import (
    build_affine_operators,
    causal_dwconv1d_fwd,
    householder_delta_seq_bwd,
    householder_delta_seq_fwd,
    householder_delta_step,
    parallel_prefix_scan_affine,
    rmsnorm_fwd,
    sigmoid,
    silu_fwd,
    swa_fwd,
    swiglu_fwd,
    unit_norm_fwd,
)


@dataclass
class GeoFieldConfig:
    vocab_size: int
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    d_key: int = 4
    d_val: int = 8
    n_householder: int = 2      # 2 = full non-abelian O(d); 0 = pure DeltaNet ablation
    conv_kernel: int = 4        # 0 or 1 disables causal depthwise conv
    d_ff: int = 128
    n_classes: int = 0          # 0 means n_classes = vocab_size (autoregressive LM)
    tie_embeddings: bool = False
    learn_init_state: bool = True
    use_out_gate: bool = False
    rot_init: float = -3.0      # initial logit for Householder pair amplitude (-3 = near-identity; +1 = active rotor)
    alpha_init: float = -3.0    # initial logit for Delta write gate
    swa_every: int = 0          # 0 = pure GeoField; e.g. 3 or 4 = every k-th layer is constant-memory SWA (GeoField-H)
    swa_window: int = 64        # sliding window size W for SWA layers (constant O(1) ring-buffer memory!)
    dtype: str = "float32"

    def is_swa_layer(self, layer_idx: int) -> bool:
        return self.swa_every > 0 and ((layer_idx + 1) % self.swa_every == 0)

    def out_dim(self) -> int:
        return self.vocab_size if self.n_classes <= 0 else self.n_classes


def count_params(params: dict[str, np.ndarray]) -> int:
    return int(sum(v.size for v in params.values()))


class AdamW:
    """AdamW optimizer with decoupled weight decay and optional global gradient clipping."""

    def __init__(self, params: dict[str, np.ndarray], weight_decay: float = 0.01, grad_clip: float = 1.0):
        self.m = {k: np.zeros_like(v, dtype=np.float32) for k, v in params.items()}
        self.v = {k: np.zeros_like(v, dtype=np.float32) for k, v in params.items()}
        self.t = 0
        self.weight_decay = weight_decay
        self.grad_clip = grad_clip

    def update(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray], lr: float):
        self.t += 1
        if self.grad_clip > 0.0:
            sq = sum(float(np.sum(g.astype(np.float64) ** 2)) for g in grads.values())
            gnorm = math.sqrt(sq)
            if gnorm > self.grad_clip:
                scale_c = self.grad_clip / (gnorm + 1e-8)
                grads = {k: (v * scale_c).astype(v.dtype, copy=False) for k, v in grads.items()}

        b1, b2 = 0.9, 0.999
        step_scale = lr * math.sqrt(1.0 - b2**self.t) / (1.0 - b1**self.t)
        for k, g in grads.items():
            g32 = g.astype(np.float32, copy=False)
            self.m[k] = b1 * self.m[k] + (1.0 - b1) * g32
            self.v[k] = b2 * self.v[k] + (1.0 - b2) * (g32 * g32)
            # Decoupled weight decay on 2D projection matrices only (not norms/biases/embeddings)
            if self.weight_decay > 0.0 and params[k].ndim == 2 and k != "emb":
                params[k] *= params[k].dtype.type(1.0 - lr * self.weight_decay)
            upd = step_scale * self.m[k] / (np.sqrt(self.v[k]) + 1e-8)
            params[k] -= upd.astype(params[k].dtype, copy=False)


class GeoFieldLM:
    """Stackable Multi-Head O(d) Orthogonal-Delta Geometric Language & Reasoning Model."""

    def __init__(self, cfg: GeoFieldConfig):
        self.cfg = cfg
        self.dtype = np.dtype(cfg.dtype)
        # Per-head projection output width:
        #   For R Householder reflections grouped into P = R // 2 exact orthogonal pairs
        #   (each pair: p1 (dk), p2 (dk), g_rot (1) -> n1 = unit(p1), n2 = unit(n1 + 2*sigmoid(g)*p2))
        #   plus optional odd reflection (dk) if R is odd:
        #   R * d_key + (R // 2) + d_key (key) + 1 (alpha logit) + d_val (val) + d_key (query)
        R = cfg.n_householder
        self.n_pairs = R // 2
        self.has_odd_hh = (R % 2) == 1
        self.head_proj_dim = R * cfg.d_key + self.n_pairs + 2 * cfg.d_key + 1 + cfg.d_val
        self.total_proj_dim = cfg.n_heads * self.head_proj_dim

    def init_params(self, seed: int = 0) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        c = self.cfg
        dt = self.dtype
        D = c.d_model
        H, dk, dv, R = c.n_heads, c.d_key, c.d_val, c.n_householder
        out_c = c.out_dim()

        p: dict[str, np.ndarray] = {
            "emb": (rng.standard_normal((c.vocab_size, D)) * (1.0 / math.sqrt(D))).astype(dt),
            "norm_f": np.ones(D, dtype=dt),
            "b_out": np.zeros(out_c, dtype=dt),
        }
        if not (c.tie_embeddings and out_c == c.vocab_size):
            p["w_out"] = (rng.standard_normal((D, out_c)) * math.sqrt(1.0 / D)).astype(dt)

        res_scale = 1.0 / math.sqrt(2.0 * max(c.n_layers, 1))
        for l in range(c.n_layers):
            pre = f"l{l}_"
            p[pre + "norm1"] = np.ones(D, dtype=dt)

            if c.is_swa_layer(l):
                assert D % H == 0, f"d_model ({D}) must be divisible by n_heads ({H}) for SWA layers"
                s_d = math.sqrt(1.0 / D)
                p[pre + "w_q"] = (rng.standard_normal((D, D)) * s_d).astype(dt)
                p[pre + "w_k"] = (rng.standard_normal((D, D)) * s_d).astype(dt)
                p[pre + "w_v"] = (rng.standard_normal((D, D)) * s_d).astype(dt)
                p[pre + "w_o"] = (rng.standard_normal((D, D)) * s_d * res_scale).astype(dt)
                # ALiBi-like geometric slope initialization for relative distance bias (H, W)
                slopes = np.array([2.0 ** (-8.0 * (h + 1) / H) for h in range(H)], dtype=np.float64)
                dists = np.arange(c.swa_window, dtype=np.float64)
                p[pre + "rel_bias"] = (-slopes[:, None] * dists[None, :]).astype(dt)
            else:
                if c.conv_kernel > 1:
                    cw = (rng.standard_normal((c.conv_kernel, D)) * math.sqrt(1.0 / c.conv_kernel)).astype(dt)
                    p[pre + "conv_w"] = cw
                    p[pre + "conv_b"] = np.zeros(D, dtype=dt)
                    p[pre + "conv_scale"] = np.full(D, 0.05, dtype=dt)

                w_proj = (rng.standard_normal((D, H, self.head_proj_dim)) * math.sqrt(1.0 / D)).astype(dt)
                b_proj = np.zeros((H, self.head_proj_dim), dtype=dt)
                if self.n_pairs > 0:
                    off_g = R * dk
                    b_proj[:, off_g : off_g + self.n_pairs] = dt.type(c.rot_init)
                p[pre + "w_proj"] = w_proj.reshape(D, self.total_proj_dim)
                off_alpha = R * dk + self.n_pairs + dk
                b_proj[:, off_alpha] = dt.type(c.alpha_init)
                p[pre + "b_proj"] = b_proj.reshape(-1)

                if c.use_out_gate:
                    p[pre + "w_ogate"] = (rng.standard_normal((D, H * dv)) * math.sqrt(1.0 / D)).astype(dt)
                    p[pre + "b_ogate"] = np.ones(H * dv, dtype=dt)

                p[pre + "w_o"] = (rng.standard_normal((H * dv, D)) * math.sqrt(1.0 / (H * dv)) * res_scale).astype(dt)
                if c.learn_init_state:
                    s0_sc = 1.0 if c.rot_init > 0.0 else 0.5
                    p[pre + "s0"] = (rng.standard_normal((H, dk, dv)) * s0_sc).astype(dt)

            # SwiGLU FFN
            p[pre + "norm2"] = np.ones(D, dtype=dt)
            p[pre + "w_gate"] = (rng.standard_normal((D, c.d_ff)) * math.sqrt(1.0 / D)).astype(dt)
            p[pre + "w_up"] = (rng.standard_normal((D, c.d_ff)) * math.sqrt(1.0 / D)).astype(dt)
            p[pre + "w_down"] = (rng.standard_normal((c.d_ff, D)) * math.sqrt(1.0 / c.d_ff) * res_scale).astype(dt)
        return p

    def _slice_head_proj(self, proj_h: np.ndarray):
        """Split (..., H, head_proj_dim) into raw (p_list, g_list, k, a, v, q)."""
        c = self.cfg
        R, dk, dv = c.n_householder, c.d_key, c.d_val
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
        a_raw = proj_h[..., off : off + 1]; off += 1
        v_raw = proj_h[..., off : off + dv]; off += dv
        q_raw = proj_h[..., off : off + dk]; off += dk
        return p_raw, g_raw, k_raw, a_raw, v_raw, q_raw

    def _build_normals(self, p_raw: list[np.ndarray], g_raw: list[np.ndarray]):
        """Map raw (p_raw, g_raw) -> exact unit Householder normals n_hat (exact isometries!).

        Each pair uses bounded smooth rotation amplitude gamma = sigmoid(g) in (0, 1):
          n1 = unit(p1),   n2 = unit(n1 + 2 * gamma * p2)
        so gamma -> 0 collapses n2 -> n1 -> exact Identity H2 H1 = I while keeping all
        singular values identically 1.0 everywhere.
        """
        dt = self.dtype
        two = dt.type(2.0)
        n_hat = []
        pair_caches = []
        for idx in range(self.n_pairs):
            p1, p2, g = p_raw[2 * idx], p_raw[2 * idx + 1], g_raw[idx]
            n1, back_n1 = unit_norm_fwd(p1)
            gamma = sigmoid(g)
            z2 = n1 + (two * gamma) * p2
            n2, back_n2 = unit_norm_fwd(z2)
            n_hat.append(n1)
            n_hat.append(n2)
            pair_caches.append((back_n1, back_n2, gamma, p2))
        odd_back = None
        if self.has_odd_hh:
            n_odd, odd_back = unit_norm_fwd(p_raw[-1])
            n_hat.append(n_odd)
        return n_hat, pair_caches, odd_back

    def forward(
        self,
        params: dict[str, np.ndarray],
        tokens: np.ndarray,
        all_positions: bool = True,
        use_parallel_scan: bool = False,
    ):
        """Run full sequence forward (+ analytical backward when use_parallel_scan=False)."""
        c = self.cfg
        B, T = tokens.shape
        D, H, dk, dv, R = c.d_model, c.n_heads, c.d_key, c.d_val, c.n_householder
        dt = self.dtype

        x = params["emb"][tokens]  # (B, T, D)
        layer_tapes = []

        for l in range(c.n_layers):
            pre = f"l{l}_"
            x_n1, back_n1 = rmsnorm_fwd(x, params[pre + "norm1"])

            if c.is_swa_layer(l):
                # --- Constant-Memory Sliding-Window Attention Sub-block ---
                swa_out, back_swa = swa_fwd(
                    x_n1,
                    params[pre + "w_q"],
                    params[pre + "w_k"],
                    params[pre + "w_v"],
                    params[pre + "w_o"],
                    params[pre + "rel_bias"],
                    n_heads=H,
                    window=c.swa_window,
                )
                x = x + swa_out

                x_n2, back_n2 = rmsnorm_fwd(x, params[pre + "norm2"])
                ff_out, back_ff = swiglu_fwd(
                    x_n2, params[pre + "w_gate"], params[pre + "w_up"], params[pre + "w_down"]
                )
                x = x + ff_out
                layer_tapes.append(("swa", pre, back_n1, back_swa, back_n2, back_ff))
            else:
                # --- Geometric O(d) Householder-Delta Sub-block ---
                if c.conv_kernel > 1:
                    x_conv, back_conv = causal_dwconv1d_fwd(x_n1, params[pre + "conv_w"], params[pre + "conv_b"])
                    x_cs, back_silu = silu_fwd(x_conv)
                    u = x_n1 + params[pre + "conv_scale"] * x_cs
                else:
                    back_conv = back_silu = x_cs = None
                    u = x_n1

                proj = (u.reshape(B * T, D) @ params[pre + "w_proj"] + params[pre + "b_proj"]).reshape(
                    B, T, H, self.head_proj_dim
                )
                p_raw, g_raw, k_raw, a_raw, v_raw, q_raw = self._slice_head_proj(proj)

                n_hat, pair_caches, odd_back = self._build_normals(p_raw, g_raw)
                k_hat, back_k = unit_norm_fwd(k_raw)
                alpha = sigmoid(a_raw)
                q_hat, back_q = unit_norm_fwd(q_raw)

                s0_batch = (
                    np.broadcast_to(params[pre + "s0"][None], (B, H, dk, dv)).copy()
                    if c.learn_init_state
                    else np.zeros((B, H, dk, dv), dtype=dt)
                )
                if use_parallel_scan:
                    A_op, B_op = build_affine_operators(n_hat, k_hat, alpha, v_raw)
                    S_all, _ = parallel_prefix_scan_affine(A_op, B_op, S0=s0_batch)
                    y_seq = np.einsum("bthd,bthdk->bthk", q_hat, S_all)
                    rec_tape = None
                else:
                    y_seq, rec_tape = householder_delta_seq_fwd(
                        s0_batch, n_hat, k_hat, alpha, v_raw, q_hat
                    )

                y_flat = y_seq.reshape(B * T, H * dv)
                if c.use_out_gate:
                    og_pre = x_n1.reshape(B * T, D) @ params[pre + "w_ogate"] + params[pre + "b_ogate"]
                    og_act, back_og = silu_fwd(og_pre)
                    y_gated = y_flat * og_act
                else:
                    og_act = back_og = None
                    y_gated = y_flat
                geo_out = (y_gated @ params[pre + "w_o"]).reshape(B, T, D)
                x = x + geo_out

                # --- SwiGLU FFN Sub-block ---
                x_n2, back_n2 = rmsnorm_fwd(x, params[pre + "norm2"])
                ff_out, back_ff = swiglu_fwd(
                    x_n2, params[pre + "w_gate"], params[pre + "w_up"], params[pre + "w_down"]
                )
                x = x + ff_out

                layer_tapes.append((
                    "geo", pre, x_n1, back_n1, back_conv, back_silu, x_cs, u,
                    n_hat, pair_caches, odd_back, k_hat, back_k, alpha, v_raw, q_hat, back_q,
                    rec_tape, y_flat, og_act, back_og, y_gated, back_n2, back_ff,
                ))

        # Final RMSNorm + Output head
        tied_out = c.tie_embeddings and (c.out_dim() == c.vocab_size)
        w_out = params["emb"].T if tied_out else params["w_out"]

        if all_positions:
            h_f, back_nf = rmsnorm_fwd(x, params["norm_f"])
            logits = (h_f.reshape(B * T, D) @ w_out + params["b_out"]).reshape(B, T, c.out_dim())
        else:
            h_f, back_nf = rmsnorm_fwd(x[:, -1, :], params["norm_f"])
            logits = h_f @ w_out + params["b_out"]

        if use_parallel_scan:
            return logits, None

        def backward(d_logits: np.ndarray) -> dict[str, np.ndarray]:
            d_logits = np.asarray(d_logits, dtype=dt)
            grads = {k: np.zeros_like(v) for k, v in params.items()}

            if all_positions:
                dl2 = d_logits.reshape(B * T, c.out_dim())
                grads["b_out"] += dl2.sum(axis=0)
                dw_out = h_f.reshape(B * T, D).T @ dl2
                dh_f = (dl2 @ w_out.T).reshape(B, T, D)
                dx, d_nf = back_nf(dh_f)
            else:
                grads["b_out"] += d_logits.sum(axis=0)
                dw_out = h_f.T @ d_logits
                dh_f = d_logits @ w_out.T
                dx_last, d_nf = back_nf(dh_f)
                dx = np.zeros((B, T, D), dtype=dt)
                dx[:, -1, :] = dx_last

            grads["norm_f"] += d_nf
            if tied_out:
                grads["emb"] += dw_out.T
            else:
                grads["w_out"] += dw_out

            for tape in reversed(layer_tapes):
                if tape[0] == "swa":
                    _, pre, back_n1, back_swa, back_n2, back_ff = tape
                    dx_n2, dwg, dwu, dwd = back_ff(dx)
                    grads[pre + "w_gate"] += dwg
                    grads[pre + "w_up"] += dwu
                    grads[pre + "w_down"] += dwd
                    dx_res, d_n2 = back_n2(dx_n2)
                    grads[pre + "norm2"] += d_n2
                    dx = dx + dx_res

                    dx_n1, dwq, dwk, dwv, dwo, drel = back_swa(dx)
                    grads[pre + "w_q"] += dwq
                    grads[pre + "w_k"] += dwk
                    grads[pre + "w_v"] += dwv
                    grads[pre + "w_o"] += dwo
                    grads[pre + "rel_bias"] += drel
                    dx_res1, d_n1 = back_n1(dx_n1)
                    grads[pre + "norm1"] += d_n1
                    dx = dx + dx_res1
                    continue

                (
                    _, pre, x_n1, back_n1, back_conv, back_silu, x_cs, u,
                    n_hat, pair_caches, odd_back, k_hat, back_k, alpha, v_raw, q_hat, back_q,
                    rec_tape, y_flat, og_act, back_og, y_gated, back_n2, back_ff,
                ) = tape
                # Backward SwiGLU FFN
                dx_n2, dwg, dwu, dwd = back_ff(dx)
                grads[pre + "w_gate"] += dwg
                grads[pre + "w_up"] += dwu
                grads[pre + "w_down"] += dwd
                dx_res, d_n2 = back_n2(dx_n2)
                grads[pre + "norm2"] += d_n2
                dx = dx + dx_res

                # Backward output projection + optional SiLU output gate
                dx2 = dx.reshape(B * T, D)
                grads[pre + "w_o"] += y_gated.T @ dx2
                dy_gated = dx2 @ params[pre + "w_o"].T
                if c.use_out_gate:
                    dy_flat = dy_gated * og_act
                    dog_pre = back_og(dy_gated * y_flat)
                    grads[pre + "b_ogate"] += dog_pre.sum(axis=0)
                    grads[pre + "w_ogate"] += x_n1.reshape(B * T, D).T @ dog_pre
                    dx_n1_og = (dog_pre @ params[pre + "w_ogate"].T).reshape(B, T, D)
                else:
                    dy_flat = dy_gated
                    dx_n1_og = None
                dy_seq = dy_flat.reshape(B, T, H, dv)

                # Backward Multi-Head O(d) Householder-Delta recurrence (C++17 multi-threaded or NumPy)
                dS, dn_hat, dk_hat, dalpha, dv_raw, dq_hat = householder_delta_seq_bwd(
                    dy_seq, rec_tape
                )

                if c.learn_init_state:
                    grads[pre + "s0"] += dS.sum(axis=0)

                # Pull back through exact orthogonal Householder pair map, unit_norm, and sigmoid
                two = dt.type(2.0)
                one = dt.type(1.0)
                dp_parts = []
                dg_parts = []
                for idx, (back_n1_p, back_n2_p, gamma, p2) in enumerate(pair_caches):
                    dn1_hh = dn_hat[2 * idx]
                    dn2_hh = dn_hat[2 * idx + 1]
                    dz2 = back_n2_p(dn2_hh)
                    dp1 = back_n1_p(dn1_hh + dz2)
                    dp2 = (two * gamma) * dz2
                    dgamma = two * np.sum(dz2 * p2, axis=-1, keepdims=True)
                    dg = dgamma * gamma * (one - gamma)
                    dp_parts.append(dp1)
                    dp_parts.append(dp2)
                    dg_parts.append(dg)
                if self.has_odd_hh:
                    dp_parts.append(odd_back(dn_hat[-1]))

                parts = dp_parts + dg_parts + [
                    back_k(dk_hat),
                    dalpha * alpha * (one - alpha),
                    dv_raw,
                    back_q(dq_hat),
                ]
                d_proj = np.concatenate(parts, axis=-1).reshape(B * T, self.total_proj_dim)

                grads[pre + "b_proj"] += d_proj.sum(axis=0)
                grads[pre + "w_proj"] += u.reshape(B * T, D).T @ d_proj
                du = (d_proj @ params[pre + "w_proj"].T).reshape(B, T, D)

                if c.conv_kernel > 1:
                    grads[pre + "conv_scale"] += np.sum(du * x_cs, axis=(0, 1))
                    dx_conv = back_silu(du * params[pre + "conv_scale"])
                    dx_n1_conv, dcw, dcb = back_conv(dx_conv)
                    grads[pre + "conv_w"] += dcw
                    grads[pre + "conv_b"] += dcb
                    dx_n1 = du + dx_n1_conv
                else:
                    dx_n1 = du

                if dx_n1_og is not None:
                    dx_n1 = dx_n1 + dx_n1_og

                dx_res1, d_n1 = back_n1(dx_n1)
                grads[pre + "norm1"] += d_n1
                dx = dx + dx_res1

            np.add.at(grads["emb"], tokens, dx)
            return grads

        return logits, backward

    # --- True O(1)-memory KV-free streaming inference! ---

    def init_state(
        self,
        params: dict[str, np.ndarray] | None = None,
        batch_size: int = 1,
    ) -> list[dict[str, np.ndarray]]:
        """Allocate fixed-size streaming state (constant O(1) memory regardless of context length!)."""
        c = self.cfg
        dt = self.dtype
        state = []
        for l in range(c.n_layers):
            if c.is_swa_layer(l):
                dh = c.d_model // c.n_heads
                W_prev = max(0, c.swa_window - 1)
                state.append({
                    "k_buf": np.zeros((batch_size, c.n_heads, W_prev, dh), dtype=dt),
                    "v_buf": np.zeros((batch_size, c.n_heads, W_prev, dh), dtype=dt),
                    "filled": 0,
                })
            else:
                if c.learn_init_state and params is not None and f"l{l}_s0" in params:
                    S0 = np.broadcast_to(params[f"l{l}_s0"][None], (batch_size, c.n_heads, c.d_key, c.d_val)).copy()
                else:
                    S0 = np.zeros((batch_size, c.n_heads, c.d_key, c.d_val), dtype=dt)
                st = {"S": S0}
                if c.conv_kernel > 1:
                    st["conv_buf"] = np.zeros((batch_size, c.conv_kernel - 1, c.d_model), dtype=dt)
                state.append(st)
        return state

    def step(
        self,
        params: dict[str, np.ndarray],
        token_ids: np.ndarray,
        state: list[dict[str, np.ndarray]],
    ) -> tuple[np.ndarray, list[dict[str, np.ndarray]]]:
        """Advance model by 1 token in constant O(1) memory (works for both pure GeoField & GeoField-H)."""
        c = self.cfg
        tok = np.asarray(token_ids, dtype=np.int64)
        B = len(tok)
        D, H, dk, dv = c.d_model, c.n_heads, c.d_key, c.d_val
        dt = self.dtype

        x = params["emb"][tok]  # (B, D)
        new_state = []

        for l in range(c.n_layers):
            pre = f"l{l}_"
            st = state[l]
            x_n1, _ = rmsnorm_fwd(x, params[pre + "norm1"])

            if c.is_swa_layer(l):
                dh = D // H
                W = c.swa_window
                q_t = (x_n1 @ params[pre + "w_q"]).reshape(B, H, dh)
                k_t = (x_n1 @ params[pre + "w_k"]).reshape(B, H, dh)
                v_t = (x_n1 @ params[pre + "w_v"]).reshape(B, H, dh)

                filled = int(st["filled"])
                k_buf = st["k_buf"]  # (B, H, W-1, dh)
                v_buf = st["v_buf"]
                if filled > 0:
                    k_win = np.concatenate([k_buf[:, :, W - 1 - filled :, :], k_t[:, :, None, :]], axis=2)
                    v_win = np.concatenate([v_buf[:, :, W - 1 - filled :, :], v_t[:, :, None, :]], axis=2)
                else:
                    k_win = k_t[:, :, None, :]
                    v_win = v_t[:, :, None, :]

                L_win = k_win.shape[2]
                scale = dt.type(1.0 / math.sqrt(dh))
                # Distance for k_win[j] is (L_win - 1 - j) -> rel_bias[:, L_win-1::-1]
                scores = np.einsum("bhd,bhld->bhl", q_t, k_win) * scale + params[pre + "rel_bias"][None, :, L_win - 1 :: -1]
                s64 = scores.astype(np.float64)
                s64 -= s64.max(axis=-1, keepdims=True)
                ex = np.exp(s64)
                pr = (ex / ex.sum(axis=-1, keepdims=True)).astype(dt)
                out_h = np.einsum("bhl,bhld->bhd", pr, v_win)
                swa_out = out_h.reshape(B, D) @ params[pre + "w_o"]
                x = x + swa_out

                x_n2, _ = rmsnorm_fwd(x, params[pre + "norm2"])
                ff_out, _ = swiglu_fwd(
                    x_n2[:, None, :], params[pre + "w_gate"], params[pre + "w_up"], params[pre + "w_down"]
                )
                x = x + ff_out[:, 0, :]

                if W > 1:
                    nk_buf = np.concatenate([k_buf[:, :, 1:, :], k_t[:, :, None, :]], axis=2)
                    nv_buf = np.concatenate([v_buf[:, :, 1:, :], v_t[:, :, None, :]], axis=2)
                else:
                    nk_buf, nv_buf = k_buf, v_buf
                new_state.append({"k_buf": nk_buf, "v_buf": nv_buf, "filled": min(W - 1, filled + 1)})
            else:
                if c.conv_kernel > 1:
                    buf = st["conv_buf"]  # (B, K-1, D)
                    win = np.concatenate([buf, x_n1[:, None, :]], axis=1)  # (B, K, D)
                    cw = params[pre + "conv_w"]
                    x_conv = params[pre + "conv_b"] + np.einsum("bkd,kd->bd", win, cw)
                    x_cs, _ = silu_fwd(x_conv)
                    u = x_n1 + params[pre + "conv_scale"] * x_cs
                    next_buf = win[:, 1:, :].copy()
                else:
                    u = x_n1
                    next_buf = None

                proj = (u @ params[pre + "w_proj"] + params[pre + "b_proj"]).reshape(B, H, self.head_proj_dim)
                p_raw, g_raw, k_raw, a_raw, v_raw, q_raw = self._slice_head_proj(proj)

                n_hat, _, _ = self._build_normals(p_raw, g_raw)
                k_hat = unit_norm_fwd(k_raw)[0]
                alpha = sigmoid(a_raw)
                q_hat = unit_norm_fwd(q_raw)[0]

                S_next, y_t, _ = householder_delta_step(
                    st["S"], n_hat, k_hat, alpha, v_raw, q_hat
                )
                y_flat = y_t.reshape(B, H * dv)
                if c.use_out_gate:
                    og_act, _ = silu_fwd(x_n1 @ params[pre + "w_ogate"] + params[pre + "b_ogate"])
                    y_gated = y_flat * og_act
                else:
                    y_gated = y_flat
                geo_out = y_gated @ params[pre + "w_o"]
                x = x + geo_out

                x_n2, _ = rmsnorm_fwd(x, params[pre + "norm2"])
                ff_out, _ = swiglu_fwd(
                    x_n2[:, None, :], params[pre + "w_gate"], params[pre + "w_up"], params[pre + "w_down"]
                )
                x = x + ff_out[:, 0, :]

                nst = {"S": S_next}
                if next_buf is not None:
                    nst["conv_buf"] = next_buf
                new_state.append(nst)

        h_f, _ = rmsnorm_fwd(x, params["norm_f"])
        tied_out = c.tie_embeddings and (c.out_dim() == c.vocab_size)
        w_out = params["emb"].T if tied_out else params["w_out"]
        logits = h_f @ w_out + params["b_out"]
        return logits, new_state

    def generate(
        self,
        params: dict[str, np.ndarray],
        prompt_tokens: list[int] | np.ndarray,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int = 0,
        stop_token: int | None = None,
        seed: int = 0,
    ) -> list[int]:
        """Autoregressive streaming generation using O(1)-memory `step()`."""
        rng = np.random.default_rng(seed)
        state = self.init_state(params=params, batch_size=1)
        logits = None
        for tok in prompt_tokens:
            logits, state = self.step(params, np.array([int(tok)], dtype=np.int64), state)

        generated = []
        for _ in range(max_new_tokens):
            lg = logits[0].astype(np.float64)
            if temperature <= 0.0:
                nxt = int(np.argmax(lg))
            else:
                lg = lg / temperature
                if top_k > 0 and top_k < len(lg):
                    thresh = np.partition(lg, -top_k)[-top_k]
                    lg = np.where(lg < thresh, -1e9, lg)
                lg -= lg.max()
                probs = np.exp(lg)
                probs /= probs.sum()
                nxt = int(rng.choice(len(probs), p=probs))
            generated.append(nxt)
            if stop_token is not None and nxt == stop_token:
                break
            logits, state = self.step(params, np.array([nxt], dtype=np.int64), state)
        return generated


def save_checkpoint(path: str | Path, cfg: GeoFieldConfig, params: dict[str, np.ndarray], meta: dict | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v for k, v in params.items()}
    payload["__config__"] = np.array(json.dumps(asdict(cfg)))
    payload["__meta__"] = np.array(json.dumps(meta or {}))
    np.savez(path, **payload)


def load_checkpoint(path: str | Path) -> tuple[GeoFieldLM, dict[str, np.ndarray], dict]:
    with np.load(path, allow_pickle=False) as f:
        cfg_dict = json.loads(str(f["__config__"]))
        meta = json.loads(str(f["__meta__"]))
        params = {k: f[k] for k in f.files if not k.startswith("__")}
    cfg = GeoFieldConfig(**cfg_dict)
    return GeoFieldLM(cfg), params, meta


def train_geofield(
    model: GeoFieldLM,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    all_positions: bool = True,
    loss_slice: slice | None = None,
    steps: int = 3000,
    batch_size: int = 64,
    lr: float = 0.006,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    seed: int = 0,
    eval_every: int = 300,
):
    """Train GeoFieldLM with AdamW, linear warmup, cosine decay, and validation checkpointing."""
    params = model.init_params(seed=seed)
    opt = AdamW(params, weight_decay=weight_decay, grad_clip=grad_clip)
    rng = np.random.default_rng(seed + 10000)

    def eval_acc(p, x, y):
        preds = []
        for i in range(0, len(x), 256):
            lg, _ = model.forward(p, x[i : i + 256], all_positions=all_positions)
            if all_positions and loss_slice is not None:
                lg = lg[:, loss_slice, :]
            preds.append(lg.argmax(axis=-1))
        preds = np.concatenate(preds, axis=0)
        return float(np.mean(preds == y))

    best_val = -1.0
    best_params = {k: v.copy() for k, v in params.items()}
    best_step = 0

    for step in range(steps):
        idx = rng.integers(len(x_tr), size=batch_size)
        lg, back = model.forward(params, x_tr[idx], all_positions=all_positions)
        if all_positions:
            if loss_slice is not None:
                sub = lg[:, loss_slice, :].astype(np.float64)
                sh = sub - sub.max(axis=-1, keepdims=True)
                ex = np.exp(sh)
                pr = ex / ex.sum(axis=-1, keepdims=True)
                B, S, C = pr.shape
                pr[np.arange(B)[:, None], np.arange(S)[None, :], y_tr[idx]] -= 1.0
                dlg = np.zeros_like(lg, dtype=np.float64)
                dlg[:, loss_slice, :] = pr / (B * S)
            else:
                sh = lg.astype(np.float64)
                sh -= sh.max(axis=-1, keepdims=True)
                ex = np.exp(sh)
                pr = ex / ex.sum(axis=-1, keepdims=True)
                B, T, C = pr.shape
                pr[np.arange(B)[:, None], np.arange(T)[None, :], y_tr[idx]] -= 1.0
                dlg = pr / (B * T)
        else:
            sh = lg.astype(np.float64)
            sh -= sh.max(axis=-1, keepdims=True)
            ex = np.exp(sh)
            pr = ex / ex.sum(axis=-1, keepdims=True)
            B = len(idx)
            pr[np.arange(B), y_tr[idx]] -= 1.0
            dlg = pr / B

        grads = back(dlg)
        warm = min(1.0, (step + 1) / max(1.0, 0.05 * steps))
        cos_d = 0.04 + 0.96 * (math.cos(0.5 * math.pi * step / steps) ** 2)
        opt.update(params, grads, lr * warm * cos_d)

        if (step + 1) % eval_every == 0 or (step + 1) == steps:
            va = eval_acc(params, x_va, y_va)
            if va > best_val:
                best_val = va
                best_params = {k: v.copy() for k, v in params.items()}
                best_step = step + 1

    return best_params, {
        "best_val": best_val,
        "best_step": best_step,
        "params": count_params(best_params),
    }
