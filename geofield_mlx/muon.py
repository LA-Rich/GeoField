"""Muon (MomentUm Orthogonalized by Newton-Schulz) + Hybrid AdamW Optimizer in Pure MLX.

Applies 5-step quintic Newton-Schulz orthogonalization (exact Keller Jordan / Moonlight
coefficients) to all 2D hidden matrix parameters, updating weights along the Stiefel /
orthogonal manifold (matching GeoField's own exact-O(d) geometry!).

Embeddings, LM head, 1D norms/biases, and 3D state tensors (`s0`) are updated with
decoupled AdamW automatically inside the same optimizer step.
"""

from __future__ import annotations

import math
import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten


def newton_schulz_5(G: mx.array, eps: float = 1e-7) -> mx.array:
    """5-step quintic Newton-Schulz orthogonalization of 2D (out, in) or 3D batched (E, out, in) matrices."""
    assert G.ndim in (2, 3)
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.astype(mx.float32)
    if X.ndim == 2:
        transposed = X.shape[0] > X.shape[1]
        if transposed:
            X = X.T
        X = X / (mx.sqrt(mx.sum(X * X)) + eps)
        for _ in range(5):
            A = X @ X.T
            B = b * A + c * (A @ A)
            X = a * X + B @ X
        if transposed:
            X = X.T
    else:
        transposed = X.shape[1] > X.shape[2]
        if transposed:
            X = mx.swapaxes(X, -1, -2)
        X = X / (mx.sqrt(mx.sum(X * X, axis=(-2, -1), keepdims=True)) + eps)
        for _ in range(5):
            A = X @ mx.swapaxes(X, -1, -2)
            B = b * A + c * (A @ A)
            X = a * X + B @ X
        if transposed:
            X = mx.swapaxes(X, -1, -2)
    return X.astype(G.dtype)


class MuonAdamW:
    """Hybrid Muon (for 2D hidden & 3D stacked MoE expert matrices) + AdamW (embeddings, engram, 1D, s0)."""

    def __init__(
        self,
        learning_rate: float = 6e-4,
        muon_lr_mult: float = 4.0,
        momentum: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.1,
        eps: float = 1e-8,
    ):
        self.learning_rate = float(learning_rate)
        self.muon_lr_mult = float(muon_lr_mult)
        self.momentum = float(momentum)
        self.beta1, self.beta2 = betas
        self.weight_decay = float(weight_decay)
        self.eps = float(eps)
        self.step_count = 0
        self.state: dict[str, dict] = {}

    @staticmethod
    def _is_muon_param(name: str, param: mx.array) -> bool:
        low = name.lower()
        # Embeddings, LM head, Engram fact tables, MoE routers, conv_w, and s0 stay on AdamW!
        if any(k in low for k in ("embed", "lm_head", "wte", "conv_w", "engram", "router", "s0")):
            return False
        if param.ndim == 2:
            return min(param.shape) >= 16
        if param.ndim == 3 and "expert" in low:
            return min(param.shape[1], param.shape[2]) >= 16
        return False

    def update(self, model, grads):
        self.step_count += 1
        t = self.step_count
        lr = float(self.learning_rate)
        muon_lr = lr * self.muon_lr_mult
        wd = self.weight_decay
        b1, b2 = self.beta1, self.beta2
        bc1 = 1.0 - (b1 ** t)
        bc2 = 1.0 - (b2 ** t)

        flat_p = dict(tree_flatten(model.parameters()))
        flat_g = dict(tree_flatten(grads))
        new_p = {}

        for name, p in flat_p.items():
            g = flat_g.get(name)
            if g is None:
                new_p[name] = p
                continue

            if self._is_muon_param(name, p):
                st = self.state.get(name)
                if st is None:
                    buf = mx.zeros_like(p, dtype=mx.float32)
                    master = p.astype(mx.float32)
                else:
                    buf = st["buf"]
                    master = st.get("master", p.astype(mx.float32))
                g32 = g.astype(mx.float32)
                buf = self.momentum * buf + g32
                nesterov = g32 + self.momentum * buf
                orth = newton_schulz_5(nesterov)
                rows, cols = (p.shape[0], p.shape[1]) if p.ndim == 2 else (p.shape[1], p.shape[2])
                scale = 0.2 * math.sqrt(max(rows, cols))
                if wd > 0.0:
                    master = master * (1.0 - muon_lr * wd)
                master = master - (muon_lr * scale) * orth
                p_next = master.astype(p.dtype)
                self.state[name] = {"buf": buf, "master": master}
                new_p[name] = p_next
            else:
                st = self.state.get(name)
                if st is None:
                    m = mx.zeros_like(p, dtype=mx.float32)
                    v = mx.zeros_like(p, dtype=mx.float32)
                    master = p.astype(mx.float32)
                else:
                    m, v = st["m"], st["v"]
                    master = st.get("master", p.astype(mx.float32))
                g32 = g.astype(mx.float32)
                m = b1 * m + (1.0 - b1) * g32
                v = b2 * v + (1.0 - b2) * (g32 * g32)
                m_hat = m / bc1
                v_hat = v / bc2
                if wd > 0.0 and p.ndim >= 2:
                    master = master * (1.0 - lr * wd)
                master = master - lr * m_hat / (mx.sqrt(v_hat) + self.eps)
                p_next = master.astype(p.dtype)
                self.state[name] = {"m": m, "v": v, "master": master}
                new_p[name] = p_next

        model.update(tree_unflatten(list(new_p.items())))
