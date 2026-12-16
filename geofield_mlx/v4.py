"""GeoField v4: Sample-Efficient Geometric Architecture (Looped Recursive Depth + MTP + Surprise-Gated Delta).

Designed for controlled iso-parameter, iso-token sample-efficiency experiments on Apple Silicon:
  1. Surprise-Gated Householder-Delta (`surprise_gate=True`): modulates orthogonal write gain
     by predictive-coding surprise ||v_t - k_t^T S_tr|| via fused Metal kernel `kernels_v4.py`.
  2. Looped Recursive-Depth GeoField (`loop_k > 1`): reuses a wider shared geometric core K times
     (Prelude -> [Shared Core]^K with per-loop step embeddings & input-anchor gates -> Coda),
     giving Kx weight reuse per training token and Kx latent thinking depth with norm-preserving
     exact-O(d) orthogonal reflections!
  3. Multi-Token Prediction (`mtp_k > 1`): lightweight parallel lookahead heads sharing the tied
     embedding projection to predict t+1..t+mtp_k simultaneously (zero inference overhead!).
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
from .kernels_v4 import householder_delta_surprise_metal, householder_delta_step_metal, householder_delta_fused_proj_step_metal
from .model import GeoFieldMLXConfig, RelativeSWABlock, SwiGLU, _unit_norm, count_mlx_params


@dataclass
class GeoFieldV4Config:
    vocab_size: int = 32000
    d_model: int = 512
    n_layers: int = 12          # used when loop_k == 1
    n_core: int = 4             # used when loop_k > 1: 1 prelude + n_core * loop_k + 1 coda
    loop_k: int = 1             # 1 = flat; >1 = recursive looped core
    n_heads: int = 8
    d_key: int = 8
    d_val: int = 64
    n_householder: int = 2
    conv_kernel: int = 4
    d_ff: int = 1408
    swa_every: int = 4
    swa_window: int = 256
    rot_init: float = -3.0
    alpha_init: float = -2.0
    rot_deadzone: float = 0.05
    qk_norm: bool = True
    surprise_gate: bool = False
    mtp_k: int = 1              # 1 = standard next-token; 4 = predict t+1..t+4
    mtp_weight: float = 0.35
    fixed_point_loop: bool = False  # True = shared step dynamics (enables K=1..8+ test-time extrapolation!)

    def to_base_cfg(self) -> GeoFieldMLXConfig:
        return GeoFieldMLXConfig(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            n_layers=self.n_layers,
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


class GeoFieldV4Block(nn.Module):
    """Exact-O(d) Householder-Delta block with optional Surprise-Gated Writes."""

    def __init__(self, cfg: GeoFieldV4Config, res_scale: float):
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

    def step(self, x: mx.array, cache: dict, return_states: bool = False) -> tuple[mx.array, dict]:
        """Fused Metal O(1)-memory streaming step/chunk (x: (B, T, D), T >= 1)."""
        B, T, D = x.shape
        x_n1 = self.norm1(x)
        if self.cfg.conv_kernel > 1:
            K = self.cfg.conv_kernel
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
            win = None
            next_buf = None

        if self.cfg.n_householder <= 2 and self.cfg.d_key <= 16:
            proj_h = self.proj(u).reshape(B, T, self.cfg.n_heads, self.head_proj_dim)
            y, s_out = householder_delta_fused_proj_step_metal(
                cache["S"],
                proj_h,
                v_in=None,
                R=self.cfg.n_householder,
                rot_deadzone=float(self.cfg.rot_deadzone),
                surprise=self.cfg.surprise_gate,
                return_states=return_states,
            )
        else:
            n_all, k_hat, alpha, q_hat, v_raw = self._build_params(u)
            y, s_out = householder_delta_step_metal(
                cache["S"],
                n_all,
                k_hat,
                alpha,
                v_raw,
                q_hat,
                R=self.cfg.n_householder,
                surprise=self.cfg.surprise_gate,
                return_states=return_states,
            )
        x = x + self.w_o(y.reshape(B, T, self.cfg.n_heads * self.cfg.d_val))
        x = x + self.ffn(self.norm2(x))
        if return_states:
            nst = {"S": s_out[:, -1], "_S_seq": s_out}
            if next_buf is not None:
                nst["conv_buf"] = next_buf
                nst["_conv_win"] = win
        else:
            nst = {"S": s_out}
            if next_buf is not None:
                nst["conv_buf"] = next_buf
        return x, nst


class MTPLookaheadHead(nn.Module):
    """Lightweight residual geometric lookahead block for Multi-Token Prediction (t+k)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.norm = nn.RMSNorm(d_model, eps=1e-5)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ffn = SwiGLU(d_model, d_model, res_scale=0.5)

    def __call__(self, h: mx.array) -> mx.array:
        return h + self.ffn(self.norm(self.proj(h)))


class GeoFieldV4MLX(nn.Module):
    def __init__(self, cfg: GeoFieldV4Config):
        super().__init__()
        self.cfg = cfg
        base_cfg = cfg.to_base_cfg()
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)

        if cfg.loop_k > 1:
            eff_depth = 1 + cfg.n_core * cfg.loop_k + 1
            res_scale = 1.0 / math.sqrt(2.0 * eff_depth)
            self.prelude = GeoFieldV4Block(cfg, res_scale=res_scale)
            self.core = [
                RelativeSWABlock(base_cfg, res_scale=res_scale)
                if (cfg.swa_every > 0 and ((i + 1) % cfg.swa_every == 0))
                else GeoFieldV4Block(cfg, res_scale=res_scale)
                for i in range(cfg.n_core)
            ]
            self.coda = GeoFieldV4Block(cfg, res_scale=res_scale)
            if cfg.fixed_point_loop:
                # Step-invariant contractive fixed-point injection so K=4,5,6,8 extrapolates cleanly!
                self.fp_anchor = mx.full((cfg.d_model,), 0.20)
                self.fp_step_scale = mx.full((cfg.d_model,), 0.70)
            else:
                # Learned per-loop step embedding + input-anchor residual gate
                self.loop_emb = mx.random.normal((cfg.loop_k, cfg.d_model)) * 0.02
                self.loop_anchor = mx.full((cfg.loop_k, cfg.d_model), 0.15)
        else:
            res_scale = 1.0 / math.sqrt(2.0 * cfg.n_layers)
            self.layers = [
                RelativeSWABlock(base_cfg, res_scale=res_scale)
                if (cfg.swa_every > 0 and ((l + 1) % cfg.swa_every == 0))
                else GeoFieldV4Block(cfg, res_scale=res_scale)
                for l in range(cfg.n_layers)
            ]

        self.norm_f = nn.RMSNorm(cfg.d_model, eps=1e-5)

        if cfg.mtp_k > 1:
            self.mtp_heads = [MTPLookaheadHead(cfg.d_model) for _ in range(cfg.mtp_k - 1)]

    def hidden_states(self, tokens: mx.array, loop_override: int | None = None, return_prev_loop: bool = False):
        x = self.embed(tokens)
        prev_h = None
        if self.cfg.loop_k > 1:
            x_in = self.prelude(x)
            x = x_in
            K = loop_override if loop_override is not None else self.cfg.loop_k
            for k in range(K):
                if self.cfg.fixed_point_loop:
                    if k > 0:
                        x = x + self.fp_anchor.astype(x.dtype) * x_in
                    delta = x
                    for blk in self.core:
                        delta = blk(delta)
                    # Smooth damped fixed-point update: x <- (1 - s)*x + s*core(x)
                    s = mx.sigmoid(self.fp_step_scale.astype(mx.float32)).astype(x.dtype)
                    x = x + s * (delta - x)
                else:
                    k_idx = min(k, self.cfg.loop_k - 1)
                    if k > 0:
                        x = x + self.loop_anchor[k_idx].astype(x.dtype) * x_in
                    x = x + self.loop_emb[k_idx].astype(x.dtype)
                    for blk in self.core:
                        x = blk(x)
                if return_prev_loop and k == K - 2:
                    prev_h = self.norm_f(self.coda(x))
            x = self.coda(x)
        else:
            for blk in self.layers:
                x = blk(x)
        h_final = self.norm_f(x)
        if return_prev_loop:
            return h_final, prev_h
        return h_final

    def logits_from_hidden(self, h: mx.array) -> mx.array:
        return self.embed.as_linear(h)

    def __call__(self, tokens: mx.array, loop_override: int | None = None) -> mx.array:
        return self.logits_from_hidden(self.hidden_states(tokens, loop_override=loop_override))

    def training_loss(self, tokens: mx.array) -> tuple[mx.array, mx.array]:
        """Compute next-token CE (+ Multi-Token Prediction loss when mtp_k > 1).

        tokens: (B, T + mtp_k)
        Returns: (total_loss, ce_t1)
        """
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
        mtp_avg = mtp_sum / float(K_mtp - 1)
        return ce1 + self.cfg.mtp_weight * mtp_avg, ce1

    def state_bytes_bf16(self) -> int:
        c = self.cfg
        def blk_bytes(is_swa: bool) -> int:
            if is_swa:
                return 2 * max(0, c.swa_window - 1) * c.d_model * 2
            return c.n_heads * c.d_key * c.d_val * 4 + max(0, c.conv_kernel - 1) * c.d_model * 2

        if c.loop_k > 1:
            core_b = sum(blk_bytes(c.swa_every > 0 and ((i + 1) % c.swa_every == 0)) for i in range(c.n_core))
            return blk_bytes(False) + c.loop_k * core_b + blk_bytes(False)
        return sum(blk_bytes(c.swa_every > 0 and ((l + 1) % c.swa_every == 0)) for l in range(c.n_layers))

    def init_cache(self, batch_size: int = 1, dtype=mx.bfloat16) -> dict:
        if self.cfg.loop_k > 1:
            return {
                "prelude": self.prelude.init_cache(batch_size=batch_size, dtype=dtype),
                "core": [[blk.init_cache(batch_size=batch_size, dtype=dtype) for blk in self.core] for _ in range(self.cfg.loop_k)],
                "coda": self.coda.init_cache(batch_size=batch_size, dtype=dtype),
            }
        return {"layers": [blk.init_cache(batch_size=batch_size, dtype=dtype) for blk in self.layers]}

    def step_hidden(self, token_ids: mx.array, cache: dict, return_states: bool = False) -> tuple[mx.array, dict]:
        """O(1)-memory streaming forward for T >= 1 returning normalized hidden states (B, T, D)."""
        x = self.embed(token_ids)
        if self.cfg.loop_k > 1:
            x_in, p_st = self.prelude.step(x, cache["prelude"], return_states=return_states)
            x = x_in
            new_core = []
            for k in range(self.cfg.loop_k):
                if self.cfg.fixed_point_loop:
                    if k > 0:
                        x = x + self.fp_anchor.astype(x.dtype) * x_in
                    delta = x
                    c_k = []
                    for blk, st in zip(self.core, cache["core"][k]):
                        if isinstance(blk, RelativeSWABlock):
                            delta, nst = blk.step(delta, st, return_window=return_states)
                        else:
                            delta, nst = blk.step(delta, st, return_states=return_states)
                        c_k.append(nst)
                    s = mx.sigmoid(self.fp_step_scale.astype(mx.float32)).astype(x.dtype)
                    x = x + s * (delta - x)
                else:
                    if k > 0:
                        x = x + self.loop_anchor[k].astype(x.dtype) * x_in
                    x = x + self.loop_emb[k].astype(x.dtype)
                    c_k = []
                    for blk, st in zip(self.core, cache["core"][k]):
                        if isinstance(blk, RelativeSWABlock):
                            x, nst = blk.step(x, st, return_window=return_states)
                        else:
                            x, nst = blk.step(x, st, return_states=return_states)
                        c_k.append(nst)
                new_core.append(c_k)
            x, coda_st = self.coda.step(x, cache["coda"], return_states=return_states)
            new_cache = {"prelude": p_st, "core": new_core, "coda": coda_st}
        else:
            new_layers = []
            for blk, st in zip(self.layers, cache["layers"]):
                if isinstance(blk, RelativeSWABlock):
                    x, nst = blk.step(x, st, return_window=return_states)
                else:
                    x, nst = blk.step(x, st, return_states=return_states)
                new_layers.append(nst)
            new_cache = {"layers": new_layers}
        return self.norm_f(x), new_cache

    def step(self, token_ids: mx.array, cache: dict) -> tuple[mx.array, dict]:
        """Single-token O(1)-memory streaming step (token_ids: (B, 1))."""
        h, new_cache = self.step_hidden(token_ids, cache, return_states=False)
        lg = self.logits_from_hidden(h)
        return lg[:, -1, :], new_cache

    def draft_from_hidden(self, h_last: mx.array) -> list[mx.array]:
        """Predict K_mtp greedy/logit distributions [t+1, t+2, ..., t+K] from final hidden (B, 1, D)."""
        outs = [self.logits_from_hidden(h_last)[:, 0, :]]
        if self.cfg.mtp_k > 1 and hasattr(self, "mtp_heads"):
            hk = h_last
            for head in self.mtp_heads:
                hk = head(hk)
                outs.append(self.logits_from_hidden(self.norm_f(hk))[:, 0, :])
        return outs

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
    def load(cls, model_dir: str | Path) -> tuple["GeoFieldV4MLX", dict]:
        model_dir = Path(model_dir)
        cfg = GeoFieldV4Config(**json.loads((model_dir / "config.json").read_text()))
        model = cls(cfg)
        weights = mx.load(str(model_dir / "model.safetensors"))
        model.load_weights(list(weights.items()))
        model.set_dtype(mx.bfloat16)
        mx.eval(model.parameters())
        meta = json.loads((model_dir / "meta.json").read_text()) if (model_dir / "meta.json").exists() else {}
        return model, meta
