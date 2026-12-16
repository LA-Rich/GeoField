"""GeoField Turbo Inference Engine for Apple Silicon MLX.

Delivers maximum tokens/sec and tiny constant O(1) memory on Apple Silicon via:
  1. Fused zero-history Metal register kernel (`householder_delta_step_metal`)
  2. Static-shape SWA ring buffers enabling full-graph `@mx.compile` fusion
  3. Async GPU pipelining (`mx.async_eval`) eliminating CPU-GPU bubbles
  4. Native 4-bit / 8-bit Metal quantized matmul support (`nn.quantize`)
  5. Lossless MTP-4 Self-Speculative Decoding with exact O(1) geometric state rollback
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn


def _rollback_block_state(st: dict, m: int, conv_k: int = 4, swa_wp: int = 255) -> dict:
    """Slice exact O(1) state after consuming (m + 1) tokens in a T=K verification chunk."""
    if "_S_seq" in st:
        out = {"S": st["_S_seq"][:, m]}
        if "_conv_win" in st:
            out["conv_buf"] = st["_conv_win"][:, m + 1 : m + conv_k, :]
        return out
    if "_k_win" in st:
        k_win = st["_k_win"]
        v_win = st["_v_win"]
        prev_filled = st["_prev_filled"]
        if swa_wp > 0:
            nk = k_win[:, :, m + 1 : swa_wp + m + 1, :]
            nv = v_win[:, :, m + 1 : swa_wp + m + 1, :]
        else:
            nk = st["k_buf"]
            nv = st["v_buf"]
        return {
            "k_buf": nk,
            "v_buf": nv,
            "filled": mx.minimum(mx.array(swa_wp, dtype=mx.int32), prev_filled + (m + 1)),
        }
    return st


def rollback_v4_cache(cache_hist: dict, m: int, conv_k: int, swa_window: int) -> dict:
    """Exact O(1) cache rollback for GeoFieldV4MLX after verifying (m + 1) tokens."""
    wp = max(0, swa_window - 1)
    if "prelude" in cache_hist:
        return {
            "prelude": _rollback_block_state(cache_hist["prelude"], m, conv_k=conv_k, swa_wp=wp),
            "core": [
                [_rollback_block_state(st, m, conv_k=conv_k, swa_wp=wp) for st in loop_sts]
                for loop_sts in cache_hist["core"]
            ],
            "coda": _rollback_block_state(cache_hist["coda"], m, conv_k=conv_k, swa_wp=wp),
        }
    return {
        "layers": [_rollback_block_state(st, m, conv_k=conv_k, swa_wp=wp) for st in cache_hist["layers"]]
    }


def _sample_compiled(logits_1d: mx.array, temp: float, top_k: int) -> mx.array:
    """Fast GPU-resident sampler returning a scalar int32 token id (avoids CPU round-trip)."""
    lg = logits_1d.astype(mx.float32)
    if temp <= 0.0:
        return mx.argmax(lg).astype(mx.int32)
    lg = lg / temp
    if top_k > 0 and top_k < lg.shape[0]:
        idx = mx.argpartition(lg, -top_k)[-top_k:]
        vals = lg[idx]
        pick = mx.random.categorical(vals)
        return idx[pick].astype(mx.int32)
    return mx.random.categorical(lg).astype(mx.int32)


def _concat_linears(mods: list[nn.Module]) -> nn.Module:
    """Losslessly fuse multiple nn.Linear or nn.QuantizedLinear modules sharing the same input."""
    first = mods[0]
    has_bias = any("bias" in m for m in mods)
    if isinstance(first, nn.QuantizedLinear):
        out_dim = sum(m.weight.shape[0] for m in mods)
        in_dim = first.scales.shape[1] * first.group_size
        fused = nn.QuantizedLinear(
            in_dim,
            out_dim,
            bias=has_bias,
            group_size=first.group_size,
            bits=first.bits,
            mode=first.mode,
        )
        fused.weight = mx.concatenate([m.weight for m in mods], axis=0)
        fused.scales = mx.concatenate([m.scales for m in mods], axis=0)
        if hasattr(first, "biases") and first.biases is not None:
            fused.biases = mx.concatenate([m.biases for m in mods], axis=0)
        if has_bias:
            fused.bias = mx.concatenate(
                [m.bias if "bias" in m else mx.zeros((m.weight.shape[0],), dtype=first.scales.dtype) for m in mods],
                axis=0,
            )
        return fused

    out_dim = sum(m.weight.shape[0] for m in mods)
    in_dim = first.weight.shape[1]
    fused = nn.Linear(in_dim, out_dim, bias=has_bias)
    fused.weight = mx.concatenate([m.weight for m in mods], axis=0)
    if has_bias:
        fused.bias = mx.concatenate(
            [m.bias if "bias" in m else mx.zeros((m.weight.shape[0],), dtype=first.weight.dtype) for m in mods],
            axis=0,
        )
    return fused


def fuse_model_for_inference(model: nn.Module) -> nn.Module:
    """Fuse SwiGLU gate+up and SWA Q+K+V projections in-place for minimum Metal dispatch latency."""
    for _, mod in model.named_modules():
        # SwiGLU (geofield_mlx)
        if hasattr(mod, "w_gate") and hasattr(mod, "w_up") and not hasattr(mod, "_w_gate_up"):
            mod._w_gate_up = _concat_linears([mod.w_gate, mod.w_up])
        # Qwen2MLP (geofield_distill)
        if hasattr(mod, "gate_proj") and hasattr(mod, "up_proj") and not hasattr(mod, "_gate_up_proj"):
            mod._gate_up_proj = _concat_linears([mod.gate_proj, mod.up_proj])
        # RelativeSWABlock (geofield_mlx)
        if hasattr(mod, "w_q") and hasattr(mod, "w_k") and hasattr(mod, "w_v") and not hasattr(mod, "_w_qkv"):
            mod._w_qkv = _concat_linears([mod.w_q, mod.w_k, mod.w_v])
        # Qwen2Attention (geofield_distill)
        if hasattr(mod, "q_proj") and hasattr(mod, "k_proj") and hasattr(mod, "v_proj") and not hasattr(mod, "_qkv_proj"):
            mod._qkv_proj = _concat_linears([mod.q_proj, mod.k_proj, mod.v_proj])
    mx.eval(model.parameters())
    return model


class GeoFieldTurboEngine:
    """Compiled full-graph streaming + MTP-4 self-speculative engine for GeoField models.

    Works seamlessly with:
      - `GeoFieldV4MLX` (bf16, q8, q4; with or without MTP-4 speculative heads)
      - `GeoFieldMLX` (v3 bf16, q8, q4)
      - `GeoFieldQwenStudent` (distilled 0.5B/1.7B/4B bf16, q8, q4)
    """

    def __init__(self, model: nn.Module, dtype=mx.bfloat16, fuse: bool = True):
        self.model = fuse_model_for_inference(model) if fuse else model
        self.model.eval()
        self.dtype = dtype
        self.has_mtp = hasattr(model, "mtp_heads") and getattr(getattr(model, "cfg", None), "mtp_k", 1) > 1
        self.mtp_k = int(getattr(getattr(model, "cfg", None), "mtp_k", 1)) if self.has_mtp else 1
        self._compiled_step = None
        self._compiled_step_greedy = None
        self._compiled_verify = None
        self._compiled_draft = None
        self._build_compiled()

    def _build_compiled(self):
        m = self.model

        @mx.compile
        def _step_logits(tok_2d, cache):
            return m.step(tok_2d, cache)

        @mx.compile
        def _step_greedy(tok_2d, cache):
            lg, ncache = m.step(tok_2d, cache)
            nxt = mx.argmax(lg[0].astype(mx.float32)).astype(mx.int32)
            return nxt, lg, ncache

        self._compiled_step = _step_logits
        self._compiled_step_greedy = _step_greedy

        if self.has_mtp:
            @mx.compile
            def _draft_greedy(h_last):
                # h_last: (1, 1, D) -> returns (K,) int32 greedy draft tokens [d0, d1, ..., d_{K-1}]
                toks = [mx.argmax(m.logits_from_hidden(h_last)[0, 0].astype(mx.float32)).astype(mx.int32)]
                hk = h_last
                for head in m.mtp_heads:
                    hk = head(hk)
                    toks.append(mx.argmax(m.logits_from_hidden(m.norm_f(hk))[0, 0].astype(mx.float32)).astype(mx.int32))
                return mx.stack(toks, axis=0)

            @mx.compile
            def _verify_chunk(cand_2d, cache):
                # cand_2d: (1, K) -> returns (h_chunk (1,K,D), verified_toks (K,), cache_hist)
                h_chunk, cache_hist = m.step_hidden(cand_2d, cache, return_states=True)
                lg_chunk = m.logits_from_hidden(h_chunk)[0].astype(mx.float32)  # (K, V)
                v_toks = mx.argmax(lg_chunk, axis=-1).astype(mx.int32)          # (K,)
                return h_chunk, v_toks, cache_hist

            self._compiled_draft = _draft_greedy
            self._compiled_verify = _verify_chunk

    def init_cache(self, batch_size: int = 1) -> Any:
        return self.model.init_cache(batch_size=batch_size, dtype=self.dtype)

    def prefill(self, token_ids: list[int], cache: Any | None = None, chunk_size: int = 256):
        """Fast batched prompt prefill in O(1) memory (returns last logits, last_h or None, cache)."""
        if cache is None:
            cache = self.init_cache(batch_size=1)
        arr = mx.array([token_ids], dtype=mx.int32)
        T = len(token_ids)
        last_h = None
        last_lg = None
        for start in range(0, T, chunk_size):
            chunk = arr[:, start : min(T, start + chunk_size)]
            if hasattr(self.model, "step_hidden"):
                h, cache = self.model.step_hidden(chunk, cache, return_states=False)
                last_h = h[:, -1:, :]
                last_lg = self.model.logits_from_hidden(last_h)[:, 0, :]
            else:
                last_lg, cache = self.model.step(chunk, cache)
            mx.eval(last_lg, cache)
        return last_lg, last_h, cache

    def step(self, tok_id: int | mx.array, cache: Any):
        if isinstance(tok_id, int):
            tok_2d = mx.array([[tok_id]], dtype=mx.int32)
        else:
            tok_2d = tok_id.reshape(1, 1)
        return self._compiled_step(tok_2d, cache)

    def generate_greedy(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 128,
        eos_ids: set[int] | None = None,
        use_mtp: bool = True,
    ) -> tuple[list[int], dict]:
        """Ultra-fast compiled greedy decoding (auto-uses lossless MTP-4 when available)."""
        eos_ids = eos_ids or set()
        t_pre0 = time.perf_counter()
        last_lg, last_h, cache = self.prefill(prompt_ids)
        t_pre = time.perf_counter() - t_pre0

        if use_mtp and self.has_mtp and last_h is not None:
            return self._generate_mtp_greedy(last_h, cache, max_new_tokens, eos_ids, t_pre)

        # Standard compiled async-pipelined greedy decode
        t0 = time.perf_counter()
        nxt = mx.argmax(last_lg[0].astype(mx.float32)).astype(mx.int32)
        mx.eval(nxt)
        out_ids: list[int] = []
        for _ in range(max_new_tokens):
            tid = int(nxt.item())
            if tid in eos_ids:
                break
            out_ids.append(tid)
            if len(out_ids) >= max_new_tokens:
                break
            nxt, _, cache = self._compiled_step_greedy(nxt.reshape(1, 1), cache)
            mx.async_eval(nxt, cache)
        mx.eval(cache)
        dt = time.perf_counter() - t0
        return out_ids, {
            "mode": "compiled_t1",
            "tokens": len(out_ids),
            "prefill_s": t_pre,
            "decode_s": dt,
            "tok_per_s": len(out_ids) / max(dt, 1e-9),
            "steps": len(out_ids),
            "accept_rate": 1.0,
        }

    def _generate_mtp_greedy(
        self,
        h_cur: mx.array,
        cache: dict,
        max_new_tokens: int,
        eos_ids: set[int],
        t_pre: float,
    ) -> tuple[list[int], dict]:
        """100% lossless bit-for-bit exact MTP-K self-speculative greedy decoding!"""
        K = self.mtp_k
        conv_k = int(self.model.cfg.conv_kernel)
        swa_w = int(self.model.cfg.swa_window)

        t0 = time.perf_counter()
        out_ids: list[int] = []
        n_steps = 0
        total_drafted = 0
        total_accepted_drafts = 0

        # Draft initial [d0, d1, ..., d_{K-1}] where d0 is ALREADY verified from h_cur
        draft = self._compiled_draft(h_cur)  # (K,)
        mx.eval(draft)
        draft_list = draft.tolist()

        while len(out_ids) < max_new_tokens:
            d0 = int(draft_list[0])
            if d0 in eos_ids:
                break
            out_ids.append(d0)
            if len(out_ids) >= max_new_tokens:
                break

            # Verify [d0, d1, ..., d_{K-1}] in ONE parallel T=K compiled pass
            cand = draft.reshape(1, K)
            h_chunk, v_toks, cache_hist = self._compiled_verify(cand, cache)
            mx.eval(v_toks, h_chunk, cache_hist)
            v_list = v_toks.tolist()
            n_steps += 1
            total_drafted += K - 1

            # Find longest matching prefix among speculative drafts d_1 .. d_{K-1}
            m = 0
            hit_eos = False
            while m < K - 1:
                if int(v_list[m]) == int(draft_list[m + 1]):
                    acc_tok = int(draft_list[m + 1])
                    if acc_tok in eos_ids:
                        hit_eos = True
                        break
                    out_ids.append(acc_tok)
                    total_accepted_drafts += 1
                    m += 1
                    if len(out_ids) >= max_new_tokens:
                        hit_eos = True
                        break
                else:
                    break

            if hit_eos:
                break

            # Exact O(1) geometric + SWA state rollback to index m (after m+1 tokens)
            cache = rollback_v4_cache(cache_hist, m, conv_k=conv_k, swa_window=swa_w)
            h_cur = h_chunk[:, m : m + 1, :]
            # Next draft starts with the verified bonus/correction token v_list[m]
            draft = self._compiled_draft(h_cur)
            mx.eval(draft)
            draft_list = draft.tolist()
            # Sanity invariant: draft_list[0] == v_list[m] (same h_cur & lm_head)
            draft_list[0] = int(v_list[m])

        dt = time.perf_counter() - t0
        return out_ids, {
            "mode": f"compiled_mtp{K}_speculative",
            "tokens": len(out_ids),
            "prefill_s": t_pre,
            "decode_s": dt,
            "tok_per_s": len(out_ids) / max(dt, 1e-9),
            "steps": n_steps,
            "tokens_per_step": len(out_ids) / max(n_steps, 1),
            "draft_accept_rate": total_accepted_drafts / max(total_drafted, 1),
        }

    def bench(self, n_tokens: int = 256, warmup: int = 16, use_mtp: bool = False, prompt_ids: list[int] | None = None) -> dict:
        """Benchmark sustained streaming throughput on Apple Silicon GPU."""
        if use_mtp and self.has_mtp:
            pids = prompt_ids or [1, 42, 128, 256, 512, 64, 19, 88]
            # Warmup compilation
            self.generate_greedy(pids, max_new_tokens=16, use_mtp=True)
            _, stats = self.generate_greedy(pids, max_new_tokens=n_tokens, use_mtp=True)
            return stats

        cache = self.init_cache(batch_size=1)
        tok = mx.array([[1]], dtype=mx.int32)
        for _ in range(warmup):
            nxt, _, cache = self._compiled_step_greedy(tok, cache)
            mx.eval(nxt, cache)
            tok = nxt.reshape(1, 1)

        t0 = time.perf_counter()
        for _ in range(n_tokens):
            nxt, _, cache = self._compiled_step_greedy(tok, cache)
            mx.async_eval(nxt, cache)
            tok = nxt.reshape(1, 1)
        mx.eval(nxt, cache)
        dt = time.perf_counter() - t0
        return {
            "mode": "compiled_t1",
            "tokens": n_tokens,
            "decode_s": dt,
            "ms_per_tok": (dt / n_tokens) * 1000.0,
            "tok_per_s": n_tokens / max(dt, 1e-9),
        }


def make_quant_predicate(qcfg: dict):
    """Build an MLX nn.quantize class_predicate supporting both uniform and mixed-precision recipes."""
    recipe = qcfg.get("recipe")
    if recipe == "q3_mixed":
        def _pred(path: str, module: nn.Module):
            if isinstance(module, nn.Embedding):
                return {"bits": 4, "group_size": 64} if module.weight.shape[-1] % 64 == 0 else False
            if isinstance(module, nn.Linear):
                if any(k in path for k in ("w_gate", "w_up", "w_down", "gate_proj", "up_proj", "down_proj")):
                    return {"bits": 3, "group_size": 64} if module.weight.shape[-1] % 64 == 0 else False
                return {"bits": 4, "group_size": 64} if module.weight.shape[-1] % 64 == 0 else False
            return False
        return _pred
    if recipe == "q2_mixed":
        def _pred(path: str, module: nn.Module):
            if isinstance(module, nn.Embedding):
                return {"bits": 4, "group_size": 64} if module.weight.shape[-1] % 64 == 0 else False
            if isinstance(module, nn.Linear):
                if any(k in path for k in ("w_gate", "w_up", "w_down", "gate_proj", "up_proj", "down_proj")):
                    return {"bits": 2, "group_size": 32} if module.weight.shape[-1] % 32 == 0 else False
                return {"bits": 4, "group_size": 64} if module.weight.shape[-1] % 64 == 0 else False
            return False
        return _pred
    if recipe == "q2_ultra":
        def _pred(path: str, module: nn.Module):
            if isinstance(module, nn.Embedding):
                return {"bits": 4, "group_size": 64} if module.weight.shape[-1] % 64 == 0 else False
            if isinstance(module, nn.Linear):
                if any(k in path for k in ("w_gate", "w_up", "w_down", "gate_proj", "up_proj", "down_proj")):
                    return {"bits": 2, "group_size": 64} if module.weight.shape[-1] % 64 == 0 else False
                return {"bits": 3, "group_size": 64} if module.weight.shape[-1] % 64 == 0 else False
            return False
        return _pred

    bits = int(qcfg["bits"])
    gs = int(qcfg["group_size"])
    quant_embed = bool(qcfg.get("quant_embed", True))

    def _pred_uniform(path: str, module: nn.Module):
        if isinstance(module, nn.Linear):
            return {"bits": bits, "group_size": gs} if module.weight.shape[-1] % gs == 0 else False
        if quant_embed and isinstance(module, nn.Embedding):
            return {"bits": bits, "group_size": gs} if module.weight.shape[-1] % gs == 0 else False
        return False

    return _pred_uniform


def load_geofield_any(model_dir: str | Path):
    """Universal loader for bf16, q8, q4, or mixed 2/3-bit GeoField checkpoints (V4, V3, Distilled)."""
    model_dir = Path(model_dir)
    qcfg_path = model_dir / "quant_config.json"
    qcfg = json.loads(qcfg_path.read_text()) if qcfg_path.exists() else None

    if (model_dir / "geofield_cfg.json").exists():
        from geofield_distill.student import GeoFieldQwenStudent

        gcfg = json.loads((model_dir / "geofield_cfg.json").read_text())
        model = GeoFieldQwenStudent(
            gcfg["qwen_cfg"],
            swa_every=gcfg["swa_every"],
            swa_window=gcfg["swa_window"],
            d_key=gcfg["d_key"],
            rot_deadzone=gcfg["rot_deadzone"],
        )
        kind = "distill"
        extra = gcfg
    else:
        cfg_raw = json.loads((model_dir / "config.json").read_text())
        if "n_experts" in cfg_raw or "use_engram" in cfg_raw:
            from geofield_mlx.v5 import GeoFieldV5Config, GeoFieldV5MLX

            model = GeoFieldV5MLX(GeoFieldV5Config(**cfg_raw))
            kind = "v5"
        elif "loop_k" in cfg_raw or "surprise_gate" in cfg_raw:
            from geofield_mlx.v4 import GeoFieldV4Config, GeoFieldV4MLX

            model = GeoFieldV4MLX(GeoFieldV4Config(**cfg_raw))
            kind = "v4"
        else:
            from geofield_mlx.model import GeoFieldMLX, GeoFieldMLXConfig

            model = GeoFieldMLX(GeoFieldMLXConfig(**cfg_raw))
            kind = "v3"
        extra = cfg_raw

    model.set_dtype(mx.bfloat16)
    if qcfg is not None:
        nn.quantize(model, class_predicate=make_quant_predicate(qcfg))
        if "moe_bits" in qcfg:
            mb = int(qcfg["moe_bits"])
            mgs = int(qcfg.get("moe_group_size", qcfg.get("group_size", 64)))
            for _, mod in model.named_modules():
                if hasattr(mod, "quantize_experts"):
                    mod.quantize_experts(bits=mb, group_size=mgs)

    weights = mx.load(str(model_dir / "model.safetensors"))
    model.load_weights(list(weights.items()))
    mx.eval(model.parameters())
    meta = json.loads((model_dir / "meta.json").read_text()) if (model_dir / "meta.json").exists() else {}
    return model, kind, extra, meta, qcfg
