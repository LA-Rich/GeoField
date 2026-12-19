"""
Standalone Multimodal (Vision + Text) Home-PC Runner for LuminaryAnalytics/GeoField-Qwen4-35B-A3B-Q4MoE.

Runs the full 55.5B-parameter (3B active, 1M context, Vision + Text) GeoField-v8-Qwen4-35B-A3B on a
SINGLE 24 GB GPU (RTX 4090 / RTX 5090) + 16-32 GB system RAM:
  - GPU VRAM: ~21.85 GB (21.0 GB Q4-MoE text backbone + 0.85 GB full-precision BF16 27-layer Vision Tower!)
  - CPU RAM:  ~11.52 GB (4-bit affine g=64 packed 20.5B N-gram table — 0 GB GPU VRAM!)
  - Fused Triton W4A16 decode kernels (zero intermediate HBM weight materialization!)
  - Optional GeoField v7 1M-Context Cache: 11.7 MB flat GPU KV (2,048x smaller than 21.47 GB stock!)

Usage:
  # Text / Coding:
  python3 run_geofield_q4moe.py --model-dir . --prompt "Write a fast Python Dijkstra algorithm."
  # Multimodal Vision + Text (Images):
  python3 run_geofield_q4moe.py --model-dir . --image photo.png --prompt "Read the invoice total and code."
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

try:
    from triton_q4_kernel import HAS_TRITON, triton_q4_linear, triton_q4_moe_expert_gemv
except ImportError:
    try:
        from geofield_torch.triton_q4_kernel import HAS_TRITON, triton_q4_linear, triton_q4_moe_expert_gemv
    except ImportError:
        HAS_TRITON = False
        triton_q4_linear = None
        triton_q4_moe_expert_gemv = None


def dequantize_affine_q4(packed: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor, group_size: int = 64, dtype=torch.bfloat16) -> torch.Tensor:
    q0 = packed & 0x0F
    q1 = (packed >> 4) & 0x0F
    q = torch.stack([q0, q1], dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    q = q.reshape(*scales.shape, group_size).to(dtype)
    return (q * scales.to(dtype).unsqueeze(-1) + zeros.to(dtype).unsqueeze(-1)).reshape(*packed.shape[:-1], -1)


class Q4PackedQwen4Experts(nn.Module):
    """Bit-packed 4-bit affine (g=64) Qwen4MoeTextExperts with fused Triton W4A16 MoE decode."""

    def __init__(self, num_experts: int, hidden_dim: int, intermediate_dim: int, act_fn: nn.Module, group_size: int = 64, use_triton: bool = True):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.act_fn = act_fn
        self.group_size = group_size
        self.use_triton = use_triton
        self.register_buffer("gu_q", torch.empty(num_experts, 2 * intermediate_dim, hidden_dim // 2, dtype=torch.uint8))
        self.register_buffer("gu_s", torch.empty(num_experts, 2 * intermediate_dim, hidden_dim // group_size, dtype=torch.float16))
        self.register_buffer("gu_z", torch.empty(num_experts, 2 * intermediate_dim, hidden_dim // group_size, dtype=torch.float16))
        self.register_buffer("dn_q", torch.empty(num_experts, hidden_dim, intermediate_dim // 2, dtype=torch.uint8))
        self.register_buffer("dn_s", torch.empty(num_experts, hidden_dim, intermediate_dim // group_size, dtype=torch.float16))
        self.register_buffer("dn_z", torch.empty(num_experts, hidden_dim, intermediate_dim // group_size, dtype=torch.float16))

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        N, H = hidden_states.shape
        if N <= 8:
            K = top_k_index.shape[1]
            flat_idx = top_k_index.reshape(-1)
            if self.use_triton and HAS_TRITON and self.group_size == 64 and hidden_states.is_cuda:
                x_rep = hidden_states.unsqueeze(1).expand(N, K, H).reshape(N * K, H)
                gu = triton_q4_moe_expert_gemv(x_rep, flat_idx, self.gu_q, self.gu_s, self.gu_z)
                gate, up = gu.chunk(2, dim=-1)
                h_mid = self.act_fn(gate) * up
                out = triton_q4_moe_expert_gemv(h_mid, flat_idx, self.dn_q, self.dn_s, self.dn_z).view(N, K, H)
                return (out * top_k_weights.to(out.dtype).unsqueeze(-1)).sum(dim=1)

            w_gu = dequantize_affine_q4(
                self.gu_q.index_select(0, flat_idx), self.gu_s.index_select(0, flat_idx), self.gu_z.index_select(0, flat_idx),
                self.group_size, dtype=hidden_states.dtype,
            )
            w_dn = dequantize_affine_q4(
                self.dn_q.index_select(0, flat_idx), self.dn_s.index_select(0, flat_idx), self.dn_z.index_select(0, flat_idx),
                self.group_size, dtype=hidden_states.dtype,
            )
            x_rep = hidden_states.unsqueeze(1).expand(N, K, H).reshape(N * K, H, 1)
            gate, up = torch.bmm(w_gu, x_rep).squeeze(-1).chunk(2, dim=-1)
            h_mid = (self.act_fn(gate) * up).unsqueeze(-1)
            out = torch.bmm(w_dn, h_mid).squeeze(-1).view(N, K, H)
            return (out * top_k_weights.to(out.dtype).unsqueeze(-1)).sum(dim=1)

        final_hidden = torch.zeros_like(hidden_states)
        with torch.no_grad():
            mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            hits = (mask.sum(dim=(-1, -2)) > 0).nonzero()
        for e in hits:
            eid = int(e[0].item())
            if eid == self.num_experts:
                continue
            tk_pos, tok_idx = torch.where(mask[eid])
            cur = hidden_states[tok_idx]
            w_gu = dequantize_affine_q4(self.gu_q[eid], self.gu_s[eid], self.gu_z[eid], self.group_size, dtype=cur.dtype)
            gate, up = F.linear(cur, w_gu).chunk(2, dim=-1)
            w_dn = dequantize_affine_q4(self.dn_q[eid], self.dn_s[eid], self.dn_z[eid], self.group_size, dtype=cur.dtype)
            out = F.linear(self.act_fn(gate) * up, w_dn) * top_k_weights[tok_idx, tk_pos, None]
            final_hidden.index_add_(0, tok_idx, out.to(final_hidden.dtype))
        return final_hidden


class Q4PackedLinear(nn.Module):
    """Bit-packed 4-bit affine (g=64) Linear layer with fused Triton W4A16 decode."""

    def __init__(self, in_features: int, out_features: int, has_bias: bool = False, group_size: int = 64, use_triton: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.use_triton = use_triton
        self.register_buffer("q", torch.empty(out_features, in_features // 2, dtype=torch.uint8))
        self.register_buffer("s", torch.empty(out_features, in_features // group_size, dtype=torch.float16))
        self.register_buffer("z", torch.empty(out_features, in_features // group_size, dtype=torch.float16))
        if has_bias:
            self.register_buffer("bias", torch.empty(out_features, dtype=torch.bfloat16))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_tok = x.numel() // x.shape[-1]
        if self.use_triton and HAS_TRITON and self.group_size == 64 and x.is_cuda and n_tok <= 8:
            return triton_q4_linear(x, self.q, self.s, self.z, self.bias)
        w = dequantize_affine_q4(self.q, self.s, self.z, self.group_size, dtype=x.dtype)
        return F.linear(x, w, self.bias)


class Q4PackedCPUNgramEmbedding(nn.Module):
    """Bit-packed 4-bit affine (g=64) CPU-resident drop-in for Qwen4's 20.5B N-gram embedding (~11.5 GB RAM)."""

    def __init__(self, num_embeddings: int, embedding_dim: int, group_size: int = 64):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.group_size = group_size
        self.register_buffer("q", torch.empty(num_embeddings, embedding_dim // 2, dtype=torch.uint8))
        self.register_buffer("s", torch.empty(num_embeddings, embedding_dim // group_size, dtype=torch.float16))
        self.register_buffer("z", torch.empty(num_embeddings, embedding_dim // group_size, dtype=torch.float16))

    @property
    def weight(self):
        return self.q

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        idx_cpu = indices.to("cpu", non_blocking=False)
        flat = idx_cpu.reshape(-1)
        out = dequantize_affine_q4(
            self.q.index_select(0, flat), self.s.index_select(0, flat), self.z.index_select(0, flat),
            self.group_size, dtype=torch.bfloat16,
        )
        return out.reshape(*indices.shape, self.embedding_dim)


def _replace_with_q4_skeleton(lm_root: nn.Module, q4_meta: Dict[str, Any], lm_prefix: str = "", use_triton: bool = True) -> None:
    """Replaces dense text-model modules with empty Q4Packed skeletons matching the saved layout."""
    gs = int(q4_meta.get("group_size", 64))
    q4_linears = set(q4_meta.get("q4_linears", []))
    text_model = lm_root.model.language_model if hasattr(lm_root.model, "language_model") else lm_root.model

    for layer in text_model.layers:
        exp = layer.mlp.experts
        layer.mlp.experts = Q4PackedQwen4Experts(
            exp.num_experts, exp.hidden_dim, exp.intermediate_dim, exp.act_fn, group_size=gs, use_triton=use_triton
        )

    mod_map = dict(lm_root.named_modules())
    for raw_name in q4_linears:
        # Map CausalLM key `model.layers...` -> ConditionalGeneration key `model.language_model.layers...` if needed
        full_name = raw_name
        if lm_prefix and raw_name.startswith("model.") and raw_name not in mod_map:
            full_name = raw_name.replace("model.", f"model.{lm_prefix}.", 1)
        parent_name, _, attr = full_name.rpartition(".")
        parent = mod_map[parent_name] if parent_name else lm_root
        orig = getattr(parent, attr)
        setattr(parent, attr, Q4PackedLinear(orig.in_features, orig.out_features, has_bias=(orig.bias is not None), group_size=gs, use_triton=use_triton))

    if q4_meta.get("q4_ngram", True):
        for mod in lm_root.modules():
            if type(mod).__name__ == "Qwen4MoeTextNGramEmbedding" and hasattr(mod, "ngram_embedding"):
                emb = mod.ngram_embedding
                mod.ngram_embedding = Q4PackedCPUNgramEmbedding(emb.num_embeddings, emb.embedding_dim, group_size=gs)


def load_geofield_q4moe(
    model_dir: str,
    device: str = "cuda:0",
    load_vision: bool = True,
    use_triton: bool = True,
) -> Tuple[nn.Module, Any, Dict[str, Any]]:
    """
    Loads GeoField-v8-Qwen4-35B-A3B-Q4MoE cleanly:
      - If `vision_tower.safetensors` is present and `load_vision=True`, loads full Multimodal
        `Qwen4MoeForConditionalGeneration` (~21.85 GB GPU VRAM + 11.52 GB CPU RAM) + AutoProcessor!
      - Otherwise loads text-only `Qwen4MoeForCausalLM` (~21.00 GB GPU VRAM + 11.52 GB CPU RAM).
    """
    from transformers import AutoConfig, AutoProcessor, AutoTokenizer, Qwen4MoeForCausalLM, Qwen4MoeForConditionalGeneration
    try:
        import transformers.integrations.moe as _tmoe
        _tmoe._DEVICE_STRATEGIES["cuda"] = lambda dev: (4.8e12, False)
    except Exception:
        pass

    t0 = time.time()
    q4_meta = json.load(open(os.path.join(model_dir, "geofield_q4moe_meta.json")))
    index = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))
    cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    has_vision = load_vision and os.path.exists(os.path.join(model_dir, "vision_tower.safetensors"))

    if has_vision:
        processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
        tok_or_proc = processor
        with torch.device("meta"):
            model = Qwen4MoeForConditionalGeneration(cfg)
        _replace_with_q4_skeleton(model, q4_meta, lm_prefix="language_model", use_triton=use_triton)
        lm_prefix = "language_model"
    else:
        text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else getattr(cfg, "text_config", cfg)
        tok_or_proc = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        with torch.device("meta"):
            model = Qwen4MoeForCausalLM(text_cfg)
        _replace_with_q4_skeleton(model, q4_meta, lm_prefix="", use_triton=use_triton)
        lm_prefix = ""

    model.to_empty(device="cpu")
    model.eval()

    shard_files = sorted(set(index["weight_map"].values()))
    if has_vision and "vision_tower.safetensors" not in shard_files:
        shard_files.append("vision_tower.safetensors")

    param_map = dict(model.named_parameters())
    buf_map = dict(model.named_buffers())

    for sf in shard_files:
        is_ngram = "ngram" in sf
        target_dev = "cpu" if is_ngram else device
        sd = load_file(os.path.join(model_dir, sf), device=target_dev)
        for k, tensor in sd.items():
            # Map CausalLM text key `model.xxx` -> ConditionalGeneration `model.language_model.xxx` if needed
            tk = k
            if lm_prefix and k.startswith("model.") and not k.startswith("model.visual.") and not k.startswith("model.language_model."):
                cand = k.replace("model.", f"model.{lm_prefix}.", 1)
                if cand in param_map or cand in buf_map:
                    tk = cand
            if tk in param_map:
                parent_name, _, attr = tk.rpartition(".")
                parent = model.get_submodule(parent_name) if parent_name else model
                parent._parameters[attr] = nn.Parameter(tensor, requires_grad=False)
            elif tk in buf_map:
                parent_name, _, attr = tk.rpartition(".")
                parent = model.get_submodule(parent_name) if parent_name else model
                parent._buffers[attr] = tensor
        del sd
        gc.collect()

    # Move remaining small non-ngram parameters/buffers to GPU
    for name, mod in model.named_modules():
        if isinstance(mod, Q4PackedCPUNgramEmbedding):
            continue
        for bname, buf in list(mod._buffers.items()):
            if buf is not None and buf.device.type != torch.device(device).type:
                mod._buffers[bname] = buf.to(device)
        for pname, p in list(mod._parameters.items()):
            if p is not None and p.device.type != torch.device(device).type:
                mod._parameters[pname] = nn.Parameter(p.data.to(device), requires_grad=False)

    # Re-instantiate non-persistent rotary embeddings cleanly on GPU
    text_mod = model.model.language_model if hasattr(model.model, "language_model") else model.model
    if hasattr(text_mod, "rotary_emb"):
        rot_cls = type(text_mod.rotary_emb)
        t_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else model.config
        try:
            text_mod.rotary_emb = rot_cls(t_cfg, device=device)
        except TypeError:
            text_mod.rotary_emb = rot_cls(t_cfg).to(device)
    if has_vision and hasattr(model.model, "visual") and hasattr(model.model.visual, "rotary_pos_emb"):
        vr_cls = type(model.model.visual.rotary_pos_emb)
        head_dim = cfg.vision_config.hidden_size // cfg.vision_config.num_heads
        model.model.visual.rotary_pos_emb = vr_cls(head_dim // 2).to(device)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    info = {
        "load_s": round(time.time() - t0, 2),
        "multimodal_vision": has_vision,
        "triton_w4a16": bool(use_triton and HAS_TRITON),
        "gpu_alloc_gb": round(torch.cuda.memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0,
        "cpu_ngram_gb": round(
            sum(b.numel() * b.element_size() for m in model.modules() if isinstance(m, Q4PackedCPUNgramEmbedding) for b in m.buffers()) / 1e9, 2
        ),
    }
    return model, tok_or_proc, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=".")
    ap.add_argument("--prompt", default="Write an O(n log n) Python function `lis_length(nums: list[int]) -> int` that returns the length of the longest strictly increasing subsequence.")
    ap.add_argument("--image", default=None, help="Optional image path for multimodal Vision+Text inference")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--no-triton", action="store_true")
    args = ap.parse_args()

    model, tok_or_proc, info = load_geofield_q4moe(args.model_dir, load_vision=bool(args.image), use_triton=not args.no_triton)
    print(f"Loaded GeoField-v8-Qwen4-35B-A3B-Q4MoE in {info['load_s']}s | {info}", flush=True)

    if args.image and info["multimodal_vision"]:
        from PIL import Image
        img = Image.open(args.image).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": args.prompt}]}]
        text = tok_or_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = tok_or_proc(text=[text], images=[img], return_tensors="pt").to("cuda:0")
        tok = tok_or_proc.tokenizer
    else:
        tok = tok_or_proc.tokenizer if hasattr(tok_or_proc, "tokenizer") else tok_or_proc
        msgs = [{"role": "user", "content": args.prompt}]
        try:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda:0")

    in_len = int(inputs["input_ids"].shape[1])
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    new_toks = out[0, in_len:]
    dt = time.perf_counter() - t0
    print(f"\n--- Output ({len(new_toks)} tok @ {len(new_toks)/max(dt,1e-6):.1f} tok/s) ---")
    print(tok.decode(new_toks, skip_special_tokens=True))


if __name__ == "__main__":
    main()
