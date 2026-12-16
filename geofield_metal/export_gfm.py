"""Export any quantized GeoField-H v4 OR Distilled Qwen GeoField-H checkpoint to .gfm binary format.

Supports Q4, Q3, Q2, and Mixed-Precision (q3_mixed / q2_mixed) checkpoints for:
  - `geofield_v4` (from-scratch Looped K=3 + Surprise-Gated Householder-Delta + Relative SWA)
  - `geofield_qwen` (distilled Qwen2.5-0.5B / Qwen3-4B / Qwen3-8B with RoPE GQA SWA)

Usage:
  uv run --no-project -p 3.12 --with mlx --with numpy --with huggingface_hub --with safetensors --with "tokenizers<1.0" \
    python -B -m geofield_metal.export_gfm --src results/geofield_distill/qwen05b_geofield_h_chat_q4 --dst results/geofield_distill/qwen05b_q4.gfm
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from geofield_mlx.fast_infer import fuse_model_for_inference, load_geofield_any

MAGIC = b"GFM1"
ALIGN = 256


class _Builder:
    def __init__(self):
        self.blobs: list[bytes] = []
        self.offset = 0
        self.tensors: dict[str, dict] = {}

    def _align(self):
        rem = self.offset % ALIGN
        if rem != 0:
            pad = ALIGN - rem
            self.blobs.append(b"\x00" * pad)
            self.offset += pad

    def add_f32(self, name: str, arr: mx.array):
        self._align()
        np_a = np.ascontiguousarray(np.array(arr.astype(mx.float32)), dtype=np.float32)
        raw = np_a.tobytes()
        self.tensors[name] = {
            "offset": self.offset,
            "nbytes": len(raw),
            "dtype": "f32",
            "shape": list(np_a.shape),
        }
        self.blobs.append(raw)
        self.offset += len(raw)

    def add_quant_linear(self, prefix: str, mod: nn.Module):
        if isinstance(mod, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
            self._align()
            w_np = np.ascontiguousarray(np.array(mod.weight), dtype=np.uint32)
            w_raw = w_np.tobytes()
            w_off = self.offset
            self.blobs.append(w_raw)
            self.offset += len(w_raw)

            self._align()
            s_np = np.ascontiguousarray(np.array(mod.scales.astype(mx.float16)), dtype=np.float16)
            s_raw = s_np.tobytes()
            s_off = self.offset
            self.blobs.append(s_raw)
            self.offset += len(s_raw)

            self._align()
            b_np = np.ascontiguousarray(np.array(mod.biases.astype(mx.float16)), dtype=np.float16)
            b_raw = b_np.tobytes()
            b_off = self.offset
            self.blobs.append(b_raw)
            self.offset += len(b_raw)

            has_bias = isinstance(mod, nn.QuantizedLinear) and ("bias" in mod)
            entry = {
                "kind": "quant",
                "bits": int(mod.bits),
                "group_size": int(mod.group_size),
                "out_dim": int(w_np.shape[0]),
                "in_dim": int(s_np.shape[1]) * int(mod.group_size),
                "w_offset": w_off,
                "w_nbytes": len(w_raw),
                "s_offset": s_off,
                "s_nbytes": len(s_raw),
                "b_offset": b_off,
                "b_nbytes": len(b_raw),
                "has_bias": has_bias,
            }
            if has_bias:
                self._align()
                bias_np = np.ascontiguousarray(np.array(mod.bias.astype(mx.float32)), dtype=np.float32)
                bias_raw = bias_np.tobytes()
                entry["bias_offset"] = self.offset
                entry["bias_nbytes"] = len(bias_raw)
                self.blobs.append(bias_raw)
                self.offset += len(bias_raw)
            self.tensors[prefix] = entry
        else:
            raise ValueError(f"Expected QuantizedLinear/QuantizedEmbedding for {prefix}, got {type(mod)}")


def _export_v4_block(b: _Builder, prefix: str, blk):
    from geofield_mlx.model import RelativeSWABlock

    b.add_f32(f"{prefix}.norm1", blk.norm1.weight)
    b.add_f32(f"{prefix}.norm2", blk.norm2.weight)
    b.add_quant_linear(f"{prefix}.w_o", blk.w_o)
    b.add_quant_linear(f"{prefix}.ffn.w_gate_up", blk.ffn._w_gate_up)
    b.add_quant_linear(f"{prefix}.ffn.w_down", blk.ffn.w_down)

    if isinstance(blk, RelativeSWABlock):
        b.add_quant_linear(f"{prefix}.w_qkv", blk._w_qkv)
        if blk.use_qk_norm:
            b.add_f32(f"{prefix}.q_norm", blk.q_norm.weight)
            b.add_f32(f"{prefix}.k_norm", blk.k_norm.weight)
        b.add_f32(f"{prefix}.rel_bias", blk.rel_bias)
    else:
        b.add_quant_linear(f"{prefix}.proj", blk.proj)
        b.add_f32(f"{prefix}.s0", blk.s0)
        if blk.cfg.conv_kernel > 1:
            b.add_f32(f"{prefix}.conv_w", blk.conv_w)
            b.add_f32(f"{prefix}.conv_b", blk.conv_b)
            b.add_f32(f"{prefix}.conv_scale", blk.conv_scale)


def export_gfm(src_dir: str | Path, dst_path: str | Path) -> dict:
    model, kind, extra, meta, qcfg = load_geofield_any(src_dir)
    if qcfg is None:
        raise ValueError(f"export_gfm requires a quantized checkpoint (got bf16 at {src_dir})")
    fuse_model_for_inference(model)
    b = _Builder()

    if kind == "v4":
        cfg = model.cfg
        b.add_quant_linear("embed", model.embed)
        b.add_f32("norm_f", model.norm_f.weight)
        _export_v4_block(b, "prelude", model.prelude)
        for i, blk in enumerate(model.core):
            _export_v4_block(b, f"core.{i}", blk)
        _export_v4_block(b, "coda", model.coda)
        b.add_f32("loop_emb", model.loop_emb)
        b.add_f32("loop_anchor", model.loop_anchor)
        header = {
            "arch": "geofield_v4",
            "vocab_size": int(cfg.vocab_size),
            "d_model": int(cfg.d_model),
            "n_heads": int(cfg.n_heads),
            "n_kv_heads": int(cfg.n_heads),
            "d_key": int(cfg.d_key),
            "d_val": int(cfg.d_val),
            "n_householder": int(cfg.n_householder),
            "conv_kernel": int(cfg.conv_kernel),
            "d_ff": int(cfg.d_ff),
            "n_core": int(cfg.n_core),
            "loop_k": int(cfg.loop_k),
            "n_layers": int(cfg.n_layers),
            "swa_every": int(cfg.swa_every),
            "swa_window": int(cfg.swa_window),
            "rot_deadzone": float(cfg.rot_deadzone),
            "rms_eps": 1e-5,
            "rope_theta": 10000.0,
            "qk_norm": bool(cfg.qk_norm),
            "surprise_gate": bool(cfg.surprise_gate),
            "tie_word_embeddings": True,
            "tensors": b.tensors,
        }
    elif kind == "distill":
        q = model.cfg
        D = int(q["hidden_size"])
        H = int(q["num_attention_heads"])
        H_kv = int(q["num_key_value_heads"])
        b.add_quant_linear("embed", model.model.embed_tokens)
        b.add_f32("norm_f", model.model.norm.weight)
        if not model.tie_word_embeddings:
            b.add_quant_linear("lm_head", model.lm_head)
        for i, layer in enumerate(model.model.layers):
            pfx = f"layers.{i}"
            b.add_f32(f"{pfx}.norm1", layer.input_layernorm.weight)
            b.add_f32(f"{pfx}.norm2", layer.post_attention_layernorm.weight)
            b.add_quant_linear(f"{pfx}.ffn.w_gate_up", layer.mlp._gate_up_proj)
            b.add_quant_linear(f"{pfx}.ffn.w_down", layer.mlp.down_proj)
            if layer.is_swa:
                b.add_quant_linear(f"{pfx}.w_qkv", layer.self_attn._qkv_proj)
                b.add_quant_linear(f"{pfx}.w_o", layer.self_attn.o_proj)
            else:
                b.add_quant_linear(f"{pfx}.proj", layer.self_attn.route_proj)
                b.add_quant_linear(f"{pfx}.v_proj", layer.self_attn.v_proj)
                b.add_quant_linear(f"{pfx}.w_o", layer.self_attn.o_proj)
                b.add_f32(f"{pfx}.s0", layer.self_attn.s0)
                b.add_f32(f"{pfx}.conv_w", layer.self_attn.conv_w)
                b.add_f32(f"{pfx}.conv_b", layer.self_attn.conv_b)
                b.add_f32(f"{pfx}.conv_scale", layer.self_attn.conv_scale)
        header = {
            "arch": "geofield_qwen",
            "vocab_size": int(q["vocab_size"]),
            "d_model": D,
            "n_heads": H,
            "n_kv_heads": H_kv,
            "d_key": int(model.d_key),
            "d_val": D // H,
            "n_householder": 2,
            "conv_kernel": 4,
            "d_ff": int(q["intermediate_size"]),
            "n_core": 0,
            "loop_k": 1,
            "n_layers": int(q["num_hidden_layers"]),
            "swa_every": int(model.swa_every),
            "swa_window": int(model.swa_window),
            "rot_deadzone": float(model.rot_deadzone),
            "rms_eps": float(q.get("rms_norm_eps", 1e-6)),
            "rope_theta": float(q.get("rope_theta", 1000000.0)),
            "qk_norm": False,
            "surprise_gate": False,
            "tie_word_embeddings": bool(model.tie_word_embeddings),
            "tensors": b.tensors,
        }
    else:
        raise ValueError(f"Unsupported kind={kind}")

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    prefix_len = 8 + len(hdr_bytes)
    pad = (ALIGN - (prefix_len % ALIGN)) % ALIGN
    data_start = prefix_len + pad

    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", len(hdr_bytes)))
        f.write(hdr_bytes)
        if pad:
            f.write(b"\x00" * pad)
        assert f.tell() == data_start
        for blob in b.blobs:
            f.write(blob)

    mb = dst.stat().st_size / (1024 * 1024)
    print(f"Exported [{header['arch']}] {src_dir} -> {dst} ({mb:.2f} MB, {len(b.tensors)} tensors)")
    return {"dst": str(dst), "mb": round(mb, 2), "arch": header["arch"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    args = ap.parse_args()
    export_gfm(args.src, args.dst)


if __name__ == "__main__":
    main()
