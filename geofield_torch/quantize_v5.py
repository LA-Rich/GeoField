"""Bit-Packed 4-Bit & 2-Bit MoE Quantizer for GeoField-Torch v5 Models.

Shrinks 3D-Muon-trained GeoField-v5-1.5B-MoE (~2.91 GB bf16) down to:
  - Q4     (~0.78 GB, 3.7x smaller): 4-bit affine group quantization across all Linear, Embedding, Engram, and MoE experts
  - Q2-MoE (~0.46 GB, 6.3x smaller!): 2-bit affine group quantization on all 32 routed MoE experts + 4-bit core/Engram!

Supports exact bit-packing (4 weights/byte for 2-bit, 2 weights/byte for 4-bit) with group_size=64,
clean disk serialization, and fast on-the-fly dequantization for verification & inference on CPU/MPS/CUDA.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import GeoFieldConfig, GeoFieldLM, GeoFieldMoEFFN


def pack_affine_group(w: torch.Tensor, bits: int = 4, group_size: int = 64) -> dict[str, torch.Tensor]:
    """Symmetric/affine per-group quantize & bit-pack along the last dimension of tensor `w`."""
    assert bits in (2, 4), f"Unsupported bits={bits}"
    orig_shape = tuple(w.shape)
    last_dim = orig_shape[-1]
    assert last_dim % group_size == 0, f"last_dim={last_dim} not divisible by group_size={group_size}"

    wf = w.detach().float().reshape(-1, last_dim // group_size, group_size)
    w_min = wf.amin(dim=-1, keepdim=True)
    w_max = wf.amax(dim=-1, keepdim=True)
    qmax = (1 << bits) - 1
    scale = ((w_max - w_min) / qmax).clamp_min(1e-8)
    q = torch.round((wf - w_min) / scale).clamp(0, qmax).to(torch.uint8)  # (N, G, gs)
    flat = q.reshape(-1)

    if bits == 4:
        packed = (flat[0::2] | (flat[1::2] << 4)).contiguous()
    else:
        packed = (
            flat[0::4]
            | (flat[1::4] << 2)
            | (flat[2::4] << 4)
            | (flat[3::4] << 6)
        ).contiguous()

    return {
        "packed": packed,
        "scales": scale.squeeze(-1).to(torch.float16).contiguous(),
        "biases": w_min.squeeze(-1).to(torch.float16).contiguous(),
        "shape": torch.tensor(orig_shape, dtype=torch.int32),
        "bits": torch.tensor(bits, dtype=torch.int32),
        "group_size": torch.tensor(group_size, dtype=torch.int32),
    }


def unpack_affine_group(qdict: dict[str, torch.Tensor], dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Unpack bit-packed affine group-quantized tensor back to `dtype`."""
    packed = qdict["packed"]
    scales = qdict["scales"].float()
    biases = qdict["biases"].float()
    orig_shape = tuple(int(x) for x in qdict["shape"].tolist())
    bits = int(qdict["bits"].item())
    gs = int(qdict["group_size"].item())

    if bits == 4:
        lo = packed & 0x0F
        hi = (packed >> 4) & 0x0F
        q = torch.stack([lo, hi], dim=-1).reshape(-1)
    else:
        b0 = packed & 0x03
        b1 = (packed >> 2) & 0x03
        b2 = (packed >> 4) & 0x03
        b3 = (packed >> 6) & 0x03
        q = torch.stack([b0, b1, b2, b3], dim=-1).reshape(-1)

    q = q.reshape(*scales.shape, gs).float()
    w = q * scales.unsqueeze(-1) + biases.unsqueeze(-1)
    return w.reshape(orig_shape).to(dtype)


def quantize_checkpoint(
    src_dir: str | Path,
    dst_dir: str | Path,
    bits: int = 4,
    moe_bits: int = 2,
    group_size: int = 64,
) -> dict:
    src = Path(src_dir)
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)

    cfg_dict = json.loads((src / "config.json").read_text())
    sd = torch.load(src / "model.pt", map_location="cpu", weights_only=True)

    q_state: dict[str, object] = {}
    for k, v in sd.items():
        if k.startswith("mtp_heads."):
            # Drop training-only MTP heads for compact deployment
            continue
        is_expert = ("experts_gate_up" in k) or ("experts_down" in k)
        if is_expert and v.ndim == 3 and v.shape[-1] % group_size == 0:
            q_state[k] = pack_affine_group(v, bits=moe_bits, group_size=group_size)
        elif v.ndim == 2 and min(v.shape) >= 64 and v.shape[-1] % group_size == 0:
            q_state[k] = pack_affine_group(v, bits=bits, group_size=group_size)
        else:
            q_state[k] = v.to(torch.bfloat16) if v.is_floating_point() else v

    cfg_dict["mtp_k"] = 1
    (dst / "config.json").write_text(json.dumps(cfg_dict, indent=2))
    qcfg = {"bits": bits, "moe_bits": moe_bits, "group_size": group_size, "source": str(src)}
    (dst / "quant_config.json").write_text(json.dumps(qcfg, indent=2))

    tmp = dst / "model_q.pt.tmp"
    torch.save(q_state, tmp)
    os.replace(tmp, dst / "model_q.pt")

    if (src / "meta.json").exists():
        (dst / "meta.json").write_text((src / "meta.json").read_text())

    src_mb = (src / "model.pt").stat().st_size / (1024 * 1024)
    dst_mb = (dst / "model_q.pt").stat().st_size / (1024 * 1024)
    return {
        "src_mb": round(src_mb, 2),
        "dst_mb": round(dst_mb, 2),
        "ratio": round(src_mb / max(dst_mb, 1e-6), 2),
        "bits": bits,
        "moe_bits": moe_bits,
        "group_size": group_size,
    }


def load_quantized_model(ckpt_dir: str | Path, device: str | torch.device = "cpu", dtype: torch.dtype = torch.bfloat16) -> GeoFieldLM:
    """Load a bit-packed Q4 / Q2-MoE checkpoint into a runnable GeoFieldLM (exact dequantized weights)."""
    ckpt_dir = Path(ckpt_dir)
    cfg = GeoFieldConfig.from_dict(json.loads((ckpt_dir / "config.json").read_text()))
    q_state = torch.load(ckpt_dir / "model_q.pt", map_location="cpu", weights_only=True)
    sd = {}
    for k, v in q_state.items():
        if isinstance(v, dict) and "packed" in v:
            sd[k] = unpack_affine_group(v, dtype=dtype)
        else:
            sd[k] = v.to(dtype) if (isinstance(v, torch.Tensor) and v.is_floating_point()) else v
    model = GeoFieldLM(cfg)
    model.load_state_dict(sd, strict=True)
    return model.to(device=device, dtype=dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--bits", type=int, default=4, choices=[2, 4])
    ap.add_argument("--moe-bits", type=int, default=2, choices=[2, 4])
    ap.add_argument("--group-size", type=int, default=64, choices=[32, 64, 128])
    args = ap.parse_args()
    res = quantize_checkpoint(args.src, args.dst, bits=args.bits, moe_bits=args.moe_bits, group_size=args.group_size)
    print(
        f"Quantized GeoField-Torch v5: {args.src} -> {args.dst}\n"
        f"  Format: {res['bits']}-bit core/Engram + {res['moe_bits']}-bit MoE experts (gs={res['group_size']})\n"
        f"  SSD Size: {res['src_mb']:.1f} MB -> {res['dst_mb']:.1f} MB ({res['ratio']:.2f}x smaller!)"
    )


if __name__ == "__main__":
    main()
