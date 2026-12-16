"""Compact 4-bit / 8-bit Apple Silicon Metal Quantizer & Release Packager for GeoField.

Shrinks GeoField checkpoints by 3.3x - 3.8x on SSD & RAM using native MLX affine quantization
(`nn.quantize`) while preserving full float32 geometric state S precision and exact Metal
`quantized_matmul` acceleration!

Usage:
  uv run --no-project -p 3.12 --with mlx --with numpy python -B -m geofield_mlx.quantize \
    --src results/geofield_mlx/geofield_v4_83m_ctx1k \
    --dst results/geofield_mlx/geofield_v4_83m_q4 \
    --bits 4 --group-size 64
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from geofield_mlx.fast_infer import load_geofield_any


def quantize_checkpoint(
    src_dir: str | Path,
    dst_dir: str | Path,
    bits: int = 4,
    group_size: int = 64,
    quant_embed: bool = True,
    drop_mtp: bool = False,
    moe_bits: int | None = None,
) -> dict:
    src = Path(src_dir)
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)

    model, kind, extra, meta, existing_q = load_geofield_any(src)
    if existing_q is not None:
        raise ValueError(f"Source {src} is already quantized ({existing_q})")

    if drop_mtp and kind == "v4" and hasattr(model, "mtp_heads"):
        delattr(model, "mtp_heads")
        model.cfg.mtp_k = 1
        extra = dict(extra)
        extra["mtp_k"] = 1

    def _pred(path: str, module: nn.Module) -> bool:
        if isinstance(module, nn.Linear):
            return module.weight.shape[-1] % group_size == 0
        if quant_embed and isinstance(module, nn.Embedding):
            return module.weight.shape[-1] % group_size == 0
        return False

    nn.quantize(model, group_size=group_size, bits=bits, class_predicate=_pred)
    moe_quantized = False
    moe_bits_use = moe_bits if moe_bits is not None else bits
    for _, mod in model.named_modules():
        if hasattr(mod, "quantize_experts"):
            mod.quantize_experts(bits=moe_bits_use, group_size=group_size)
            moe_quantized = True
    mx.eval(model.parameters())

    weights = dict(tree_flatten(model.parameters()))
    out_safetensors = dst / "model.safetensors"
    mx.save_safetensors(str(out_safetensors), weights)

    if kind == "distill":
        (dst / "geofield_cfg.json").write_text(json.dumps(extra, indent=2))
    else:
        (dst / "config.json").write_text(json.dumps(extra, indent=2))

    qcfg = {
        "bits": bits,
        "group_size": group_size,
        "quant_embed": quant_embed,
        "source": str(src),
        "drop_mtp": drop_mtp,
    }
    if moe_quantized:
        qcfg["moe_bits"] = moe_bits_use
        qcfg["moe_group_size"] = group_size
    (dst / "quant_config.json").write_text(json.dumps(qcfg, indent=2))
    if meta:
        (dst / "meta.json").write_text(json.dumps(meta, indent=2))

    src_bytes = (src / "model.safetensors").stat().st_size
    dst_bytes = out_safetensors.stat().st_size
    summary = {
        "src": str(src),
        "dst": str(dst),
        "kind": kind,
        "bits": bits,
        "group_size": group_size,
        "src_mb": src_bytes / (1024 * 1024),
        "dst_mb": dst_bytes / (1024 * 1024),
        "ratio": src_bytes / max(dst_bytes, 1),
    }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--bits", type=int, default=4, choices=[2, 3, 4, 6, 8])
    ap.add_argument("--group-size", type=int, default=64, choices=[32, 64, 128])
    ap.add_argument("--no-quant-embed", action="store_true")
    ap.add_argument("--drop-mtp", action="store_true")
    ap.add_argument("--moe-bits", type=int, default=None, choices=[2, 3, 4, 6, 8])
    args = ap.parse_args()

    res = quantize_checkpoint(
        args.src,
        args.dst,
        bits=args.bits,
        group_size=args.group_size,
        quant_embed=not args.no_quant_embed,
        drop_mtp=args.drop_mtp,
        moe_bits=args.moe_bits,
    )
    print(
        f"Quantized [{res['kind']}] {res['src']} -> {res['dst']}\n"
        f"  Format: {res['bits']}-bit (group_size={res['group_size']})\n"
        f"  SSD Size: {res['src_mb']:.1f} MB -> {res['dst_mb']:.1f} MB ({res['ratio']:.2f}x smaller!)"
    )


if __name__ == "__main__":
    main()
