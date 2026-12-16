"""Compact binary exporter (.gfbin v2, magic GF02) for the standalone C++17 GeoField engine.

Supports:
  - Pure GeoField (R=0,1,2,...) AND GeoField-H hybrid models with constant-memory SWA layers
  - CharTokenizer (kind=0), ByteTokenizer (kind=1), and ByteBPETokenizer (kind=2)
"""

from __future__ import annotations

import struct
from pathlib import Path
import numpy as np

from .bpe import ByteBPETokenizer
from .model import GeoFieldConfig, load_checkpoint
from .tokenizer import CharTokenizer, tokenizer_from_dict


def export_gfbin(
    out_path: str | Path,
    cfg: GeoFieldConfig,
    params: dict[str, np.ndarray],
    tok_dict: dict | None = None,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_dim = cfg.out_dim()
    tied = 1 if (cfg.tie_embeddings and out_dim == cfg.vocab_size) else 0

    with open(out_path, "wb") as f:
        f.write(b"GF02")
        f.write(
            struct.pack(
                "<15i",
                cfg.vocab_size,
                cfg.d_model,
                cfg.n_layers,
                cfg.n_heads,
                cfg.d_key,
                cfg.d_val,
                cfg.n_householder,
                cfg.conv_kernel,
                cfg.d_ff,
                out_dim,
                tied,
                1 if cfg.learn_init_state else 0,
                1 if cfg.use_out_gate else 0,
                cfg.swa_every,
                cfg.swa_window,
            )
        )

        # Tokenizer table: 0=char, 1=byte, 2=bpe
        kind = tok_dict.get("kind") if tok_dict else "byte"
        if kind == "char":
            tok = tokenizer_from_dict(tok_dict)
            assert isinstance(tok, CharTokenizer)
            f.write(struct.pack("<i", 0))
            for s in tok.id_to_str:
                b = s.encode("utf-8")
                f.write(struct.pack("<I", len(b)))
                f.write(b)
        elif kind == "bpe":
            tok = tokenizer_from_dict(tok_dict)
            assert isinstance(tok, ByteBPETokenizer)
            f.write(struct.pack("<i", 2))
            f.write(struct.pack("<i", len(tok.merges)))
            for a, b in tok.merges:
                f.write(struct.pack("<2i", int(a), int(b)))
        else:
            f.write(struct.pack("<i", 1))

        def write_arr(name: str):
            arr = np.ascontiguousarray(params[name], dtype=np.float32)
            f.write(arr.tobytes())

        write_arr("emb")
        for l in range(cfg.n_layers):
            pre = f"l{l}_"
            write_arr(pre + "norm1")
            if cfg.is_swa_layer(l):
                write_arr(pre + "w_q")
                write_arr(pre + "w_k")
                write_arr(pre + "w_v")
                write_arr(pre + "w_o")
                write_arr(pre + "rel_bias")
            else:
                if cfg.conv_kernel > 1:
                    write_arr(pre + "conv_w")
                    write_arr(pre + "conv_b")
                    write_arr(pre + "conv_scale")
                write_arr(pre + "w_proj")
                write_arr(pre + "b_proj")
                if cfg.use_out_gate:
                    write_arr(pre + "w_ogate")
                    write_arr(pre + "b_ogate")
                write_arr(pre + "w_o")
                if cfg.learn_init_state:
                    write_arr(pre + "s0")
            write_arr(pre + "norm2")
            write_arr(pre + "w_gate")
            write_arr(pre + "w_up")
            write_arr(pre + "w_down")

        write_arr("norm_f")
        if not tied:
            write_arr("w_out")
        write_arr("b_out")

    return out_path


def export_checkpoint_to_gfbin(ckpt_path: str | Path, out_path: str | Path) -> Path:
    model, params, meta = load_checkpoint(ckpt_path)
    return export_gfbin(out_path, model.cfg, params, meta.get("tokenizer"))
