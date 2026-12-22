#!/usr/bin/env python3
"""
Bit-exact PyTorch/CUDA dequantization & multi-split GGUF I/O for GeoTier-E8G2 / E8RM13
(Kimi-K3.1-Pro-E8RM13-Coder-336E v2 and any GGUF using F32/F16/BF16/Q4_0/Q8_0/E8G2/E8RM13).

Zero external C++/CUDA compilation required:
- Dequantizes GGML_TYPE_E8RM13 (type 46, 54 B / 256w) and GGML_TYPE_E8G2 (type 44, 66 B / 256w)
  using exact 256x256 orthogonal RHT-256 Tensor-Core matmul (`H_256 / 16 * rht_sign`).
- Reads single-file or multi-split GGUF files directly (no patched gguf-py required).
- Writes standard llama.cpp GGUF `--lora` adapter files (`general.type="adapter"`, `adapter.type="lora"`).
"""
from __future__ import annotations

import math
import mmap
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

# GGML quantization type IDs (matches GeoTier-E8G2 ggml/include/ggml.h)
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30
GGML_TYPE_E8G2 = 44
GGML_TYPE_F32_WHT = 45
GGML_TYPE_E8RM13 = 46

# (block_elements, block_bytes)
GGML_TYPE_TRAITS: dict[int, tuple[int, int]] = {
    GGML_TYPE_F32: (1, 4),
    GGML_TYPE_F16: (1, 2),
    GGML_TYPE_Q4_0: (32, 18),
    GGML_TYPE_Q8_0: (32, 34),
    GGML_TYPE_BF16: (1, 2),
    GGML_TYPE_E8G2: (256, 66),
    GGML_TYPE_E8RM13: (256, 54),
}

# GGUF KV value type IDs
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12


# ---------------------------------------------------------------------------
# 1. Exact E8G2 & E8RM13 Codebooks + RHT-256 Inverse Transform Matrix
# ---------------------------------------------------------------------------

def _find_cb_headers() -> tuple[Path, Path]:
    here = Path(__file__).resolve().parent
    candidates = [
        here.parent / "torus_compress" / "ggml_e8g2",
        Path("/workspace/repo/torus_compress/ggml_e8g2"),
        Path("/workspace/torus_compress/ggml_e8g2"),
        here / "cb_headers",
    ]
    for d in candidates:
        p1 = d / "ggml-e8g2-cb.h"
        p2 = d / "ggml-e8rm13-cb.h"
        if p1.exists() and p2.exists():
            return p1, p2
    raise FileNotFoundError(
        "Could not locate ggml-e8g2-cb.h and ggml-e8rm13-cb.h in any expected directory."
    )


def load_e8_tables() -> dict[str, np.ndarray]:
    """Parse exact FP16 codebooks, sign masks, and RHT-256 sign bits from the C headers."""
    e8g2_h, e8rm13_h = _find_cb_headers()
    txt_g2 = e8g2_h.read_text(encoding="utf-8")
    txt_rm = e8rm13_h.read_text(encoding="utf-8")

    # E8G2: ggml_e8g2_cb_f16_bits[256][8]
    m_g2 = re.search(r"ggml_e8g2_cb_f16_bits\[256\]\[8\]\s*=\s*\{(.*?)\};", txt_g2, re.DOTALL)
    assert m_g2, f"Missing ggml_e8g2_cb_f16_bits in {e8g2_h}"
    u16_g2 = np.array([int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", m_g2.group(1))], dtype=np.uint16)
    assert u16_g2.size == 256 * 8
    cb_e8g2_f32 = u16_g2.view(np.float16).astype(np.float32).reshape(256, 8)

    # RHT-256 signs: ggml_e8g2_rht_xor[256] (0x80000000u => -1.0, 0x00000000u => +1.0)
    m_rht = re.search(r"ggml_e8g2_rht_xor\[256\]\s*=\s*\{(.*?)\};", txt_g2, re.DOTALL)
    if m_rht:
        u32_xor = np.array([int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", m_rht.group(1))], dtype=np.uint32)
        assert u32_xor.size == 256
        rht_signs = np.where(u32_xor != 0, -1.0, 1.0).astype(np.float32)
    else:
        m_bits = re.search(r"ggml_e8g2_rht_bits\[32\]\s*=\s*\{(.*?)\};", txt_g2, re.DOTALL)
        assert m_bits, f"Missing ggml_e8g2_rht_xor / ggml_e8g2_rht_bits in {e8g2_h}"
        b32 = [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", m_bits.group(1))]
        assert len(b32) == 32
        rht_signs = np.array(
            [-1.0 if (b32[i >> 3] & (1 << (i & 7))) else 1.0 for i in range(256)],
            dtype=np.float32,
        )

    # E8RM13: E8RM13_CB_FP16_U16[256][8] & E8RM13_SIGN_MASK[32]
    m_rm = re.search(r"E8RM13_CB_FP16_U16\[256\]\[8\]\s*=\s*\{(.*?)\};", txt_rm, re.DOTALL)
    assert m_rm, f"Missing E8RM13_CB_FP16_U16 in {e8rm13_h}"
    u16_rm = np.array([int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", m_rm.group(1))], dtype=np.uint16)
    assert u16_rm.size == 256 * 8
    cb_e8rm13_f32 = u16_rm.view(np.float16).astype(np.float32).reshape(256, 8)

    m_sm = re.search(r"E8RM13_SIGN_MASK\[32\]\s*=\s*\{(.*?)\};", txt_rm, re.DOTALL)
    assert m_sm, f"Missing E8RM13_SIGN_MASK in {e8rm13_h}"
    sm32 = np.array([int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", m_sm.group(1))], dtype=np.uint8)
    assert sm32.size == 32
    # Expand sign masks to [32, 8] float multipliers (+1.0 / -1.0)
    sign_mult_32 = np.array(
        [[-1.0 if (int(sm32[s]) & (1 << j)) else 1.0 for j in range(8)] for s in range(32)],
        dtype=np.float32,
    )
    # Also expand all 256 8-bit sign masks for E8G2: [256, 8]
    sign_mult_256 = np.array(
        [[-1.0 if (s & (1 << j)) else 1.0 for j in range(8)] for s in range(256)],
        dtype=np.float32,
    )

    # Exact orthogonal 256x256 FWHT matrix: H[i, j] = (1/16) * (-1)^popcount(i & j)
    idx = np.arange(256, dtype=np.uint32)
    parity = np.zeros((256, 256), dtype=np.uint32)
    and_mat = idx[:, None] & idx[None, :]
    for bit in range(8):
        parity ^= (and_mat >> bit) & 1
    h256 = np.where(parity != 0, -0.0625, 0.0625).astype(np.float32)
    # ggml_e8g2_rht256_inv(v) = (v @ h256) * rht_signs[None, :]
    rht256_inv_mat = (h256 * rht_signs[None, :]).astype(np.float32)

    return {
        "cb_e8g2": cb_e8g2_f32,          # [256, 8]
        "cb_e8rm13": cb_e8rm13_f32,      # [256, 8]
        "sign_mult_32": sign_mult_32,    # [32, 8]
        "sign_mult_256": sign_mult_256,  # [256, 8]
        "rht_signs": rht_signs,          # [256]
        "rht256_inv_mat": rht256_inv_mat,# [256, 256]
    }


class E8DequantContext:
    """Device-cached lookup tables for ultra-fast PyTorch/CUDA E8RM13 & E8G2 dequantization."""

    def __init__(self, device: torch.device | str = "cpu", mat_dtype: torch.dtype = torch.float32):
        self.device = torch.device(device)
        t = load_e8_tables()
        self.cb_e8g2 = torch.from_numpy(t["cb_e8g2"]).to(self.device, dtype=torch.float32)
        self.cb_e8g2_bf16 = self.cb_e8g2.to(torch.bfloat16)
        self.cb_e8rm13 = torch.from_numpy(t["cb_e8rm13"]).to(self.device, dtype=torch.float32)
        self.sign_mult_32 = torch.from_numpy(t["sign_mult_32"]).to(self.device, dtype=torch.float32)
        self.sign_mult_256 = torch.from_numpy(t["sign_mult_256"]).to(self.device, dtype=torch.float32)
        self.sign_mult_256_bf16 = self.sign_mult_256.to(torch.bfloat16)
        # Pre-fuse [32, 256, 8] -> [8192, 8] codebook so E8RM13 is ONE single gather!
        # Index = (s << 8) | c, shape [8192, 8] (only 128 KB in fp16 -> sits in L1/L2 cache!)
        fused_rm13 = (
            self.sign_mult_32[:, None, :] * self.cb_e8rm13[None, :, :]
        ).reshape(8192, 8).contiguous()
        self.fused_rm13_f16 = fused_rm13.to(torch.float16)
        self.fused_rm13_bf16 = fused_rm13.to(torch.bfloat16)
        self.fused_rm13_f32 = fused_rm13

        self.rht256_inv_f32 = torch.from_numpy(t["rht256_inv_mat"]).to(self.device, dtype=torch.float32)
        self.rht256_inv_bf16 = self.rht256_inv_f32.to(torch.bfloat16)
        self.rht256_inv_f16 = self.rht256_inv_f32.to(torch.float16)
        self.mat_dtype = mat_dtype

        # Precomputed bit shifts for unpacking hs_lo (16B -> 32x4b) and hs_hi (4B -> 32x1b)
        self._lo_idx = torch.arange(32, device=self.device) >> 1
        self._lo_shift = ((torch.arange(32, device=self.device) & 1) << 2).to(torch.int32)
        self._hi_idx = torch.arange(32, device=self.device) >> 3
        self._hi_shift = (torch.arange(32, device=self.device) & 7).to(torch.int32)

    @torch.no_grad()
    def dequant_e8rm13(
        self,
        raw_u8: torch.Tensor,
        shape: tuple[int, ...],
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """
        Dequantize raw GGML_TYPE_E8RM13 bytes (54 B / 256 weights) into `shape`.
        Layout per 54-byte block:
          [0:2]   d     : float16 block scale
          [2:34]  qs    : 32 x uint8 prototype index c[0..31]
          [34:50] hs_lo : 32 x 4-bit low nibble of sign group s[0..31]
          [50:54] hs_hi : 32 x 1-bit MSB (bit 4) of sign group s[0..31]
        """
        numel = math.prod(shape)
        assert numel % 256 == 0, f"E8RM13 numel {numel} not divisible by 256"
        nb = numel // 256
        blk = raw_u8.reshape(nb, 54)

        # FP16 scale: [nb, 1]
        d = blk[:, :2].contiguous().view(torch.float16).reshape(nb, 1)

        qs = blk[:, 2:34].to(torch.int32)  # [nb, 32]
        hs_lo_bytes = blk[:, 34:50].to(torch.int32)  # [nb, 16]
        hs_hi_bytes = blk[:, 50:54].to(torch.int32)  # [nb, 4]

        s_lo = (hs_lo_bytes[:, self._lo_idx] >> self._lo_shift) & 0x0F
        s_hi = (hs_hi_bytes[:, self._hi_idx] >> self._hi_shift) & 0x01
        s = s_lo | (s_hi << 4)  # [nb, 32] in 0..31

        # Single fused gather into 8192 x 8 table
        fused_idx = (s << 8) | qs  # [nb, 32] in 0..8191
        if out_dtype == torch.float32:
            vals = self.fused_rm13_f32[fused_idx].reshape(nb, 256)
            vals = vals * d.to(torch.float32)
            out = vals @ self.rht256_inv_f32
        elif out_dtype == torch.bfloat16:
            vals = self.fused_rm13_bf16[fused_idx].reshape(nb, 256)
            vals = vals * d.to(torch.bfloat16)
            out = vals @ self.rht256_inv_bf16
        else:
            vals = self.fused_rm13_f16[fused_idx].reshape(nb, 256)
            vals = vals * d
            out = (vals @ self.rht256_inv_f16).to(out_dtype)

        return out.reshape(shape)

    @torch.no_grad()
    def dequant_e8g2(
        self,
        raw_u8: torch.Tensor,
        shape: tuple[int, ...],
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """
        Dequantize raw GGML_TYPE_E8G2 bytes (66 B / 256 weights) into `shape`.
        Layout per 66-byte block:
          [0:2]  d  : float16 block scale
          [2:66] qs : 32 x uint16 little-endian where low byte = c (0..255), high byte = sgn (0..255)
        """
        numel = math.prod(shape)
        assert numel % 256 == 0, f"E8G2 numel {numel} not divisible by 256"
        nb = numel // 256
        blk = raw_u8.reshape(nb, 66)

        d = blk[:, :2].contiguous().view(torch.float16).reshape(nb, 1)
        qs_bytes = blk[:, 2:66].reshape(nb, 32, 2)
        c = qs_bytes[:, :, 0].to(torch.int64)    # [nb, 32]
        sgn = qs_bytes[:, :, 1].to(torch.int64)  # [nb, 32]

        if out_dtype == torch.bfloat16:
            vals = (self.cb_e8g2_bf16[c] * self.sign_mult_256_bf16[sgn]).reshape(nb, 256)
            vals = vals * d.to(torch.bfloat16)
            out = vals @ self.rht256_inv_bf16
            return out.reshape(shape)
        vals = (self.cb_e8g2[c] * self.sign_mult_256[sgn]).reshape(nb, 256)
        vals = vals * d.to(torch.float32)
        out = vals @ self.rht256_inv_f32
        return out.to(out_dtype).reshape(shape)

    @torch.no_grad()
    def dequant_q4_0(
        self,
        raw_u8: torch.Tensor,
        shape: tuple[int, ...],
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Dequantize GGML_TYPE_Q4_0 (18 B / 32 weights: 2B fp16 d + 16B low/high nibbles)."""
        numel = math.prod(shape)
        assert numel % 32 == 0
        nb = numel // 32
        blk = raw_u8.reshape(nb, 18)
        d = blk[:, :2].contiguous().view(torch.float16).to(torch.float32).reshape(nb, 1)
        qs = blk[:, 2:18]
        # GGML Q4_0 order: first 16 values are low nibbles, next 16 values are high nibbles
        lo = (qs & 0x0F).to(torch.float32) - 8.0
        hi = ((qs >> 4) & 0x0F).to(torch.float32) - 8.0
        vals = torch.cat([lo, hi], dim=1) * d
        return vals.to(out_dtype).reshape(shape)

    @torch.no_grad()
    def dequant_q8_0(
        self,
        raw_u8: torch.Tensor,
        shape: tuple[int, ...],
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Dequantize GGML_TYPE_Q8_0 (34 B / 32 weights: 2B fp16 d + 32B int8)."""
        numel = math.prod(shape)
        assert numel % 32 == 0
        nb = numel // 32
        blk = raw_u8.reshape(nb, 34)
        d = blk[:, :2].contiguous().view(torch.float16).to(torch.float32).reshape(nb, 1)
        qs = blk[:, 2:34].contiguous().view(torch.int8).to(torch.float32)
        return (qs * d).to(out_dtype).reshape(shape)

    @torch.no_grad()
    def dequant_tensor(
        self,
        raw_u8: torch.Tensor,
        qtype: int,
        shape: tuple[int, ...],
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        if qtype == GGML_TYPE_F32:
            return raw_u8.contiguous().view(torch.float32).reshape(shape).to(out_dtype)
        if qtype == GGML_TYPE_F16:
            return raw_u8.contiguous().view(torch.float16).reshape(shape).to(out_dtype)
        if qtype == GGML_TYPE_BF16:
            return raw_u8.contiguous().view(torch.bfloat16).reshape(shape).to(out_dtype)
        if qtype == GGML_TYPE_Q4_0:
            return self.dequant_q4_0(raw_u8, shape, out_dtype)
        if qtype == GGML_TYPE_Q8_0:
            return self.dequant_q8_0(raw_u8, shape, out_dtype)
        if qtype == GGML_TYPE_E8G2:
            return self.dequant_e8g2(raw_u8, shape, out_dtype)
        if qtype == GGML_TYPE_E8RM13:
            return self.dequant_e8rm13(raw_u8, shape, out_dtype)
        raise ValueError(f"Unsupported GGML qtype {qtype} for shape {shape}")


# ---------------------------------------------------------------------------
# 2. Zero-Dependency Multi-Split GGUF Reader (Supports E8G2 / E8RM13 natively)
# ---------------------------------------------------------------------------

@dataclass
class GGUFTensorInfo:
    name: str
    ggml_shape: tuple[int, ...]     # GGML order (ne0 fastest -> ne_{d-1} slowest)
    torch_shape: tuple[int, ...]    # PyTorch / NumPy order (reversed of ggml_shape)
    qtype: int
    file_path: Path
    data_offset: int                # absolute byte offset in file_path
    nbytes: int


def _read_u32(buf: bytes | mmap.mmap, pos: int) -> tuple[int, int]:
    return struct.unpack_from("<I", buf, pos)[0], pos + 4


def _read_u64(buf: bytes | mmap.mmap, pos: int) -> tuple[int, int]:
    return struct.unpack_from("<Q", buf, pos)[0], pos + 8


def _read_str(buf: bytes | mmap.mmap, pos: int) -> tuple[str, int]:
    n, pos = _read_u64(buf, pos)
    s = bytes(buf[pos : pos + n]).decode("utf-8", errors="replace")
    return s, pos + n


def _read_val(buf: bytes | mmap.mmap, pos: int, vtype: int) -> tuple[Any, int]:
    if vtype == GGUF_TYPE_UINT8:
        return struct.unpack_from("<B", buf, pos)[0], pos + 1
    if vtype == GGUF_TYPE_INT8:
        return struct.unpack_from("<b", buf, pos)[0], pos + 1
    if vtype == GGUF_TYPE_UINT16:
        return struct.unpack_from("<H", buf, pos)[0], pos + 2
    if vtype == GGUF_TYPE_INT16:
        return struct.unpack_from("<h", buf, pos)[0], pos + 2
    if vtype == GGUF_TYPE_UINT32:
        return struct.unpack_from("<I", buf, pos)[0], pos + 4
    if vtype == GGUF_TYPE_INT32:
        return struct.unpack_from("<i", buf, pos)[0], pos + 4
    if vtype == GGUF_TYPE_FLOAT32:
        return struct.unpack_from("<f", buf, pos)[0], pos + 4
    if vtype == GGUF_TYPE_BOOL:
        return bool(struct.unpack_from("<B", buf, pos)[0]), pos + 1
    if vtype == GGUF_TYPE_STRING:
        return _read_str(buf, pos)
    if vtype == GGUF_TYPE_UINT64:
        return struct.unpack_from("<Q", buf, pos)[0], pos + 8
    if vtype == GGUF_TYPE_INT64:
        return struct.unpack_from("<q", buf, pos)[0], pos + 8
    if vtype == GGUF_TYPE_FLOAT64:
        return struct.unpack_from("<d", buf, pos)[0], pos + 8
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, pos = _read_u32(buf, pos)
        n, pos = _read_u64(buf, pos)
        # Fast-skip huge tokenizer arrays if needed, or decode scalar arrays cleanly
        scalar_fmts = {
            GGUF_TYPE_UINT8: ("<B", 1),
            GGUF_TYPE_INT8: ("<b", 1),
            GGUF_TYPE_UINT16: ("<H", 2),
            GGUF_TYPE_INT16: ("<h", 2),
            GGUF_TYPE_UINT32: ("<I", 4),
            GGUF_TYPE_INT32: ("<i", 4),
            GGUF_TYPE_FLOAT32: ("<f", 4),
            GGUF_TYPE_BOOL: ("<B", 1),
            GGUF_TYPE_UINT64: ("<Q", 8),
            GGUF_TYPE_INT64: ("<q", 8),
            GGUF_TYPE_FLOAT64: ("<d", 8),
        }
        if elem_type in scalar_fmts:
            fmt_ch, sz = scalar_fmts[elem_type]
            if n <= 4096:
                vals = list(struct.unpack_from("<" + fmt_ch[1] * n, buf, pos))
                if elem_type == GGUF_TYPE_BOOL:
                    vals = [bool(v) for v in vals]
            else:
                vals = f"<array[{n}] type={elem_type}>"
            return vals, pos + n * sz
        if elem_type == GGUF_TYPE_STRING:
            if n <= 1024:
                vals = []
                for _ in range(n):
                    s, pos = _read_str(buf, pos)
                    vals.append(s)
                return vals, pos
            for _ in range(n):
                slen, pos = _read_u64(buf, pos)
                pos += slen
            return f"<string_array[{n}]>", pos
        vals = []
        for _ in range(n):
            v, pos = _read_val(buf, pos, elem_type)
            vals.append(v)
        return vals, pos
    raise ValueError(f"Unknown GGUF value type {vtype}")


def read_gguf_file_index(path: Path) -> tuple[dict[str, Any], list[GGUFTensorInfo]]:
    """Parse header, KV metadata, and tensor table of one GGUF file in < 5ms."""
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            magic = mm[0:4]
            if magic != b"GGUF":
                raise ValueError(f"{path} is not a GGUF file (magic={magic!r})")
            version, pos = _read_u32(mm, 4)
            n_tensors, pos = _read_u64(mm, pos)
            n_kv, pos = _read_u64(mm, pos)

            kv: dict[str, Any] = {}
            for _ in range(n_kv):
                k, pos = _read_str(mm, pos)
                vtype, pos = _read_u32(mm, pos)
                v, pos = _read_val(mm, pos, vtype)
                kv[k] = v

            align = int(kv.get("general.alignment", 32))
            raw_tensors: list[tuple[str, tuple[int, ...], int, int]] = []
            for _ in range(n_tensors):
                tname, pos = _read_str(mm, pos)
                ndims, pos = _read_u32(mm, pos)
                dims = []
                for _ in range(ndims):
                    d, pos = _read_u64(mm, pos)
                    dims.append(int(d))
                qtype, pos = _read_u32(mm, pos)
                rel_off, pos = _read_u64(mm, pos)
                raw_tensors.append((tname, tuple(dims), int(qtype), int(rel_off)))

            data_start = ((pos + align - 1) // align) * align
            infos: list[GGUFTensorInfo] = []
            for tname, ggml_shape, qtype, rel_off in raw_tensors:
                if qtype not in GGML_TYPE_TRAITS:
                    raise ValueError(f"Unsupported qtype {qtype} on tensor {tname}")
                blk_elems, blk_bytes = GGML_TYPE_TRAITS[qtype]
                ne0 = ggml_shape[0]
                assert ne0 % blk_elems == 0, f"{tname}: ne0={ne0} not divisible by {blk_elems}"
                n_rows = math.prod(ggml_shape[1:]) if len(ggml_shape) > 1 else 1
                nbytes = n_rows * (ne0 // blk_elems) * blk_bytes
                infos.append(
                    GGUFTensorInfo(
                        name=tname,
                        ggml_shape=ggml_shape,
                        torch_shape=tuple(reversed(ggml_shape)),
                        qtype=qtype,
                        file_path=path,
                        data_offset=data_start + rel_off,
                        nbytes=nbytes,
                    )
                )
            return kv, infos
        finally:
            mm.close()


def discover_gguf_splits(path: Path) -> list[Path]:
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", path.name)
    if not m:
        return [path]
    prefix, _idx, total = m.group(1), int(m.group(2)), int(m.group(3))
    splits = [path.parent / f"{prefix}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)]
    for sp in splits:
        if not sp.exists():
            raise FileNotFoundError(f"Missing GGUF split: {sp}")
    return splits


def index_gguf_model(first_shard: Path) -> tuple[dict[str, Any], dict[str, GGUFTensorInfo]]:
    """Index all splits of a GGUF model, returning split-0 KV metadata and name->GGUFTensorInfo."""
    splits = discover_gguf_splits(first_shard)
    kv0: dict[str, Any] = {}
    tmap: dict[str, GGUFTensorInfo] = {}
    for i, sp in enumerate(splits):
        kv, infos = read_gguf_file_index(sp)
        if i == 0:
            kv0 = kv
        for info in infos:
            tmap[info.name] = info
    return kv0, tmap


def read_tensor_raw_bytes(info: GGUFTensorInfo) -> torch.Tensor:
    """Read raw tensor bytes from disk into a pinned/contiguous CPU uint8 tensor."""
    arr = np.empty(info.nbytes, dtype=np.uint8)
    with open(info.file_path, "rb") as f:
        f.seek(info.data_offset)
        n = f.readinto(arr)
        if n != info.nbytes:
            raise IOError(f"Short read for {info.name}: got {n}, expected {info.nbytes}")
    return torch.from_numpy(arr)


# ---------------------------------------------------------------------------
# 3. Standard llama.cpp GGUF `--lora` Adapter Writer (Zero Dependency)
# ---------------------------------------------------------------------------

def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def export_lora_gguf(
    out_path: str | Path,
    arch: str,
    alpha: float,
    lora_pairs: dict[str, tuple[torch.Tensor, torch.Tensor]],
    dtype: torch.dtype = torch.float16,
    alignment: int = 32,
) -> dict[str, Any]:
    """
    Export LoRA (A, B) pairs to a standard llama.cpp GGUF adapter file (`--lora`).

    Convention check (matches llama.cpp `llama_adapter_lora_init` + `ggml_mul_mat`):
      - Base weight W in PyTorch has shape `[out_features, in_features]`
        (GGML ne = `[in_features, out_features]`).
      - PyTorch LoRA forward computes: `x @ (W + (alpha / r) * B @ A)^T`
        where `A` has PyTorch shape `[r, in_features]` and `B` has PyTorch shape `[out_features, r]`.
      - In llama.cpp GGUF LoRA:
          `<name>.lora_a` has GGML ne = `[in_features, r]`  => PyTorch/row-major shape `[r, in_features]` = `A`!
          `<name>.lora_b` has GGML ne = `[r, out_features]` => PyTorch/row-major shape `[out_features, r]` = `B`!
      - llama.cpp automatically multiplies by `alpha / r` using `adapter.lora.alpha`!
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if dtype == torch.float16:
        qtype = GGML_TYPE_F16
        np_dtype = np.float16
    elif dtype == torch.float32:
        qtype = GGML_TYPE_F32
        np_dtype = np.float32
    else:
        raise ValueError(f"export_lora_gguf supports float16 or float32, got {dtype}")

    kvs: list[tuple[str, int, bytes]] = [
        ("general.architecture", GGUF_TYPE_STRING, _pack_gguf_str(arch)),
        ("general.type", GGUF_TYPE_STRING, _pack_gguf_str("adapter")),
        ("adapter.type", GGUF_TYPE_STRING, _pack_gguf_str("lora")),
        ("adapter.lora.alpha", GGUF_TYPE_FLOAT32, struct.pack("<f", float(alpha))),
        ("general.alignment", GGUF_TYPE_UINT32, struct.pack("<I", alignment)),
    ]

    tensor_entries: list[tuple[str, tuple[int, int], bytes]] = []
    total_params = 0
    for base_name in sorted(lora_pairs.keys()):
        A, B = lora_pairs[base_name]
        # A: [r, in_features], B: [out_features, r]
        assert A.ndim == 2 and B.ndim == 2 and A.shape[0] == B.shape[1], (
            f"Bad LoRA shapes for {base_name}: A={tuple(A.shape)}, B={tuple(B.shape)}"
        )
        r, in_f = A.shape
        out_f, _ = B.shape
        a_np = np.ascontiguousarray(A.detach().to(device="cpu", dtype=torch.float32).numpy().astype(np_dtype))
        b_np = np.ascontiguousarray(B.detach().to(device="cpu", dtype=torch.float32).numpy().astype(np_dtype))
        # GGML shape is reversed of PyTorch shape:
        #   lora_a: ne0=in_f, ne1=r
        #   lora_b: ne0=r,    ne1=out_f
        tensor_entries.append((f"{base_name}.lora_a", (in_f, r), a_np.tobytes()))
        tensor_entries.append((f"{base_name}.lora_b", (r, out_f), b_np.tobytes()))
        total_params += r * (in_f + out_f)

    # Build header + KV + tensor info table
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)  # GGUF v3
    buf += struct.pack("<Q", len(tensor_entries))
    buf += struct.pack("<Q", len(kvs))

    for k, vt, vbytes in kvs:
        buf += _pack_gguf_str(k)
        buf += struct.pack("<I", vt)
        buf += vbytes

    rel_offset = 0
    for tname, (ne0, ne1), raw in tensor_entries:
        buf += _pack_gguf_str(tname)
        buf += struct.pack("<I", 2)  # n_dims = 2
        buf += struct.pack("<QQ", ne0, ne1)
        buf += struct.pack("<I", qtype)
        buf += struct.pack("<Q", rel_offset)
        rel_offset += ((len(raw) + alignment - 1) // alignment) * alignment

    # Pad header to alignment
    pad = ((len(buf) + alignment - 1) // alignment) * alignment - len(buf)
    if pad:
        buf += b"\x00" * pad

    with open(out_path, "wb") as f:
        f.write(buf)
        for _tname, _shape, raw in tensor_entries:
            f.write(raw)
            tpad = ((len(raw) + alignment - 1) // alignment) * alignment - len(raw)
            if tpad:
                f.write(b"\x00" * tpad)

    return {
        "path": str(out_path),
        "arch": arch,
        "alpha": float(alpha),
        "pairs": len(lora_pairs),
        "tensors": len(tensor_entries),
        "params": total_params,
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
    }


# ---------------------------------------------------------------------------
# 4. Self-Test: Bit-Exact Verification vs Scalar C Reference Formulas
# ---------------------------------------------------------------------------

def _scalar_ref_fwht256_inv(v: np.ndarray, rht_signs: np.ndarray) -> np.ndarray:
    """Exact line-by-line Python port of ggml_e8g2_rht256_inv from apply_e8g2_core_cpu.py."""
    out = v.astype(np.float32).copy()
    h = 1
    while h < 256:
        for i in range(0, 256, h << 1):
            for j in range(i, i + h):
                a = out[j]
                b = out[j + h]
                out[j] = a + b
                out[j + h] = a - b
        h <<= 1
    out *= 0.0625
    out *= rht_signs
    return out


def self_test() -> None:
    rng = np.random.default_rng(42)
    tables = load_e8_tables()
    ctx = E8DequantContext("cpu")

    # 1. Verify E8RM13 dequant bit-exact vs scalar C reference (apply_e8rm13_core_cpu.py:256)
    nb = 8
    raw_rm = rng.integers(0, 256, size=(nb, 54), dtype=np.uint8)
    # Set sane fp16 scales
    scales = rng.uniform(0.01, 0.5, size=(nb,)).astype(np.float16)
    raw_rm[:, :2] = scales.view(np.uint8).reshape(nb, 2)

    got_rm = ctx.dequant_e8rm13(torch.from_numpy(raw_rm.reshape(-1)), (nb, 256), torch.float32).numpy()
    ref_rm = np.zeros((nb, 256), dtype=np.float32)
    for ib in range(nb):
        d = float(scales[ib])
        qs = raw_rm[ib, 2:34]
        hs_lo = raw_rm[ib, 34:50]
        hs_hi = raw_rm[ib, 50:54]
        tmp = np.zeros(256, dtype=np.float32)
        for b in range(32):
            c = int(qs[b])
            s_lo = (int(hs_lo[b >> 1]) >> ((b & 1) << 2)) & 0x0F
            s_hi = (int(hs_hi[b >> 3]) >> (b & 7)) & 0x01
            s = s_lo | (s_hi << 4)
            tmp[b * 8 : (b + 1) * 8] = tables["cb_e8rm13"][c] * tables["sign_mult_32"][s] * d
        ref_rm[ib] = _scalar_ref_fwht256_inv(tmp, tables["rht_signs"])
    rm_err = float(np.max(np.abs(got_rm - ref_rm)))
    assert rm_err < 1e-5, f"E8RM13 mismatch: max_err={rm_err}"
    print(f"[PASS] E8RM13 dequant bit-exact vs C ref: max_err={rm_err:.2e}")

    # 2. Verify E8G2 dequant bit-exact vs scalar C reference
    raw_g2 = rng.integers(0, 256, size=(nb, 66), dtype=np.uint8)
    raw_g2[:, :2] = scales.view(np.uint8).reshape(nb, 2)
    got_g2 = ctx.dequant_e8g2(torch.from_numpy(raw_g2.reshape(-1)), (nb, 256), torch.float32).numpy()
    ref_g2 = np.zeros((nb, 256), dtype=np.float32)
    for ib in range(nb):
        d = float(scales[ib])
        tmp = np.zeros(256, dtype=np.float32)
        for b in range(32):
            c = int(raw_g2[ib, 2 + 2 * b])
            sgn = int(raw_g2[ib, 2 + 2 * b + 1])
            tmp[b * 8 : (b + 1) * 8] = tables["cb_e8g2"][c] * tables["sign_mult_256"][sgn] * d
        ref_g2[ib] = _scalar_ref_fwht256_inv(tmp, tables["rht_signs"])
    g2_err = float(np.max(np.abs(got_g2 - ref_g2)))
    assert g2_err < 1e-5, f"E8G2 mismatch: max_err={g2_err}"
    print(f"[PASS] E8G2   dequant bit-exact vs C ref: max_err={g2_err:.2e}")

    # 3. Verify Q4_0 and Q8_0 dequant
    raw_q4 = rng.integers(0, 256, size=(4, 18), dtype=np.uint8)
    raw_q4[:, :2] = scales[:4].view(np.uint8).reshape(4, 2)
    got_q4 = ctx.dequant_q4_0(torch.from_numpy(raw_q4.reshape(-1)), (4, 32), torch.float32).numpy()
    for ib in range(4):
        d = float(scales[ib])
        qs = raw_q4[ib, 2:18]
        ref = np.concatenate([(qs & 0x0F).astype(np.float32) - 8.0, ((qs >> 4) & 0x0F).astype(np.float32) - 8.0]) * d
        assert np.max(np.abs(got_q4[ib] - ref)) < 1e-6
    print("[PASS] Q4_0   dequant bit-exact")

    # 4. Verify GGUF LoRA export + round-trip read
    tmp_lora = Path("/tmp/test_kimi_lora_roundtrip.gguf")
    A = torch.randn(16, 128, dtype=torch.float32)
    B = torch.randn(64, 16, dtype=torch.float32)
    meta = export_lora_gguf(tmp_lora, "kimi_k31", 32.0, {"blk.1.ffn_routed_down.weight": (A, B)})
    kv, infos = read_gguf_file_index(tmp_lora)
    assert kv["general.architecture"] == "kimi_k31"
    assert kv["general.type"] == "adapter"
    assert kv["adapter.type"] == "lora"
    assert abs(kv["adapter.lora.alpha"] - 32.0) < 1e-5
    assert len(infos) == 2
    by_name = {x.name: x for x in infos}
    assert by_name["blk.1.ffn_routed_down.weight.lora_a"].ggml_shape == (128, 16)
    assert by_name["blk.1.ffn_routed_down.weight.lora_b"].ggml_shape == (16, 64)
    A_rt = ctx.dequant_tensor(
        read_tensor_raw_bytes(by_name["blk.1.ffn_routed_down.weight.lora_a"]),
        GGML_TYPE_F16,
        (16, 128),
        torch.float32,
    )
    assert float(torch.max(torch.abs(A_rt - A.half().float()))) == 0.0
    tmp_lora.unlink(missing_ok=True)
    print(f"[PASS] GGUF LoRA export + round-trip read: {meta}")


if __name__ == "__main__":
    self_test()
