"""Unit tests for GeoField Turbo MLX Inference, Fused Metal Step, Quantization, and MTP-4 Speculation."""

from __future__ import annotations

import tempfile
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from geofield_mlx.fast_infer import GeoFieldTurboEngine, fuse_model_for_inference, load_geofield_any
from geofield_mlx.model import GeoFieldMLX, GeoFieldMLXConfig
from geofield_mlx.quantize import quantize_checkpoint
from geofield_mlx.v4 import GeoFieldV4Config, GeoFieldV4MLX


def test_fused_raw_proj_and_weight_fusion_parity():
    mx.random.seed(17)
    cfg = GeoFieldV4Config(
        vocab_size=256,
        d_model=128,
        n_heads=4,
        d_key=8,
        d_val=32,
        d_ff=256,
        n_core=4,
        loop_k=3,
        swa_every=4,
        swa_window=12,
        mtp_k=4,
        surprise_gate=True,
    )
    m = GeoFieldV4MLX(cfg)
    m.set_dtype(mx.float32)
    mx.eval(m.parameters())
    toks = mx.random.randint(0, 256, (1, 28))
    lg_batch = m(toks)
    mx.eval(lg_batch)

    eng = GeoFieldTurboEngine(m, dtype=mx.float32, fuse=True)
    cache = eng.init_cache(1)
    outs = []
    for t in range(28):
        lg, cache = eng.step(toks[:, t : t + 1], cache)
        outs.append(lg)
    lg_step = mx.stack(outs, axis=1)
    mx.eval(lg_step)
    diff = float(mx.max(mx.abs(lg_batch - lg_step)).item())
    assert diff < 1e-4, f"Batch vs fused turbo step diff too large: {diff}"


def test_mtp_speculative_exact_greedy_match():
    mx.random.seed(23)
    cfg = GeoFieldV4Config(
        vocab_size=128,
        d_model=64,
        n_heads=2,
        d_key=8,
        d_val=32,
        d_ff=128,
        n_core=4,
        loop_k=2,
        swa_every=4,
        swa_window=10,
        mtp_k=4,
        surprise_gate=True,
    )
    m = GeoFieldV4MLX(cfg)
    m.set_dtype(mx.float32)
    mx.eval(m.parameters())
    eng = GeoFieldTurboEngine(m, dtype=mx.float32, fuse=True)
    prompt = [1, 5, 12, 33, 7, 19, 42, 8, 9, 10, 11, 14]
    ids_t1, _ = eng.generate_greedy(prompt, max_new_tokens=32, use_mtp=False)
    ids_mtp, _ = eng.generate_greedy(prompt, max_new_tokens=32, use_mtp=True)
    assert ids_t1 == ids_mtp, f"MTP-4 mismatch!\nT1:  {ids_t1}\nMTP: {ids_mtp}"


def test_quantize_roundtrip_and_turbo_step():
    mx.random.seed(31)
    cfg = GeoFieldV4Config(
        vocab_size=256,
        d_model=128,
        n_heads=4,
        d_key=8,
        d_val=32,
        d_ff=256,
        n_core=4,
        loop_k=2,
        swa_every=4,
        swa_window=16,
        mtp_k=2,
        surprise_gate=True,
    )
    m = GeoFieldV4MLX(cfg)
    m.set_dtype(mx.bfloat16)
    mx.eval(m.parameters())
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "bf16"
        dst = Path(td) / "q4"
        m.save(src)
        res = quantize_checkpoint(src, dst, bits=4, group_size=64, drop_mtp=True)
        assert res["dst_mb"] < res["src_mb"]
        mq, kind, _, _, qcfg = load_geofield_any(dst)
        assert kind == "v4" and qcfg["bits"] == 4
        eng = GeoFieldTurboEngine(mq, fuse=True)
        ids, st = eng.generate_greedy([1, 2, 3, 4], max_new_tokens=16, use_mtp=False)
        assert len(ids) == 16 and st["tok_per_s"] > 0


if __name__ == "__main__":
    test_fused_raw_proj_and_weight_fusion_parity()
    test_mtp_speculative_exact_greedy_match()
    test_quantize_roundtrip_and_turbo_step()
    print("ALL TURBO MLX TESTS PASSED!")
