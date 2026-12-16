"""Unit tests for GeoField (Multi-Head O(d) Orthogonal-Delta Sequence Model).

Verifies:
  1. Analytical gradients against centered finite differences (R=0,1,2; conv on/off; tied/untied; all/last pos).
  2. Exact parity between sequential forward(), O(log T) parallel_prefix_scan, and O(1)-memory streaming step().
  3. Non-expansiveness (spectral norm <= 1) of O(d) Householder-Delta state transition operators A_t.
  4. Checkpoint save/load round-trip and streaming generate().
"""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
import numpy as np

from geofield import (
    GeoFieldConfig,
    GeoFieldLM,
    count_params,
    load_checkpoint,
    save_checkpoint,
)
from geofield.bpe import ByteBPETokenizer
from geofield.export_cpp import export_gfbin
from geofield.layer import (
    build_affine_operators,
    householder_delta_seq_bwd,
    householder_delta_seq_fwd,
    sigmoid,
    unit_norm_fwd,
)


class TestGeoField(unittest.TestCase):
    def _check_gradients(self, cfg: GeoFieldConfig, all_positions: bool, seed: int):
        model = GeoFieldLM(cfg)
        params = model.init_params(seed=seed)
        rng = np.random.default_rng(seed + 100)
        B, T = 2, 7
        tokens = rng.integers(cfg.vocab_size, size=(B, T))
        out_c = cfg.out_dim()
        weights = (
            rng.standard_normal((B, T, out_c))
            if all_positions
            else rng.standard_normal((B, out_c))
        )

        logits, back = model.forward(params, tokens, all_positions=all_positions)
        grads = back(weights)

        eps = 1e-6
        max_rel = 0.0
        for name, arr in params.items():
            # Sample up to 6 entries per parameter tensor (covering all parameter groups thoroughly)
            flat_idx = rng.choice(arr.size, size=min(6, arr.size), replace=False)
            for idx in flat_idx:
                orig = arr.flat[idx]
                arr.flat[idx] = orig + eps
                lp, _ = model.forward(params, tokens, all_positions=all_positions)
                arr.flat[idx] = orig - eps
                lm, _ = model.forward(params, tokens, all_positions=all_positions)
                arr.flat[idx] = orig

                num = float(np.sum((lp - lm) * weights) / (2.0 * eps))
                ana = float(grads[name].flat[idx])
                denom = max(1.0, abs(num), abs(ana))
                rel = abs(num - ana) / denom
                if rel > max_rel:
                    max_rel = rel
                self.assertLess(
                    rel,
                    1e-6,
                    f"Grad mismatch for {name}[{idx}]: ana={ana:.8e} num={num:.8e} rel={rel:.3e}",
                )
        return max_rel

    def test_gradients_full_o_d_conv(self):
        cfg = GeoFieldConfig(
            vocab_size=9,
            d_model=10,
            n_layers=2,
            n_heads=2,
            d_key=3,
            d_val=4,
            n_householder=2,
            conv_kernel=4,
            d_ff=14,
            n_classes=0,
            tie_embeddings=False,
            dtype="float64",
        )
        max_rel = self._check_gradients(cfg, all_positions=True, seed=11)
        self.assertLess(max_rel, 1e-6)

    def test_gradients_deltanet_ablation_tied_last(self):
        cfg = GeoFieldConfig(
            vocab_size=8,
            d_model=10,
            n_layers=2,
            n_heads=2,
            d_key=4,
            d_val=3,
            n_householder=0,
            conv_kernel=0,
            d_ff=12,
            n_classes=0,
            tie_embeddings=True,
            learn_init_state=False,
            dtype="float64",
        )
        max_rel = self._check_gradients(cfg, all_positions=False, seed=22)
        self.assertLess(max_rel, 1e-6)

    def test_gradients_single_reflection_classifier(self):
        cfg = GeoFieldConfig(
            vocab_size=11,
            d_model=8,
            n_layers=1,
            n_heads=2,
            d_key=3,
            d_val=3,
            n_householder=1,
            conv_kernel=3,
            d_ff=10,
            n_classes=5,
            tie_embeddings=False,
            dtype="float64",
        )
        max_rel = self._check_gradients(cfg, all_positions=True, seed=33)
        self.assertLess(max_rel, 1e-6)

    def test_parallel_scan_and_streaming_parity(self):
        for R in (0, 2):
            for ck in (0, 4):
                cfg = GeoFieldConfig(
                    vocab_size=13,
                    d_model=12,
                    n_layers=2,
                    n_heads=3,
                    d_key=4,
                    d_val=5,
                    n_householder=R,
                    conv_kernel=ck,
                    d_ff=16,
                    dtype="float64",
                )
                model = GeoFieldLM(cfg)
                params = model.init_params(seed=40 + R * 10 + ck)
                rng = np.random.default_rng(99)
                B, T = 3, 19
                tokens = rng.integers(cfg.vocab_size, size=(B, T))

                lg_seq, _ = model.forward(params, tokens, all_positions=True, use_parallel_scan=False)
                lg_par, _ = model.forward(params, tokens, all_positions=True, use_parallel_scan=True)

                state = model.init_state(params=params, batch_size=B)
                lg_stream = np.empty_like(lg_seq)
                for t in range(T):
                    lg_t, state = model.step(params, tokens[:, t], state)
                    lg_stream[:, t, :] = lg_t

                diff_par = float(np.max(np.abs(lg_seq - lg_par)))
                diff_str = float(np.max(np.abs(lg_seq - lg_stream)))
                self.assertLess(diff_par, 1e-11, f"R={R} ck={ck} parallel diff={diff_par}")
                self.assertLess(diff_str, 1e-11, f"R={R} ck={ck} streaming diff={diff_str}")

    def test_transition_isometry_and_non_expansiveness(self):
        rng = np.random.default_rng(7)
        B, T, H, d, K, R = 2, 12, 4, 5, 6, 2
        n_seq = [unit_norm_fwd(rng.standard_normal((B, T, H, d)))[0] for _ in range(R)]
        k_hat = unit_norm_fwd(rng.standard_normal((B, T, H, d)))[0]
        alpha = sigmoid(rng.standard_normal((B, T, H, 1)) * 3.0)
        v = rng.standard_normal((B, T, H, K))

        # Pure Householder transport (alpha = 0) must be an EXACT isometry (all singular values == 1)!
        T_op, _ = build_affine_operators(n_seq, k_hat, np.zeros_like(alpha), v)
        svals_T = np.linalg.svd(T_op, compute_uv=False)
        self.assertLess(float(np.max(np.abs(svals_T - 1.0))), 1e-9)

        # Full Householder + Delta erasure operator must be strictly non-expansive (sigma_max <= 1)
        A_op, _ = build_affine_operators(n_seq, k_hat, alpha, v)
        svals_A = np.linalg.svd(A_op, compute_uv=False)
        self.assertLessEqual(float(np.max(svals_A)), 1.0 + 1e-12)

        # Identity escape: when g -> -30, pair collapses n2 -> n1 so H2 H1 == I EXACTLY!
        m = GeoFieldLM(GeoFieldConfig(vocab_size=8, d_model=8, n_heads=2, d_key=4, d_val=4, n_householder=2, dtype="float64"))
        p1 = rng.standard_normal((1, 4, 2, 4))
        p2 = rng.standard_normal((1, 4, 2, 4))
        g_off = np.full((1, 4, 2, 1), -30.0)
        n_id, _, _ = m._build_normals([p1, p2], [g_off])
        I_op, _ = build_affine_operators(n_id, np.zeros((1, 4, 2, 4)), np.zeros((1, 4, 2, 1)), np.zeros((1, 4, 2, 4)))
        eye = np.broadcast_to(np.eye(4), I_op.shape)
        self.assertLess(float(np.max(np.abs(I_op - eye))), 1e-11)

    def test_checkpoint_and_generate(self):
        cfg = GeoFieldConfig(
            vocab_size=16,
            d_model=16,
            n_layers=2,
            n_heads=2,
            d_key=4,
            d_val=4,
            n_householder=2,
            conv_kernel=4,
            d_ff=24,
            tie_embeddings=True,
            dtype="float32",
        )
        model = GeoFieldLM(cfg)
        params = model.init_params(seed=5)
        self.assertGreater(count_params(params), 0)

        tokens = np.array([[1, 4, 7, 2, 9]], dtype=np.int64)
        lg1, _ = model.forward(params, tokens, all_positions=True)

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "test.npz"
            save_checkpoint(ckpt, cfg, params, meta={"note": "unit_test"})
            model2, params2, meta = load_checkpoint(ckpt)
            self.assertEqual(meta["note"], "unit_test")
            lg2, _ = model2.forward(params2, tokens, all_positions=True)
            np.testing.assert_array_equal(lg1, lg2)

        gen = model.generate(params, [1, 4, 7], max_new_tokens=6, temperature=0.0)
        self.assertEqual(len(gen), 6)
        gen_samp = model.generate(params, [1, 4, 7], max_new_tokens=6, temperature=0.9, top_k=5, seed=3)
        self.assertEqual(len(gen_samp), 6)

    def test_cpp_engine_parity(self):
        cpp_bin = Path(__file__).resolve().parent / "geofield" / "geofield_cli"
        if not cpp_bin.exists():
            self.skipTest("geofield_cli binary not compiled")

        for cfg in [
            GeoFieldConfig(
                vocab_size=16, d_model=16, n_layers=2, n_heads=2, d_key=4, d_val=5,
                n_householder=2, conv_kernel=4, d_ff=24, tie_embeddings=False,
                learn_init_state=True, use_out_gate=False, dtype="float32",
            ),
            GeoFieldConfig(
                vocab_size=12, d_model=14, n_layers=2, n_heads=2, d_key=3, d_val=4,
                n_householder=0, conv_kernel=0, d_ff=20, tie_embeddings=True,
                learn_init_state=False, use_out_gate=True, dtype="float32",
            ),
        ]:
            model = GeoFieldLM(cfg)
            params = model.init_params(seed=77)
            toks = [1, 5, 3, 9, 2, 7, 4, 0, 8]
            st = model.init_state(params=params, batch_size=1)
            lg_py = None
            for t in toks:
                lg_py, st = model.step(params, np.array([t], dtype=np.int64), st)
            lg_py = lg_py[0]

            with tempfile.TemporaryDirectory() as td:
                gfbin = Path(td) / "m.gfbin"
                export_gfbin(gfbin, cfg, params)
                out = subprocess.check_output(
                    [str(cpp_bin), "--model", str(gfbin), "--verify-tokens", ",".join(map(str, toks))],
                    text=True,
                ).strip()
                lg_cpp = np.array([float(v) for v in out.split(",")], dtype=np.float32)
            max_diff = float(np.max(np.abs(lg_py - lg_cpp)))
            self.assertLess(max_diff, 1e-5, f"Python vs C++ logit mismatch: {max_diff}")

    def test_geofield_hybrid_swa_gradients_and_streaming(self):
        cfg = GeoFieldConfig(
            vocab_size=11,
            d_model=12,
            n_layers=3,
            n_heads=3,
            d_key=3,
            d_val=4,
            n_householder=2,
            conv_kernel=4,
            d_ff=16,
            swa_every=2,
            swa_window=5,
            dtype="float64",
        )
        max_rel = self._check_gradients(cfg, all_positions=True, seed=55)
        self.assertLess(max_rel, 1e-6)

        # Verify exact streaming parity even when T=19 >> swa_window=5!
        model = GeoFieldLM(cfg)
        params = model.init_params(seed=56)
        rng = np.random.default_rng(57)
        B, T = 2, 19
        tokens = rng.integers(cfg.vocab_size, size=(B, T))
        lg_batch, _ = model.forward(params, tokens, all_positions=True)

        st = model.init_state(params=params, batch_size=B)
        lg_stream = np.empty_like(lg_batch)
        for t in range(T):
            lg_t, st = model.step(params, tokens[:, t], st)
            lg_stream[:, t, :] = lg_t
        self.assertLess(float(np.max(np.abs(lg_batch - lg_stream))), 1e-11)

    def test_cpp_recurrence_kernel_parity(self):
        rng = np.random.default_rng(123)
        B, T, H, dk, dv, R = 4, 21, 3, 4, 5, 2
        s0 = rng.standard_normal((B, H, dk, dv)).astype(np.float32)
        n_hat = [unit_norm_fwd(rng.standard_normal((B, T, H, dk)).astype(np.float32))[0] for _ in range(R)]
        k_hat = unit_norm_fwd(rng.standard_normal((B, T, H, dk)).astype(np.float32))[0]
        alpha = sigmoid(rng.standard_normal((B, T, H, 1)).astype(np.float32))
        v = rng.standard_normal((B, T, H, dv)).astype(np.float32)
        q_hat = unit_norm_fwd(rng.standard_normal((B, T, H, dk)).astype(np.float32))[0]
        dy = rng.standard_normal((B, T, H, dv)).astype(np.float32)

        y_py, c_py = householder_delta_seq_fwd(s0, n_hat, k_hat, alpha, v, q_hat, use_cpp=False)
        g_py = householder_delta_seq_bwd(dy, c_py)
        y_cp, c_cp = householder_delta_seq_fwd(s0, n_hat, k_hat, alpha, v, q_hat, use_cpp=True)
        g_cp = householder_delta_seq_bwd(dy, c_cp)

        self.assertLess(float(np.max(np.abs(y_py - y_cp))), 1e-5)
        self.assertLess(float(np.max(np.abs(g_py[0] - g_cp[0]))), 1e-4)
        self.assertLess(float(np.max(np.abs(g_py[1][0] - g_cp[1][0]))), 1e-4)
        self.assertLess(float(np.max(np.abs(g_py[2] - g_cp[2]))), 1e-4)
        self.assertLess(float(np.max(np.abs(g_py[3] - g_cp[3]))), 1e-4)
        self.assertLess(float(np.max(np.abs(g_py[4] - g_cp[4]))), 1e-4)
        self.assertLess(float(np.max(np.abs(g_py[5] - g_cp[5]))), 1e-4)

    def test_bpe_and_cpp_hybrid_parity(self):
        cpp_bin = Path(__file__).resolve().parent / "geofield" / "geofield_cli"
        if not cpp_bin.exists():
            self.skipTest("geofield_cli binary not compiled")

        sample = (
            "The geometric model uses exact orthogonal Householder reflections.\n"
            "  def step(x, y): return x + y * 2  # constant O(1) memory!\n"
            "Alice traded with Bob, then painted the red car green.\n"
        ) * 8
        tok = ByteBPETokenizer.train(sample, vocab_size=300)
        self.assertEqual(tok.decode(tok.encode(sample)), sample)
        tok2 = ByteBPETokenizer.from_dict(tok.to_dict())
        self.assertEqual(tok2.encode(sample), tok.encode(sample))

        cfg = GeoFieldConfig(
            vocab_size=tok.vocab_size, d_model=16, n_layers=3, n_heads=4, d_key=4, d_val=4,
            n_householder=2, conv_kernel=4, d_ff=24, swa_every=2, swa_window=6,
            tie_embeddings=True, dtype="float32",
        )
        model = GeoFieldLM(cfg)
        params = model.init_params(seed=88)

        probe_text = "The geometric model uses  def step(x, y):  # 123\n"
        ids_py = tok.encode(probe_text)
        # Ensure we test past swa_window=6!
        self.assertGreater(len(ids_py), 10)

        st = model.init_state(params=params, batch_size=1)
        lg_py = None
        for t in ids_py:
            lg_py, st = model.step(params, np.array([t], dtype=np.int64), st)
        lg_py = lg_py[0]

        with tempfile.TemporaryDirectory() as td:
            gfbin = Path(td) / "hybrid_bpe.gfbin"
            export_gfbin(gfbin, cfg, params, tok.to_dict())
            enc_cpp = subprocess.check_output(
                [str(cpp_bin), "--model", str(gfbin), "--verify-encode", probe_text],
                text=True,
            ).strip()
            ids_cpp = [int(v) for v in enc_cpp.split(",")]
            self.assertEqual(ids_py, ids_cpp, "Python vs C++ BPE encoding mismatch!")

            out = subprocess.check_output(
                [str(cpp_bin), "--model", str(gfbin), "--verify-tokens", ",".join(map(str, ids_py))],
                text=True,
            ).strip()
            lg_cpp = np.array([float(v) for v in out.split(",")], dtype=np.float32)
        self.assertLess(float(np.max(np.abs(lg_py - lg_cpp))), 1e-5)


if __name__ == "__main__":
    unittest.main()
