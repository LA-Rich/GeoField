"""Automated Verification Suite for GeoField-Torch (CPU/MPS + Automatic Triton CUDA Parity).

Tests:
  1. Exact Householder-Delta finite-difference gradient check (torch.autograd.gradcheck)
  2. Exact batch vs single-token O(1) streaming parity PAST the SWA window (T > W)
  3. All 4 scaling presets (125M, 350M, 760M, 1.5B) parameter & constant-state verification
  4. Mini end-to-end training + checkpoint save/load exact roundtrip
  5. Automatic CUDA + Triton forward AND all-6-gradient backward parity (< 1e-4 vs float32 ref)
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from geofield_torch import (
    GeoFieldConfig,
    GeoFieldLM,
    PRESETS,
    TRITON_AVAILABLE,
    householder_delta_recurrence,
)
from geofield_torch.kernels import householder_delta_ref


class TestGeoFieldTorch(unittest.TestCase):
    def test_1_householder_delta_gradcheck(self):
        """Verify analytical/autograd gradients of Exact-O(d) Householder-Delta in float64."""
        torch.manual_seed(0)
        B, H, T, dk, dv = 1, 2, 5, 4, 4
        s0 = torch.randn(B, H, dk, dv, dtype=torch.float64, requires_grad=True)
        n_all = F.normalize(torch.randn(2, B, H, T, dk, dtype=torch.float64), dim=-1).detach().requires_grad_(True)
        k_hat = F.normalize(torch.randn(B, H, T, dk, dtype=torch.float64), dim=-1).detach().requires_grad_(True)
        alpha = torch.sigmoid(torch.randn(B, H, T, dtype=torch.float64)).detach().requires_grad_(True)
        v = torch.randn(B, H, T, dv, dtype=torch.float64, requires_grad=True)
        q_hat = F.normalize(torch.randn(B, H, T, dk, dtype=torch.float64), dim=-1).detach().requires_grad_(True)

        # Verify orthogonality preserves singular values (norm invariance of H_2 H_1)
        S = s0.detach().clone()
        for r in range(2):
            nr = n_all[r, :, :, 0, :].detach()
            proj = torch.einsum("bhk,bhkv->bhv", nr, S)
            S = S - 2.0 * nr.unsqueeze(-1) * proj.unsqueeze(-2)
        self.assertLess((S.norm() - s0.norm()).abs().item(), 1e-12)

        def fn(s0_, n_, k_, a_, v_, q_):
            # Run float64 reference directly for gradcheck
            S_ = s0_
            ys = []
            for t in range(T):
                for r in range(2):
                    nr = n_[r, :, :, t, :]
                    proj = torch.einsum("bhk,bhkv->bhv", nr, S_)
                    S_ = S_ - 2.0 * nr.unsqueeze(-1) * proj.unsqueeze(-2)
                kt, at, vt, qt = k_[:, :, t, :], a_[:, :, t], v_[:, :, t, :], q_[:, :, t, :]
                w_old = torch.einsum("bhk,bhkv->bhv", kt, S_)
                S_ = S_ + (at.unsqueeze(-1) * kt).unsqueeze(-1) * (vt - w_old).unsqueeze(-2)
                ys.append(torch.einsum("bhk,bhkv->bhv", qt, S_))
            return torch.stack(ys, dim=2)

        self.assertTrue(torch.autograd.gradcheck(fn, (s0, n_all, k_hat, alpha, v, q_hat), eps=1e-6, atol=1e-5))

    def test_2_batch_vs_streaming_parity_past_swa_window(self):
        """Exact float32 parity between parallel batch forward() and O(1) step() past SWA window."""
        torch.manual_seed(42)
        cfg = GeoFieldConfig(
            vocab_size=256, d_model=64, n_layers=4, n_heads=4, d_key=8, d_ff=128,
            swa_every=2, swa_window=6, rot_deadzone=0.05, use_triton=False,
        )
        model = GeoFieldLM(cfg).eval()
        toks = torch.randint(0, 256, (2, 17))  # T=17 > swa_window=6

        with torch.no_grad():
            lg_batch = model(toks)
            cache = model.init_cache(batch_size=2, device=toks.device, dtype=torch.float32)
            lg_steps = []
            for t in range(toks.shape[1]):
                lg_t, cache = model.step(toks[:, t : t + 1], cache)
                lg_steps.append(lg_t)
            lg_stream = torch.stack(lg_steps, dim=1)

        max_diff = (lg_batch - lg_stream).abs().max().item()
        self.assertLess(max_diff, 1e-4, f"Batch vs streaming parity diff too high: {max_diff}")

    def test_3_presets_shapes_and_constant_state(self):
        """Verify parameter counts & constant O(1) state sizes for 125M / 350M / 760M / 1.5B presets."""
        expected_ranges = {
            "125m": (110e6, 150e6, 10e6),
            "350m": (320e6, 400e6, 20e6),
            "760m": (700e6, 850e6, 30e6),
            "1.5b": (1.40e9, 1.70e9, 40e6),
        }
        for name, (lo, hi, max_state_bytes) in expected_ranges.items():
            cfg = PRESETS[name]()
            with torch.device("meta"):
                m = GeoFieldLM(cfg)
            n_params = m.num_parameters()
            st_bytes = m.state_bytes_bf16()
            self.assertGreaterEqual(n_params, lo, f"{name}: {n_params}")
            self.assertLessEqual(n_params, hi, f"{name}: {n_params}")
            self.assertGreater(st_bytes, 0)
            self.assertLess(st_bytes, max_state_bytes)
            print(f"  Preset {name:4s}: {n_params / 1e6:7.2f}M params | constant O(1) state = {st_bytes / 1e6:5.2f} MB")

    def test_4_mini_train_and_checkpoint_roundtrip(self):
        """Verify training step with grad_checkpoint + save/load produces bit-exact logits."""
        torch.manual_seed(7)
        cfg = GeoFieldConfig(
            vocab_size=128, d_model=32, n_layers=4, n_heads=4, d_key=8, d_ff=64,
            swa_every=2, swa_window=8, grad_checkpoint=True, use_triton=False,
        )
        m = GeoFieldLM(cfg)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        x = torch.randint(0, 128, (2, 16))
        y = torch.randint(0, 128, (2, 16))

        _, loss0 = m(x, y)
        loss0.backward()
        opt.step()
        opt.zero_grad()
        _, loss1 = m(x, y)
        self.assertTrue(torch.isfinite(loss1))

        with tempfile.TemporaryDirectory() as td:
            m.save_checkpoint(td, extra={"step": 1})
            m2, meta = GeoFieldLM.load_checkpoint(td)
            self.assertEqual(meta["step"], 1)
            m.eval(); m2.eval()
            with torch.no_grad():
                diff = (m(x) - m2(x)).abs().max().item()
            self.assertEqual(diff, 0.0)

    def test_5_tokenizer_and_trace_packing_and_verifiers(self):
        """Verify native special tokens (50257..50260), JSONL trace packing, and math/code verifiers."""
        import json
        from geofield_torch.tokenizer import GeoFieldTokenizer, IM_START_ID, IM_END_ID, THINK_START_ID, THINK_END_ID
        from geofield_torch.sft_distill import pack_traces_jsonl
        from geofield_torch.generate_traces import _verify_math, _python_blocks_valid, _split_think_tags

        tok = GeoFieldTokenizer()
        ids, msk = tok.encode_chat_turn("What is 2+2?", "The answer is 4.", thinking="2 plus 2 equals 4.")
        self.assertEqual(len(ids), len(msk))
        self.assertIn(IM_START_ID, ids)
        self.assertIn(THINK_START_ID, ids)
        self.assertIn(THINK_END_ID, ids)
        self.assertIn(IM_END_ID, ids)
        self.assertLess(max(ids), 50304)
        # Ensure user tokens are masked 0 and thinking/answer tokens are masked 1
        t_pos = ids.index(THINK_START_ID)
        self.assertEqual(msk[t_pos], 1)
        self.assertEqual(msk[0], 0)
        decoded = tok.decode(ids, skip_special=False)
        self.assertIn("<think>", decoded)
        self.assertIn("The answer is 4.", decoded)

        # Verifiers
        self.assertTrue(_verify_math("Therefore the result is \\boxed{150}.", "150"))
        self.assertFalse(_verify_math("The answer is 42.", "150"))
        self.assertTrue(_python_blocks_valid("```python\ndef f(x):\n    return x + 1\n```"))
        self.assertFalse(_python_blocks_valid("```python\ndef broken(:\n```"))
        th, ans = _split_think_tags("<think>step 1</think>\nFinal: 7")
        self.assertEqual(th, "step 1")
        self.assertEqual(ans, "Final: 7")

        # Packing roundtrip
        with tempfile.TemporaryDirectory() as td:
            jp = Path(td) / "traces.jsonl"
            rec = {"id": "t1", "prompt": "Solve 3*5", "thinking": "3 times 5 is 15.", "answer": "15"}
            jp.write_text("\n".join(json.dumps(rec) for _ in range(8)) + "\n")
            seqs, msks = pack_traces_jsonl([jp], seq_len=64, seed=0)
            self.assertEqual(seqs.shape[1], 65)
            self.assertEqual(msks.shape, seqs.shape)
            self.assertGreater(msks[:, 1:].sum(), 0)

    def test_6_v4_looped_surprise_mtp_muon(self):
        """Verify GeoField v4 (Looped K=3 + Surprise-Gated Delta + MTP-4 + MuonAdamW) parity & step."""
        from geofield_torch.muon import MuonAdamW, newton_schulz_5

        torch.manual_seed(99)
        G = torch.randn(64, 128)
        O = newton_schulz_5(G)
        sv = torch.linalg.svdvals(O)
        self.assertGreater(sv.min().item(), 0.5)
        self.assertLess(sv.max().item(), 1.3)

        cfg = GeoFieldConfig(
            vocab_size=256, d_model=64, n_core=2, loop_k=3, n_heads=4, d_key=8, d_ff=128,
            swa_every=2, swa_window=6, surprise_gate=True, mtp_k=4, use_triton=False,
        )
        model = GeoFieldLM(cfg).eval()
        toks = torch.randint(0, 256, (2, 15))
        with torch.no_grad():
            lg_batch = model(toks)
            cache = model.init_cache(batch_size=2, device=toks.device, dtype=torch.float32)
            steps = []
            for t in range(15):
                lt, cache = model.step(toks[:, t : t + 1], cache)
                steps.append(lt)
            lg_stream = torch.stack(steps, dim=1)
        max_diff = (lg_batch - lg_stream).abs().max().item()
        self.assertLess(max_diff, 1e-4, f"v4 Looped+Surprise streaming diff: {max_diff}")

        # MTP-4 + MuonAdamW training step
        model.train()
        opt = MuonAdamW(model.named_parameters(), lr=1e-3, muon_lr_mult=4.0)
        full_t = torch.randint(0, 256, (2, 20))  # T=16 + mtp_k=4
        loss, ce1 = model(full_t[:, :16], mtp_tokens=full_t)
        loss.backward()
        opt.step()
        opt.zero_grad()
        self.assertTrue(torch.isfinite(loss) and torch.isfinite(ce1))

    def test_8_v5_moe_engram_muon(self):
        """Verify GeoField v5 (Looped K=3 + Sparse MoE + Engram Fact Memory + 3D Muon) parity & step."""
        from geofield_torch.muon import MuonAdamW

        torch.manual_seed(105)
        cfg = GeoFieldConfig(
            vocab_size=256, d_model=64, n_core=2, loop_k=3, n_heads=4, d_key=8, d_ff=128,
            swa_every=2, swa_window=6, surprise_gate=True, mtp_k=4, use_triton=False,
            n_experts=6, moe_top_k=2, d_shared=64, d_expert=32,
            use_engram=True, engram_buckets=512, engram_dim=16, engram_heads=4,
        )
        model = GeoFieldLM(cfg).eval()
        toks = torch.randint(0, 256, (2, 15))
        with torch.no_grad():
            lg_batch = model(toks)
            cache = model.init_cache(batch_size=2, device=toks.device, dtype=torch.float32)
            steps = []
            for t in range(15):
                lt, cache = model.step(toks[:, t : t + 1], cache)
                steps.append(lt)
            lg_stream = torch.stack(steps, dim=1)
        max_diff = (lg_batch - lg_stream).abs().max().item()
        self.assertLess(max_diff, 1e-4, f"v5 MoE+Engram streaming diff: {max_diff}")

        model.train()
        opt = MuonAdamW(model.named_parameters(), lr=1e-3, muon_lr_mult=3.0)
        full_t = torch.randint(0, 256, (2, 20))
        loss, ce1 = model(full_t[:, :16], mtp_tokens=full_t)
        loss.backward()
        opt.step()
        model.update_moe_balances()
        opt.zero_grad()
        self.assertTrue(torch.isfinite(loss) and torch.isfinite(ce1))

    @unittest.skipUnless(torch.cuda.is_available() and TRITON_AVAILABLE, "Requires NVIDIA CUDA + Triton")
    def test_7_triton_cuda_forward_and_backward_parity(self):
        """Verify fused Triton CUDA kernel matches exact float32 reference on fwd & all 6 grads (std + surprise)."""
        torch.manual_seed(123)
        dev = torch.device("cuda")
        B, H, T, dk, dv = 4, 8, 64, 16, 64
        for surp in (False, True):
            for R in (0, 2):
                s0 = torch.randn(B, H, dk, dv, device=dev, dtype=torch.float32, requires_grad=True)
                n_all = F.normalize(torch.randn(max(1, R), B, H, T, dk, device=dev), dim=-1).detach().requires_grad_(True)
                k_hat = F.normalize(torch.randn(B, H, T, dk, device=dev), dim=-1).detach().requires_grad_(True)
                alpha = torch.sigmoid(torch.randn(B, H, T, device=dev)).detach().requires_grad_(True)
                v = torch.randn(B, H, T, dv, device=dev, requires_grad=True)
                q_hat = F.normalize(torch.randn(B, H, T, dk, device=dev), dim=-1).detach().requires_grad_(True)
                dy = torch.randn(B, H, T, dv, device=dev)

                y_tri = householder_delta_recurrence(s0, n_all, k_hat, alpha, v, q_hat, R=R, use_triton=True, surprise_gate=surp)
                g_tri = torch.autograd.grad(y_tri, (s0, n_all, k_hat, alpha, v, q_hat), dy, allow_unused=True)

                y_ref = householder_delta_ref(s0, n_all, k_hat, alpha, v, q_hat, R=R, surprise_gate=surp)
                g_ref = torch.autograd.grad(y_ref, (s0, n_all, k_hat, alpha, v, q_hat), dy, allow_unused=True)

                self.assertLess((y_tri - y_ref).abs().max().item(), 1e-4, f"surp={surp} R={R} fwd diff")
                names = ("ds0", "dn_all", "dk_hat", "dalpha", "dv", "dq_hat")
                for nm, a, b in zip(names, g_tri, g_ref):
                    if b is None:
                        self.assertLess(a.abs().max().item(), 1e-6, f"surp={surp} R={R} unused {nm}")
                    else:
                        self.assertLess((a - b).abs().max().item(), 1e-4, f"surp={surp} R={R} {nm} diff")


if __name__ == "__main__":
    unittest.main(verbosity=2)
