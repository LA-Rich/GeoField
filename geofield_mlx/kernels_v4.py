"""Fused Apple Metal GPU Kernels for Surprise-Gated Exact-O(d) Householder-Delta (GeoField v4).

Extends the proven Exact-O(d) Householder-Delta register kernel with predictive-coding
**Surprise-Gated Writes**:
  diff_j = v_j - (k_hat^T S_tr)_j
  r      = sqrt(mean_j(diff_j^2) + 1e-6)
  g_surp = r / (r + 1.0)
  a_eff  = alpha * (0.25 + 0.75 * g_surp)
  S_next = S_tr + a_eff * k_hat * diff^T

Predictable filler tokens (r ~ 0) shrink write gain by 4x (preserving associative capacity
for novel facts, numbers, and variable bindings), while high-surprise tokens trigger full
sharp orthogonal writes. Backward computes exact analytical gradients through r(diff) and
g_surp(r) in registers with zero extra passes!
"""

from __future__ import annotations

import mlx.core as mx

_FWD_SURP_SRC = r"""
    uint bh   = threadgroup_position_in_grid.x;
    uint j    = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg   = simdgroup_index_in_threadgroup;

    uint B  = k_hat_shape[0];
    uint T  = k_hat_shape[1];
    uint H  = k_hat_shape[2];
    uint dk = k_hat_shape[3];
    uint dv = v_shape[3];
    uint n_sg = (dv + 31) / 32;

    uint b = bh / H;
    uint h = bh % H;
    uint dk_dv = dk * dv;

    threadgroup float smem[4];
    threadgroup float shared_r;

    float s[16];
    uint s0_off = bh * dk_dv;
    if (j < dv) {
        for (uint i = 0; i < dk; ++i) s[i] = float(s0[s0_off + i * dv + j]);
        uint hist_base = (b * (T + 1) * H + h) * dk_dv;
        for (uint i = 0; i < dk; ++i) S_hist[hist_base + i * dv + j] = T_t(s[i]);
    }

    uint stride_n_r = B * T * H * dk;
    for (uint t = 0; t < T; ++t) {
        uint bth = (b * T + t) * H + h;
        uint koff = bth * dk;

        // 1) R exact orthogonal Householder reflections (beta === 1)
        if (j < dv) {
            for (uint r = 0; r < R_VAL; ++r) {
                uint noff = r * stride_n_r + bth * dk;
                float proj = 0.0f;
                for (uint i = 0; i < dk; ++i) proj += float(n_all[noff + i]) * s[i];
                float two_p = 2.0f * proj;
                for (uint i = 0; i < dk; ++i) s[i] -= two_p * float(n_all[noff + i]);
            }
        }

        // 2) Prediction error diff = v - k_hat^T S_tr & RMS surprise reduction
        float diff = 0.0f;
        if (j < dv) {
            float w_old = 0.0f;
            for (uint i = 0; i < dk; ++i) w_old += float(k_hat[koff + i]) * s[i];
            diff = float(v[bth * dv + j]) - w_old;
        }
        float sq_sg = simd_sum(diff * diff);
        if (lane == 0) smem[sg] = sq_sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (j == 0) {
            float tot_sq = 0.0f;
            for (uint si = 0; si < n_sg; ++si) tot_sq += smem[si];
            shared_r = sqrt(tot_sq / float(dv) + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3) Surprise-gated localized orthogonal Delta write & readout
        if (j < dv) {
            float rr = shared_r;
            float g_surp = rr / (rr + 1.0f);
            float a_eff = float(alpha[bth]) * (0.25f + 0.75f * g_surp);
            float a_diff = a_eff * diff;
            for (uint i = 0; i < dk; ++i) s[i] += a_diff * float(k_hat[koff + i]);

            uint h_off = ((b * (T + 1) + (t + 1)) * H + h) * dk_dv;
            for (uint i = 0; i < dk; ++i) S_hist[h_off + i * dv + j] = T_t(s[i]);

            float yj = 0.0f;
            for (uint i = 0; i < dk; ++i) yj += float(q_hat[koff + i]) * s[i];
            y_out[bth * dv + j] = T_t(yj);
        }
    }
"""

_BWD_SURP_SRC = r"""
    uint bh   = threadgroup_position_in_grid.x;
    uint j    = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg   = simdgroup_index_in_threadgroup;

    uint B  = k_hat_shape[0];
    uint T  = k_hat_shape[1];
    uint H  = k_hat_shape[2];
    uint dk = k_hat_shape[3];
    uint dv = v_shape[3];
    uint n_sg = (dv + 31) / 32;

    uint b = bh / H;
    uint h = bh % H;
    uint dk_dv = dk * dv;
    uint stride_n_r = B * T * H * dk;

    threadgroup float smem[4][16];
    threadgroup float shared_r;
    threadgroup float shared_da_eff;

    float dS[16];
    for (uint i = 0; i < dk; ++i) dS[i] = 0.0f;

    float S_hh0[16];
    float S_hh1[16];
    float S_tr[16];

    for (int t = int(T) - 1; t >= 0; --t) {
        uint bth = (b * T + uint(t)) * H + h;
        uint koff = bth * dk;
        uint prev_off = ((b * (T + 1) + uint(t)) * H + h) * dk_dv;
        uint next_off = ((b * (T + 1) + uint(t + 1)) * H + h) * dk_dv;

        // Recompute local Householder chain
        float proj0 = 0.0f, proj1 = 0.0f;
        if (j < dv) {
            for (uint i = 0; i < dk; ++i) S_hh0[i] = float(S_hist[prev_off + i * dv + j]);
            if (R_VAL >= 1) {
                uint n0_off = bth * dk;
                for (uint i = 0; i < dk; ++i) proj0 += float(n_all[n0_off + i]) * S_hh0[i];
                float tp0 = 2.0f * proj0;
                for (uint i = 0; i < dk; ++i) S_hh1[i] = S_hh0[i] - tp0 * float(n_all[n0_off + i]);
            }
            if (R_VAL >= 2) {
                uint n1_off = stride_n_r + bth * dk;
                for (uint i = 0; i < dk; ++i) proj1 += float(n_all[n1_off + i]) * S_hh1[i];
                float tp1 = 2.0f * proj1;
                for (uint i = 0; i < dk; ++i) S_tr[i] = S_hh1[i] - tp1 * float(n_all[n1_off + i]);
            } else if (R_VAL == 1) {
                for (uint i = 0; i < dk; ++i) S_tr[i] = S_hh1[i];
            } else {
                for (uint i = 0; i < dk; ++i) S_tr[i] = S_hh0[i];
            }
        }

        // 1) Backward through readout y = q_hat^T S_next
        float dyj = (j < dv) ? float(dy[bth * dv + j]) : 0.0f;
        for (uint i = 0; i < dk; ++i) {
            float contrib = (j < dv) ? (dyj * float(S_hist[next_off + i * dv + j])) : 0.0f;
            float sg_sum = simd_sum(contrib);
            if (lane == 0) smem[sg][i] = sg_sum;
            if (j < dv) dS[i] += float(q_hat[koff + i]) * dyj;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (j < dk) {
            float tot = 0.0f;
            for (uint s = 0; s < n_sg; ++s) tot += smem[s][j];
            dq_hat[koff + j] = T_t(tot);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2) Backward through Surprise-Gated Delta write
        float a = float(alpha[bth]);
        float w_old = 0.0f, dS_k = 0.0f;
        if (j < dv) {
            for (uint i = 0; i < dk; ++i) {
                float ki = float(k_hat[koff + i]);
                w_old += ki * S_tr[i];
                dS_k  += ki * dS[i];
            }
        }
        float diff = (j < dv) ? (float(v[bth * dv + j]) - w_old) : 0.0f;

        // Reduce err_sq and d_a_eff = sum_j (dS_k * diff) in parallel
        float sq_sg = simd_sum(diff * diff);
        float da_sg = simd_sum((j < dv) ? (dS_k * diff) : 0.0f);
        if (lane == 0) {
            smem[sg][0] = sq_sg;
            smem[sg][1] = da_sg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (j == 0) {
            float tot_sq = 0.0f;
            float tot_da = 0.0f;
            for (uint s = 0; s < n_sg; ++s) {
                tot_sq += smem[s][0];
                tot_da += smem[s][1];
            }
            float rr = sqrt(tot_sq / float(dv) + 1e-6f);
            shared_r = rr;
            shared_da_eff = tot_da;
            float g_surp = rr / (rr + 1.0f);
            dalpha[bth] = T_t(tot_da * (0.25f + 0.75f * g_surp));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float rr = shared_r;
        float g_surp = rr / (rr + 1.0f);
        float a_eff = a * (0.25f + 0.75f * g_surp);
        float d_r = (shared_da_eff * a * 0.75f) / ((rr + 1.0f) * (rr + 1.0f));
        float d_diff = (j < dv) ? (dS_k * a_eff + (d_r / (float(dv) * rr)) * diff) : 0.0f;
        if (j < dv) dv_out[bth * dv + j] = T_t(d_diff);

        for (uint i = 0; i < dk; ++i) {
            float contrib = (j < dv) ? (dS[i] * diff * a_eff - d_diff * S_tr[i]) : 0.0f;
            float sg_sum = simd_sum(contrib);
            if (lane == 0) smem[sg][i] = sg_sum;
            if (j < dv) dS[i] -= float(k_hat[koff + i]) * d_diff;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (j < dk) {
            float tot = 0.0f;
            for (uint s = 0; s < n_sg; ++s) tot += smem[s][j];
            dk_hat[koff + j] = T_t(tot);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3) Backward through R Householder reflections
        if (R_VAL >= 2) {
            uint n1_off = stride_n_r + bth * dk;
            float dS_n1 = 0.0f;
            if (j < dv) {
                for (uint i = 0; i < dk; ++i) dS_n1 += float(n_all[n1_off + i]) * dS[i];
            }
            float d_proj1 = -2.0f * dS_n1;
            for (uint i = 0; i < dk; ++i) {
                float contrib = (j < dv) ? (-2.0f * dS[i] * proj1 + d_proj1 * S_hh1[i]) : 0.0f;
                float sg_sum = simd_sum(contrib);
                if (lane == 0) smem[sg][i] = sg_sum;
                if (j < dv) dS[i] += float(n_all[n1_off + i]) * d_proj1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (j < dk) {
                float tot = 0.0f;
                for (uint s = 0; s < n_sg; ++s) tot += smem[s][j];
                dn_all[n1_off + j] = T_t(tot);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (R_VAL >= 1) {
            uint n0_off = bth * dk;
            float dS_n0 = 0.0f;
            if (j < dv) {
                for (uint i = 0; i < dk; ++i) dS_n0 += float(n_all[n0_off + i]) * dS[i];
            }
            float d_proj0 = -2.0f * dS_n0;
            for (uint i = 0; i < dk; ++i) {
                float contrib = (j < dv) ? (-2.0f * dS[i] * proj0 + d_proj0 * S_hh0[i]) : 0.0f;
                float sg_sum = simd_sum(contrib);
                if (lane == 0) smem[sg][i] = sg_sum;
                if (j < dv) dS[i] += float(n_all[n0_off + i]) * d_proj0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (j < dk) {
                float tot = 0.0f;
                for (uint s = 0; s < n_sg; ++s) tot += smem[s][j];
                dn_all[n0_off + j] = T_t(tot);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (j < dv) {
        uint s0_off = bh * dk_dv;
        for (uint i = 0; i < dk; ++i) ds0[s0_off + i * dv + j] = T_t(dS[i]);
    }
"""

_KERNEL_SURP_FWD = mx.fast.metal_kernel(
    name="gf_hh_delta_surp_fwd",
    input_names=["s0", "n_all", "k_hat", "alpha", "v", "q_hat"],
    output_names=["y_out", "S_hist"],
    source=_FWD_SURP_SRC,
)

_KERNEL_SURP_BWD = mx.fast.metal_kernel(
    name="gf_hh_delta_surp_bwd",
    input_names=["S_hist", "n_all", "k_hat", "alpha", "v", "q_hat", "dy"],
    output_names=["ds0", "dn_all", "dk_hat", "dalpha", "dv_out", "dq_hat"],
    source=_BWD_SURP_SRC,
)


def _make_surp_op(R: int):
    @mx.custom_function
    def op(s0, n_all, k_hat, alpha, v, q_hat):
        B, T, H, dk = k_hat.shape
        dv = v.shape[-1]
        dt = k_hat.dtype
        tg = max(32, ((dv + 31) // 32) * 32)
        y_out, _ = _KERNEL_SURP_FWD(
            inputs=[s0, n_all, k_hat, alpha, v, q_hat],
            template=[("T_t", dt), ("R_VAL", R)],
            grid=(B * H * tg, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(B, T, H, dv), (B, T + 1, H, dk, dv)],
            output_dtypes=[dt, dt],
        )
        return y_out

    @op.vjp
    def op_vjp(primals, cotangent, _output):
        s0, n_all, k_hat, alpha, v, q_hat = primals
        dy = cotangent
        B, T, H, dk = k_hat.shape
        dv = v.shape[-1]
        dt = k_hat.dtype
        tg = max(32, ((dv + 31) // 32) * 32)
        _, S_hist = _KERNEL_SURP_FWD(
            inputs=[s0, n_all, k_hat, alpha, v, q_hat],
            template=[("T_t", dt), ("R_VAL", R)],
            grid=(B * H * tg, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(B, T, H, dv), (B, T + 1, H, dk, dv)],
            output_dtypes=[dt, dt],
        )
        ds0, dn_all, dk_hat, dalpha, dv_out, dq_hat = _KERNEL_SURP_BWD(
            inputs=[S_hist, n_all, k_hat, alpha, v, q_hat, dy],
            template=[("T_t", dt), ("R_VAL", R)],
            grid=(B * H * tg, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[s0.shape, n_all.shape, k_hat.shape, alpha.shape, v.shape, q_hat.shape],
            output_dtypes=[dt, dt, dt, dt, dt, dt],
        )
        return (ds0, dn_all, dk_hat, dalpha, dv_out, dq_hat)

    return op


_SURP_OPS = {0: _make_surp_op(0), 1: _make_surp_op(1), 2: _make_surp_op(2)}


def householder_delta_surprise_metal(s0, n_all, k_hat, alpha, v, q_hat, R: int = 2):
    """Differentiable fused Metal GPU Surprise-Gated Exact-O(d) Householder-Delta op."""
    return _SURP_OPS[R](s0, n_all, k_hat, alpha, v, q_hat)


# =====================================================================
# Zero-History Fused Metal Inference Step / Chunk Kernels (T >= 1)
# =====================================================================

_STEP_SRC = r"""
    uint bh   = threadgroup_position_in_grid.x;
    uint j    = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg   = simdgroup_index_in_threadgroup;

    uint B  = k_hat_shape[0];
    uint T  = k_hat_shape[1];
    uint H  = k_hat_shape[2];
    uint dk = k_hat_shape[3];
    uint dv = v_shape[3];
    uint n_sg = (dv + 31) / 32;

    uint b = bh / H;
    uint h = bh % H;
    uint dk_dv = dk * dv;

    threadgroup float smem[4];
    threadgroup float shared_r;

    float s[16];
    uint s0_off = bh * dk_dv;
    if (j < dv) {
        for (uint i = 0; i < dk; ++i) s[i] = s_in[s0_off + i * dv + j];
    }

    uint stride_n_r = B * T * H * dk;
    for (uint t = 0; t < T; ++t) {
        uint bth = (b * T + t) * H + h;
        uint koff = bth * dk;

        if (j < dv) {
            for (uint r = 0; r < R_VAL; ++r) {
                uint noff = r * stride_n_r + bth * dk;
                float proj = 0.0f;
                for (uint i = 0; i < dk; ++i) proj += float(n_all[noff + i]) * s[i];
                float two_p = 2.0f * proj;
                for (uint i = 0; i < dk; ++i) s[i] -= two_p * float(n_all[noff + i]);
            }
        }

        float diff = 0.0f;
        if (j < dv) {
            float w_old = 0.0f;
            for (uint i = 0; i < dk; ++i) w_old += float(k_hat[koff + i]) * s[i];
            diff = float(v[bth * dv + j]) - w_old;
        }

        float a_eff = float(alpha[bth]);
        if (SURP_VAL != 0) {
            float sq_sg = simd_sum(diff * diff);
            if (lane == 0) smem[sg] = sq_sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (j == 0) {
                float tot_sq = 0.0f;
                for (uint si = 0; si < n_sg; ++si) tot_sq += smem[si];
                shared_r = sqrt(tot_sq / float(dv) + 1e-6f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float rr = shared_r;
            a_eff = a_eff * (0.25f + 0.75f * (rr / (rr + 1.0f)));
        }

        if (j < dv) {
            float a_diff = a_eff * diff;
            for (uint i = 0; i < dk; ++i) s[i] += a_diff * float(k_hat[koff + i]);

            if (HIST_VAL != 0) {
                uint h_off = ((b * T + t) * H + h) * dk_dv;
                for (uint i = 0; i < dk; ++i) s_out[h_off + i * dv + j] = s[i];
            }

            float yj = 0.0f;
            for (uint i = 0; i < dk; ++i) yj += float(q_hat[koff + i]) * s[i];
            y_out[bth * dv + j] = T_t(yj);
        }
    }

    if (HIST_VAL == 0 && j < dv) {
        for (uint i = 0; i < dk; ++i) s_out[s0_off + i * dv + j] = s[i];
    }
"""

_KERNEL_STEP = mx.fast.metal_kernel(
    name="gf_hh_delta_step",
    input_names=["s_in", "n_all", "k_hat", "alpha", "v", "q_hat"],
    output_names=["y_out", "s_out"],
    source=_STEP_SRC,
)


def householder_delta_step_metal(
    s_in: mx.array,
    n_all: mx.array,
    k_hat: mx.array,
    alpha: mx.array,
    v: mx.array,
    q_hat: mx.array,
    R: int = 2,
    surprise: bool = True,
    return_states: bool = False,
) -> tuple[mx.array, mx.array]:
    """Ultra-fast fused Metal inference kernel for T>=1 (single-token decode, MTP chunk, or prefill).

    Keeps geometric state S in float32 registers with zero S_hist writes when return_states=False.
    When return_states=True, s_out has shape (B, T, H, dk, dv) for exact O(1) speculative rollback.
    """
    B, T, H, dk = k_hat.shape
    dv = v.shape[-1]
    dt = k_hat.dtype
    tg = max(32, ((dv + 31) // 32) * 32)
    s_shape = (B, T, H, dk, dv) if return_states else (B, H, dk, dv)
    y_out, s_out = _KERNEL_STEP(
        inputs=[s_in.astype(mx.float32), n_all, k_hat, alpha, v, q_hat],
        template=[("T_t", dt), ("R_VAL", R), ("SURP_VAL", 1 if surprise else 0), ("HIST_VAL", 1 if return_states else 0)],
        grid=(B * H * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(B, T, H, dv), s_shape],
        output_dtypes=[dt, mx.float32],
    )
    return y_out, s_out


# =====================================================================
# Ultra-Fast Fused-Projection + Householder-Delta Metal Kernel (T >= 1)
# Computes unit-norms, deadzone-gated n2, sigmoids, reflections, surprise
# gate, delta write, and readout ALL in ONE Metal kernel in SRAM/registers!
# Eliminates ~25 tiny MLX kernel launches per GeoField layer per token!
# =====================================================================

_FUSED_PROJ_STEP_SRC = r"""
    uint bh   = threadgroup_position_in_grid.x;
    uint j    = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg   = simdgroup_index_in_threadgroup;

    uint B  = proj_h_shape[0];
    uint T  = proj_h_shape[1];
    uint H  = proj_h_shape[2];
    uint P  = proj_h_shape[3];
    uint dk = s_in_shape[2];
    uint dv = s_in_shape[3];
    uint n_sg = (dv + 31) / 32;

    uint b = bh / H;
    uint h = bh % H;
    uint dk_dv = dk * dv;
    uint n_pairs = R_VAL / 2;
    uint k_off = R_VAL * dk + n_pairs;
    uint a_off = k_off + dk;
    uint q_off = a_off + 1;
    uint v_off = q_off + dk;
    float dz = float(DZ_MILLI) * 0.001f;

    threadgroup float sh_n1[16];
    threadgroup float sh_n2[16];
    threadgroup float sh_k[16];
    threadgroup float sh_q[16];
    threadgroup float sh_a;
    threadgroup float smem[4];
    threadgroup float shared_r;

    float s[16];
    uint s0_off = bh * dk_dv;
    if (j < dv) {
        for (uint i = 0; i < dk; ++i) s[i] = s_in[s0_off + i * dv + j];
    }

    for (uint t = 0; t < T; ++t) {
        uint bth = (b * T + t) * H + h;
        uint base = bth * P;

        // Compute n1, n2, k_hat, q_hat, alpha in parallel inside SIMD group 0 (dk <= 16 <= 32)
        if (sg == 0) {
            bool active = (j < dk);
            if (R_VAL == 2) {
                float p0 = active ? float(proj_h[base + j]) : 0.0f;
                float sq0 = simd_sum(p0 * p0);
                float n1v = active ? (p0 * rsqrt(sq0 + 1e-6f)) : 0.0f;
                if (active) sh_n1[j] = n1v;

                float g_raw = float(proj_h[base + 2 * dk]);
                float sig_g = 1.0f / (1.0f + exp(-g_raw));
                float gamma = (dz > 0.0f) ? clamp((sig_g - dz) / (1.0f - dz), 0.0f, 1.0f) : sig_g;
                float p1 = active ? float(proj_h[base + dk + j]) : 0.0f;
                float raw2 = active ? (n1v + (2.0f * gamma) * p1) : 0.0f;
                float sq2 = simd_sum(raw2 * raw2);
                if (active) sh_n2[j] = raw2 * rsqrt(sq2 + 1e-6f);
            } else if (R_VAL == 1) {
                float p0 = active ? float(proj_h[base + j]) : 0.0f;
                float sq0 = simd_sum(p0 * p0);
                if (active) sh_n1[j] = p0 * rsqrt(sq0 + 1e-6f);
            }

            float kr = active ? float(proj_h[base + k_off + j]) : 0.0f;
            float sqk = simd_sum(kr * kr);
            if (active) sh_k[j] = kr * rsqrt(sqk + 1e-6f);

            float qr = active ? float(proj_h[base + q_off + j]) : 0.0f;
            float sqq = simd_sum(qr * qr);
            if (active) sh_q[j] = qr * rsqrt(sqq + 1e-6f);

            if (j == 0) {
                float ar = float(proj_h[base + a_off]);
                sh_a = 1.0f / (1.0f + exp(-ar));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 1) R orthogonal Householder reflections (reading n1/n2 from zero-latency SRAM)
        if (j < dv) {
            if (R_VAL >= 1) {
                float proj = 0.0f;
                for (uint i = 0; i < dk; ++i) proj += sh_n1[i] * s[i];
                float tp = 2.0f * proj;
                for (uint i = 0; i < dk; ++i) s[i] -= tp * sh_n1[i];
            }
            if (R_VAL >= 2) {
                float proj = 0.0f;
                for (uint i = 0; i < dk; ++i) proj += sh_n2[i] * s[i];
                float tp = 2.0f * proj;
                for (uint i = 0; i < dk; ++i) s[i] -= tp * sh_n2[i];
            }
        }

        // 2) Prediction error diff = v - k_hat^T S_tr
        float diff = 0.0f;
        if (j < dv) {
            float w_old = 0.0f;
            for (uint i = 0; i < dk; ++i) w_old += sh_k[i] * s[i];
            float vj = (SEP_V != 0) ? float(v_in[bth * dv + j]) : float(proj_h[base + v_off + j]);
            diff = vj - w_old;
        }

        float a_eff = sh_a;
        if (SURP_VAL != 0) {
            float sq_sg = simd_sum(diff * diff);
            if (lane == 0) smem[sg] = sq_sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (j == 0) {
                float tot_sq = 0.0f;
                for (uint si = 0; si < n_sg; ++si) tot_sq += smem[si];
                shared_r = sqrt(tot_sq / float(dv) + 1e-6f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float rr = shared_r;
            a_eff = a_eff * (0.25f + 0.75f * (rr / (rr + 1.0f)));
        }

        // 3) Localized orthogonal Delta write & readout
        if (j < dv) {
            float a_diff = a_eff * diff;
            for (uint i = 0; i < dk; ++i) s[i] += a_diff * sh_k[i];

            if (HIST_VAL != 0) {
                uint h_off = ((b * T + t) * H + h) * dk_dv;
                for (uint i = 0; i < dk; ++i) s_out[h_off + i * dv + j] = s[i];
            }

            float yj = 0.0f;
            for (uint i = 0; i < dk; ++i) yj += sh_q[i] * s[i];
            y_out[bth * dv + j] = T_t(yj);
        }
        if (T > 1) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (HIST_VAL == 0 && j < dv) {
        for (uint i = 0; i < dk; ++i) s_out[s0_off + i * dv + j] = s[i];
    }
"""

_KERNEL_FUSED_PROJ_STEP = mx.fast.metal_kernel(
    name="gf_hh_delta_fused_proj_step",
    input_names=["s_in", "proj_h", "v_in"],
    output_names=["y_out", "s_out"],
    source=_FUSED_PROJ_STEP_SRC,
)

_DUMMY_V_BY_DTYPE = {
    mx.bfloat16: mx.zeros((1,), dtype=mx.bfloat16),
    mx.float16: mx.zeros((1,), dtype=mx.float16),
    mx.float32: mx.zeros((1,), dtype=mx.float32),
}


def householder_delta_fused_proj_step_metal(
    s_in: mx.array,
    proj_h: mx.array,
    v_in: mx.array | None = None,
    R: int = 2,
    rot_deadzone: float = 0.05,
    surprise: bool = True,
    return_states: bool = False,
) -> tuple[mx.array, mx.array]:
    """Single-kernel fused routing + Householder-Delta + surprise gate + readout for T >= 1.

    proj_h: (B, T, H, P) raw output of block.proj(u) (or route_proj(u) when v_in is separate).
    v_in:   optional (B, T, H, dv) when value projection is separate (e.g., GeoFieldQwenStudent).
    """
    B, T, H, _ = proj_h.shape
    dk = s_in.shape[2]
    dv = s_in.shape[3]
    dt = proj_h.dtype
    tg = max(32, ((dv + 31) // 32) * 32)
    sep_v = 1 if v_in is not None else 0
    v_arg = v_in if v_in is not None else _DUMMY_V_BY_DTYPE[dt]
    dz_milli = int(round(float(rot_deadzone) * 1000.0))
    s_shape = (B, T, H, dk, dv) if return_states else (B, H, dk, dv)
    y_out, s_out = _KERNEL_FUSED_PROJ_STEP(
        inputs=[s_in, proj_h, v_arg],
        template=[
            ("T_t", dt),
            ("R_VAL", R),
            ("SURP_VAL", 1 if surprise else 0),
            ("HIST_VAL", 1 if return_states else 0),
            ("SEP_V", sep_v),
            ("DZ_MILLI", dz_milli),
        ],
        grid=(B * H * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(B, T, H, dv), s_shape],
        output_dtypes=[dt, mx.float32],
    )
    return y_out, s_out
