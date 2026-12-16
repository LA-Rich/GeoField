#include <metal_stdlib>
using namespace metal;

// =========================================================================
// 1. Direct Q4 Embedding Lookup -> float32 activation x[0..D-1]
// =========================================================================
kernel void embed_q4(
    device const uint*  W        [[buffer(0)]],
    device const half*  scales   [[buffer(1)]],
    device const half*  biases   [[buffer(2)]],
    device const int*   tok_buf  [[buffer(3)]],
    device float*       out_x    [[buffer(4)]],
    constant uint&      D        [[buffer(5)]],
    constant uint&      gs       [[buffer(6)]],
    uint tid                     [[thread_position_in_grid]])
{
    if (tid >= D) return;
    uint tok = uint(tok_buf[0]);
    uint words_per_row = D / 8;
    uint groups_per_row = D / gs;
    uint g = tid / gs;
    uint w_idx = tid / 8;
    uint nib = (tid & 7) * 4;
    uint word = W[tok * words_per_row + w_idx];
    float q = float((word >> nib) & 0xFu);
    float s = float(scales[tok * groups_per_row + g]);
    float b = float(biases[tok * groups_per_row + g]);
    out_x[tid] = q * s + b;
}

// =========================================================================
// 2. Maximum-Occupancy 32-Lane Coalesced 2-Row/SIMD Quantized MatVec: Q4/Q3/Q2
//    - 32 contiguous lanes -> 100% coalesced 128-byte memory transactions!
//    - 2 rows per SIMD-group (8 rows per 128-thread TG) -> 2x register reuse of x!
//    - 0 bytes threadgroup SRAM -> 100% M3 Ultra GPU core occupancy!
// =========================================================================
struct QMVParams {
    uint N;        // out_dim (or d_ff for swiglu)
    uint K;        // in_dim
    uint gs;       // group_size (32 or 64)
    uint has_bias; // 0 or 1
    uint add_res;  // 0 = overwrite y, 1 = y[row] += total
};

kernel void qmv_q4(
    device const uint*   W        [[buffer(0)]],
    device const half*   scales   [[buffer(1)]],
    device const half*   biases   [[buffer(2)]],
    device const float*  bias_lin [[buffer(3)]],
    device const float*  x        [[buffer(4)]],
    device float*        y        [[buffer(5)]],
    constant QMVParams&  p        [[buffer(6)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]])
{
    uint row0 = tg_id * 8 + sg * 2;
    if (row0 >= p.N) return;
    bool has1 = (row0 + 1) < p.N;
    uint row1 = has1 ? (row0 + 1) : row0;

    uint K = p.K;
    uint gs = p.gs;
    uint words_per_row = K >> 3;
    uint groups_per_row = K / gs;
    uint w0_base = row0 * words_per_row, w1_base = row1 * words_per_row;
    uint s0_base = row0 * groups_per_row, s1_base = row1 * groups_per_row;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint w_off = lane; w_off < words_per_row; w_off += 32) {
        uint k0 = w_off << 3;
        uint g = k0 / gs;
        device const float4* xp = (device const float4*)(x + k0);
        float4 x0 = xp[0];
        float4 x1 = xp[1];
        float sum_x = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);

        uint wd0 = W[w0_base + w_off];
        float d0 = fma(float((wd0      ) & 0xFu), x0.x, fma(float((wd0 >>  4) & 0xFu), x0.y,
                   fma(float((wd0 >>  8) & 0xFu), x0.z, fma(float((wd0 >> 12) & 0xFu), x0.w,
                   fma(float((wd0 >> 16) & 0xFu), x1.x, fma(float((wd0 >> 20) & 0xFu), x1.y,
                   fma(float((wd0 >> 24) & 0xFu), x1.z, float((wd0 >> 28) & 0xFu) * x1.w)))))));
        acc0 = fma(float(scales[s0_base + g]), d0, fma(float(biases[s0_base + g]), sum_x, acc0));

        uint wd1 = W[w1_base + w_off];
        float d1 = fma(float((wd1      ) & 0xFu), x0.x, fma(float((wd1 >>  4) & 0xFu), x0.y,
                   fma(float((wd1 >>  8) & 0xFu), x0.z, fma(float((wd1 >> 12) & 0xFu), x0.w,
                   fma(float((wd1 >> 16) & 0xFu), x1.x, fma(float((wd1 >> 20) & 0xFu), x1.y,
                   fma(float((wd1 >> 24) & 0xFu), x1.z, float((wd1 >> 28) & 0xFu) * x1.w)))))));
        acc1 = fma(float(scales[s1_base + g]), d1, fma(float(biases[s1_base + g]), sum_x, acc1));
    }

    float t0 = simd_sum(acc0);
    float t1 = simd_sum(acc1);
    if (lane == 0) {
        if (p.has_bias) t0 += bias_lin[row0];
        if (p.add_res) y[row0] += t0; else y[row0] = t0;
        if (has1) {
            if (p.has_bias) t1 += bias_lin[row1];
            if (p.add_res) y[row1] += t1; else y[row1] = t1;
        }
    }
}

kernel void qmv_q2(
    device const uint*   W        [[buffer(0)]],
    device const half*   scales   [[buffer(1)]],
    device const half*   biases   [[buffer(2)]],
    device const float*  bias_lin [[buffer(3)]],
    device const float*  x        [[buffer(4)]],
    device float*        y        [[buffer(5)]],
    constant QMVParams&  p        [[buffer(6)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]])
{
    uint row0 = tg_id * 8 + sg * 2;
    if (row0 >= p.N) return;
    bool has1 = (row0 + 1) < p.N;
    uint row1 = has1 ? (row0 + 1) : row0;

    uint K = p.K;
    uint gs = p.gs;
    uint words_per_row = K >> 4;
    uint groups_per_row = K / gs;
    uint w0_base = row0 * words_per_row, w1_base = row1 * words_per_row;
    uint s0_base = row0 * groups_per_row, s1_base = row1 * groups_per_row;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint w_off = lane; w_off < words_per_row; w_off += 32) {
        uint k0 = w_off << 4;
        uint g = k0 / gs;
        uint wd0 = W[w0_base + w_off];
        uint wd1 = W[w1_base + w_off];
        device const float4* xp = (device const float4*)(x + k0);
        float d0 = 0.0f, d1 = 0.0f, sum_x = 0.0f;
        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            float4 xv = xp[c];
            uint sh = c * 8;
            d0 = fma(float((wd0 >> (sh    )) & 0x3u), xv.x, d0);
            d0 = fma(float((wd0 >> (sh + 2)) & 0x3u), xv.y, d0);
            d0 = fma(float((wd0 >> (sh + 4)) & 0x3u), xv.z, d0);
            d0 = fma(float((wd0 >> (sh + 6)) & 0x3u), xv.w, d0);
            d1 = fma(float((wd1 >> (sh    )) & 0x3u), xv.x, d1);
            d1 = fma(float((wd1 >> (sh + 2)) & 0x3u), xv.y, d1);
            d1 = fma(float((wd1 >> (sh + 4)) & 0x3u), xv.z, d1);
            d1 = fma(float((wd1 >> (sh + 6)) & 0x3u), xv.w, d1);
            sum_x += (xv.x + xv.y) + (xv.z + xv.w);
        }
        acc0 = fma(float(scales[s0_base + g]), d0, fma(float(biases[s0_base + g]), sum_x, acc0));
        acc1 = fma(float(scales[s1_base + g]), d1, fma(float(biases[s1_base + g]), sum_x, acc1));
    }

    float t0 = simd_sum(acc0);
    float t1 = simd_sum(acc1);
    if (lane == 0) {
        if (p.has_bias) t0 += bias_lin[row0];
        if (p.add_res) y[row0] += t0; else y[row0] = t0;
        if (has1) {
            if (p.has_bias) t1 += bias_lin[row1];
            if (p.add_res) y[row1] += t1; else y[row1] = t1;
        }
    }
}

kernel void qmv_q3(
    device const uchar*  W_bytes  [[buffer(0)]],
    device const half*   scales   [[buffer(1)]],
    device const half*   biases   [[buffer(2)]],
    device const float*  bias_lin [[buffer(3)]],
    device const float*  x        [[buffer(4)]],
    device float*        y        [[buffer(5)]],
    constant QMVParams&  p        [[buffer(6)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]])
{
    uint row0 = tg_id * 8 + sg * 2;
    if (row0 >= p.N) return;
    bool has1 = (row0 + 1) < p.N;
    uint row1 = has1 ? (row0 + 1) : row0;

    uint K = p.K;
    uint gs = p.gs;
    uint blks_per_row = K >> 3;
    uint bytes_per_row = blks_per_row * 3;
    uint groups_per_row = K / gs;
    uint b0_base = row0 * bytes_per_row, b1_base = row1 * bytes_per_row;
    uint s0_base = row0 * groups_per_row, s1_base = row1 * groups_per_row;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint blk = lane; blk < blks_per_row; blk += 32) {
        uint k0 = blk << 3;
        uint g = k0 / gs;
        device const float4* xp = (device const float4*)(x + k0);
        float4 x0 = xp[0];
        float4 x1 = xp[1];
        float sum_x = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);

        uint bo0 = b0_base + blk * 3;
        uint v0 = uint(W_bytes[bo0]) | (uint(W_bytes[bo0 + 1]) << 8) | (uint(W_bytes[bo0 + 2]) << 16);
        float d0 = fma(float((v0      ) & 0x7u), x0.x, fma(float((v0 >>  3) & 0x7u), x0.y,
                   fma(float((v0 >>  6) & 0x7u), x0.z, fma(float((v0 >>  9) & 0x7u), x0.w,
                   fma(float((v0 >> 12) & 0x7u), x1.x, fma(float((v0 >> 15) & 0x7u), x1.y,
                   fma(float((v0 >> 18) & 0x7u), x1.z, float((v0 >> 21) & 0x7u) * x1.w)))))));
        acc0 = fma(float(scales[s0_base + g]), d0, fma(float(biases[s0_base + g]), sum_x, acc0));

        uint bo1 = b1_base + blk * 3;
        uint v1 = uint(W_bytes[bo1]) | (uint(W_bytes[bo1 + 1]) << 8) | (uint(W_bytes[bo1 + 2]) << 16);
        float d1 = fma(float((v1      ) & 0x7u), x0.x, fma(float((v1 >>  3) & 0x7u), x0.y,
                   fma(float((v1 >>  6) & 0x7u), x0.z, fma(float((v1 >>  9) & 0x7u), x0.w,
                   fma(float((v1 >> 12) & 0x7u), x1.x, fma(float((v1 >> 15) & 0x7u), x1.y,
                   fma(float((v1 >> 18) & 0x7u), x1.z, float((v1 >> 21) & 0x7u) * x1.w)))))));
        acc1 = fma(float(scales[s1_base + g]), d1, fma(float(biases[s1_base + g]), sum_x, acc1));
    }

    float t0 = simd_sum(acc0);
    float t1 = simd_sum(acc1);
    if (lane == 0) {
        if (p.has_bias) t0 += bias_lin[row0];
        if (p.add_res) y[row0] += t0; else y[row0] = t0;
        if (has1) {
            if (p.has_bias) t1 += bias_lin[row1];
            if (p.add_res) y[row1] += t1; else y[row1] = t1;
        }
    }
}

// =========================================================================
// 2B. FUSED Gate+Up Quantized MatVec + SwiGLU (32-Lane Coalesced, 4 rows/TG)
// =========================================================================
kernel void qmv_swiglu_q4(
    device const uint*   W        [[buffer(0)]],
    device const half*   scales   [[buffer(1)]],
    device const half*   biases   [[buffer(2)]],
    device const float*  x        [[buffer(3)]],
    device float*        y        [[buffer(4)]],
    constant QMVParams&  p        [[buffer(5)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]])
{
    uint row = tg_id * 4 + sg;
    if (row >= p.N) return;

    uint K = p.K;
    uint gs = p.gs;
    uint words_per_row = K >> 3;
    uint groups_per_row = K / gs;
    uint row_u = row + p.N;
    uint wg_base = row * words_per_row, wu_base = row_u * words_per_row;
    uint sg_base = row * groups_per_row, su_base = row_u * groups_per_row;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint w_off = lane; w_off < words_per_row; w_off += 32) {
        uint word_g = W[wg_base + w_off];
        uint word_u = W[wu_base + w_off];
        uint k0 = w_off << 3;
        uint g = k0 / gs;
        device const float4* xp = (device const float4*)(x + k0);
        float4 x0 = xp[0];
        float4 x1 = xp[1];
        float sum_x = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);

        float dg = fma(float((word_g      ) & 0xFu), x0.x, fma(float((word_g >>  4) & 0xFu), x0.y,
                   fma(float((word_g >>  8) & 0xFu), x0.z, fma(float((word_g >> 12) & 0xFu), x0.w,
                   fma(float((word_g >> 16) & 0xFu), x1.x, fma(float((word_g >> 20) & 0xFu), x1.y,
                   fma(float((word_g >> 24) & 0xFu), x1.z, float((word_g >> 28) & 0xFu) * x1.w)))))));
        float du = fma(float((word_u      ) & 0xFu), x0.x, fma(float((word_u >>  4) & 0xFu), x0.y,
                   fma(float((word_u >>  8) & 0xFu), x0.z, fma(float((word_u >> 12) & 0xFu), x0.w,
                   fma(float((word_u >> 16) & 0xFu), x1.x, fma(float((word_u >> 20) & 0xFu), x1.y,
                   fma(float((word_u >> 24) & 0xFu), x1.z, float((word_u >> 28) & 0xFu) * x1.w)))))));
        acc_g = fma(float(scales[sg_base + g]), dg, fma(float(biases[sg_base + g]), sum_x, acc_g));
        acc_u = fma(float(scales[su_base + g]), du, fma(float(biases[su_base + g]), sum_x, acc_u));
    }

    float gv = simd_sum(acc_g);
    float uv = simd_sum(acc_u);
    if (lane == 0) y[row] = (gv / (1.0f + exp(-gv))) * uv;
}

kernel void qmv_swiglu_q2(
    device const uint*   W        [[buffer(0)]],
    device const half*   scales   [[buffer(1)]],
    device const half*   biases   [[buffer(2)]],
    device const float*  x        [[buffer(3)]],
    device float*        y        [[buffer(4)]],
    constant QMVParams&  p        [[buffer(5)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]])
{
    uint row = tg_id * 4 + sg;
    if (row >= p.N) return;

    uint K = p.K;
    uint gs = p.gs;
    uint words_per_row = K >> 4;
    uint groups_per_row = K / gs;
    uint row_u = row + p.N;
    uint wg_base = row * words_per_row, wu_base = row_u * words_per_row;
    uint sg_base = row * groups_per_row, su_base = row_u * groups_per_row;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint w_off = lane; w_off < words_per_row; w_off += 32) {
        uint wg = W[wg_base + w_off];
        uint wu = W[wu_base + w_off];
        uint k0 = w_off << 4;
        uint g = k0 / gs;
        device const float4* xp = (device const float4*)(x + k0);
        float dg = 0.0f, du = 0.0f, sum_x = 0.0f;
        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            float4 xv = xp[c];
            uint sh = c * 8;
            dg = fma(float((wg >> (sh    )) & 0x3u), xv.x, dg);
            dg = fma(float((wg >> (sh + 2)) & 0x3u), xv.y, dg);
            dg = fma(float((wg >> (sh + 4)) & 0x3u), xv.z, dg);
            dg = fma(float((wg >> (sh + 6)) & 0x3u), xv.w, dg);
            du = fma(float((wu >> (sh    )) & 0x3u), xv.x, du);
            du = fma(float((wu >> (sh + 2)) & 0x3u), xv.y, du);
            du = fma(float((wu >> (sh + 4)) & 0x3u), xv.z, du);
            du = fma(float((wu >> (sh + 6)) & 0x3u), xv.w, du);
            sum_x += (xv.x + xv.y) + (xv.z + xv.w);
        }
        acc_g = fma(float(scales[sg_base + g]), dg, fma(float(biases[sg_base + g]), sum_x, acc_g));
        acc_u = fma(float(scales[su_base + g]), du, fma(float(biases[su_base + g]), sum_x, acc_u));
    }

    float gv = simd_sum(acc_g);
    float uv = simd_sum(acc_u);
    if (lane == 0) y[row] = (gv / (1.0f + exp(-gv))) * uv;
}

kernel void qmv_swiglu_q3(
    device const uchar*  W_bytes  [[buffer(0)]],
    device const half*   scales   [[buffer(1)]],
    device const half*   biases   [[buffer(2)]],
    device const float*  x        [[buffer(3)]],
    device float*        y        [[buffer(4)]],
    constant QMVParams&  p        [[buffer(5)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]])
{
    uint row = tg_id * 4 + sg;
    if (row >= p.N) return;

    uint K = p.K;
    uint gs = p.gs;
    uint blks_per_row = K >> 3;
    uint bytes_per_row = blks_per_row * 3;
    uint groups_per_row = K / gs;
    uint row_u = row + p.N;
    uint bg_base = row * bytes_per_row, bu_base = row_u * bytes_per_row;
    uint sg_base = row * groups_per_row, su_base = row_u * groups_per_row;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint blk = lane; blk < blks_per_row; blk += 32) {
        uint bog = bg_base + blk * 3;
        uint bou = bu_base + blk * 3;
        uint vg = uint(W_bytes[bog]) | (uint(W_bytes[bog + 1]) << 8) | (uint(W_bytes[bog + 2]) << 16);
        uint vu = uint(W_bytes[bou]) | (uint(W_bytes[bou + 1]) << 8) | (uint(W_bytes[bou + 2]) << 16);
        uint k0 = blk << 3;
        uint g = k0 / gs;
        device const float4* xp = (device const float4*)(x + k0);
        float4 x0 = xp[0];
        float4 x1 = xp[1];
        float sum_x = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);

        float dg = fma(float((vg      ) & 0x7u), x0.x, fma(float((vg >>  3) & 0x7u), x0.y,
                   fma(float((vg >>  6) & 0x7u), x0.z, fma(float((vg >>  9) & 0x7u), x0.w,
                   fma(float((vg >> 12) & 0x7u), x1.x, fma(float((vg >> 15) & 0x7u), x1.y,
                   fma(float((vg >> 18) & 0x7u), x1.z, float((vg >> 21) & 0x7u) * x1.w)))))));
        float du = fma(float((vu      ) & 0x7u), x0.x, fma(float((vu >>  3) & 0x7u), x0.y,
                   fma(float((vu >>  6) & 0x7u), x0.z, fma(float((vu >>  9) & 0x7u), x0.w,
                   fma(float((vu >> 12) & 0x7u), x1.x, fma(float((vu >> 15) & 0x7u), x1.y,
                   fma(float((vu >> 18) & 0x7u), x1.z, float((vu >> 21) & 0x7u) * x1.w)))))));
        acc_g = fma(float(scales[sg_base + g]), dg, fma(float(biases[sg_base + g]), sum_x, acc_g));
        acc_u = fma(float(scales[su_base + g]), du, fma(float(biases[su_base + g]), sum_x, acc_u));
    }

    float gv = simd_sum(acc_g);
    float uv = simd_sum(acc_u);
    if (lane == 0) y[row] = (gv / (1.0f + exp(-gv))) * uv;
}

// =========================================================================
// 3. Fused RMSNorm & Fused RMSNorm + Causal DWConv1d (K=4) + SiLU Residual
// =========================================================================
struct NormParams {
    uint D;
    float eps;
};

kernel void rmsnorm_f32(
    device const float* x     [[buffer(0)]],
    device const float* w     [[buffer(1)]],
    device float*       out   [[buffer(2)]],
    constant NormParams& p    [[buffer(3)]],
    uint tid                  [[thread_position_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint n_threads            [[threads_per_threadgroup]])
{
    threadgroup float smem[8];
    uint D = p.D;
    float sq = 0.0f;
    for (uint i = tid; i < D; i += n_threads) {
        float v = x[i];
        sq += v * v;
    }
    sq = simd_sum(sq);
    if (lane == 0) smem[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        uint n_sg = (n_threads + 31) / 32;
        for (uint s = 0; s < n_sg; ++s) tot += smem[s];
        smem[0] = rsqrt(tot / float(D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0];
    for (uint i = tid; i < D; i += n_threads) {
        out[i] = x[i] * inv * w[i];
    }
}

kernel void rmsnorm_conv4_step_f32(
    device const float* x          [[buffer(0)]],
    device const float* norm_w     [[buffer(1)]],
    device const float* conv_w     [[buffer(2)]],
    device const float* conv_b     [[buffer(3)]],
    device const float* conv_scale [[buffer(4)]],
    device float*       conv_buf   [[buffer(5)]],
    device float*       out_u      [[buffer(6)]],
    device float*       out_xn     [[buffer(7)]], // also saves x_n1 for separate v_proj!
    constant NormParams& p         [[buffer(8)]],
    uint tid                       [[thread_position_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint n_threads                 [[threads_per_threadgroup]])
{
    threadgroup float smem[8];
    uint D = p.D;
    float sq = 0.0f;
    for (uint i = tid; i < D; i += n_threads) {
        float v = x[i];
        sq += v * v;
    }
    sq = simd_sum(sq);
    if (lane == 0) smem[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        uint n_sg = (n_threads + 31) / 32;
        for (uint s = 0; s < n_sg; ++s) tot += smem[s];
        smem[0] = rsqrt(tot / float(D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0];

    for (uint i = tid; i < D; i += n_threads) {
        float xn = x[i] * inv * norm_w[i];
        out_xn[i] = xn;
        float b0 = conv_buf[0 * D + i];
        float b1 = conv_buf[1 * D + i];
        float b2 = conv_buf[2 * D + i];
        float acc = conv_b[i] + b0 * conv_w[0 * D + i] + b1 * conv_w[1 * D + i]
                              + b2 * conv_w[2 * D + i] + xn * conv_w[3 * D + i];
        float silu_acc = acc / (1.0f + exp(-acc));
        out_u[i] = xn + conv_scale[i] * silu_acc;
        conv_buf[0 * D + i] = b1;
        conv_buf[1 * D + i] = b2;
        conv_buf[2 * D + i] = xn;
    }
}

// =========================================================================
// 4. Single-Kernel Fused Routing + Exact-O(d) Householder-Delta + Surprise
//    Supports BOTH combined proj_h (v4) AND separate v_in (Qwen distill)!
// =========================================================================
struct GeoStepParams {
    uint H;
    uint dk;
    uint dv;
    uint P;
    uint R;
    uint surprise;
    uint sep_v;
    float dz;
};

kernel void geofield_fused_proj_step_f32(
    device float*            S_state [[buffer(0)]],
    device const float*      proj_h  [[buffer(1)]],
    device const float*      v_in    [[buffer(2)]],
    device float*            y_out   [[buffer(3)]],
    constant GeoStepParams&  p       [[buffer(4)]],
    uint h                           [[threadgroup_position_in_grid]],
    uint j                           [[thread_position_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    uint dk = p.dk;
    uint dv = p.dv;
    uint n_sg = (dv + 31) / 32;
    uint n_pairs = p.R / 2;
    uint k_off = p.R * dk + n_pairs;
    uint a_off = k_off + dk;
    uint q_off = a_off + 1;
    uint v_off = q_off + dk;
    uint base = h * p.P;

    threadgroup float sh_n1[16];
    threadgroup float sh_n2[16];
    threadgroup float sh_k[16];
    threadgroup float sh_q[16];
    threadgroup float sh_a;
    threadgroup float smem[4];
    threadgroup float shared_r;

    if (sg == 0) {
        bool active = (j < dk);
        if (p.R == 2) {
            float p0 = active ? proj_h[base + j] : 0.0f;
            float sq0 = simd_sum(p0 * p0);
            float n1v = active ? (p0 * rsqrt(sq0 + 1e-6f)) : 0.0f;
            if (active) sh_n1[j] = n1v;

            float g_raw = proj_h[base + 2 * dk];
            float sig_g = 1.0f / (1.0f + exp(-g_raw));
            float gamma = (p.dz > 0.0f) ? clamp((sig_g - p.dz) / (1.0f - p.dz), 0.0f, 1.0f) : sig_g;
            float p1 = active ? proj_h[base + dk + j] : 0.0f;
            float raw2 = active ? (n1v + (2.0f * gamma) * p1) : 0.0f;
            float sq2 = simd_sum(raw2 * raw2);
            if (active) sh_n2[j] = raw2 * rsqrt(sq2 + 1e-6f);
        }
        float kr = active ? proj_h[base + k_off + j] : 0.0f;
        float sqk = simd_sum(kr * kr);
        if (active) sh_k[j] = kr * rsqrt(sqk + 1e-6f);

        float qr = active ? proj_h[base + q_off + j] : 0.0f;
        float sqq = simd_sum(qr * qr);
        if (active) sh_q[j] = qr * rsqrt(sqq + 1e-6f);

        if (j == 0) {
            float ar = proj_h[base + a_off];
            sh_a = 1.0f / (1.0f + exp(-ar));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float s[16];
    uint s_off = h * dk * dv;
    if (j < dv) {
        for (uint i = 0; i < dk; ++i) s[i] = S_state[s_off + i * dv + j];
        if (p.R >= 1) {
            float proj = 0.0f;
            for (uint i = 0; i < dk; ++i) proj += sh_n1[i] * s[i];
            float tp = 2.0f * proj;
            for (uint i = 0; i < dk; ++i) s[i] -= tp * sh_n1[i];
        }
        if (p.R >= 2) {
            float proj = 0.0f;
            for (uint i = 0; i < dk; ++i) proj += sh_n2[i] * s[i];
            float tp = 2.0f * proj;
            for (uint i = 0; i < dk; ++i) s[i] -= tp * sh_n2[i];
        }
    }

    float diff = 0.0f;
    if (j < dv) {
        float w_old = 0.0f;
        for (uint i = 0; i < dk; ++i) w_old += sh_k[i] * s[i];
        float vj = (p.sep_v != 0) ? v_in[h * dv + j] : proj_h[base + v_off + j];
        diff = vj - w_old;
    }

    float a_eff = sh_a;
    if (p.surprise != 0) {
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
        float yj = 0.0f;
        for (uint i = 0; i < dk; ++i) {
            s[i] += a_diff * sh_k[i];
            S_state[s_off + i * dv + j] = s[i];
            yj += sh_q[i] * s[i];
        }
        y_out[h * dv + j] = yj;
    }
}

// =========================================================================
// 5A. True Zero-Copy Circular Ring-Buffer SWA with QK-RMSNorm & ALiBi Bias (V4)
// =========================================================================
struct SWAParams {
    uint H;
    uint H_kv;
    uint dh;
    uint W;
    uint use_qk_norm;
    float scale;
    float rope_theta;
};

kernel void swa_ring_step_f32(
    device const float*   qkv      [[buffer(0)]],
    device const float*   q_norm_w [[buffer(1)]],
    device const float*   k_norm_w [[buffer(2)]],
    device const float*   rel_bias [[buffer(3)]],
    device half*          k_ring   [[buffer(4)]],
    device half*          v_ring   [[buffer(5)]],
    device const uint*    pos_buf  [[buffer(6)]],
    device float*         out_y    [[buffer(7)]],
    constant SWAParams&   p        [[buffer(8)]],
    uint h                         [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]])
{
    uint D = p.H * p.dh;
    uint dh = p.dh;
    uint W = p.W;
    uint pos = pos_buf[0];
    uint slot = pos % W;
    uint n_valid = min(pos + 1, W);
    uint n_sg = (dh + 31) / 32;

    threadgroup float sh_q[128];
    threadgroup float sh_smem[4];
    threadgroup float scores[512];

    float qv = (tid < dh) ? qkv[0 * D + h * dh + tid] : 0.0f;
    float kv = (tid < dh) ? qkv[1 * D + h * dh + tid] : 0.0f;
    float vv = (tid < dh) ? qkv[2 * D + h * dh + tid] : 0.0f;

    if (p.use_qk_norm) {
        float qsq = simd_sum(qv * qv);
        float ksq = simd_sum(kv * kv);
        if (lane == 0) { sh_smem[sg] = qsq; sh_smem[sg + 2] = ksq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float qt = 0.0f, kt = 0.0f;
            for (uint s = 0; s < n_sg; ++s) { qt += sh_smem[s]; kt += sh_smem[s + 2]; }
            sh_smem[0] = rsqrt(qt / float(dh) + 1e-5f);
            sh_smem[1] = rsqrt(kt / float(dh) + 1e-5f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < dh) {
            qv = qv * sh_smem[0] * q_norm_w[tid];
            kv = kv * sh_smem[1] * k_norm_w[tid];
        }
    }

    uint ring_base = h * W * dh;
    if (tid < dh) {
        sh_q[tid] = qv;
        k_ring[ring_base + slot * dh + tid] = half(kv);
        v_ring[ring_base + slot * dh + tid] = half(vv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_max = -1e30f;
    for (uint d = tid; d < n_valid; d += 64) {
        uint k_slot = (slot + W - d) % W;
        device const half* kp = k_ring + ring_base + k_slot * dh;
        float dot = 0.0f;
        for (uint i = 0; i < dh; ++i) dot = fma(sh_q[i], float(kp[i]), dot);
        float sc = dot * p.scale + rel_bias[h * W + d];
        scores[d] = sc;
        local_max = max(local_max, sc);
    }
    float sg_max = simd_max(local_max);
    if (lane == 0) sh_smem[sg] = sg_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) sh_smem[0] = max(sh_smem[0], sh_smem[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_sc = sh_smem[0];

    float local_sum = 0.0f;
    for (uint d = tid; d < n_valid; d += 64) {
        float ex = exp(scores[d] - max_sc);
        scores[d] = ex;
        local_sum += ex;
    }
    float sg_sum = simd_sum(local_sum);
    if (lane == 0) sh_smem[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) sh_smem[0] = 1.0f / (sh_smem[0] + sh_smem[1] + 1e-12f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sum = sh_smem[0];

    if (tid < dh) {
        float acc = 0.0f;
        for (uint d = 0; d < n_valid; ++d) {
            uint v_slot = (slot + W - d) % W;
            acc = fma(scores[d] * inv_sum, float(v_ring[ring_base + v_slot * dh + tid]), acc);
        }
        out_y[h * dh + tid] = acc;
    }
}

// =========================================================================
// 5B. RoPE GQA Circular Ring SWA (Qwen2.5 / Qwen3 Distilled GeoField-H!)
// =========================================================================
kernel void rope_kv_ring_write_f32(
    device const float*   qkv     [[buffer(0)]], // [Q (H*dh), K (H_kv*dh), V (H_kv*dh)]
    device half*          k_ring  [[buffer(1)]], // (H_kv, W, dh)
    device half*          v_ring  [[buffer(2)]], // (H_kv, W, dh)
    device const uint*    pos_buf [[buffer(3)]],
    constant SWAParams&   p       [[buffer(4)]],
    uint h_kv                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]])
{
    uint dh = p.dh;
    uint half_d = dh / 2;
    if (tid >= half_d) return;
    uint pos = pos_buf[0];
    uint slot = pos % p.W;
    uint qd = p.H * dh;
    uint kvd = p.H_kv * dh;

    float inv_freq = pow(p.rope_theta, -2.0f * float(tid) / float(dh));
    float ang = float(pos) * inv_freq;
    float c = cos(ang), s = sin(ang);

    uint k_off = qd + h_kv * dh;
    float k0 = qkv[k_off + tid];
    float k1 = qkv[k_off + tid + half_d];
    uint dst = (h_kv * p.W + slot) * dh;
    k_ring[dst + tid]          = half(k0 * c - k1 * s);
    k_ring[dst + tid + half_d] = half(k1 * c + k0 * s);

    uint v_off = qd + kvd + h_kv * dh;
    v_ring[dst + tid]          = half(qkv[v_off + tid]);
    v_ring[dst + tid + half_d] = half(qkv[v_off + tid + half_d]);
}

kernel void swa_rope_gqa_step_f32(
    device const float*   qkv     [[buffer(0)]],
    device const half*    k_ring  [[buffer(1)]],
    device const half*    v_ring  [[buffer(2)]],
    device const uint*    pos_buf [[buffer(3)]],
    device float*         out_y   [[buffer(4)]],
    constant SWAParams&   p       [[buffer(5)]],
    uint h                        [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]])
{
    uint dh = p.dh;
    uint half_d = dh / 2;
    uint W = p.W;
    uint pos = pos_buf[0];
    uint slot = pos % W;
    uint n_valid = min(pos + 1, W);
    uint h_kv = h / (p.H / p.H_kv);

    threadgroup float sh_q[128];
    threadgroup float sh_smem[4];
    threadgroup float scores[512];

    if (tid < half_d) {
        float inv_freq = pow(p.rope_theta, -2.0f * float(tid) / float(dh));
        float ang = float(pos) * inv_freq;
        float c = cos(ang), s = sin(ang);
        float q0 = qkv[h * dh + tid];
        float q1 = qkv[h * dh + tid + half_d];
        sh_q[tid]          = q0 * c - q1 * s;
        sh_q[tid + half_d] = q1 * c + q0 * s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ring_base = h_kv * W * dh;
    float local_max = -1e30f;
    for (uint d = tid; d < n_valid; d += 64) {
        uint k_slot = (slot + W - d) % W;
        device const half* kp = k_ring + ring_base + k_slot * dh;
        float dot = 0.0f;
        for (uint i = 0; i < dh; ++i) dot = fma(sh_q[i], float(kp[i]), dot);
        float sc = dot * p.scale;
        scores[d] = sc;
        local_max = max(local_max, sc);
    }
    float sg_max = simd_max(local_max);
    if (lane == 0) sh_smem[sg] = sg_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) sh_smem[0] = max(sh_smem[0], sh_smem[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_sc = sh_smem[0];

    float local_sum = 0.0f;
    for (uint d = tid; d < n_valid; d += 64) {
        float ex = exp(scores[d] - max_sc);
        scores[d] = ex;
        local_sum += ex;
    }
    float sg_sum = simd_sum(local_sum);
    if (lane == 0) sh_smem[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) sh_smem[0] = 1.0f / (sh_smem[0] + sh_smem[1] + 1e-12f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sum = sh_smem[0];

    if (tid < dh) {
        float acc = 0.0f;
        for (uint d = 0; d < n_valid; ++d) {
            uint v_slot = (slot + W - d) % W;
            acc = fma(scores[d] * inv_sum, float(v_ring[ring_base + v_slot * dh + tid]), acc);
        }
        out_y[h * dh + tid] = acc;
    }
}

// =========================================================================
// 6. Fused Loop Inject & Fused GPU Argmax + Pos Increment
// =========================================================================
kernel void loop_inject_f32(
    device float*       x          [[buffer(0)]],
    device float*       x_in       [[buffer(1)]],
    device const float* anchor     [[buffer(2)]],
    device const float* emb        [[buffer(3)]],
    constant uint&      D          [[buffer(4)]],
    constant uint&      mode       [[buffer(5)]],
    uint tid                       [[thread_position_in_grid]])
{
    if (tid >= D) return;
    float xv = x[tid];
    if (mode == 0) {
        x_in[tid] = xv;
        x[tid] = xv + emb[tid];
    } else {
        x[tid] = xv + anchor[tid] * x_in[tid] + emb[tid];
    }
}

kernel void argmax_stage1_f32(
    device const float* logits   [[buffer(0)]],
    device float*       blk_vals [[buffer(1)]],
    device int*         blk_idx  [[buffer(2)]],
    constant uint&      V        [[buffer(3)]],
    uint tg_id                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_position_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh_v[8];
    threadgroup int   sh_i[8];
    uint start = tg_id * 256;
    float best_v = -1e30f;
    int   best_i = 0;
    for (uint idx = start + tid; idx < min(V, start + 256); idx += 256) {
        float v = logits[idx];
        if (v > best_v) { best_v = v; best_i = int(idx); }
    }
    for (uint off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        int   oi = simd_shuffle_down(best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { sh_v[sg] = best_v; sh_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float bv = -1e30f; int bi = 0;
        for (uint s = 0; s < 8; ++s) {
            if (sh_v[s] > bv) { bv = sh_v[s]; bi = sh_i[s]; }
        }
        blk_vals[tg_id] = bv;
        blk_idx[tg_id] = bi;
    }
}

kernel void argmax_stage2_f32(
    device const float* blk_vals [[buffer(0)]],
    device const int*   blk_idx  [[buffer(1)]],
    device int*         tok_out  [[buffer(2)]],
    device int*         out_seq  [[buffer(3)]],
    device uint*        step_pos [[buffer(4)]],
    constant uint&      n_blks   [[buffer(5)]],
    uint tid                     [[thread_position_in_threadgroup]])
{
    if (tid != 0) return;
    float bv = -1e30f; int bi = 0;
    for (uint i = 0; i < n_blks; ++i) {
        if (blk_vals[i] > bv) { bv = blk_vals[i]; bi = blk_idx[i]; }
    }
    uint pos = step_pos[0];
    tok_out[0] = bi;
    out_seq[pos & 4095u] = bi;
    step_pos[0] = pos + 1;
}
