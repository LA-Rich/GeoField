// Multi-threaded C++17 forward & backward kernel for GeoField O(d) Householder-Delta recurrence.
// Parallelizes cleanly across (B * H) independent heads using std::thread on multi-core CPUs
// (e.g., 28 cores on Apple M3 Ultra), eliminating the Python per-timestep loop bottleneck.
//
// Compile on macOS:
//   clang++ -O3 -std=c++17 -shared -fPIC geofield/geofield_ops.cpp -o geofield/libgeofield_ops.dylib

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace {

inline void run_parallel(int total_tasks, const std::function<void(int, int)>& fn) {
    int hw = static_cast<int>(std::thread::hardware_concurrency());
    if (hw < 1) hw = 4;
    int n_threads = std::min(hw, std::max(1, total_tasks));
    if (n_threads <= 1 || total_tasks <= 4) {
        fn(0, total_tasks);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(n_threads - 1));
    int chunk = (total_tasks + n_threads - 1) / n_threads;
    for (int t = 1; t < n_threads; ++t) {
        int start = t * chunk;
        int end = std::min(total_tasks, start + chunk);
        if (start < end) {
            threads.emplace_back([&, start, end]() { fn(start, end); });
        }
    }
    fn(0, std::min(total_tasks, chunk));
    for (auto& th : threads) th.join();
}

} // namespace

extern "C" {

// Forward pass over full sequence T for all (B, H) heads.
//
// Layouts (contiguous float32):
//   s0:       (B, H, dk, dv)
//   n_all:    (R, B, T, H, dk)   (may be nullptr if R == 0)
//   k_hat:    (B, T, H, dk)
//   alpha:    (B, T, H)          (squeezed last dim 1)
//   v:        (B, T, H, dv)
//   q_hat:    (B, T, H, dk)
//
// Outputs (caller-allocated contiguous float32):
//   y_out:    (B, T, H, dv)
//   S_hist:   (B, T + 1, H, dk, dv)  -- S_hist[:, 0] = s0, S_hist[:, t+1] = S_after_t
//   (Notice: storing only S_hist takes O(B*T*H*dk*dv) and lets backward recompute
//    per-step tiny intermediates inside L1 cache with zero extra heap allocation!)
void householder_delta_fwd_f32(
    int B, int T, int H, int dk, int dv, int R,
    const float* s0,
    const float* n_all,
    const float* k_hat,
    const float* alpha,
    const float* v,
    const float* q_hat,
    float* y_out,
    float* S_hist
) {
    const int BH = B * H;
    const size_t dk_dv = static_cast<size_t>(dk) * dv;
    const size_t stride_n_r = static_cast<size_t>(B) * T * H * dk;

    run_parallel(BH, [&](int start_bh, int end_bh) {
        std::vector<float> S(dk_dv);
        std::vector<float> tmp(static_cast<size_t>(dv));

        for (int bh = start_bh; bh < end_bh; ++bh) {
            const int b = bh / H;
            const int h = bh % H;

            // Load S0
            const float* s0_bh = s0 + static_cast<size_t>(bh) * dk_dv;
            std::memcpy(S.data(), s0_bh, dk_dv * sizeof(float));

            // Save S_hist[b, 0, h]
            float* sh0 = S_hist + (static_cast<size_t>(b) * (T + 1) * H + h) * dk_dv;
            std::memcpy(sh0, S.data(), dk_dv * sizeof(float));

            for (int t = 0; t < T; ++t) {
                const size_t bth = (static_cast<size_t>(b) * T + t) * H + h;

                // 1) R exact orthogonal Householder reflections: S <- S - 2 * n * (n^T S)
                for (int r = 0; r < R; ++r) {
                    const float* nr = n_all + static_cast<size_t>(r) * stride_n_r + bth * dk;
                    std::memset(tmp.data(), 0, static_cast<size_t>(dv) * sizeof(float));
                    for (int i = 0; i < dk; ++i) {
                        const float ni = nr[i];
                        const float* row = S.data() + static_cast<size_t>(i) * dv;
                        for (int j = 0; j < dv; ++j) tmp[j] += ni * row[j];
                    }
                    for (int i = 0; i < dk; ++i) {
                        const float fac = 2.0f * nr[i];
                        float* row = S.data() + static_cast<size_t>(i) * dv;
                        for (int j = 0; j < dv; ++j) row[j] -= fac * tmp[j];
                    }
                }

                // 2) Localized orthogonal Delta write along k_hat
                const float* kh = k_hat + bth * dk;
                const float a = alpha[bth];
                const float* vh = v + bth * dv;
                std::memset(tmp.data(), 0, static_cast<size_t>(dv) * sizeof(float));
                for (int i = 0; i < dk; ++i) {
                    const float ki = kh[i];
                    const float* row = S.data() + static_cast<size_t>(i) * dv;
                    for (int j = 0; j < dv; ++j) tmp[j] += ki * row[j];
                }
                for (int j = 0; j < dv; ++j) tmp[j] = vh[j] - tmp[j];
                for (int i = 0; i < dk; ++i) {
                    const float fac = a * kh[i];
                    float* row = S.data() + static_cast<size_t>(i) * dv;
                    for (int j = 0; j < dv; ++j) row[j] += fac * tmp[j];
                }

                // Save S_hist[b, t+1, h]
                float* sht = S_hist + ((static_cast<size_t>(b) * (T + 1) + (t + 1)) * H + h) * dk_dv;
                std::memcpy(sht, S.data(), dk_dv * sizeof(float));

                // 3) Query readout y = q_hat^T S
                const float* qh = q_hat + bth * dk;
                float* yh = y_out + bth * dv;
                std::memset(yh, 0, static_cast<size_t>(dv) * sizeof(float));
                for (int i = 0; i < dk; ++i) {
                    const float qi = qh[i];
                    const float* row = S.data() + static_cast<size_t>(i) * dv;
                    for (int j = 0; j < dv; ++j) yh[j] += qi * row[j];
                }
            }
        }
    });
}

// Backward pass over full sequence T for all (B, H) heads (exact analytical gradients!).
void householder_delta_bwd_f32(
    int B, int T, int H, int dk, int dv, int R,
    const float* S_hist,   // (B, T + 1, H, dk, dv)
    const float* n_all,    // (R, B, T, H, dk)
    const float* k_hat,    // (B, T, H, dk)
    const float* alpha,    // (B, T, H)
    const float* v,        // (B, T, H, dv)
    const float* q_hat,    // (B, T, H, dk)
    const float* dy,       // (B, T, H, dv)
    float* ds0,            // (B, H, dk, dv)
    float* dn_all,         // (R, B, T, H, dk)
    float* dk_hat,         // (B, T, H, dk)
    float* dalpha,         // (B, T, H)
    float* dv_out,         // (B, T, H, dv)
    float* dq_hat          // (B, T, H, dk)
) {
    const int BH = B * H;
    const size_t dk_dv = static_cast<size_t>(dk) * dv;
    const size_t stride_n_r = static_cast<size_t>(B) * T * H * dk;

    run_parallel(BH, [&](int start_bh, int end_bh) {
        std::vector<float> dS(dk_dv);
        // Local per-step recomputed Householder states: (R + 1) snapshots of S inside L1 cache!
        std::vector<float> S_hh(static_cast<size_t>(R + 1) * dk_dv);
        std::vector<float> projs(static_cast<size_t>(std::max(1, R)) * dv);
        std::vector<float> w_old(static_cast<size_t>(dv));
        std::vector<float> diff(static_cast<size_t>(dv));
        std::vector<float> dS_k(static_cast<size_t>(dv));
        std::vector<float> d_diff(static_cast<size_t>(dv));
        std::vector<float> dS_n(static_cast<size_t>(dv));
        std::vector<float> d_proj(static_cast<size_t>(dv));

        for (int bh = start_bh; bh < end_bh; ++bh) {
            const int b = bh / H;
            const int h = bh % H;
            std::memset(dS.data(), 0, dk_dv * sizeof(float));

            for (int t = T - 1; t >= 0; --t) {
                const size_t bth = (static_cast<size_t>(b) * T + t) * H + h;
                const float* S_prev = S_hist + ((static_cast<size_t>(b) * (T + 1) + t) * H + h) * dk_dv;
                const float* S_next = S_hist + ((static_cast<size_t>(b) * (T + 1) + (t + 1)) * H + h) * dk_dv;

                // Recompute tiny local Householder chain S_hh[0..R] from S_prev in L1 cache
                std::memcpy(S_hh.data(), S_prev, dk_dv * sizeof(float));
                for (int r = 0; r < R; ++r) {
                    const float* nr = n_all + static_cast<size_t>(r) * stride_n_r + bth * dk;
                    const float* Sc = S_hh.data() + static_cast<size_t>(r) * dk_dv;
                    float* Sn = S_hh.data() + static_cast<size_t>(r + 1) * dk_dv;
                    float* pr = projs.data() + static_cast<size_t>(r) * dv;
                    std::memset(pr, 0, static_cast<size_t>(dv) * sizeof(float));
                    for (int i = 0; i < dk; ++i) {
                        const float ni = nr[i];
                        const float* row = Sc + static_cast<size_t>(i) * dv;
                        for (int j = 0; j < dv; ++j) pr[j] += ni * row[j];
                    }
                    for (int i = 0; i < dk; ++i) {
                        const float fac = 2.0f * nr[i];
                        const float* row_c = Sc + static_cast<size_t>(i) * dv;
                        float* row_n = Sn + static_cast<size_t>(i) * dv;
                        for (int j = 0; j < dv; ++j) row_n[j] = row_c[j] - fac * pr[j];
                    }
                }
                const float* S_tr = S_hh.data() + static_cast<size_t>(R) * dk_dv;

                // 1) Backward through readout y = q_hat^T S_next
                const float* qh = q_hat + bth * dk;
                const float* dyh = dy + bth * dv;
                float* dqh = dq_hat + bth * dk;
                for (int i = 0; i < dk; ++i) {
                    const float* row_s = S_next + static_cast<size_t>(i) * dv;
                    float acc = 0.0f;
                    for (int j = 0; j < dv; ++j) acc += dyh[j] * row_s[j];
                    dqh[i] = acc;

                    const float qi = qh[i];
                    float* drow = dS.data() + static_cast<size_t>(i) * dv;
                    for (int j = 0; j < dv; ++j) drow[j] += qi * dyh[j];
                }

                // 2) Backward through Delta write
                const float* kh = k_hat + bth * dk;
                const float a = alpha[bth];
                const float* vh = v + bth * dv;
                std::memset(w_old.data(), 0, static_cast<size_t>(dv) * sizeof(float));
                std::memset(dS_k.data(), 0, static_cast<size_t>(dv) * sizeof(float));
                for (int i = 0; i < dk; ++i) {
                    const float ki = kh[i];
                    const float* row_tr = S_tr + static_cast<size_t>(i) * dv;
                    const float* drow = dS.data() + static_cast<size_t>(i) * dv;
                    for (int j = 0; j < dv; ++j) {
                        w_old[j] += ki * row_tr[j];
                        dS_k[j] += ki * drow[j];
                    }
                }
                float da = 0.0f;
                float* dvh = dv_out + bth * dv;
                for (int j = 0; j < dv; ++j) {
                    diff[j] = vh[j] - w_old[j];
                    da += dS_k[j] * diff[j];
                    d_diff[j] = dS_k[j] * a;
                    dvh[j] = d_diff[j];
                }
                dalpha[bth] = da;

                float* dkh = dk_hat + bth * dk;
                for (int i = 0; i < dk; ++i) {
                    const float* drow = dS.data() + static_cast<size_t>(i) * dv;
                    const float* row_tr = S_tr + static_cast<size_t>(i) * dv;
                    float acc1 = 0.0f, acc2 = 0.0f;
                    for (int j = 0; j < dv; ++j) {
                        acc1 += drow[j] * diff[j];
                        acc2 += d_diff[j] * row_tr[j];
                    }
                    dkh[i] = acc1 * a - acc2;

                    const float ki = kh[i];
                    float* drow_mut = dS.data() + static_cast<size_t>(i) * dv;
                    for (int j = 0; j < dv; ++j) drow_mut[j] -= ki * d_diff[j];
                }

                // 3) Backward through R Householder reflections in reverse order
                for (int r = R - 1; r >= 0; --r) {
                    const float* nr = n_all + static_cast<size_t>(r) * stride_n_r + bth * dk;
                    const float* Sc = S_hh.data() + static_cast<size_t>(r) * dk_dv;
                    const float* pr = projs.data() + static_cast<size_t>(r) * dv;
                    float* dnr = dn_all + static_cast<size_t>(r) * stride_n_r + bth * dk;

                    std::memset(dS_n.data(), 0, static_cast<size_t>(dv) * sizeof(float));
                    for (int i = 0; i < dk; ++i) {
                        const float ni = nr[i];
                        const float* drow = dS.data() + static_cast<size_t>(i) * dv;
                        for (int j = 0; j < dv; ++j) dS_n[j] += ni * drow[j];
                    }
                    for (int j = 0; j < dv; ++j) d_proj[j] = -2.0f * dS_n[j];

                    for (int i = 0; i < dk; ++i) {
                        const float* drow = dS.data() + static_cast<size_t>(i) * dv;
                        const float* row_c = Sc + static_cast<size_t>(i) * dv;
                        float acc1 = 0.0f, acc2 = 0.0f;
                        for (int j = 0; j < dv; ++j) {
                            acc1 += drow[j] * pr[j];
                            acc2 += d_proj[j] * row_c[j];
                        }
                        dnr[i] = -2.0f * acc1 + acc2;

                        const float ni = nr[i];
                        float* drow_mut = dS.data() + static_cast<size_t>(i) * dv;
                        for (int j = 0; j < dv; ++j) drow_mut[j] += ni * d_proj[j];
                    }
                }
            }

            // Write final dS -> ds0[b, h]
            float* ds0_bh = ds0 + static_cast<size_t>(bh) * dk_dv;
            std::memcpy(ds0_bh, dS.data(), dk_dv * sizeof(float));
        }
    });
}

} // extern "C"
