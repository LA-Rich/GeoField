// GeoField C++17 Standalone O(1)-Memory Streaming Inference Engine (v2)
// Zero external dependencies. Supports Apple Accelerate AMX BLAS when compiled with:
//   clang++ -O3 -std=c++17 -DUSE_ACCELERATE -framework Accelerate geofield/geofield.cpp -o geofield/geofield_cli
// Or portable CPU-only:
//   clang++ -O3 -std=c++17 geofield/geofield.cpp -o geofield/geofield_cli
//
// Features:
//   - Supports Pure GeoField (O(d) Householder-Delta) AND GeoField-H (Hybrid + Constant-Memory SWA)
//   - Native Char, UTF-8 Byte, AND Byte-Level BPE tokenization built in (GF01 & GF02 formats)
//   - Constant O(1) memory at arbitrary context length (fixed S + SWA ring buffers; zero KV growth!)
//   - Exact float32 parity (< 1e-5) with Python GeoFieldLM.step()

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef USE_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif

namespace {

inline float fast_sigmoid(float x) {
    double xd = std::max(-30.0, std::min(30.0, static_cast<double>(x)));
    return static_cast<float>(1.0 / (1.0 + std::exp(-xd)));
}

inline float silu(float x) {
    return x * fast_sigmoid(x);
}

inline void rmsnorm(const float* x, const float* w, float* y, int D, float eps = 1e-5f) {
    float ms = 0.0f;
    for (int i = 0; i < D; ++i) ms += x[i] * x[i];
    ms /= static_cast<float>(D);
    float inv = 1.0f / std::sqrt(ms + eps);
    for (int i = 0; i < D; ++i) y[i] = x[i] * inv * w[i];
}

inline void unit_norm(const float* v, float* u, int d, float eps = 1e-12f) {
    float sq = 0.0f;
    for (int i = 0; i < d; ++i) sq += v[i] * v[i];
    float inv = 1.0f / std::sqrt(sq + eps);
    for (int i = 0; i < d; ++i) u[i] = v[i] * inv;
}

// Row-major matrix-vector multiply: y[M] = x[N] @ W[N, M] (+ optional b[M])
inline void matvec(const float* x, const float* W, const float* b, float* y, int N, int M) {
#ifdef USE_ACCELERATE
    if (b) {
        std::memcpy(y, b, sizeof(float) * static_cast<size_t>(M));
        cblas_sgemv(CblasRowMajor, CblasTrans, N, M, 1.0f, W, M, x, 1, 1.0f, y, 1);
    } else {
        cblas_sgemv(CblasRowMajor, CblasTrans, N, M, 1.0f, W, M, x, 1, 0.0f, y, 1);
    }
#else
    if (b) {
        std::memcpy(y, b, sizeof(float) * static_cast<size_t>(M));
    } else {
        std::memset(y, 0, sizeof(float) * static_cast<size_t>(M));
    }
    for (int i = 0; i < N; ++i) {
        const float xi = x[i];
        const float* row = W + static_cast<size_t>(i) * M;
        for (int j = 0; j < M; ++j) {
            y[j] += xi * row[j];
        }
    }
#endif
}

// Tied output matvec: y[V] = x[D] @ E[V, D]^T + b[V]
inline void matvec_transposed(const float* x, const float* E, const float* b, float* y, int V, int D) {
#ifdef USE_ACCELERATE
    if (b) {
        std::memcpy(y, b, sizeof(float) * static_cast<size_t>(V));
        cblas_sgemv(CblasRowMajor, CblasNoTrans, V, D, 1.0f, E, D, x, 1, 1.0f, y, 1);
    } else {
        cblas_sgemv(CblasRowMajor, CblasNoTrans, V, D, 1.0f, E, D, x, 1, 0.0f, y, 1);
    }
#else
    for (int v = 0; v < V; ++v) {
        const float* row = E + static_cast<size_t>(v) * D;
        float acc = b ? b[v] : 0.0f;
        for (int d = 0; d < D; ++d) acc += x[d] * row[d];
        y[v] = acc;
    }
#endif
}

inline uint64_t pack_pair(int32_t a, int32_t b) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
}

struct GeoFieldLayerWeights {
    bool is_swa = false;
    std::vector<float> norm1;
    // GeoField weights
    std::vector<float> conv_w, conv_b, conv_scale;
    std::vector<float> w_proj, b_proj;
    std::vector<float> w_ogate, b_ogate;
    std::vector<float> s0;
    // SWA weights
    std::vector<float> w_q, w_k, w_v, rel_bias;
    // Shared output & SwiGLU FFN
    std::vector<float> w_o;
    std::vector<float> norm2;
    std::vector<float> w_gate, w_up, w_down;
};

struct GeoFieldLayerState {
    // GeoField state
    std::vector<float> S;        // (H, dk, dv)
    std::vector<float> conv_buf; // (K-1, D)
    // SWA ring-buffer state (constant O(H * (W-1) * dh) memory!)
    std::vector<float> k_buf;    // (H, W-1, dh)
    std::vector<float> v_buf;    // (H, W-1, dh)
    int filled = 0;
};

struct GeoFieldModel {
    int32_t vocab_size = 0;
    int32_t d_model = 0;
    int32_t n_layers = 0;
    int32_t n_heads = 0;
    int32_t d_key = 0;
    int32_t d_val = 0;
    int32_t n_householder = 0;
    int32_t conv_kernel = 0;
    int32_t d_ff = 0;
    int32_t out_dim = 0;
    int32_t tie_embeddings = 0;
    int32_t learn_init_state = 0;
    int32_t use_out_gate = 0;
    int32_t swa_every = 0;
    int32_t swa_window = 64;

    int32_t n_pairs = 0;
    int32_t has_odd_hh = 0;
    int32_t head_proj_dim = 0;
    int32_t total_proj_dim = 0;

    int32_t tok_kind = 1; // 0 = char, 1 = byte, 2 = bpe
    std::vector<std::string> id_to_str;
    std::unordered_map<std::string, int32_t> str_to_id;
    std::unordered_map<uint64_t, int32_t> bpe_pair_to_id;

    std::vector<float> emb;
    std::vector<GeoFieldLayerWeights> layers;
    std::vector<float> norm_f;
    std::vector<float> w_out;
    std::vector<float> b_out;

    // Reusable scratch buffers for zero-allocation streaming step()
    std::vector<float> x, x_n1, u, conv_acc, proj, y_flat, og_pre, geo_out;
    std::vector<float> q_swa, k_swa, v_swa, swa_out, swa_scores;
    std::vector<float> x_n2, g_pre, u_pre, mid, ff_out, h_f, logits;
    std::vector<float> n_buf, k_hat, q_hat, tmp_k, z2;

    bool is_swa_layer(int l) const {
        return swa_every > 0 && ((l + 1) % swa_every == 0);
    }

    static void read_floats(std::ifstream& f, std::vector<float>& dst, size_t n) {
        dst.resize(n);
        if (n > 0) {
            f.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(n * sizeof(float)));
        }
    }

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            std::cerr << "Error: cannot open model file: " << path << "\n";
            return false;
        }
        char magic[4];
        f.read(magic, 4);
        bool is_v2 = (std::memcmp(magic, "GF02", 4) == 0);
        bool is_v1 = (std::memcmp(magic, "GF01", 4) == 0);
        if (!is_v1 && !is_v2) {
            std::cerr << "Error: invalid magic header (expected GF01 or GF02)\n";
            return false;
        }
        int32_t hdr[15] = {0};
        f.read(reinterpret_cast<char*>(hdr), sizeof(int32_t) * (is_v2 ? 15 : 13));
        vocab_size = hdr[0];
        d_model = hdr[1];
        n_layers = hdr[2];
        n_heads = hdr[3];
        d_key = hdr[4];
        d_val = hdr[5];
        n_householder = hdr[6];
        conv_kernel = hdr[7];
        d_ff = hdr[8];
        out_dim = hdr[9];
        tie_embeddings = hdr[10];
        learn_init_state = hdr[11];
        use_out_gate = hdr[12];
        swa_every = is_v2 ? hdr[13] : 0;
        swa_window = is_v2 ? hdr[14] : 64;

        n_pairs = n_householder / 2;
        has_odd_hh = n_householder % 2;
        head_proj_dim = n_householder * d_key + n_pairs + 2 * d_key + 1 + d_val;
        total_proj_dim = n_heads * head_proj_dim;

        f.read(reinterpret_cast<char*>(&tok_kind), sizeof(int32_t));
        if (tok_kind == 0) {
            id_to_str.resize(static_cast<size_t>(vocab_size));
            str_to_id.clear();
            for (int32_t i = 0; i < vocab_size; ++i) {
                uint32_t blen = 0;
                f.read(reinterpret_cast<char*>(&blen), sizeof(uint32_t));
                std::string s(blen, '\0');
                if (blen > 0) f.read(&s[0], static_cast<std::streamsize>(blen));
                id_to_str[i] = s;
                str_to_id[s] = i;
            }
        } else if (tok_kind == 2) {
            int32_t n_merges = 0;
            f.read(reinterpret_cast<char*>(&n_merges), sizeof(int32_t));
            id_to_str.resize(256 + static_cast<size_t>(n_merges));
            for (int32_t i = 0; i < 256; ++i) {
                id_to_str[i] = std::string(1, static_cast<char>(i));
            }
            bpe_pair_to_id.clear();
            for (int32_t i = 0; i < n_merges; ++i) {
                int32_t ab[2];
                f.read(reinterpret_cast<char*>(ab), sizeof(ab));
                int32_t nid = 256 + i;
                bpe_pair_to_id[pack_pair(ab[0], ab[1])] = nid;
                id_to_str[nid] = id_to_str[ab[0]] + id_to_str[ab[1]];
            }
        }

        read_floats(f, emb, static_cast<size_t>(vocab_size) * d_model);
        layers.resize(static_cast<size_t>(n_layers));
        for (int l = 0; l < n_layers; ++l) {
            auto& lw = layers[l];
            lw.is_swa = is_swa_layer(l);
            read_floats(f, lw.norm1, d_model);
            if (lw.is_swa) {
                read_floats(f, lw.w_q, static_cast<size_t>(d_model) * d_model);
                read_floats(f, lw.w_k, static_cast<size_t>(d_model) * d_model);
                read_floats(f, lw.w_v, static_cast<size_t>(d_model) * d_model);
                read_floats(f, lw.w_o, static_cast<size_t>(d_model) * d_model);
                read_floats(f, lw.rel_bias, static_cast<size_t>(n_heads) * swa_window);
            } else {
                if (conv_kernel > 1) {
                    read_floats(f, lw.conv_w, static_cast<size_t>(conv_kernel) * d_model);
                    read_floats(f, lw.conv_b, d_model);
                    read_floats(f, lw.conv_scale, d_model);
                }
                read_floats(f, lw.w_proj, static_cast<size_t>(d_model) * total_proj_dim);
                read_floats(f, lw.b_proj, total_proj_dim);
                if (use_out_gate) {
                    read_floats(f, lw.w_ogate, static_cast<size_t>(d_model) * n_heads * d_val);
                    read_floats(f, lw.b_ogate, static_cast<size_t>(n_heads) * d_val);
                }
                read_floats(f, lw.w_o, static_cast<size_t>(n_heads) * d_val * d_model);
                if (learn_init_state) {
                    read_floats(f, lw.s0, static_cast<size_t>(n_heads) * d_key * d_val);
                }
            }
            read_floats(f, lw.norm2, d_model);
            read_floats(f, lw.w_gate, static_cast<size_t>(d_model) * d_ff);
            read_floats(f, lw.w_up, static_cast<size_t>(d_model) * d_ff);
            read_floats(f, lw.w_down, static_cast<size_t>(d_ff) * d_model);
        }
        read_floats(f, norm_f, d_model);
        if (!tie_embeddings) {
            read_floats(f, w_out, static_cast<size_t>(d_model) * out_dim);
        }
        read_floats(f, b_out, out_dim);

        if (!f) {
            std::cerr << "Error: truncated model file\n";
            return false;
        }

        // Pre-allocate scratch buffers
        x.resize(d_model);
        x_n1.resize(d_model);
        u.resize(d_model);
        conv_acc.resize(d_model);
        proj.resize(total_proj_dim);
        y_flat.resize(static_cast<size_t>(n_heads) * d_val);
        og_pre.resize(static_cast<size_t>(n_heads) * d_val);
        geo_out.resize(d_model);
        q_swa.resize(d_model);
        k_swa.resize(d_model);
        v_swa.resize(d_model);
        swa_out.resize(d_model);
        swa_scores.resize(static_cast<size_t>(std::max(1, swa_window)));
        x_n2.resize(d_model);
        g_pre.resize(d_ff);
        u_pre.resize(d_ff);
        mid.resize(d_ff);
        ff_out.resize(d_model);
        h_f.resize(d_model);
        logits.resize(out_dim);
        n_buf.resize(static_cast<size_t>(std::max(1, n_householder)) * d_key);
        k_hat.resize(d_key);
        q_hat.resize(d_key);
        tmp_k.resize(d_val);
        z2.resize(d_key);
        return true;
    }

    size_t state_bytes() const {
        size_t total = 0;
        for (int l = 0; l < n_layers; ++l) {
            if (is_swa_layer(l)) {
                total += 2 * static_cast<size_t>(std::max(0, swa_window - 1)) * d_model * sizeof(float);
            } else {
                total += static_cast<size_t>(n_heads) * d_key * d_val * sizeof(float);
                if (conv_kernel > 1) {
                    total += static_cast<size_t>(conv_kernel - 1) * d_model * sizeof(float);
                }
            }
        }
        return total;
    }

    std::vector<GeoFieldLayerState> init_state() const {
        std::vector<GeoFieldLayerState> st(static_cast<size_t>(n_layers));
        for (int l = 0; l < n_layers; ++l) {
            if (is_swa_layer(l)) {
                size_t sz = static_cast<size_t>(std::max(0, swa_window - 1)) * d_model;
                st[l].k_buf.assign(sz, 0.0f);
                st[l].v_buf.assign(sz, 0.0f);
                st[l].filled = 0;
            } else {
                if (learn_init_state) {
                    st[l].S = layers[l].s0;
                } else {
                    st[l].S.assign(static_cast<size_t>(n_heads) * d_key * d_val, 0.0f);
                }
                if (conv_kernel > 1) {
                    st[l].conv_buf.assign(static_cast<size_t>(conv_kernel - 1) * d_model, 0.0f);
                }
            }
        }
        return st;
    }

    std::vector<int32_t> bpe_encode_chunk(const std::string& chunk) const {
        std::vector<int32_t> ids;
        ids.reserve(chunk.size());
        for (unsigned char c : chunk) ids.push_back(static_cast<int32_t>(c));
        while (ids.size() >= 2) {
            int32_t best_rank = 1000000000;
            int best_pos = -1;
            for (size_t i = 0; i + 1 < ids.size(); ++i) {
                auto it = bpe_pair_to_id.find(pack_pair(ids[i], ids[i + 1]));
                if (it != bpe_pair_to_id.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_pos = static_cast<int>(i);
                }
            }
            if (best_pos < 0) break;
            int32_t a = ids[best_pos], b = ids[best_pos + 1];
            std::vector<int32_t> out;
            out.reserve(ids.size());
            size_t i = 0;
            while (i < ids.size()) {
                if (i + 1 < ids.size() && ids[i] == a && ids[i + 1] == b) {
                    out.push_back(best_rank);
                    i += 2;
                } else {
                    out.push_back(ids[i]);
                    i += 1;
                }
            }
            ids.swap(out);
        }
        return ids;
    }

    static bool is_alpha(unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
    static bool is_digit(unsigned char c) { return c >= '0' && c <= '9'; }
    static bool is_space(unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; }

    std::vector<int32_t> encode(const std::string& text) const {
        std::vector<int32_t> ids;
        if (tok_kind == 1) {
            ids.reserve(text.size());
            for (unsigned char c : text) ids.push_back(static_cast<int32_t>(c));
            return ids;
        }
        if (tok_kind == 2) {
            // Exact equivalent of Python _CHUNK_RE:
            //   r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"
            size_t i = 0, n = text.size();
            while (i < n) {
                size_t start = i;
                unsigned char c = static_cast<unsigned char>(text[i]);
                if (c == ' ' && i + 1 < n && !is_space(static_cast<unsigned char>(text[i + 1]))) {
                    unsigned char c1 = static_cast<unsigned char>(text[i + 1]);
                    i += 1;
                    if (is_alpha(c1)) {
                        while (i < n && is_alpha(static_cast<unsigned char>(text[i]))) ++i;
                    } else if (is_digit(c1)) {
                        while (i < n && is_digit(static_cast<unsigned char>(text[i]))) ++i;
                    } else {
                        while (i < n) {
                            unsigned char cc = static_cast<unsigned char>(text[i]);
                            if (is_space(cc) || is_alpha(cc) || is_digit(cc)) break;
                            ++i;
                        }
                    }
                } else if (is_alpha(c)) {
                    while (i < n && is_alpha(static_cast<unsigned char>(text[i]))) ++i;
                } else if (is_digit(c)) {
                    while (i < n && is_digit(static_cast<unsigned char>(text[i]))) ++i;
                } else if (!is_space(c)) {
                    while (i < n) {
                        unsigned char cc = static_cast<unsigned char>(text[i]);
                        if (is_space(cc) || is_alpha(cc) || is_digit(cc)) break;
                        ++i;
                    }
                } else {
                    size_t j = i;
                    while (j < n && is_space(static_cast<unsigned char>(text[j]))) ++j;
                    if (j < n && j - i > 1) {
                        i = j - 1; // \s+(?!\S) leaves the last space for the next token!
                    } else {
                        i = j;
                    }
                }
                auto piece = bpe_encode_chunk(text.substr(start, i - start));
                ids.insert(ids.end(), piece.begin(), piece.end());
            }
            return ids;
        }
        // CharTokenizer (UTF-8 codepoints)
        size_t i = 0;
        while (i < text.size()) {
            unsigned char c = static_cast<unsigned char>(text[i]);
            size_t len = 1;
            if ((c & 0xE0) == 0xC0) len = 2;
            else if ((c & 0xF0) == 0xE0) len = 3;
            else if ((c & 0xF8) == 0xF0) len = 4;
            if (i + len > text.size()) len = text.size() - i;
            std::string ch = text.substr(i, len);
            auto it = str_to_id.find(ch);
            ids.push_back(it != str_to_id.end() ? it->second : 0);
            i += len;
        }
        return ids;
    }

    std::string decode_token(int32_t tok) const {
        if (tok_kind == 1) {
            return std::string(1, static_cast<char>(tok & 0xFF));
        }
        if (tok_kind == 2) {
            if (tok >= 0 && tok < static_cast<int32_t>(id_to_str.size())) return id_to_str[tok];
            return "";
        }
        if (tok > 0 && tok < vocab_size) return id_to_str[tok];
        return "";
    }

    const std::vector<float>& step(int32_t token_id, std::vector<GeoFieldLayerState>& state) {
        const int D = d_model;
        const int H = n_heads;
        const int dk = d_key;
        const int dv = d_val;
        const int R = n_householder;

        int32_t tid = std::max(0, std::min(vocab_size - 1, token_id));
        std::memcpy(x.data(), emb.data() + static_cast<size_t>(tid) * D, sizeof(float) * D);

        for (int l = 0; l < n_layers; ++l) {
            const auto& lw = layers[l];
            auto& st = state[l];

            rmsnorm(x.data(), lw.norm1.data(), x_n1.data(), D);

            if (lw.is_swa) {
                const int dh = D / H;
                const int W = swa_window;
                const int Wp = std::max(0, W - 1);
                const float scale = 1.0f / std::sqrt(static_cast<float>(dh));

                matvec(x_n1.data(), lw.w_q.data(), nullptr, q_swa.data(), D, D);
                matvec(x_n1.data(), lw.w_k.data(), nullptr, k_swa.data(), D, D);
                matvec(x_n1.data(), lw.w_v.data(), nullptr, v_swa.data(), D, D);

                const int filled = st.filled;
                const int L_win = filled + 1;

                for (int h = 0; h < H; ++h) {
                    const float* qh = q_swa.data() + static_cast<size_t>(h) * dh;
                    const float* kh = k_swa.data() + static_cast<size_t>(h) * dh;
                    const float* vh = v_swa.data() + static_cast<size_t>(h) * dh;
                    const float* rb = lw.rel_bias.data() + static_cast<size_t>(h) * W;
                    float* kb_h = st.k_buf.data() + static_cast<size_t>(h) * Wp * dh;
                    float* vb_h = st.v_buf.data() + static_cast<size_t>(h) * Wp * dh;

                    // Compute scores over [Wp - filled .. Wp - 1] + current token
                    double max_s = -1e30;
                    for (int j = 0; j < filled; ++j) {
                        const float* kj = kb_h + static_cast<size_t>(Wp - filled + j) * dh;
                        float dot = 0.0f;
                        for (int d = 0; d < dh; ++d) dot += qh[d] * kj[d];
                        int dist = L_win - 1 - j;
                        float sc = dot * scale + rb[dist];
                        swa_scores[j] = sc;
                        if (sc > max_s) max_s = sc;
                    }
                    // Current token (dist = 0)
                    {
                        float dot = 0.0f;
                        for (int d = 0; d < dh; ++d) dot += qh[d] * kh[d];
                        float sc = dot * scale + rb[0];
                        swa_scores[filled] = sc;
                        if (sc > max_s) max_s = sc;
                    }
                    double sum_e = 0.0;
                    for (int j = 0; j < L_win; ++j) {
                        swa_scores[j] = static_cast<float>(std::exp(static_cast<double>(swa_scores[j]) - max_s));
                        sum_e += swa_scores[j];
                    }
                    const float inv_e = static_cast<float>(1.0 / sum_e);
                    float* oh = swa_out.data() + static_cast<size_t>(h) * dh;
                    std::memset(oh, 0, sizeof(float) * dh);
                    for (int j = 0; j < filled; ++j) {
                        const float pr = swa_scores[j] * inv_e;
                        const float* vj = vb_h + static_cast<size_t>(Wp - filled + j) * dh;
                        for (int d = 0; d < dh; ++d) oh[d] += pr * vj[d];
                    }
                    {
                        const float pr = swa_scores[filled] * inv_e;
                        for (int d = 0; d < dh; ++d) oh[d] += pr * vh[d];
                    }

                    // Roll ring buffer left by 1 and insert current k_t, v_t
                    if (Wp > 0) {
                        if (Wp > 1) {
                            std::memmove(kb_h, kb_h + dh, sizeof(float) * static_cast<size_t>(Wp - 1) * dh);
                            std::memmove(vb_h, vb_h + dh, sizeof(float) * static_cast<size_t>(Wp - 1) * dh);
                        }
                        std::memcpy(kb_h + static_cast<size_t>(Wp - 1) * dh, kh, sizeof(float) * dh);
                        std::memcpy(vb_h + static_cast<size_t>(Wp - 1) * dh, vh, sizeof(float) * dh);
                    }
                }
                st.filled = std::min(Wp, filled + 1);
                matvec(swa_out.data(), lw.w_o.data(), nullptr, geo_out.data(), D, D);
                for (int d = 0; d < D; ++d) x[d] += geo_out[d];
            } else {
                if (conv_kernel > 1) {
                    const int K = conv_kernel;
                    std::memcpy(conv_acc.data(), lw.conv_b.data(), sizeof(float) * D);
                    for (int j = 0; j < K - 1; ++j) {
                        const float* bx = st.conv_buf.data() + static_cast<size_t>(j) * D;
                        const float* wj = lw.conv_w.data() + static_cast<size_t>(j) * D;
                        for (int d = 0; d < D; ++d) conv_acc[d] += bx[d] * wj[d];
                    }
                    const float* w_last = lw.conv_w.data() + static_cast<size_t>(K - 1) * D;
                    for (int d = 0; d < D; ++d) {
                        conv_acc[d] += x_n1[d] * w_last[d];
                        u[d] = x_n1[d] + lw.conv_scale[d] * silu(conv_acc[d]);
                    }
                    if (K > 2) {
                        std::memmove(st.conv_buf.data(), st.conv_buf.data() + D, sizeof(float) * (K - 2) * D);
                    }
                    std::memcpy(st.conv_buf.data() + static_cast<size_t>(K - 2) * D, x_n1.data(), sizeof(float) * D);
                } else {
                    std::memcpy(u.data(), x_n1.data(), sizeof(float) * D);
                }

                matvec(u.data(), lw.w_proj.data(), lw.b_proj.data(), proj.data(), D, total_proj_dim);

                for (int h = 0; h < H; ++h) {
                    const float* ph = proj.data() + static_cast<size_t>(h) * head_proj_dim;
                    float* Sh = st.S.data() + static_cast<size_t>(h) * dk * dv;
                    float* yh = y_flat.data() + static_cast<size_t>(h) * dv;

                    const float* p_base = ph;
                    const float* g_base = ph + R * dk;
                    const float* k_raw = g_base + n_pairs;
                    const float a_raw = k_raw[dk];
                    const float* v_raw = k_raw + dk + 1;
                    const float* q_raw = v_raw + dv;

                    for (int p = 0; p < n_pairs; ++p) {
                        const float* p1 = p_base + static_cast<size_t>(2 * p) * dk;
                        const float* p2 = p_base + static_cast<size_t>(2 * p + 1) * dk;
                        float* n1 = n_buf.data() + static_cast<size_t>(2 * p) * dk;
                        float* n2 = n_buf.data() + static_cast<size_t>(2 * p + 1) * dk;
                        unit_norm(p1, n1, dk);
                        float sc = 2.0f * fast_sigmoid(g_base[p]);
                        for (int i = 0; i < dk; ++i) z2[i] = n1[i] + sc * p2[i];
                        unit_norm(z2.data(), n2, dk);
                    }
                    if (has_odd_hh) {
                        unit_norm(p_base + static_cast<size_t>(R - 1) * dk, n_buf.data() + static_cast<size_t>(R - 1) * dk, dk);
                    }

                    for (int r = 0; r < R; ++r) {
                        const float* nr = n_buf.data() + static_cast<size_t>(r) * dk;
                        std::memset(tmp_k.data(), 0, sizeof(float) * dv);
                        for (int i = 0; i < dk; ++i) {
                            float ni = nr[i];
                            const float* row = Sh + static_cast<size_t>(i) * dv;
                            for (int j = 0; j < dv; ++j) tmp_k[j] += ni * row[j];
                        }
                        for (int i = 0; i < dk; ++i) {
                            float fac = 2.0f * nr[i];
                            float* row = Sh + static_cast<size_t>(i) * dv;
                            for (int j = 0; j < dv; ++j) row[j] -= fac * tmp_k[j];
                        }
                    }

                    unit_norm(k_raw, k_hat.data(), dk);
                    float alpha = fast_sigmoid(a_raw);
                    std::memset(tmp_k.data(), 0, sizeof(float) * dv);
                    for (int i = 0; i < dk; ++i) {
                        float ki = k_hat[i];
                        const float* row = Sh + static_cast<size_t>(i) * dv;
                        for (int j = 0; j < dv; ++j) tmp_k[j] += ki * row[j];
                    }
                    for (int j = 0; j < dv; ++j) tmp_k[j] = v_raw[j] - tmp_k[j];
                    for (int i = 0; i < dk; ++i) {
                        float fac = alpha * k_hat[i];
                        float* row = Sh + static_cast<size_t>(i) * dv;
                        for (int j = 0; j < dv; ++j) row[j] += fac * tmp_k[j];
                    }

                    unit_norm(q_raw, q_hat.data(), dk);
                    std::memset(yh, 0, sizeof(float) * dv);
                    for (int i = 0; i < dk; ++i) {
                        float qi = q_hat[i];
                        const float* row = Sh + static_cast<size_t>(i) * dv;
                        for (int j = 0; j < dv; ++j) yh[j] += qi * row[j];
                    }
                }

                if (use_out_gate) {
                    matvec(x_n1.data(), lw.w_ogate.data(), lw.b_ogate.data(), og_pre.data(), D, H * dv);
                    for (int i = 0; i < H * dv; ++i) y_flat[i] *= silu(og_pre[i]);
                }

                matvec(y_flat.data(), lw.w_o.data(), nullptr, geo_out.data(), H * dv, D);
                for (int d = 0; d < D; ++d) x[d] += geo_out[d];
            }

            // SwiGLU FFN sub-block
            rmsnorm(x.data(), lw.norm2.data(), x_n2.data(), D);
            matvec(x_n2.data(), lw.w_gate.data(), nullptr, g_pre.data(), D, d_ff);
            matvec(x_n2.data(), lw.w_up.data(), nullptr, u_pre.data(), D, d_ff);
            for (int f = 0; f < d_ff; ++f) mid[f] = silu(g_pre[f]) * u_pre[f];
            matvec(mid.data(), lw.w_down.data(), nullptr, ff_out.data(), d_ff, D);
            for (int d = 0; d < D; ++d) x[d] += ff_out[d];
        }

        rmsnorm(x.data(), norm_f.data(), h_f.data(), D);
        if (tie_embeddings) {
            matvec_transposed(h_f.data(), emb.data(), b_out.data(), logits.data(), out_dim, D);
        } else {
            matvec(h_f.data(), w_out.data(), b_out.data(), logits.data(), D, out_dim);
        }
        return logits;
    }

    int32_t sample_token(const std::vector<float>& lg, float temperature, int top_k, std::mt19937& rng) const {
        const int V = static_cast<int>(lg.size());
        if (temperature <= 0.0f) {
            return static_cast<int32_t>(std::max_element(lg.begin(), lg.end()) - lg.begin());
        }
        std::vector<int> idx(V);
        std::iota(idx.begin(), idx.end(), 0);
        int k = (top_k > 0 && top_k < V) ? top_k : V;
        if (k < V) {
            std::nth_element(idx.begin(), idx.begin() + k, idx.end(),
                             [&](int a, int b) { return lg[a] > lg[b]; });
            idx.resize(k);
        }
        double max_v = -1e30;
        for (int id : idx) max_v = std::max(max_v, static_cast<double>(lg[id]) / temperature);
        std::vector<double> probs(k);
        double sum_p = 0.0;
        for (int i = 0; i < k; ++i) {
            probs[i] = std::exp(static_cast<double>(lg[idx[i]]) / temperature - max_v);
            sum_p += probs[i];
        }
        std::uniform_real_distribution<double> u01(0.0, sum_p);
        double r = u01(rng);
        double acc = 0.0;
        for (int i = 0; i < k; ++i) {
            acc += probs[i];
            if (r <= acc) return idx[i];
        }
        return idx.back();
    }
};

} // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string prompt = "# GeoField";
    std::string verify_tokens;
    std::string verify_text;
    std::string stop_str;
    int max_tokens = 200;
    int top_k = 20;
    int bench_steps = 0;
    float temp = 0.7f;
    uint32_t seed = 42;
    bool interactive = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = std::stof(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc) top_k = std::stoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--bench" && i + 1 < argc) bench_steps = std::stoi(argv[++i]);
        else if (a == "--verify-tokens" && i + 1 < argc) verify_tokens = argv[++i];
        else if (a == "--verify-encode" && i + 1 < argc) verify_text = argv[++i];
        else if (a == "--stop" && i + 1 < argc) stop_str = argv[++i];
        else if (a == "--interactive") interactive = true;
        else if (a == "--help" || a == "-h") {
            std::cout << "Usage: geofield_cli --model <file.gfbin> [--prompt TEXT] [--max-tokens N]\n"
                      << "                    [--temp F] [--top-k K] [--seed S] [--stop STR] [--interactive]\n"
                      << "                    [--bench N] [--verify-tokens \"1,4,7\"] [--verify-encode TEXT]\n";
            return 0;
        }
    }

    if (model_path.empty()) {
        std::cerr << "Error: --model <file.gfbin> is required\n";
        return 1;
    }

    GeoFieldModel model;
    if (!model.load(model_path)) return 1;

    if (!verify_text.empty()) {
        auto ids = model.encode(verify_text);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i) std::cout << ",";
            std::cout << ids[i];
        }
        std::cout << "\n";
        return 0;
    }

    if (!verify_tokens.empty()) {
        auto state = model.init_state();
        std::stringstream ss(verify_tokens);
        std::string item;
        std::vector<int32_t> toks;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) toks.push_back(std::stoi(item));
        }
        const std::vector<float>* lg = nullptr;
        for (int32_t t : toks) lg = &model.step(t, state);
        if (lg) {
            std::cout << std::setprecision(9);
            for (size_t i = 0; i < lg->size(); ++i) {
                if (i) std::cout << ",";
                std::cout << (*lg)[i];
            }
            std::cout << "\n";
        }
        return 0;
    }

    if (bench_steps > 0) {
        auto state = model.init_state();
        for (int i = 0; i < 64; ++i) model.step(i % model.vocab_size, state);
        auto t0 = std::chrono::steady_clock::now();
        float sink = 0.0f;
        for (int i = 0; i < bench_steps; ++i) {
            const auto& lg = model.step(i % model.vocab_size, state);
            sink += lg[0];
        }
        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        double us_per_tok = (sec * 1e6) / bench_steps;
        double tok_per_sec = bench_steps / sec;
        std::cout << std::fixed << std::setprecision(2)
                  << "GeoField C++17 Benchmark (" << bench_steps << " tokens, constant O(1) state = "
                  << (model.state_bytes() / 1024.0) << " KB):\n"
                  << "  Latency:    " << us_per_tok << " us/token\n"
                  << "  Throughput: " << tok_per_sec << " tokens/sec\n"
                  << "  (checksum=" << sink << ")\n";
        return 0;
    }

    std::mt19937 rng(seed);
    if (interactive) {
        auto state = model.init_state();
        std::cout << "GeoField C++17 Interactive Streaming REPL (O(1) state = "
                  << std::fixed << std::setprecision(2) << (model.state_bytes() / 1024.0)
                  << " KB). Type /reset to clear state, /quit to exit.\n";
        std::string line;
        while (true) {
            std::cout << "\n> " << std::flush;
            if (!std::getline(std::cin, line)) break;
            if (line == "/quit" || line == "/exit") break;
            if (line == "/reset") {
                state = model.init_state();
                std::cout << "[state reset]\n";
                continue;
            }
            auto toks = model.encode(line + "\n");
            const std::vector<float>* lg = nullptr;
            for (int32_t t : toks) lg = &model.step(t, state);
            std::string acc;
            for (int i = 0; i < max_tokens && lg; ++i) {
                int32_t nxt = model.sample_token(*lg, temp, top_k, rng);
                std::string piece = model.decode_token(nxt);
                acc += piece;
                if (!stop_str.empty() && acc.size() >= stop_str.size() &&
                    acc.find(stop_str) != std::string::npos) {
                    break;
                }
                std::cout << piece << std::flush;
                lg = &model.step(nxt, state);
            }
            std::cout << "\n";
        }
        return 0;
    }

    auto state = model.init_state();
    auto ptoks = model.encode(prompt);
    if (ptoks.empty()) ptoks.push_back(1);
    std::cout << prompt << std::flush;

    auto t0 = std::chrono::steady_clock::now();
    const std::vector<float>* lg = nullptr;
    for (int32_t t : ptoks) lg = &model.step(t, state);
    std::string acc;
    int gen_count = 0;
    for (int i = 0; i < max_tokens; ++i) {
        int32_t nxt = model.sample_token(*lg, temp, top_k, rng);
        std::string piece = model.decode_token(nxt);
        acc += piece;
        if (!stop_str.empty() && acc.find(stop_str) != std::string::npos) {
            break;
        }
        std::cout << piece << std::flush;
        gen_count++;
        lg = &model.step(nxt, state);
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    int total_toks = static_cast<int>(ptoks.size()) + gen_count;
    std::cerr << "\n\n[GeoField C++17 | " << total_toks << " toks in " << std::fixed
              << std::setprecision(3) << sec << "s (" << std::setprecision(0)
              << (total_toks / std::max(1e-9, sec)) << " tok/s) | constant state: "
              << std::setprecision(2) << (model.state_bytes() / 1024.0) << " KB]\n";
    return 0;
}
