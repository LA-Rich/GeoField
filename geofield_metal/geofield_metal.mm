// Standalone Zero-Python Native Apple Metal Runtime for GeoField-H (v4 & Distilled Qwen)
// Supports Q4, Q3, Q2, and Mixed-Precision (q3_mixed / q2_mixed) in ONE 80 KB binary!
// Compile:
//   clang++ -O3 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
//     geofield_metal/geofield_metal.mm -o geofield_metal/geofield_metal_cli

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

struct QMVParams {
    uint32_t N;
    uint32_t K;
    uint32_t gs;
    uint32_t has_bias;
    uint32_t add_res;
};

struct NormParams {
    uint32_t D;
    float eps;
};

struct GeoStepParams {
    uint32_t H;
    uint32_t dk;
    uint32_t dv;
    uint32_t P;
    uint32_t R;
    uint32_t surprise;
    uint32_t sep_v;
    float dz;
};

struct SWAParams {
    uint32_t H;
    uint32_t H_kv;
    uint32_t dh;
    uint32_t W;
    uint32_t use_qk_norm;
    float scale;
    float rope_theta;
};

struct TensorInfo {
    bool is_quant = false;
    uint32_t bits = 0;
    uint32_t gs = 64;
    uint32_t out_dim = 0;
    uint32_t in_dim = 0;
    uint64_t offset = 0;
    uint64_t s_offset = 0;
    uint64_t b_offset = 0;
    bool has_bias = false;
    uint64_t bias_offset = 0;
};

struct BlockTensors {
    bool is_swa = false;
    bool has_sep_v = false;
    TensorInfo norm1, norm2, w_o, w_gate_up, w_down;
    TensorInfo proj, v_proj, s0, conv_w, conv_b, conv_scale;
    TensorInfo w_qkv, q_norm, k_norm, rel_bias;
};

struct ModelCfg {
    std::string arch = "geofield_v4";
    uint32_t vocab_size = 32000;
    uint32_t d_model = 896;
    uint32_t n_heads = 14;
    uint32_t n_kv_heads = 14;
    uint32_t d_key = 8;
    uint32_t d_val = 64;
    uint32_t n_householder = 2;
    uint32_t conv_kernel = 4;
    uint32_t d_ff = 2560;
    uint32_t n_core = 4;
    uint32_t loop_k = 3;
    uint32_t n_layers = 0;
    uint32_t swa_every = 4;
    uint32_t swa_window = 256;
    float rot_deadzone = 0.05f;
    float rms_eps = 1e-5f;
    float rope_theta = 10000.0f;
    bool qk_norm = true;
    bool surprise_gate = true;
    bool tie_word_embeddings = true;
};

static TensorInfo parse_tensor(NSDictionary* dict) {
    TensorInfo t;
    if (!dict) return t;
    if ([dict[@"kind"] isEqualToString:@"quant"]) {
        t.is_quant = true;
        t.bits = [dict[@"bits"] unsignedIntValue];
        t.gs = [dict[@"group_size"] unsignedIntValue];
        t.out_dim = [dict[@"out_dim"] unsignedIntValue];
        t.in_dim = [dict[@"in_dim"] unsignedIntValue];
        t.offset = [dict[@"w_offset"] unsignedLongLongValue];
        t.s_offset = [dict[@"s_offset"] unsignedLongLongValue];
        t.b_offset = [dict[@"b_offset"] unsignedLongLongValue];
        t.has_bias = [dict[@"has_bias"] boolValue];
        if (t.has_bias) t.bias_offset = [dict[@"bias_offset"] unsignedLongLongValue];
    } else {
        t.is_quant = false;
        t.offset = [dict[@"offset"] unsignedLongLongValue];
    }
    return t;
}

static BlockTensors load_block(NSDictionary* td, const std::string& pfx, bool is_swa, bool is_qwen, bool qk_norm, uint32_t conv_k) {
    auto get = [&](const std::string& k) -> TensorInfo {
        NSString* ns = [NSString stringWithUTF8String:(pfx + "." + k).c_str()];
        return parse_tensor(td[ns]);
    };
    BlockTensors b;
    b.is_swa = is_swa;
    b.has_sep_v = is_qwen && !is_swa;
    b.norm1 = get("norm1");
    b.norm2 = get("norm2");
    b.w_o = get("w_o");
    b.w_gate_up = get("ffn.w_gate_up");
    b.w_down = get("ffn.w_down");
    if (is_swa) {
        b.w_qkv = get("w_qkv");
        if (qk_norm) { b.q_norm = get("q_norm"); b.k_norm = get("k_norm"); }
        if (!is_qwen) b.rel_bias = get("rel_bias");
    } else {
        b.proj = get("proj");
        if (b.has_sep_v) b.v_proj = get("v_proj");
        b.s0 = get("s0");
        if (conv_k > 1) {
            b.conv_w = get("conv_w");
            b.conv_b = get("conv_b");
            b.conv_scale = get("conv_scale");
        }
    }
    return b;
}

struct GeoFieldMetalEngine {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLBuffer> weights_buf;
    id<MTLBuffer> dummy_buf;
    void* mmap_ptr = nullptr;
    size_t mmap_size = 0;

    id<MTLComputePipelineState> p_embed_q4, p_qmv_q4, p_qmv_q3, p_qmv_q2;
    id<MTLComputePipelineState> p_qmv_swiglu_q4, p_qmv_swiglu_q3, p_qmv_swiglu_q2;
    id<MTLComputePipelineState> p_rmsnorm, p_rmsnorm_conv4, p_geostep;
    id<MTLComputePipelineState> p_swastep, p_rope_kv, p_swa_rope;
    id<MTLComputePipelineState> p_loop_inj, p_argmax1, p_argmax2;

    ModelCfg cfg;
    TensorInfo t_embed, t_lm_head, t_norm_f, t_loop_emb, t_loop_anchor;
    BlockTensors prelude, coda;
    std::vector<BlockTensors> core_blocks;
    std::vector<BlockTensors> flat_layers;

    id<MTLBuffer> b_x, b_xin, b_xn, b_u, b_proj, b_vsep, b_y, b_ff_mid, b_logits;
    id<MTLBuffer> b_tok, b_pos, b_argmax_v, b_argmax_i, b_out_seq;

    std::vector<id<MTLBuffer>> s_states, conv_bufs, k_rings, v_rings;

    id<MTLComputePipelineState> make_pso(id<MTLLibrary> lib, const char* name) {
        NSError* err = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) { fprintf(stderr, "Missing Metal kernel: %s\n", name); exit(1); }
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) { fprintf(stderr, "PSO error %s: %s\n", name, err.localizedDescription.UTF8String); exit(1); }
        return pso;
    }

    bool init(const std::string& gfm_path, const std::string& metal_src_path) {
        device = MTLCreateSystemDefaultDevice();
        if (!device) { fprintf(stderr, "No Metal GPU found!\n"); return false; }
        queue = [device newCommandQueue];

        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:metal_src_path.c_str()]
                                                  encoding:NSUTF8StringEncoding error:&err];
        if (!src) { fprintf(stderr, "Failed to read %s\n", metal_src_path.c_str()); return false; }
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeFast;
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&err];
        if (!lib) { fprintf(stderr, "Metal compile failed: %s\n", err.localizedDescription.UTF8String); return false; }

        p_embed_q4      = make_pso(lib, "embed_q4");
        p_qmv_q4        = make_pso(lib, "qmv_q4");
        p_qmv_q3        = make_pso(lib, "qmv_q3");
        p_qmv_q2        = make_pso(lib, "qmv_q2");
        p_qmv_swiglu_q4 = make_pso(lib, "qmv_swiglu_q4");
        p_qmv_swiglu_q3 = make_pso(lib, "qmv_swiglu_q3");
        p_qmv_swiglu_q2 = make_pso(lib, "qmv_swiglu_q2");
        p_rmsnorm       = make_pso(lib, "rmsnorm_f32");
        p_rmsnorm_conv4 = make_pso(lib, "rmsnorm_conv4_step_f32");
        p_geostep       = make_pso(lib, "geofield_fused_proj_step_f32");
        p_swastep       = make_pso(lib, "swa_ring_step_f32");
        p_rope_kv       = make_pso(lib, "rope_kv_ring_write_f32");
        p_swa_rope      = make_pso(lib, "swa_rope_gqa_step_f32");
        p_loop_inj      = make_pso(lib, "loop_inject_f32");
        p_argmax1       = make_pso(lib, "argmax_stage1_f32");
        p_argmax2       = make_pso(lib, "argmax_stage2_f32");

        int fd = open(gfm_path.c_str(), O_RDONLY);
        if (fd < 0) { perror("open .gfm"); return false; }
        struct stat st;
        fstat(fd, &st);
        mmap_size = st.st_size;
        mmap_ptr = mmap(nullptr, mmap_size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (mmap_ptr == MAP_FAILED) { perror("mmap"); return false; }

        const uint8_t* base = (const uint8_t*)mmap_ptr;
        if (memcmp(base, "GFM1", 4) != 0) { fprintf(stderr, "Invalid GFM magic!\n"); return false; }
        uint32_t hdr_len = 0;
        memcpy(&hdr_len, base + 4, 4);
        NSData* jdata = [NSData dataWithBytesNoCopy:(void*)(base + 8) length:hdr_len freeWhenDone:NO];
        NSDictionary* hdr = [NSJSONSerialization JSONObjectWithData:jdata options:0 error:&err];
        if (!hdr) { fprintf(stderr, "JSON header parse failed!\n"); return false; }

        uint64_t pfx_len = 8 + hdr_len;
        uint64_t pad = (256 - (pfx_len % 256)) % 256;
        uint64_t data_start = pfx_len + pad;

        weights_buf = [device newBufferWithBytes:(base + data_start)
                                          length:(mmap_size - data_start)
                                         options:MTLResourceStorageModeShared];
        dummy_buf = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];

        cfg.arch                = [hdr[@"arch"] UTF8String];
        cfg.vocab_size          = [hdr[@"vocab_size"] unsignedIntValue];
        cfg.d_model             = [hdr[@"d_model"] unsignedIntValue];
        cfg.n_heads             = [hdr[@"n_heads"] unsignedIntValue];
        cfg.n_kv_heads          = [hdr[@"n_kv_heads"] unsignedIntValue];
        cfg.d_key               = [hdr[@"d_key"] unsignedIntValue];
        cfg.d_val               = [hdr[@"d_val"] unsignedIntValue];
        cfg.n_householder       = [hdr[@"n_householder"] unsignedIntValue];
        cfg.conv_kernel         = [hdr[@"conv_kernel"] unsignedIntValue];
        cfg.d_ff                = [hdr[@"d_ff"] unsignedIntValue];
        cfg.n_core              = [hdr[@"n_core"] unsignedIntValue];
        cfg.loop_k              = [hdr[@"loop_k"] unsignedIntValue];
        cfg.n_layers            = [hdr[@"n_layers"] unsignedIntValue];
        cfg.swa_every           = [hdr[@"swa_every"] unsignedIntValue];
        cfg.swa_window          = [hdr[@"swa_window"] unsignedIntValue];
        cfg.rot_deadzone        = [hdr[@"rot_deadzone"] floatValue];
        cfg.rms_eps             = [hdr[@"rms_eps"] floatValue];
        cfg.rope_theta          = [hdr[@"rope_theta"] floatValue];
        cfg.qk_norm             = [hdr[@"qk_norm"] boolValue];
        cfg.surprise_gate       = [hdr[@"surprise_gate"] boolValue];
        cfg.tie_word_embeddings = [hdr[@"tie_word_embeddings"] boolValue];

        NSDictionary* td = hdr[@"tensors"];
        t_embed   = parse_tensor(td[@"embed"]);
        t_norm_f  = parse_tensor(td[@"norm_f"]);
        t_lm_head = cfg.tie_word_embeddings ? t_embed : parse_tensor(td[@"lm_head"]);

        bool is_qwen = (cfg.arch == "geofield_qwen");
        uint32_t max_proj = 3 * cfg.d_model;
        uint32_t eff_layers = 0;

        if (!is_qwen) {
            t_loop_emb    = parse_tensor(td[@"loop_emb"]);
            t_loop_anchor = parse_tensor(td[@"loop_anchor"]);
            prelude = load_block(td, "prelude", false, false, cfg.qk_norm, cfg.conv_kernel);
            coda    = load_block(td, "coda", false, false, cfg.qk_norm, cfg.conv_kernel);
            max_proj = std::max(max_proj, prelude.proj.out_dim);
            for (uint32_t i = 0; i < cfg.n_core; ++i) {
                bool is_swa = (cfg.swa_every > 0 && ((i + 1) % cfg.swa_every == 0));
                core_blocks.push_back(load_block(td, "core." + std::to_string(i), is_swa, false, cfg.qk_norm, cfg.conv_kernel));
            }
            eff_layers = 1 + cfg.loop_k * cfg.n_core + 1;
        } else {
            for (uint32_t i = 0; i < cfg.n_layers; ++i) {
                bool is_swa = (cfg.swa_every > 0 && ((i + 1) % cfg.swa_every == 0));
                auto blk = load_block(td, "layers." + std::to_string(i), is_swa, true, false, cfg.conv_kernel);
                if (!is_swa) max_proj = std::max(max_proj, blk.proj.out_dim);
                else max_proj = std::max(max_proj, blk.w_qkv.out_dim);
                flat_layers.push_back(blk);
            }
            eff_layers = cfg.n_layers;
        }

        uint32_t D = cfg.d_model;
        auto mkbuf = [&](size_t bytes) {
            return [device newBufferWithLength:std::max<size_t>(bytes, 256) options:MTLResourceStorageModeShared];
        };
        b_x        = mkbuf(D * 4);
        b_xin      = mkbuf(D * 4);
        b_xn       = mkbuf(D * 4);
        b_u        = mkbuf(D * 4);
        b_proj     = mkbuf(max_proj * 4);
        b_vsep     = mkbuf(cfg.n_heads * cfg.d_val * 4);
        b_y        = mkbuf(cfg.n_heads * cfg.d_val * 4);
        b_ff_mid   = mkbuf(cfg.d_ff * 4);
        b_logits   = mkbuf(cfg.vocab_size * 4);
        b_tok      = mkbuf(16);
        b_pos      = mkbuf(16);
        uint32_t n_arg_blks = (cfg.vocab_size + 255) / 256;
        b_argmax_v = mkbuf(n_arg_blks * 4);
        b_argmax_i = mkbuf(n_arg_blks * 4);
        b_out_seq  = mkbuf(4096 * 4);

        s_states.resize(eff_layers);
        conv_bufs.resize(eff_layers);
        k_rings.resize(eff_layers);
        v_rings.resize(eff_layers);
        uint32_t dh = D / cfg.n_heads;
        for (uint32_t l = 0; l < eff_layers; ++l) {
            bool is_swa = false;
            if (is_qwen) is_swa = flat_layers[l].is_swa;
            else if (l > 0 && l <= cfg.loop_k * cfg.n_core) is_swa = core_blocks[(l - 1) % cfg.n_core].is_swa;
            if (is_swa) {
                size_t rb = (size_t)cfg.n_kv_heads * cfg.swa_window * dh * 2;
                k_rings[l] = mkbuf(rb);
                v_rings[l] = mkbuf(rb);
            } else {
                s_states[l]  = mkbuf((size_t)cfg.n_heads * cfg.d_key * cfg.d_val * 4);
                conv_bufs[l] = mkbuf((size_t)(cfg.conv_kernel - 1) * D * 4);
            }
        }
        reset_state();
        return true;
    }

    void reset_state() {
        *(uint32_t*)b_pos.contents = 0;
        const uint8_t* wbase = (const uint8_t*)weights_buf.contents;
        uint32_t dh = cfg.d_model / cfg.n_heads;
        size_t rb = (size_t)cfg.n_kv_heads * cfg.swa_window * dh * 2;
        auto init_geo = [&](uint32_t l, const BlockTensors& blk) {
            memcpy(s_states[l].contents, wbase + blk.s0.offset, (size_t)cfg.n_heads * cfg.d_key * cfg.d_val * 4);
            memset(conv_bufs[l].contents, 0, (size_t)(cfg.conv_kernel - 1) * cfg.d_model * 4);
        };
        if (cfg.arch == "geofield_qwen") {
            for (uint32_t i = 0; i < cfg.n_layers; ++i) {
                if (flat_layers[i].is_swa) {
                    memset(k_rings[i].contents, 0, rb);
                    memset(v_rings[i].contents, 0, rb);
                } else {
                    init_geo(i, flat_layers[i]);
                }
            }
        } else {
            init_geo(0, prelude);
            uint32_t idx = 1;
            for (uint32_t k = 0; k < cfg.loop_k; ++k) {
                for (uint32_t i = 0; i < cfg.n_core; ++i, ++idx) {
                    if (core_blocks[i].is_swa) {
                        memset(k_rings[idx].contents, 0, rb);
                        memset(v_rings[idx].contents, 0, rb);
                    } else {
                        init_geo(idx, core_blocks[i]);
                    }
                }
            }
            init_geo(idx, coda);
        }
    }

    void encode_qmv(id<MTLComputeCommandEncoder> enc, const TensorInfo& t, id<MTLBuffer> x, id<MTLBuffer> y, bool add_res = false) {
        id<MTLComputePipelineState> pso = (t.bits == 4) ? p_qmv_q4 : ((t.bits == 2) ? p_qmv_q2 : p_qmv_q3);
        [enc setComputePipelineState:pso];
        QMVParams p{t.out_dim, t.in_dim, t.gs, t.has_bias ? 1u : 0u, add_res ? 1u : 0u};
        [enc setBuffer:weights_buf offset:t.offset atIndex:0];
        [enc setBuffer:weights_buf offset:t.s_offset atIndex:1];
        [enc setBuffer:weights_buf offset:t.b_offset atIndex:2];
        [enc setBuffer:(t.has_bias ? weights_buf : dummy_buf) offset:(t.has_bias ? t.bias_offset : 0) atIndex:3];
        [enc setBuffer:x offset:0 atIndex:4];
        [enc setBuffer:y offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        uint32_t n_tg = (t.out_dim + 7) / 8;
        [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_qmv_swiglu(id<MTLComputeCommandEncoder> enc, const TensorInfo& t, id<MTLBuffer> x, id<MTLBuffer> y) {
        id<MTLComputePipelineState> pso = (t.bits == 4) ? p_qmv_swiglu_q4 : ((t.bits == 2) ? p_qmv_swiglu_q2 : p_qmv_swiglu_q3);
        [enc setComputePipelineState:pso];
        uint32_t d_ff = t.out_dim / 2;
        QMVParams p{d_ff, t.in_dim, t.gs, 0u, 0u};
        [enc setBuffer:weights_buf offset:t.offset atIndex:0];
        [enc setBuffer:weights_buf offset:t.s_offset atIndex:1];
        [enc setBuffer:weights_buf offset:t.b_offset atIndex:2];
        [enc setBuffer:x offset:0 atIndex:3];
        [enc setBuffer:y offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        uint32_t n_tg = (d_ff + 3) / 4;
        [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_block(id<MTLComputeCommandEncoder> enc, const BlockTensors& blk, uint32_t st_idx, bool is_qwen) {
        NormParams np{cfg.d_model, cfg.rms_eps};
        if (blk.is_swa) {
            [enc setComputePipelineState:p_rmsnorm];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:weights_buf offset:blk.norm1.offset atIndex:1];
            [enc setBuffer:b_xn offset:0 atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_qmv(enc, blk.w_qkv, b_xn, b_proj, false);

            uint32_t dh = cfg.d_model / cfg.n_heads;
            SWAParams sp{cfg.n_heads, cfg.n_kv_heads, dh, cfg.swa_window, cfg.qk_norm ? 1u : 0u, 1.0f / std::sqrt((float)dh), cfg.rope_theta};
            if (is_qwen) {
                [enc setComputePipelineState:p_rope_kv];
                [enc setBuffer:b_proj offset:0 atIndex:0];
                [enc setBuffer:k_rings[st_idx] offset:0 atIndex:1];
                [enc setBuffer:v_rings[st_idx] offset:0 atIndex:2];
                [enc setBuffer:b_pos offset:0 atIndex:3];
                [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(cfg.n_kv_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(dh / 2, 1, 1)];

                [enc setComputePipelineState:p_swa_rope];
                [enc setBuffer:b_proj offset:0 atIndex:0];
                [enc setBuffer:k_rings[st_idx] offset:0 atIndex:1];
                [enc setBuffer:v_rings[st_idx] offset:0 atIndex:2];
                [enc setBuffer:b_pos offset:0 atIndex:3];
                [enc setBuffer:b_y offset:0 atIndex:4];
                [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(cfg.n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                [enc setComputePipelineState:p_swastep];
                [enc setBuffer:b_proj offset:0 atIndex:0];
                [enc setBuffer:(cfg.qk_norm ? weights_buf : dummy_buf) offset:(cfg.qk_norm ? blk.q_norm.offset : 0) atIndex:1];
                [enc setBuffer:(cfg.qk_norm ? weights_buf : dummy_buf) offset:(cfg.qk_norm ? blk.k_norm.offset : 0) atIndex:2];
                [enc setBuffer:weights_buf offset:blk.rel_bias.offset atIndex:3];
                [enc setBuffer:k_rings[st_idx] offset:0 atIndex:4];
                [enc setBuffer:v_rings[st_idx] offset:0 atIndex:5];
                [enc setBuffer:b_pos offset:0 atIndex:6];
                [enc setBuffer:b_y offset:0 atIndex:7];
                [enc setBytes:&sp length:sizeof(sp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(cfg.n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
        } else {
            [enc setComputePipelineState:p_rmsnorm_conv4];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:weights_buf offset:blk.norm1.offset atIndex:1];
            [enc setBuffer:weights_buf offset:blk.conv_w.offset atIndex:2];
            [enc setBuffer:weights_buf offset:blk.conv_b.offset atIndex:3];
            [enc setBuffer:weights_buf offset:blk.conv_scale.offset atIndex:4];
            [enc setBuffer:conv_bufs[st_idx] offset:0 atIndex:5];
            [enc setBuffer:b_u offset:0 atIndex:6];
            [enc setBuffer:b_xn offset:0 atIndex:7];
            [enc setBytes:&np length:sizeof(np) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_qmv(enc, blk.proj, b_u, b_proj, false);
            if (blk.has_sep_v) encode_qmv(enc, blk.v_proj, b_xn, b_vsep, false);

            uint32_t P = blk.proj.out_dim / cfg.n_heads;
            GeoStepParams gp{cfg.n_heads, cfg.d_key, cfg.d_val, P, cfg.n_householder, cfg.surprise_gate ? 1u : 0u, blk.has_sep_v ? 1u : 0u, cfg.rot_deadzone};
            [enc setComputePipelineState:p_geostep];
            [enc setBuffer:s_states[st_idx] offset:0 atIndex:0];
            [enc setBuffer:b_proj offset:0 atIndex:1];
            [enc setBuffer:(blk.has_sep_v ? b_vsep : dummy_buf) offset:0 atIndex:2];
            [enc setBuffer:b_y offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            uint32_t tg = std::max(32u, ((cfg.d_val + 31u) / 32u) * 32u);
            [enc dispatchThreadgroups:MTLSizeMake(cfg.n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }

        encode_qmv(enc, blk.w_o, b_y, b_x, /*add_res=*/true);

        [enc setComputePipelineState:p_rmsnorm];
        [enc setBuffer:b_x offset:0 atIndex:0];
        [enc setBuffer:weights_buf offset:blk.norm2.offset atIndex:1];
        [enc setBuffer:b_xn offset:0 atIndex:2];
        [enc setBytes:&np length:sizeof(np) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_qmv_swiglu(enc, blk.w_gate_up, b_xn, b_ff_mid);
        encode_qmv(enc, blk.w_down, b_ff_mid, b_x, /*add_res=*/true);
    }

    void encode_one_token(id<MTLComputeCommandEncoder> enc, bool do_argmax) {
        uint32_t D = cfg.d_model;
        bool is_qwen = (cfg.arch == "geofield_qwen");

        [enc setComputePipelineState:p_embed_q4];
        [enc setBuffer:weights_buf offset:t_embed.offset atIndex:0];
        [enc setBuffer:weights_buf offset:t_embed.s_offset atIndex:1];
        [enc setBuffer:weights_buf offset:t_embed.b_offset atIndex:2];
        [enc setBuffer:b_tok offset:0 atIndex:3];
        [enc setBuffer:b_x offset:0 atIndex:4];
        [enc setBytes:&D length:4 atIndex:5];
        [enc setBytes:&t_embed.gs length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (is_qwen) {
            for (uint32_t i = 0; i < cfg.n_layers; ++i) {
                encode_block(enc, flat_layers[i], i, true);
            }
        } else {
            encode_block(enc, prelude, 0, false);
            uint32_t st_idx = 1;
            for (uint32_t k = 0; k < cfg.loop_k; ++k) {
                uint32_t mode = (k > 0) ? 1u : 0u;
                [enc setComputePipelineState:p_loop_inj];
                [enc setBuffer:b_x offset:0 atIndex:0];
                [enc setBuffer:b_xin offset:0 atIndex:1];
                [enc setBuffer:weights_buf offset:(t_loop_anchor.offset + (uint64_t)k * D * 4) atIndex:2];
                [enc setBuffer:weights_buf offset:(t_loop_emb.offset + (uint64_t)k * D * 4) atIndex:3];
                [enc setBytes:&D length:4 atIndex:4];
                [enc setBytes:&mode length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                for (uint32_t i = 0; i < cfg.n_core; ++i, ++st_idx) {
                    encode_block(enc, core_blocks[i], st_idx, false);
                }
            }
            encode_block(enc, coda, st_idx, false);
        }

        NormParams np{D, cfg.rms_eps};
        [enc setComputePipelineState:p_rmsnorm];
        [enc setBuffer:b_x offset:0 atIndex:0];
        [enc setBuffer:weights_buf offset:t_norm_f.offset atIndex:1];
        [enc setBuffer:b_xn offset:0 atIndex:2];
        [enc setBytes:&np length:sizeof(np) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_qmv(enc, t_lm_head, b_xn, b_logits, false);

        if (do_argmax) {
            uint32_t V = cfg.vocab_size;
            uint32_t n_blks = (V + 255) / 256;
            [enc setComputePipelineState:p_argmax1];
            [enc setBuffer:b_logits offset:0 atIndex:0];
            [enc setBuffer:b_argmax_v offset:0 atIndex:1];
            [enc setBuffer:b_argmax_i offset:0 atIndex:2];
            [enc setBytes:&V length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:p_argmax2];
            [enc setBuffer:b_argmax_v offset:0 atIndex:0];
            [enc setBuffer:b_argmax_i offset:0 atIndex:1];
            [enc setBuffer:b_tok offset:0 atIndex:2];
            [enc setBuffer:b_out_seq offset:0 atIndex:3];
            [enc setBuffer:b_pos offset:0 atIndex:4];
            [enc setBytes:&n_blks length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        }
    }

    int step_single(int tok_id) {
        @autoreleasepool {
            *(int*)b_tok.contents = tok_id;
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_one_token(enc, true);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            return *(int*)b_tok.contents;
        }
    }

    void run_gpu_burst(int start_tok, int n_tokens, int burst = 16) {
        *(int*)b_tok.contents = start_tok;
        int done = 0;
        while (done < n_tokens) {
            int chunk = std::min(burst, n_tokens - done);
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int i = 0; i < chunk; ++i) encode_one_token(enc, true);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            done += chunk;
        }
    }
};

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string model_path, metal_path = "geofield_metal/kernels.metal";
        int bench_n = 0, burst = 1;
        std::vector<int> verify_ids;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--model" && i + 1 < argc) model_path = argv[++i];
            else if (a == "--metal" && i + 1 < argc) metal_path = argv[++i];
            else if (a == "--bench" && i + 1 < argc) bench_n = std::stoi(argv[++i]);
            else if (a == "--burst" && i + 1 < argc) burst = std::stoi(argv[++i]);
            else if (a == "--verify" && i + 1 < argc) {
                std::string s = argv[++i];
                size_t p = 0;
                while (p < s.size()) {
                    size_t c = s.find(',', p);
                    if (c == std::string::npos) c = s.size();
                    verify_ids.push_back(std::stoi(s.substr(p, c - p)));
                    p = c + 1;
                }
            }
        }
        if (model_path.empty()) {
            fprintf(stderr, "Usage: geofield_metal_cli --model <.gfm> [--bench N] [--burst B] [--verify id1,id2,...]\n");
            return 1;
        }

        auto t_load0 = std::chrono::high_resolution_clock::now();
        GeoFieldMetalEngine eng;
        if (!eng.init(model_path, metal_path)) return 1;
        auto t_load1 = std::chrono::high_resolution_clock::now();
        double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();
        printf("Loaded [%s] %s on %s in %.1f ms (%.2f MB)\n",
               eng.cfg.arch.c_str(), model_path.c_str(), eng.device.name.UTF8String, load_ms, eng.mmap_size / (1024.0 * 1024.0));

        if (!verify_ids.empty()) {
            eng.reset_state();
            int nxt = 0;
            for (int tid : verify_ids) nxt = eng.step_single(tid);
            const float* lg = (const float*)eng.b_logits.contents;
            printf("VERIFY_ARGMAX=%d\n", nxt);
            printf("VERIFY_LOGITS=");
            for (int i = 0; i < 8; ++i) printf("%.5f%s", lg[i], (i == 7 ? "\n" : ","));
            printf("VERIFY_GEN=%d", nxt);
            for (int i = 0; i < 15; ++i) {
                nxt = eng.step_single(nxt);
                printf(",%d", nxt);
            }
            printf("\n");
        }

        if (bench_n > 0) {
            eng.reset_state();
            eng.run_gpu_burst(1, 32, burst);
            eng.reset_state();
            auto t0 = std::chrono::high_resolution_clock::now();
            eng.run_gpu_burst(1, bench_n, burst);
            auto t1 = std::chrono::high_resolution_clock::now();
            double dt = std::chrono::duration<double>(t1 - t0).count();
            printf("GeoField Native Metal (%s, burst=%d, %d tokens):\n", eng.cfg.arch.c_str(), burst, bench_n);
            printf("  Latency:    %.3f ms/token\n", (dt / bench_n) * 1000.0);
            printf("  Throughput: %.1f tokens/sec\n", bench_n / dt);
        }
    }
    return 0;
}
