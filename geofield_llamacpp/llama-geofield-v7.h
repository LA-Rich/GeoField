#pragma once

#include "llama.h"
#include "llama-kv-cells.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct ggml_tensor;
struct llama_batch_ext;
class  llama_context;
class  llama_model;

//
// GeoField v7 Confidence-Gated Two-Tier O(1) GPU KV Cache
//
// Keeps active GPU KV strictly bounded at `tier1_size` slots (e.g. 1024-1536 slots = ~11-17 MB
// flat VRAM across all 10 full-attention layers of Qwen4-35B-A3B even at 1,000,000-token context!).
// Overflow 32-token blocks archive seamlessly to host RAM (Tier-2) with an IDF^3 lexical block index,
// and boundary-safe 3-block spans page back into reserved GPU anchor slots in <2 ms on query turns.
//

struct llama_geofield_v7_layer_ref {
    uint32_t      il;
    ggml_tensor * k;
    ggml_tensor * v;
};

struct llama_geofield_v7_block {
    static constexpr uint32_t BLOCK_SIZE = 32;

    uint32_t          n_tokens = 0;
    llama_pos         pos_min  = 0;
    llama_pos         pos_max  = 0;
    llama_pos         pos[BLOCK_SIZE];
    llama_kv_cell_ext ext[BLOCK_SIZE];

    // Raw quantized/fp16 bytes copied straight from GPU k/v tensors for each KV layer:
    // k_bytes[ikv].size() == n_tokens * k->nb[1]
    // v_bytes[ikv].size() == n_tokens * v->nb[1]
    std::vector<std::vector<uint8_t>> k_bytes;
    std::vector<std::vector<uint8_t>> v_bytes;

    // Lowercased >=3-char non-stopword lexical terms in this block (for lockstep IDF^3 scoring)
    std::unordered_set<std::string> terms;
};

class llama_geofield_v7_cache {
public:
    explicit llama_geofield_v7_cache(
            const llama_model & model,
            uint32_t tier1_size,
            uint32_t n_ubatch);

    ~llama_geofield_v7_cache() = default;

    uint32_t get_tier1_size()   const { return tier1_size;   }
    uint32_t get_sink_size()    const { return sink_size;    }
    uint32_t get_anchor_size()  const { return anchor_size;  }
    uint32_t get_window_size()  const { return window_size;  }

    // Lifecycle hooks invoked by llama_kv_cache
    void clear();
    bool seq_rm  (llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_kv_cells & cells);
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst);
    void seq_keep(llama_seq_id seq_id);

    // Main entry point called from llama_context::decode() right before memory->init_batch()
    void before_batch(
            llama_context * lctx,
            const llama_batch_ext & batch,
            const std::vector<llama_geofield_v7_layer_ref> & layers,
            std::vector<llama_kv_cells> & v_cells,
            std::vector<uint32_t> & v_heads,
            const std::vector<uint32_t> & seq_to_stream,
            bool v_trans);

    // Stats for logging / diagnostics
    size_t total_archived_blocks() const;
    size_t total_archived_bytes()  const;

private:
    struct seq_state {
        std::vector<llama_geofield_v7_block> blocks;
        std::unordered_map<std::string, uint32_t> df;

        // GPU cell indices currently holding paged Tier-2 anchor blocks for this sequence
        std::vector<uint32_t> paged_cells;
        std::unordered_set<uint32_t> paged_cell_set;
        std::vector<uint32_t> last_paged_block_ids;

        bool paged_for_turn = false;
        llama_pos max_archived_pos = -1;
    };

    const llama_model & model;

    uint32_t tier1_size    = 1536;
    uint32_t sink_size     = 16;
    uint32_t anchor_blocks = 12;
    uint32_t anchor_size   = 384;
    uint32_t window_size   = 624;

    std::unordered_map<llama_seq_id, seq_state> seqs;

    static void extract_terms(const std::string & text, std::unordered_set<std::string> & out);
    std::string decode_tokens(const std::vector<llama_token> & toks) const;

    std::vector<float> score_blocks_idf3(const seq_state & st, const std::string & query_text) const;

    void evict_blocks(
            llama_context * lctx,
            llama_seq_id seq_id,
            uint32_t stream_id,
            uint32_t incoming_n_tokens,
            const std::vector<llama_geofield_v7_layer_ref> & layers,
            llama_kv_cells & cells,
            uint32_t & head,
            bool & synced);

    void page_anchors(
            llama_context * lctx,
            llama_seq_id seq_id,
            uint32_t stream_id,
            const std::vector<llama_token> & incoming_toks,
            const std::vector<llama_geofield_v7_layer_ref> & layers,
            llama_kv_cells & cells,
            uint32_t & head,
            bool & synced);
};
