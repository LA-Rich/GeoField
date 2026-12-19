#include "llama-geofield-v7.h"

#include "llama-batch.h"
#include "llama-context.h"
#include "llama-impl.h"
#include "llama-model.h"
#include "llama-vocab.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>

namespace {

const std::unordered_set<std::string> & geofield_stopwords() {
    static const std::unordered_set<std::string> sw = {
        "the", "and", "for", "that", "with", "from", "this", "what", "when", "where",
        "which", "who", "whom", "whose", "why", "how", "are", "was", "were", "been",
        "being", "have", "has", "had", "does", "did", "will", "would", "could", "should",
        "can", "may", "might", "must", "shall", "not", "but", "into", "onto", "over",
        "under", "between", "about", "after", "before", "only", "reply", "answer",
        "question", "exact", "please", "tell", "give", "find", "return", "just", "its",
        "their", "there", "these", "those", "them", "they", "you", "your", "our", "all",
        "user", "assistant", "system", "think", "im_start", "im_end",
    };
    return sw;
}

void read_cells_from_tensor(
        const ggml_tensor * t,
        uint32_t stream_id,
        const std::vector<uint32_t> & cell_idxs,
        std::vector<uint8_t> & dst) {
    if (!t || cell_idxs.empty()) {
        dst.clear();
        return;
    }
    const size_t row_bytes  = t->nb[1];
    const size_t stream_off = (size_t) stream_id * t->nb[2];
    dst.resize(cell_idxs.size() * row_bytes);

    size_t i = 0;
    while (i < cell_idxs.size()) {
        size_t j = i + 1;
        while (j < cell_idxs.size() && cell_idxs[j] == cell_idxs[j - 1] + 1) {
            ++j;
        }
        const size_t run_len = j - i;
        const size_t src_off = stream_off + (size_t) cell_idxs[i] * row_bytes;
        ggml_backend_tensor_get(t, dst.data() + i * row_bytes, src_off, run_len * row_bytes);
        i = j;
    }
}

void write_cells_to_tensor(
        ggml_tensor * t,
        uint32_t stream_id,
        const std::vector<uint32_t> & cell_idxs,
        const std::vector<uint8_t> & src) {
    if (!t || cell_idxs.empty() || src.empty()) {
        return;
    }
    const size_t row_bytes  = t->nb[1];
    const size_t stream_off = (size_t) stream_id * t->nb[2];

    size_t i = 0;
    while (i < cell_idxs.size()) {
        size_t j = i + 1;
        while (j < cell_idxs.size() && cell_idxs[j] == cell_idxs[j - 1] + 1) {
            ++j;
        }
        const size_t run_len = j - i;
        const size_t dst_off = stream_off + (size_t) cell_idxs[i] * row_bytes;
        ggml_backend_tensor_set(t, src.data() + i * row_bytes, dst_off, run_len * row_bytes);
        i = j;
    }
}

} // namespace

llama_geofield_v7_cache::llama_geofield_v7_cache(
        const llama_model & model,
        uint32_t tier1_size_in,
        uint32_t n_ubatch) : model(model) {
    tier1_size = std::max<uint32_t>(tier1_size_in, 1024);
    sink_size  = 16;

    const uint32_t headroom = std::max<uint32_t>(n_ubatch, 256);
    const uint32_t usable   = (tier1_size > sink_size + headroom + 192)
                                ? (tier1_size - sink_size - headroom)
                                : 320;

    const uint32_t raw_anchor_blks = std::max<uint32_t>(6, (usable * 4 / 10) / llama_geofield_v7_block::BLOCK_SIZE);
    anchor_blocks = std::max<uint32_t>(6, (raw_anchor_blks / 3) * 3);
    anchor_size   = anchor_blocks * llama_geofield_v7_block::BLOCK_SIZE;
    window_size   = (tier1_size > sink_size + anchor_size + headroom)
                        ? (tier1_size - sink_size - anchor_size - headroom)
                        : 256;

    LLAMA_LOG_INFO("%s: GeoField v7 Two-Tier O(1) KV Cache enabled: tier1=%u slots (sink=%u, anchors=%u [%u blocks], window=%u, headroom=%u)\n",
            __func__, tier1_size, sink_size, anchor_size, anchor_blocks, window_size, headroom);
}

void llama_geofield_v7_cache::extract_terms(const std::string & text, std::unordered_set<std::string> & out) {
    const auto & sw = geofield_stopwords();
    std::string cur;
    cur.reserve(32);

    auto flush = [&]() {
        if (cur.size() >= 3 && sw.find(cur) == sw.end()) {
            out.insert(cur);
        }
        cur.clear();
    };

    for (unsigned char ch : text) {
        if (std::isalnum(ch)) {
            cur.push_back((char) std::tolower(ch));
        } else {
            flush();
        }
    }
    flush();
}

std::string llama_geofield_v7_cache::decode_tokens(const std::vector<llama_token> & toks) const {
    std::string out;
    out.reserve(toks.size() * 5);
    const auto & vocab = model.vocab;
    const int32_t n_vocab = (int32_t) vocab.n_tokens();

    for (llama_token tok : toks) {
        if (tok < 0 || tok >= n_vocab) {
            continue;
        }
        char buf[128];
        const int32_t n = vocab.token_to_piece(tok, buf, (int32_t) sizeof(buf), 0, false);
        if (n > 0) {
            out.append(buf, (size_t) std::min<int32_t>(n, (int32_t) sizeof(buf)));
        }
    }
    return out;
}

std::vector<float> llama_geofield_v7_cache::score_blocks_idf3(
        const seq_state & st,
        const std::string & query_text) const {
    const size_t n_blocks = st.blocks.size();
    std::vector<float> scores(n_blocks, 0.0f);
    if (n_blocks == 0) {
        return scores;
    }

    std::unordered_set<std::string> q_terms;
    extract_terms(query_text, q_terms);
    if (q_terms.empty()) {
        return scores;
    }

    std::vector<std::pair<std::string, float>> q_weights;
    q_weights.reserve(q_terms.size());
    for (const auto & w : q_terms) {
        auto it = st.df.find(w);
        if (it != st.df.end() && it->second > 0) {
            const float idf = std::log(((float) n_blocks + 1.0f) / ((float) it->second + 0.5f));
            const float wt  = idf * idf * idf;
            if (wt > 0.0f) {
                q_weights.emplace_back(w, wt);
            }
        }
    }
    if (q_weights.empty()) {
        return scores;
    }

    for (size_t bi = 0; bi < n_blocks; ++bi) {
        const auto & b_cur = st.blocks[bi].terms;
        const auto * b_nxt = (bi + 1 < n_blocks) ? &st.blocks[bi + 1].terms : nullptr;

        float s_cur  = 0.0f;
        float s_pair = 0.0f;
        for (const auto & [w, wt] : q_weights) {
            const bool in_cur = (b_cur.find(w) != b_cur.end());
            if (in_cur) {
                s_cur  += wt;
                s_pair += wt;
            } else if (b_nxt && b_nxt->find(w) != b_nxt->end()) {
                s_pair += wt;
            }
        }
        scores[bi] = 0.5f * s_cur + 0.5f * s_pair;
    }

    return scores;
}

void llama_geofield_v7_cache::clear() {
    seqs.clear();
}

bool llama_geofield_v7_cache::seq_rm(
        llama_seq_id seq_id,
        llama_pos p0,
        llama_pos p1,
        llama_kv_cells & cells) {
    if (seq_id < 0) {
        if (p0 <= 0 && p1 == std::numeric_limits<llama_pos>::max()) {
            seqs.clear();
            return true;
        }
        for (auto it = seqs.begin(); it != seqs.end(); ) {
            if (it->second.max_archived_pos >= p0) {
                it = seqs.erase(it);
            } else {
                ++it;
            }
        }
        return true;
    }

    auto it = seqs.find(seq_id);
    if (it == seqs.end()) {
        return true;
    }
    auto & st = it->second;

    if (p0 <= 0 && p1 == std::numeric_limits<llama_pos>::max()) {
        seqs.erase(it);
        return true;
    }

    // Tail truncation beyond archived blocks (e.g. MTP speculative draft rejection):
    // Keep Tier-2 archive intact and prune only dead paged cell references.
    if (p0 > st.max_archived_pos) {
        std::vector<uint32_t> kept;
        kept.reserve(st.paged_cells.size());
        for (uint32_t c : st.paged_cells) {
            if (!cells.is_empty(c) && cells.seq_has(c, seq_id)) {
                kept.push_back(c);
            } else {
                st.paged_cell_set.erase(c);
            }
        }
        st.paged_cells.swap(kept);
        return true;
    }

    // Rewind into archived Tier-2 range (e.g. llama-server slot prefix reset at p0=13):
    // Cleanly trim affected Tier-2 blocks & paged anchors and return true so slot reuse succeeds!
    for (uint32_t c : st.paged_cells) {
        if (!cells.is_empty(c) && cells.seq_has(c, seq_id)) {
            cells.seq_rm(c, seq_id);
        }
    }
    st.paged_cells.clear();
    st.paged_cell_set.clear();
    st.last_paged_block_ids.clear();
    st.paged_for_turn = false;

    std::vector<llama_geofield_v7_block> kept_blocks;
    kept_blocks.reserve(st.blocks.size());
    st.df.clear();
    st.max_archived_pos = -1;

    for (auto & blk : st.blocks) {
        if (blk.pos_max < p0) {
            st.max_archived_pos = std::max(st.max_archived_pos, blk.pos_max);
            for (const auto & w : blk.terms) {
                st.df[w] += 1;
            }
            kept_blocks.push_back(std::move(blk));
        }
    }
    st.blocks.swap(kept_blocks);
    if (st.blocks.empty()) {
        seqs.erase(it);
    }
    return true;
}

void llama_geofield_v7_cache::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst) {
    auto it = seqs.find(seq_id_src);
    if (it == seqs.end()) {
        seqs.erase(seq_id_dst);
        return;
    }
    seq_state copy = it->second;
    copy.paged_cells.clear();
    copy.paged_cell_set.clear();
    copy.last_paged_block_ids.clear();
    copy.paged_for_turn = false;
    seqs[seq_id_dst] = std::move(copy);
}

void llama_geofield_v7_cache::seq_keep(llama_seq_id seq_id) {
    for (auto it = seqs.begin(); it != seqs.end(); ) {
        if (it->first != seq_id) {
            it = seqs.erase(it);
        } else {
            ++it;
        }
    }
}

void llama_geofield_v7_cache::evict_blocks(
        llama_context * lctx,
        llama_seq_id seq_id,
        uint32_t stream_id,
        uint32_t incoming_n_tokens,
        const std::vector<llama_geofield_v7_layer_ref> & layers,
        llama_kv_cells & cells,
        uint32_t & head,
        bool & synced) {
    auto & st = seqs[seq_id];

    std::vector<std::pair<llama_pos, uint32_t>> window_cells;
    window_cells.reserve(cells.get_used());

    const uint32_t n_cells = cells.size();
    for (uint32_t c = 0; c < n_cells; ++c) {
        if (cells.is_empty(c) || !cells.seq_has(c, seq_id)) {
            continue;
        }
        if (st.paged_cell_set.find(c) != st.paged_cell_set.end()) {
            continue;
        }
        const llama_pos p = cells.pos_get(c);
        if (p < (llama_pos) sink_size) {
            continue;
        }
        window_cells.emplace_back(p, c);
    }

    const uint32_t max_window_before =
            (tier1_size > sink_size + anchor_size + incoming_n_tokens)
                ? (tier1_size - sink_size - anchor_size - incoming_n_tokens)
                : 0;

    if (window_cells.size() <= max_window_before) {
        return;
    }

    std::sort(window_cells.begin(), window_cells.end(),
            [](const auto & a, const auto & b) { return a.first < b.first; });

    const uint32_t bs = llama_geofield_v7_block::BLOCK_SIZE;
    size_t cursor = 0;
    uint32_t n_evicted_blocks = 0;

    while ((window_cells.size() - cursor) > max_window_before &&
           (window_cells.size() - cursor) >= bs) {
        if (!synced) {
            lctx->synchronize();
            synced = true;
        }

        llama_geofield_v7_block blk;
        blk.n_tokens = bs;
        blk.pos_min  = window_cells[cursor].first;
        blk.pos_max  = window_cells[cursor + bs - 1].first;

        std::vector<uint32_t> idxs(bs);
        std::vector<llama_token> toks(bs);
        for (uint32_t j = 0; j < bs; ++j) {
            const uint32_t c = window_cells[cursor + j].second;
            idxs[j]    = c;
            blk.pos[j] = cells.pos_get(c);
            blk.ext[j] = cells.ext_get(c);
            toks[j]    = blk.ext[j].tok;
        }

        blk.k_bytes.resize(layers.size());
        blk.v_bytes.resize(layers.size());
        for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
            read_cells_from_tensor(layers[ikv].k, stream_id, idxs, blk.k_bytes[ikv]);
            read_cells_from_tensor(layers[ikv].v, stream_id, idxs, blk.v_bytes[ikv]);
        }

        const std::string text = decode_tokens(toks);
        extract_terms(text, blk.terms);
        for (const auto & w : blk.terms) {
            st.df[w] += 1;
        }

        st.max_archived_pos = std::max(st.max_archived_pos, blk.pos_max);
        st.blocks.push_back(std::move(blk));

        for (uint32_t c : idxs) {
            cells.seq_rm(c, seq_id);
            if (c < head) {
                head = c;
            }
        }

        cursor += bs;
        ++n_evicted_blocks;
    }

    if (n_evicted_blocks > 0) {
        LLAMA_LOG_DEBUG("%s: seq %d archived %u blocks (total Tier-2: %zu blocks, %.2f MB host RAM, max_pos=%d)\n",
                __func__, seq_id, n_evicted_blocks, st.blocks.size(),
                (double) total_archived_bytes() / (1024.0 * 1024.0), st.max_archived_pos);
    }
}

void llama_geofield_v7_cache::page_anchors(
        llama_context * lctx,
        llama_seq_id seq_id,
        uint32_t stream_id,
        const std::vector<llama_token> & incoming_toks,
        const std::vector<llama_geofield_v7_layer_ref> & layers,
        llama_kv_cells & cells,
        uint32_t & head,
        bool & synced) {
    auto it = seqs.find(seq_id);
    if (it == seqs.end() || it->second.blocks.empty()) {
        return;
    }
    auto & st = it->second;

    const int64_t t0_us = ggml_time_us();

    // Focus query tokens strictly on the CURRENT user question (avoiding bleed from prior turns!).
    // If incoming_toks already holds the current question (>= 12 tokens), use ONLY the tail of incoming_toks!
    // Otherwise (e.g., final 1-token checkpoint trigger), take the last ~48 tokens of recent window + incoming_toks.
    std::vector<llama_token> q_toks;
    if (incoming_toks.size() >= 12) {
        const size_t take = std::min<size_t>(incoming_toks.size(), 96);
        q_toks.assign(incoming_toks.end() - take, incoming_toks.end());
    } else {
        std::vector<std::pair<llama_pos, llama_token>> recent;
        const uint32_t n_cells = cells.size();
        for (uint32_t c = 0; c < n_cells; ++c) {
            if (cells.is_empty(c) || !cells.seq_has(c, seq_id)) {
                continue;
            }
            if (st.paged_cell_set.find(c) != st.paged_cell_set.end()) {
                continue;
            }
            const llama_pos p = cells.pos_get(c);
            if (p < (llama_pos) sink_size) {
                continue;
            }
            recent.emplace_back(p, cells.ext_get(c).tok);
        }
        std::sort(recent.begin(), recent.end(),
                [](const auto & a, const auto & b) { return a.first < b.first; });

        const size_t n_recent_keep = std::min<size_t>(recent.size(), 48);
        q_toks.reserve(n_recent_keep + incoming_toks.size());
        for (size_t i = recent.size() - n_recent_keep; i < recent.size(); ++i) {
            q_toks.push_back(recent[i].second);
        }
        for (llama_token t : incoming_toks) {
            q_toks.push_back(t);
        }
    }

    std::string query_text = decode_tokens(q_toks);

    // Strip any trailing document prose before the final paragraph/question break ("\n\n")
    // so the lexical scorer focuses strictly on the user's question, not preceding document text.
    {
        // First strip trailing chat assistant header/newlines so rfind("\n\n") finds the question break
        size_t end_pos = query_text.size();
        const size_t asst_pos = query_text.rfind("assistant");
        if (asst_pos != std::string::npos && end_pos - asst_pos <= 32) {
            end_pos = asst_pos;
        }
        while (end_pos > 0 && std::isspace((unsigned char) query_text[end_pos - 1])) {
            --end_pos;
        }
        const std::string trimmed = query_text.substr(0, end_pos);
        const size_t break_pos = trimmed.rfind("\n\n");
        if (break_pos != std::string::npos && trimmed.size() - (break_pos + 2) >= 16) {
            query_text = trimmed.substr(break_pos + 2);
        } else {
            query_text = trimmed;
        }
    }

    const std::vector<float> scores = score_blocks_idf3(st, query_text);

    const uint32_t n_blocks = (uint32_t) st.blocks.size();
    std::vector<uint32_t> order(n_blocks);
    for (uint32_t bi = 0; bi < n_blocks; ++bi) {
        order[bi] = bi;
    }
    std::stable_sort(order.begin(), order.end(),
            [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });

    // Confidence-gated boundary-safe 3-block span selection:
    // Always page Seed #1 [seed0-1, seed0, seed0+1]. Only add additional non-overlapping spans
    // if they score >= 0.70 * top_score (prevents stuffing distractor needles into GPU anchors!).
    std::vector<uint32_t> selected;
    std::unordered_set<uint32_t> sel_set;
    selected.reserve(anchor_blocks);

    const float top_score = order.empty() ? 0.0f : scores[order[0]];
    const float min_extra_score = top_score * 0.70f;

    for (uint32_t seed : order) {
        if (selected.size() >= anchor_blocks) {
            break;
        }
        if (scores[seed] <= 0.0f) {
            break;
        }
        if (!selected.empty() && scores[seed] < min_extra_score) {
            break;
        }
        if (sel_set.find(seed) != sel_set.end()) {
            continue;
        }

        const uint32_t lo = (seed > 0) ? (seed - 1) : 0;
        const uint32_t hi = std::min<uint32_t>(n_blocks - 1, seed + 1);
        for (uint32_t bi = lo; bi <= hi && selected.size() < anchor_blocks; ++bi) {
            if (sel_set.insert(bi).second) {
                selected.push_back(bi);
            }
        }
    }

    std::sort(selected.begin(), selected.end());
    st.paged_for_turn = true;

    if (selected.empty() || selected == st.last_paged_block_ids) {
        return;
    }

    if (!synced) {
        lctx->synchronize();
        synced = true;
    }

    for (uint32_t c : st.paged_cells) {
        if (!cells.is_empty(c) && cells.seq_has(c, seq_id)) {
            cells.seq_rm(c, seq_id);
            if (c < head) {
                head = c;
            }
        }
    }
    st.paged_cells.clear();
    st.paged_cell_set.clear();
    st.last_paged_block_ids.clear();

    uint32_t needed_cells = 0;
    for (uint32_t bi : selected) {
        needed_cells += st.blocks[bi].n_tokens;
    }

    std::vector<uint32_t> dst_cells;
    dst_cells.reserve(needed_cells);
    const uint32_t n_cells = cells.size();
    for (uint32_t c = 0; c < n_cells && dst_cells.size() < needed_cells; ++c) {
        if (cells.is_empty(c)) {
            dst_cells.push_back(c);
        }
    }

    if (dst_cells.size() < needed_cells) {
        LLAMA_LOG_WARN("%s: seq %d insufficient empty cells for anchors (%zu < %u)\n",
                __func__, seq_id, dst_cells.size(), needed_cells);
        return;
    }

    size_t offset = 0;
    for (uint32_t bi : selected) {
        const auto & blk = st.blocks[bi];
        std::vector<uint32_t> blk_cells(dst_cells.begin() + offset, dst_cells.begin() + offset + blk.n_tokens);

        for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
            write_cells_to_tensor(layers[ikv].k, stream_id, blk_cells, blk.k_bytes[ikv]);
            write_cells_to_tensor(layers[ikv].v, stream_id, blk_cells, blk.v_bytes[ikv]);
        }

        for (uint32_t j = 0; j < blk.n_tokens; ++j) {
            const uint32_t c = blk_cells[j];
            cells.pos_set(c, blk.pos[j]);
            cells.ext_set(c, blk.ext[j]);
            cells.seq_add(c, seq_id);
            st.paged_cells.push_back(c);
            st.paged_cell_set.insert(c);
        }

        offset += blk.n_tokens;
    }

    st.last_paged_block_ids = selected;
    const double elapsed_ms = (double) (ggml_time_us() - t0_us) / 1000.0;
    LLAMA_LOG_INFO("%s: GeoField v7 paged %zu blocks (%u tokens) from %u archived Tier-2 blocks (top_score=%.2f) in %.2f ms\n",
            __func__, selected.size(), needed_cells, n_blocks, top_score, elapsed_ms);
}

void llama_geofield_v7_cache::before_batch(
        llama_context * lctx,
        const llama_batch_ext & batch,
        const std::vector<llama_geofield_v7_layer_ref> & layers,
        std::vector<llama_kv_cells> & v_cells,
        std::vector<uint32_t> & v_heads,
        const std::vector<uint32_t> & seq_to_stream,
        bool v_trans) {
    if (v_trans || layers.empty() || batch.tokens.empty()) {
        return;
    }

    struct seq_batch_info {
        std::vector<llama_token> toks;
        bool has_output = false;
    };
    std::unordered_map<llama_seq_id, seq_batch_info> per_seq;

    for (const auto & t : batch.tokens) {
        if (t.seq_ids.empty()) {
            continue;
        }
        const llama_seq_id sid = *t.seq_ids.begin();
        auto & info = per_seq[sid];
        info.toks.push_back(t.id);
        if (t.output) {
            info.has_output = true;
        }
    }

    const uint32_t full_chunk = std::max<uint32_t>(256, tier1_size / 3);
    bool synced = false;
    for (const auto & [sid, info] : per_seq) {
        if (sid < 0 || (size_t) sid >= seq_to_stream.size()) {
            continue;
        }
        const uint32_t strm = seq_to_stream[sid];
        auto & cells = v_cells[strm];
        auto & head  = v_heads[strm];

        // 1. Archive oldest 32-token blocks if active window + incoming exceeds Tier-1 budget
        evict_blocks(lctx, sid, strm, (uint32_t) info.toks.size(), layers, cells, head, synced);

        // 2. Page relevant Tier-2 anchors BEFORE processing the question chunk!
        //    Trigger on:
        //      (a) Any trailing/follow-up prompt chunk (< full_chunk tokens and >= 8 tokens, e.g. right before
        //          llama-server's checkpoint split where the question text lives!)
        //      (b) First output-producing batch of a turn (!paged_for_turn)
        //    Skip during pure 1..7-token MTP draft/verify decoding once paged_for_turn is already true!
        auto it = seqs.find(sid);
        if (it != seqs.end() && !it->second.blocks.empty()) {
            const bool is_query_chunk = (info.toks.size() >= 8 && info.toks.size() < full_chunk);
            if (is_query_chunk || (info.has_output && !it->second.paged_for_turn)) {
                page_anchors(lctx, sid, strm, info.toks, layers, cells, head, synced);
            } else if (!info.has_output && info.toks.size() >= full_chunk) {
                // Full bulk prefill chunk: arm paging for when the question chunk arrives
                it->second.paged_for_turn = false;
            }
        }
    }
}

size_t llama_geofield_v7_cache::total_archived_blocks() const {
    size_t tot = 0;
    for (const auto & [_, st] : seqs) {
        tot += st.blocks.size();
    }
    return tot;
}

size_t llama_geofield_v7_cache::total_archived_bytes() const {
    size_t tot = 0;
    for (const auto & [_, st] : seqs) {
        for (const auto & blk : st.blocks) {
            for (const auto & kb : blk.k_bytes) tot += kb.size();
            for (const auto & vb : blk.v_bytes) tot += vb.size();
        }
    }
    return tot;
}
