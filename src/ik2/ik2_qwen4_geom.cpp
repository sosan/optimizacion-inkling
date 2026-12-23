// src/ik2/ik2_qwen4_geom.cu - reading the qwen4exp geometry from the model's metadata.
#include "ik2_qwen4_geom.cuh"

#include "strata/kernels/ngram.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace ik2::qwen4 {

namespace {
/// An integer key: present and positive, or absent and not required.
bool read_int(const MetaSource& src, const char* key, int64_t& out, bool required, std::string& err) {
    const strata::MetaValue* v = src.get(key);
    if (!v) {
        if (required) err = std::string("missing ") + key;
        return !required;
    }
    if (!v->is_num() || v->type == strata::MetaType::F32 || v->type == strata::MetaType::F64 ||
        v->type == strata::MetaType::BOOL) {
        err = std::string(key) + " is not an integer";
        return false;
    }
    if ((int64_t) v->u <= 0) {
        err = std::string(key) + " = " + std::to_string((int64_t) v->u) + ", it must be positive";
        return false;
    }
    out = (int64_t) v->u;
    return true;
}

/// An array of unsigned integers: `out` gets its first `n` elements.  Absent and not required keeps `out`.
bool read_u64_array(const MetaSource& src, const char* key, uint64_t* out, int n, bool required,
                    std::string& err) {
    const strata::MetaValue* v = src.get(key);
    if (!v) {
        if (required) err = std::string("missing ") + key;
        return !required;
    }
    if (v->type != strata::MetaType::ARRAY) {
        err = std::string(key) + " is not an array";
        return false;
    }
    if ((int) v->items.size() < n) {
        err = std::string(key) + " has " + std::to_string(v->items.size()) + " elements, " +
              std::to_string(n) + " are needed";
        return false;
    }
    for (int i = 0; i < n; ++i) out[i] = v->items[i].u;
    return true;
}
}  // namespace

bool read_geometry(const MetaSource& src, Geometry& g, std::string& err) {
    g = Geometry();   // the family's defaults; every key below overrides what it can
    const std::string p = "qwen4exp.";

    // ---- the required keys: the ones that identify the family.
    if (!read_int(src, (p + "block_count").c_str(), g.n_layers, true, err)) return false;
    if (!read_int(src, (p + "embedding_length").c_str(), g.n_embd, true, err)) return false;
    if (!read_int(src, (p + "expert_count").c_str(), g.n_expert, true, err)) return false;
    if (!read_int(src, (p + "expert_used_count").c_str(), g.n_expert_used, true, err)) return false;
    if (!read_int(src, (p + "attention.head_count").c_str(), g.n_head, true, err)) return false;
    if (!read_int(src, (p + "attention.head_count_kv").c_str(), g.n_head_kv, true, err)) return false;

    // ---- the optional ones.
    struct Key {
        const char* key;
        int64_t* out;
    };
    const Key keys[] = {
        {"full_attention_interval", &g.qsa_interval},
        {"ssm.state_size", &g.ssm_state_size},
        {"ssm.group_count", &g.ssm_k_heads},
        {"ssm.time_step_rank", &g.ssm_v_heads},
        {"ssm.conv_kernel", &g.ssm_d_conv},
        {"attention.key_length", &g.head_dim},
        {"rope.dimension_count", &g.n_rot},
        {"attention.indexer.head_count", &g.idx_q_heads},
        {"attention.indexer.key_length", &g.idx_key_dim},
        {"attention.indexer.top_k", &g.idx_top_k},
        {"hyper_connection.count", &g.hc},
        {"hyper_connection.low_rank", &g.hc_lr},
        {"expert_feed_forward_length", &g.n_ff},
        {"expert_shared_feed_forward_length", &g.n_ff_shexp},
        // the PLE's own geometry: absent keys keep the artifact's defaults.
        {"embedding_length_per_layer_input", &g.ple_head_dim},
        {"ple.ngram_size", &g.ple_ngram_size},
        {"ple.heads_per_ngram", &g.ple_heads_per_ngram},
        {"ple.conv_kernel", &g.ple_conv_kernel},
    };
    for (const Key& k : keys)
        if (!read_int(src, (p + k.key).c_str(), *k.out, false, err)) return false;

    // ---- the PLE's hash constants: the XOR multipliers, where each head's rows live, and which layer
    // carries the block.  Absent keys keep the defaults (the block then contributes nothing).
    // The hash's own window sizes these arrays, and the kernels are compiled for exactly that window:
    // reading a fixed 4 multipliers refused the GSQ-RCO files, whose ple.ngram_size is 3 (the engine's
    // ngram.hpp documents the same three constants).  A file whose window is not the compiled one would
    // hash with the wrong number of terms, so it is refused here rather than mis-run.
    if (g.ple_ngram_size > 4 || g.ple_n_heads() > 16) {
        err = p + "the PLE window does not fit the hash buffers: ple.ngram_size = " +
              std::to_string(g.ple_ngram_size) + ", ple.heads_per_ngram = " +
              std::to_string(g.ple_heads_per_ngram) + " -> " + std::to_string(g.ple_n_heads()) + " heads";
        return false;
    }
    if (g.ple_ngram_size != strata::kernels::NGRAM_SIZE || g.ple_n_heads() != strata::kernels::PLE_N_HEADS) {
        err = p + "the PLE window is not the one the kernels are compiled for: ple.ngram_size = " +
              std::to_string(g.ple_ngram_size) + " (kernels: " +
              std::to_string(strata::kernels::NGRAM_SIZE) + "), heads = " + std::to_string(g.ple_n_heads()) +
              " (kernels: " + std::to_string(strata::kernels::PLE_N_HEADS) + ")";
        return false;
    }
    if (!read_u64_array(src, (p + "ple.layer_multipliers").c_str(), g.ple_mult,
                        (int) g.ple_ngram_size, false, err)) return false;
    if (!read_u64_array(src, (p + "ple.head_offsets").c_str(), g.ple_head_offset, (int) g.ple_n_heads(),
                        false, err)) return false;
    if (!read_u64_array(src, (p + "ple.head_vocab_sizes").c_str(), g.ple_head_vocab,
                        (int) g.ple_n_heads(), false, err)) return false;
    // A head with no vocab cannot hash: the hash takes `mixed % vocab`, and a zero divisor takes the
    // process down with SIGFPE.  The count is checked by the reader above; the VALUES are checked here, so
    // the file is refused with a message instead of crashing on the first token.  The end of the last head
    // must also fit the row index the hash produces (a uint32), and stay inside the table.
    //
    // ONLY WHEN THE PLE IS ON: `ple.layer_multipliers[0] == 0` is a file with no hash at all (the block is
    // skipped, see `has_ple`), so its absent offsets/vocabs are not an error - the keys read as zeros and
    // the loop below would refuse a perfectly valid file.
    if (g.ple_mult[0] != 0) {
        for (int h = 0; h < g.ple_n_heads(); ++h) {
            if (g.ple_head_vocab[h] == 0) {
                err = p + "the PLE: ple.head_vocab_sizes[" + std::to_string(h) + "] is 0";
                return false;
            }
            if (g.ple_head_offset[h] > UINT32_MAX - g.ple_head_vocab[h]) {
                err = p + "the PLE: head " + std::to_string(h) + " ends past the row index range (offset " +
                      std::to_string(g.ple_head_offset[h]) + " + vocab " + std::to_string(g.ple_head_vocab[h]) + ")";
                return false;
            }
        }
    }
    {
        const strata::MetaValue* v = src.get((p + "ple.layers").c_str());
        if (v && v->type == strata::MetaType::ARRAY && !v->items.empty())
            g.ple_layer = (int64_t) v->items[0].u;
    }
    if (!read_int(src, (p + "ple.eos_token_id").c_str(), g.ple_eos_token_id, false, err)) return false;
    // Optional: a file without it means a token-less slot cuts at the EOS, which is the artifact's own
    // behaviour, so a missing key is not an error.
    if (!read_int(src, (p + "ple.image_token_id").c_str(), g.ple_image_token_id, false, err)) return false;

    // ---- the MTP tail: a block in the file, not a trunk layer.
    {
        const strata::MetaValue* v = src.get((p + "nextn_predict_layers").c_str());
        if (v) {
            if (!v->is_num() || v->type == strata::MetaType::F32 || v->type == strata::MetaType::F64 ||
                v->type == strata::MetaType::BOOL) {
                err = p + "nextn_predict_layers is not an integer";
                return false;
            }
            g.n_mtp_layers = (int64_t) v->u;
            if (g.n_mtp_layers >= g.n_layers) {
                err = p + "nextn_predict_layers = " + std::to_string(g.n_mtp_layers) +
                      " leaves no trunk in block_count = " + std::to_string(g.n_layers);
                return false;
            }
            g.n_layers -= g.n_mtp_layers;
        }
    }

    // ---- the shapes the kernels assume, checked rather than trusted.
    if (g.n_head % g.n_head_kv) {
        err = p + "attention.head_count = " + std::to_string(g.n_head) + " is not a multiple of head_count_kv = " +
              std::to_string(g.n_head_kv);
        return false;
    }
    {
        // `ssm.inner_size` is the value width; the GDN state is square, so it must equal state_size*v_heads.
        int64_t inner = 0;
        if (!read_int(src, (p + "ssm.inner_size").c_str(), inner, false, err)) return false;
        if (inner && inner != g.ssm_state_size * g.ssm_v_heads) {
            err = p + "ssm.inner_size = " + std::to_string(inner) + ", but ssm.state_size x ssm.time_step_rank = " +
                  std::to_string(g.ssm_state_size * g.ssm_v_heads) + ": the GDN kernels take square heads";
            return false;
        }
    }
    {
        // the attention kernels use ONE head width for keys and values.
        int64_t value_length = 0;
        if (!read_int(src, (p + "attention.value_length").c_str(), value_length, false, err)) return false;
        if (value_length && value_length != g.head_dim) {
            err = p + "attention.value_length = " + std::to_string(value_length) +
                  " and attention.key_length = " + std::to_string(g.head_dim) +
                  ": the attention kernels use one head width for both";
            return false;
        }
    }
    if (g.n_ff_shexp != g.n_ff) {
        err = p + "expert_shared_feed_forward_length = " + std::to_string(g.n_ff_shexp) +
              " and expert_feed_forward_length = " + std::to_string(g.n_ff) +
              ": the shared expert is read with the routed experts' width";
        return false;
    }
    g.ssm_value_dim = g.ssm_state_size * g.ssm_v_heads;
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_value_dim;
    if (g.n_expert_used > g.n_expert || g.n_expert_used > 64) {
        err = p + "expert_used_count = " + std::to_string(g.n_expert_used) + ", the router takes 1..64 of " +
              std::to_string(g.n_expert) + " experts";
        return false;
    }
    if (g.n_rot > g.head_dim || g.n_rot > g.idx_key_dim || g.n_rot % 2) {
        err = p + "rope.dimension_count = " + std::to_string(g.n_rot) +
              " is not an even slice of the head widths";
        return false;
    }
    if (g.ple_head_dim <= 0 || g.ple_head_dim % 32 || g.ple_ngram_size < 2 || g.ple_heads_per_ngram <= 0 ||
        g.ple_conv_kernel < 1) {
        err = p + "the PLE geometry is not usable: embedding_length_per_layer_input = " +
              std::to_string(g.ple_head_dim) + ", ple.ngram_size = " + std::to_string(g.ple_ngram_size) +
              ", ple.heads_per_ngram = " + std::to_string(g.ple_heads_per_ngram) + ", ple.conv_kernel = " +
              std::to_string(g.ple_conv_kernel);
        return false;
    }
    if (const strata::MetaValue* v = src.get((p + "attention.layer_norm_rms_epsilon").c_str())) {
        if (!v->is_num() || !(v->num() > 0)) {
            err = p + "attention.layer_norm_rms_epsilon must be a positive number";
            return false;
        }
        g.rms_eps = v->num();
    }
    if (const strata::MetaValue* v = src.get("tokenizer.ggml.tokens")) {
        if (v->type != strata::MetaType::ARRAY || v->count == 0) {
            err = "tokenizer.ggml.tokens is not a list of tokens";
            return false;
        }
        g.n_vocab = (int64_t) v->count;
    }

    // ---- the layer split, twice over: the interval, and a ratio per layer that is non-zero exactly on the
    // full-attention layers.  The two must agree - a file whose splits disagree is refused rather than half-read.
    if (const strata::MetaValue* v = src.get((p + "attention.compress_ratios").c_str())) {
        const uint64_t listed = (uint64_t) g.n_layers + (uint64_t) g.n_mtp_layers;
        if (v->type != strata::MetaType::ARRAY || v->items.size() != v->count ||
            (v->count != (uint64_t) g.n_layers && v->count != listed)) {
            err = p + "attention.compress_ratios must list one entry for each of the " + std::to_string(g.n_layers) +
                  " layers (or the " + std::to_string(listed) + " blocks with an in-file MTP tail)";
            return false;
        }
        // an all-zero list is a converter's placeholder, not a layer split.
        bool given = false;
        for (int64_t l = 0; l < g.n_layers && !given; ++l) given = v->items[(size_t) l].u != 0;
        if (given) {
            int64_t block = 0;
            for (int64_t l = 0; l < g.n_layers; ++l) {
                const int64_t r = (int64_t) v->items[(size_t) l].u;
                if ((r != 0) != g.is_qsa(l) || r < 0 || (block && r && r != block)) {
                    err = p + "attention.compress_ratios[" + std::to_string(l) + "] = " + std::to_string(r) +
                          ", but full_attention_interval = " + std::to_string(g.qsa_interval) + " makes layer " +
                          std::to_string(l) + (g.is_qsa(l) ? " full attention" : " linear attention");
                    return false;
                }
                if (r) block = r;
            }
            if (block) g.idx_block = block;
        }
    }
    return true;
}

std::string describe(const Geometry& g) {
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "%lld layers (+%lld MTP), width %lld, %lld heads / %lld kv x %lld, ssm %lld/%lld/%lld conv %lld, "
                  "qsa every %lld, indexer %lld x %lld block %lld top %lld, hc %lld x %lld, %lld experts (%lld used), ff %lld",
                  (long long) g.n_layers, (long long) g.n_mtp_layers, (long long) g.n_embd, (long long) g.n_head,
                  (long long) g.n_head_kv, (long long) g.head_dim, (long long) g.ssm_state_size,
                  (long long) g.ssm_k_heads, (long long) g.ssm_v_heads, (long long) g.ssm_d_conv,
                  (long long) g.qsa_interval, (long long) g.idx_q_heads, (long long) g.idx_key_dim,
                  (long long) g.idx_block, (long long) g.idx_top_k, (long long) g.hc, (long long) g.hc_lr,
                  (long long) g.n_expert, (long long) g.n_expert_used, (long long) g.n_ff);
    return buf;
}

}  // namespace ik2::qwen4
