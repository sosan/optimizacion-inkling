// src/ik2/ik2_qwen4_geom.cuh - the qwen4exp GEOMETRY: every shape the compute path depends on, read from the
// model's own metadata, and the layer split that says which layers are full attention.
//
// WHY THIS EXISTS SEPARATELY FROM `ik2_qwen4.cuh`'s Dims: `Dims` is a summary for the log line; this is the
// contract the kernels are called with.  A layer is either a GDN layer (linear attention) or a QSA layer (full
// attention with an indexer), and WHICH one is a property of the file, not of the engine: `full_attention_interval`
// says every Nth layer is full attention, and `attention.compress_ratios` says the same thing a second time, per
// layer.  The engine checks the two agree - a file whose two layer splits disagree is refused, because a layer
// built as GDN when the file wanted QSA runs the wrong kernels over the wrong weights and produces a plausible
// number.
//
// The GDN shapes are DERIVED, not read, and the derivation is the one the kernels use:
//   conv_channels = 2 * state_size * k_heads + value_dim      (q|k, then v)
//   value_dim     = state_size * v_heads
// `ssm.inner_size` is checked against `state_size * v_heads` instead of trusted: the GDN state is square, and a
// file whose inner_size disagrees is refused rather than half-honoured.
//
// NOTHING HERE IS HARDCODED FOR A MODEL.  The defaults are Flash-Next's, because that is the family the
// qwen4exp keys describe; every field is overridden by the file, and the required ones must be present.
#pragma once

#include <cstdint>
#include <string>

#include "strata/artifact/gguf_reader.hpp"

namespace ik2::qwen4 {

/// The metadata the geometry is read from.  A key lookup, so the reader can be tested without a file on disk
/// (and so a caller that already holds the metadata does not have to hand over a whole GgufFile).
struct MetaSource {
    virtual ~MetaSource() = default;
    /// The value of `key`, or null when the file does not carry it.
    virtual const strata::MetaValue* get(const char* key) const = 0;
};

/// A MetaSource over an open GGUF.
struct GgufMeta final : MetaSource {
    explicit GgufMeta(const strata::GgufFile& f) : f_(&f) {}
    const strata::MetaValue* get(const char* key) const override { return f_->get(key); }

private:
    const strata::GgufFile* f_;
};

/// Every shape the qwen4exp compute path depends on.
struct Geometry {
    // the trunk
    int64_t n_embd = 2560;          ///< qwen4exp.embedding_length
    int64_t n_layers = 48;          ///< qwen4exp.block_count, MINUS an in-file MTP tail
    int64_t n_mtp_layers = 0;       ///< qwen4exp.nextn_predict_layers (a block in the file, not a trunk layer)
    int64_t qsa_interval = 4;       ///< qwen4exp.full_attention_interval: every 4th layer is full attention
    int64_t n_vocab = 248320;
    double rms_eps = 1e-6;          ///< qwen4exp.attention.layer_norm_rms_epsilon

    // GDN (the linear-attention layers)
    int64_t ssm_state_size = 128;   ///< ssm.state_size: the key head width, and the value head width
    int64_t ssm_k_heads = 16;       ///< ssm.group_count
    int64_t ssm_v_heads = 48;       ///< ssm.time_step_rank
    int64_t ssm_d_conv = 4;         ///< ssm.conv_kernel
    int64_t ssm_conv_channels = 10240;  ///< DERIVED: 2*state_size*k_heads + value_dim
    int64_t ssm_value_dim = 6144;   ///< DERIVED: state_size*v_heads

    // QSA (the full-attention layers)
    int64_t n_head = 24;            ///< attention.head_count
    int64_t n_head_kv = 2;          ///< attention.head_count_kv
    int64_t head_dim = 256;         ///< attention.key_length (= attention.value_length)
    int64_t n_rot = 64;             ///< rope.dimension_count: the rotated slice of head_dim and of idx_key_dim
    int64_t idx_q_heads = 4;        ///< attention.indexer.head_count
    int64_t idx_key_dim = 128;      ///< attention.indexer.key_length
    int64_t idx_block = 4;          ///< the indexer's pooling block, in cells
    int64_t idx_top_k = 2048;       ///< attention.indexer.top_k: the cells of selection budget

    // the gated residual, on every layer
    int64_t hc = 4;                 ///< hyper_connection.count
    int64_t hc_lr = 320;            ///< hyper_connection.low_rank

    // the PLE: the artifact's n-gram block (layer 1).  The defaults are the ARTIFACT's; the GSQ-RCO files
    // declare a different width for the gathered rows (128, not 160) and a different model width (2048).
    int64_t ple_head_dim = 160;      ///< embedding_length_per_layer_input: one gathered row's width
    int64_t ple_ngram_size = 3;      ///< ple.ngram_size: the hash's window
    int64_t ple_heads_per_ngram = 8; ///< ple.heads_per_ngram: the heads per n-gram prefix
    int64_t ple_conv_kernel = 4;     ///< ple.conv_kernel: the conv's taps
    int64_t ple_layer = 1;           ///< ple.layers[0]: the layer that carries the PLE
    int64_t ple_eos_token_id = 248044;     ///< ple.eos_token_id: the token that cuts the n-gram window
    int64_t ple_image_token_id = 0;        ///< ple.image_token_id: what a token-less draft slot stands for
    /// ple.layer_multipliers: the XOR constants of the hash, one per n-gram position.
    uint64_t ple_mult[4] = {0, 0, 0, 0};
    /// ple.head_offsets / ple.head_vocab_sizes: where each head's rows live in the table.
    uint64_t ple_head_offset[16] = {0};
    uint64_t ple_head_vocab[16] = {0};
    /// The number of heads the hash gathers: (ngram_size - 1) * heads_per_ngram.
    int64_t ple_n_heads() const { return (ple_ngram_size - 1) * ple_heads_per_ngram; }
    /// The conv's history rows: (kern - 1) * dilation, and the dilation is the n-gram size.
    int64_t ple_n_hist() const { return (ple_conv_kernel - 1) * ple_ngram_size; }

    // the MoE, on every layer
    int64_t n_expert = 512;         ///< expert_count
    int64_t n_expert_used = 10;     ///< expert_used_count
    int64_t n_ff = 640;             ///< expert_feed_forward_length
    int64_t n_ff_shexp = 640;       ///< expert_shared_feed_forward_length (the shared expert is read with the
                                    ///< routed experts' width, so the two must agree)

    /// `layer % qsa_interval == qsa_interval - 1` is full attention.  Derived, not a second list.
    constexpr bool is_qsa(int64_t layer) const { return layer % qsa_interval == qsa_interval - 1; }
    constexpr int64_t n_qsa_layers() const { return n_layers / qsa_interval; }
    constexpr int64_t n_gdn_layers() const { return n_layers - n_qsa_layers(); }
    /// The hyper-connection's width: `count` messages of the model's width.
    constexpr int64_t hc_dim() const { return hc * n_embd; }
};

/// Reads the geometry from `src`.  Returns false and fills `err` with the first problem, naming the key.
///
/// The required keys are the ones that identify the family: block_count, embedding_length, expert_count,
/// expert_used_count, attention.head_count, attention.head_count_kv.  Everything else has a default and is
/// overridden when present.
///
/// `attention.compress_ratios` is the file's SECOND statement of the layer split, and it is checked against the
/// first (`full_attention_interval`): a file whose two disagree is refused.  A list of all zeros is a converter's
/// placeholder and is treated as absent (the compiled pooling block stands).
///
/// An in-file MTP tail (`nextn_predict_layers`) is subtracted from block_count: it is a block in the file, not a
/// trunk layer, and the trunk is what the layer split counts.
bool read_geometry(const MetaSource& src, Geometry& g, std::string& err);

/// One line describing the geometry, for the log.
std::string describe(const Geometry& g);

}  // namespace ik2::qwen4
