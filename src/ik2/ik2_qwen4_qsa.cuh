// src/ik2/ik2_qwen4_qsa.cuh - the qwen4exp QSA layer: the full-attention layer, at the model level.
//
// A QSA layer is the model's full attention WITH AN INDEXER: a small auxiliary attention that scores the
// context's cells and selects the ones the real attention will look at.  Twelve of Flash-Next's forty-eight
// layers are QSA layers (every fourth); the rest are GDN layers.
//
// THE ORDER is the contract, and it is the engine's (`strata/core/layer.cpp::qsa_layer`):
//
//     idx_raw = indexer.k_proj @ x                   (BF16 projection)
//     k, v    = attn_k @ x, attn_v @ x
//     k       = rms_norm(k) * attn_k_norm, then RoPE  (V is NEVER rotated)
//     kv_append(k, v)                                (into the paged cache)
//     indexer_key_append(idx_raw)                    (pools on a block completion)
//     q_full  = attn_q @ x                           (2 x head_dim per head: query AND gate)
//     q, gate = the two halves of q_full
//     q       = rms_norm(q) * attn_q_norm, then RoPE
//     q_idx   = indexer.q_proj @ x, then norm + RoPE
//     scores  = qsa_index(pooled, q_idx)
//     ids     = top-k(scores)
//     attn    = qsa_attend(q, gather(k, v, ids))
//     out     = attn * sigmoid(gate)
//
// THE SEMANTICS are pinned by the host reference (src/ik2/ik2_qwen4_qsa_ref.cuh) and its test: the QSA norm
// divides by the MEAN and multiplies by the weight (it is NOT the GDN's l2_norm), the RoPE pairs (i, i+n_rot/2)
// and moves only the first n_rot channels, `attn_q`'s second half is the GATE and not a query, and the
// indexer's Relu is PER HEAD.
//
// EVERYTHING THE KERNELS TAKE IS A DEVICE POINTER, INCLUDING THE POSITION: `rope_neox_apply` indexes its
// table with it, and a CUDA graph bakes kernel arguments in at capture time - a host-scalar position would
// replay the first token's value forever.  The position is therefore uploaded to `pos_dev` before the call.
#pragma once

#include <cstdint>
// The matrix-product handle, DECLARED and not included: a host-only test includes this header, and it has
// no CUDA toolkit.  A repeated typedef of the same type is legal in C++, so the real cublas_v2.h can still be
// included afterwards.
typedef struct cublasContext* cublasHandle_t;


#include "ik2_qwen4_geom.cuh"
#include "strata/kernels/qsa.hpp"

namespace ik2::qwen4 {

/// One QSA layer's weights, as the caller loaded them (device pointers).
struct QsaWeights {
    // the dense projections, FP16, [out][in] with `in` contiguous
    const uint16_t* w_q = nullptr;      ///< [2*n_head*head_dim, n_embd] - the query AND the gate
    const uint16_t* w_k = nullptr;      ///< [n_head_kv*head_dim, n_embd]
    const uint16_t* w_v = nullptr;      ///< [n_head_kv*head_dim, n_embd]
    const uint16_t* w_o = nullptr;      ///< [n_embd, n_head*head_dim] - the output projection
    // the indexer's two projections, BF16 bits
    const uint16_t* w_idxq = nullptr;   ///< [idx_q_heads*idx_key_dim, n_embd]
    const uint16_t* w_idxk = nullptr;   ///< [idx_key_dim, n_embd]
    // the norms, F32
    const float* q_norm = nullptr;      ///< [head_dim]
    const float* k_norm = nullptr;      ///< [head_dim]
    const float* idxq_norm = nullptr;   ///< [idx_key_dim]
    const float* idxk_norm = nullptr;   ///< [idx_key_dim]
};

/// One QSA layer's per-sequence state: the KV cache, the indexer's own state, and the rope table.
struct QsaLayerState {
    // the paged KV cache, FP16
    uint16_t* k_pool = nullptr;
    uint16_t* v_pool = nullptr;
    int32_t* page_table = nullptr;      ///< [n_pages] logical page -> physical page
    // the indexer's state (the Strata struct, verbatim: its layout is the kernels' contract)
    strata::kernels::QsaIndexerBuffers indexer;
    // the rope table and the per-token counts
    float* cos_tab = nullptr;           ///< [max_cells, n_rot/2]
    float* sin_tab = nullptr;
    int32_t* step = nullptr;            ///< [kStepCount] device: this token's counts
    int32_t* host_step = nullptr;       ///< the mapped host copy of `step`
    int32_t* pos_dev = nullptr;         ///< [n_head] device: the rows' positions
    int32_t* host_pos = nullptr;        ///< the mapped host copy of `pos_dev`
    int64_t max_cells = 0;              ///< the cache's capacity in cells
    int64_t n_pages = 0;
    int64_t cap = 0;                   ///< the selection's CAPACITY: qsa_selection_width(max_cells, shapes)
    float* idx_bias = nullptr;          ///< [n_bid+1] or null: an extra per-block bias
};

/// The scratch a QSA layer's step needs, carved once by the caller.
struct QsaScratch {
    float* q_full = nullptr;    ///< (n_head, 2*head_dim) - the query and the gate, head-major
    float* q = nullptr;         ///< (head_dim, n_head)
    float* k = nullptr;         ///< (head_dim, n_head_kv)
    float* v = nullptr;         ///< (head_dim, n_head_kv)
    float* idx_raw = nullptr;   ///< (idx_key_dim)
    float* q_idx = nullptr;     ///< (idx_q_heads, idx_key_dim)
    float* cell_scores = nullptr;  ///< [max_cells]
    int32_t* ids = nullptr;     ///< [max_ids]
    uint16_t* k_scratch = nullptr;  ///< [max_ids, n_head_kv, head_dim] FP16
    uint16_t* v_scratch = nullptr;
    float* attn = nullptr;      ///< (head_dim, n_head)
    float* attn_w = nullptr;    ///< [n_head]: the attention's per-head weights
    float* out = nullptr;       ///< (head_dim, n_head): the gated output, before the output projection
    uint16_t* out16 = nullptr;  ///< (n_head*head_dim): the gated output's FP16 image, for the output projection
};

/// The QSA geometry, as the kernels want it.
inline strata::kernels::QsaShapes qsa_shapes_of(const Geometry& g) {
    strata::kernels::QsaShapes s;
    s.n_head = g.n_head;
    s.n_head_kv = g.n_head_kv;
    s.head_dim = g.head_dim;
    s.n_rot = g.n_rot;
    s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    s.idx_block = g.idx_block;
    s.idx_top_k = g.idx_top_k;
    s.page_size = g.idx_block;   // one page = one indexer block
    return s;
}

/// One QSA layer's decode step.
///
///   x        (n_embd)  f32  IN:  the residual stream
///   x16      (n_embd)  f16  IN:  the same activation as FP16 (the dense projections' input)
///   out      (n_embd)  f32  OUT: the layer's contribution, NOT yet added to the residual
///
/// `pos` is the cell this token occupies and `pos_base` the sequence's first cell.
void qsa_layer_step(cublasHandle_t blas, const Geometry& g, const QsaWeights& w, QsaLayerState& st, QsaScratch& s,
                    const float* x, const uint16_t* x16, float* out, int64_t pos, int32_t pos_base, void* stream);

}  // namespace ik2::qwen4
