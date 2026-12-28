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

#include <algorithm>
#include <cstdint>
// The matrix-product handle, DECLARED and not included: a host-only test includes this header, and it has
// no CUDA toolkit.  A repeated typedef of the same type is legal in C++, so the real cublas_v2.h can still be
// included afterwards.
#if defined(__HIP_PLATFORM_AMD__)
#include <cublas_v2.h>
#else
typedef struct cublasContext* cublasHandle_t;
#endif


#include "ik2_qwen4_geom.cuh"
#include "strata/kernels/qsa.hpp"

namespace ik2::qwen4 {

/// The number of pages the QSA's cells are paged into.
///
/// THE PAGE SIZE IS THE INDEXER'S BLOCK (`idx_block`, 4 in the GSQ-RCO), NOT `kKvPageSize` (256, the
/// other engine's).  The kernel finds the page of a cell with `table[pos / page_size]`, so the table has
/// to have an entry for every page the cells can reach - with the wrong constant the table comes out 64
/// times too small and the kernel reads out of bounds.
///
/// It lives here, and not in the loader, so that the loader and the test that pins it share ONE
/// formula: the bug this fixes was a copy of the other engine's constant.
inline int64_t qsa_pages(int64_t max_cells, int64_t page_size) {
    return page_size > 0 ? (max_cells + page_size - 1) / page_size : 0;
}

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
    bool owns_rope = false;             ///< this state built the table (the others borrow it)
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

/// The bytes the QSA scratch of ONE token needs on the device.
///
/// INLINE, so a host test can check it against the carve: the formula and the carve live in two files, and
/// a carve that under-allocates is a heap overflow that only shows up when the cache is deep.
///
/// The sizes are the reference's (`engine/src/core/layer.cpp`, `qsa_buffers_init`): `q_full` is the query AND
/// the gate, `cell_scores` is one score per cell of the cache, and the gathered cells are `cap` of them.
inline uint64_t qsa_scratch_bytes(const Geometry& g, int64_t max_cells, int64_t cap) {
    const uint64_t nh = (uint64_t) g.n_head, nkv = (uint64_t) g.n_head_kv, hd = (uint64_t) g.head_dim;
    const uint64_t idx_dim = (uint64_t) g.idx_key_dim, idx_nh = (uint64_t) g.idx_q_heads;
    const uint64_t cap_n = (uint64_t) cap, cells = (uint64_t) max_cells;
    uint64_t f = 0;
    f += nh * 2 * hd * 4;            // q_full: the query AND the gate
    f += nh * hd * 4 * 2;            // q and out
    f += nkv * hd * 4 * 2;           // k and v
    f += idx_dim * 4;                // idx_raw
    f += idx_nh * idx_dim * 4;       // q_idx
    f += cells * 4;                  // cell_scores
    f += cap_n * 4;                  // ids
    f += cap_n * nkv * hd * 2 * 2;   // k_scratch and v_scratch
    f += nh * hd * 4;                // attn
    f += nh * cap_n * 4;             // attn_w: the softmax's weights, one per (head, selected cell)
    f += nh * hd * 2;                // out16
    return f;
}

/// The scratch a BATCHED QSA step needs.  ONE SET FOR ALL THE QSA LAYERS: they run one after another, so
/// the same buffers serve all of them, and the gathered cells - by far the biggest part - are not
/// multiplied by the number of layers.
struct QsaBatchScratch {
    float* q_full = nullptr;   ///< (B, n_head*2*head_dim) the query AND the gate, head-major
    float* q = nullptr;        ///< (B, n_head*head_dim) the query half
    float* k = nullptr;        ///< (B, n_head_kv*head_dim)
    float* v = nullptr;        ///< (B, n_head_kv*head_dim)
    float* idx_raw = nullptr;  ///< (B, idx_key_dim) the indexer's raw key
    float* q_idx = nullptr;    ///< (B, idx_q_heads*idx_key_dim) the indexer's query
    float* scores = nullptr;   ///< (B, max_cells) the indexer's per-cell scores
    int32_t* ids = nullptr;    ///< (B, cap) the selected cells
    uint16_t* k_scratch = nullptr;  ///< (B, cap, n_head_kv, head_dim) the gathered cells
    uint16_t* v_scratch = nullptr;
    float* attn = nullptr;     ///< (B, n_head*head_dim) the attention
    float* attn_w = nullptr;   ///< (B, n_head*cap) the softmax's weights
    float* gate = nullptr;     ///< (B, n_head*head_dim) the gated attention
    uint16_t* gate16 = nullptr;///< (B, n_head*head_dim) its FP16 image
    int32_t* steps = nullptr;  ///< (B, kStepCount) device: each token's counts
    int32_t* host_steps = nullptr;  ///< the mapped host copy
    int32_t* pos = nullptr;    ///< (B*(n_head_kv + n_head + idx_q_heads + 1)) device: the rows' positions
    int32_t* host_pos = nullptr;///< the mapped host copy
};

/// One QSA layer's decode step.
///
///   x        (n_embd)  f32  IN:  the residual stream
///   x16      (n_embd)  f16  IN:  the same activation as FP16 (the dense projections' input)
///   out      (n_embd)  f32  OUT: the layer's contribution, NOT yet added to the residual
///
/// `pos` is the cell this token occupies and `pos_base` the sequence's first cell.
void qsa_layer_step(cublasHandle_t blas, const Geometry& g, const QsaWeights& w, QsaLayerState& st, QsaScratch& s,
                    const float* x, const uint16_t* x16, float* out, int64_t pos, int32_t pos_base, void* stream);

/// One QSA layer over a CHUNK of B consecutive tokens.
///
///   x        (B, n_embd)  f32  IN:  the residual stream
///   x16      (B, n_embd)  f16  IN:  the same activation as FP16
///   out      (B, n_embd)  f32  OUT: the layer's contribution, NOT yet added to the residual
///
/// `pos0` is the cell of the chunk's FIRST token; the rest follow it.  The chunk is a SEQUENCE, not a set:
/// every token sees the cells before it and no cell after it.
///
/// The scratch is the BATCH's, not the layer's: the layers run one after another, so one set serves all of
/// them.
void qsa_layer_step_batch(cublasHandle_t blas, const Geometry& g, const QsaWeights& w, QsaLayerState& st,
                           QsaBatchScratch& s, const float* x, const uint16_t* x16, float* out, int64_t pos0,
                           int64_t B, int32_t pos_base, void* stream);

}  // namespace ik2::qwen4
