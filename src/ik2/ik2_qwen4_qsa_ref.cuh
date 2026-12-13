// src/ik2/ik2_qwen4_qsa_ref.cuh - the qwen4exp QSA layer, as a HOST REFERENCE.
//
// The device half lives in src/ik2/ik2_qwen4_qsa.cu and runs on the Strata kernels (src/kernels/cuda/qsa.cu,
// rope.cu).  What lives HERE is the same arithmetic in plain C++, so the layer's semantics can be pinned by a
// test that needs no GPU: it is the ground truth the CUDA is checked against, and the place a reader can see
// the whole layer in one screen.
//
// THE LAYER, in the order `strata/core/layer.cpp::qsa_layer` runs it in:
//
//     idx_raw = indexer.k_proj @ x                    (BF16 projection)
//     k, v    = attn_k @ x, attn_v @ x
//     k       = rms_norm(k) * attn_k_norm, then RoPE  (V is NEVER rotated)
//     kv_append(k, v)                                 (into the paged cache)
//     indexer_key_append(idx_raw)                     (pools on a block completion)
//     q_full  = attn_q @ x                            (2 x head_dim per head!)
//     q, gate = q_full[:, :head_dim], q_full[:, head_dim:]
//     q       = rms_norm(q) * attn_q_norm, then RoPE
//     q_idx   = indexer.q_proj @ x, then norm + RoPE
//     scores  = indexer_score(pooled, q_idx)
//     ids     = top-k(scores)
//     attn    = attention(q, gather(k, v, ids))
//     out     = attn * sigmoid(gate), then attn_output @ out
//
// FOUR THINGS THAT ARE EASY TO READ PAST:
//
//   * `attn_q` IS TWICE THE HEAD WIDTH.  Its second half is not a query: it is the output GATE, and the
//     attention's result is multiplied by sigmoid(gate).  Reading the whole thing as the query gives a tensor
//     of the right shape and the wrong values.
//   * THE QSA NORM IS NOT THE GDN's l2_norm.  This one divides by sqrt(MEAN(x^2) + eps) and multiplies by
//     the weight; the GDN's divides by sqrt(SUM(x^2) + eps) and applies no weight.  Two kernels whose names
//     both say "norm", differing in one /cols - and swapping them gives a well-scaled, plausible tensor.
//   * THERE IS NO (1 + w) FOLDING.  It is `y * w`.
//   * V IS NEVER ROTATED.  Only K is, and only its first n_rot channels.
//
// THE INDEXER'S POOLING AND SCORING ARE IN DOUBLE, and the order is fixed: the pooled key is the MEAN of the
// block's raw keys, then the norm, then the rotation; the score adds the per-head Relu'd dots in HEAD order.
// The Relu is PER HEAD - the dots cannot be summed before it.
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#include "strata/kernels/rope.hpp"

namespace ik2::qwen4::qsa {

/// The QSA norm: per row, y = (x * w) * rsqrt(mean(x^2) + eps).  `w` may be null (then y = x * inv).
///
/// The accumulation is in float and the mean, not the sum, is what goes under the root: `ref/qsa.py::rms_norm`
/// divides by `np.mean(np.square(x))`.  The order `(x * w) * inv` is the kernel's.
inline void rms_norm_weighted(float* x, const float* w, int64_t rows, int64_t cols, float eps) {
    for (int64_t r = 0; r < rows; ++r) {
        float* row = x + r * cols;
        float acc = 0.0f;
        for (int64_t c = 0; c < cols; ++c) acc += row[c] * row[c];
        const float inv = 1.0f / std::sqrt(acc / (float) cols + eps);
        for (int64_t c = 0; c < cols; ++c) row[c] = (w ? row[c] * w[c] : row[c]) * inv;
    }
}

/// NEOX partial RoPE over the first `n_rot` channels of a row of `head_dim`.
///
/// The pairing is (i, i + n_rot/2) - NOT the adjacent pair (2i, 2i+1) - and only the first n_rot channels
/// move; the tail passes through.  `cos_tab`/`sin_tab` are (max_pos, n_rot/2).
inline void rope_neox(float* x, int64_t rows, int64_t head_dim, int64_t n_rot, const float* cos_tab,
                       const float* sin_tab, const int64_t* pos) {
    const int64_t half = n_rot / 2;
    for (int64_t r = 0; r < rows; ++r) {
        float* row = x + r * head_dim;
        const float* c = cos_tab + pos[r] * half;
        const float* s = sin_tab + pos[r] * half;
        for (int64_t i = 0; i < half; ++i)
            strata::kernels::rope_neox_pair(row[i], row[i + half], c[i], s[i], row[i], row[i + half]);
    }
}

/// The q/gate split: per head, the FIRST head_dim channels are the query and the SECOND are the gate.
/// `q_full` is (n_head, 2 * head_dim).
inline void split_q_gate(const float* q_full, float* q, float* gate, int64_t n_head, int64_t head_dim) {
    for (int64_t h = 0; h < n_head; ++h) {
        const float* src = q_full + h * 2 * head_dim;
        for (int64_t d = 0; d < head_dim; ++d) {
            q[h * head_dim + d] = src[d];
            gate[h * head_dim + d] = src[head_dim + d];
        }
    }
}

/// out = attn * sigmoid(gate).  A SIGMOID, not a SiLU.
inline void gate_apply(const float* attn, const float* gate, float* out, int64_t n_head, int64_t head_dim) {
    const int64_t n = n_head * head_dim;
    for (int64_t i = 0; i < n; ++i) out[i] = attn[i] * (1.0f / (1.0f + std::exp(-gate[i])));
}

/// The indexer's pooled key: the MEAN of a block's raw keys, then the norm, then the rotation.
///
/// The mean and the norm's sum of squares are in DOUBLE, in the kernel's order, and the result is cast to
/// float once.  `raw` is (r, idx_dim), `out` is (idx_dim).
inline void indexer_pool(const float* raw, int64_t r, const float* w_k_norm, float eps, int64_t idx_dim,
                          int64_t n_rot, const float* cos_tab, const float* sin_tab, int64_t pos, float* out) {
    for (int64_t d = 0; d < idx_dim; ++d) {
        double m = 0.0;
        for (int64_t j = 0; j < r; ++j) m += (double) raw[j * idx_dim + d];
        m /= (double) r;
        double ss = 0.0;
        for (int64_t i = 0; i < idx_dim; ++i) {
            const double v = m;
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / (double) idx_dim + (double) eps);
        out[d] = (float) (m * inv * (double) w_k_norm[d]);
    }
    // the rotation, over the first n_rot channels: (i, i + n_rot/2).
    const int64_t half = n_rot / 2;
    const float* c = cos_tab + pos * half;
    const float* s = sin_tab + pos * half;
    for (int64_t i = 0; i < half; ++i)
        strata::kernels::rope_neox_pair(out[i], out[i + half], c[i], s[i], out[i], out[i + half]);
}

/// The indexer's score of a POOLED ROW: bias[block] + the per-head Relu'd dots, summed in head order.
///
/// There is NO softmax and NO 1/sqrt(d) here: the score is a raw dot product with a per-head Relu.
inline double indexer_row_score(const float* pooled_row, const float* q_idx, int64_t idx_n_head, int64_t idx_dim,
                                 const float* bias, int64_t block) {
    double score = 0.0;
    for (int64_t h = 0; h < idx_n_head; ++h) {
        double dot = 0.0;
        for (int64_t d = 0; d < idx_dim; ++d)
            dot += (double) pooled_row[d] * (double) q_idx[h * idx_dim + d];
        score += (dot > 0.0) ? dot : 0.0;
    }
    if (bias) score += (double) bias[block];
    return score;
}

/// The score of every CELL: a cell belongs to the pooled row min(cell / r, n_bid), and every cell of a row
/// carries that row's score.
inline void indexer_cell_scores(const float* pooled, int64_t n_bid, const float* q_idx, const float* bias,
                                int64_t idx_n_head, int64_t idx_dim, int64_t r, int64_t n_cells, float* scores) {
    for (int64_t j = 0; j < n_cells; ++j) {
        int64_t cb = j / r;
        if (cb > n_bid) cb = n_bid;
        scores[j] = (float) indexer_row_score(pooled + cb * idx_dim, q_idx, idx_n_head, idx_dim, bias, cb);
    }
}

}  // namespace ik2::qwen4::qsa
