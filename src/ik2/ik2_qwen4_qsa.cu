// src/ik2/ik2_qwen4_qsa.cu - the qwen4exp QSA layer's device half: the projections and the sequence of Strata
// kernels that make up one decode step.
#include "ik2_qwen4_qsa.cuh"

#include <cstring>

#include "ik2_kernels.cuh"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/rope.hpp"

namespace ik2::qwen4 {

using strata::kernels::QsaShapes;

void qsa_layer_step(cublasHandle_t blas, const Geometry& g, const QsaWeights& w, QsaLayerState& st, QsaScratch& s,
                    const float* x, const uint16_t* x16, float* out, int64_t pos, int32_t pos_base, void* stream) {
    const QsaShapes sh = qsa_shapes_of(g);
    const int64_t hd = g.head_dim, nh = g.n_head, nkv = g.n_head_kv;

    // ---- the per-token counts and the rows' positions, uploaded BEFORE anything that reads them: the kernels
    //      take them as device pointers (a CUDA graph bakes the arguments in at capture time).
    strata::kernels::qsa_step_fill(st.host_step, pos, sh);
    if (st.host_step) {
        cudaMemcpyAsync(st.step, st.host_step, strata::kernels::qsa_step_bytes(), cudaMemcpyHostToDevice,
                        (cudaStream_t) stream);
    }
    for (int64_t h = 0; h < nh; ++h) st.host_pos[h] = (int32_t) (pos_base + pos);
    if (st.host_pos) {
        cudaMemcpyAsync(st.pos_dev, st.host_pos, (size_t) nh * 4, cudaMemcpyHostToDevice, (cudaStream_t) stream);
    }

    // ---- 1. the indexer's raw key and the K and V, over the residual stream.
    //      The indexer's projections are BF16 over the F32 activation; K and V are FP16 over the FP16 image.
    strata::kernels::bf16_gemv_fp32_mmvf(x, w.w_idxk, s.idx_raw, g.n_embd, g.idx_key_dim, stream);
    k::gemm16(blas, w.w_k, (int) (nkv * hd), (int) g.n_embd, x16, 1, s.k, (int) (nkv * hd));
    k::gemm16(blas, w.w_v, (int) (nkv * hd), (int) g.n_embd, x16, 1, s.v, (int) (nkv * hd));

    // ---- 2. the norm and the rotation on K.  V IS NEVER ROTATED.
    strata::kernels::rms_norm_weighted(s.k, w.k_norm, nkv, hd, (float) g.rms_eps, stream);
    strata::kernels::rope_neox_apply(s.k, s.k, nkv, hd, (int) g.n_rot, st.cos_tab, st.sin_tab, st.pos_dev, stream);

    // ---- 3. into the cache, and the indexer's append (which pools AND rotates on a block completion).
    strata::kernels::kv_append_step(st.k_pool, st.v_pool, st.page_table, st.step, s.k, s.v, sh, stream);
    strata::kernels::indexer_key_append(s.idx_raw, st.pos_dev, pos_base, w.idxk_norm, (float) g.rms_eps,
                                        st.indexer, sh, st.cos_tab, st.sin_tab, stream);

    // ---- 4. the query projection, and the HALF-SPLIT into the query and the gate.
    k::gemm16(blas, w.w_q, (int) (nh * 2 * hd), (int) g.n_embd, x16, 1, s.q_full, (int) (nh * 2 * hd));
    // a strided copy: each head's FIRST head_dim channels are the query, the rest are the gate.
    cudaMemcpy2DAsync(s.q, (size_t) hd * 4, s.q_full, (size_t) hd * 2 * 4, (size_t) hd * 4, (size_t) nh,
                      cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
    strata::kernels::rms_norm_weighted(s.q, w.q_norm, nh, hd, (float) g.rms_eps, stream);
    strata::kernels::rope_neox_apply(s.q, s.q, nh, hd, (int) g.n_rot, st.cos_tab, st.sin_tab, st.pos_dev, stream);

    // ---- 5. the indexer's query: norm and rotation.
    strata::kernels::bf16_gemv_fp32_mmvf(x, w.w_idxq, s.q_idx, g.n_embd, g.idx_q_heads * g.idx_key_dim, stream);
    strata::kernels::rms_norm_weighted(s.q_idx, w.idxq_norm, g.idx_q_heads, g.idx_key_dim, (float) g.rms_eps, stream);
    strata::kernels::rope_neox_apply(s.q_idx, s.q_idx, g.idx_q_heads, g.idx_key_dim, (int) g.n_rot, st.cos_tab,
                                    st.sin_tab, st.pos_dev, stream);

    // ---- 6. score, select, gather, attend.  `max_blocks` and `cap` are CAPACITIES, not this token's counts:
    //      a grid that follows the sequence length is baked into a captured graph, and the kernels guard for
    //      the surplus.
    const int64_t max_blocks = (st.max_cells / g.idx_block) + 2;
    // the selection's CAPACITY, not this token's width: a launch sized by the sequence length is baked into a
    // captured graph, and the kernels guard for the surplus.
    // the capacity is what the selection can RETURN at the largest cache this model is given: the budget, capped
    // by the cells that exist.  Passing the budget uncapped would size a grid past the cache.
    const int64_t cap =
        st.cap > 0 ? st.cap
                   : std::min<int64_t>(st.max_cells, sh.idx_top_k + sh.idx_block - 1);
    strata::kernels::qsa_index_step(st.indexer.pooled, s.q_idx, st.idx_bias, sh, st.step, max_blocks,
                                     s.cell_scores, stream);
    strata::kernels::topk_512_step(s.cell_scores, sh, cap, st.step, s.ids, stream);
    strata::kernels::kv_gather_step(st.k_pool, st.v_pool, st.page_table, s.ids, st.step, cap, sh, s.k_scratch,
                                    s.v_scratch, stream);
    strata::kernels::qsa_attend_step(s.q, s.k_scratch, s.v_scratch, st.step, cap, sh, s.attn, s.attn_w, stream);

    // ---- 7. the gate: out = attn * sigmoid(the query's second half).
    strata::kernels::qsa_gate_apply_f32(s.attn, s.q_full, sh, s.out, stream);

    // ---- 8. the output projection, into the layer's contribution.
    {
        // the gate's output is the activation the FP16 projection reads, so it needs its FP16 image.
        k::to_f16(s.out, nh * hd, s.out16, (cudaStream_t) stream);
        k::gemm16(blas, w.w_o, (int) g.n_embd, (int) (nh * hd), s.out16, 1, out, (int) g.n_embd);
    }
}

}  // namespace ik2::qwen4
