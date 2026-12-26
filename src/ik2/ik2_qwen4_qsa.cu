// src/ik2/ik2_qwen4_qsa.cu - the qwen4exp QSA layer's device half: the projections and the sequence of Strata
// kernels that make up one decode step.
#include "ik2_qwen4_qsa.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "ik2_kernels.cuh"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/rope.hpp"

namespace ik2::qwen4 {

using strata::kernels::QsaShapes;

namespace {

/// q[t][h][d] = q_full[t][h][d] - the query's FIRST half of each head's 2*head_dim block.
///
/// The split is NOT element-interleaved (`ref/qsa.py` PROPERTY 10): the query is the first head_dim channels
/// and the gate is the second.  This is the batched form of the single-token path's `cudaMemcpy2DAsync`.
__global__ void split_q_kernel(const float* __restrict__ q_full, float* __restrict__ q, int n_head, int head_dim,
                               int64_t n_tok) {
    const int64_t total = n_tok * (int64_t) n_head * (int64_t) head_dim;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int d = (int) (i % head_dim);
    const int64_t rest = i / head_dim;
    const int h = (int) (rest % n_head);
    const int64_t t = rest / n_head;
    q[i] = q_full[((t * n_head + h) * 2) * (int64_t) head_dim + d];
}

}  // namespace

void qsa_layer_step_batch(cublasHandle_t blas, const Geometry& g, const QsaWeights& w, QsaLayerState& st,
                           QsaBatchScratch& s, const float* x, const uint16_t* x16, float* out, int64_t pos0,
                           int64_t B, int32_t pos_base, void* stream) {
    const QsaShapes sh = qsa_shapes_of(g);
    const int64_t hd = g.head_dim, nh = g.n_head, nkv = g.n_head_kv;
    const int64_t idx_dim = g.idx_key_dim, idx_nh = g.idx_q_heads;
    const int64_t nt = B;
    if (nt <= 0) return;

    // LA ROTACION LEE LA FILA `pos_base + pos` DE LA TABLA, Y LA TABLA TIENE `max_cells` FILAS.  El engine
    // comprueba exactamente esto al entrar en la capa (engine/src/core/layer.cpp:1166).  Sin la comprobacion,
    // generar mas tokens que el contexto lee fuera de la tabla: una rotacion falsa, no un fallo.
    if (pos_base < 0 || (int64_t) pos_base + pos0 + nt > st.max_cells) {
        std::fprintf(stderr,
                     "qsa_layer_step_batch: position %lld is outside the RoPE table (%lld rows); the context is "
                     "full - raise --ctx or stop generating\n",
                     (long long) ((int64_t) pos_base + pos0 + nt), (long long) st.max_cells);
        std::exit(1);
    }

    // ---- the per-token counts and the rows' positions, uploaded BEFORE anything that reads them.
    //      The chunk's tokens are CONSECUTIVE cells, so token t's counts are the ones of cell pos0+t.
    const int64_t pos_k_n = nt * nkv, pos_q_n = nt * nh, pos_idx_n = nt * idx_nh;
    for (int64_t t = 0; t < nt; ++t) {
        const int32_t cell = (int32_t) (pos_base + pos0 + t);
        strata::kernels::qsa_step_fill(s.host_steps + t * strata::kernels::kStepCount, pos0 + t, sh);
        for (int64_t h = 0; h < nkv; ++h) s.host_pos[t * nkv + h] = cell;
        for (int64_t h = 0; h < nh; ++h) s.host_pos[pos_k_n + t * nh + h] = cell;
        for (int64_t h = 0; h < idx_nh; ++h) s.host_pos[pos_k_n + pos_q_n + t * idx_nh + h] = cell;
        // the indexer's own position: ONE per token, the cell's index (the kernel derives the block from it)
        s.host_pos[pos_k_n + pos_q_n + pos_idx_n + t] = cell;
    }
    cudaMemcpyAsync(s.steps, s.host_steps, (size_t) nt * strata::kernels::qsa_step_bytes(),
                    cudaMemcpyHostToDevice, (cudaStream_t) stream);
    // LA CAPA'S OWN STEP, TOO.  The layer's `step` is the state AS OF THE LAST TOKEN, and the snapshot reads
    // it to learn the `n_bid` the rollback has to return to.  The batched path fills the batch's steps and
    // would otherwise leave the layer's stale - so the last token's row is copied over it.
    if (st.host_step) {
        for (int k = 0; k < strata::kernels::kStepCount; ++k)
            st.host_step[k] = s.host_steps[(nt - 1) * strata::kernels::kStepCount + k];
        cudaMemcpyAsync(st.step, st.host_step, strata::kernels::qsa_step_bytes(), cudaMemcpyHostToDevice,
                        (cudaStream_t) stream);
    }
    cudaMemcpyAsync(s.pos, s.host_pos,
                    (size_t) (pos_k_n + pos_q_n + pos_idx_n + nt) * 4, cudaMemcpyHostToDevice, (cudaStream_t) stream);
    int32_t* pos_k = s.pos;
    int32_t* pos_q = s.pos + pos_k_n;
    int32_t* pos_idx = s.pos + pos_k_n + pos_q_n;
    int32_t* pos_cell = s.pos + pos_k_n + pos_q_n + pos_idx_n;

    // ---- 1. the projections.  The dense ones are FP16 over the FP16 image, and cuBLAS takes B rows.
    //      The indexer's two are BF16 over the F32 activation: one launch for the whole chunk (the GEMV
    //      multi recorre los tokens por dentro, asi que el numero de lanzamientos no crece con el trozo).
    strata::kernels::bf16_gemv_fp32_mmvf_multi(x, g.n_embd, w.w_idxk, s.idx_raw, idx_dim, g.n_embd, idx_dim,
                                               (int) nt, stream);
    strata::kernels::bf16_gemv_fp32_mmvf_multi(x, g.n_embd, w.w_idxq, s.q_idx, idx_nh * idx_dim, g.n_embd,
                                               idx_nh * idx_dim, (int) nt, stream);
    k::gemm16(blas, w.w_k, (int) (nkv * hd), (int) g.n_embd, x16, (int) nt, s.k, (int) (nkv * hd));
    k::gemm16(blas, w.w_v, (int) (nkv * hd), (int) g.n_embd, x16, (int) nt, s.v, (int) (nkv * hd));
    k::gemm16(blas, w.w_q, (int) (nh * 2 * hd), (int) g.n_embd, x16, (int) nt, s.q_full, (int) (nh * 2 * hd));

    // ---- 2. the norm and the rotation on K.  V IS NEVER ROTATED.
    strata::kernels::rms_norm_weighted(s.k, w.k_norm, (int) (nt * nkv), (int) hd, (float) g.rms_eps, stream);
    strata::kernels::rope_neox_apply(s.k, s.k, nt * nkv, hd, (int) g.n_rot, st.cos_tab, st.sin_tab, pos_k, stream);

    // ---- 3. into the cache: ONE launch for the whole chunk.  The indexer's append, in contrast, is PER
    //      TOKEN and IN ORDER: the pooling is a recurrence over the cells (the tail holds the last r-1 raw
    //      keys), so it cannot be reordered - but it is one small launch per token.
    strata::kernels::kv_append_steps(st.k_pool, st.v_pool, st.page_table, s.steps, strata::kernels::kStepCount, s.k,
                                     s.v, (int) (nkv * hd), (int) nt, sh, stream);
    for (int64_t t = 0; t < nt; ++t)
        strata::kernels::indexer_key_append(s.idx_raw + t * idx_dim, pos_cell + t, pos_base, w.idxk_norm,
                                            (float) g.rms_eps, st.indexer, sh, st.cos_tab, st.sin_tab, stream);

    // ---- 4. the query projection, and the HALF-SPLIT into the query and the gate.
    {
        const int64_t n = nt * nh * hd;
        const int threads = 256;
        split_q_kernel<<<(unsigned) ((n + threads - 1) / threads), threads, 0, (cudaStream_t) stream>>>(
            s.q_full, s.q, (int) nh, (int) hd, nt);
    }
    strata::kernels::rms_norm_weighted(s.q, w.q_norm, (int) (nt * nh), (int) hd, (float) g.rms_eps, stream);
    strata::kernels::rope_neox_apply(s.q, s.q, nt * nh, hd, (int) g.n_rot, st.cos_tab, st.sin_tab, pos_q, stream);

    // ---- 5. the indexer's query: norm and rotation.
    strata::kernels::rms_norm_weighted(s.q_idx, w.idxq_norm, (int) (nt * idx_nh), (int) idx_dim,
                                       (float) g.rms_eps, stream);
    strata::kernels::rope_neox_apply(s.q_idx, s.q_idx, nt * idx_nh, idx_dim, (int) g.n_rot, st.cos_tab, st.sin_tab,
                                     pos_idx, stream);

    // ---- 6. score, select, gather, attend - ONE launch each for the whole chunk.
    const int64_t max_blocks = (st.max_cells / g.idx_block) + 2;
    const int64_t cap = st.cap > 0 ? st.cap : std::min<int64_t>(st.max_cells, sh.idx_top_k + sh.idx_block - 1);
    // THE TWO STRIDES DIFFER BY A FACTOR OF FOUR: the gathering copies the cells a uint2 at a time (EIGHT
    // bytes, four halves) and so indexes its scratch in uint2, while the attention reads halves.  The regions
    // are the same memory; only the unit of the stride differs.
    const int64_t scratch_halves = cap * nkv * hd;      // in halves
    const int64_t scratch_u2 = cap * nkv * hd / 4;       // in uint2 (the cells are copied four at a time)
    strata::kernels::qsa_index_batch(st.indexer.pooled, st.indexer.dead, s.q_idx, st.idx_bias, sh, s.steps,
                                     strata::kernels::kStepCount, max_blocks, idx_nh * idx_dim, s.scores,
                                     st.max_cells, (int) nt, stream);
    strata::kernels::topk_batch(s.scores, st.max_cells, sh, cap, s.steps, strata::kernels::kStepCount, s.ids, cap,
                                (int) nt, stream);
    strata::kernels::kv_gather_batch(st.k_pool, st.v_pool, st.page_table, s.ids, cap, s.steps,
                                     strata::kernels::kStepCount, cap, sh, s.k_scratch, s.v_scratch, scratch_u2,
                                     (int) nt, stream);
    strata::kernels::qsa_attend_batch(s.q, nh * hd, s.k_scratch, s.v_scratch, scratch_halves, s.steps,
                                      strata::kernels::kStepCount, cap, sh, s.attn, nh * hd, s.attn_w, nh * cap,
                                      (int) nt, stream);

    // ---- 7. the gate: out = attn * sigmoid(the query's second half).
    strata::kernels::qsa_gate_apply_f32_batch(s.attn, s.q_full, sh, nh * hd, nh * 2 * hd, s.gate, (int) nt, stream);

    // ---- 8. the output projection, into the layer's contribution.
    {
        strata::kernels::f32_to_f16_bulk(s.gate, s.gate16, (size_t) nt * (size_t) nh * (size_t) hd, stream);
        k::gemm16(blas, w.w_o, (int) g.n_embd, (int) (nh * hd), s.gate16, (int) nt, out, (int) g.n_embd);
    }
}

void qsa_layer_step(cublasHandle_t blas, const Geometry& g, const QsaWeights& w, QsaLayerState& st, QsaScratch& s,
                    const float* x, const uint16_t* x16, float* out, int64_t pos, int32_t pos_base, void* stream) {
    const QsaShapes sh = qsa_shapes_of(g);
    const int64_t hd = g.head_dim, nh = g.n_head, nkv = g.n_head_kv;

    // LA ROTACION LEE LA FILA `pos_base + pos` DE LA TABLA, Y LA TABLA TIENE `max_cells` FILAS.  El engine
    // comprueba exactamente esto al entrar en la capa (engine/src/core/layer.cpp:1166).
    if (pos_base < 0 || (int64_t) pos_base + pos >= st.max_cells) {
        std::fprintf(stderr,
                     "qsa_layer_step: position %lld is outside the RoPE table (%lld rows); the context is full - "
                     "raise --ctx or stop generating\n",
                     (long long) ((int64_t) pos_base + pos), (long long) st.max_cells);
        std::exit(1);
    }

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
