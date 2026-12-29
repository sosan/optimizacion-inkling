// src/ik2/ik2_qwen4_batch.cuh - the qwen4exp forward over a BATCH of tokens.
//
// WHY THIS FILE EXISTS.  The speculative decoder needs the TARGET to score B drafted tokens in ONE forward
// pass.  A target that scores them one at a time gains nothing: the drafter's cost is paid and the target
// does exactly the same work as before.  The win is that the DENSE weights are read once for B tokens
// instead of once per token, and that the GDN's recurrence - serial by nature - walks the whole chunk in a
// single kernel instead of B launches.
//
// WHAT IS BATCHED, AND WHY THE REST IS NOT:
//
//   batched   the embeddings, every dense FP16 projection (cuBLAS with B rows), the RMS norms, the GDN's
//             gates / conv / L2 / recurrence (the chunk kernels in ik2_qwen4_prefill.cu), the router, the
//             shared expert, the gated residual's mixer (gr_read_multi / gr_write_multi) and the head.
//
//   per token the QSA half's attention (the indexer, the selection, the gather and the softmax read a CACHE
//             that grows as the chunk is written, so they are ordered), the routed experts (each token has
//             its own set of ten) and the small BF16 projections (the BF16 GEMV is a loop over the rows, and
//             the matrices it multiplies are the small ones: the gates, the router and the indexer).
//
// THE ORDER OF THE TWO HALVES IS THE ORDER OF THE SINGLE-TOKEN PATH, and it is not negotiable: the
// attention half's write-back happens BEFORE the MoE half's read.  The gated residual's mixer is what
// carries that order, so the batched mixer is used, not a loop of the single-token one.
//
// THE STACK IS PER TOKEN.  The reference builds it as `res_hc = repeat_4d(inpL, n_embd, hc, n_tokens)` -
// every token's stack starts as ITS OWN embedding, repeated hc times - and the engine's batched path does
// the same (`broadcast_streams(emb_, R_, n_embd, hc, T)`).  A stack carried across tokens would be a
// different model: the mixer would read the previous token's residual.
#pragma once

#include <cstdint>
#include <vector>

#include "ik2_qwen4_geom.cuh"
#include "ik2_qwen4_layer.cuh"
#include "ik2_qwen4_moe_group.hpp"
#include "strata/kernels/qsa.hpp"

namespace ik2::qwen4 {

/// The FEWEST tokens one batched forward carries.  The drafter proposes seven and verifies them with the
/// anchor, so its batch is eight: a batch smaller than that cannot verify a full round.
inline constexpr int64_t kBatchMin = 8;

/// The MOST tokens one batched forward carries.  The size is a load-time decision (the scratch is carved
/// for it), and this is the ceiling: the QSA's gathered cells are the biggest part of the scratch and they
/// scale with the chunk.
///
/// EL TECHO, NO EL TAMANO.  Con el lote automatico (el mayor que cabe en la VRAM libre) este numero solo
/// limita el caso de una tarjeta con muchisima VRAM: el scratch del lote crece linealmente con el trozo
/// (las celdas reunidas de la QSA son una por token), asi que en una tarjeta de 24 GiB el lote automatico
/// sale de dos o trescientos tokens, no de ocho mil.
inline constexpr int64_t kBatchMax = 1024;

/// The most experts one token routes to.  The router takes at most 64 (router_top10), and every artifact
/// this engine reads routes to ten.
inline constexpr int64_t kExpertUsedMax = 64;

/// The scratch a batch of B tokens needs: the single-token scratch, B rows deep.
///
/// Every buffer is [B, ...] with the row stride named next to it.  The carve and this declaration have to
/// agree, so the sizes are computed in one place: `batch_scratch_bytes`.
struct BatchScratch {
    // the residual stream, B rows of n_embd
    float* h = nullptr;        ///< (B, n_embd) the stream
    uint16_t* h16 = nullptr;   ///< (B, n_embd) its FP16 image
    float* h_norm = nullptr;   ///< (B, n_embd) the attention half's input, normalised
    uint16_t* h_norm16 = nullptr;  ///< (B, n_embd) its FP16 image
    float* attn_out = nullptr; ///< (B, n_embd) the attention half's contribution
    float* f_norm = nullptr;   ///< (B, n_embd) the MoE half's input, normalised
    uint16_t* f_norm16 = nullptr;  ///< (B, n_embd) its FP16 image
    float* moe_out = nullptr;  ///< (B, n_embd) the MoE half's contribution
    // the GDN half
    float* qkv = nullptr;      ///< (B, conv_channels) the q|k|v projection
    float* ab = nullptr;       ///< (B, 2*h_v) the two gates: alpha in the first half, beta in the second
    float* gate = nullptr;     ///< (B, h_v) the decay gate
    float* beta = nullptr;     ///< (B, h_v) the beta
    float* z = nullptr;        ///< (B, value_dim) the closing gate
    float* conv = nullptr;     ///< (B, conv_channels) the conv's output, SiLU'd
    float* oc = nullptr;       ///< (B, value_dim) the recurrence's readout
    float* y = nullptr;        ///< (B, value_dim) the closing norm's output
    uint16_t* y16 = nullptr;   ///< (B, value_dim) its FP16 image
    // the MoE half
    float* logits = nullptr;   ///< (B, n_expert) the router's scores
    int32_t* ids = nullptr;    ///< (B, top_k) the experts, best first
    float* weights = nullptr;  ///< (B, top_k) their weights
    float* se_gate = nullptr;  ///< (B, n_ff) the shared expert's gate
    float* se_up = nullptr;    ///< (B, n_ff) the shared expert's up
    uint16_t* se_h16 = nullptr;///< (B, n_ff) the shared expert's middle, as FP16
    float* se_logit = nullptr; ///< (B) the shared expert's scalar gate
    // la residual conectora
    float* xn = nullptr;       ///< (B, hc*n_embd) the stack's activated streams
    float* lo = nullptr;       ///< (B, hc_lr) the bottleneck
    float* gated = nullptr;    ///< (B, hc*n_embd) the bottleneck's output, gated
    float* inject = nullptr;   ///< (B, hc) the per-stream injection
    float* R = nullptr;        ///< (B, hc*n_embd) the stacks, one per token
    // la mitad QSA, en lote.  UN SET para todas las capas QSA: las capas corren una detrás de otra, así que
    // un solo scratch sirve para todas - y los bloques de celdas recogidos son la mayor parte de esta memoria.
    QsaBatchScratch qsa;
    // los expertos ruteados, AGRUPADOS.  La copia de los bytes de un experto la lanza el host (viven en el
    // fichero mapeado), así que la agrupación tiene que estar en el host: el host sabe qué experto viene.
    //
    // SON VECTORES, NO ARRAFIJOS: el tamano del lote es una decision de carga (el prefill lleva mas tokens
    // que el drafter), y un arreglo fijo de ocho tokens limitaria el prefill a ocho.
    std::vector<int32_t> host_ids;    ///< los ids del router, la copia de host
    std::vector<MoePair> host_pairs;  ///< los pares ordenados por (experto, token)
    std::vector<MoeGroup> host_groups;///< los grupos de pares
    // las dos columnas del par que van al device.  SON PARTE DEL SCRATCH, NO UN TEMPORAL: la copia es
    // asíncrona, y un vector de pila moriría antes de que la copia terminara.
    std::vector<int32_t> host_token;  ///< el token de cada par, en orden de par
    std::vector<int32_t> host_slot;   ///< el hueco del peso del router de cada par

    /// The host tables' size: one row per (token, expert) pair of the chunk.
    void resize_pairs(int64_t B) {
        const size_t n = (size_t) B * (size_t) kExpertUsedMax;
        host_ids.resize(n);
        host_pairs.resize(n);
        host_groups.resize(n);
        host_token.resize(n);
        host_slot.resize(n);
    }
};

/// The bytes a batch of B tokens' scratch needs on the device.
///
/// INLINE, so a host test can check it against the carve: the formula and the carve live in two files, and
/// a carve that under-allocates is a heap overflow that only shows up when the batch is big.
inline uint64_t batch_scratch_bytes(const Geometry& g, int64_t B, int64_t max_cells, int64_t cap) {
    const uint64_t ne = (uint64_t) g.n_embd;
    const uint64_t cc = (uint64_t) g.ssm_conv_channels;
    const uint64_t vd = (uint64_t) g.ssm_value_dim;
    const uint64_t hv = (uint64_t) g.ssm_v_heads;
    const uint64_t nff = (uint64_t) g.n_ff;
    const uint64_t rows = (uint64_t) B;
    uint64_t f = 0;
    // the stream's own buffers
    f += rows * ne * 4 * 5;    // h, h_norm, attn_out, f_norm and moe_out
    f += rows * ne * 2 * 3;    // h16, h_norm16 and f_norm16
    // the GDN half
    f += rows * cc * 4 * 2;    // qkv and conv
    f += rows * 2 * hv * 4;    // ab
    f += rows * hv * 4 * 2;    // gate and beta
    f += rows * vd * 4 * 3;    // z, oc and y
    f += rows * vd * 2;        // y16
    // the MoE half
    f += rows * (uint64_t) g.n_expert * 4;
    f += rows * (uint64_t) g.n_expert_used * 4 * 2;   // ids and weights
    f += rows * nff * 4 * 2;   // se_gate and se_up
    f += rows * nff * 2;       // se_h16
    f += rows * 4;             // se_logit
    // la residual conectora
    if (g.hc > 0) {
        f += rows * (uint64_t) g.hc * ne * 4 * 3;      // xn, gated and R
        f += rows * (uint64_t) g.hc_lr * 4;
        f += rows * (uint64_t) g.hc * 4;
    }
    // la mitad QSA, en lote
    if (g.n_qsa_layers() > 0) {
        const uint64_t nh = (uint64_t) g.n_head, nkv = (uint64_t) g.n_head_kv, hd = (uint64_t) g.head_dim;
        const uint64_t idx_dim = (uint64_t) g.idx_key_dim, idx_nh = (uint64_t) g.idx_q_heads;
        const uint64_t cap_n = (uint64_t) cap, cells = (uint64_t) max_cells;
        f += rows * nh * 2 * hd * 4;          // qsa_q_full
        f += rows * nh * hd * 4 * 3;          // qsa_q, qsa_attn and qsa_gate
        f += rows * nkv * hd * 4 * 2;         // qsa_k and qsa_v
        f += rows * idx_dim * 4;              // qsa_idx_raw
        f += rows * idx_nh * idx_dim * 4;     // qsa_q_idx
        f += rows * cells * 4;                // qsa_scores
        f += rows * cap_n * 4;                // qsa_ids
        f += rows * cap_n * nkv * hd * 2 * 2; // qsa_k_scratch and qsa_v_scratch
        f += rows * nh * cap_n * 4;           // qsa_attn_w
        f += rows * nh * hd * 2;              // qsa_gate16
        f += rows * (uint64_t) strata::kernels::kStepCount * 4;   // qsa_steps
        f += rows * (nkv + nh + idx_nh + 1) * 4;                   // qsa_pos
    }
    return f;
}

/// One layer over a batch of B tokens.
///
///   R   (B, hc, n_embd)  f32  IN/OUT: the stacks, one per token.  `R` is UPDATED IN PLACE: the mixer's
///                         write-back goes back into the token's own stack.
///
/// `pos0` is the position of the FIRST token of the batch; the rest follow it.  The GDN's recurrence and
/// the QSA's cache both advance across the chunk, so the chunk is a sequence, not a set.
void layer_step_batch(cublasHandle_t blas, const Geometry& g, const LayerWeights& w, bool is_qsa, GdnState* gdn_st,
                      QsaLayerState* qsa_st, LayerScratch& s, BatchScratch& bs, int64_t B, float* R, int64_t pos0,
                      float eps, void* stream);

/// Broadcasts a chunk of embeddings into the stacks: every token's stack starts as ITS OWN embedding,
/// repeated `hc` times.
///
/// This is the reference's `res_hc = repeat_4d(inpL, n_embd, hc, n_tokens)` and the engine's
/// `broadcast_streams`.  A stack carried over from the previous token would be a different model.
void broadcast_streams(const float* emb, float* R, int64_t n_embd, int64_t hc, int64_t n_tok, void* stream);

}  // namespace ik2::qwen4
