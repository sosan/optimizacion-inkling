// src/ik2/ik2_qwen4_layer.cuh - the COMPLETE qwen4exp layer: the attention half, the MoE half and the two
// residuals.
//
// This is where the pieces meet.  A qwen4exp layer is:
//
//     h_norm = rms_norm(h) * attn_norm          <- the attention half's input
//     attn   = GDN(h_norm)  |  QSA(h_norm)      <- linear attention, or full attention with an indexer
//     h      = h + attn_output.weight @ attn   <- the FIRST residual
//     f_norm = rms_norm(h) * ffn_norm           <- the MoE half's input
//     moe    = router(h_norm) -> the shared expert + the routed experts
//     h      = h + moe                          <- the SECOND residual
//
// THE TWO HALVES ARE DIFFERENT LAYERS, AND THE FILE SAYS WHICH.  Thirty-six of Qwen4-35B-A3B's forty-one
// blocks are GDN (linear attention: a gated delta net) and five are QSA (full attention with an indexer).  The
// split comes from the file's `qwen4exp.attention.recurrent_layers`, and the two halves share NOTHING but the
// residual stream: a GDN layer has no attn_q/attn_k/attn_v and a QSA layer has no attn_qkv.
//
// THE RESIDUAL IS THE WHOLE POINT OF THE TWO NORMS.  Each half reads a NORMALISED copy of the residual stream
// and writes back a CONTRIBUTION that the caller adds: the normalisation is not applied to the stream itself,
// only to the half's input.  Doing it the other way round - normalising the stream in place - changes the
// second half's input, and the model answers, and the answer is wrong.
//
// THE ATTENTION HALF'S OUTPUT IS NOT THE STREAM'S WIDTH UNTIL ITS PROJECTION IS APPLIED.  A GDN half ends at
// the recurrence's closing norm (value_dim wide) and its `ssm_out.weight` brings it to n_embd; a QSA half ends
// at the gated attention (n_head * head_dim wide) and its `attn_output.weight` brings it to n_embd.  The
// projection is the caller's, in both cases, and it is what this file does.

#if defined(__HIP_PLATFORM_AMD__)
#include <cublas_v2.h>
#else
typedef struct cublasContext* cublasHandle_t;
#endif



#include "ik2_qwen4_experts.cuh"
#include "ik2_qwen4_gdn.cuh"
#include "ik2_qwen4_geom.cuh"
#include "ik2_qwen4_moe.cuh"
#include "ik2_qwen4_proj.cuh"
#include "ik2_qwen4_qsa.cuh"
#include "ik2_qwen4_state.cuh"
#include "strata/kernels/gr.hpp"

#include <array>

#pragma once

namespace ik2::qwen4 {

/// One layer's weights, as the caller loaded them (device pointers).
struct LayerWeights {
    // the two norms, F32, [n_embd]
    const float* attn_norm = nullptr;
    const float* ffn_norm = nullptr;
    // the attention half: one of the two, depending on the layer's kind
    GdnWeights gdn;
    QsaWeights qsa;
    // the MoE half
    MoeWeights moe;
    ExpertWeights experts;
    // the GDN half's own three scalars
    const float* ssm_conv = nullptr;   ///< [conv_channels * d_conv] the causal conv's kernel
    const float* ssm_norm = nullptr;   ///< [h_v * S] the closing norm's weight
    const float* ssm_dt = nullptr;     ///< [h_v] the step's dt bias
    const float* ssm_a = nullptr;      ///< [h_v] the step's decay
    // ---- la residual conectora (hyper-connections).  Null cuando el modelo no las trae; entonces
    // `layer_step` corre la residual plana de siempre.  Cuando están, `layer_step_hc` las usa y estos
    // ocho campos reemplazan a attn_norm/ffn_norm: la norma por stream la lleva `gr_read` dentro.
    //   norm:   F32, [hc_dim], gamma por stream ALMACENADO COMO (1 + w) por el conversor.
    //   down:   BF16 bits, [hc_dim, hc_lr] GGUF = w_down[k*hc_dim + i] (fila k contigua).
    //   up:     BF16 bits, [hc_lr, hc_dim] GGUF = w_up[i*hc_lr + k] (fila i contigua).
    //   inject: BF16 bits, [hc_dim, hc] GGUF = w_inject[c*hc_dim + i].
    const float* hc_attn_norm = nullptr;
    const uint16_t* hc_attn_down = nullptr;
    const uint16_t* hc_attn_up = nullptr;
    const uint16_t* hc_attn_inject = nullptr;
    const float* hc_ffn_norm = nullptr;
    const uint16_t* hc_ffn_down = nullptr;
    const uint16_t* hc_ffn_up = nullptr;
    const uint16_t* hc_ffn_inject = nullptr;
};

/// The scratch one layer's step needs, carved once by the caller (never per token).
struct LayerScratch {
    GdnScratch gdn;
    QsaScratch qsa;
    MoeScratch moe;
    ExpertScratch experts;
    // the layer's own
    float* h_norm = nullptr;       ///< (n_embd) the attention half's input, normalised
    uint16_t* h_norm16 = nullptr;  ///< (n_embd) its FP16 image
    float* attn_out = nullptr;      ///< (n_embd) the attention half's contribution
    float* h_mid = nullptr;         ///< (n_embd) the stream after the first residual
    float* f_norm = nullptr;        ///< (n_embd) the MoE half's input, normalised
    uint16_t* f_norm16 = nullptr;   ///< (n_embd) its FP16 image
    float* moe_out = nullptr;       ///< (n_embd) the MoE half's contribution
    float* proj = nullptr;          ///< (n_embd) scratch for the GDN half's closing projection
    uint16_t* proj16 = nullptr;     ///< (n_embd) its FP16 image
    // ---- los de la residual conectora (sólo cuando g.hc > 0)
    float* inject = nullptr;        ///< (hc) la inyección por stream que deja `gr_read`
    strata::kernels::GrWorkspace gr; ///< el workspace de `gr_read`, tallado de gr_raw una sola vez
    void* gr_raw = nullptr;         ///< el buffer del que se talló `gr`
    // ---- el pool de expertos en VRAM: el modelo lo tiene, la capa lo usa.  `layer_index` es la capa que
    // se esta ejecutando (la otra mitad de la clave del pool: el mismo id de experto en otra capa es otro).
    ExpertPool* pool = nullptr;
    int layer_index = 0;
};

/// The five regions of `gr_read`'s workspace, 16-byte aligned, in the order `gr_workspace_init` assigns
/// them: xn, xq, lq, gated, lo.
///
/// In its own function so a host test can check each region's SIZE, not just the total: with hc_dim 8192
/// and hc_lr 256, swapping xq (hc_dim*2) and lq (hc_lr*2) leaves the SUM identical and the partition
/// wrong - the bug `gr_workspace_init` documents.  A total-only comparison cannot see it.
inline std::array<uint64_t, 5> gr_ws_regions(const Geometry& g) {
    const uint64_t hc_dim = (uint64_t) g.hc * (uint64_t) g.n_embd;
    const uint64_t sz[5] = {hc_dim * 4,                    // xn   (float)
                            hc_dim * 2,                    // xq   (bf16)
                            (uint64_t) g.hc_lr * 2,        // lq   (bf16)
                            hc_dim * 4,                    // gated(float)
                            (uint64_t) g.hc_lr * 4};       // lo   (float)
    std::array<uint64_t, 5> al;
    for (int k = 0; k < 5; ++k) al[k] = (sz[k] + 15) & ~15ull;
    return al;
}

/// The bytes one layer's scratch needs on the device.
///
/// INLINE, and not in the .cu, so a host test can check it: the formula and the carve that has to agree with
/// it live in two files, and a carve that under-allocates is a heap overflow that only shows up when the model
/// is big enough to reach the end of the buffer.
///
/// The QSA half's scratch is NOT here: it is sized by the KV cache (max_cells), and it is allocated with the
/// cache, once per layer, not once per layer-step.
inline uint64_t layer_scratch_bytes(const Geometry& g) {
    const uint64_t ne = (uint64_t) g.n_embd;
    const int64_t S = g.ssm_state_size, hk = g.ssm_k_heads, hv = g.ssm_v_heads;
    const int64_t cc = 2 * hk * S + hv * S;   // the conv's channels
    const int64_t vd = hv * S;               // the value dim
    uint64_t total = 0;
    // the layer's own buffers: h_norm, attn_out, h_mid, f_norm, moe_out, proj (f32) and h_norm16, f_norm16,
    // proj16 (f16)
    total += ne * 4 * 6 + ne * 2 * 3;
    // the GDN half: qkv and conv (cc), alpha and beta (h_v), z (vd), q and k (h_k*S), v, o and y (vd), gate (h_v)
    total += (uint64_t) cc * 4 * 2 + (uint64_t) hv * 4 * 2 + (uint64_t) vd * 4 * 2 + (uint64_t) hk * S * 4 * 2 +
             (uint64_t) vd * 4 * 2 + (uint64_t) hv * 4;
    // the MoE half: the logits (n_expert), the ids and their weights (k), the gate and up (n_ff), h16 (n_ff) and
    // the scalar gate's logit
    total += (uint64_t) g.n_expert * 4 + (uint64_t) g.n_expert_used * 4 * 2 + (uint64_t) g.n_ff * 4 * 2 +
             (uint64_t) g.n_ff * 2 + 4;
    // the routed experts: one expert's raw bytes and their FP16 image, and the projections' outputs
    total += expert_scratch_bytes(g, 8);   // (the widest plausible type, so the carve never under-allocates)
    // la residual conectora: la inyección (hc) y el workspace de gr_read.  El tamaño del workspace se
    // calcula AQUÍ con la misma aritmética que gr_workspace_init (cinco regiones, 16-byte alineadas:
    // xn, xq, lq, gated, lo) para que este inline no llame a gr_workspace_init - un test host linkea este
    // header sin necesidad de los kernels CUDA.
    if (g.hc > 0) {
        total += (uint64_t) g.hc * 4;
        for (uint64_t a : gr_ws_regions(g)) total += a;
    }
    return total;
}

/// One layer's step.
///
///   h_in    (n_embd)  f32  IN:  the residual stream
///   h_out   (n_embd)  f32  OUT: the stream after the layer
///
/// `is_qsa` says which half this layer is.  `gdn_st` and `qsa_st` are the states that cross tokens: only the
/// one the layer uses has to be valid.  `pos` is the cell this token occupies (the QSA half needs it) and
/// `pos_base` the sequence's first cell.
///
/// `eps` is the layer's RMS epsilon - 1e-6 for the real artifact, and NOT the same number as the other
/// models this engine runs: a wrong epsilon is a small, plausible error.
void layer_step(cublasHandle_t blas, const Geometry& g, const LayerWeights& w, bool is_qsa, GdnState* gdn_st,
                QsaLayerState* qsa_st, LayerScratch& s, const float* h_in, float* h_out, int64_t pos, int32_t pos_base,
                float eps, void* stream);

/// One layer's step over the RESIDUAL STACK (hyper-connections).
///
///   R       (hc, n_embd)  f32  IN/OUT: the stack, n_embd fastest - stream c starts at c*n_embd.  It is
///                         updated IN PLACE: `gr_read` lo colapsa a la entrada del mixer, el mixer produce
///                         una contribución y `gr_write` la devuelve a cada stream ponderada.
///
/// Same halves as `layer_step`, but the two norms and the two residuals are the gated residual's: the mixer
/// reads `gr_read`'s `mixed` (normalised AND gated mean, no separate rms_norm), and the contribution goes
/// back through `gr_write` with the gate `2*sigmoid(inject/hc)` centred on 1.  Requires `w`'s eight
/// `hc_*` fields and `s`'s `inject`/`gr` to be bound.
void layer_step_hc(cublasHandle_t blas, const Geometry& g, const LayerWeights& w, bool is_qsa, GdnState* gdn_st,
                   QsaLayerState* qsa_st, LayerScratch& s, float* R, int64_t pos, int32_t pos_base, float eps,
                   void* stream);

}  // namespace ik2::qwen4
