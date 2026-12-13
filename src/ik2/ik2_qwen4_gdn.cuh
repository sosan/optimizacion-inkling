// src/ik2/ik2_qwen4_gdn.cuh - the GDN layer's device half: the part of a qwen4exp GDN layer that is NOT a
// projection.
//
// The projections (attn_qkv, attn_gate, ssm_out, ssm_alpha, ssm_beta) are the caller's: they are ordinary GEMVs
// over the residual stream, and the engine's own layer runs them through its quantized GEMV machinery.  What is
// left - the conv, the SiLU, the two norms, the gates and the recurrence - is what the Strata kernels provide,
// and what this translation unit sequences.
//
// The arithmetic is pinned by src/ik2/ik2_qwen4_gdn.cuh (the HOST reference) and by the engine's own reference
// (`ref/gdn.py`): SiLU on the whole conv output BEFORE the q|k|v split, v NOT normalised, the 1/sqrt(S) on q
// alone and AFTER the norm, the decay BEFORE the rank-1 update, and a SIGMOID (not a SiLU) on the output gate.
//
// THE ORDER IS THE CONTRACT.  Every kernel here is one step of the layer, and the order they run in is the
// order `ref/gdn.py::gdn_decode` gives:
//
//     conv -> SiLU -> split -> l2_norm(q,k) -> scale(q) -> beta/gate -> step -> out_norm
#pragma once

#include <cstdint>

namespace ik2::qwen4 {

/// The geometry of one GDN layer, as the GGUF's qwen4exp.* keys carry it.
struct GdnParams {
    int64_t S = 0;       ///< ssm.state_size: the head dim, and the state's contracted axis
    int64_t h_k = 0;     ///< ssm.k_heads: the key/query heads
    int64_t h_v = 0;     ///< ssm.v_heads: the value heads
    int64_t d_conv = 0;  ///< ssm.conv_kernel: the causal conv's taps
    int64_t n_embd = 0;  ///< the residual stream's width: every projection's input

    int64_t value_dim() const { return h_v * S; }                       ///< v's width, and z's
    int64_t conv_channels() const { return 2 * h_k * S + h_v * S; }    ///< the qkv projection's output
};

/// What a GDN layer carries ACROSS TOKENS: the recurrence's state and the conv's history.
struct GdnState {
    float* state = nullptr;       ///< (S, h_v, S) f32, j fastest: state[(i * h_v + h) * S + j]
    float* conv_state = nullptr;  ///< (channels, d_conv - 1) f32, CHANNEL-MAJOR: conv_state[c*(d_conv-1) + i]
};

/// The scratch a GDN layer's step needs, carved once by the caller (never per token).
struct GdnScratch {
    // the four projections' outputs, which the step takes as its inputs
    float* qkv = nullptr;   ///< (conv_channels) attn_qkv.weight @ x
    float* alpha = nullptr;  ///< (h_v) ssm_alpha.weight @ x
    float* beta = nullptr;   ///< (h_v) ssm_beta.weight @ x
    float* z = nullptr;      ///< (value_dim) attn_gate.weight @ x
    // the step's own
    float* conv = nullptr;  ///< (conv_channels) the conv's output, SiLU'd
    float* q = nullptr;     ///< (h_k * S)
    float* k = nullptr;     ///< (h_k * S)
    float* v = nullptr;     ///< (h_v * S)
    float* o = nullptr;     ///< (h_v * S) the recurrence's readout
    float* y = nullptr;     ///< (h_v * S) the closing norm's output: the input to `ssm_out.weight`
    float* gate = nullptr;  ///< (h_v) the decay gate
};

/// One GDN decode step, given the projections already computed.
///
///   qkv      (conv_channels) f32  IN:  attn_qkv.weight @ x
///   alpha    (h_v)           f32  IN:  ssm_alpha.weight @ x
///   beta     (h_v)           f32  IN:  ssm_beta.weight @ x   (SIGMOID-ed here: the step wants a fraction)
///   z        (value_dim)     f32  IN:  attn_gate.weight @ x
///
/// `s.y` comes out as the layer's input to `ssm_out.weight`; the caller projects it and adds the residual.
/// `st` carries the state across tokens.  `eps` is the layer's RMS epsilon (1e-6 for the real artifact).
void gdn_layer_step(const GdnParams& p, const float* conv_w, const float* ssm_norm, const float* dt,
                    const float* ssm_a, float* qkv, float* alpha, float* beta, const float* z, GdnState& st,
                    GdnScratch& s, float eps, void* stream);

}  // namespace ik2::qwen4
