// src/ik2/ik2_qwen4_gdn_ref.cuh - the GDN (gated delta-net) layer of the qwen4exp path, as a HOST REFERENCE.
//
// The device kernels of this layer live in src/kernels/cuda/gdn.cu (brought in from the engine tree) and the
// Strata headers declare their contract: strata/kernels/gdn.hpp, native_gdn.hpp.  What lives HERE is the same
// arithmetic in plain C++, so the layer's semantics can be pinned by a test that needs no GPU: it is the ground
// truth the CUDA is checked against, and the place a reader can see the whole layer in one screen.
//
// (The device half's interface is src/ik2/ik2_qwen4_gdn.cuh; this file is the reference, not the interface.)
//
// THE LAYER, in the order `ref/gdn.py::gdn_decode` gives it (and the order `strata/core/layer.cpp::gdn_layer`
// runs it in):
//
//     qkv  = attn_qkv.weight @ x          (2*h_k*S + h_v*S values: q | k | v)
//     conv -> SiLU                         (SiLU on the WHOLE conv output, BEFORE the q|k|v split)
//     q,k  = l2_norm                       (v is NOT normalised)
//     q    = q / sqrt(S)                   (the 1/sqrt(S) is AFTER the norm, and on q ONLY)
//     beta = sigmoid(ssm_beta.weight @ x)
//     gate = softplus(ssm_alpha.weight @ x + dt) * ssm_a
//     o    = step(state, q, k, v, gate, beta)
//     z    = attn_gate.weight @ x
//     y    = rms_norm(o) * ssm_norm * sigmoid(z)
//     out  = ssm_out.weight @ y
//
// FOUR THINGS IN THAT ORDER ARE EASY TO READ PAST, and each one produces a plausible number:
//
//   * SiLU is applied BEFORE the split, to the whole conv output.  Applying it only to q and k, or after the
//     reshape, is the same arithmetic on different data.
//   * v is NOT normalised: the l2_norm runs on q and k only - two runs of h_k heads, not the h_v of v.
//   * the 1/sqrt(S) goes on q alone, AFTER the norm.  The reference applies it in different places in the two
//     llama.cpp paths, so the caller owns it.
//   * the output gate is a SIGMOID, not a SiLU: qwen3.5 used SiLU and this artifact does not.
//
// THE STATE LAYOUT is (S, h_v, S) = (i, h, j), NOT the reference's (S, S, h_v): for a fixed i a warp walking
// consecutive j then reads CONTIGUOUS memory.  The two layouts index the same three numbers, so a mix-up is
// silent - hence the index arithmetic is spelled out below instead of hidden behind a helper.
//
//     state[(i * h_v + h) * S + j]
//
// THE CONV STATE is channel-major: `conv_state[c * (d_conv - 1) + i]` is channel c's tap i, oldest first.
//
// THE HEAD PAIRING is `h % h_k` (MODULO), not `h / (h_v / h_k)` (INTERLEAVE).  The engine's own header pins
// this (`strata/kernels/gdn_pairing.hpp` carries the switch, and the grouped form is only enabled for the
// q4lite target, not for the GGUF path).  Both conventions produce a well-formed result, so a test that only
// checked "the output is finite" would pass either.
//
// THE NORMS ACCUMULATE IN DOUBLE, because `ref/gdn.py` computes them in float64 and then casts: matching its
// precision is part of transcribing it.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace ik2::qwen4::gdn {

/// The geometry of one GDN layer.  The real artifact (Qwen4-35B-A3B): S = 128, h_k = 16, h_v = 48, d_conv = 4.
struct Geometry {
    int64_t S = 0;       ///< the head dim, and the state's contracted axis
    int64_t h_k = 0;     ///< key/query heads: q and k are (h_k, S)
    int64_t h_v = 0;     ///< value heads: v, z and o are (h_v, S); h_v must be a multiple of h_k
    int64_t d_conv = 0;  ///< the causal conv's taps (4)

    int64_t qk_width() const { return h_k * S; }                       ///< the width of q, and of k
    int64_t conv_channels() const { return 2 * h_k * S + h_v * S; }    ///< the qkv projection's output
    int64_t value_dim() const { return h_v * S; }                      ///< v's width, and z's
};

/// Which q/k head serves value head `head`.  MODULO - see the header.
inline int64_t q_head_index(int64_t head, const Geometry& g) { return head % g.h_k; }

// ---- the elementwise pieces, each one exactly what the device kernel computes

/// `softplus(x) = log1p(exp(x))`, with the large-x branch that avoids overflow (ggml_compute_softplus_f32).
inline float softplus(float x) { return x > 20.0f ? x : std::log1pf(std::expf(x)); }

/// `sigmoid(x) = 1 / (1 + exp(-x))`.
inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

/// SiLU, in place over `n` values: `x * sigmoid(x)`.
inline void silu_inplace(float* x, int64_t n) {
    for (int64_t i = 0; i < n; ++i) x[i] = x[i] * sigmoid(x[i]);
}

/// `x / sqrt(sum(x^2) + eps)` over the LAST axis of a (rows, cols) buffer, in place.
///
/// The `+ eps` is an absolute floor on the SQUARED NORM, not on the mean - the sum is formed first and there is
/// NO division by the width.  The plausible wrong reading (`x / sqrt(mean(x^2) + eps)`) differs by sqrt(cols).
inline void l2_norm_inplace(float* x, int64_t rows, int64_t cols, float eps) {
    for (int64_t r = 0; r < rows; ++r) {
        float* row = x + r * cols;
        // the sum is accumulated in DOUBLE, as `ref/gdn.py` does (it computes this one in float64 and then
        // casts), so matching its precision is part of transcribing it
        double sum = 0.0;
        for (int64_t c = 0; c < cols; ++c) sum += (double) row[c] * (double) row[c];
        const float inv = (float) (1.0 / std::sqrt(sum + (double) eps));
        for (int64_t c = 0; c < cols; ++c) row[c] *= inv;
    }
}

/// `x *= s`, in place.
inline void scale_inplace(float* x, int64_t n, float s) {
    for (int64_t i = 0; i < n; ++i) x[i] *= s;
}

/// `gate[h] = softplus(alpha[h] + dt[h]) * ssm_a[h]`.
inline void gate_from_alpha(const float* alpha, const float* dt, const float* ssm_a, float* gate, int64_t h_v) {
    for (int64_t h = 0; h < h_v; ++h) gate[h] = softplus(alpha[h] + dt[h]) * ssm_a[h];
}

/// `beta[h] = sigmoid(beta[h])`, in place.  The step's contract is `d = (v - sk) * beta`, so what reaches the
/// recurrence has to be a FRACTION: passing the raw projection leaves the write strength unbounded and signed.
inline void beta_gate_inplace(float* beta, int64_t h_v) {
    for (int64_t h = 0; h < h_v; ++h) beta[h] = sigmoid(beta[h]);
}

/// `y[h][j] = rms_norm(o[h]) * ssm_norm[j] * sigmoid(z[h][j])`, with the rms over the LAST axis (one rms per
/// head row, not over the whole (h_v, S)) and SIGMOID - not SiLU - on z.
inline void out_norm(const float* o, const float* z, const float* ssm_norm, float* y, int64_t h_v, int64_t S,
                     float eps) {
    for (int64_t h = 0; h < h_v; ++h) {
        const float* orow = o + h * S;
        const float* zrow = z + h * S;
        float* yrow = y + h * S;
        double sum = 0.0;   // in DOUBLE, like the device kernel
        for (int64_t j = 0; j < S; ++j) sum += (double) orow[j] * (double) orow[j];
        const float inv = (float) (1.0 / std::sqrt(sum / (double) S + (double) eps));
        for (int64_t j = 0; j < S; ++j) yrow[j] = orow[j] * inv * ssm_norm[j] * sigmoid(zrow[j]);
    }
}

// ---- the conv, in the GGML-NATIVE weight layout

/// `out[c] = sum_{i<d_conv} inp[i][c] * kW[c*d_conv + i]`, with `inp = [conv_state | x]`.
///
/// THE CONV STATE IS CHANNEL-MAJOR: `conv_state[c * (d_conv - 1) + i]` is channel c's tap i, so one channel's
/// taps are CONTIGUOUS.  The old columns live there OLDEST FIRST, and the state slides: the oldest tap falls off
/// and the new column lands in the LAST tap.
///
/// The weight's layout is the GGML one: `kW[c*d_conv + i]` is tap i of channel c (ne0 = d_conv is the FAST axis),
/// NOT the reference's row-major (d_conv, channels).
inline void conv_step(float* conv_state, const float* x, const float* kW, float* out, int64_t channels,
                       int64_t d_conv) {
    for (int64_t c = 0; c < channels; ++c) {
        const int64_t base = c * (d_conv - 1);
        float acc = 0.0f;
        for (int64_t i = 0; i < d_conv - 1; ++i) acc += conv_state[base + i] * kW[c * d_conv + i];
        acc += x[c] * kW[c * d_conv + (d_conv - 1)];
        out[c] = acc;
    }
    // slide: drop the oldest tap, append the newest
    for (int64_t c = 0; c < channels; ++c) {
        const int64_t base = c * (d_conv - 1);
        for (int64_t i = 0; i + 1 < d_conv - 1; ++i) conv_state[base + i] = conv_state[base + i + 1];
        conv_state[base + (d_conv - 2)] = x[c];
    }
}

// ---- the recurrence

/// One step of the delta rule, IN PLACE on the state.
///
///   state (S, h_v, S) f32, j fastest: state[(i * h_v + h) * S + j]
///   q, k  (h_k, S)  already L2-normalised, and q ALREADY SCALED by 1/sqrt(S)
///   v     (h_v, S)
///   gate  (h_v,)   the PRE-exp value; dec = exp(gate)
///   beta  (h_v,)   already a sigmoid
///   o     (h_v, S)
///
/// Every line touches ONLY the (j, h) column, so one thread can own a column for the whole step and no barrier
/// is needed anywhere in the recurrence.  The decay is applied BEFORE the rank-1 update, and the readout uses
/// the UPDATED state.
inline void step(float* state, const float* q, const float* k, const float* v, const float* gate, const float* beta,
                 float* o, const Geometry& g) {
    const int64_t S = g.S, h_v = g.h_v;
    for (int64_t h = 0; h < h_v; ++h) {
        const int64_t src = q_head_index(h, g);
        const float dec = std::exp(gate[h]);
        const float b = beta[h];
        for (int64_t j = 0; j < S; ++j) {
            float* col = state + h * S + j;              // j fastest within (i, h)
            const int64_t stride = h_v * S;
            // pass 1: decay the state and contract it against k
            float sk = 0.0f;
            for (int64_t i = 0; i < S; ++i) {
                const float s = col[(size_t) i * stride] * dec;
                col[(size_t) i * stride] = s;
                sk += s * k[src * S + i];
            }
            const float d = (v[h * S + j] - sk) * b;
            // pass 2: the rank-1 update, then read out against q with the UPDATED state
            float dot = 0.0f;
            for (int64_t i = 0; i < S; ++i) {
                const float s = col[(size_t) i * stride] + k[src * S + i] * d;
                col[(size_t) i * stride] = s;
                dot += s * q[src * S + i];
            }
            o[h * S + j] = dot;
        }
    }
}

// ---- the layer, end to end, in one place

/// The buffers one GDN layer's decode step needs.  Everything is f32 except the conv's weight, which the GGUF
/// holds as f32 too (the conv kernel and the two norms are F32 source types in the engine's loader).
struct LayerWeights {
    const float* conv_kernel = nullptr;  ///< (conv_channels, d_conv), GGML-native: kW[c*d_conv + i]
    const float* ssm_norm = nullptr;     ///< (S,) the closing norm's per-dimension weight
    const float* dt = nullptr;           ///< (h_v,) the per-head time step
    const float* ssm_a = nullptr;        ///< (h_v,) the per-head scale
};

/// The scratch one GDN decode step needs, carved once by the caller (sizes are functions of the geometry).
struct Scratch {
    float* conv = nullptr;  ///< (conv_channels) the conv's output, SiLU'd
    float* q = nullptr;     ///< (qk_width)
    float* k = nullptr;     ///< (qk_width)
    float* v = nullptr;     ///< (value_dim)
    float* o = nullptr;     ///< (value_dim) the recurrence's readout
    float* y = nullptr;     ///< (value_dim) the closing norm's output: the input to `ssm_out.weight`
    float* gate = nullptr;  ///< (h_v) the decay gate
};

/// One GDN decode step, given the projections already computed.
///
///   qkv      (conv_channels)   attn_qkv.weight @ x
///   alpha    (h_v)       ssm_alpha.weight @ x
///   beta     (h_v)       ssm_beta.weight @ x   (SIGMOID-ed in place: the step wants a fraction)
///   z        (value_dim)  attn_gate.weight @ x
///
/// `state` and `conv_state` are carried across tokens by the caller.  `s.y` comes out as the layer's input to
/// `ssm_out.weight`; the caller projects it and adds the residual.
inline void decode_step(float* state, float* conv_state, const LayerWeights& w, const Geometry& g, float* qkv,
                         float* alpha, float* beta, const float* z, float eps, Scratch& s) {
    const int64_t C = g.conv_channels();
    const int64_t qk = g.qk_width();

    // 1. the conv, then SiLU on the WHOLE output - before the split
    conv_step(conv_state, qkv, w.conv_kernel, s.conv, C, g.d_conv);
    silu_inplace(s.conv, C);

    // 2. the split is a reshape of the same buffer: q at [0, qk), k at [qk, 2qk), v at [2qk, C)
    for (int64_t i = 0; i < qk; ++i) s.q[i] = s.conv[i];
    for (int64_t i = 0; i < qk; ++i) s.k[i] = s.conv[qk + i];
    for (int64_t i = 0; i < g.value_dim(); ++i) s.v[i] = s.conv[2 * qk + i];

    // 3. q and k are normalised; v is NOT
    l2_norm_inplace(s.q, g.h_k, g.S, eps);
    l2_norm_inplace(s.k, g.h_k, g.S, eps);

    // 4. the recurrence needs a 1/sqrt(S) beyond the normalisation, and on q ONLY
    scale_inplace(s.q, qk, 1.0f / std::sqrt((float) g.S));

    // 5. beta and the gate
    beta_gate_inplace(beta, g.h_v);
    gate_from_alpha(alpha, w.dt, w.ssm_a, s.gate, g.h_v);

    // 6. the step, then the closing norm
    step(state, s.q, s.k, s.v, s.gate, beta, s.o, g);
    out_norm(s.o, z, w.ssm_norm, s.y, g.h_v, g.S, eps);
}

}  // namespace ik2::qwen4::gdn
