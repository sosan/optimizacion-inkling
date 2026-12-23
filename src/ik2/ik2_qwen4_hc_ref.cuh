// src/ik2/ik2_qwen4_hc_ref.cuh - the gated residual (hyper-connection) `gr_read` / `gr_write`, as a HOST
// REFERENCE.
//
// The device kernels live in src/kernels/cuda/gr.cu and their contract is strata/kernels/gr.hpp.  What lives
// HERE is the same arithmetic in plain C++, so the hyper-connection's semantics can be pinned by a test that
// needs no GPU.  Every other qwen4 subsystem has such a reference (gdn, qsa, moe, mtp, ple, proj, prefill);
// this one did not, and it is the one that touches EVERY layer TWICE - once around the token mixer, once
// around the MoE - so a silent error here poisons the whole model with numbers that look plausible.
//
// The residual is a STACK of `hc` streams, each `n_embd` wide.  `gr_read` collapses the stack to the one
// vector the mixer consumes and produces a per-stream injection; `gr_write` puts the mixer's output back into
// every stream, weighted per stream.
//
// THE ARITHMETIC, exactly as `src/kernels/cuda/gr.cu` runs it (and as llama.cpp's qwen4exp graph builds it):
//
//   gr_read(R, w_norm, w_down, w_up, w_inject):
//     for each stream c:  xn[c] = rms_norm(R[c], w_norm[c], eps)        // PER-STREAM RMS over n_embd
//     lo[k] = silu( (w_down[k] . xn) / hc )   for k < hc_lr             // the /hc is INSIDE the silu
//     inject[c] = w_inject[c] . xn           when w_inject != null     // per stream, from the STACK
//     mixed[d] = mean_c( xn[c][d] * 2*sigmoid(w_up[c][d] . lo) )       // the gate centred on 1
//
//   gr_write(R, block_out, inject):
//     R_out[c][d] = R[c][d] + block_out[d] * 2*sigmoid(inject[c] / hc)  // the block added to EVERY stream
//
// THE `2*sigmoid` IS WHAT CENTRES THE GATE ON 1: a zero injection is a plain residual add.  The block output
// is added to EVERY stream identically; only the weight is per-stream.  `mixed` is the mean over streams of
// the gated activations, and it is the ONE vector the mixer reads - so a model without hc and a model with hc
// run the same mixer, and the difference is entirely in this file.
//
// WEIGHTS: `w_norm` is F32 [hc][n_embd]; `w_down` is [hc_lr][hc*n_embd] (hc_dim = hc*n_embd); `w_up` is
// [hc*n_embd][hc_lr]; `w_inject` is [hc][hc*n_embd].  Here they are plain F32 arrays; the device keeps the
// small projections as BF16 bits (which is why its `xn`/`lo` are BF16-rounded in the default contract) - the
// REFERENCE is the FP32 contract, and the test compares against the FP32 device path.
#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

namespace ik2::qwen4::hc {

/// silu(x) = x * sigmoid(x).  The device's `silu_f`.
inline float silu(float x) { return x / (1.0f + std::exp(-x)); }

/// sigmoid(x) = 1 / (1 + exp(-x)).  The device's `sigmoid_f`.
inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

/// One stream's RMS norm over `n` values: `out[d] = in[d] * rsqrt(mean(in^2) + eps) * gamma[d]`.
/// (The gamma is the file's own, already folded to `1 + w` by the converter - never re-added here.)
inline void rms_norm_stream(const float* in, const float* gamma, float eps, int n, float* out) {
    float ss = 0.0f;
    for (int d = 0; d < n; ++d) ss += in[d] * in[d];
    const float rs = 1.0f / std::sqrt(ss / (float) n + eps);
    for (int d = 0; d < n; ++d) out[d] = in[d] * rs * gamma[d];
}

/// `gr_read`, the whole call, in F32.  `R` is [hc][n_embd]; `mixed` [n_embd]; `inject` [hc] (written only
/// when `w_inject != nullptr`, matching the device, where the final mixer passes null and leaves it alone).
///
/// `w_down` is laid out [hc_lr][hc*n_embd] (row k is the k-th down row), `w_up` [hc*n_embd][hc_lr] (row
/// c*n_embd + d is stream c's up row for column d), `w_inject` [hc][hc*n_embd].
inline void gr_read(const float* R, const float* w_norm, const float* w_down, const float* w_up,
                    const float* w_inject, float eps, int n_embd, int hc, int hc_lr, float* mixed,
                    float* inject) {
    const int hc_dim = hc * n_embd;
    std::vector<float> xn((size_t) hc_dim), lo((size_t) hc_lr), gated((size_t) hc_dim);
    // the per-stream norm, into the stack-shaped `xn`
    for (int c = 0; c < hc; ++c)
        rms_norm_stream(R + (size_t) c * n_embd, w_norm + (size_t) c * n_embd, eps, n_embd,
                        xn.data() + (size_t) c * n_embd);
    // lo[k] = silu((w_down[k] . xn) / hc)
    for (int k = 0; k < hc_lr; ++k) {
        const float* row = w_down + (size_t) k * hc_dim;
        float acc = 0.0f;
        for (int i = 0; i < hc_dim; ++i) acc += row[i] * xn[i];
        lo[(size_t) k] = silu(acc / (float) hc);
    }
    // inject[c] = w_inject[c] . xn  (per stream, from the STACK)
    if (w_inject) {
        for (int c = 0; c < hc; ++c) {
            const float* row = w_inject + (size_t) c * hc_dim;
            float acc = 0.0f;
            for (int i = 0; i < hc_dim; ++i) acc += row[i] * xn[i];
            inject[c] = acc;
        }
    }
    // gated[c][d] = xn[c][d] * 2*sigmoid(w_up[c*n+d] . lo);  mixed[d] = mean_c gated[c][d]
    for (int c = 0; c < hc; ++c)
        for (int d = 0; d < n_embd; ++d) {
            const int i = c * n_embd + d;
            const float* row = w_up + (size_t) i * hc_lr;
            float acc = 0.0f;
            for (int k = 0; k < hc_lr; ++k) acc += row[k] * lo[(size_t) k];
            gated[(size_t) i] = xn[(size_t) i] * (2.0f * sigmoid(acc));
        }
    for (int d = 0; d < n_embd; ++d) {
        float m = 0.0f;
        for (int c = 0; c < hc; ++c) m += gated[(size_t) (c * n_embd + d)];
        mixed[d] = m / (float) hc;
    }
}

/// `gr_write`: `R_out[c][d] = R[c][d] + block_out[d] * 2*sigmoid(inject[c] / hc)`, every stream, same block.
inline void gr_write(const float* R, const float* block_out, const float* inject, int n_embd, int hc,
                     float* R_out) {
    for (int c = 0; c < hc; ++c) {
        const float w = 2.0f * sigmoid(inject[c] / (float) hc);
        for (int d = 0; d < n_embd; ++d)
            R_out[(size_t) (c * n_embd + d)] = R[(size_t) (c * n_embd + d)] + block_out[d] * w;
    }
}

} // namespace ik2::qwen4::hc
