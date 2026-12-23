#pragma once
// ik2_qwen4_mtp_ref.cuh - the MTP block's arithmetic on the host.
//
// The ground truth for the device path: `mtp_join` and `mtp_draft_forward` here, the same two steps on the
// GPU.  What is checked is the order and which norm goes with which input, not the arithmetic.
#include "ik2_qwen4_mtp.cuh"

#include <cmath>
#include <cstring>
#include <vector>

namespace ik2::qwen4::ref {

/// BF16 as raw bits, widened to FP32.  A BF16 is the top 16 bits of an FP32, so widening is a shift.
inline float bf16_to_f32(uint16_t v) {
    uint32_t bits = static_cast<uint32_t>(v) << 16;
    float out;
    std::memcpy(&out, &bits, sizeof out);
    return out;
}

/// RMS over the row, times the weight.  Same shape as strata::kernels::rms_norm_weighted (include/
/// strata/kernels/elementwise.hpp:82): y = x * rsqrt(mean(x^2) + eps) * w, in place.
inline void rms_norm_inplace(float* x, const float* w, int64_t n, float eps) {
    double sum = 0;
    for (int64_t i = 0; i < n; ++i) sum += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const float inv = 1.0f / std::sqrt(static_cast<float>(sum / static_cast<double>(n)) + eps);
    for (int64_t i = 0; i < n; ++i) x[i] = x[i] * inv * w[i];
}

/// The join of the qwen4exp MTP block, on the host.  THE DEVICE PATH IS THE ONE THAT RUNS; this mirrors it
/// (`ik2_qwen4_mtp.cu`'s `mtp_forward`, `mtp_stack_norm_kernel` + `mtp_concat_kernel`) so a host test can
/// pin the arithmetic without a GPU.
///
/// The reference is llama.cpp's `graph_mtp` (qwen4exp.cpp): the block's input `h` is the WHOLE [hc][n_embd]
/// residual stack, `hnorm` is a gamma over that whole vector and its RMS reduces over ALL of it - not per
/// stream - and the embedding's norm is repeated across the streams.  So the join is PER STREAM:
///
///   e_norm  = rms_norm(embedding, enorm)                         [n_embd], the same for every stream
///   h_norm  = rms_norm(stack, hnorm) over the whole stack        [hc][n_embd]   (one RMS over hc*n_embd)
///   joined  = [e_norm ; h_norm_c] per stream                     [hc][2*n_embd]
///   state   = eh_proj @ joined                                   [hc][n_embd]
///
/// An earlier version of this reference collapsed the stack to its mean before the norm (the single-stream
/// shape): that is a DIFFERENT formula from the one the device and llama.cpp run, so a test built on it
/// checked nothing the engine does.  `hc` is `p.hc`; `h` is `hc*n_embd` floats.
inline bool mtp_join(const MtpWeights& w, const MtpParams& p, const float* e, const float* h, float* joined,
              float* state, float eps) {
    const int64_t n = p.d, hc = p.hc;
    if (!w.eh_proj || !w.enorm || !w.hnorm || !e || !h || !joined || !state) return false;
    if (n <= 0 || hc <= 0 || w.eh_proj_rows != n || w.eh_proj_cols != 2 * n) return false;

    // e_norm: one RMS over the embedding, under enorm; the same for every stream.
    std::vector<float> en(e, e + n);
    rms_norm_inplace(en.data(), w.enorm, n, eps);

    // h_norm: ONE RMS over the WHOLE hc*n stack, under hnorm (a gamma over hc*n), then per stream.
    double ss = 0;
    for (int64_t i = 0; i < hc * n; ++i) ss += static_cast<double>(h[i]) * static_cast<double>(h[i]);
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(hc * n)) + eps);

    // The join per stream: embedding first, then the stream's normed residual.
    std::vector<float> row(static_cast<size_t>(2 * n));
    for (int64_t c = 0; c < hc; ++c) {
        for (int64_t j = 0; j < n; ++j) {
            row[j] = en[j];
            row[n + j] = h[c * n + j] * inv * w.hnorm[c * n + j];
        }
        for (int64_t r = 0; r < n; ++r) {
            const uint16_t* prow = w.eh_proj + r * w.eh_proj_cols;
            double acc = 0;
            for (int64_t k = 0; k < 2 * n; ++k) acc += static_cast<double>(bf16_to_f32(prow[k])) * row[k];
            state[c * n + r] = static_cast<float>(acc);
        }
        for (int64_t j = 0; j < 2 * n; ++j) joined[c * 2 * n + j] = row[j];
    }
    return true;
}

/// How many tokens ahead the block drafts.  The block gives one token per call; a deeper draft needs the
/// block to run again on its own output, which is a loop rather than a formula.  Zero means "off".
int mtp_draft_depth(int want) { return want <= 0 ? 0 : (want > 1 ? 1 : want); }

/// The logits of a draft, under the shared head norm.  `hidden` is the block's output for the last token
/// and `head` the [vocab][d] output matrix the block shares with the target.
void mtp_logits(const MtpWeights& w, int64_t d, const float* hidden, const float* head, int64_t vocab,
                float eps, float* logits) {
    std::vector<float> x(hidden, hidden + d);
    rms_norm_inplace(x.data(), w.shared_head_norm, d, eps);
    for (int64_t v = 0; v < vocab; ++v) {
        const float* row = head + v * d;
        double acc = 0;
        for (int64_t c = 0; c < d; ++c) acc += static_cast<double>(row[c]) * x[c];
        logits[v] = static_cast<float>(acc);
    }
}

}  // namespace ik2::qwen4::ref