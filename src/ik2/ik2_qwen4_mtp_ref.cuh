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

/// The join: normalise each input, concatenate, project.
///
/// `joined` is [2d] - the embedding first, the previous hidden second - and `state` is [d].  The two inputs
/// are read as `hc` wide each, which is what the block's norm weights are sized for; when the geometry has
/// d != hc the caller passes d-wide rows and hc-sized weights, which the engine does not do.
bool mtp_join(const MtpWeights& w, const MtpParams& p, const float* e, const float* h, float* joined,
              float* state, float eps) {
    if (!w.eh_proj || !w.enorm || !w.hnorm || !e || !h || !joined || !state) return false;
    if (p.d <= 0 || w.eh_proj_rows != p.d || w.eh_proj_cols != 2 * p.d) return false;

    std::vector<float> en(e, e + p.d), hn(h, h + p.d);
    rms_norm_inplace(en.data(), w.enorm, p.d, eps);
    rms_norm_inplace(hn.data(), w.hnorm, p.d, eps);

    // The join: embedding first.  A transposed reading would interleave the two halves channel by channel.
    std::memcpy(joined, en.data(), static_cast<size_t>(p.d) * sizeof(float));
    std::memcpy(joined + p.d, hn.data(), static_cast<size_t>(p.d) * sizeof(float));

    // The weight is BF16; widening it once here is what the device kernel does per product.
    for (int64_t r = 0; r < p.d; ++r) {
        const uint16_t* row = w.eh_proj + r * w.eh_proj_cols;
        double acc = 0;
        for (int64_t c = 0; c < w.eh_proj_cols; ++c)
            acc += static_cast<double>(bf16_to_f32(row[c])) * joined[c];
        state[r] = static_cast<float>(acc);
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