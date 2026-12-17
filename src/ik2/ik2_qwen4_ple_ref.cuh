#pragma once
// ik2_qwen4_ple_ref.cuh - the PLE block's arithmetic on the host.
//
// The ground truth for the device path.  Two halves:
///
///   * the n-gram HASH, which is host-only by construction ("ggml has no int64 and no xor",
///     include/strata/kernels/ngram.hpp).  It is also the one place in this model where a wrong bit is
///     silently plausible, so every property is asserted observable here rather than trusted.
///   * the BLOCK, the arithmetic of include/strata/kernels/ple.hpp's header comment, step by step.
#include "ik2_qwen4_ple.cuh"

#include <cmath>
#include <cstring>
#include <vector>

namespace ik2::qwen4::ref {

/// BF16 as raw bits, widened to FP32: a BF16 is the top 16 bits of an FP32.
inline float bf16_to_f32(uint16_t v) {
    uint32_t bits = static_cast<uint32_t>(v) << 16;
    float out;
    std::memcpy(&out, &bits, sizeof out);
    return out;
}

/// FP16 as raw bits, widened to FP32.  The sign and the exponent are copied; the mantissa is shifted up and
/// the implicit bit is restored (a subnormal stays subnormal).
inline float f16_to_f32(uint16_t v) {
    const uint32_t sign = static_cast<uint32_t>(v & 0x8000u) << 16;
    const uint32_t exp = (v >> 10) & 0x1Fu;
    const uint32_t mant = v & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;   // +-0
        } else {
            // A subnormal: renormalise it.
            uint32_t e = 0, m = mant;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                ++e;
            }
            m &= 0x3FFu;
            bits = sign | ((127 - 15 - e) << 23) | (m << 13);
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (mant << 13);   // inf or NaN
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof out);
    return out;
}

/// The hash and the dequant are the engine's own, in strata::kernels: src/ik2/ik2_qwen4_ngram.cpp implements
/// include/strata/kernels/ngram.hpp's declarations, byte for byte.  They are NOT re-implemented here,
/// because a second copy of the hash is a second chance to get the window order or the cut wrong - and
/// every wrong reading of them still produces indices in range.
using strata::kernels::iq4nl_code;
using strata::kernels::iq4nl_dequant_row;
using strata::kernels::ngram_mixed;
using strata::kernels::ngram_rows;
using strata::kernels::ple_artifact_consts;

/// RMS over a row of `n` values, times the weight.  Same shape as strata::kernels::rms_norm_weighted.
inline void rms_norm_inplace(float* x, const float* w, int64_t n, float eps) {
    double sum = 0;
    for (int64_t i = 0; i < n; ++i) sum += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const float inv = 1.0f / std::sqrt(static_cast<float>(sum / static_cast<double>(n)) + eps);
    for (int64_t i = 0; i < n; ++i) x[i] = x[i] * inv * w[i];
}

/// The grouped norm: the residual stack is `hc` STREAMS of n_embd, and each stream is normalised on its own
/// and then scaled by its own gamma.  The stack is row-fastest by channel: element (c, d) is at
/// c * n_embd + d.
inline void grouped_norm(std::vector<float>& x, const float* w, int hc, int n_embd, float eps) {
    for (int c = 0; c < hc; ++c) {
        float* row = x.data() + static_cast<size_t>(c) * n_embd;
        rms_norm_inplace(row, w + static_cast<size_t>(c) * n_embd, n_embd, eps);
    }
}

/// One token of the block.  `emb` is the gathered n-gram embedding (n_embd), `hidden` the residual stack
/// (hc_dim) and `hist_rows` the NG_HIST previous NORMALIZED rows, row-fastest:
/// `hist_rows[row + NG_HIST*channel]`.
///
/// The block does NOT write back to the history: the caller owns that state, and the block stays a pure
/// function of its inputs, which is what makes the chunked-versus-single-shot property testable.
inline void ple_block(const strata::kernels::PleWeights& w, const float* emb, const float* hidden,
                      const float* hist_rows, strata::kernels::PleOut& out, float eps,
                      const strata::kernels::PleGeom& g = strata::kernels::kPleArtifactGeom) {
    const int n_embd = g.n_embd, hc = g.hc, hc_dim = g.hc_dim();

    // key = grouped_norm(ple_key @ emb).  The weight is [n_embd][hc_dim] row-major, w[o*n_embd+i].
    std::vector<float> key(static_cast<size_t>(hc_dim), 0.0f);
    for (int o = 0; o < hc_dim; ++o) {
        const uint16_t* row = w.key_bf16 + static_cast<size_t>(o) * n_embd;
        double acc = 0;
        for (int i = 0; i < n_embd; ++i) acc += static_cast<double>(bf16_to_f32(row[i])) * emb[i];
        key[static_cast<size_t>(o)] = static_cast<float>(acc);
    }
    grouped_norm(key, w.norm_key, hc, n_embd, eps);

    // query = grouped_norm(hidden, ple_norm_query).
    std::vector<float> query(hidden, hidden + hc_dim);
    grouped_norm(query, w.norm_query, hc, n_embd, eps);

    // value = ple_value @ emb.
    std::vector<float> value(static_cast<size_t>(n_embd), 0.0f);
    for (int o = 0; o < n_embd; ++o) {
        const uint16_t* row = w.value_bf16 + static_cast<size_t>(o) * n_embd;
        double acc = 0;
        for (int i = 0; i < n_embd; ++i) acc += static_cast<double>(bf16_to_f32(row[i])) * emb[i];
        value[static_cast<size_t>(o)] = static_cast<float>(acc);
    }

    // s[c] = sum_d(key[c]*query[c]) / sqrt(n_embd), over the c-th stream.
    std::vector<float> gate(static_cast<size_t>(hc), 0.0f);
    for (int c = 0; c < hc; ++c) {
        const float* k = key.data() + static_cast<size_t>(c) * n_embd;
        const float* q = query.data() + static_cast<size_t>(c) * n_embd;
        double acc = 0;
        for (int d = 0; d < n_embd; ++d) acc += static_cast<double>(k[d]) * q[d];
        const float s = static_cast<float>(acc / std::sqrt(static_cast<double>(n_embd)));
        // gate = sigmoid(sign(s) * sqrt(max(|s|, 1e-6))): the SIGNED square root, then the sigmoid.
        const float magnitude = std::sqrt(std::max(std::abs(s), 1e-6f));
        const float signed_mag = s < 0 ? -magnitude : magnitude;
        gate[static_cast<size_t>(c)] = 1.0f / (1.0f + std::exp(-signed_mag));
    }

    // gated = value * gate[c], the value broadcast over the hc streams.
    std::vector<float> gated(static_cast<size_t>(hc_dim), 0.0f);
    for (int c = 0; c < hc; ++c)
        for (int d = 0; d < n_embd; ++d)
            gated[static_cast<size_t>(c) * n_embd + d] = value[static_cast<size_t>(d)] * gate[static_cast<size_t>(c)];

    // normalized = grouped_norm(gated, ple_norm_conv).  THIS IS THE CONV INPUT - not the gated values.
    std::vector<float> normalized = gated;
    grouped_norm(normalized, w.norm_conv, hc, n_embd, eps);

    // conv = sum_k kW[k][c] * padded[hist + t - (kern-1-k)*dil][c].
    //
    // The DILATION is 3, not 1: with kern 4, dil 3 and nhist 9 the four taps read rows 0, 3, 6 and 9 - and
    // row 9 is the NEW row, the only one beyond the history.  That is why no `terms` buffer is built: three
    // taps come from the caller's history and one from `normalized`.
    //
    // The history is ROW-FASTEST WITHIN A CHANNEL: `hist[row + NG_HIST*channel]`, because the conv state is
    // a reshape whose ne0 is the history row.  `hist[row * hc_dim + channel]` reads a transposed state.
    //
    // The weight is GGML-NATIVE: `kW[k + kern*c]`.  The manifest's shape is [4, 10240] with ne0 = 4 fast,
    // and the reference's numpy `kernel[k][c]` is its TRANSPOSE.
    std::vector<float> conv(static_cast<size_t>(hc_dim), 0.0f);
    const int nhist = g.hist();
    for (int k = 0; k < g.conv_kernel; ++k) {
        const int row = nhist - (g.conv_kernel - 1 - k) * g.dil();   // tap 0 reads the FURTHEST back
        for (int c = 0; c < hc_dim; ++c) {
            const uint16_t wv = w.conv1d_f16[static_cast<size_t>(k) + static_cast<size_t>(g.conv_kernel) * c];
            const float v = (row == nhist) ? normalized[static_cast<size_t>(c)]
                                           : hist_rows[static_cast<size_t>(row) + static_cast<size_t>(nhist) * c];
            conv[static_cast<size_t>(c)] += f16_to_f32(wv) * v;
        }
    }

    // The conv's OUTPUT is the silu of the sum (the kernel applies it in the epilogue), and the result is
    // hidden + gated + that.
    std::vector<float> result(static_cast<size_t>(hc_dim), 0.0f);
    for (int c = 0; c < hc_dim; ++c) {
        const float z = conv[static_cast<size_t>(c)];
        const float activated = z / (1.0f + std::exp(-z));
        conv[static_cast<size_t>(c)] = activated;
        result[static_cast<size_t>(c)] = hidden[c] + gated[static_cast<size_t>(c)] + activated;
    }

    if (out.key) std::memcpy(out.key, key.data(), static_cast<size_t>(hc_dim) * sizeof(float));
    if (out.value) std::memcpy(out.value, value.data(), static_cast<size_t>(n_embd) * sizeof(float));
    if (out.gate) std::memcpy(out.gate, gate.data(), static_cast<size_t>(hc) * sizeof(float));
    if (out.gated) std::memcpy(out.gated, gated.data(), static_cast<size_t>(hc_dim) * sizeof(float));
    if (out.normalized) std::memcpy(out.normalized, normalized.data(), static_cast<size_t>(hc_dim) * sizeof(float));
    if (out.conv) std::memcpy(out.conv, conv.data(), static_cast<size_t>(hc_dim) * sizeof(float));
    if (out.result) std::memcpy(out.result, result.data(), static_cast<size_t>(hc_dim) * sizeof(float));
}

/// Advance the history by one token: the rows shift up (the oldest is dropped) and `normalized` is appended
/// as the NEWEST row.
///
/// The layout is `hist[row + NG_HIST*channel]` - the row varies fastest inside each channel - the same one the
/// conv reads.  A channel-slowest layout would read a transposed state.
inline void ple_history_advance(float* hist, const float* normalized,
                                const strata::kernels::PleGeom& g = strata::kernels::kPleArtifactGeom) {
    const int hc_dim = g.hc_dim(), nhist = g.hist();
    for (int c = 0; c < hc_dim; ++c) {
        float* column = hist + static_cast<size_t>(c) * nhist;
        for (int r = 0; r + 1 < nhist; ++r) column[r] = column[r + 1];
        column[nhist - 1] = normalized[c];
    }
}

}  // namespace ik2::qwen4::ref