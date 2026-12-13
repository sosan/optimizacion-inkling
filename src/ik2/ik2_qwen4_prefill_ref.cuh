#pragma once
// ik2_qwen4_prefill_ref.cuh - the prefill's arithmetic on the host.
//
// The ground truth for the device path: the same four steps as src/ik2/ik2_qwen4_prefill.cuh, in plain C++,
// so a test with no GPU can pin the semantics.  It is also where a reader can see the whole prompt path in
// one screen.
//
// The three things that are easy to read past, and each produces a plausible number:
//
//   * the conv's SiLU is on the WHOLE conv output, before the q|k|v split;
//   * the L2 norm runs on the q and k heads only - the v heads are not normalised;
//   * the q and k heads pair with the value head by MODULO, not by interleaving.
#include "ik2_qwen4_prefill.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace ik2::qwen4::ref {

/// The softplus the engine uses, saturated so exp cannot overflow.
inline float softplus_sat(float v) { return v > 20.0f ? v : std::log1p(std::exp(v)); }

/// The gates and the betas.
inline void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T,
                      int64_t h_v) {
    for (int64_t t = 0; t < T; ++t)
        for (int64_t h = 0; h < h_v; ++h) {
            const float v = ab[t * 2 * h_v + h] + dt[h];
            gate[t * h_v + h] = softplus_sat(v) * ssm_a[h];
            beta[t * h_v + h] = 1.0f / (1.0f + std::exp(-ab[t * 2 * h_v + h_v + h]));
        }
}

/// The 4-tap causal conv with SiLU, over the chunk.  The history is updated in place.
inline void gdn_conv(float* hist, const float* qkv, const float* conv_w, float* h, int64_t T, int64_t c) {
    for (int64_t ch = 0; ch < c; ++ch) {
        float v0 = hist[ch * 3 + 0], v1 = hist[ch * 3 + 1], v2 = hist[ch * 3 + 2];
        const float w0 = conv_w[ch * 4 + 0], w1 = conv_w[ch * 4 + 1];
        const float w2 = conv_w[ch * 4 + 2], w3 = conv_w[ch * 4 + 3];
        for (int64_t t = 0; t < T; ++t) {
            const float x = qkv[t * c + ch];
            const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
            h[t * c + ch] = s / (1.0f + std::exp(-s));   // the SiLU, on the WHOLE conv output
            v0 = v1;
            v1 = v2;
            v2 = x;
        }
        hist[ch * 3 + 0] = v0;
        hist[ch * 3 + 1] = v1;
        hist[ch * 3 + 2] = v2;
    }
}

/// The L2 norm of the q and k heads.  The v heads are not normalised.
inline void gdn_l2(float* h, int64_t T, const GdnChunkGeom& g, float eps) {
    const int64_t heads = 2 * g.h_k;
    for (int64_t t = 0; t < T; ++t)
        for (int64_t head = 0; head < heads; ++head) {
            float* row = h + t * g.c + head * g.s;
            double sum = 0;
            for (int64_t i = 0; i < g.s; ++i) sum += static_cast<double>(row[i]) * row[i];
            const float inv = 1.0f / std::sqrt(static_cast<float>(sum) + eps);
            for (int64_t i = 0; i < g.s; ++i) row[i] = row[i] * inv;
        }
}

/// The recurrence, token by token.  The state is (S, HV, S) with j fastest.
inline void gdn_recurrence(float* state, const float* h, const float* gate, const float* beta, float* oc,
                           int64_t T, const GdnChunkGeom& g) {
    const int64_t hk = g.h_k, hv = g.h_v, s = g.s;
    for (int64_t t = 0; t < T; ++t) {
        const float* ht = h + t * g.c;
        for (int64_t head = 0; head < hv; ++head) {
            const int64_t qh = head % hk;   // MODULO, not interleaving
            const float* sq = ht + qh * s;
            const float* sk = ht + hk * s + qh * s;
            const float* sv = ht + 2 * hk * s + head * s;
            const float decay = std::exp(gate[t * hv + head]);
            const float b = beta[t * hv + head];
            for (int64_t j = 0; j < s; ++j) {
                // The column of the state: rows i, column j.
                float* col = state + (0 * hv + head) * s + j;
                double kv = 0;
                for (int64_t i = 0; i < s; ++i) kv += static_cast<double>(col[i * hv * s]) * sk[i];
                const float delta = (sv[j] - decay * static_cast<float>(kv)) * b;
                double o = 0;
                for (int64_t i = 0; i < s; ++i) {
                    const float w = static_cast<float>(decay * col[i * hv * s] + sk[i] * delta);
                    col[i * hv * s] = w;
                    o += static_cast<double>(w) * sq[i];
                }
                oc[t * hv * s + head * s + j] = static_cast<float>(o) / std::sqrt(static_cast<float>(s));
            }
        }
    }
}

/// The router: softmax over all the experts, the top `top_k`, and the weights renormalised over them.
/// The ties go to the LOWER id.
inline void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, int top_k) {
    std::vector<float> probs(static_cast<size_t>(n_expert));
    for (int64_t t = 0; t < T; ++t) {
        const float* lg = logits + t * n_expert;
        float mx = -INFINITY;
        for (int64_t e = 0; e < n_expert; ++e) mx = std::max(mx, lg[e]);
        double sum = 0;
        for (int64_t e = 0; e < n_expert; ++e) {
            probs[static_cast<size_t>(e)] = std::exp(lg[e] - mx);
            sum += probs[static_cast<size_t>(e)];
        }
        const float rcp = static_cast<float>(1.0 / sum);
        for (int64_t e = 0; e < n_expert; ++e) probs[static_cast<size_t>(e)] *= rcp;

        // The selection: the best `top_k`, ties to the lower id.
        std::vector<int32_t> order(static_cast<size_t>(n_expert));
        for (int64_t e = 0; e < n_expert; ++e) order[static_cast<size_t>(e)] = static_cast<int32_t>(e);
        std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            if (probs[static_cast<size_t>(a)] != probs[static_cast<size_t>(b)])
                return probs[static_cast<size_t>(a)] > probs[static_cast<size_t>(b)];
            return a < b;   // the ties go to the LOWER id
        });

        double selected = 0;
        for (int k = 0; k < top_k && k < static_cast<int>(n_expert); ++k)
            selected += probs[static_cast<size_t>(order[static_cast<size_t>(k)])];
        const float norm = selected > 0 ? static_cast<float>(1.0 / selected) : 0.0f;
        for (int k = 0; k < top_k; ++k) {
            if (k >= static_cast<int>(n_expert)) break;
            const int32_t e = order[static_cast<size_t>(k)];
            ids[t * top_k + k] = e;
            weights[t * top_k + k] = probs[static_cast<size_t>(e)] * norm;
        }
    }
}

}  // namespace ik2::qwen4::ref