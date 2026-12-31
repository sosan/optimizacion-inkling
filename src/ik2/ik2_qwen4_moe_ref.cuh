// src/ik2/ik2_qwen4_moe_ref.cuh - the qwen4exp MoE block's ROUTER and SHARED EXPERT, as a HOST REFERENCE.
//
// The device half lives in src/ik2/ik2_qwen4_moe.cu and runs on the Strata kernels (router_top10.hpp,
// shared_expert.hpp).  What lives HERE is the same arithmetic in plain C++, so the routing's semantics can be
// pinned by a test that needs no GPU.
//
// THE ROUTER is `ref/moe.py::router`:
//
//     p        = softmax(logits)          over ALL the experts, not over the selected ones
//     ids      = the top-k of p, by (p DESC, index ASC) - a tie keeps the LOWER index
//     w        = gather(p, ids)
//     w       /= max(sum(w), 2**-14)      ggml's lower clamp, on the renormalisation
//
// TWO THINGS THAT ARE EASY TO GET WRONG:
//
//   * THE SOFTMAX IS OVER ALL THE EXPERTS.  Normalising over the selected k instead gives the same ordering
//     and different weights, and the difference is a scale on the expert outputs.
//   * THE TIE RULE IS THE LOWER INDEX.  With 256 experts and a softmax, ties are rare but not impossible -
//     and the reference's tie rule is what makes the selection a total order.
//
// THE EXPONENTIALS AND THE SUMS ARE IN DOUBLE, and the probability is cast to float ONCE, with a float
// reciprocal: `p[e] = (float)(exp((double)l[e] - (double)mx) * (float)(1.0/sum))`.  The expression is
// bit-identical to the kernel's, which is why it is written out here instead of being simplified into
// `expf(logit)/sum`.
//
// THE SHARED EXPERT is a separate path whose result is ADDED to the routed output, not weighted against it:
//
//     h = silu(x @ gate_shexp.T) * (x @ up_shexp.T)
//     h = h @ down_shexp.T
//     g = sigmoid(x @ gate_inp_shexp)          ONE SCALAR per token, and it is BF16
//     out = h * g
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

namespace ik2::qwen4::moe {

/// ggml's lower clamp on the renormalisation: 2**-14.
constexpr double kWeightClamp = 6.103515625e-05;

/// The router: `logits` (n_expert) f32 -> the top-k ids and their renormalised weights.
inline void route(const float* logits, int64_t n_expert, int64_t k, std::vector<int32_t>& ids,
                  std::vector<float>& weights) {
    ids.clear();
    weights.clear();
    ids.reserve((size_t) k);
    weights.reserve((size_t) k);
    if (k <= 0 || n_expert <= 0) return;
    if (k > n_expert) k = n_expert;

    // THE SOFTMAX OVER ALL THE EXPERTS, in the kernel's arithmetic.
    //
    // A NON-FINITE LOGIT IS -INFINITY, NOT ITSELF (the kernel's `router_logit`).  Without it, `exp(l[e] - mx)`
    // is NaN for a NaN `l[e]`, the NaN spreads to the whole row (the sum is NaN, the reciprocal is NaN, and
    // every weight comes out NaN), and the selection then finds no expert with a probability above
    // -infinity: it writes NO id and NO weight, and the caller's buffer keeps whatever the PREVIOUS layer
    // left in it.  One bad logit in one layer, and every layer after it routes garbage.
    //
    // For a FINITE logit this is the identity, so a healthy row's arithmetic is bit-identical to what it was.
    std::vector<float> lg((size_t) n_expert);
    for (int64_t e = 0; e < n_expert; ++e) {
        const float v = logits[e];
        lg[(size_t) e] = std::isfinite(v) ? v : -INFINITY;
    }
    float mx = lg[0];
    for (int64_t e = 1; e < n_expert; ++e) mx = lg[(size_t) e] > mx ? lg[(size_t) e] : mx;
    // WITHOUT A FINITE LOGIT THERE IS NO DISTRIBUTION: the max is -infinity and `exp(-inf - (-inf))` is NaN.
    // A max of zero leaves the exponentials at zero and the row's weights at zero.
    if (!std::isfinite(mx)) mx = 0.0f;
    std::vector<double> ex((size_t) n_expert);
    double sum = 0.0;
    for (int64_t e = 0; e < n_expert; ++e) {
        ex[(size_t) e] = std::exp((double) lg[(size_t) e] - (double) mx);
        sum += ex[(size_t) e];   // ascending, on one thread
    }
    // A SUM OF ZERO IS NOT A RECIPROCAL: 1/0 is infinite, and `0 * inf` is NaN - which is what poisoned the
    // weights.  With an inverse of zero the weights come out zero: the row does not contribute.
    const float inv = (sum > 0.0 && std::isfinite(sum)) ? (float) (1.0 / sum) : 0.0f;
    std::vector<float> p((size_t) n_expert);
    for (int64_t e = 0; e < n_expert; ++e) p[(size_t) e] = (float) (ex[(size_t) e] * inv);

    // the selection, by rank: the largest p, and a tie keeps the LOWER index.
    std::vector<char> taken((size_t) n_expert, 0);
    for (int64_t i = 0; i < k; ++i) {
        int64_t best = -1;
        float best_p = 0.0f;
        for (int64_t e = 0; e < n_expert; ++e) {
            if (taken[(size_t) e]) continue;
            if (best < 0 || p[(size_t) e] > best_p) {
                best = e;
                best_p = p[(size_t) e];
            }
        }
        taken[(size_t) best] = 1;
        ids.push_back((int32_t) best);
        weights.push_back(best_p);
    }

    // the renormalisation, with ggml's lower clamp.  The sum is in double, in SELECTION order.
    double s = 0.0;
    for (int64_t i = 0; i < k; ++i) s += (double) weights[(size_t) i];
    const double sc = s > kWeightClamp ? s : kWeightClamp;
    for (int64_t i = 0; i < k; ++i) weights[(size_t) i] = (float) ((double) weights[(size_t) i] / sc);
}

/// The shared expert's arithmetic, given the three projections' results.
///
///   gate (n_ff)  silu(gate) * up (n_ff) -> down -> h (n_embd), times the scalar gate.
inline void shared_expert(const float* gate, const float* up, const float* down_in, float* out, int64_t n_ff,
                          int64_t n_embd, float scalar_gate) {
    std::vector<float> h((size_t) n_ff);
    for (int64_t i = 0; i < n_ff; ++i) {
        // silu(x) = x * sigmoid(x) = x / (1 + e^-x) - NOT sigmoid(x) alone: silu(0) is 0, and a "silu" that
        // is really a sigmoid would make the gate half as large at zero and silently change every output.
        const float silu = gate[i] / (1.0f + std::exp(-gate[i]));
        h[(size_t) i] = silu * up[i];
    }
    for (int64_t o = 0; o < n_embd; ++o) {
        double acc = 0.0;
        for (int64_t i = 0; i < n_ff; ++i) acc += (double) down_in[o * n_ff + i] * (double) h[(size_t) i];
        out[o] = (float) acc * scalar_gate;
    }
}

/// The sigmoid of the shared expert's scalar gate.
inline float scalar_gate(float logit) { return 1.0f / (1.0f + std::exp(-logit)); }

/// THE GROUP'S ROWS, gathered by token: `xg[r] = x16[token[r]]` - the group's `n_rows` rows, contiguous,
/// so the group's gate/up/down projections can be ONE GEMM with as many rows as the group has tokens.
///
/// `token[r]` is the pair list's token column, in pair order. THE INDEX IS `token[r]`, NOT `r`: the group
/// is one expert, and its rows are the tokens that chose it, in the group's order. Using `r` would copy
/// the first `n_rows` tokens of the chunk whatever the router picked - the classic wrong-gather that
/// gives plausible-but-wrong numbers.
inline void gather_rows(const uint16_t* x16, const int32_t* token, uint16_t* xg, int64_t ne, int64_t rows) {
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t d = 0; d < ne; ++d) xg[r * ne + d] = x16[(int64_t) token[r] * ne + d];
}

/// THE ROUTED EXPERTS' COMBINE - the step between an expert's output and the block's output:
///
///     acc[token[i] * ne + d] += weights[slot[i]] * y[i * ne + d]     for each row i of the group
///
/// `acc` is ADDED TO, never overwritten: a token that chose k experts has k rows in the pair list (one per
/// expert, the group's own order) and all k are SUMMED. Writing `=` keeps the last expert and drops the
/// other k-1 - the classic way a MoE produces plausible-but-wrong numbers. The caller starts `acc` at zero.
///
/// `token` and `slot` are TWO columns: the row is written to `acc[token]` and weighted by `weights[slot]`.
/// Swapping them is a silent wrong-weights bug, so they are separate arrays here. The reference is per-row.
inline void combine(float* acc, const float* y, const float* weights, const int32_t* slot,
                    const int32_t* token, int64_t n_rows, int64_t ne) {
    for (int64_t r = 0; r < n_rows; ++r) {
        const float w = weights[slot[r]];
        float* dst = acc + (int64_t) token[r] * ne;
        const float* src = y + r * ne;
        for (int64_t d = 0; d < ne; ++d) dst[d] += w * src[d];
    }
}

}  // namespace ik2::qwen4::moe
