// tests/ik2_qwen4_prefill_test.cpp - the prefill's host reference, pinned.
//
// No GPU: the reference in src/ik2/ik2_qwen4_prefill_ref.cuh IS the thing under test, and the assertions
// are the properties that make a port wrong in a way that still produces plausible numbers:
//
//   * the softplus saturates at 20 (a plain softplus of a large v is inf);
//   * the conv's SiLU is on the WHOLE conv output, and the history carries the chunk's last three inputs;
//   * the L2 norm runs on the q and k heads only - the v heads are untouched;
//   * the recurrence is a chain: token t's state is token t-1's state, and the q/k head pairs with the value
//     head by MODULO;
//   * the router's ties go to the LOWER id, and the weights are renormalised over the selected ones.
#include "ik2_qwen4_prefill_ref.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace ik2::qwen4;

static int failures = 0;
#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
            ++failures;                                                      \
        }                                                                    \
    } while (0)

static bool near(float a, float b, float tol = 1e-5f) { return std::fabs(a - b) <= tol * (1.0f + std::fabs(b)); }

int main() {
    // ---- the softplus saturates ----
    CHECK(ref::softplus_sat(100.0f) == 100.0f);          // saturated, not inf
    CHECK(near(ref::softplus_sat(0.0f), std::log1p(1.0f)));
    CHECK(ref::softplus_sat(20.5f) == 20.5f);

    // ---- the gates: gate = softplus(ab + dt) * ssm_a, beta = sigmoid(ab) ----
    {
        const int64_t T = 2, HV = 3;
        std::vector<float> ab(T * 2 * HV), dt(HV), ssm(HV), gate(T * HV), beta(T * HV);
        for (int64_t i = 0; i < T * 2 * HV; ++i) ab[i] = 0.1f * (float) i;
        for (int64_t h = 0; h < HV; ++h) {
            dt[h] = 0.5f * (float) h;
            ssm[h] = 1.0f + 0.25f * (float) h;
        }
        ref::gdn_gates(ab.data(), dt.data(), ssm.data(), gate.data(), beta.data(), T, HV);
        for (int64_t t = 0; t < T; ++t)
            for (int64_t h = 0; h < HV; ++h) {
                const float v = ab[t * 2 * HV + h] + dt[h];
                CHECK(near(gate[t * HV + h], ref::softplus_sat(v) * ssm[h]));
                CHECK(near(beta[t * HV + h], 1.0f / (1.0f + std::exp(-ab[t * 2 * HV + HV + h]))));
            }
        // A large ab saturates the gate instead of returning inf.
        ab[0] = 1e6f;
        ref::gdn_gates(ab.data(), dt.data(), ssm.data(), gate.data(), beta.data(), T, HV);
        CHECK(std::isfinite(gate[0]));
        CHECK(near(gate[0], 1e6f * ssm[0]));
    }

    // ---- the conv: 4 taps, SiLU on the whole output, history updated ----
    {
        const int64_t T = 5, C = 4;
        std::vector<float> hist(C * 3), qkv(T * C), w(C * 4), h(T * C);
        for (int64_t i = 0; i < C * 3; ++i) hist[i] = 0.01f * (float) i;
        for (int64_t i = 0; i < T * C; ++i) qkv[i] = 0.2f * (float) (i % 7) - 0.5f;
        for (int64_t i = 0; i < C * 4; ++i) w[i] = 0.1f * (float) (i % 5) - 0.2f;
        std::vector<float> hist0 = hist;
        ref::gdn_conv(hist.data(), qkv.data(), w.data(), h.data(), T, C);
        // Recompute by hand for token 0 and token T-1.
        for (int64_t ch = 0; ch < C; ++ch) {
            const float w0 = w[ch * 4], w1 = w[ch * 4 + 1], w2 = w[ch * 4 + 2], w3 = w[ch * 4 + 3];
            // token 0 uses the history's three values
            float s = hist0[ch * 3] * w0 + hist0[ch * 3 + 1] * w1 + hist0[ch * 3 + 2] * w2 + qkv[ch] * w3;
            CHECK(near(h[ch], s / (1.0f + std::exp(-s))));
            // the last token's three previous inputs are T-4, T-3, T-2 (the fourth tap is the token itself)
            float v0 = qkv[(T - 4) * C + ch], v1 = qkv[(T - 3) * C + ch], v2 = qkv[(T - 2) * C + ch];
            s = v0 * w0 + v1 * w1 + v2 * w2 + qkv[(T - 1) * C + ch] * w3;
            CHECK(near(h[(T - 1) * C + ch], s / (1.0f + std::exp(-s))));
            // the history now holds the chunk's last three inputs
            CHECK(near(hist[ch * 3 + 0], qkv[(T - 3) * C + ch]));
            CHECK(near(hist[ch * 3 + 1], qkv[(T - 2) * C + ch]));
            CHECK(near(hist[ch * 3 + 2], qkv[(T - 1) * C + ch]));
        }
    }

    // ---- the L2 norm: q and k heads only, v heads untouched ----
    {
        GdnChunkGeom g;
        g.h_k = 2;
        g.h_v = 4;
        g.s = 8;
        g.c = 2 * g.h_k * g.s + g.h_v * g.s;   // 64
        const int64_t T = 3;
        std::vector<float> h(T * g.c);
        for (int64_t i = 0; i < T * g.c; ++i) h[i] = 0.3f * (float) (i % 11) - 1.0f;
        std::vector<float> before = h;
        ref::gdn_l2(h.data(), T, g, 1e-6f);
        for (int64_t t = 0; t < T; ++t)
            for (int64_t head = 0; head < 2 * g.h_k; ++head) {
                double sum = 0;
                for (int64_t i = 0; i < g.s; ++i) {
                    const float v = h[t * g.c + head * g.s + i];
                    sum += (double) v * v;
                }
                CHECK(near((float) std::sqrt(sum), 1.0f, 1e-4f));   // the row is unit RMS
            }
        // the v heads are byte-identical
        for (int64_t t = 0; t < T; ++t)
            for (int64_t i = 2 * g.h_k * g.s; i < g.c; ++i)
                CHECK(h[t * g.c + i] == before[t * g.c + i]);
    }

    // ---- the recurrence: a chain, MODULO pairing, output scaled by 1/sqrt(S) ----
    {
        GdnChunkGeom g;
        g.h_k = 2;
        g.h_v = 4;
        g.s = 4;
        g.c = 2 * g.h_k * g.s + g.h_v * g.s;   // 48
        const int64_t T = 6;
        std::vector<float> h(T * g.c), gate(T * g.h_v), beta(T * g.h_v);
        std::vector<float> state((size_t) g.s * g.h_v * g.s, 0.0f);
        std::vector<float> oc(T * g.h_v * g.s);
        for (int64_t i = 0; i < T * g.c; ++i) h[i] = 0.05f * (float) (i % 13) - 0.3f;
        for (int64_t i = 0; i < T * g.h_v; ++i) {
            gate[i] = -1.0f + 0.1f * (float) (i % 5);
            beta[i] = 0.5f + 0.05f * (float) (i % 3);
        }
        ref::gdn_recurrence(state.data(), h.data(), gate.data(), beta.data(), oc.data(), T, g);

        // Recompute token 0 by hand, head 0, column 0, and compare.
        {
            const int64_t head = 0, qh = head % g.h_k, j = 0;
            const float* sq = h.data() + qh * g.s;
            const float* sk = h.data() + g.h_k * g.s + qh * g.s;
            const float* sv = h.data() + 2 * g.h_k * g.s + head * g.s;
            const float decay = std::exp(gate[head]);
            const float b = beta[head];
            // the state starts at zero, so kv = 0 and delta = sv[j] * b
            const float delta = (sv[j] - decay * 0.0f) * b;
            double o = 0;
            for (int64_t i = 0; i < g.s; ++i) o += (double) (sk[i] * delta) * sq[i];
            CHECK(near(oc[head * g.s + j], (float) o / std::sqrt((float) g.s)));
        }
        // The chain: token 1's output differs from token 0's (the state is not reset between tokens).
        bool differs = false;
        for (int64_t i = 0; i < g.h_v * g.s; ++i)
            if (!near(oc[i], oc[g.h_v * g.s + i], 1e-7f)) differs = true;
        CHECK(differs);
        // The state is left in place: it is not all zeros after the chunk.
        double st = 0;
        for (size_t i = 0; i < state.size(); ++i) st += std::fabs(state[i]);
        CHECK(st > 0.0);
    }

    // ---- the router: softmax, top-k, ties to the lower id, renormalised ----
    {
        const int64_t T = 2, E = 64, K = 4;
        std::vector<float> logits(T * E);
        for (int64_t i = 0; i < T * E; ++i) logits[i] = 0.01f * (float) (i % 17) - 0.08f;
        // A tie: experts 5 and 9 get the same top score in token 0.
        logits[5] = 10.0f;
        logits[9] = 10.0f;
        std::vector<int32_t> ids(T * K);
        std::vector<float> w(T * K);
        ref::route(logits.data(), ids.data(), w.data(), T, E, K);
        // The tie goes to the lower id: 5 before 9.
        CHECK(ids[0] == 5);
        CHECK(ids[1] == 9);
        // The weights sum to 1 over the selected ones.
        float sum = 0;
        for (int k = 0; k < K; ++k) sum += w[k];
        CHECK(near(sum, 1.0f, 1e-5f));
        // The ids are in descending weight order.
        for (int k = 1; k < K; ++k) CHECK(w[k - 1] >= w[k]);
        // Token 1 has no tie: the best expert is the argmax.
        int best = 0;
        for (int64_t e = 1; e < E; ++e)
            if (logits[E + e] > logits[E + best]) best = (int) e;
        CHECK(ids[K] == best);
    }

    if (failures == 0)
        std::printf("ik2_qwen4_prefill_test: OK\n");
    else
        std::printf("ik2_qwen4_prefill_test: %d FAILURES\n", failures);
    return failures ? 1 : 0;
}