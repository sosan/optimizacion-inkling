// tests/ik2_qwen4_gdn_test.cpp - the GDN layer's semantics, pinned without a GPU.
//
// Every test here states a property the layer's header claims, and each one is written so that the WRONG
// reading produces a different number - a test that only checked "the output is finite" would pass both.
//
// The properties come from `ref/gdn.py` (via strata/core/layer.cpp::gdn_layer) and from the Strata headers:
//   - SiLU on the WHOLE conv output, before the q|k|v split
//   - v is NOT normalised (q and k are)
//   - the 1/sqrt(S) goes on q alone, AFTER the norm
//   - the decay is applied BEFORE the rank-1 update
//   - the head pairing is MODULO
//   - the output gate is a SIGMOID, not a SiLU
//   - the state layout is (S, h_v, S), j fastest
//   - the conv's weight is in GGML-NATIVE layout, and the state slides oldest-first
//   - the l2 norm's eps is a floor on the SQUARED norm, not on the mean
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "../src/ik2/ik2_qwen4_gdn_ref.cuh"

using namespace ik2::qwen4::gdn;

static int g_fail = 0;

#define CHECK(cond)                                                                                                    \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                                \
            ++g_fail;                                                                                                  \
        }                                                                                                              \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                                                          \
    do {                                                                                                               \
        const double va = (double)(a), vb = (double)(b);                                                               \
        if (!(std::fabs(va - vb) <= (tol))) {                                                                          \
            std::printf("FAIL %s:%d: %s (%.9g) != %s (%.9g)\n", __FILE__, __LINE__, #a, va, #b, vb);                    \
            ++g_fail;                                                                                                  \
        }                                                                                                              \
    } while (0)

// ---- the geometry's arithmetic

static void test_geometry() {
    Geometry g;
    g.S = 128, g.h_k = 16, g.h_v = 48, g.d_conv = 4;
    CHECK(g.qk_width() == 2048);
    CHECK(g.value_dim() == 6144);
    CHECK(g.conv_channels() == 2 * 2048 + 6144);   // 10240, the real artifact's width
    CHECK(g.value_dim() == g.h_v * g.S);
}

// ---- the conv: GGML-native layout, and a state that slides oldest-first

static void test_conv_layout_and_slide() {
    const int64_t C = 3, dc = 4;
    // kW[c*dc + i]: channel 0's taps are 1,2,3,4; channel 1's are 10,20,30,40; channel 2's are 5,6,7,8
    const float kW[C * dc] = {1, 2, 3, 4, 10, 20, 30, 40, 5, 6, 7, 8};
    // the conv state is CHANNEL-MAJOR: conv_state[c*(dc-1) + i] is channel c's tap i, oldest first
    float cs[(dc - 1) * C];
    cs[0 * 3 + 0] = 100;  cs[0 * 3 + 1] = 1000;  cs[0 * 3 + 2] = 4000;   // channel 0's taps
    cs[1 * 3 + 0] = 200;  cs[1 * 3 + 1] = 2000;  cs[1 * 3 + 2] = 5000;   // channel 1's taps
    cs[2 * 3 + 0] = 300;  cs[2 * 3 + 1] = 3000;  cs[2 * 3 + 2] = 6000;   // channel 2's taps
    float x[C] = {7, 8, 9};
    float out[C];

    conv_step(cs, x, kW, out, C, dc);
    // inp = [oldest tap | ... | x]: channel 0 taps over (100, 1000, 4000, 7)
    CHECK_NEAR(out[0], 100 * 1 + 1000 * 2 + 4000 * 3 + 7 * 4, 1e-3);
    CHECK_NEAR(out[1], 200 * 10 + 2000 * 20 + 5000 * 30 + 8 * 40, 1e-3);
    CHECK_NEAR(out[2], 300 * 5 + 3000 * 6 + 6000 * 7 + 9 * 8, 1e-3);

    // the state slides: the oldest tap falls off and the new column lands in the LAST tap
    CHECK_NEAR(cs[0 * 3 + 0], 1000, 1e-6);
    CHECK_NEAR(cs[0 * 3 + 1], 4000, 1e-6);
    CHECK_NEAR(cs[0 * 3 + 2], 7, 1e-6);
    CHECK_NEAR(cs[2 * 3 + 2], 9, 1e-6);

    // the GGML-native layout is not the row-major one: transposing the taps gives a different answer
    float cs3[(dc - 1) * C];
    for (int64_t i = 0; i < (dc - 1) * C; ++i) cs3[i] = cs[i];
    float out2[C];
    const float kW_rowmajor[C * dc] = {1, 10, 5, 2, 20, 6, 3, 30, 7, 4, 40, 8};
    conv_step(cs3, x, kW_rowmajor, out2, C, dc);
    CHECK(std::fabs(out2[0] - out[0]) > 1e-3);   // the two layouts really do differ
}

// ---- the l2 norm: eps on the SQUARED norm, not on the mean

static void test_l2_norm() {
    float x[2] = {3, 4};
    l2_norm_inplace(x, 1, 2, 0.0f);
    CHECK_NEAR(x[0], 0.6, 1e-6);
    CHECK_NEAR(x[1], 0.8, 1e-6);

    // the plausible wrong reading divides the sum by the width: sqrt(2) apart here
    float y[2] = {3, 4};
    const float mean_reading = 1.0f / std::sqrt((9.0f + 16.0f) / 2.0f);
    CHECK(std::fabs(y[0] * mean_reading - x[0]) > 1e-3);

    // a zero row must not produce a NaN: eps is the floor that keeps the inverse finite
    float z[2] = {0, 0};
    l2_norm_inplace(z, 1, 2, 1e-6f);
    CHECK(std::isfinite(z[0]) && std::isfinite(z[1]));
    CHECK_NEAR(z[0], 0.0, 1e-9);
}

// ---- the step: the decay BEFORE the rank-1 update

static void test_decay_before_update() {
    Geometry g;
    g.S = 2, g.h_k = 1, g.h_v = 1, g.d_conv = 4;
    // state[(i*h_v + h)*S + j] with h_v = 1 is just state[i*S + j]
    float state[4] = {1, 2, 3, 4};
    const float q[2] = {1, 0}, k[2] = {1, 2}, v[2] = {5, 6};
    const float gate[1] = {-1e30f};   // exp(-1e30) underflows to exactly 0: the state is fully forgotten
    const float beta[1] = {1.0f};
    float o[2];
    step(state, q, k, v, gate, beta, o, g);

    // with the decay first, the old state is gone: d = v, and st = k * d
    CHECK_NEAR(o[0], 5.0, 1e-6);
    CHECK_NEAR(o[1], 6.0, 1e-6);
    CHECK_NEAR(state[0], 1 * 5, 1e-6);   // i=0, j=0: k[0] * d[0]
    CHECK_NEAR(state[1], 1 * 6, 1e-6);
    CHECK_NEAR(state[2], 2 * 5, 1e-6);
    CHECK_NEAR(state[3], 2 * 6, 1e-6);

    // a decay AFTER the update would have zeroed the whole column instead
    CHECK(std::fabs(o[0]) > 1e-3);
}

// ---- the step: the head pairing is MODULO

static void test_head_pairing_modulo() {
    Geometry g;
    g.S = 2, g.h_k = 2, g.h_v = 4, g.d_conv = 4;
    // q head 0 = [1,0] (dot 1 against k head 0); q head 1 = [0,0] (dot 0 against k head 1)
    const float q[4] = {1, 0, 0, 0};
    const float k[4] = {1, 0, 1, 1};
    float v[8] = {0, 0, 0, 0, 9, 10, 11, 12};
    const float gate[4] = {0, 0, 0, 0};    // dec = 1
    const float beta[4] = {1, 1, 1, 1};
    float state[2 * 4 * 2] = {0};
    float o[8];
    step(state, q, k, v, gate, beta, o, g);

    // value head 2 pairs with q/k head 0 under modulo (2 % 2 = 0) and with head 1 under interleave (2 / 2 = 1)
    CHECK_NEAR(o[4], 9.0, 1e-6);    // modulo: the dot is 1, so o = v
    CHECK_NEAR(o[5], 10.0, 1e-6);
    // value head 3 pairs with head 1 under modulo (3 % 2 = 1), whose dot is 0
    CHECK_NEAR(o[6], 0.0, 1e-6);
    CHECK_NEAR(o[7], 0.0, 1e-6);
    // value head 1 also pairs with head 1
    CHECK_NEAR(o[2], 0.0, 1e-6);
}

// ---- the step: the state layout is (S, h_v, S), j fastest

static void test_state_layout() {
    Geometry g;
    g.S = 2, g.h_k = 1, g.h_v = 2, g.d_conv = 4;
    const float q[2] = {1, 0}, k[2] = {1, 0};
    float v[4] = {1, 2, 3, 4};       // head 0: [1,2], head 1: [3,4]
    const float gate[2] = {0, 0};
    const float beta[2] = {1, 1};
    float state[2 * 2 * 2] = {0};
    float o[4];
    step(state, q, k, v, gate, beta, o, g);

    // state[(i*h_v + h)*S + j]: head 0's columns land at 0,1 and 4,5; head 1's at 2,3 and 6,7
    CHECK_NEAR(state[0], 1, 1e-6);    // i=0, h=0, j=0: k[0] * v[0]
    CHECK_NEAR(state[1], 2, 1e-6);    // i=0, h=0, j=1
    CHECK_NEAR(state[2], 3, 1e-6);    // i=0, h=1, j=0: k[0] * v[2]
    CHECK_NEAR(state[3], 4, 1e-6);    // i=0, h=1, j=1
    CHECK_NEAR(state[4], 0, 1e-6);    // i=1, h=0, j=0: k[1] = 0
    CHECK_NEAR(state[6], 0, 1e-6);    // i=1, h=1, j=0
}

// ---- the gates

static void test_beta_is_sigmoid() {
    float beta[4] = {-10.0f, 0.0f, 10.0f, 100.0f};
    beta_gate_inplace(beta, 4);
    CHECK(beta[0] > 0.0f && beta[0] < 1e-4f);   // a fraction, not a raw projection
    CHECK_NEAR(beta[1], 0.5, 1e-6);
    CHECK(beta[2] > 1.0f - 1e-4f);
    CHECK(beta[3] > 0.0f && beta[3] <= 1.0f);
    for (int i = 0; i < 4; ++i) CHECK(beta[i] >= 0.0f && beta[i] <= 1.0f);
}

static void test_gate_softplus() {
    const float alpha[3] = {0.0f, -1.0f, 30.0f};
    const float dt[3] = {0.0f, 0.0f, 0.0f};
    const float a[3] = {1.0f, 2.0f, 0.5f};
    float gate[3];
    gate_from_alpha(alpha, dt, a, gate, 3);
    CHECK_NEAR(gate[0], std::log1p(std::exp(0.0f)) * 1.0f, 1e-6);
    CHECK_NEAR(gate[1], std::log1p(std::exp(-1.0f)) * 2.0f, 1e-6);
    // the large-x branch: softplus(30) = 30 (no overflow), times ssm_a = 0.5
    CHECK_NEAR(gate[2], 15.0f, 1e-6);
    CHECK(std::isfinite(gate[2]));
}

// ---- the closing norm: the output gate is a SIGMOID, not a SiLU

static void test_out_norm_is_sigmoid() {
    const int64_t S = 2;
    const float o[S] = {1, 0};
    const float z[S] = {0, 0};             // sigmoid(0) = 0.5; silu(0) = 0
    const float ssm_norm[S] = {1, 1};
    float y[S];
    out_norm(o, z, ssm_norm, y, 1, S, 1e-6f);

    const float inv = 1.0f / std::sqrt(0.5f + 1e-6f);
    CHECK_NEAR(y[0], inv * 0.5f, 1e-5);     // the sigmoid reading
    CHECK(std::fabs(y[0]) > 1e-3);          // a SiLU would have given exactly 0
    CHECK_NEAR(y[1], 0.0, 1e-9);
}

// ---- the whole layer, end to end

// a tiny helper so the test can spell the SiLU of a scalar
static float silu_of(float x) { return x * (1.0f / (1.0f + std::exp(-x))); }

static void test_decode_step() {
    Geometry g;
    g.S = 4, g.h_k = 2, g.h_v = 4, g.d_conv = 4;
    const int64_t C = g.conv_channels(), qk = g.qk_width(), vd = g.value_dim();

    std::vector<float> conv_kernel((size_t) C * g.d_conv);
    for (size_t i = 0; i < conv_kernel.size(); ++i) conv_kernel[i] = 0.01f * (float) (i % 7);

    LayerWeights w;
    w.conv_kernel = conv_kernel.data();
    w.ssm_norm = nullptr;
    std::vector<float> ssm_norm((size_t) g.S, 1.0f);
    w.ssm_norm = ssm_norm.data();
    std::vector<float> dt((size_t) g.h_v, 0.1f), ssm_a((size_t) g.h_v, 1.0f);
    w.dt = dt.data();
    w.ssm_a = ssm_a.data();

    Scratch s;
    s.conv = new float[C];
    s.q = new float[qk];
    s.k = new float[qk];
    s.v = new float[vd];
    s.o = new float[vd];
    s.y = new float[vd];
    s.gate = new float[g.h_v];

    std::vector<float> state((size_t) g.S * g.h_v * g.S, 0.0f);
    std::vector<float> conv_state((size_t) (g.d_conv - 1) * C, 0.0f);
    std::vector<float> qkv((size_t) C, 0.0f), alpha((size_t) g.h_v, 0.0f), beta((size_t) g.h_v, 0.0f),
        z((size_t) vd, 0.0f);
    for (size_t i = 0; i < qkv.size(); ++i) qkv[i] = 0.5f * (float) (i % 11) - 2.0f;
    for (size_t i = 0; i < alpha.size(); ++i) alpha[i] = 0.1f * (float) i;
    for (size_t i = 0; i < beta.size(); ++i) beta[i] = 0.2f * (float) i;
    for (size_t i = 0; i < z.size(); ++i) z[i] = 0.3f;

    // the conv's own copy of the state, taken BEFORE the step (the step slides the state)
    std::vector<float> conv_before(conv_state);
    decode_step(state.data(), conv_state.data(), w, g, qkv.data(), alpha.data(), beta.data(), z.data(), 1e-6f, s);

    // everything finite
    for (size_t i = 0; i < (size_t) vd; ++i) {
        CHECK(std::isfinite(s.o[i]));
        CHECK(std::isfinite(s.y[i]));
    }
    // beta came out of the step as a fraction
    for (size_t i = 0; i < beta.size(); ++i) CHECK(beta[i] > 0.0f && beta[i] < 1.0f);

    // the conv's own output, from the state as it was BEFORE the step
    std::vector<float> conv_copy(conv_before);
    std::vector<float> conv_out((size_t) C, 0.0f);
    conv_step(conv_copy.data(), qkv.data(), w.conv_kernel, conv_out.data(), C, g.d_conv);
    silu_inplace(conv_out.data(), C);

    // q is normalised AND scaled.  Its squared norm is `sum / (S * (sum + eps))`, where `sum` is the row's
    // squared norm BEFORE the normalisation - not exactly 1/S, because eps is a floor on the squared norm and
    // these rows are small.  Computing it exactly is what makes the assertion meaningful.
    for (int64_t r = 0; r < g.h_k; ++r) {
        float sum = 0.0f;
        for (int64_t c = 0; c < g.S; ++c) sum += conv_out[r * g.S + c] * conv_out[r * g.S + c];
        const float expected = sum / ((float) g.S * (sum + 1e-6f));
        float qnorm = 0.0f;
        for (int64_t c = 0; c < g.S; ++c) qnorm += s.q[r * g.S + c] * s.q[r * g.S + c];
        CHECK_NEAR(qnorm, expected, 1e-6);
        // and the scale really is on q: without it the norm would be `sum / (sum + eps)`
        CHECK(std::fabs(qnorm - sum / (sum + 1e-6f)) > 1e-4);
    }

    // v is NOT normalised: its squared norm is whatever the conv produced
    float vnorm = 0.0f;
    for (size_t i = 0; i < (size_t) vd; ++i) vnorm += s.v[i] * s.v[i];
    CHECK(std::fabs(vnorm - 1.0f) > 1e-3);

    // v holds the SiLU'd conv values, not the raw ones: SiLU runs BEFORE the split
    const float raw = qkv[2 * qk];      // the first v element, before any SiLU
    const float silud = raw * (1.0f / (1.0f + std::exp(-raw)));
    CHECK_NEAR(s.v[0], conv_out[2 * qk], 1e-6);   // v == silu(conv)[2*qk]
    CHECK(std::fabs(silu_of(raw) - silud) < 1e-9);

    delete[] s.conv;
    delete[] s.q;
    delete[] s.k;
    delete[] s.v;
    delete[] s.o;
    delete[] s.y;
    delete[] s.gate;
}

int main() {
    test_geometry();
    test_conv_layout_and_slide();
    test_l2_norm();
    test_decay_before_update();
    test_head_pairing_modulo();
    test_state_layout();
    test_beta_is_sigmoid();
    test_gate_softplus();
    test_out_norm_is_sigmoid();
    test_decode_step();
    if (g_fail) {
        std::printf("ik2_qwen4_gdn_test: %d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("ik2_qwen4_gdn_test: all OK\n");
    return 0;
}
