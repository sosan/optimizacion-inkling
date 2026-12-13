// tests/ik2_qwen4_proj_test.cpp - the GDN layer's projections, pinned without a GPU.
//
// The risk in a projection stage is not the arithmetic (a GEMV is a GEMV) but the LAYOUT: a weight stored
// [out][in] and one stored [in][out] have the same shapes and different values, and the wrong one produces a
// plausible number.  So the tests here are mostly about which way round the weight is read, plus the exact
// behaviour of the f16 / bf16 conversions the two GEMV paths depend on.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "../src/ik2/ik2_qwen4_proj_ref.cuh"

using namespace ik2::qwen4::proj_ref;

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

// ---- the f16 and bf16 conversions

static void test_conversions() {
    // the exact values
    CHECK(float_to_half(1.0f) == 0x3C00);
    CHECK(float_to_half(0.5f) == 0x3800);
    CHECK(float_to_half(-2.0f) == 0xC000);
    CHECK(float_to_half(0.0f) == 0x0000);
    CHECK_NEAR(half_to_float(0x3C00), 1.0, 0);
    CHECK_NEAR(half_to_float(0x3800), 0.5, 0);
    CHECK_NEAR(half_to_float(0xC000), -2.0, 0);

    // a subnormal, the smallest normal, and the infinities
    CHECK_NEAR(half_to_float(0x0001), 5.9604645e-8, 1e-15);   // 2^-24
    CHECK_NEAR(half_to_float(0x0400), 6.1035156e-05, 1e-12);  // 2^-14
    CHECK(std::isinf(half_to_float(0x7C00)));
    CHECK(std::isinf(half_to_float(0xFC00)));
    CHECK(std::isnan(half_to_float(0x7E00)));

    // round to nearest EVEN at a tie: 1 + 2^-11 is exactly halfway between 1.0 and the next half, and 1.0's
    // mantissa is even, so it stays
    CHECK(float_to_half(1.0f + 0x1p-11f) == 0x3C00);
    // one ULP above the tie goes up
    CHECK(float_to_half(1.0f + 0x1p-11f + 0x1p-23f) == 0x3C01);
    // the tie between 0x3C01 and 0x3C02 rounds to the EVEN one (0x3C02)
    CHECK(float_to_half(1.0f + 0x1p-10f + 0x1p-11f) == 0x3C02);

    // bf16 is the top half of an f32, so the conversion is exact both ways
    CHECK(float_to_bf16(1.0f) == 0x3F80);
    CHECK(float_to_bf16(-2.0f) == 0xC000);
    CHECK_NEAR(bf16_to_float(0x3F80), 1.0, 0);
    CHECK_NEAR(bf16_to_float(0xC000), -2.0, 0);
    // bf16 keeps 7 mantissa bits, so the ulp near 1.0 is 2^-7: 1 + 2^-7 is exact, and 1 + 2^-8 is exactly
    // halfway between it and 1.0 - a tie, and 1.0's mantissa is even, so it stays
    CHECK(float_to_bf16(1.0f + 0x1p-7f) == 0x3F81);
    CHECK(float_to_bf16(1.0f + 0x1p-8f) == 0x3F80);
    CHECK(float_to_bf16(1.0f + 0x1p-9f) == 0x3F80);
}

// ---- the layout: [out][in], with `in` contiguous

static void test_layout_is_out_in() {
    // a 2 x 3 weight: row 0 is (1,2,3), row 1 is (4,5,6)
    std::vector<uint16_t> w = {float_to_half(1.0f), float_to_half(2.0f), float_to_half(3.0f),
                               float_to_half(4.0f), float_to_half(5.0f), float_to_half(6.0f)};
    const float x[3] = {10.0f, 100.0f, 1000.0f};
    float y[2] = {0, 0};
    gemv_f16(w.data(), 3, 2, x, y);
    CHECK_NEAR(y[0], 1 * 10 + 2 * 100 + 3 * 1000, 1e-3);   // 3210
    CHECK_NEAR(y[1], 4 * 10 + 5 * 100 + 6 * 1000, 1e-3);   // 6640

    // the OTHER reading of the same bytes - [in][out] - gives different numbers, and that is the bug this
    // test exists to make impossible: same shapes, plausible values, wrong answer
    std::vector<uint16_t> w_t = {float_to_half(1.0f), float_to_half(4.0f), float_to_half(2.0f),
                                 float_to_half(5.0f), float_to_half(3.0f), float_to_half(6.0f)};
    float y_t[2] = {0, 0};
    gemv_f16(w_t.data(), 3, 2, x, y_t);
    CHECK(std::fabs(y_t[0] - y[0]) > 1.0);
    CHECK(std::fabs(y_t[1] - y[1]) > 1.0);

    // the same for the BF16 path
    std::vector<uint16_t> b = {float_to_bf16(1.0f), float_to_bf16(2.0f), float_to_bf16(3.0f),
                               float_to_bf16(4.0f), float_to_bf16(5.0f), float_to_bf16(6.0f)};
    float yb[2] = {0, 0};
    gemv_bf16(b.data(), 3, 2, x, yb);
    CHECK_NEAR(yb[0], 3210.0, 1e-3);
    CHECK_NEAR(yb[1], 4 * 10 + 5 * 100 + 6 * 1000, 1e-3);   // 6540
}

// ---- the whole projection set, against hand-computed values

static void test_project() {
    const int64_t n_embd = 4, h_v = 2;
    const int64_t conv_channels = 3, value_dim = 2;
    // qkv: [3][4]; gate: [2][4]; alpha: [2][4]; beta: [2][4]
    std::vector<uint16_t> w_qkv((size_t)(conv_channels * n_embd)), w_gate((size_t)(value_dim * n_embd)),
        w_alpha((size_t)(h_v * n_embd)), w_beta((size_t)(h_v * n_embd));
    for (size_t i = 0; i < w_qkv.size(); ++i) w_qkv[i] = float_to_half((float)(i + 1));
    for (size_t i = 0; i < w_gate.size(); ++i) w_gate[i] = float_to_half((float)(i + 1));
    for (size_t i = 0; i < w_alpha.size(); ++i) w_alpha[i] = float_to_bf16((float)(i + 1));
    for (size_t i = 0; i < w_beta.size(); ++i) w_beta[i] = float_to_bf16((float)(i + 1));

    const float x[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<uint16_t> x16((size_t) n_embd);
    for (int64_t i = 0; i < n_embd; ++i) x16[(size_t) i] = float_to_half(x[i]);

    std::vector<float> qkv((size_t) conv_channels), z((size_t) value_dim), alpha((size_t) h_v), beta((size_t) h_v);
    project(n_embd, conv_channels, value_dim, h_v, w_qkv.data(), w_gate.data(), w_alpha.data(), w_beta.data(), x,
            x16.data(), qkv.data(), alpha.data(), beta.data(), z.data());

    // qkv row 0 is (1,2,3,4) over (1,2,3,4): 30
    CHECK_NEAR(qkv[0], 1 * 1 + 2 * 2 + 3 * 3 + 4 * 4, 1e-3);
    // qkv row 1 is (5,6,7,8): 70
    CHECK_NEAR(qkv[1], 5 * 1 + 6 * 2 + 7 * 3 + 8 * 4, 1e-3);
    // qkv row 2 is (9,10,11,12): 110
    CHECK_NEAR(qkv[2], 9 * 1 + 10 * 2 + 11 * 3 + 12 * 4, 1e-3);
    // the gate's row 0 is (1,2,3,4): 30
    CHECK_NEAR(z[0], 30.0, 1e-3);
    CHECK_NEAR(z[1], 5 * 1 + 6 * 2 + 7 * 3 + 8 * 4, 1e-3);
    // the BF16 gates see the F32 activation, and their rows are (1,2,3,4) and (5,6,7,8)
    CHECK_NEAR(alpha[0], 30.0, 1e-3);
    CHECK_NEAR(alpha[1], 70.0, 1e-3);
    CHECK_NEAR(beta[0], 30.0, 1e-3);
    CHECK_NEAR(beta[1], 70.0, 1e-3);
}

// ---- the closing projection

static void test_project_out() {
    const int64_t n_embd = 3, value_dim = 2;
    // w_out: [n_embd][value_dim] - row o is the contribution of output o
    std::vector<uint16_t> w_out((size_t)(n_embd * value_dim));
    for (size_t i = 0; i < w_out.size(); ++i) w_out[i] = float_to_half((float)(i + 1));
    const float y[2] = {10.0f, 100.0f};
    std::vector<float> out((size_t) n_embd);
    project_out(n_embd, value_dim, w_out.data(), y, out.data());
    // row 0 is (1,2): 1*10 + 2*100 = 210
    CHECK_NEAR(out[0], 210.0, 1e-3);
    CHECK_NEAR(out[1], 3 * 10 + 4 * 100, 1e-3);
    CHECK_NEAR(out[2], 5 * 10 + 6 * 100, 1e-3);
}

int main() {
    test_conversions();
    test_layout_is_out_in();
    test_project();
    test_project_out();
    if (g_fail) {
        std::printf("ik2_qwen4_proj_test: %d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("ik2_qwen4_proj_test: all OK\n");
    return 0;
}
