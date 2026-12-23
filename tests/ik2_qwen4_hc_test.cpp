// tests/ik2_qwen4_hc_test.cpp - the hyper-connection (gated residual) `gr_read` / `gr_write`, pinned by the
// host reference in src/ik2/ik2_qwen4_hc_ref.cuh.  Host-only C++, no CUDA / no GPU.
//
// Every other qwen4 subsystem had a reference test; this one did not, and it is the one that runs TWICE per
// layer.  The cases below are the properties that are easy to read past (each one produces a plausible
// number, not a crash):
//
//   * the `/ hc` is INSIDE the silu, not after it  (silu(x)/hc != silu(x/hc))
//   * the gate is `2*sigmoid`, CENTRED on 1: a zero injection is a plain residual add
//   * `mixed` is the MEAN over streams of the gated activations, and the gate is per stream
//   * `gr_write` adds the SAME block to EVERY stream; only the weight is per stream
//   * `w_inject` null (the final mixer) leaves `inject` alone
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "../src/ik2/ik2_qwen4_hc_ref.cuh"

static int g_fails = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++g_fails; } } while (0)
#define CHECK_CLOSE(a, b, tol) do { \
    const double _a = (a), _b = (b); \
    if (std::fabs(_a - _b) > (tol)) { \
        std::printf("FAIL %s:%d: %s = %.6f, %s = %.6f (tol %.1e)\n", __FILE__, __LINE__, #a, _a, #b, _b, (double)(tol)); \
        ++g_fails; } } while (0)

using namespace ik2::qwen4::hc;

// ---- a tiny, hand-checkable geometry: n_embd = 4, hc = 2, hc_lr = 3
static const int N = 4, HC = 2, LR = 3, HDIM = HC * N;

static void test_gate_is_centred_on_one_so_zero_injection_is_a_plain_add() {
    // gr_write with a zero inject: 2*sigmoid(0) = 1 exactly, so R_out = R + block_out on EVERY stream.
    std::vector<float> R((size_t) HC * N), blk(N), inj(HC, 0.0f), out((size_t) HC * N);
    for (int i = 0; i < HC * N; ++i) R[i] = (float) i * 0.5f;
    for (int d = 0; d < N; ++d) blk[d] = 1.0f + (float) d;
    gr_write(R.data(), blk.data(), inj.data(), N, HC, out.data());
    for (int c = 0; c < HC; ++c)
        for (int d = 0; d < N; ++d)
            CHECK_CLOSE(out[c * N + d], R[c * N + d] + blk[d], 1e-6);
}

static void test_the_block_is_the_same_on_every_stream_only_the_weight_differs() {
    // two different injections -> two different weights, but the block is added to BOTH streams.
    std::vector<float> R((size_t) HC * N, 0.0f), blk(N, 2.0f), inj = {0.0f, 0.0f}, out((size_t) HC * N);
    inj[0] = 0.0f;    // weight 1
    inj[1] = 1000.0f; // weight ~2
    gr_write(R.data(), blk.data(), inj.data(), N, HC, out.data());
    // stream 0: 2 * 1 = 2; stream 1: 2 * ~2 = ~4, but the SAME block vector scaled per stream
    for (int d = 0; d < N; ++d) CHECK_CLOSE(out[d], 2.0f, 1e-5);
    for (int d = 0; d < N; ++d) CHECK_CLOSE(out[N + d], 2.0f * (2.0f * sigmoid(1000.0f / (float) HC)), 1e-4);
    CHECK(out[N] > out[0]);   // the second stream got more
}

static void test_slash_hc_is_inside_the_silu() {
    // The ONE thing that is easy to get backwards: lo = silu(acc/hc), NOT silu(acc)/hc.  hc = 2 so the two
    // differ; a non-zero up-projection makes the gate depend on lo, so mixed moves with it.
    // One stream (hc = 2 needs hc*n = 8, so n = 4 and stream 1 is all zeros - the mean is over 2 streams but
    // only stream 0 is non-zero, so mixed = gated[0] / 2 * ... wait: mixed is the mean, so mixed = gated0/2).
    const int hc = 2, lr = 1, n = 4;
    std::vector<float> R((size_t) hc * n, 0.0f);
    R[0] = 4.0f;                                               // stream 0 = [4,0,0,0]; stream 1 = 0
    std::vector<float> w_norm((size_t) hc * n, 1.0f);
    std::vector<float> w_down((size_t) lr * hc * n, 0.0f);
    w_down[0] = 1.0f;                                          // acc = xn[0] = 2
    std::vector<float> w_up((size_t) hc * n * lr, 0.0f);
    w_up[0] = 1.0f;                                            // gate[0] depends on lo
    std::vector<float> mixed(n), inject(hc, 0.0f);
    gr_read(R.data(), w_norm.data(), w_down.data(), w_up.data(), nullptr, 1e-6f, n, hc, lr,
            mixed.data(), inject.data());
    const double acc = 2.0;
    const double lo_correct = (acc / hc) / (1.0 + std::exp(-(acc / hc)));   // silu(acc/hc)
    const double lo_bug = (acc / (1.0 + std::exp(-acc))) / hc;              // silu(acc)/hc
    // mixed[0] = mean_c( xn[c][0] * 2*sigmoid(w_up[c*n+0] . lo) ); only c=0 is non-zero, /hc.
    const double mixed_correct = (2.0 * 2.0 * (1.0 / (1.0 + std::exp(-lo_correct)))) / hc;
    const double mixed_bug = (2.0 * 2.0 * (1.0 / (1.0 + std::exp(-lo_bug)))) / hc;
    CHECK_CLOSE(mixed[0], mixed_correct, 1e-5);
    CHECK(std::fabs(mixed_correct - mixed_bug) > 1e-3);        // las dos formulas NO coinciden
}

static void test_mixed_is_the_mean_over_streams() {
    // hc = 2, a zero up-projection so every gate is 1, and two streams whose norms differ:
    // mixed[d] = (xn[0][d] + xn[1][d]) / 2.
    const int hc = 2, lr = 1, n = 4;
    std::vector<float> R((size_t) hc * n);
    for (int i = 0; i < hc * n; ++i) R[i] = 1.0f + (float) i;          // stream 0 = 1..4, stream 1 = 5..8
    std::vector<float> w_norm((size_t) hc * n, 1.0f);
    std::vector<float> w_down((size_t) lr * hc * n, 0.0f);             // lo = silu(0) = 0
    std::vector<float> w_up((size_t) hc * n * lr, 0.0f);               // gate = 2*sigmoid(0) = 1
    std::vector<float> mixed(n), inject(hc, 0.0f);
    gr_read(R.data(), w_norm.data(), w_down.data(), w_up.data(), nullptr, 1e-6f, n, hc, lr,
            mixed.data(), inject.data());
    // the normed streams: rms_norm of [1..4] and [5..8], gamma 1
    std::vector<float> xn0(n), xn1(n);
    rms_norm_stream(R.data(), w_norm.data(), 1e-6f, n, xn0.data());
    rms_norm_stream(R.data() + n, w_norm.data() + n, 1e-6f, n, xn1.data());
    for (int d = 0; d < n; ++d) CHECK_CLOSE(mixed[d], (xn0[d] + xn1[d]) / 2.0f, 1e-5);
}

static void test_null_inject_leaves_inject_alone() {
    // the final mixer passes w_inject = nullptr; `inject` must be untouched (the device's behaviour).
    std::vector<float> R = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> w_norm(4, 1.0f), w_down(4, 0.0f), w_up(4, 0.0f);
    std::vector<float> mixed(4), inject = {7.0f};                       // sentinel
    gr_read(R.data(), w_norm.data(), w_down.data(), w_up.data(), nullptr, 1e-6f, 4, 1, 1,
            mixed.data(), inject.data());
    CHECK_CLOSE(inject[0], 7.0f, 0.0);                                  // untouched
}

static void test_rms_norm_is_per_stream_not_over_the_whole_stack() {
    // Two streams with very different magnitudes: if the norm were over the WHOLE stack (hc*n), both streams
    // would be scaled by the same rsqrt.  Per stream, each gets its own.
    const int n = 4;
    std::vector<float> a(n, 1.0f), b(n, 100.0f), ga(n, 1.0f), out(n);
    rms_norm_stream(a.data(), ga.data(), 0.0f, n, out.data());
    for (int d = 0; d < n; ++d) CHECK_CLOSE(out[d], 1.0f, 1e-5);        // rms(1,1,1,1)=1
    rms_norm_stream(b.data(), ga.data(), 0.0f, n, out.data());
    for (int d = 0; d < n; ++d) CHECK_CLOSE(out[d], 1.0f, 1e-5);        // rms(100x4)=100 -> 100/100=1
}

int main() {
    test_gate_is_centred_on_one_so_zero_injection_is_a_plain_add();
    test_the_block_is_the_same_on_every_stream_only_the_weight_differs();
    test_slash_hc_is_inside_the_silu();
    test_mixed_is_the_mean_over_streams();
    test_null_inject_leaves_inject_alone();
    test_rms_norm_is_per_stream_not_over_the_whole_stack();
    if (g_fails) { std::printf("%d checks failed\n", g_fails); return 1; }
    std::printf("ik2_qwen4_hc_test: all OK\n");
    return 0;
}
