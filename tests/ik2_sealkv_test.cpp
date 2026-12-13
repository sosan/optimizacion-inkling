// ik2_sealkv_test.cpp - host-only tests for ik2_sealkv.cuh (SealKV reference: frame layout, RHT, BMS mean
// records, Lloyd-Max codebook, tail-biting Viterbi on synthetic Gaussians via effective bits, seal/decode
// round trip, fused-attention reconstruction, bit accounting).
// Builds without nvcc:  g++ -std=c++20 -Wall -Wextra tests/ik2_sealkv_test.cpp -o /tmp/ik2_sealkv_test && run
#include "../src/ik2/ik2_sealkv.cuh"
#include <cstdio>
#include <random>

static int fails = 0;
#define CHECK(cond) do { if (!(cond)) { ++fails; std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } } while (0)
#define CHECK_NEAR(a, b, tol) do { const double _d = std::fabs((double)(a) - (double)(b)); \
    if (!(_d <= (tol))) { ++fails; std::fprintf(stderr, "FAIL %s:%d: %s ~ %s (|%.6g - %.6g| > %.6g)\n", \
        __FILE__, __LINE__, #a, #b, (double)(a), (double)(b), (double)(tol)); } } while (0)

using namespace ik2::sealkv;

// deterministic Gaussian source (Box-Muller over an LCG)
struct GaussGen {
    uint64_t s = 0x9E3779B97F4A7C15ULL;
    double next_u() { s = s * 6364136223846793005ULL + 1442695040888963407ULL; return (double)((s >> 11) + 1) / 9007199254740993.0; }
    double next() {
        const double u1 = next_u(), u2 = next_u();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * M_PI * u2);
    }
};

static void test_params() {
    Params p;
    CHECK(p.valid());
    CHECK(p.seal_delta() == 256);          // Delta = W (the paper seals at the window edge)
    Params bad = p; bad.D = 100;           // not a power of two
    CHECK(!bad.valid());
    bad = p; bad.bK = 3;
    CHECK(!bad.valid());
}

static void test_frame() {
    Params p;
    // N = 1000: sink [0,128), window [744,1000), middle [128,744) = 616 tokens = 38 complete blocks
    Frame f = frame_layout(1000, p);
    CHECK(f.p == 128 && f.r == 744 && f.mid == 616 && f.blocks == 38);
    // sealing fires when N - Delta - P is a multiple of B: N = 1008 -> due = 624 = 39*16
    CHECK(seal_due(38, 1008, p));
    CHECK(seal_due(0, 1008, p));
    // block 39 starts at 39*16 = 624 = due: complete, so it IS due (the middle holds 39 complete blocks)
    CHECK(seal_due(39, 1008, p));
    // block 40 starts at 640 > due = 624: not complete
    CHECK(!seal_due(40, 1008, p));
    // N = 1000: due = 616, 616 % 16 = 8 -> nothing due
    CHECK(!seal_due(0, 1000, p));
    CHECK(!seal_due(-1, 1008, p));
    // small N: window overlaps the sink
    Frame g = frame_layout(100, p);
    CHECK(g.p == 100 && g.r == 100 && g.mid == 0 && g.blocks == 0);
}

static void test_rht() {
    const int D = 128;
    const std::vector<int8_t> s = rht_signs(D);
    int neg = 0, pos = 0;
    for (int8_t v : s) { if (v < 0) ++neg; else ++pos; }
    CHECK(neg == D / 2 && pos == D / 2);    // exactly D/2 of each

    // rotation is orthogonal: preserves inner products and norms
    GaussGen g;
    std::vector<float> x(D), y(D);
    for (int i = 0; i < D; ++i) { x[i] = (float) g.next(); y[i] = (float) g.next(); }
    double dot0 = 0, nx0 = 0, ny0 = 0;
    for (int i = 0; i < D; ++i) { dot0 += (double) x[i] * y[i]; nx0 += (double) x[i] * x[i]; ny0 += (double) y[i] * y[i]; }
    rht_rotate(x.data(), D, s);
    rht_rotate(y.data(), D, s);
    double dot1 = 0, nx1 = 0, ny1 = 0;
    for (int i = 0; i < D; ++i) { dot1 += (double) x[i] * y[i]; nx1 += (double) x[i] * x[i]; ny1 += (double) y[i] * y[i]; }
    CHECK_NEAR(dot1, dot0, 1e-4 * std::fabs(dot0) + 1e-6);
    CHECK_NEAR(nx1, nx0, 1e-4 * nx0 + 1e-6);
    CHECK_NEAR(ny1, ny0, 1e-4 * ny0 + 1e-6);

    // the rotation is deterministic (seed zero)
    const std::vector<int8_t> s2 = rht_signs(D);
    CHECK(s == s2);
}

static void test_mean_record() {
    const int B = 16, D = 32, beta = 4;
    // a block with a known per-channel mean: channel 0 mean 2.0, channel 1 mean -1.0, rest zero
    std::vector<float> X(B * D, 0.0f);
    for (int t = 0; t < B; ++t) { X[t * D + 0] = 2.0f; X[t * D + 1] = -1.0f; }
    const MeanRecord r = mean_record(X.data(), B, D, beta);
    std::vector<float> mu_hat(D);
    mean_reconstruct(r, D, mu_hat.data());
    // quantization error bounded by m/2 (the codes span +-7 at beta=4, m = amax/7)
    const double tol = (double) r.m * 0.5 + 1e-6;
    CHECK_NEAR(mu_hat[0], 2.0, tol);
    CHECK_NEAR(mu_hat[1], -1.0, tol);
    CHECK_NEAR(mu_hat[5], 0.0, tol);
    CHECK(r.m > 0.0f);
    for (uint8_t c : r.u) CHECK(c <= 15);   // 2^beta - 1 max

    // zero block: mean record is all-zero (m = 0)
    std::vector<float> Z(B * D, 0.0f);
    const MeanRecord rz = mean_record(Z.data(), B, D, beta);
    CHECK(rz.m == 0.0f);
}

static void test_codebook() {
    const std::vector<float> c = codebook_lloyd(10, 1.0f);
    CHECK(c.size() == 1024);
    // monotone increasing
    bool mono = true;
    for (size_t i = 1; i < c.size(); ++i) if (c[i] < c[i - 1]) mono = false;
    CHECK(mono);
    // roughly symmetric, within the Gaussian's support (Lloyd tails reach ~6 sigma at 1024 levels)
    CHECK_NEAR(c[0], -c[1023], 0.05);
    CHECK(c[1023] < 8.0f && c[0] > -8.0f);
    // scalar quality on samples: quantizing N(0,1) to the nearest level gives ~8.8 effective bits
    // (the 10-bit Lloyd-Max quantizer; the paper's Table 1 metric)
    GaussGen g;
    double mse = 0;
    const int NS = 4096;
    for (int i = 0; i < NS; ++i) {
        const double zv = g.next();
        // nearest level by linear scan (1024 levels, 4096 samples: fine for a test)
        int best = 0;
        double bd = 1e30;
        for (int j = 0; j < 1024; ++j) { const double e = zv - c[j]; if (e * e < bd) { bd = e * e; best = j; } }
        (void) best;
        mse += bd;
    }
    mse /= NS;
    const double b_eff = ik2::sealkv::effective_bits((float) mse);
    std::printf("  codebook scalar b_eff=%.3f (10-bit Lloyd-Max on N(0,1))\n", b_eff);
    CHECK(b_eff > 7.5 && b_eff < 9.5);
}

// brute force over all 2^(b*T) circular bitstreams (small T only) - the ground truth for Eq. 1
static double brute_force(const float* z, int T, int b, const std::vector<float>& cb) {
    const int L = (int) std::log2((double) cb.size());
    const int n = b * T;
    double best = 1e300;
    const uint64_t total = 1ULL << n;
    for (uint64_t c = 0; c < total; ++c) {
        double d = 0;
        for (int i = 0; i < T; ++i) {
            int w = 0;
            for (int k = 0; k < L; ++k) w |= (int) ((c >> ((i * b + k) % n)) & 1) << k;
            const double e = z[i] - cb[w];
            d += e * e;
        }
        if (d < best) best = d;
    }
    return best;
}

static void test_viterbi_optimal() {
    // the exact encoder (enumeration) must equal the brute-force optimum of Eq. 1
    const std::vector<float> cb6 = codebook_lloyd(6, 1.0f);
    const std::vector<float> cb10 = codebook_lloyd(10, 1.0f);
    GaussGen g;
    struct Case { int T, b; const std::vector<float>* cb; };
    const Case cases[] = {
        {8, 2, &cb6}, {6, 4, &cb6}, {4, 4, &cb10},
    };
    for (const Case& cs : cases) {
        std::vector<float> z(cs.T);
        for (int i = 0; i < cs.T; ++i) z[i] = (float) g.next();
        const ViterbiResult ex = viterbi_encode_exact(z.data(), cs.T, cs.b, *cs.cb);
        CHECK(ex.ok);
        const double bf = brute_force(z.data(), cs.T, cs.b, *cs.cb);
        std::printf("  optimal T=%d b=%d: exact=%.6f brute=%.6f\n", cs.T, cs.b, ex.distortion, bf);
        CHECK_NEAR(ex.distortion, bf, 1e-4 * bf + 1e-9);
        // the reported distortion matches the stream recomputation (self-consistency)
        const int n = cs.b * cs.T, L = (int) std::log2((double) cb6.size());
        (void) L;
        double d2 = 0;
        const int LL = (cs.cb == &cb6) ? 6 : 10;
        for (int i = 0; i < cs.T; ++i) {
            int w = 0;
            for (int k = 0; k < LL; ++k) w |= (int) ex.stream[(i * cs.b + k) % n] << k;
            const double e = z[i] - (*cs.cb)[w];
            d2 += e * e;
        }
        CHECK_NEAR(ex.distortion, d2, 1e-4 * d2 + 1e-9);
    }
}

static void test_viterbi_fast() {
    // the fast encoder (fixed-point) is near-optimal, has no catastrophic tail windows, and is monotone
    // in the payload width b.  (The paper's Table 1 effective bits come from CPTC's specific construction,
    // BalIn 2026 - not reproducible from Eq. 1 alone; see docs/SEALKV.md.)
    const int T = 32;
    const std::vector<float> cb10 = codebook_lloyd(10, 1.0f);
    GaussGen g;
    std::vector<float> z(T);
    for (int i = 0; i < T; ++i) z[i] = (float) g.next();
    const ViterbiResult fast = viterbi_encode(z.data(), T, 4, cb10);
    const ViterbiResult exact = viterbi_encode_exact(z.data(), T, 4, cb10);
    CHECK(fast.ok && exact.ok);
    std::printf("  fast T=32 b=4: %.6f  exact: %.6f  (ratio %.3f)\n",
                fast.distortion, exact.distortion, fast.distortion / exact.distortion);
    // the fixed-point heuristic lands within ~2x of the optimum on Gaussian rows (measured); the exact
    // encoder is the ground truth (test_viterbi_optimal proves it equals brute force)
    CHECK(fast.distortion <= exact.distortion * 2.5 + 1e-6);
    // no catastrophic window: every window's squared error stays bounded (the tail-biting bug gave 8+)
    double worst = 0;
    for (int i = 0; i < T; ++i) {
        int w = 0;
        for (int k = 0; k < 10; ++k) w |= (int) fast.stream[(4 * i + k) % (4 * T)] << k;
        const double e = z[i] - cb10[w];
        worst = std::max(worst, e * e);
    }
    std::printf("  fast worst window err2=%.4f\n", worst);
    CHECK(worst < 0.5);
    // codes are the low b bits of each window
    for (int i = 0; i < T; ++i) {
        int w = 0;
        for (int k = 0; k < 10; ++k) w |= (int) fast.stream[(4 * i + k) % (4 * T)] << k;
        CHECK(fast.codes[i] == (uint8_t) (w & 15));
    }
    // monotone in b: more payload bits -> less distortion (same source, same table)
    const ViterbiResult b2 = viterbi_encode(z.data(), T, 2, cb10);
    CHECK(b2.ok);
    std::printf("  fast b=4: %.6f  b=2: %.6f  b_eff(b=4)=%.3f\n",
                fast.distortion, b2.distortion,
                ik2::sealkv::effective_bits((float) (fast.distortion / T)));
    CHECK(fast.distortion < b2.distortion);
}

static void test_seal_round_trip() {
    // a block of B tokens with a channel offset; seal each token, decode, and check the reconstruction
    // tracks the original far better than the raw scale alone (BMS + trellis at b=4 is near-lossless)
    const int B = 16, D = 64, beta = 4;
    const std::vector<float> cb = codebook_lloyd(10, 2.0008f);
    GaussGen g;
    std::vector<float> X(B * D);
    for (int t = 0; t < B; ++t) {
        for (int d = 0; d < D; ++d) {
            X[t * D + d] = (float) (1.5 + g.next());   // offset 1.5 on every channel + unit noise
        }
    }
    const MeanRecord r = mean_record(X.data(), B, D, beta);
    std::vector<float> mu_hat(D);
    mean_reconstruct(r, D, mu_hat.data());

    double err = 0, sig = 0;
    for (int t = 0; t < B; ++t) {
        const SealedToken st = seal_token(X.data() + t * D, mu_hat.data(), D, 4, cb, 2.0008f);
        CHECK(st.a > 0.0f);
        std::vector<float> xh(D);
        decode_token(st.stream, D, 4, 10, cb, st.a, mu_hat.data(), D, xh.data());
        for (int d = 0; d < D; ++d) {
            const double e = (double) xh[d] - X[t * D + d];
            err += e * e;
            sig += (double) X[t * D + d] * X[t * D + d];
        }
    }
    err /= (B * D); sig /= (B * D);
    std::printf("  seal round trip: err/sig = %.4f\n", err / sig);
    CHECK(err / sig < 0.02);   // near-lossless at 4 bits (the paper: effectively lossless at >= 3 bits)
}

static void test_fused_attention() {
    // dense-only positions: scores = q.k/sqrt(D), out = softmax-weighted v (the sealed machinery is inert)
    const int D = 8;
    GaussGen g;
    std::vector<float> q(D);
    for (int i = 0; i < D; ++i) q[i] = (float) g.next();
    std::vector<AttnPos> pos(4);
    for (auto& p : pos) { p.kbar.assign(D, 0.0f); p.vbar.assign(D, 0.0f); for (int i = 0; i < D; ++i) { p.kbar[i] = (float) g.next(); p.vbar[i] = (float) g.next(); } }
    const AttnResult r = fused_attention(q.data(), D, pos);
    // direct reference
    std::vector<double> s(4);
    double mx = -1e30;
    for (int t = 0; t < 4; ++t) {
        double d0 = 0;
        for (int i = 0; i < D; ++i) d0 += q[i] * pos[t].kbar[i];
        s[t] = d0 / std::sqrt((double) D);
        mx = std::max(mx, s[t]);
    }
    double l = 0;
    for (int t = 0; t < 4; ++t) l += std::exp(s[t] - mx);
    std::vector<double> o(D, 0);
    for (int t = 0; t < 4; ++t) {
        const double p = std::exp(s[t] - mx) / l;
        CHECK_NEAR(r.scores[t], s[t], 1e-5);
        for (int i = 0; i < D; ++i) o[i] += p * pos[t].vbar[i];
    }
    for (int i = 0; i < D; ++i) CHECK_NEAR(r.out[i], o[i], 1e-5);

    // sealed position with block means: score carries q.muK, output carries the block's mass * muV
    std::vector<AttnPos> sp(2);
    for (auto& p : sp) { p.kbar.assign(D, 0.0f); p.vbar.assign(D, 0.0f); for (int i = 0; i < D; ++i) p.kbar[i] = (float) g.next(); }
    sp[0].a = 2.0f; sp[0].muK.assign(D, 1.0f); sp[0].muV.assign(D, 0.5f); sp[0].block = 0;
    sp[1].a = 1.0f; sp[1].muK.assign(D, 0.0f); sp[1].muV.assign(D, 0.0f); sp[1].block = -1;
    const AttnResult r2 = fused_attention(q.data(), D, sp);
    // manual: score0 = (2*(q.k0bar) + q.muK)/sqrt(D); out = p0*a*v0bar + mass0*muV (block 0's rank-1 update)
    double kb0 = 0, kb1 = 0, mk = 0;
    for (int i = 0; i < D; ++i) { kb0 += q[i] * sp[0].kbar[i]; kb1 += q[i] * sp[1].kbar[i]; mk += q[i] * 1.0f; }
    const double l0 = (2.0 * kb0 + mk) / std::sqrt((double) D);
    const double l1 = kb1 / std::sqrt((double) D);
    const double mxx = std::max(l0, l1);
    const double pp0 = std::exp(l0 - mxx), pp1 = std::exp(l1 - mxx);
    const double ll = pp0 + pp1;
    CHECK_NEAR(r2.scores[0], l0, 1e-5);
    CHECK_NEAR(r2.scores[1], l1, 1e-5);
    const double mass0 = pp0 / ll;
    for (int i = 0; i < D; ++i) {
        // sp[0].vbar = 0 (sealed, a*vbar = 0); only block 0's mean enters: mass0 * 0.5
        const double expect = mass0 * 0.5;
        CHECK_NEAR(r2.out[i], expect, 1e-5);
    }
}

static void test_bit_accounting() {
    // Eq. 5: b + 16/D + (1/B)(beta_mu + 16/D + pi)
    // b=4, D=128, B=16, beta=4, pi=0:  4 + 0.125 + (4.125)/16 = 4.3828125
    CHECK_NEAR(sealed_bits_per_value(4, 128, 16, 4), 4.3828125, 1e-9);
    // the paper's 6.6x memory shrink at 2 bits: BF16 (16 bits) vs sealed b=2: 2 + 0.125 + 4.125/16 = 2.3828125
    const double ratio = 16.0 / sealed_bits_per_value(2, 128, 16, 4);
    std::printf("  2-bit memory ratio vs BF16: %.2fx\n", ratio);
    CHECK(ratio > 6.0 && ratio < 7.5);   // ~6.6x (the paper's headline, plus their pi padding)
    // effective bits helper
    CHECK_NEAR(effective_bits(0.25f), 1.0, 1e-9);
    CHECK_NEAR(effective_bits(1.0f / 256.0f), 4.0, 1e-9);
}

int main() {
    test_params();
    test_frame();
    test_rht();
    test_mean_record();
    test_codebook();
    test_viterbi_optimal();
    test_viterbi_fast();
    test_seal_round_trip();
    test_fused_attention();
    test_bit_accounting();
    if (fails) { std::fprintf(stderr, "%d FAILURES\n", fails); return 1; }
    std::printf("ik2_sealkv_test: all OK\n");
    return 0;
}