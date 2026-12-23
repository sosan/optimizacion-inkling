// ik2_qwen4_mtp_test.cpp - the MTP block's arithmetic, on the host.
#include "ik2_qwen4_mtp_ref.cuh"

#include <cmath>
#include <cstdio>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); return 1; } } while (0)

namespace {

constexpr float kEps = 1e-6f;

}  // namespace

int main() {
    using namespace ik2::qwen4;

    // ---- the join: the two norms (per stream, one RMS over the WHOLE stack), the concatenation and the
    // projection.  hc = 2 streams of n = 4, which is enough to tell a per-stream join from a collapsed one.
    const int64_t n = 4, hc = 2;
    MtpParams p;
    p.d = n;
    p.hc = hc;
    MtpWeights w;
    w.eh_proj_rows = n;
    w.eh_proj_cols = 2 * n;

    // The weight is BF16; 1.0f is 0x3F80, exact in BF16.  Row 0 is all ones (the state is the joined row's
    // sum); row r (r >= 1) picks column r.
    const uint16_t kOne = 0x3F80;
    std::vector<uint16_t> proj(static_cast<size_t>(n) * 2 * n, 0);
    for (int64_t c = 0; c < 2 * n; ++c) proj[c] = kOne;
    for (int64_t r = 1; r < n; ++r) proj[r * 2 * n + r] = kOne;
    w.eh_proj = proj.data();

    std::vector<float> enw(n, 1.0f), hnw(static_cast<size_t>(hc * n), 1.0f);
    w.enorm = enw.data();
    w.hnorm = hnw.data();

    // e is 3 everywhere -> e_norm = 1 everywhere (rms 3).  The stack is 2s in stream 0 and 4s in stream 1, so
    // the one RMS over the whole 8-element stack is sqrt((4*4 + 4*16)/8) = sqrt(10) and each stream's normed
    // residual is 2/sqrt(10) and 4/sqrt(10) - a 1:2 ratio, which a collapsed (mean) stack could not give.
    std::vector<float> e(n, 3.0f), h(static_cast<size_t>(hc * n), 0.0f);
    for (int64_t j = 0; j < n; ++j) h[j] = 2.0f;
    for (int64_t j = n; j < 2 * n; ++j) h[j] = 4.0f;

    std::vector<float> joined(static_cast<size_t>(hc * 2 * n), 0.0f), state(static_cast<size_t>(hc * n), 0.0f);
    CHECK(ref::mtp_join(w, p, e.data(), h.data(), joined.data(), state.data(), kEps));

    // The embedding's norm is the same for every stream (the reference repeats it): stream 0's first half and
    // stream 1's first half are both 1.
    for (int64_t j = 0; j < n; ++j) {
        CHECK(std::abs(joined[j] - 1.0f) < 1e-5f);
        CHECK(std::abs(joined[2 * n + j] - 1.0f) < 1e-5f);
    }
    // The residual halves are per stream: 2/sqrt(10) then 4/sqrt(10), a 1:2 ratio.
    const float kInv = 1.0f / std::sqrt(10.0f);
    for (int64_t j = 0; j < n; ++j) {
        CHECK(std::abs(joined[n + j] - 2.0f * kInv) < 1e-5f);
        CHECK(std::abs(joined[3 * n + j] - 4.0f * kInv) < 1e-5f);
    }
    // Row 0 is all ones: each stream's state[0] is its joined row's sum.
    for (int64_t c = 0; c < hc; ++c) {
        double want = 0;
        for (int64_t k = 0; k < 2 * n; ++k) want += joined[c * 2 * n + k];
        CHECK(std::abs(state[c * n + 0] - static_cast<float>(want)) < 1e-5f);
        // Row r picks column r, so the state is the joined row read at its own index.
        for (int64_t r = 1; r < n; ++r) CHECK(std::abs(state[c * n + r] - joined[c * 2 * n + r]) < 1e-5f);
    }

    // ---- a null or a wrong shape is refused, not computed.
    MtpWeights bad = w;
    bad.eh_proj = nullptr;
    CHECK(!ref::mtp_join(bad, p, e.data(), h.data(), joined.data(), state.data(), kEps));
    MtpParams wrong = p;
    wrong.d = n + 1;
    CHECK(!ref::mtp_join(w, wrong, e.data(), h.data(), joined.data(), state.data(), kEps));
    wrong = p;
    wrong.hc = 0;
    CHECK(!ref::mtp_join(w, wrong, e.data(), h.data(), joined.data(), state.data(), kEps));

    // ---- the shared head norm reads the draft's logits.
    const int64_t d = n;
    std::vector<float> hnorms(d, 1.0f);
    w.shared_head_norm = hnorms.data();
    std::vector<float> head(static_cast<size_t>(4) * d, 0.0f);
    for (int64_t v = 0; v < 4; ++v) head[static_cast<size_t>(v) * d] = 1.0f;   // row v picks column 0
    std::vector<float> hidden(d, 2.0f);
    std::vector<float> logits(4, 0.0f);
    ref::mtp_logits(w, d, hidden.data(), head.data(), 4, kEps, logits.data());
    for (int v = 0; v < 4; ++v) CHECK(logits[v] == logits[0]);

    // ---- the draft depth: the block gives one token, never more.
    CHECK(mtp_draft_depth(0) == 0);
    CHECK(mtp_draft_depth(1) == 1);
    CHECK(mtp_draft_depth(8) == 1);
    CHECK(mtp_draft_depth(-3) == 0);

    std::printf("ik2_qwen4_mtp_test: all OK\n");
    return 0;
}
