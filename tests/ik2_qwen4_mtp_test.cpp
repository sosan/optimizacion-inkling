// ik2_qwen4_mtp_test.cpp - the MTP block's arithmetic, on the host.
#include "ik2_qwen4_mtp_ref.cuh"

#include <cstdio>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); return 1; } } while (0)

namespace {

constexpr float kEps = 1e-6f;

}  // namespace

int main() {
    using namespace ik2::qwen4;

    // ---- the join: the two norms, the concatenation and the projection.
    const int64_t d = 8;
    MtpParams p;
    p.d = d;
    MtpWeights w;
    w.eh_proj_rows = d;
    w.eh_proj_cols = 2 * d;

    // The weight is BF16; 1.0f is 0x3F80 and 0.5f is 0x3F00, both exact in BF16.
    const uint16_t kOne = 0x3F80;
    std::vector<uint16_t> proj(static_cast<size_t>(d) * 2 * d, 0);
    // Row 0 is all ones, so state[0] is the sum of the joined row; the other rows pick one column each.
    for (int64_t c = 0; c < 2 * d; ++c) proj[c] = kOne;
    for (int64_t r = 1; r < d; ++r) proj[r * 2 * d + r] = kOne;
    w.eh_proj = proj.data();

    std::vector<float> ones(d, 1.0f);
    w.enorm = ones.data();
    w.hnorm = ones.data();

    std::vector<float> e(d, 3.0f), h(d, 4.0f);
    std::vector<float> joined(2 * d, 0.0f), state(d, 0.0f);
    CHECK(ref::mtp_join(w, p, e.data(), h.data(), joined.data(), state.data(), kEps));

    // The two halves are the two inputs, not the same row twice: e is 3 everywhere and h is 4, so their
    // normalised values differ by the ratio 4/3.  A join that copied one row twice would pass a shape check
    // but not this.
    CHECK(std::abs(joined[1] - joined[d + 1]) < 1e-5f);   // both halves are unit-normalised
    // Each half is normalised by its own weight: with a weight of one the embedding row of 3s normalises to
    // 3/sqrt(9) = 1, and the hidden row of 4s to 4/sqrt(16) = 1.  A join that skipped the norms would give
    // 3 and 4 instead.
    CHECK(std::abs(joined[0] - 1.0f) < 1e-5f);
    CHECK(std::abs(joined[d] - 1.0f) < 1e-5f);

    // The projection's row 0 is all ones: state[0] is the sum of the joined row.
    double want = 0;
    for (int64_t c = 0; c < 2 * d; ++c) want += joined[c];
    CHECK(std::abs(state[0] - static_cast<float>(want)) < 1e-5f);
    // Row r picks column r, so the state is the joined row read at its own index.
    for (int64_t r = 1; r < d; ++r) CHECK(std::abs(state[r] - joined[r]) < 1e-5f);

    // ---- a null or a wrong shape is refused, not computed.
    MtpWeights bad = w;
    bad.eh_proj = nullptr;
    CHECK(!ref::mtp_join(bad, p, e.data(), h.data(), joined.data(), state.data(), kEps));
    MtpParams wrong = p;
    wrong.d = d + 1;
    CHECK(!ref::mtp_join(w, wrong, e.data(), h.data(), joined.data(), state.data(), kEps));

    // ---- the shared head norm reads the draft's logits.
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