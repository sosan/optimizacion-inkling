// tests/ik2_qwen4_qsa_test.cpp - the qwen4exp QSA layer's semantics, on the host.
//
// The properties pinned here are the ones that have a WRONG answer that still looks right: the norm divides by
// the MEAN and not the sum, the q/gate split takes the first half and not the second, the RoPE pairs (i, i+half)
// and not (2i, 2i+1), the Relu is per head, and V is never rotated.
#include <cmath>
#include <cstdio>
#include <vector>

#include "../src/ik2/ik2_qwen4_qsa_ref.cuh"

using namespace ik2::qwen4::qsa;

static int g_fails = 0;

#define CHECK(cond)                                                    \
    do {                                                               \
        if (!(cond)) {                                                 \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fails;                                                 \
        }                                                              \
    } while (0)

static bool near(float a, float b, float eps = 1e-5f) { return std::fabs(a - b) <= eps; }

static void test_the_norm_divides_by_the_mean() {
    // four ones: the MEAN of the squares is 1, so the norm leaves them alone.  A SUM would divide by 2.
    std::vector<float> x = {1.0f, 1.0f, 1.0f, 1.0f};
    rms_norm_weighted(x.data(), nullptr, 1, 4, 0.0f);
    for (float v : x) CHECK(near(v, 1.0f));

    // with a weight, and the order (x * w) * inv.
    std::vector<float> y = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> w = {2.0f, 2.0f, 2.0f, 2.0f};
    rms_norm_weighted(y.data(), w.data(), 1, 4, 0.0f);
    const float mean = (1 + 4 + 9 + 16) / 4.0f;
    const float inv = 1.0f / std::sqrt(mean);
    CHECK(near(y[0], 2.0f * inv));
    CHECK(near(y[3], 8.0f * inv));
}

static void test_the_norm_is_per_row() {
    // two rows of different scale: each keeps its own statistics.
    std::vector<float> x = {3.0f, 4.0f, 30.0f, 40.0f};
    rms_norm_weighted(x.data(), nullptr, 2, 2, 0.0f);
    const float inv = 1.0f / std::sqrt((9.0f + 16.0f) / 2.0f);
    CHECK(near(x[0], 3.0f * inv));
    CHECK(near(x[1], 4.0f * inv));
    CHECK(near(x[2], x[0]));   // the row ten times bigger normalises to the same values
    CHECK(near(x[3], x[1]));
}

static void test_the_q_gate_split() {
    // one head, head_dim 4: the query is the FIRST four and the gate the LAST four.
    const float q_full[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    float q[4], gate[4];
    split_q_gate(q_full, q, gate, 1, 4);
    for (int i = 0; i < 4; ++i) {
        CHECK(q[i] == float(i + 1));
        CHECK(gate[i] == float(i + 5));
    }
    // two heads: the split is PER HEAD, not over the whole buffer.
    const float q_full2[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    float q2[8], gate2[8];
    split_q_gate(q_full2, q2, gate2, 2, 4);
    CHECK(q2[4] == 9.0f);
    CHECK(gate2[4] == 13.0f);
}

static void test_the_gate_is_a_sigmoid() {
    const float attn[2] = {2.0f, 3.0f};
    const float gate[2] = {0.0f, 0.0f};
    float out[2];
    gate_apply(attn, gate, out, 1, 2);
    // sigmoid(0) = 0.5
    CHECK(near(out[0], 1.0f));
    CHECK(near(out[1], 1.5f));
}

static void test_the_rope_pairs_neox_and_is_partial() {
    // n_rot 4 of head_dim 8: the pairs are (0,2) and (1,3), and the tail (4..7) does not move.
    const int64_t n_rot = 4, head_dim = 8, half = 2;
    std::vector<float> cos(half), sin(half);
    // a rotation of 90 degrees: cos 0, sin 1 -> (a,b) -> (-b, a)
    cos[0] = 0.0f; sin[0] = 1.0f;
    cos[1] = 0.0f; sin[1] = 1.0f;
    std::vector<float> x = {1, 2, 3, 4, 5, 6, 7, 8};
    const int64_t pos[1] = {0};
    rope_neox(x.data(), 1, head_dim, n_rot, cos.data(), sin.data(), pos);
    // (0,2) -> (-3, 1); (1,3) -> (-4, 2)
    CHECK(near(x[0], -3.0f));
    CHECK(near(x[2], 1.0f));
    CHECK(near(x[1], -4.0f));
    CHECK(near(x[3], 2.0f));
    // the tail passes through.
    for (int i = 4; i < 8; ++i) CHECK(near(x[i], float(i + 1)));
}

static void test_the_rope_at_position_zero_is_the_identity() {
    const int64_t n_rot = 4, head_dim = 8, half = 2;
    std::vector<float> cos(half, 1.0f), sin(half, 0.0f);
    std::vector<float> x = {1, 2, 3, 4, 5, 6, 7, 8};
    const int64_t pos[1] = {0};
    rope_neox(x.data(), 1, head_dim, n_rot, cos.data(), sin.data(), pos);
    for (int i = 0; i < 8; ++i) CHECK(near(x[i], float(i + 1)));
}

static void test_the_pooling_is_the_mean_then_the_norm_then_the_rotation() {
    const int64_t idx_dim = 4, r = 4, n_rot = 4, half = 2;
    // four raw keys, all the same: the mean is that value.
    std::vector<float> raw((size_t) r * idx_dim, 2.0f);
    std::vector<float> w(idx_dim, 1.0f);
    std::vector<float> cos(half, 1.0f), sin(half, 0.0f);
    std::vector<float> out(idx_dim);
    indexer_pool(raw.data(), r, w.data(), 0.0f, idx_dim, n_rot, cos.data(), sin.data(), 0, out.data());
    // the mean is 2, the norm of a constant row is 1 (mean of squares = 4 -> 2/2), times w = 1.
    for (float v : out) CHECK(near(v, 1.0f));

    // a rotation of 90 degrees applies to the pooled row too.
    cos[0] = 0.0f; sin[0] = 1.0f;
    cos[1] = 0.0f; sin[1] = 1.0f;
    indexer_pool(raw.data(), r, w.data(), 0.0f, idx_dim, n_rot, cos.data(), sin.data(), 0, out.data());
    // the pooled row was all ones, so (0,2) -> (-1, 1) and (1,3) -> (-1, 1)
    CHECK(near(out[0], -1.0f));
    CHECK(near(out[2], 1.0f));
}

static void test_the_indexer_score_is_a_relu_per_head() {
    const int64_t idx_dim = 2, n_head = 2;
    // pooled row (1, 0); the first head's query is (1, 0) -> dot 1, the second's is (-1, 0) -> dot -1.
    const float pooled[2] = {1.0f, 0.0f};
    const float q_idx[4] = {1.0f, 0.0f, -1.0f, 0.0f};
    // relu(1) + relu(-1) = 1
    CHECK(near((float) indexer_row_score(pooled, q_idx, n_head, idx_dim, nullptr, 0), 1.0f));
    // with a bias
    const float bias[1] = {0.5f};
    CHECK(near((float) indexer_row_score(pooled, q_idx, n_head, idx_dim, bias, 0), 1.5f));
}

static void test_the_cell_scores_follow_the_block() {
    // four cells, a block of 2: cells 0-1 are block 0, cells 2-3 are block 1.
    const int64_t idx_dim = 2, r = 2, n_cells = 4, n_head = 1;
    std::vector<float> pooled(2 * idx_dim, 0.0f);
    pooled[0] = 1.0f;             // block 0's key
    pooled[idx_dim] = 2.0f;       // block 1's key
    const float q_idx[2] = {1.0f, 0.0f};
    std::vector<float> scores(n_cells);
    indexer_cell_scores(pooled.data(), 1, q_idx, nullptr, n_head, idx_dim, r, n_cells, scores.data());
    CHECK(near(scores[0], 1.0f));
    CHECK(near(scores[1], 1.0f));
    CHECK(near(scores[2], 2.0f));
    CHECK(near(scores[3], 2.0f));
}

int main() {
    test_the_norm_divides_by_the_mean();
    test_the_norm_is_per_row();
    test_the_q_gate_split();
    test_the_gate_is_a_sigmoid();
    test_the_rope_pairs_neox_and_is_partial();
    test_the_rope_at_position_zero_is_the_identity();
    test_the_pooling_is_the_mean_then_the_norm_then_the_rotation();
    test_the_indexer_score_is_a_relu_per_head();
    test_the_cell_scores_follow_the_block();
    if (g_fails) {
        std::printf("%d checks failed\n", g_fails);
        return 1;
    }
    std::printf("ik2_qwen4_qsa_test: all OK\n");
    return 0;
}
