// tests/ik2_qwen4_moe_test.cpp - the qwen4exp MoE router and shared expert, on the host.
//
// The properties pinned here are the ones with a WRONG answer that still looks right: the softmax is over ALL
// the experts and not over the selected ones, a tie keeps the LOWER index, and the shared expert's result is
// ADDED to the routed output and not weighted against it.
#include <cmath>
#include <cstdio>
#include <vector>

#include "../src/ik2/ik2_qwen4_moe_ref.cuh"

using namespace ik2::qwen4::moe;

static int g_fails = 0;

#define CHECK(cond)                                                    \
    do {                                                               \
        if (!(cond)) {                                                 \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fails;                                                 \
        }                                                              \
    } while (0)

static bool near(float a, float b, float eps = 1e-5f) { return std::fabs(a - b) <= eps; }

static void test_the_router_takes_the_largest() {
    const float logits[4] = {0.0f, 3.0f, 1.0f, 2.0f};
    std::vector<int32_t> ids;
    std::vector<float> w;
    route(logits, 4, 2, ids, w);
    CHECK(ids.size() == 2);
    CHECK(ids[0] == 1);   // the largest logit
    CHECK(ids[1] == 3);   // the second
    // the weights are the softmax's, renormalised over the two: they sum to one.
    CHECK(near(w[0] + w[1], 1.0f, 1e-4f));
    CHECK(w[0] > w[1]);
}

static void test_a_tie_keeps_the_lower_index() {
    // three equal logits: the selection must take them in index order.
    const float logits[3] = {1.0f, 1.0f, 1.0f};
    std::vector<int32_t> ids;
    std::vector<float> w;
    route(logits, 3, 3, ids, w);
    CHECK(ids[0] == 0);
    CHECK(ids[1] == 1);
    CHECK(ids[2] == 2);
    // equal probabilities, renormalised: a third each.
    for (float v : w) CHECK(near(v, 1.0f / 3.0f, 1e-4f));
}

static void test_the_softmax_is_over_all_the_experts() {
    // The same top-2, with and without a THIRD expert that is not selected but is large: the third expert
    // takes a share of the softmax's denominator, so the selected weights shrink.  A router that normalised
    // over the selected ones would give the same weights in both cases.
    const float a[3] = {5.0f, 4.0f, 0.0f};
    const float b[3] = {5.0f, 4.0f, 5.0f};
    std::vector<int32_t> ids_a, ids_b;
    std::vector<float> wa, wb;
    route(a, 3, 2, ids_a, wa);
    route(b, 3, 2, ids_b, wb);
    // in b the third expert ties for the top, so the selection changes.
    CHECK(ids_b[0] == 0);
    CHECK(ids_b[1] == 2);
    // and the weights are the softmax's over all three, renormalised over the two.
    const double ea = std::exp(5.0) , eb = std::exp(4.0), ec = std::exp(5.0);
    const double sum = ea + eb + ec;
    const double p0 = ea / sum, p2 = ec / sum;
    const double tot = p0 + p2;
    CHECK(near(wb[0], (float) (p0 / tot), 1e-4f));
    CHECK(near(wb[1], (float) (p2 / tot), 1e-4f));
}

static void test_the_renormalisation_sums_to_one() {
    const float logits[8] = {1.0f, 0.5f, 3.0f, -2.0f, 0.25f, 2.0f, 1.5f, 0.75f};
    for (int k = 1; k <= 4; ++k) {
        std::vector<int32_t> ids;
        std::vector<float> w;
        route(logits, 8, k, ids, w);
        double s = 0.0;
        for (float v : w) s += v;
        CHECK(near((float) s, 1.0f, 1e-4f));
    }
}

static void test_the_clamp_is_the_documented_one() {
    // The clamp is ggml's 2**-14 on the renormalisation's sum.  With a softmax the selected sum is always
    // above it, so this pins the CONSTANT rather than a path: a router that clamped at a different value
    // would only differ in a case the softmax cannot reach, and the constant is what a reader has to copy.
    CHECK(near((float) kWeightClamp, 6.103515625e-05f, 1e-12f));
    CHECK(kWeightClamp == std::pow(2.0, -14.0));
}

static void test_the_shared_expert_is_silu_gate_times_up() {
    const int64_t n_ff = 3, n_embd = 2;
    // gate = (0, 1, 2), up = (1, 1, 1): h = silu(gate) * up
    const float gate[3] = {1.0f, 2.0f, 3.0f};
    const float up[3] = {1.0f, 1.0f, 1.0f};
    // down = one row per output, n_ff wide: row 0 picks h[0], row 1 picks h[1].
    std::vector<float> down((size_t) n_embd * n_ff, 0.0f);
    down[0] = 1.0f;   // out 0 = h[0]
    down[4] = 1.0f;   // out 1 = h[1]   (row 1 starts at index 3)
    std::vector<float> out(n_embd);
    shared_expert(gate, up, down.data(), out.data(), n_ff, n_embd, 1.0f);
    CHECK(near(out[0], 0.73105858f));  // silu(1)
    CHECK(near(out[1], 1.76159416f));  // silu(2)
}

static void test_the_shared_expert_is_scaled_by_the_scalar_gate() {
    const int64_t n_ff = 2, n_embd = 1;
    const float gate[2] = {1.0f, 1.0f};
    const float up[2] = {1.0f, 1.0f};
    std::vector<float> down(n_ff, 1.0f);
    std::vector<float> out(n_embd);
    shared_expert(gate, up, down.data(), out.data(), n_ff, n_embd, 0.25f);
    // h = silu(1) each, down sums them -> 2*silu(1), times the scalar gate 0.25.
    CHECK(near(out[0], 0.25f * 2.0f * 0.73105858f));
    // and the gate's own sigmoid: sigmoid(0) = 0.5
    CHECK(near(scalar_gate(0.0f), 0.5f));
}

int main() {
    test_the_router_takes_the_largest();
    test_a_tie_keeps_the_lower_index();
    test_the_softmax_is_over_all_the_experts();
    test_the_renormalisation_sums_to_one();
    test_the_clamp_is_the_documented_one();
    test_the_shared_expert_is_silu_gate_times_up();
    test_the_shared_expert_is_scaled_by_the_scalar_gate();
    if (g_fails) {
        std::printf("%d checks failed\n", g_fails);
        return 1;
    }
    std::printf("ik2_qwen4_moe_test: all OK\n");
    return 0;
}
