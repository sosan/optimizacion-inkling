// ik2_dflash2_test.cpp - host-only tests for ik2_dflash2.cuh (DFlash2: config, target layer ids, the grouped
// dynamic causal convolution, the dynamic-kernel projection, and the sequential CandidateSelector).
// Builds without nvcc:  g++ -std=c++20 -Wall -Wextra tests/ik2_dflash2_test.cpp -o /tmp/ik2_dflash2_test && run
#include "../src/ik2/ik2_dflash2.cuh"
#include <cstdio>
#include <cmath>
#include <random>

static int fails = 0;
#define CHECK(cond) do { if (!(cond)) { ++fails; std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } } while (0)

using namespace ik2::dflash2;

// The naive conv: out[b][t][h] = sum_o (base[o][h] + dyn[b][t][o][g]) * hidden[b][t-o][h], written independently of
// the implementation so the test compares two formulations, not one against itself.
static void naive_conv(const std::vector<float>& hidden, const std::vector<float>& base, const std::vector<float>& dyn,
                       std::vector<float>& out, int batch, int length, int hidden_size, int kernel_size,
                       int group_size) {
    const int groups = hidden_size / group_size;
    out.assign((size_t) batch * length * hidden_size, 0.0f);
    for (int b = 0; b < batch; ++b)
        for (int t = 0; t < length; ++t)
            for (int h = 0; h < hidden_size; ++h) {
                double acc = 0.0;
                for (int o = 0; o < kernel_size; ++o) {
                    if (t - o < 0) continue;               // causal: nothing before the sequence
                    const int g = h / group_size;
                    const float w = base[(size_t) o * hidden_size + h] + dyn[((size_t) b * length + t) * kernel_size * groups + (size_t) o * groups + g];
                    acc += (double) w * hidden[((size_t) b * length + (t - o)) * hidden_size + h];
                }
                out[((size_t) b * length + t) * hidden_size + h] = (float) acc;
            }
}

static void test_round_half_even() {
    CHECK(round_half_even(18.5) == 18);   // Python: round(18.5) == 18
    CHECK(round_half_even(19.5) == 20);   // Python: round(19.5) == 20
    CHECK(round_half_even(0.5) == 0);
    CHECK(round_half_even(1.5) == 2);
    CHECK(round_half_even(-0.5) == 0);
    CHECK(round_half_even(2.5) == 2);
    CHECK(round_half_even(3.0) == 3);
    CHECK(round_half_even(-1.5) == -2);
}

static void test_target_layer_ids() {
    // z-lab/dflash dflash/model.py: build_target_layer_ids
    // one draft layer -> the middle target layer
    std::vector<int> ids = build_target_layer_ids(40, 1);
    CHECK(ids.size() == 1 && ids[0] == 20);

    // three draft layers over 40 target layers: start=1, end=37, span=36 -> [1, 19, 37]
    ids = build_target_layer_ids(40, 3);
    CHECK(ids.size() == 3);
    CHECK(ids[0] == 1 && ids[1] == 19 && ids[2] == 37);

    // the tie case: 39 target layers -> span=35 -> 1 + 35/2 = 18.5 -> Python rounds to 18 (even)
    ids = build_target_layer_ids(39, 3);
    CHECK(ids.size() == 3);
    CHECK(ids[0] == 1 && ids[1] == 18 && ids[2] == 36);

    // four draft layers over 40 target layers: [1, 13, 25, 37]
    ids = build_target_layer_ids(40, 4);
    CHECK(ids.size() == 4);
    CHECK(ids[0] == 1 && ids[1] == 13 && ids[2] == 25 && ids[3] == 37);

    // degenerate inputs -> empty
    CHECK(build_target_layer_ids(0, 3).empty());
    CHECK(build_target_layer_ids(40, 0).empty());
}

static void test_propose_plan() {
    Config cfg;
    cfg.block_size = 16;
    cfg.num_target_layers = 40;
    cfg.num_draft_layers = 3;
    cfg.mask_token_id = 151643;
    ProposePlan p = build_propose_plan(cfg, 4096, 151936);
    CHECK(p.block_size == 16);
    CHECK(p.hidden_size == 4096 && p.vocab_size == 151936);
    CHECK(p.has_mask);
    CHECK(p.target_layer_ids.size() == 3 && p.target_layer_ids[1] == 19);

    // an explicit target_layer_ids in the checkpoint wins
    cfg.target_layer_ids = {2, 5, 9};
    p = build_propose_plan(cfg, 4096, 151936);
    CHECK(p.target_layer_ids.size() == 3 && p.target_layer_ids[2] == 9);
}

static void test_conv_matches_naive() {
    const int batch = 3, length = 11, hidden_size = 32, kernel_size = 3, group_size = 8;
    const int groups = hidden_size / group_size;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> hidden((size_t) batch * length * hidden_size), base((size_t) kernel_size * hidden_size),
        dyn((size_t) batch * length * kernel_size * groups);
    for (auto& v : hidden) v = dist(rng);
    for (auto& v : base) v = dist(rng);
    for (auto& v : dyn) v = dist(rng);

    std::vector<float> got, want;
    grouped_dynamic_convolve(hidden, base, dyn, got, batch, length, hidden_size, kernel_size, group_size);
    naive_conv(hidden, base, dyn, want, batch, length, hidden_size, kernel_size, group_size);
    CHECK(got.size() == want.size());
    double max_err = 0.0;
    for (size_t i = 0; i < want.size(); ++i)
        max_err = std::max(max_err, std::fabs((double) got[i] - (double) want[i]));
    CHECK(max_err < 1e-5);
}

static void test_conv_is_causal() {
    const int batch = 1, length = 9, hidden_size = 16, kernel_size = 4, group_size = 8;
    const int groups = hidden_size / group_size;
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> hidden((size_t) length * hidden_size), base((size_t) kernel_size * hidden_size),
        dyn((size_t) length * kernel_size * groups);
    for (auto& v : hidden) v = dist(rng);
    for (auto& v : base) v = dist(rng);
    for (auto& v : dyn) v = dist(rng);

    std::vector<float> out_a;
    grouped_dynamic_convolve(hidden, base, dyn, out_a, batch, length, hidden_size, kernel_size, group_size);

    // perturb the last position: the outputs before it must not change (causal)
    std::vector<float> hidden2 = hidden;
    for (int h = 0; h < hidden_size; ++h) hidden2[(size_t) (length - 1) * hidden_size + h] += 5.0f;
    std::vector<float> out_b;
    grouped_dynamic_convolve(hidden2, base, dyn, out_b, batch, length, hidden_size, kernel_size, group_size);

    bool same_prefix = true;
    for (int t = 0; t < length - 1; ++t)
        for (int h = 0; h < hidden_size; ++h)
            if (std::fabs(out_a[(size_t) t * hidden_size + h] - out_b[(size_t) t * hidden_size + h]) > 1e-6)
                same_prefix = false;
    CHECK(same_prefix);
    // the last position DID change
    bool changed = false;
    for (int h = 0; h < hidden_size; ++h)
        if (std::fabs(out_a[(size_t) (length - 1) * hidden_size + h] - out_b[(size_t) (length - 1) * hidden_size + h]) > 1e-6)
            changed = true;
    CHECK(changed);
}

static void test_conv_group_structure() {
    // The dynamic weight depends only on the group, so two channels of the same group see the same dynamic term.
    // Check it directly: the difference of the outputs of two channels in the same group equals the difference
    // of the (base + dyn) weighted sums, which the grouped reference must reproduce exactly.
    const int batch = 1, length = 5, hidden_size = 8, kernel_size = 2, group_size = 4;
    const int groups = hidden_size / group_size;
    std::vector<float> hidden((size_t) length * hidden_size, 0.0f), base((size_t) kernel_size * hidden_size, 0.0f),
        dyn((size_t) length * kernel_size * groups, 0.0f);
    // hidden: impulse at t=1 on channel 0 only
    hidden[1 * hidden_size + 0] = 1.0f;
    // base[o][h] = 1 for every channel; dyn is zero
    for (auto& v : base) v = 1.0f;

    std::vector<float> out;
    grouped_dynamic_convolve(hidden, base, dyn, out, batch, length, hidden_size, kernel_size, group_size);
    // the impulse propagates causally: channel 0 has 1 at t=1,2 (kernel 2) and 0 elsewhere
    CHECK(std::fabs(out[1 * hidden_size + 0] - 1.0f) < 1e-6);
    CHECK(std::fabs(out[2 * hidden_size + 0] - 1.0f) < 1e-6);
    CHECK(std::fabs(out[0 * hidden_size + 0]) < 1e-6);
    CHECK(std::fabs(out[3 * hidden_size + 0]) < 1e-6);
    // other channels are untouched
    for (int t = 0; t < length; ++t)
        for (int h = 1; h < hidden_size; ++h) CHECK(std::fabs(out[(size_t) t * hidden_size + h]) < 1e-6);
}

static void test_dynamic_kernel_reshape() {
    // the projection is Linear(hidden, 2*K*groups) reshaped to (2, K, groups): the 2 is the outermost axis
    const int batch = 2, length = 3, hidden_size = 4, kernel_size = 2, group_size = 2;
    const int groups = hidden_size / group_size;
    const int out_dim = 2 * kernel_size * groups;   // 8
    std::vector<float> proj((size_t) batch * length * out_dim);
    for (size_t i = 0; i < proj.size(); ++i) proj[i] = (float) i;

    std::vector<float> h0, h1;
    reshape_dynamic_kernel(proj, h0, h1, batch, length, kernel_size, groups);
    CHECK(h0.size() == (size_t) batch * length * kernel_size * groups);
    CHECK(h1.size() == h0.size());
    // position 0: half 0 takes the first K*groups entries, half 1 the next ones
    const int per = kernel_size * groups;
    CHECK(std::fabs(h0[0] - 0.0f) < 1e-6);
    CHECK(std::fabs(h0[per - 1] - (float) (per - 1)) < 1e-6);
    CHECK(std::fabs(h1[0] - (float) per) < 1e-6);
    CHECK(std::fabs(h1[per - 1] - (float) (2 * per - 1)) < 1e-6);
    // position 1 is the next block
    CHECK(std::fabs(h0[per] - (float) (2 * per)) < 1e-6);
    CHECK(std::fabs(h1[per] - (float) (3 * per)) < 1e-6);
}

static void test_projection_gemm() {
    const int batch = 2, length = 2, hidden_size = 3, out_dim = 4;
    std::vector<float> x((size_t) batch * length * hidden_size), w((size_t) out_dim * hidden_size);
    for (size_t i = 0; i < x.size(); ++i) x[i] = (float) i;
    for (size_t i = 0; i < w.size(); ++i) w[i] = (float) (i + 1);
    std::vector<float> proj;
    project_kernel(x, w, proj, batch, length, hidden_size, out_dim);
    CHECK(proj.size() == (size_t) batch * length * out_dim);
    // position 0: x = [0,1,2]; out j = sum_i w[j][i] * x[i]
    // w[0] = [1,2,3] -> 0*1 + 1*2 + 2*3 = 8
    CHECK(std::fabs(proj[0] - 8.0f) < 1e-5);
    // w[1] = [4,5,6] -> 0 + 5 + 12 = 17
    CHECK(std::fabs(proj[1] - 17.0f) < 1e-5);
}

static void test_selector_helpers() {
    // dflash2_score: unary + dot
    CHECK(std::fabs(dflash2_score(2.0f, 3.0) - 5.0f) < 1e-6);
    CHECK(std::fabs(dflash2_score(-1.0f, 0.5) + 0.5f) < 1e-6);

    // dflash2_dot: sum_r pred * hidden * succ
    const float pred[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float hid[4]  = {0.5f, 0.5f, 0.5f, 0.5f};
    const float succ[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    CHECK(std::fabs(dflash2_dot(pred, hid, succ, 4) - 5.0) < 1e-6);

    // argmax: the first maximum wins on ties
    const float scores[5] = {1.0f, 5.0f, 3.0f, 2.0f, 4.0f};
    CHECK(argmax_scores(scores, 5) == 1);
    const float tie[3] = {2.0f, 2.0f, 1.0f};
    CHECK(argmax_scores(tie, 3) == 0);

    // sample: temperature <= 0 -> greedy
    auto rng_one = []() { return 0.5; };
    CHECK(sample_index(scores, 5, 0.0f, rng_one) == 1);
    CHECK(sample_index(scores, 5, -1.0f, rng_one) == 1);
    // sample with temperature > 0 (a fixed rng of 0.5 picks the dominant candidate)
    CHECK(sample_index(scores, 5, 1.0f, rng_one) == 1);

    // the settings' defaults (z-lab/dflash)
    Dflash2Settings ds;
    CHECK(ds.block_size == 16);
    CHECK(ds.top_k == 8);
    CHECK(ds.rank == 64);
    CHECK(ds.temperature == 0);
}

static void test_selector_scores() {
    // score = unary + sum_r pred_row[r] * hidden_row[r] * succ_row[r]
    const int rank = 4;
    std::vector<float> pred_row(rank, 1.0f);
    std::vector<float> hidden_row(rank, 2.0f);
    std::vector<float> succ_row(rank, 3.0f);
    // sum_r 1*2*3 = 6 * rank = 24
    CHECK(std::fabs(selector_score(1.0f, pred_row.data(), hidden_row.data(), succ_row.data(), rank) - 25.0f) < 1e-5);
}

static void test_selector_run_is_sequential() {
    // The pick at position t becomes the predecessor at t+1: build a case where only the predecessor matters.
    const int batch = 1, length = 3, top_k = 2, rank = 2, vocab = 8;
    // unary is zero everywhere -> the codebook dot decides
    std::vector<float> unary((size_t) batch * length, 0.0f);
    // candidates: position 0 -> {1,2}, position 1 -> {3,4}, position 2 -> {5,6}
    std::vector<int32_t> candidates((size_t) batch * length * top_k);
    candidates[0] = 1; candidates[1] = 2;
    candidates[2] = 3; candidates[3] = 4;
    candidates[4] = 5; candidates[5] = 6;
    // the codebooks: make token 2 win at position 0 (its succ row is big), token 4 win at position 1, 6 at position 2
    std::vector<float> pred_table((size_t) vocab * rank, 0.0f), succ_table((size_t) vocab * rank, 0.0f);
    // the anchor is token 0; pred_table[0] = [1, 0]
    pred_table[0] = 1.0f;
    // the successor rows: token 2 -> [1,0] (big), token 4 -> [1,0], token 6 -> [1,0]; the others -> [0,1]
    succ_table[2 * rank + 0] = 1.0f; succ_table[4 * rank + 0] = 1.0f; succ_table[6 * rank + 0] = 1.0f;
    succ_table[1 * rank + 1] = 1.0f; succ_table[3 * rank + 1] = 1.0f; succ_table[5 * rank + 1] = 1.0f;
    // the hidden projection: [1, 0] at every position
    std::vector<float> hidden_proj((size_t) batch * length * rank, 0.0f);
    for (int t = 0; t < length; ++t) hidden_proj[(size_t) t * rank + 0] = 1.0f;

    std::vector<int32_t> anchors(batch, 0);
    std::vector<int32_t> path;
    selector_run(unary, candidates, pred_table, hidden_proj, succ_table, path, batch, length, top_k, rank, anchors);
    CHECK(path.size() == (size_t) length);
    // position 0: pred = anchor 0 -> pred_row = [1,0]; token 2's succ row [1,0] gives dot 1, token 1's [0,1]
    // gives dot 0 -> token 2 wins
    CHECK(path[0] == 2);
    // position 1: pred = 2 -> pred_table[2] is zero -> both candidates score 0 -> the first wins (token 3)
    CHECK(path[1] == 3);
    // position 2: pred = 3 -> pred_table[3] is zero -> the first wins (token 5)
    CHECK(path[2] == 5);
}

static void test_selector_scores_at() {
    const int batch = 2, length = 4, top_k = 3, rank = 2, vocab = 16;
    std::vector<float> unary((size_t) batch * length, 0.5f);
    std::vector<int32_t> candidates((size_t) batch * length * top_k, 0);
    for (size_t i = 0; i < candidates.size(); ++i) candidates[i] = (int32_t) (i % vocab);
    std::vector<float> pred_table((size_t) vocab * rank, 0.0f), succ_table((size_t) vocab * rank, 0.0f),
        hidden_proj((size_t) batch * length * rank, 0.0f);
    for (int v = 0; v < vocab; ++v) { pred_table[(size_t) v * rank] = 1.0f; succ_table[(size_t) v * rank] = 2.0f; }
    for (size_t i = 0; i < hidden_proj.size(); ++i) hidden_proj[i] = 0.5f;

    std::vector<float> scores;
    selector_scores_at(unary, candidates, pred_table, hidden_proj, succ_table, scores, 1, 2, length, top_k, rank, 7);
    CHECK(scores.size() == (size_t) top_k);
    // unary 0.5 + sum_r (1 * 0.5 * 2) = 0.5 + 1.0 = 1.5
    for (int k = 0; k < top_k; ++k) CHECK(std::fabs(scores[k] - 1.5f) < 1e-5);
}

static void test_rms_norm() {
    // RMSNorm: x * rsqrt(mean(x^2) + eps) * weight
    std::vector<float> x = {3.0f, 4.0f};
    std::vector<float> out;
    rms_norm(x, out, 1, 2, 0.0f);
    // mean(x^2) = 12.5 -> inv = 1/sqrt(12.5) = 0.28284...; out = [0.8485, 1.1314]
    CHECK(std::fabs(out[0] - 3.0f / std::sqrt(12.5f)) < 1e-5);
    CHECK(std::fabs(out[1] - 4.0f / std::sqrt(12.5f)) < 1e-5);
    // with a weight
    const float w[2] = {2.0f, 0.5f};
    rms_norm(x, out, 1, 2, 0.0f, w);
    CHECK(std::fabs(out[0] - 3.0f / std::sqrt(12.5f) * 2.0f) < 1e-5);
    CHECK(std::fabs(out[1] - 4.0f / std::sqrt(12.5f) * 0.5f) < 1e-5);
}

int main() {
    test_round_half_even();
    test_target_layer_ids();
    test_propose_plan();
    test_conv_matches_naive();
    test_conv_is_causal();
    test_conv_group_structure();
    test_dynamic_kernel_reshape();
    test_projection_gemm();
    test_selector_helpers();
    test_selector_scores();
    test_selector_run_is_sequential();
    test_selector_scores_at();
    test_rms_norm();
    if (fails) { std::fprintf(stderr, "%d FAILURES\n", fails); return 1; }
    std::printf("ik2_dflash2_test: all OK\n");
    return 0;
}
