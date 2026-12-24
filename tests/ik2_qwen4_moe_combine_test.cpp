// tests/ik2_qwen4_moe_combine_test.cpp - the routed-expert COMBINE, checked on the host.
//
// WHAT THIS TEST PINS.  `ik2_qwen4_experts.cu`'s grouped path ends with
//
//     acc[token[i] * ne + d] += weights[slot[i]] * y[i * ne + d]
//
// and three properties of that line are not visible in the kernel and nothing else checks:
//
//   1. THE COMBINE ACCUMULATES.  Two pairs of the SAME token (two experts) SUM into acc; `=` would keep
//      the last. A MoE that gets this wrong produces plausible-but-wrong numbers - the exact failure this
//      test exists to catch.
//   2. THE WEIGHT IS THE ROUTER'S, applied to the OUTPUT.  `weights[slot[i]]`, not a constant and not
//      the gate.
//   3. slot AND token ARE TWO COLUMNS.  The row is written to `acc[token]` and weighted by
//      `weights[slot]`. The test gives slot != token (with different weights in those slots) and checks
//      the correct one is used in each role.
//
// The middle step (`silu(gate) * up`) already has its own reference in `shared_expert`, which the sibling
// `ik2_qwen4_moe_test.cpp` covers; this file is the combine only.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "ik2_qwen4_moe_ref.cuh"

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    }
}

bool near(double a, double b) { return std::fabs(a - b) < 1e-4; }

using ik2::qwen4::moe::combine;
using ik2::qwen4::moe::gather_rows;

// ---- 1: the combine accumulates (two experts of one token) -----------------------------------------
void test_combine_accumulates() {
    const int32_t token[] = {3, 3};   // one token, two pairs (two experts)
    const int32_t slot[] = {0, 1};
    const float weights[] = {0.25f, 0.75f};
    const float y[] = {1.0f, 2.0f, /* row 1 */ 4.0f, 8.0f};
    float acc[4 * 2];
    for (float& v : acc) v = 0.0f;
    combine(acc, y, weights, slot, token, 2, 2);
    // acc[3] = 0.25*(1,2) + 0.75*(4,8) = (3.25, 6.5)
    check(near(acc[3 * 2 + 0], 3.25f), "acc[t] = sum of w*y over experts");
    check(near(acc[3 * 2 + 1], 6.5f), "acc[t] = sum of w*y over experts");
    check(near(acc[0], 0.0f) && near(acc[1], 0.0f), "a token not in the pairs is untouched");
}

// ---- 2: acc is ADDED TO, not overwritten -----------------------------------------------------------
void test_combine_adds_to_existing() {
    float acc[2] = {10.0f, -1.0f};
    const int32_t token[] = {0};
    const int32_t slot[] = {0};
    const float weights[] = {0.5f};
    const float y[] = {2.0f, 4.0f};
    combine(acc, y, weights, slot, token, 1, 2);
    check(near(acc[0], 11.0f), "combine += on a non-zero acc");
    check(near(acc[1], 1.0f), "combine += on a non-zero acc");
}

// ---- 3: the gather indexes by token, not by row ---------------------------------------------------
void test_gather_is_by_token() {
    // x16: 4 rows of 2. The group's token column picks rows 2,0,3 (in that order). The gathered xg must
    // be those rows in that order - if the code used r (0,1,2) it would copy rows 0,1,2 instead.
    const uint16_t x16[] = {100, 101,   /* row 0 */
                            200, 201,   /* row 1 */
                            300, 301,   /* row 2 */
                            400, 401};  /* row 3 */
    const int32_t token[] = {2, 0, 3};
    uint16_t xg[3 * 2] = {0};
    gather_rows(x16, token, xg, 2, 3);
    check(xg[0] == 300 && xg[1] == 301, "xg[0] = x16[token[0]=2]");
    check(xg[2] == 100 && xg[3] == 101, "xg[1] = x16[token[1]=0]");
    check(xg[4] == 400 && xg[5] == 401, "xg[2] = x16[token[2]=3]");
}

// ---- 4: slot and token are two different columns ---------------------------------------------------
void test_slot_is_not_token() {
    // token=2, slot=0. weights[0]=0.9, weights[2]=0.1. Weighting by weights[token] would use 0.1; the
    // correct is 0.9. And the row goes to acc[token=2], not acc[slot=0].
    const int32_t token[] = {2};
    const int32_t slot[] = {0};
    const float weights[] = {0.9f, 0.0f, 0.1f};
    const float y[] = {1.0f};
    float acc[3 * 1];
    for (float& v : acc) v = 0.0f;
    combine(acc, y, weights, slot, token, 1, 1);
    check(near(acc[2], 0.9f), "written to acc[token] weighted by weights[slot]");
    check(near(acc[0], 0.0f), "not written to acc[slot]");
}

}  // namespace

int main() {
    test_combine_accumulates();
    test_gather_is_by_token();
    test_combine_adds_to_existing();
    test_slot_is_not_token();
    if (g_fail) {
        std::printf("ik2_qwen4_moe_combine_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("ik2_qwen4_moe_combine_test: all OK\n");
    return 0;
}
