// tests/ik2_qwen4_moe_group_test.cpp - the GROUPING of a chunk's routed experts, checked on the host.
//
// WHAT THIS TEST PINS.  The batched expert path groups the chunk's (token, expert) pairs by expert, so that
// each distinct expert is copied and expanded once and its projections serve every token that chose it.
// Three things have to hold, and none of them is visible in the code:
//
//   1. NO PAIR IS LOST AND NONE IS DUPLICATED.  Every (token, expert) the router produced appears exactly
//      once in the groups, and the total of the groups' sizes is the number of pairs.
//   2. A GROUP IS ONE EXPERT.  Two pairs in the same group name the same expert, and two pairs that name
//      the same expert are in the SAME group - a group that split an expert would expand it twice, and a
//      group that mixed two would expand the wrong one.
//   3. THE ORDER IS DETERMINISTIC.  The same ids give the same groups, always: the grouping decides the
//      order in which a token's experts are summed, and a nondeterministic order would make the logits
//      depend on the scheduler.
//
// It also checks the degenerate cases: a token whose router left a slot empty (a negative id), and an empty
// chunk.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <vector>

#include "ik2_qwen4_moe_group.hpp"

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    }
}

}  // namespace

int main() {
    constexpr int32_t kB = 8, kK = 10, kExperts = 256;

    std::mt19937 rng(7);
    std::uniform_int_distribution<int32_t> pick(0, kExperts - 1);

    for (int trial = 0; trial < 40; ++trial) {
        // the router's ids: (B, K)
        std::vector<int32_t> ids((size_t) kB * (size_t) kK);
        for (auto& v : ids) v = pick(rng);

        std::vector<ik2::qwen4::MoePair> pairs((size_t) kB * (size_t) kK);
        std::vector<ik2::qwen4::MoeGroup> groups((size_t) kB * (size_t) kK);
        const int32_t ng = ik2::qwen4::moe_group_pairs(ids.data(), kB, kK, pairs.data(), groups.data(),
                                                       (int32_t) groups.size());
        check(ng >= 0, "the grouping fits in the buffer");
        if (ng < 0) break;

        // ---- 1. every pair is there exactly once
        {
            std::set<std::pair<int32_t, int32_t>> want;
            for (int32_t t = 0; t < kB; ++t)
                for (int32_t k = 0; k < kK; ++k) want.insert({ids[(size_t) t * kK + k], t});
            std::set<std::pair<int32_t, int32_t>> got;
            int64_t total = 0;
            for (int32_t g = 0; g < ng; ++g) {
                total += groups[(size_t) g].size;
                for (int32_t i = 0; i < groups[(size_t) g].size; ++i) {
                    const auto& p = pairs[(size_t) (groups[(size_t) g].start + i)];
                    got.insert({p.expert, p.token});
                }
            }
            check(total == (int64_t) kB * kK, "the groups hold every pair");
            check(got == want, "the groups hold exactly the router's pairs");
        }

        // ---- 2. a group is one expert, and an expert is one group
        {
            bool one_expert = true, sorted = true;
            int32_t prev_expert = -1;
            for (int32_t g = 0; g < ng; ++g) {
                const int32_t s = groups[(size_t) g].start, n = groups[(size_t) g].size;
                if (n <= 0) one_expert = false;
                for (int32_t i = 0; i < n; ++i) {
                    if (pairs[(size_t) (s + i)].expert != pairs[(size_t) s].expert) one_expert = false;
                    if (i > 0 && pairs[(size_t) (s + i)].token < pairs[(size_t) (s + i - 1)].token) sorted = false;
                }
                if (pairs[(size_t) s].expert <= prev_expert) sorted = false;
                prev_expert = pairs[(size_t) s].expert;
            }
            check(one_expert, "a group holds one expert");
            check(sorted, "the groups come in ascending expert order, and a group's tokens in order");
        }

        // ---- 3. the order is deterministic
        {
            std::vector<ik2::qwen4::MoePair> pairs2((size_t) kB * (size_t) kK);
            std::vector<ik2::qwen4::MoeGroup> groups2((size_t) kB * (size_t) kK);
            const int32_t ng2 = ik2::qwen4::moe_group_pairs(ids.data(), kB, kK, pairs2.data(), groups2.data(),
                                                            (int32_t) groups2.size());
            check(ng2 == ng, "the same ids give the same number of groups");
            bool same = (ng2 == ng);
            for (int32_t g = 0; same && g < ng; ++g)
                same = groups2[(size_t) g].start == groups[(size_t) g].start &&
                       groups2[(size_t) g].size == groups[(size_t) g].size;
            for (int32_t i = 0; same && i < (int32_t) pairs.size(); ++i)
                same = pairs2[(size_t) i].expert == pairs[(size_t) i].expert &&
                       pairs2[(size_t) i].token == pairs[(size_t) i].token &&
                       pairs2[(size_t) i].weight == pairs[(size_t) i].weight;
            check(same, "the same ids give the same grouping");
        }

        // ---- the weight slot points at the router's own weight
        for (int32_t g = 0; g < ng; ++g) {
            for (int32_t i = 0; i < groups[(size_t) g].size; ++i) {
                const auto& p = pairs[(size_t) (groups[(size_t) g].start + i)];
                const int32_t k = p.weight - p.token * kK;
                check(k >= 0 && k < kK && ids[(size_t) p.token * kK + k] == p.expert,
                      "the weight slot points at the router's weight of this expert");
            }
        }
    }

    // ---- a router that left a slot empty: the negative id is dropped, and nothing else moves
    {
        std::vector<int32_t> ids = {3, -1, 5, 7, -1, -1};
        std::vector<ik2::qwen4::MoePair> pairs(6);
        std::vector<ik2::qwen4::MoeGroup> groups(6);
        const int32_t ng = ik2::qwen4::moe_group_pairs(ids.data(), 2, 3, pairs.data(), groups.data(), 6);
        check(ng == 3, "the empty slots are dropped");
        int64_t total = 0;
        for (int32_t g = 0; g < ng; ++g) total += groups[(size_t) g].size;
        check(total == 3, "the three real pairs survive");
        check(pairs[0].expert == 3 && pairs[1].expert == 5 && pairs[2].expert == 7,
              "the pairs come out sorted by expert");
    }

    // ---- an empty chunk
    {
        std::vector<ik2::qwen4::MoePair> pairs(1);
        std::vector<ik2::qwen4::MoeGroup> groups(1);
        check(ik2::qwen4::moe_group_pairs(nullptr, 0, 10, pairs.data(), groups.data(), 1) == 0,
              "an empty chunk has no groups");
    }

    if (g_fail) {
        std::printf("ik2_qwen4_moe_group_test: %d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("ik2_qwen4_moe_group_test: all OK\n");
    return 0;
}
