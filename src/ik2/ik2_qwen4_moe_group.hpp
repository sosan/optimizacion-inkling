// src/ik2/ik2_qwen4_moe_group.hpp - the GROUPING of a chunk's routed experts, on the host.
//
// WHY THE GROUPING EXISTS.  A chunk of B tokens routes each of them to K experts, so there are B*K
// (token, expert) pairs, and most of them name the SAME expert: with 256 experts and B = 8, the 80 pairs
// name about 69 distinct experts.  The expert path pays, per pair, a copy of the expert's quantized bytes
// from the host file, its dequantization to FP16, and three projections that read the whole FP16 image.
// A pair whose expert is already expanded does NOT need any of that again.
//
// So the pairs are GROUPED BY EXPERT: each distinct expert is copied and expanded ONCE, and its projections
// serve every token that chose it, in one GEMM with as many rows as the group has tokens.
//
// WHY THE GROUPING IS ON THE HOST.  The expert's bytes live in the host file, so the copy that brings them
// to the device is launched by the host - and the host has to know WHICH expert comes next.  The grouping
// therefore runs on the host, over the router's ids.
//
// THE SORT IS BY (EXPERT, TOKEN), NOT BY EXPERT ALONE.  Two tokens that chose the same expert accumulate
// into DIFFERENT accumulators, so the order inside a group does not change any number; but the order of
// the groups does change the order in which a token's experts are summed, and that order has to be
// deterministic: the same chunk must always give the same logits.  Sorting by (expert, token) is a total
// order on distinct keys, so it is deterministic whatever the router's order was.
//
// A by-product worth knowing: the sort makes the summation order of a token's experts follow the EXPERT's
// id, not the router's rank.  The single-token path sums in rank order, so the batch path and the
// single-token path can differ in the last bits of the accumulator.  The batch path is the verifier's, and
// a verifier that disagrees with the decoder in the last bits is a different model - but a batched
// verification is a different computation anyway (the GEMMs have a different shape).

#pragma once

#include <cstdint>

namespace ik2::qwen4 {

/// One (token, expert) pair of a chunk.
struct MoePair {
    int32_t expert = 0;  ///< the expert's id
    int32_t token = 0;   ///< the token that chose it
    int32_t weight = 0;  ///< the router's weight SLOT: `token * K + k`, where k is the expert's rank
};

/// A group of pairs that name the SAME expert: `pairs[start .. start + size)`.
struct MoeGroup {
    int32_t start = 0;
    int32_t size = 0;
};

/// Groups the chunk's routed pairs by expert.
///
/// `ids` is the router's `(B, K)` int32 array (the host copy of it).  `pairs` is filled with the B*K pairs
/// sorted by (expert, token); `groups` is filled with the groups, in the order the sorted pairs put them.
/// `max_groups` bounds the number of groups (at most B*K, so the caller passes B*K).
///
/// Returns the number of groups, or -1 if `max_groups` is too small (which cannot happen when the caller
/// passes B*K, but the check is here because the caller sizes the buffer from a capacity).
///
/// The sort is an insertion sort: B*K is at most a few hundred entries, and this runs once per layer, so
/// the asymptotics do not matter - but the DETERMINISM does, and an insertion sort on a total order is
/// deterministic by construction.
inline int32_t moe_group_pairs(const int32_t* ids, int32_t B, int32_t K, MoePair* pairs, MoeGroup* groups,
                                int32_t max_groups) {
    if (B <= 0 || K <= 0) return 0;
    int32_t m = 0;
    for (int32_t t = 0; t < B; ++t) {
        for (int32_t k = 0; k < K; ++k) {
            const int32_t e = ids[(size_t) t * (size_t) K + (size_t) k];
            if (e < 0) continue;  // a router that did not fill a slot
            pairs[m].expert = e;
            pairs[m].token = t;
            pairs[m].weight = t * K + k;
            ++m;
        }
    }
    // the insertion sort, by (expert, token)
    for (int32_t i = 1; i < m; ++i) {
        const MoePair key = pairs[i];
        int32_t j = i - 1;
        while (j >= 0 && (pairs[j].expert > key.expert ||
                          (pairs[j].expert == key.expert && pairs[j].token > key.token))) {
            pairs[j + 1] = pairs[j];
            --j;
        }
        pairs[j + 1] = key;
    }
    // the groups
    int32_t g = 0;
    for (int32_t i = 0; i < m;) {
        int32_t j = i;
        while (j < m && pairs[j].expert == pairs[i].expert) ++j;
        if (g >= max_groups) return -1;
        groups[g].start = i;
        groups[g].size = j - i;
        ++g;
        i = j;
    }
    return g;
}

}  // namespace ik2::qwen4
