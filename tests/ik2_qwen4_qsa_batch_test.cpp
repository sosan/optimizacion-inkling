// tests/ik2_qwen4_qsa_batch_test.cpp - the CHUNKED indexer's semantics, checked on the host.
//
// WHY THIS TEST EXISTS.  The batched QSA scores a chunk of CONSECUTIVE tokens in ONE launch, after every
// token's raw key has been appended to the indexer's pooled array.  The single-token path scores the tail
// right after its own append, and there the tail's key is at `pooled[n_bid]`.  In a chunk that is NO LONGER
// TRUE: the spare slot MOVES.  Every block completion writes the completed block's key at row `n_bid` and
// moves the spare to row `n_bid + 1`, so by the time the chunk is scored `pooled[n_bid]` may already hold a
// COMPLETED block's key - and the earlier tokens would be scored against the wrong key.
//
// The property this test pins: **EVERY TOKEN OF A CHUNK MUST BE SCORED EXACTLY AS THE SINGLE-TOKEN PATH
// WOULD SCORE IT.**  The batched kernel achieves it by scoring the tail against `dead` (the spare's key,
// whose VALUE is constant for the whole sequence), and this test is what proves that the two agree.
//
// It needs no GPU: the indexer's arithmetic is in `ik2_qwen4_qsa_ref.cuh`, and the simulation below is a
// transcription of the device's `indexer_key_append_kernel`.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "ik2_qwen4_qsa_ref.cuh"

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    }
}

/// The indexer's state, as the device keeps it.
struct Indexer {
    int64_t r = 0;        ///< the pooling block, in cells
    int64_t idx_dim = 0;  ///< the key's width
    int64_t n_rot = 0;    ///< the rotated channels
    int64_t pos_base = 0; ///< the sequence's first cell's position
    const float* cos_tab = nullptr;
    const float* sin_tab = nullptr;
    std::vector<float> pooled;  ///< (n_blocks + 2) x idx_dim
    std::vector<float> dead;    ///< idx_dim: the spare slot's key
    std::vector<float> tail;    ///< (r - 1) x idx_dim: the raw tail
    int64_t n_bid = 0;          ///< the completed blocks' count

    void resize(int64_t n_blocks) {
        pooled.assign((size_t) (n_blocks + 2) * (size_t) idx_dim, 0.0f);
        dead.assign((size_t) idx_dim, 0.0f);
        tail.assign((size_t) (r > 0 ? r - 1 : 0) * (size_t) idx_dim, 0.0f);
    }

    /// ONE TOKEN'S APPEND, exactly as `indexer_key_append_kernel` does it.
    void append(int64_t pos, const float* raw, const float* w_k_norm, float eps) {
        const int64_t slot = pos % r;
        if (pos == 0) {
            // the spare: the norm of cell 0's raw key, rotated at position 0.  At angle 0 the sine is zero,
            // so the rotation is a plain scale by the cosine.
            ik2::qwen4::qsa::indexer_pool(raw, 1, w_k_norm, eps, idx_dim, n_rot, cos_tab, sin_tab, pos_base,
                                           dead.data());
            const int64_t half = n_rot / 2;
            for (int64_t d = 0; d < n_rot; ++d) dead[(size_t) d] *= cos_tab[(size_t) (d % half)];
            std::memcpy(pooled.data(), dead.data(), (size_t) idx_dim * sizeof(float));
        }
        if (slot != r - 1) {
            std::memcpy(tail.data() + (size_t) slot * (size_t) idx_dim, raw, (size_t) idx_dim * sizeof(float));
            return;
        }
        // the block completes: the mean of the tail's r-1 raw keys and this one
        std::vector<float> block((size_t) r * (size_t) idx_dim);
        for (int64_t j = 0; j < r - 1; ++j)
            std::memcpy(block.data() + (size_t) j * (size_t) idx_dim, tail.data() + (size_t) j * (size_t) idx_dim,
                        (size_t) idx_dim * sizeof(float));
        std::memcpy(block.data() + (size_t) (r - 1) * (size_t) idx_dim, raw, (size_t) idx_dim * sizeof(float));
        const int64_t b = pos / r;
        ik2::qwen4::qsa::indexer_pool(block.data(), r, w_k_norm, eps, idx_dim, n_rot, cos_tab, sin_tab,
                                       pos_base + b * r, pooled.data() + (size_t) b * (size_t) idx_dim);
        // the spare MOVES to b + 1, with the same constant value
        std::memcpy(pooled.data() + (size_t) (b + 1) * (size_t) idx_dim, dead.data(),
                    (size_t) idx_dim * sizeof(float));
        n_bid = b + 1;
    }
};

/// The scores the BATCHED kernel produces: the completed blocks from `pooled`, the tail from `dead`.
void batched_scores(const Indexer& ix, const float* q_idx, int64_t idx_n_head, int64_t n_kv, float* scores) {
    const int64_t n_bid = n_kv / ix.r;
    for (int64_t j = 0; j < n_kv; ++j) {
        int64_t cb = j / ix.r;
        if (cb > n_bid) cb = n_bid;
        const float* row = (cb == n_bid) ? ix.dead.data() : ix.pooled.data() + (size_t) cb * (size_t) ix.idx_dim;
        scores[j] = (float) ik2::qwen4::qsa::indexer_row_score(row, q_idx, idx_n_head, ix.idx_dim, nullptr, cb);
    }
}

}  // namespace

int main() {
    constexpr int64_t kR = 4;         // the pooling block
    constexpr int64_t kIdxDim = 8;    // the key's width
    constexpr int64_t kNRot = 4;     // the rotated channels
    constexpr int64_t kIdxHeads = 2;  // the indexer's heads
    constexpr int64_t kB = 8;        // the chunk's length
    constexpr int64_t kHalf = kNRot / 2;

    // a rope table with a non-trivial angle, so a rotation bug shows up as a wrong value and not as a
    // coincidence
    const int64_t kMaxPos = 64;
    std::vector<float> cos_tab((size_t) kMaxPos * (size_t) kHalf), sin_tab((size_t) kMaxPos * (size_t) kHalf);
    for (int64_t p = 0; p < kMaxPos; ++p) {
        for (int64_t i = 0; i < kHalf; ++i) {
            const double a = 0.017 * (double) (p + 1) * (double) (i + 1);
            cos_tab[(size_t) (p * kHalf + i)] = (float) std::cos(a);
            sin_tab[(size_t) (p * kHalf + i)] = (float) std::sin(a);
        }
    }

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    std::vector<float> w_k_norm((size_t) kIdxDim);
    for (int64_t d = 0; d < kIdxDim; ++d) w_k_norm[(size_t) d] = uni(rng);

    // the chunk's raw keys and queries
    std::vector<float> raw((size_t) kB * (size_t) kIdxDim), q_idx((size_t) kB * (size_t) kIdxHeads * (size_t) kIdxDim);
    for (size_t i = 0; i < raw.size(); ++i) raw[i] = uni(rng);
    for (size_t i = 0; i < q_idx.size(); ++i) q_idx[i] = uni(rng);

    // ---- the simulation: every token's append, and the state RIGHT AFTER it (what the single-token path
    //      would have scored against)
    Indexer ix;
    ix.r = kR;
    ix.idx_dim = kIdxDim;
    ix.n_rot = kNRot;
    ix.pos_base = 0;
    ix.cos_tab = cos_tab.data();
    ix.sin_tab = sin_tab.data();
    ix.resize(kB / kR + 2);

    std::vector<std::vector<float>> pooled_at((size_t) kB);
    std::vector<int64_t> n_kv_at((size_t) kB);
    for (int64_t t = 0; t < kB; ++t) {
        ix.append(t, raw.data() + (size_t) t * (size_t) kIdxDim, w_k_norm.data(), 1e-6f);
        pooled_at[(size_t) t] = ix.pooled;
        n_kv_at[(size_t) t] = t + 1;
    }

    // ---- the property: the batched scores EQUAL the single-token ones, token by token
    for (int64_t t = 0; t < kB; ++t) {
        // what the single-token path would have produced, from the state right after token t's append
        Indexer single = ix;
        single.pooled = pooled_at[(size_t) t];
        std::vector<float> want((size_t) n_kv_at[(size_t) t]);
        ik2::qwen4::qsa::indexer_cell_scores(single.pooled.data(), n_kv_at[(size_t) t] / kR,
                                               q_idx.data() + (size_t) t * (size_t) kIdxHeads * (size_t) kIdxDim,
                                               nullptr, kIdxHeads, kIdxDim, kR, n_kv_at[(size_t) t], want.data());
        // what the batched kernel produces, from the FINAL state and the spare's key
        std::vector<float> got((size_t) n_kv_at[(size_t) t]);
        batched_scores(ix, q_idx.data() + (size_t) t * (size_t) kIdxHeads * (size_t) kIdxDim, kIdxHeads,
                       n_kv_at[(size_t) t], got.data());
        for (int64_t j = 0; j < n_kv_at[(size_t) t]; ++j) {
            if (want[(size_t) j] != got[(size_t) j]) {
                std::printf("FAIL: token %lld cell %lld: single %.9g vs batched %.9g\n", (long long) t,
                            (long long) j, want[(size_t) j], got[(size_t) j]);
                ++g_fail;
                break;
            }
        }
    }

    // ---- the spare's VALUE is constant: that is what makes a tail of r-1 keys enough, and what lets the
    //      batched path score the tail against `dead`
    {
        Indexer a;
        a.r = kR;
        a.idx_dim = kIdxDim;
        a.n_rot = kNRot;
        a.cos_tab = cos_tab.data();
        a.sin_tab = sin_tab.data();
        a.resize(kB / kR + 2);
        a.append(0, raw.data(), w_k_norm.data(), 1e-6f);
        const std::vector<float> dead0 = a.dead;
        for (int64_t t = 1; t < kB; ++t) {
            a.append(t, raw.data() + (size_t) t * (size_t) kIdxDim, w_k_norm.data(), 1e-6f);
            for (int64_t d = 0; d < kIdxDim; ++d)
                check(a.dead[(size_t) d] == dead0[(size_t) d], "the spare's key does not move");
        }
    }

    // ---- the tail's key, read from `pooled[n_bid]` AFTER the chunk, is NOT the spare: that is the bug the
    //      fix above avoids, pinned here so it cannot come back
    {
        Indexer a;
        a.r = kR;
        a.idx_dim = kIdxDim;
        a.n_rot = kNRot;
        a.cos_tab = cos_tab.data();
        a.sin_tab = sin_tab.data();
        a.resize(kB / kR + 2);
        for (int64_t t = 0; t < kB; ++t)
            a.append(t, raw.data() + (size_t) t * (size_t) kIdxDim, w_k_norm.data(), 1e-6f);
        // Row 0 was the EARLY tokens' tail: it held the spare until token 3 completed the first block, and
        // after the chunk it holds that block's COMPLETED key.  Reading it as the tail's key is the bug.
        bool differs = false;
        for (int64_t d = 0; d < kIdxDim; ++d)
            if (a.pooled[(size_t) d] != a.dead[(size_t) d]) differs = true;
        check(differs, "row 0 still holds the spare after the chunk (the bug is back)");
    }

    if (g_fail) {
        std::printf("ik2_qwen4_qsa_batch_test: %d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("ik2_qwen4_qsa_batch_test: all OK\n");
    return 0;
}
