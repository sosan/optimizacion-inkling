// tests/ik2_qwen4_chunk_equiv_test.cpp - the chunk's recurrence is the single-token path, token for token.
//
// WHY THIS TEST EXISTS.  The batched forward (src/ik2/ik2_qwen4_batch.cu) does not run the GDN's recurrence
// per token: it hands the whole chunk to the prefill's chunk kernels (gdn_conv, gdn_l2, gdn_recurrence).
// That is only correct if the chunk's arithmetic IS the single-token path's arithmetic repeated - and the
// prefill's own test (ik2_qwen4_prefill_test.cpp) pins the chunk's arithmetic but NOT that equivalence.
// The two differ in ONE respect, and it is the kind of difference that still produces plausible numbers:
//
//   * the single-token path scales q by 1/sqrt(S) BEFORE the recurrence;
//   * the chunk scales the OUTPUT by 1/sqrt(S).
//
// The recurrence is linear in q, so the two are the same number - up to the order of the rounding.  This
// test compares them with a tolerance and would catch a pairing mix-up (the q/k head pairing is MODULO), a
// missing scale, or a state that is reset per token instead of carried.
//
// No GPU: both sides are the host references, which is the ground truth the device kernels are checked
// against on hardware.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "ik2_qwen4_gdn_ref.cuh"
#include "ik2_qwen4_prefill_ref.cuh"

using namespace ik2::qwen4;

static int failures = 0;
#define CHECK(cond)                                                                 \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);             \
            ++failures;                                                             \
        }                                                                           \
    } while (0)

/// The relative tolerance: the two paths round in a different order (one scales the query, the other the
/// output), so they agree to the last bit only by accident.
static bool near(float a, float b, float tol = 1e-5f) {
    return std::fabs(a - b) <= tol * (1.0f + std::fabs(b));
}

int main() {
    for (int64_t T : {1, 2, 5, 8}) {
        GdnChunkGeom cg;
        cg.h_k = 2;
        cg.h_v = 4;
        cg.s = 4;
        cg.c = 2 * cg.h_k * cg.s + cg.h_v * cg.s;
        gdn::Geometry g;
        g.S = cg.s;
        g.h_k = cg.h_k;
        g.h_v = cg.h_v;
        g.d_conv = 4;

        // ---- the chunk's input: the conv's output, with the q and k heads L2-normalised (v untouched)
        std::vector<float> h((size_t) T * cg.c);
        for (size_t i = 0; i < h.size(); ++i) h[i] = 0.31f * std::sin(0.7f * (float) i) + 0.05f;
        ref::gdn_l2(h.data(), T, cg, 1e-6f);

        std::vector<float> gate((size_t) T * cg.h_v), beta((size_t) T * cg.h_v);
        for (size_t i = 0; i < gate.size(); ++i) {
            gate[i] = -1.0f + 0.13f * (float) (i % 6);
            beta[i] = 0.5f + 0.05f * (float) (i % 4);
        }

        // ---- the chunk: ONE call over the whole chunk
        std::vector<float> state((size_t) cg.s * cg.h_v * cg.s, 0.0f);
        std::vector<float> oc((size_t) T * cg.h_v * cg.s);
        ref::gdn_recurrence(state.data(), h.data(), gate.data(), beta.data(), oc.data(), T, cg);

        // ---- the single-token path: the same tokens, one step at a time
        std::vector<float> state2(state.size(), 0.0f);
        std::vector<float> o2((size_t) cg.h_v * cg.s);
        std::vector<float> q_scaled((size_t) cg.h_k * cg.s);
        const float inv_sqrt_s = 1.0f / std::sqrt((float) cg.s);
        for (int64_t t = 0; t < T; ++t) {
            // the single-token path reads q and k SEPARATED, and scales q by 1/sqrt(S) BEFORE the
            // recurrence - which the chunk does to its output instead
            std::memcpy(q_scaled.data(), h.data() + (size_t) t * cg.c, (size_t) cg.h_k * cg.s * 4);
            gdn::scale_inplace(q_scaled.data(), (size_t) cg.h_k * cg.s, inv_sqrt_s);
            const float* qkv = h.data() + (size_t) t * cg.c;
            gdn::step(state2.data(), q_scaled.data(), qkv + cg.h_k * cg.s, qkv + 2 * cg.h_k * cg.s,
                      gate.data() + (size_t) t * cg.h_v, beta.data() + (size_t) t * cg.h_v, o2.data(), g);
            for (size_t i = 0; i < o2.size(); ++i)
                CHECK(near(oc[(size_t) t * cg.h_v * cg.s + i], o2[i]));
        }
        // and the two paths leave the SAME state behind: the chunk is not a stateless batch
        for (size_t i = 0; i < state.size(); ++i) CHECK(near(state[i], state2[i], 1e-5f));
    }
    std::printf("ik2_qwen4_chunk_equiv_test: %d failures\n", failures);
    return failures ? 1 : 0;
}
