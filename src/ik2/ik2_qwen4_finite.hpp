// src/ik2/ik2_qwen4_finite.hpp - the non-finite scan, host-side so a test can pin it.
//
// WHY THIS IS A HEADER.  The layer's NaN hunt runs `probe_finite` after every stage (`ik2_qwen4_layer.cu`,
// gated by IK2_PROBE_FINITE).  That probe does two things: a D2H memcpy (device) and a scan for NaN/Inf
// (pure host arithmetic).  Only the memcpy needs a GPU, so the SCAN lives here and the probe calls it.
// A bug in the scan itself - counting a NaN as finite, missing the first index, reading past the end -
// would make every probe log lie, so it is pinned by `tests/ik2_qwen4_finite_test.cpp` with no GPU.
//
// The "all logits NaN -> sampled token 0" symptom is the reason this matters: the sampler sorts by logit
// and a NaN comparison is false both ways, so a non-finite logit silently wins the greedy argmax.  The
// scan is the cheap way to turn that silent corruption into a loud, named failure.
#pragma once

#include <cmath>
#include <cstdint>

namespace ik2::qwen4 {

/// The result of scanning `n` floats for non-finite values (NaN, +Inf, -Inf).
struct FiniteScan {
    int64_t bad = 0;           ///< how many values are not finite
    int64_t first_bad = -1;    ///< index of the first one, or -1 when all are finite
    float first_bad_val = 0.f; ///< its value (NaN, +inf, -inf)
};

/// Scan `buf[0..n)` for non-finite values.  `buf` may be null only when `n == 0`.
inline FiniteScan scan_finite(const float* buf, int64_t n) {
    FiniteScan r;
    for (int64_t i = 0; i < n; ++i) {
        const float v = buf[i];
        if (!std::isfinite(v)) {
            if (r.bad == 0) {
                r.first_bad = i;
                r.first_bad_val = v;
            }
            ++r.bad;
        }
    }
    return r;
}

/// True when every value in `buf[0..n)` is finite (vacuously true for n == 0).
inline bool all_finite(const float* buf, int64_t n) { return scan_finite(buf, n).bad == 0; }

}  // namespace ik2::qwen4
