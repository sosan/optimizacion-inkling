// src/ik2/ik2_qwen4_sample.cuh - the device's half of the sampling (see ik2_qwen4_sample.hpp for the
// arithmetic, which is host-side and testable without a GPU).
#pragma once

#include <cstdint>
#include <cstring>

namespace ik2::qwen4 {

#ifdef __CUDACC__
#define IK2_Q4_HD __host__ __device__ inline
#else
#define IK2_Q4_HD inline
#endif

/// The monotone key of a float: the order of the `unsigned` preserves the order of the `float`.
///
/// WHY IT EXISTS: `atomicMin` on a float's bits does NOT preserve the order when negatives are involved,
/// and the logits are negative all the time.  -2.0 is 0xC0000000 (-1073741824 as a signed int) and -1.0 is
/// 0xBF800000 (-1082130432), so the integer of -1.0 is the SMALLER one and the minimum of the two would
/// come out as -1.0.  A wrong range means the top-K's histogram bins the values wrongly and selects the
/// wrong set - silently.
///
/// A positive float keeps its bits and gets its sign bit set (so it lands above every negative); a negative
/// one has its bits inverted (so -2.0 falls below -1.0).
///
/// `__host__ __device__ inline` so a HOST test can check the ordering without a GPU: the property is
/// arithmetic, not parallelism.  `inline` es lo que evita el "multiple definition" del enlazador - dos
/// traslados (ik2_main.cu y ik2_qwen4_sample.cu) ven la cabecera y cada uno emitiria su propia copia con
/// enlace externo.
IK2_Q4_HD unsigned monotone_key(float f) {
    unsigned u;
    memcpy(&u, &f, sizeof(u));
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

/// The inverse of `monotone_key`.
IK2_Q4_HD float from_monotone_key(unsigned k) {
    const unsigned u = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

#undef IK2_Q4_HD

/// The smallest and the largest of the logits: `out_minmax[0]` is the min and `out_minmax[1]` the max.
///
/// The reduction is asynchronous: the caller reads the pair back with a `cudaMemcpyAsync` and a stream
/// sync (the sampling needs the range on the host to know how many candidates it got).
void qwen4_logit_range(const float* logits, int64_t n, float* out_minmax, void* stream);

/// The K largest logits, as the engine's candidate list: `out[0]` is the count, `out[1]` the threshold
/// bin, `out[2 .. 2+cap)` the token ids and `out[2+cap ..)` their logits (as floats).
///
/// `scratch` is the histogram's partial counts (`cand_scratch(n)` bytes) and `cap` the most candidates
/// the gather keeps.  `out` must have room for (2 + 2*cap) ints; the last two floats of that buffer are
/// used for the range.
void qwen4_topk_candidates(const float* logits, int64_t n, int K, int cap, int* scratch, int* out, void* stream);

}  // namespace ik2::qwen4
