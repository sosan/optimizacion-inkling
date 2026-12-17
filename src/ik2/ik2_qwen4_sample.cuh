// src/ik2/ik2_qwen4_sample.cuh - the device's half of the sampling (see ik2_qwen4_sample.hpp for the
// arithmetic, which is host-side and testable without a GPU).
#pragma once

#include <cstdint>

namespace ik2::qwen4 {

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
