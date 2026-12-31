// src/ik2/ik2_qwen4_probe.cuh - the finiteness probe, shared by the layer's two paths.
//
// WHAT IT IS.  With `IK2_PROBE_FINITE=1`, every stage that WRITES an activation is followed by a probe that
// copies the buffer to the host and counts the values that are not finite (NaN, +Inf, -Inf).  The first
// stage with a non-zero count is where the number went bad.
//
// WHY IT IS A HEADER.  The probe has to run in BOTH paths: the single-token one (`layer_step`, in
// `ik2_qwen4_layer.cu`) and the batched one (`ik2_qwen4_batch.cu`, the PREFILL's).  The prefill is where the
// FIRST token's logits come from, so a probe only in the decode path would miss the very first thing that
// breaks: the prompt's own pass through the layers.
//
// THE COST.  With the variable unset the probe returns on its first line: no copy, no scan, no print.  With
// it set, every probe copies the whole activation to the host, which is slow - this is a DIAGNOSTIC, not a
// mode to run for speed.
//
// THE COPY IS ON THE LAYER'S OWN STREAM.  A blocking `cudaMemcpy` waits for the NULL stream, and with a
// non-blocking stream (`cudaStreamNonBlocking`) that is NOT the layer's stream: the copy would read the
// buffer BEFORE the stage wrote it, and the probe would measure the previous stage's values.  The copy is
// therefore an async one on the SAME stream, with its sync after it.
#pragma once

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#include "ik2_qwen4_finite.hpp"

namespace ik2::qwen4 {

/// Counts the non-finite values in `ptr[0..n)` and says so on stderr, naming the layer and the stage.
///
/// The arithmetic that decides what counts as bad is `scan_finite`'s (`ik2_qwen4_finite.hpp`), so a host
/// test pins it and a bug in it cannot make this log lie.
inline void probe_finite(int64_t layer, const char* what, const float* ptr, int64_t n, void* stream) {
    const char* on = std::getenv("IK2_PROBE_FINITE");
    if (on == nullptr || on[0] == '0') return;
    if (ptr == nullptr || n <= 0) return;
    std::vector<float> buf((size_t) n);
    cudaStream_t st = (cudaStream_t) stream;
    cudaError_t e = cudaMemcpyAsync(buf.data(), ptr, (size_t)(n * sizeof(float)), cudaMemcpyDeviceToHost, st);
    if (e == cudaSuccess) e = cudaStreamSynchronize(st);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "maya-ik2: probe %s l%lld: cudaMemcpy failed: %s\n", what, (long long)layer,
                     cudaGetErrorString(e));
        return;
    }
    const FiniteScan sc = scan_finite(buf.data(), n);
    std::fprintf(stderr, "maya-ik2: probe %s l%lld: n=%lld bad=%lld", what, (long long)layer, (long long)n,
                 (long long)sc.bad);
    if (sc.bad > 0)
        std::fprintf(stderr, " first_bad_idx=%lld val=%g", (long long)sc.first_bad, (double)sc.first_bad_val);
    std::fprintf(stderr, "\n");
}

}  // namespace ik2::qwen4
