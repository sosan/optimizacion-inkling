// ik2_qwen4_mtp.cu - the MTP block on the device.
//
// The join is two norms, a concatenation and one matrix-vector product, so it is a handful of element-wise
// kernels plus a gemv - nothing that needs a kernel of its own beyond the ones the trunk already has.  What
// the block adds to the model is the ORDER (enorm on the embedding, hnorm on the previous hidden) and the
// weights, both of which the host reference pins down.
#include "ik2_qwen4_mtp.cuh"

#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"

#include <cuda_runtime.h>

namespace ik2::qwen4 {

namespace {

/// The concatenation of two rows, each already normalised.  One thread per output column.
__global__ void join_kernel(float* joined, const float* e, const float* h, int64_t d) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * d) return;
    joined[i] = i < d ? e[i] : h[i - d];
}

}  // namespace

bool mtp_join(const MtpWeights& w, const MtpParams& p, const float* e, const float* h, float* joined,
              float* state, float eps) {
    if (!w.eh_proj || !w.enorm || !w.hnorm || !e || !h || !joined || !state) return false;
    if (p.d <= 0 || w.eh_proj_rows != p.d || w.eh_proj_cols != 2 * p.d) return false;

    cudaStream_t stream = nullptr;

    // Each input is normalised in place, under its own weight: `enorm` on the embedding, `hnorm` on the
    // previous hidden.  Neither is the block's attn_norm.
    strata::kernels::rms_norm_weighted(const_cast<float*>(e), w.enorm, 1, p.d, eps, stream);
    strata::kernels::rms_norm_weighted(const_cast<float*>(h), w.hnorm, 1, p.d, eps, stream);

    const int64_t n = 2 * p.d;
    join_kernel<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(joined, e, h, p.d);

    // The projection reads a BF16 weight and an FP32 input, the same route the trunk's output projection
    // takes.  The host reference is FP32 throughout and is the ground truth for the ORDER; this is the
    // device's arithmetic on the same inputs.
    strata::kernels::bf16_gemv_fp32_mmvf(joined, w.eh_proj, state, w.eh_proj_cols, w.eh_proj_rows, stream);
    return true;
}

}  // namespace ik2::qwen4