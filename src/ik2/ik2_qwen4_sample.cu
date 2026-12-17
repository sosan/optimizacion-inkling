// src/ik2/ik2_qwen4_sample.cu - the device's half of the sampling: the top-K of the logits.
//
// The arithmetic of the distribution is in the header (ik2_qwen4_sample.hpp), where a host test can
// check it.  What needs a GPU is the SELECTION: the logits are (n_vocab) floats - 151936 of them - and
// picking the largest sixty of them on the host would cost more than the model step that produced them.
//
// THE SELECTION IS THE ENGINE'S.  `cand_topk` (src/ik2/ik2_kernels.cu) is a histogram of the values over
// a range, a threshold bin where the K-th value falls, and a gather of everything above it.  It is exact
// (the count can exceed K when the values tie inside the threshold bin, and the caller takes the largest
// of those), and it is what the engine's own path uses.
//
// THE RANGE IS COMPUTED, NOT ASSUMED.  The engine's path knows its logits are soft-capped to a known
// range; these are not, so a reduction over the values gives the range the histogram needs.  One block,
// one pass: it is the same cost as the copy of the logits to the host that the greedy path already paid.
#include "ik2_qwen4_sample.cuh"

#include <cuda_runtime.h>

#include "ik2_kernels.cuh"

namespace ik2::qwen4 {

namespace {

/// The smallest and the largest of the logits: out[0] is the min, out[1] the max.
///
/// ONE BLOCK, one pass over the values, a block reduction.  A grid-wide reduction would need two launches
/// and a second buffer; the logits are 600 KB and one block reads them in a few microseconds.
__global__ void logit_range_kernel(const float* __restrict__ x, int64_t n, float* __restrict__ out) {
    __shared__ float smin, smax;
    if (threadIdx.x == 0) {
        smin = INFINITY;
        smax = -INFINITY;
    }
    __syncthreads();
    float lo = INFINITY, hi = -INFINITY;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) blockDim.x * gridDim.x) {
        const float v = x[i];
        lo = fminf(lo, v);
        hi = fmaxf(hi, v);
    }
    // the block's reduction
    __shared__ float red[2][256];
    red[0][threadIdx.x] = lo;
    red[1][threadIdx.x] = hi;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            red[0][threadIdx.x] = fminf(red[0][threadIdx.x], red[0][threadIdx.x + off]);
            red[1][threadIdx.x] = fmaxf(red[1][threadIdx.x], red[1][threadIdx.x + off]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        smin = red[0][0];
        smax = red[1][0];
    }
    __syncthreads();
    // the blocks' reduction, through the output (the caller reads it back to the host anyway)
    if (threadIdx.x == 0) {
        atomicMin((int*) &out[0], __float_as_int(smin));
        atomicMax((int*) &out[1], __float_as_int(smax));
    }
}

}  // namespace

void qwen4_logit_range(const float* logits, int64_t n, float* out_minmax, void* stream) {
    if (!logits || !out_minmax || n <= 0) return;
    // the sentinel: the min starts at +inf and the max at -inf, so the atomic min/max find the real ones
    const float inf = INFINITY;
    cudaMemcpyAsync(out_minmax, &inf, 4, cudaMemcpyHostToDevice, (cudaStream_t) stream);
    cudaMemcpyAsync(out_minmax + 1, &inf, 4, cudaMemcpyHostToDevice, (cudaStream_t) stream);
    logit_range_kernel<<<8, 256, 0, (cudaStream_t) stream>>>(logits, n, out_minmax);
}

void qwen4_topk_candidates(const float* logits, int64_t n, int K, int cap, int* scratch, int* out, void* stream) {
    if (!logits || !out || n <= 0 || K <= 0) return;
    // THE RANGE.  The histogram needs it, and the logits are not soft-capped here.
    float* range = out + 2 + 2 * cap;   // the range rides at the end of the output buffer
    qwen4_logit_range(logits, n, range, stream);
    float h_range[2] = {0.0f, 0.0f};
    cudaMemcpyAsync(h_range, range, 8, cudaMemcpyDeviceToHost, (cudaStream_t) stream);
    cudaStreamSynchronize((cudaStream_t) stream);
    float lo = h_range[0], hi = h_range[1];
    if (!(hi > lo)) {
        // ALL THE LOGITS ARE EQUAL (or there is only one): the histogram would divide by zero.  The
        // candidate is then the first token.
        cudaMemsetAsync(out, 0, (size_t) (2 + 2 * cap) * 4, (cudaStream_t) stream);
        out[0] = 1;
        out[2] = 0;
        reinterpret_cast<float*>(out + 2 + cap)[0] = lo;
        return;
    }
    k::cand_topk(logits, (int) n, lo, hi, K, cap, scratch, out, (cudaStream_t) stream);
}

}  // namespace ik2::qwen4
