// src/ik2/ik2_qwen4_experts.cu - the routed experts' device half.
#include "ik2_qwen4_experts.cuh"

#include <cuda_runtime.h>

#include "ik2_kernels.cuh"
#include "strata/kernels/elementwise.hpp"

namespace ik2::qwen4 {

namespace {

/// acc[i] += w * y[i] - the router's weight on one expert's output.
///
/// The weight is a DEVICE value (the router wrote it on the device), so it cannot be a kernel argument: a
/// host float would mean reading it back, which syncs the stream in the middle of the layer.
__global__ void axpy_kernel(const float* __restrict__ y, const float* __restrict__ w, float* __restrict__ acc,
                            int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    acc[i] += w[0] * y[i];
}

/// out[i] = silu(gate[i]) * up[i] - the expert's middle step.
///
/// silu is applied IN PLACE on the gate first (the Strata set has it), and then the product is this kernel's
/// own: the set has no product of two vectors.
__global__ void silu_mul_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = gate[i] * up[i];
}

}  // namespace


void experts_run(cublasHandle_t blas, const Geometry& g, const ExpertWeights& w, const int* ids, const float* weights,
                 int k, const float* x, const uint16_t* x16, ExpertScratch& s, void* stream) {
    if (!expert_type_supported(w.type)) return;   // (the caller checked; this is the belt to the braces)
    const int64_t ne = g.n_embd, nff = g.n_ff;
    const uint64_t elems = (uint64_t) ne * (uint64_t) nff;
    const int threads = 256;
    const int64_t blocks = (nff + threads - 1) / threads;
    const int64_t oblocks = (ne + threads - 1) / threads;

    for (int j = 0; j < k; ++j) {
        const int e = ids[j];
        if (e < 0 || e >= w.n_expert) continue;

        // the expert's three quantized matrices, over as they are
        cudaMemcpyAsync(s.raw, w.gate + (uint64_t) e * w.stride, w.stride, cudaMemcpyHostToDevice,
                        (cudaStream_t) stream);
        cudaMemcpyAsync(s.raw + w.stride, w.up + (uint64_t) e * w.stride, w.stride, cudaMemcpyHostToDevice,
                        (cudaStream_t) stream);
        cudaMemcpyAsync(s.raw + 2 * w.stride, w.down + (uint64_t) e * w.stride, w.stride, cudaMemcpyHostToDevice,
                        (cudaStream_t) stream);

        // and their FP16 image: gate, up, then down
        k::decode_f16((int) w.type, s.raw, (size_t) elems, s.w, (cudaStream_t) stream);
        k::decode_f16((int) w.type, s.raw + w.stride, (size_t) elems, s.w + elems, (cudaStream_t) stream);
        k::decode_f16((int) w.type, s.raw + 2 * w.stride, (size_t) elems, s.w + 2 * elems, (cudaStream_t) stream);

        // the gate and up projections
        k::gemm16(blas, s.w, (int) nff, (int) ne, x16, 1, s.gate, (int) nff);
        k::gemm16(blas, s.w + elems, (int) nff, (int) ne, x16, 1, s.up, (int) nff);
        // h = silu(gate) * up
        strata::kernels::silu_inplace(s.gate, nff, stream);
        silu_mul_kernel<<<(unsigned) blocks, threads, 0, (cudaStream_t) stream>>>(s.gate, s.up, s.h, nff);
        // the down projection reads h, so h needs its FP16 image
        strata::kernels::f32_to_f16_bulk(s.h, s.h16, nff, stream);
        k::gemm16(blas, s.w + 2 * elems, (int) ne, (int) nff, s.h16, 1, s.y, (int) ne);

        // and the router's weight on the result
        axpy_kernel<<<(unsigned) oblocks, threads, 0, (cudaStream_t) stream>>>(s.y, weights + j, s.acc, ne);
    }
}

}  // namespace ik2::qwen4
