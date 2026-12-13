// src/ik2/ik2_qwen4_moe.cu - the qwen4exp MoE block's device half: the router and the shared expert.
#include "ik2_qwen4_moe.cuh"

#include <cuda_runtime.h>

#include "ik2_kernels.cuh"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/router_top10.hpp"

namespace ik2::qwen4 {

namespace {

/// out[i] = silu(gate[i]) * up[i], in one launch.
///
/// The Strata elementwise set has a silu and a scale but no product of two vectors, and the shared expert's
/// middle step is exactly that.  Writing it here keeps the composition in one place instead of three launches.
__global__ void silu_mul_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    out[i] = (g / (1.0f + __expf(-g))) * up[i];
}

/// out[0] = 1 / (1 + exp(-x[0])) - the shared expert's SCALAR gate.
__global__ void sigmoid_scalar_kernel(const float* __restrict__ x, float* __restrict__ out) {
    if (threadIdx.x || blockIdx.x) return;
    out[0] = 1.0f / (1.0f + __expf(-x[0]));
}

/// out[i] = x[i] * s[0], where the SCALE lives on the device.
///
/// The shared expert's scalar gate is a device value (it comes out of a projection), so `scale_inplace` - which
/// takes a host float - cannot apply it without a round trip that would sync the stream mid-capture.
__global__ void scale_by_device_kernel(const float* __restrict__ x, const float* __restrict__ s, float* __restrict__ out,
                                       int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = x[i] * s[0];
}

}  // namespace

void moe_route(cublasHandle_t blas, const Geometry& g, const MoeWeights& w, const float* x, MoeScratch& s,
               void* stream) {
    // the router's logits: a BF16 weight over the F32 activation.
    strata::kernels::bf16_gemv_fp32_mmvf(x, w.w_router, s.logits, g.n_embd, g.n_expert, stream);
    // the routing: a softmax over ALL the experts, the top-k by (weight DESC, index ASC), and the
    // renormalisation with ggml's 2**-14 clamp.
    strata::kernels::router_top10(s.logits, 1, g.n_expert, g.n_expert_used, s.ids, s.weights, stream);
}

void moe_shared_expert(cublasHandle_t blas, const Geometry& g, const MoeWeights& w, const float* x,
                       const uint16_t* x16, MoeScratch& s, float* out, void* stream) {
    const int64_t nff = g.n_ff, ne = g.n_embd;
    const int threads = 256;
    const int64_t blocks = (nff + threads - 1) / threads;

    // the gate and up projections.
    k::gemm16(blas, w.w_gate_shexp, (int) nff, (int) ne, x16, 1, s.gate, (int) nff);
    k::gemm16(blas, w.w_up_shexp, (int) nff, (int) ne, x16, 1, s.up, (int) nff);
    // h = silu(gate) * up
    silu_mul_kernel<<<(unsigned) blocks, threads, 0, (cudaStream_t) stream>>>(s.gate, s.up, s.gate, nff);
    // the down projection reads h, so h needs its FP16 image.
    strata::kernels::f32_to_f16_bulk(s.gate, s.h16, nff, stream);
    k::gemm16(blas, w.w_down_shexp, (int) ne, (int) nff, s.h16, 1, out, (int) ne);

    // the scalar gate: a BF16 vector over the F32 activation, then a sigmoid.
    strata::kernels::bf16_gemv_fp32_mmvf(x, w.w_gate_inp_shexp, s.gate_logit, ne, 1, stream);
    sigmoid_scalar_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(s.gate_logit, s.gate_logit);

    // out = h * g, with g on the device.
    const int64_t ob = (ne + threads - 1) / threads;
    scale_by_device_kernel<<<(unsigned) ob, threads, 0, (cudaStream_t) stream>>>(out, s.gate_logit, out, ne);
}

}  // namespace ik2::qwen4
