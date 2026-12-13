// src/ik2/ik2_qwen4_layer.cu - the complete qwen4exp layer's device half.
#include "ik2_qwen4_layer.cuh"

#include <cuda_runtime.h>

#include "ik2_kernels.cuh"
#include "strata/kernels/elementwise.hpp"

namespace ik2::qwen4 {

namespace {

/// dst[i] = a[i] + b[i] - the residual.
///
/// A kernel of its own because the residual is the one step the layer does twice, and the Strata elementwise
/// set has an `add_inplace` that takes two pointers but no way to say "the first one is also the source".
__global__ void add_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ dst,
                           int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = a[i] + b[i];
}

}  // namespace


void layer_step(cublasHandle_t blas, const Geometry& g, const LayerWeights& w, bool is_qsa, GdnState* gdn_st,
                QsaLayerState* qsa_st, LayerScratch& s, const float* h_in, float* h_out, int64_t pos, int32_t pos_base,
                float eps, void* stream) {
    const int64_t ne = g.n_embd;
    const int threads = 256;
    const int64_t blocks = (ne + threads - 1) / threads;

    // ---- the attention half's input: the residual, normalised
    cudaMemcpyAsync(s.h_norm, h_in, (size_t) ne * 4, cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
    strata::kernels::rms_norm_weighted(s.h_norm, w.attn_norm, 1, ne, eps, stream);
    strata::kernels::f32_to_f16_bulk(s.h_norm, s.h_norm16, ne, stream);

    if (is_qsa) {
        // the full attention: it ends at the gated attention, and its output projection brings it to n_embd
        qsa_layer_step(blas, g, w.qsa, *qsa_st, s.qsa, s.h_norm, s.h_norm16, s.attn_out, pos, pos_base, stream);
    } else {
        // the linear attention: five projections, the recurrence, and the closing projection
        GdnParams p;
        p.S = g.ssm_state_size;
        p.h_k = g.ssm_k_heads;
        p.h_v = g.ssm_v_heads;
        p.d_conv = g.ssm_d_conv;
        p.n_embd = ne;
        gdn_project(blas, p, w.gdn, s.h_norm, s.h_norm16, s.gdn.qkv, s.gdn.alpha, s.gdn.beta, s.gdn.z, stream);
        gdn_layer_step(p, w.ssm_conv, w.ssm_norm, w.ssm_dt, w.ssm_a, s.gdn.qkv, s.gdn.alpha, s.gdn.beta, s.gdn.z,
                       *gdn_st, s.gdn, eps, stream);
        gdn_project_out(blas, p, w.gdn, s.gdn.y, s.proj16, s.proj, stream);
        // and the projection's output is the layer's contribution
        cudaMemcpyAsync(s.attn_out, s.proj, (size_t) ne * 4, cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
    }

    // ---- the first residual
    add_kernel<<<(unsigned) blocks, threads, 0, (cudaStream_t) stream>>>(h_in, s.attn_out, s.h_mid, ne);

    // ---- the MoE half's input: the stream, normalised
    cudaMemcpyAsync(s.f_norm, s.h_mid, (size_t) ne * 4, cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
    strata::kernels::rms_norm_weighted(s.f_norm, w.ffn_norm, 1, ne, eps, stream);
    strata::kernels::f32_to_f16_bulk(s.f_norm, s.f_norm16, ne, stream);

    // ---- the MoE: the routing, the shared expert and the routed ones
    moe_route(blas, g, w.moe, s.f_norm, s.moe, stream);
    moe_shared_expert(blas, g, w.moe, s.f_norm, s.f_norm16, s.moe, s.moe_out, stream);
    // the routed experts' contribution is ADDED to the shared one's: the shared expert is not one of the
    // router's picks, it runs for every token.
    cudaMemsetAsync(s.experts.acc, 0, (size_t) ne * 4, (cudaStream_t) stream);
    experts_run(blas, g, w.experts, s.moe.ids, s.moe.weights, g.n_expert_used, s.f_norm, s.f_norm16, s.experts,
                stream);
    add_kernel<<<(unsigned) blocks, threads, 0, (cudaStream_t) stream>>>(s.moe_out, s.experts.acc, s.moe_out, ne);

    // ---- the second residual
    add_kernel<<<(unsigned) blocks, threads, 0, (cudaStream_t) stream>>>(s.h_mid, s.moe_out, h_out, ne);
}

}  // namespace ik2::qwen4
