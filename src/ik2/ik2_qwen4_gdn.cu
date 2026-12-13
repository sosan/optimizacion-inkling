// src/ik2/ik2_qwen4_gdn.cu - the GDN layer's device half, sequenced over the Strata kernels.
//
// The kernels themselves live in src/kernels/cuda/gdn.cu (the recurrence, the conv, the two norms) and
// src/kernels/cuda/elementwise.cu (the SiLU, the scale, the gates), both brought in from the engine tree; their
// contracts are declared by include/strata/kernels/gdn.hpp and include/strata/kernels/elementwise.hpp.
//
// This file adds no arithmetic of its own.  It is the ORDER, and the order is the contract: a GDN layer is
// eight steps in a fixed sequence, and every one of them has a plausible-looking wrong order (see the header).
#include "ik2_qwen4_gdn.cuh"

#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/gdn.hpp"

#include <cuda_runtime.h>

namespace ik2::qwen4 {

namespace {

/// The q|k|v split, in one launch: three contiguous runs of one buffer, copied out.
///
/// A host-side loop would dereference device pointers, and three `cudaMemcpyAsync` calls would be three
/// launches for what is one copy of three runs.  The split is a RESHAPE of the SiLU'd conv output: q at
/// [0, qk), k at [qk, 2qk), v at [2qk, C).
__global__ void gdn_split_kernel(const float* __restrict__ src, float* __restrict__ q, float* __restrict__ k,
                                 float* __restrict__ v, int64_t qk, int64_t value_dim) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < qk) {
        q[i] = src[i];
        k[i] = src[qk + i];
    }
    if (i < value_dim) v[i] = src[2 * qk + i];
}

}  // namespace

void gdn_layer_step(const GdnParams& p, const float* conv_w, const float* ssm_norm, const float* dt,
                    const float* ssm_a, float* qkv, float* alpha, float* beta, const float* z, GdnState& st,
                    GdnScratch& s, float eps, void* stream) {
    using namespace strata::kernels;

    const int64_t C = p.conv_channels();
    const int64_t qk = p.h_k * p.S;

    // 1. the causal conv over the projection's output, then SiLU on the WHOLE output - BEFORE the split
    gdn_conv_step(st.conv_state, qkv, conv_w, s.conv, C, p.d_conv, stream);
    silu_inplace(s.conv, C, stream);

    // 2. the split
    {
        const int64_t n = qk > p.value_dim() ? qk : p.value_dim();
        const unsigned threads = 256;
        gdn_split_kernel<<<(unsigned) ((n + threads - 1) / threads), threads, 0, (cudaStream_t) stream>>>(
            s.conv, s.q, s.k, s.v, qk, p.value_dim());
    }

    // 3. q and k are normalised; v is NOT
    gdn_l2_norm(s.q, p.h_k, p.S, eps, stream);
    gdn_l2_norm(s.k, p.h_k, p.S, eps, stream);

    // 4. the recurrence needs a 1/sqrt(S) beyond the normalisation, and on q ONLY
    scale_inplace(s.q, qk, 1.0f / sqrtf((float) p.S), stream);

    // 5. beta and the gate: beta is a sigmoid (the step's contract wants a fraction) and the gate is
    //    softplus(alpha + dt) * ssm_a
    gdn_beta_gate(beta, p.h_v, stream);
    gdn_gate(alpha, dt, ssm_a, s.gate, 1, p.h_v, stream);

    // 6. the recurrence, then the closing norm: y = rms_norm(o) * ssm_norm * sigmoid(z)
    GdnShapes gs;
    gs.S = p.S;
    gs.h_k = p.h_k;
    gs.h_v = p.h_v;
    gdn_step(st.state, s.q, s.k, s.v, s.gate, beta, s.o, gs, stream);
    gdn_out_norm(s.o, z, ssm_norm, s.y, p.h_v, p.S, eps, stream);
}

}  // namespace ik2::qwen4
