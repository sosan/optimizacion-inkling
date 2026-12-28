// src/ik2/ik2_qwen4_moe.cuh - the qwen4exp MoE block: the router and the shared expert.
//
// EVERY LAYER OF A qwen4exp MODEL HAS ONE, and it is two separate paths:
//
//   * the ROUTER picks `k` of the `n_expert` experts for this token, and their weights.  Its logits come
//     from a BF16 projection (the artifact stores the router that way) and the routing itself is a softmax
//     over ALL the experts followed by a top-k.
//
//   * the SHARED EXPERT is one extra expert that every token runs, whose output is ADDED to the routed
//     output and not weighted against it.  Its own scalar gate (a BF16 vector) scales the whole thing.
//
// The ROUTED experts are NOT here: they are the model's bulk (256 experts for Qwen4-35B-A3B) and they live in
// the expert cache, which packs them in the artifact's own EXL3-style layout.  This file owns the routing
// DECISION and the shared expert; the experts themselves are the cache's business.
//
// THE SEMANTICS are pinned by the host reference (src/ik2/ik2_qwen4_moe_ref.cuh) and its test: the softmax is
// over all the experts and not over the selected ones, a tie keeps the LOWER index, the renormalisation
// carries ggml's 2**-14 clamp, and the shared expert's gate is silu(gate) * up (not sigmoid(gate) * up).
#pragma once

#include <cstdint>
#include <vector>
// The matrix-product handle, DECLARED and not included: a host-only test includes this header, and it has
// no CUDA toolkit.  A repeated typedef of the same type is legal in C++, so the real cublas_v2.h can still be
// included afterwards.
#if defined(__HIP_PLATFORM_AMD__)
#include <cublas_v2.h>
#else
typedef struct cublasContext* cublasHandle_t;
#endif




#include "ik2_qwen4_geom.cuh"

namespace ik2::qwen4 {

/// The MoE block's weights, as the caller loaded them (device pointers).
struct MoeWeights {
    // the router, BF16 bits, [n_expert, n_embd] with n_embd contiguous
    const uint16_t* w_router = nullptr;
    // the shared expert's scalar gate, BF16 bits, [n_embd]
    const uint16_t* w_gate_inp_shexp = nullptr;
    // the shared expert's three projections, FP16, [out][in] with `in` contiguous
    const uint16_t* w_gate_shexp = nullptr;  ///< [n_ff, n_embd]
    const uint16_t* w_up_shexp = nullptr;    ///< [n_ff, n_embd]
    const uint16_t* w_down_shexp = nullptr;  ///< [n_embd, n_ff]
};

/// The scratch the MoE block's step needs, carved once by the caller.
struct MoeScratch {
    float* logits = nullptr;    ///< [n_expert] - the router's logits
    int32_t* ids = nullptr;     ///< [k] - the selected experts
    float* weights = nullptr;   ///< [k] - their renormalised weights
    float* gate = nullptr;      ///< [n_ff] - the shared expert's gate projection, then h = silu(gate) * up
    float* up = nullptr;        ///< [n_ff] - the shared expert's up projection
    uint16_t* h16 = nullptr;    ///< [n_ff] - h's FP16 image, for the down projection
    float* gate_logit = nullptr;  ///< [1] - the scalar gate's logit, then its sigmoid
    /// The router's ids, ON THE HOST.
    ///
    /// `experts_run` decides which expert to bring in on the HOST (the copy of the expert's bytes is a
    /// host-launched memcpy), so it reads `ids[j]` THERE.  With the device pointer it was reading device
    /// memory from the host: a segfault, not a wrong number - and one that only the single-token path
    /// hit, because the batch path had been copying the ids to the host all along.
    std::vector<int32_t> host_ids;
};

/// One token's routing: the router's logits, the top-k ids and their weights.
///
/// The router's weight is BF16 and the ACTIVATION STAYS F32 - the artifact's router is not an F32 matrix and
/// rounding the activation to BF16 would change which experts are picked.
void moe_route(cublasHandle_t blas, const Geometry& g, const MoeWeights& w, const float* x, MoeScratch& s,
               void* stream);

/// One token's shared expert: the gate and up projections, silu(gate) * up, the down projection, and the
/// scalar gate.  `out` receives the shared expert's contribution (n_embd).
void moe_shared_expert(cublasHandle_t blas, const Geometry& g, const MoeWeights& w, const float* x,
                       const uint16_t* x16, MoeScratch& s, float* out, void* stream);

}  // namespace ik2::qwen4
