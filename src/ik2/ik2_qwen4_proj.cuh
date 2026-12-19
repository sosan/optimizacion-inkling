// src/ik2/ik2_qwen4_proj.cuh - the GDN layer's PROJECTIONS: the five matrix products that read the residual
// stream and write the layer's inputs.
//
// A GDN layer's step (src/ik2/ik2_qwen4_gdn.cuh) is: five projections, then the recurrence, then a sixth
// projection.  This file is the projections half; the recurrence half is the other one.
//
// THE FIVE WEIGHTS, and why they are not all the same type:
//
//   attn_qkv.weight    [conv_channels, n_embd]  FP16   the fused q|k|v projection
//   attn_gate.weight   [value_dim, n_embd]       FP16   the output gate z (the qkv projection's sibling)
//   ssm_out.weight     [n_embd, value_dim]       FP16   the closing projection
//   ssm_alpha.weight   [h_v, n_embd]             BF16   the decay gate's pre-activation
//   ssm_beta.weight    [h_v, n_embd]             BF16   the write strength's pre-activation
//
// The engine keeps alpha and beta in BF16 because the artifact stores them that way, and it projects them over
// an F32 activation (`bf16_gemv_fp32_mmvf`): the activation is NOT rounded, only the weight is BF16.  The other
// three are quantized in the GGUF and reach the device as an FP16 copy (ik2's `load_mat` -> `k::decode_f16`),
// projected over the FP16 image of the residual - which is what every other dense layer in this engine does.
//
// THE LAYOUT is [out][in] with `in` CONTIGUOUS, for every one of the five.  That is the GGUF's own convention
// (ne0 = the input axis is the fast axis) and the one `bf16_gemv` and `k::gemm16` both expect.  A weight laid
// out the other way round gives a plausible, wrong number - hence the reference in ik2_qwen4_proj_ref.cuh
// spells the layout out and the test pins it.
#pragma once

#include <cstdint>
// The matrix-product handle, DECLARED and not included: a host-only test includes this header, and it has
// no CUDA toolkit.  A repeated typedef of the same type is legal in C++, so the real cublas_v2.h can still be
// included afterwards.
#if defined(__HIP_PLATFORM_AMD__)
#include <cublas_v2.h>
#else
typedef struct cublasContext* cublasHandle_t;
#endif




#include "ik2_qwen4_gdn.cuh"

namespace ik2::qwen4 {

/// One GDN layer's bound weights, as the caller loaded them (device pointers).
struct GdnWeights {
    // the three dense projections, FP16, [out][in] with `in` contiguous
    const uint16_t* w_qkv = nullptr;   ///< [conv_channels, n_embd]
    const uint16_t* w_gate = nullptr;  ///< [value_dim, n_embd]
    const uint16_t* w_out = nullptr;   ///< [n_embd, value_dim]
    // the two gates, BF16 bits, [h_v][n_embd] with `n_embd` contiguous
    const uint16_t* w_alpha = nullptr;  ///< [h_v, n_embd]
    const uint16_t* w_beta = nullptr;   ///< [h_v, n_embd]
};

/// The four projections that read the residual stream.
///
///   x        (n_embd)   f32   the residual stream
///   x16      (n_embd)   f16   the same activation as FP16 (the dense projections' input)
//   qkv      (conv_channels)  OUT: attn_qkv.weight @ x
///   alpha    (h_v)      OUT: ssm_alpha.weight @ x
///   beta     (h_v)      OUT: ssm_beta.weight @ x
///   z        (value_dim)     OUT: attn_gate.weight @ x
///
/// The handle is the caller's (the engine keeps one per device).  `alpha` and `beta` are projected over the
/// F32 activation, the other three over the FP16 image.
void gdn_project(cublasHandle_t blas, const GdnParams& p, const GdnWeights& w, const float* x, const uint16_t* x16,
                 float* qkv, float* alpha, float* beta, float* z, void* stream);

/// The closing projection: `out = ssm_out.weight @ y`.
///
///   y        (value_dim)  f32   the recurrence's closing norm (gdn_out_norm's output)
///   y16      (value_dim)  f16   scratch: the same activation as FP16, written here
///   out      (n_embd)     f32   OUT: the layer's contribution, NOT yet added to the residual
void gdn_project_out(cublasHandle_t blas, const GdnParams& p, const GdnWeights& w, const float* y, uint16_t* y16,
                     float* out, void* stream);

}  // namespace ik2::qwen4
