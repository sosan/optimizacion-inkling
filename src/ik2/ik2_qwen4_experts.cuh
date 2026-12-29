// src/ik2/ik2_qwen4_experts.cuh - the ROUTED experts of a qwen4exp layer: the model's bulk.
//
// A qwen4exp MoE layer holds 256 experts (Qwen4-35B-A3B) and a token runs 8 of them.  Each expert is three
// matrices - gate, up, down - and they live in the GGUF as THREE-DIMENSIONAL tensors:
//
//     blk.N.ffn_gate_exps.weight   shape {n_embd, n_ff, n_expert}
//     blk.N.ffn_up_exps.weight     shape {n_embd, n_ff, n_expert}
//     blk.N.ffn_down_exps.weight   shape {n_ff, n_embd, n_expert}
//
// GGUF's ne[0] varies fastest, so an expert's slice is the rows of its own shape CONTIGUOUS - the same
// [out][in] layout with the input contiguous that every dense weight in this engine uses.  Gate and up are
// n_ff rows of n_embd; down is n_embd rows of n_ff.  All three hold n_embd * n_ff elements, so their FP16
// image is the same size for all three even when their QUANTIZED sizes are not: each slice is `stride_X`
// bytes of its own tensor, where X is the matrix.
//
// LAS TRES PUEDEN SER DE TIPOS DISTINTOS.  El artifact real (Qwen4-35B-A3B-GSQ-RCO) las trae mezcladas: en
// 20 de sus 41 capas gate y up son de un tipo (p.ej. IQ2_XXS) y down de otro (p.ej. IQ3_S).  Por eso cada
// matriz lleva SU tipo y SU stride, y el buffer crudo las tres rebanadas va en 0, stride_gate y
// stride_gate + stride_up.
//
// WHY THEY ARE NOT DECOMPRESSED ONCE.  The whole set is the model's size: 256 experts x 3 matrices x
// (2048 x 512) elements is 18 GB of weights for Qwen4-35B-A3B, and its FP16 image would be 38 GB.  So the
// experts stay QUANTIZED where the file put them, and the eight a token picks are brought over and expanded
// one at a time, into a scratch that holds one expert.  That is the same trade the engine makes with its EXL3
// planes, and it is why the expert path is a per-token copy instead of a load-time one.
//
// THE EXPANSION IS `k::decode_f16` - the dequantizer this engine already uses for every dense weight - so the
// experts are read with the SAME code and the SAME arithmetic as the rest of the model.  A type the dequantizer
// does not know is refused here, loudly, instead of producing noise.
//
// THE MATHEMATICS is the shared expert's (src/ik2/ik2_qwen4_moe.cuh): silu(gate) * up, then the down
// projection, then the router's weight on the result.  What differs is that the routed experts' outputs are
// SUMMED with their weights, while the shared expert's is added unscaled by the router.

#include <cstdint>

// The matrix-product handle, DECLARED and not included: a host-only test includes this header, and it has
// no CUDA toolkit.  A repeated typedef of the same type is legal in C++, so the real cublas_v2.h can still be
// included afterwards.
// The handle's type, without pulling cublas_v2.h in.  Under HIP cublasHandle_t is already a macro for
// hipblasHandle_t (a void*), so re-typedefing it there is a redefinition.
#if defined(__HIP_PLATFORM_AMD__)
#include <cublas_v2.h>   // el shim de hip_compat: ahi cublasHandle_t es un macro de hipblasHandle_t
#else
typedef struct cublasContext* cublasHandle_t;
#endif



#include "strata/core/layout.hpp"

#include "ik2_qwen4_expert_pool.cuh"
#include "ik2_qwen4_geom.cuh"
#include "ik2_qwen4_moe_group.hpp"

#pragma once

namespace ik2::qwen4 {

/// The routed experts of one layer, as the file holds them.
struct ExpertWeights {
    // the raw bytes of the three 3-D tensors, HOST pointers into the mmapped file
    const uint8_t* gate = nullptr;
    const uint8_t* up = nullptr;
    const uint8_t* down = nullptr;
    // los bytes de UN experto de CADA matriz: el de SU tipo, `tensor_bytes / n_expert` de cada tensor.
    // Las tres no tienen por qué medir lo mismo: el artifact real trae gate y up de un tipo y down de otro.
    uint64_t stride_gate = 0;
    uint64_t stride_up = 0;
    uint64_t stride_down = 0;
    // el tipo GGUF de cada matriz, por separado: tampoco tienen por qué coincidir
    uint32_t type_gate = 0;
    uint32_t type_up = 0;
    uint32_t type_down = 0;
    // las formas: gate y up son [n_ff][n_embd], down es [n_embd][n_ff]
    int64_t n_embd = 0;
    int64_t n_ff = 0;
    int64_t n_expert = 0;

    /// El tamaño del slot del pool y del buffer crudo: las tres rebanadas, cada una con SU stride.
    uint64_t slot_bytes() const { return stride_gate + stride_up + stride_down; }
    /// El offset de la rebanada de up y de down dentro de `raw`: gate en 0, up tras gate, down tras las dos.
    uint64_t off_up() const { return stride_gate; }
    uint64_t off_down() const { return stride_gate + stride_up; }
};

/// The scratch one layer's routed experts need.  It holds ONE expert's worth, because the experts are
/// expanded one at a time: the eight a token picks are processed in turn and only their weighted sums survive.
struct ExpertScratch {
    // the device side: the quantized bytes of one expert (three slices), and their FP16 image
    uint8_t* raw = nullptr;
    uint16_t* w = nullptr;
    // the projections' outputs.  In the GROUPED path they hold a WHOLE GROUP (up to `max_group` tokens),
    // not one token: the group's projections are one GEMM with as many rows as the group has tokens.
    float* gate = nullptr;
    float* up = nullptr;
    float* h = nullptr;
    uint16_t* h16 = nullptr;
    float* y = nullptr;
    // the accumulated routed output: (n_tokens, n_embd) in the grouped path, (n_embd) in the single one
    float* acc = nullptr;
    // the grouped path's gathered activations: (n_pairs, n_embd) FP16, the pairs' rows in pair order
    uint16_t* xg = nullptr;
    // ---- EL CAMINO INT8: la activacion cuantizada a ocho bits y su escala (una potencia de dos por fila).
    // `xq` es la de gate y up (n_embd de ancho) y `xq2` la de down (n_ff de ancho).  Las escalas van en
    // `xscale` y `xscale2`.
    int8_t* xq = nullptr;
    int8_t* xq2 = nullptr;
    float* xscale = nullptr;
    float* xscale2 = nullptr;
    // the pair list on the device: the token of each pair and the router's weight slot of each pair
    int32_t* pair_token = nullptr;
    int32_t* pair_slot = nullptr;
    // how many tokens a group may hold (the chunk's size)
    int32_t max_group = 1;
};

/// The bytes one layer's routed experts need on the device, for experts of this type.
///
/// The parts are carved separately, so the formula and the carve have to agree: the raw bytes of one
/// expert's three matrices, their FP16 image, the two projections' outputs and h, h's FP16 image, and the
/// accumulator.
inline uint64_t expert_scratch_bytes(const Geometry& g, uint32_t type) {
    const uint64_t elems = (uint64_t) g.n_embd * (uint64_t) g.n_ff;
    uint64_t raw = elems * 2;   // the widest a plain tensor gets: F16 or BF16
    int elems_per_block = 0, bytes_per_block = 0;
    if (strata::block_geometry(type, elems_per_block, bytes_per_block) && elems_per_block > 0 &&
        elems % (uint64_t) elems_per_block == 0)
        raw = elems / (uint64_t) elems_per_block * (uint64_t) bytes_per_block;
    return raw * 3 + elems * 2 * 3 + (uint64_t) g.n_ff * 4 * 3 + (uint64_t) g.n_ff * 2 +
           (uint64_t) g.n_embd * 4 * 2;
}

/// The bytes the GROUPED path needs: the same expert buffers, but sized for a WHOLE GROUP instead of one
/// token, plus the chunk's gather (`B*K` rows) and the pair list on the device.
///
/// A group may hold up to `B` tokens, so the projections are sized for `B`.  The formula and the carve have
/// to agree, exactly as the single-token one's do.
inline uint64_t expert_scratch_bytes_grouped(const Geometry& g, uint32_t type, int32_t B, int32_t K) {
    const uint64_t elems = (uint64_t) g.n_embd * (uint64_t) g.n_ff;
    uint64_t raw = elems * 2;   // the widest a plain tensor gets: F16 or BF16
    int elems_per_block = 0, bytes_per_block = 0;
    if (strata::block_geometry(type, elems_per_block, bytes_per_block) && elems_per_block > 0 &&
        elems % (uint64_t) elems_per_block == 0)
        raw = elems / (uint64_t) elems_per_block * (uint64_t) bytes_per_block;
    const uint64_t ng = (uint64_t) B;   // a group may hold every token of the chunk
    const uint64_t np = (uint64_t) B * (uint64_t) K;
    // EL CAMINO INT8: la activacion cuantizada (un byte por peso, dos buffers: el de gate y up, que es de
    // n_embd de ancho, y el de down, que es de n_ff) y las escalas (una por fila, en dos buffers).
    const uint64_t i8 = ng * (uint64_t) g.n_embd + ng * (uint64_t) g.n_ff + ng * 4 * 2;
    return raw * 3 + elems * 2 * 3 + ng * g.n_ff * 4 * 3 + ng * g.n_ff * 2 + ng * g.n_embd * 4 +
           (uint64_t) B * g.n_embd * 4 + np * g.n_embd * 2 + np * 4 * 2 + i8;
}

/// EL CAMINO INT8 DE LOS EXPERTOS.
///
/// Se enciende con `expert_int8_enable(true)` (la CLI: `--int8-experts`).  Con el camino encendido, los
/// expertos IQ2_XXS e IQ3_S se multiplican sobre sus bytes cuantizados, sin dequantizar el experto entero a
/// FP16: el trafico de memoria baja de varios megabytes por experto a sus pocos cientos de kilobytes.
///
/// APAGADO POR DEFECTO.  El camino int8 no se ha podido comparar contra el de FP16 en una GPU todavia (este
/// motor se prueba sin GPU), y los dos dan numeros que NO son iguales (la activacion se cuantiza a ocho
/// bits).  Con el flag apagado el motor hace exactamente lo que hacia antes; con el flag encendido hace el
/// camino nuevo, y se pueden comparar los dos en la misma maquina.
void expert_int8_enable(bool on);

/// Whether the int8 path is on.
bool expert_int8_enabled();

/// Whether the dequantizer can read this type.  The expert path needs it: an unknown type would be expanded
/// into noise, and noise is a number.
///
/// INLINE, so a host test can check the list against the types the real artifacts carry.  The list is the
/// dequantizer's (src/ik2/ik2_kernels.cuh): the K-quants, the IQ family, the 8-bit one, and the two 4-bit
/// packs.  Q3_K, Q4_0, Q5_0, Q8_K, IQ4_NL, IQ3_S and IQ1_M are NOT in it, so an artifact quantized with
/// those is refused rather than expanded into noise.
inline bool expert_type_supported(uint32_t gguf_type) {
    switch (gguf_type) {
        case 8:    // Q8_0
        case 10:   // Q2_K
        case 11:   // Q3_K
        case 12:   // Q4_K
        case 13:   // Q5_K
        case 14:   // Q6_K
        case 16:   // IQ2_XXS
        case 17:   // IQ2_XS
        case 18:   // IQ3_XXS
        case 19:   // IQ1_S
        case 21:   // IQ3_S
        case 22:   // IQ2_S
        case 23:   // IQ4_XS
        case 29:   // IQ1_M
        case 39:   // MXFP4
        case 40:   // NVFP4
        case 42:   // Q2_0
            return true;
        default:
            return false;
    }
}

/// The routed experts' run for one token: the experts `ids` names, weighted by `weights`, summed into
/// `s.acc` (which the caller zeroed).
///
/// `x` is the F32 activation the experts read and `x16` its FP16 image - the same pair the shared expert
/// takes, because both read the residual stream.
///
/// `pool` is the VRAM pool of the experts (null: the expert is copied into the scratch, as it always was)
/// and `layer` the layer's index, which is half of the pool's key: the same expert id in another layer is
/// another expert.
void experts_run(cublasHandle_t blas, const Geometry& g, const ExpertWeights& w, const int* ids, const float* weights,
                 int k, const float* x, const uint16_t* x16, ExpertScratch& s, ExpertPool* pool, int layer,
                 void* stream);

/// THE GROUPED run for a WHOLE CHUNK: `groups` names the chunk's experts, and each distinct expert is
/// copied and expanded ONCE and serves every token that chose it.
///
/// `pairs` and `groups` are the host-side grouping (`moe_group_pairs`); `pair_token` and `pair_slot` are
/// the device copies of the pair list's token and weight-slot columns; `weights` is the router's weight
/// array (the device one, `(B, K)` f32).  `x16` is the chunk's FP16 image and `xg` the gather's target.
/// `acc` is `(B, n_embd)` and the caller zeroed it.
void experts_run_grouped(cublasHandle_t blas, const Geometry& g, const ExpertWeights& w, const MoePair* pairs,
                          const MoeGroup* groups, int32_t n_groups, const int32_t* pair_token,
                          const int32_t* pair_slot, const float* weights, const uint16_t* x16, uint16_t* xg,
                          int32_t n_pairs, float* acc, ExpertScratch& s, ExpertPool* pool, int layer, void* stream);

}  // namespace ik2::qwen4
