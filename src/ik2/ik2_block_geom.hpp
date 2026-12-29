// src/ik2/ik2_block_geom.hpp - the ggml block geometry (values per block, bytes per block) of every quant type
// the engine reads, as a HOST header.
//
// It lived as two functions inside ik2_kernels.cu, where only a CUDA translation unit could reach it.  The
// loader's host-side checks (the --check pass, and the split tool's mirror of it) need the same table to
// verify that a tensor's element count is a multiple of its block's and that its bytes fit the file - so it
// lives here, in one place, and ik2_kernels.cu includes it instead of defining it.
//
// The ids are ggml's (kQ8_0 = 8, kQ4_K = 12, kIQ3_XXS = 18...); a type outside this table returns 0, which
// the callers read as "not a type I know", the same way the dequantizer does.
#pragma once

#include <cstddef>

namespace ik2::k {

// ggml type ids of the blocks these decode.  (Duplicated from ik2_kernels.cuh's constants so this header does
// not pull in cuda_runtime.h; the values are the ABI, not a choice.)
constexpr int kQ8_0 = 8, kQ2_K = 10, kQ3_K = 11, kQ4_K = 12, kQ5_K = 13, kQ6_K = 14, kIQ2_XXS = 16,
              kIQ2_XS = 17, kIQ3_XXS = 18, kIQ1_S = 19, kIQ3_S = 21, kIQ2_S = 22, kIQ4_XS = 23,
              kIQ1_M = 29, kMXFP4 = 39, kNVFP4 = 40, kQ2_0 = 42;

// Los tres floats PLANOS (ggml 0, 1 y 30).  No son formatos de bloque: `block_values` les responde 0, y
// eso es lo que los llamadores leen como "un tipo que no conozco".  El motor SI los lee - el
// `token_embd.weight` del paquete GSQ-RCO es F16, y la tabla de embeddings se decodifica fila a fila con
// `decode_host`, que se apoya en `decode_value`: hasta ahora `decode_value` solo tenia la tabla de bloques
// y caia a `return 0.0f`, asi que un embedding F16 se leia TODO CEROS.  No falla nada, no hay NaN, y cada
// paso sale el token 0.  Los ids viven aqui -la tabla de tipos de una sola fuente- para que el cargador y
// los kernels la compartan; `plain_value` (ik2_iq_decode.hpp) hace la conversion.
constexpr int kF32 = 0, kF16 = 1, kBF16 = 30;

/// `true` para un tipo que `plain_value` puede leer: uno de los tres floats planos.
inline bool is_plain_type(int type) { return type == kF32 || type == kF16 || type == kBF16; }

/// Values one block holds (0: not one of the block types).
inline int block_values(int type) {
    return type == kNVFP4 ? 64 : type == kQ8_0 ? 32 : type == kMXFP4 ? 32 : type == kQ2_0 ? 64
         : type == kQ2_K || type == kQ3_K || type == kQ4_K || type == kQ5_K || type == kQ6_K ||
           type == kIQ2_XXS || type == kIQ2_XS || type == kIQ3_XXS || type == kIQ1_S || type == kIQ2_S ||
           type == kIQ4_XS || type == kIQ3_S || type == kIQ1_M ? 256 : 0;
}

/// Bytes one block takes (0: not one of the block types).
inline std::size_t block_bytes(int type) {
    return type == kNVFP4 ? 36 : type == kQ8_0 ? 34 : type == kMXFP4 ? 17 : type == kQ2_0 ? 18 : type == kQ2_K ? 84
         : type == kQ3_K ? 110 : type == kQ4_K ? 144 : type == kQ5_K ? 176 : type == kQ6_K ? 210
         : type == kIQ2_XXS ? 66 : type == kIQ2_XS ? 74 : type == kIQ3_XXS ? 98 : type == kIQ1_S ? 50
         : type == kIQ2_S ? 82 : type == kIQ4_XS ? 136 : type == kIQ3_S ? 110 : type == kIQ1_M ? 56 : 0;
}

/// Bytes a tensor of `n` values takes: `n / block_values` blocks of `block_bytes` each.  0 for a type this
/// header does not know, or for an `n` that is not a whole number of blocks (the callers treat both as an
/// error, because the loader cannot read such a tensor).
inline std::size_t tensor_bytes(int type, std::size_t n) {
    const int v = block_values(type);
    if (v == 0 || n % (std::size_t) v != 0) return 0;
    return (n / (std::size_t) v) * block_bytes(type);
}

} // namespace ik2::k
