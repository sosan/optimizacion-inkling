// src/ik2/ik2_qwen4_load_host.hpp - the load's host-side conversion of a tensor's bytes to floats, for the
// three forms that are NOT block types: F32, F16 and BF16.
//
// THE BUG THIS FILE EXISTS FOR.  A GGUF's small vectors are often plain F32 (the GSQ-RCO pack's
// `ffn_gate_inp_shexp.weight` and `nextn.enorm.weight` are).  F32 IS NOT A BLOCK TYPE: the block table answers
// "values per block = 0" for it, and the dequantizer answers 0.0f.  A loader that routes every non-BF16 tensor
// through the block table therefore has only two outcomes for an F32 tensor - a loud "not a whole number of
// blocks", or, if the check is skipped, a weight of ZEROS that loads happily and generates garbage.  This file
// reads the three plain forms directly, so that the block path is only ever reached by a real block type.
//
// It stops at floats on purpose: turning them into the bits a consumer reads (BF16 for the mixer and the
// router, F16 for the PLE's conv) is `ik2_qwen4_proj_ref.cuh`'s rounding, and the dequantizing of a real block
// type needs the CUDA translation unit's `decode_host`.  The loader chains the three.
#pragma once

#include <cstdint>
#include <cstring>

#include "ik2_qwen4_bind.cuh"        // kTypeF32 / kTypeF16 / kTypeBF16
#include "ik2_qwen4_proj_ref.cuh"    // half_to_float

namespace ik2::qwen4 {

/// The floats of a tensor whose type is one of the three plain forms, or false when the type is anything else
/// (a block type, or a type the loader cannot read).  `out` must hold `n` floats.
inline bool host_widen(uint32_t type, const uint8_t* data, uint64_t n, float* out) {
    if (type == kTypeF32) {
        std::memcpy(out, data, (size_t) n * 4);
        return true;
    }
    if (type == kTypeF16) {
        const uint16_t* h = (const uint16_t*) data;
        for (uint64_t i = 0; i < n; ++i) out[(size_t) i] = proj_ref::half_to_float(h[(size_t) i]);
        return true;
    }
    if (type == kTypeBF16) {   // the high 16 bits of an f32
        const uint16_t* h = (const uint16_t*) data;
        for (uint64_t i = 0; i < n; ++i) {
            const uint32_t bits = (uint32_t) h[(size_t) i] << 16;
            std::memcpy(&out[(size_t) i], &bits, 4);
        }
        return true;
    }
    return false;
}

} // namespace ik2::qwen4
