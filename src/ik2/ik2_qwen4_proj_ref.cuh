// src/ik2/ik2_qwen4_proj_ref.cuh - the GDN layer's projections as a HOST REFERENCE.
//
// The same five products as src/ik2/ik2_qwen4_proj.cuh (which runs them on the device), written as plain
// loops so that a test can pin them without a GPU - and so that the device stage has something to be checked
// against on real hardware.
//
// THE POINT OF THIS FILE is the LAYOUT.  Every weight is [out][in] with `in` CONTIGUOUS: row `o` of a weight
// is a contiguous run of `n_in` values, and `y[o] = sum_i w[o*n_in + i] * x[i]`.  A weight laid out the other
// way round ([in][out], so that row `i` holds the `n_out` weights of input `i`) produces a plausible, wrong
// number - the shapes are the same and the value is not.  That is the bug this reference exists to make
// impossible to write.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ik2::qwen4::proj_ref {

/// An IEEE binary16 value, as f32.  The host-side counterpart of `__half2float`.
inline float half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t man = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;   // +-0
        } else {
            // a subnormal half: normalise it
            int e = -1;
            uint32_t m = man;
            do {
                ++e;
                m <<= 1;
            } while (!(m & 0x400u));
            bits = sign | ((uint32_t)(127 - 15 - e) << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (man << 13);   // inf / nan
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

/// A bfloat16 value, as f32: the same 16 bits, shifted.
inline float bf16_to_float(uint16_t b) {
    const uint32_t bits = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

/// An f32 value, as bfloat16 bits (round to nearest even).
inline uint16_t float_to_bf16(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    if (((bits >> 23) & 0xff) == 0xff) return (uint16_t)(bits >> 16);   // inf / nan
    const uint32_t rounded = bits + 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)(rounded >> 16);
}

/// An f32 value, as IEEE binary16 bits (round to nearest even).
inline uint16_t float_to_half(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exp = (int32_t)((bits >> 23) & 0xff) - 127 + 15;
    const uint32_t man = bits & 0x7fffffu;
    if (((bits >> 23) & 0xff) == 0xff) return (uint16_t)(sign | 0x7c00u | (man ? 0x200u : 0u));
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        const uint32_t m = man | 0x800000u;
        const uint32_t shift = (uint32_t)(14 - exp);
        const uint32_t half_m = m >> shift;
        const uint32_t rest = m & ((1u << shift) - 1u);
        const uint32_t bump = (rest > (1u << (shift - 1))) || (rest == (1u << (shift - 1)) && (half_m & 1u));
        return (uint16_t)(sign | (half_m + bump));
    }
    const uint32_t m = man >> 13;
    const uint32_t rest = man & 0x1fffu;
    const uint32_t half_m = m + ((rest > 0x1000u) || (rest == 0x1000u && (m & 1u)) ? 1u : 0u);
    return (uint16_t)(sign | ((uint32_t) exp << 10) | half_m);
}

/// `y[o] = sum_i w[o*n_in + i] * x[i]`, with the weight's values read as f16.
inline void gemv_f16(const uint16_t* w, int64_t n_in, int64_t n_out, const float* x, float* y) {
    for (int64_t o = 0; o < n_out; ++o) {
        const uint16_t* row = w + o * n_in;
        float acc = 0.0f;
        for (int64_t i = 0; i < n_in; ++i) acc += half_to_float(row[i]) * x[i];
        y[o] = acc;
    }
}

/// `y[o] = sum_i w[o*n_in + i] * x[i]`, with the weight's values read as bf16.
inline void gemv_bf16(const uint16_t* w, int64_t n_in, int64_t n_out, const float* x, float* y) {
    for (int64_t o = 0; o < n_out; ++o) {
        const uint16_t* row = w + o * n_in;
        float acc = 0.0f;
        for (int64_t i = 0; i < n_in; ++i) acc += bf16_to_float(row[i]) * x[i];
        y[o] = acc;
    }
}

/// The four projections that read the residual stream, as plain loops.
///
/// The dense ones are projected over the FP16 image of the activation (the same rounding the device stage
/// does), and the two BF16 gates over the F32 activation.
inline void project(int64_t n_embd, int64_t conv_channels, int64_t value_dim, int64_t h_v, const uint16_t* w_qkv,
                    const uint16_t* w_gate, const uint16_t* w_alpha, const uint16_t* w_beta, const float* x,
                    const uint16_t* x16, float* qkv, float* alpha, float* beta, float* z) {
    // the FP16 image of the activation, read the way the device reads it
    std::vector<float> x16f((size_t) n_embd);
    for (int64_t i = 0; i < n_embd; ++i) x16f[(size_t) i] = half_to_float(x16[i]);

    gemv_f16(w_qkv, n_embd, conv_channels, x16f.data(), qkv);
    gemv_f16(w_gate, n_embd, value_dim, x16f.data(), z);
    gemv_bf16(w_alpha, n_embd, h_v, x, alpha);
    gemv_bf16(w_beta, n_embd, h_v, x, beta);
}

/// The closing projection, as plain loops.
inline void project_out(int64_t n_embd, int64_t value_dim, const uint16_t* w_out, const float* y, float* out) {
    std::vector<float> y16f((size_t) value_dim);
    for (int64_t i = 0; i < value_dim; ++i) y16f[(size_t) i] = half_to_float(float_to_half(y[i]));
    gemv_f16(w_out, value_dim, n_embd, y16f.data(), out);
}

}  // namespace ik2::qwen4::proj_ref
