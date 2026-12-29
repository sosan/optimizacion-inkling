// src/ik2/ik2_iq_decode.hpp - the IQ1_S / IQ3_S / IQ1_M decodes, in a header the device kernel AND a
// host-only test can both include.
//
// The decodes live here (not in ik2_kernels.cu) so that tests/ik2_iq_types_test.cpp can check them
// against ggml's own dequantize_row_iq1_s / _iq3_s / _iq1_m - the tables and the reference code of
// third_party/ggml - on the host, with no GPU.  The codebooks are the transcribed copies of
// ggml-common.h's (tools/check_iq_tables.py guards them against drift).
//
// Layouts (ggml-common.h):
//   block_iq1_s  { ggml_half d; uint8_t qs[32]; uint16_t qh[8]; }                  50 B, 256 values
//   block_iq3_s  { ggml_half d; uint8_t qs[64]; uint8_t qh[8];
//                   uint8_t signs[32]; uint8_t scales[4]; }                        110 B, 256 values
//   block_iq1_m  { uint8_t qs[32]; uint8_t qh[16]; uint8_t scales[8]; }             56 B, 256 values
//
// The grids: iq1s_grid_gpu packs eight int8 grid values as nibbles, each one the int8 value plus
// one (ggml's own CUDA path compensates with the -1 that sits in the delta); iq3s_grid packs four
// byte multipliers per entry.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "ik2_iq2_tables.h"
#include "ik2_block_geom.hpp"   // the type ids: `plain_value` needs kF32/kF16/kBF16, and the header that
                               // owns them is the one table the loader and the kernels share

// hipcc does NOT define __CUDACC__ (it defines __HIPCC__): the guard has to name both, or the
// device copy of the decodes compiles as host-only and the HIP build rejects every call.
#if defined(__CUDACC__) || defined(__HIPCC__)
#define IK2_HD __host__ __device__
#else
#define IK2_HD
#endif

namespace ik2::k {

/// The half of `h` as a float (the host and the device agree bit for bit).
IK2_HD inline float half_bits_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    uint32_t u;
    if (e == 0) {
        if (m == 0) {
            u = sign;
        } else {   // subnormal
            int sh = 0;
            uint32_t mm = m;
            while (!(mm & 1024)) mm <<= 1, ++sh;
            u = sign | ((uint32_t) (113 - sh) << 23) | ((mm & 1023) << 13);
        }
    } else if (e == 31) {
        u = sign | 0x7f800000u | (m << 13);
    } else {
        u = sign | ((e + 112) << 23) | (m << 13);
    }
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float f;
    std::memcpy(&f, &u, 4);
    return f;
#endif
}

// ---- the codebooks.  HIP rejects a __host__ variable referenced from a __host__ __device__ function,
// so each table has a __device__ copy (read with __ldg: lanes index them divergently) and a host copy,
// and the accessor picks by __CUDA_ARCH__ (hipcc defines it for AMD targets too).
#if defined(__CUDACC__) || defined(__HIPCC__)
// `static`: el header lo incluyen VARIOS .cu (los kernels y el camino int8 de los expertos), y una
// `__device__` sin `static` tendria enlace externo: dos definiciones del mismo simbolo y el enlazador
// falla.  Con `static` cada unidad de traduccion tiene la suya (unos kilobytes de memoria constante).
static __device__ const uint32_t d_iq1s_grid[2048] = {IK2_IQ1S_GRID_GPU};
static __device__ const uint32_t d_iq3s_grid[512] = {IK2_IQ3S_GRID};
// LOS GRIDS IQ2 Y LAS TABLAS DE SIGNOS.  Viven aqui (y no en el .cu de los kernels) porque el decodificador
// INT8 los necesita, y ese decoder tiene que poder comprobarse en el HOST: es la unica forma de saber que
// el camino int8 da los MISMOS pesos que el camino FP16 antes de gastarle una GPU.
static __device__ const uint64_t d_iq2xxs_grid[256] = {IK2_IQ2XXS_GRID};
static __device__ const uint64_t d_iq2xs_grid[512] = {IK2_IQ2XS_GRID};
static __device__ const uint64_t d_iq2s_grid[1024] = {IK2_IQ2S_GRID};
static __device__ const uint8_t d_ksigns[128] = {IK2_KSIGNS_IQ2XS};
static __device__ const uint8_t d_kmask[8] = {IK2_KMASK_IQ2XS};
#endif
static const uint32_t h_iq1s_grid[2048] = {IK2_IQ1S_GRID_GPU};
static const uint32_t h_iq3s_grid[512] = {IK2_IQ3S_GRID};
static const uint64_t h_iq2xxs_grid[256] = {IK2_IQ2XXS_GRID};
static const uint64_t h_iq2xs_grid[512] = {IK2_IQ2XS_GRID};
static const uint64_t h_iq2s_grid[1024] = {IK2_IQ2S_GRID};
static const uint8_t h_ksigns[128] = {IK2_KSIGNS_IQ2XS};
static const uint8_t h_kmask[8] = {IK2_KMASK_IQ2XS};

IK2_HD inline uint32_t iq1s_grid_at(int i) {
#if defined(__CUDA_ARCH__)
    return d_iq1s_grid[i];
#else
    return h_iq1s_grid[i];
#endif
}

IK2_HD inline uint32_t iq3s_grid_at(int i) {
#if defined(__CUDA_ARCH__)
    return __ldg(d_iq3s_grid + i);
#else
    return h_iq3s_grid[i];
#endif
}

IK2_HD inline uint64_t iq2xxs_grid_at(int i) {
#if defined(__CUDA_ARCH__)
    return d_iq2xxs_grid[i];
#else
    return h_iq2xxs_grid[i];
#endif
}

IK2_HD inline uint64_t iq2xs_grid_at(int i) {
#if defined(__CUDA_ARCH__)
    return d_iq2xs_grid[i];
#else
    return h_iq2xs_grid[i];
#endif
}

IK2_HD inline uint64_t iq2s_grid_at(int i) {
#if defined(__CUDA_ARCH__)
    return d_iq2s_grid[i];
#else
    return h_iq2s_grid[i];
#endif
}

/// The sign byte of a seven-bit sign code: bit `j` is the sign of the value `j` (the eighth has none).
IK2_HD inline uint8_t ksigns_at(int i) {
#if defined(__CUDA_ARCH__)
    return d_ksigns[i];
#else
    return h_ksigns[i];
#endif
}

/// The mask of the sign of the value `j`.
IK2_HD inline uint8_t kmask_at(int i) {
#if defined(__CUDA_ARCH__)
    return d_kmask[i];
#else
    return h_kmask[i];
#endif
}

//// LOS DECODIFICADORES INT8: EL CAMINO QUE DEQUANTIZA EN EL MOMENTO DE LA MULTIPLICACION.
//
// POR QUE EXISTEN.  El camino de siempre dequantiza el experto ENTERO a FP16 (megabytes que se escriben y
// se vuelven a leer) y luego multiplica con el.  El camino int8 multiplica directamente sobre los bytes
// cuantizados: el peso nunca existe en FP16, y lo que se lee son los bytes del fichero.
//
// LA EXACTITUD.  El peso del camino int8 es EXACTAMENTE el del camino FP16: el valor es un entero de ocho
// bits con su signo (la magnitud del grid, que cabe en int8) y la escala del sub-bloque multiplica.  En los
// pesos no se pierde NADA.  Lo que se pierde es la activacion, que se cuantiza a ocho bits por fila.
//
// EL EMPAQUETADO.  `w` lleva ocho palabras de 32 bits: cada palabra lleva cuatro pesos (un byte cada uno),
// en el orden en que se multiplican.  Es el formato que quiere `__dp4a` (que multiplica cuatro bytes por
// palabra) y el que quiere el mma de ocho bits (que toma 32 pesos por teja).
//
// LA ESCALA.  `scale` es la del sub-bloque entero (los 32 pesos la comparten), para que el resultado de la
// multiplicacion se pueda escalar de una vez.

/// IQ2_XXS: the 32 weights of the sub-block `ib` as int8, and the sub-block's scale.
///
/// The block is eight sub-blocks of 32 (the 256 values), each with four groups of eight: a byte of grid
/// index and seven bits of sign per group.  The scale is per sub-block.
IK2_HD inline void iq2xxs_sub32_i8(const uint8_t* b, int ib, uint32_t w[8], float& scale) {
    const uint8_t* q2 = b + 2 + 8 * ib;
    const uint32_t aux = (uint32_t) q2[4] | ((uint32_t) q2[5] << 8) | ((uint32_t) q2[6] << 16) |
                         ((uint32_t) q2[7] << 24);
    scale = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8))) * (0.5f + (float) (aux >> 28)) * 0.25f;
    for (int l = 0; l < 4; ++l) {
        const uint8_t signs = ksigns_at((aux >> (7 * l)) & 127);
        const uint64_t g = iq2xxs_grid_at(q2[l]);
        // las cuatro palabras del grupo: los cuatro bytes del grid, con su signo
        uint32_t lo = 0, hi = 0;
        for (int j = 0; j < 4; ++j) {
            const uint32_t mag = (uint32_t) ((g >> (8 * j)) & 0xFFu);
            const uint32_t v = (signs & kmask_at(j)) ? (0u - mag) & 0xFFu : mag;
            lo |= v << (8 * j);
        }
        for (int j = 4; j < 8; ++j) {
            const uint32_t mag = (uint32_t) ((g >> (8 * j)) & 0xFFu);
            const uint32_t v = (signs & kmask_at(j)) ? (0u - mag) & 0xFFu : mag;
            hi |= v << (8 * (j - 4));
        }
        w[2 * l] = lo;
        w[2 * l + 1] = hi;
    }
}

/// IQ3_S: the 32 weights of the sub-block `ib` as int8, and the sub-block's scale.
///
/// The block is four groups of 64, each of two halves of 32 (one scale nibble each); a half is four
/// groups of eight (a grid lookup of four values, a second of four, and one sign byte).
IK2_HD inline void iq3s_sub32_i8(const uint8_t* b, int ib, uint32_t w[8], float& scale) {
    const int grp = ib >> 1, half = ib & 1;
    const uint8_t sc = b[106 + grp];
    const float d = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8)));
    scale = d * (float) (1 + 2 * (half ? (sc >> 4) : (sc & 0xf)));
    const uint8_t* qs = b + 2 + 16 * grp + (half ? 8 : 0);
    const uint8_t qh = b[66 + 2 * grp + half];
    const uint8_t* signs = b + 74 + 8 * grp + (half ? 4 : 0);
    for (int l = 0; l < 4; ++l) {
        // los dos grid indices del grupo de ocho: los cuatro primeros y los cuatro ultimos
        const int idx0 = (int) qs[2 * l] | (int) (((qh >> (2 * l)) & 1) << 8);
        const int idx1 = (int) qs[2 * l + 1] | (int) (((qh >> (1 + 2 * l)) & 1) << 8);
        const uint32_t g0 = iq3s_grid_at(idx0);
        const uint32_t g1 = iq3s_grid_at(idx1);
        uint32_t lo = 0, hi = 0;
        for (int j = 0; j < 4; ++j) {
            const uint32_t mag = (g0 >> (8 * j)) & 0xFFu;
            const uint32_t v = (signs[l] & (1u << j)) ? (0u - mag) & 0xFFu : mag;
            lo |= v << (8 * j);
        }
        for (int j = 0; j < 4; ++j) {
            const uint32_t mag = (g1 >> (8 * j)) & 0xFFu;
            const uint32_t v = (signs[l] & (1u << (4 + j))) ? (0u - mag) & 0xFFu : mag;
            hi |= v << (8 * j);
        }
        w[2 * l] = lo;
        w[2 * l + 1] = hi;
    }
}

/// IQ2_XXS: value `i` of the block `b` (i in 0..255).  ggml type 16, 66 B / 256 values.
///
/// The block is eight sub-blocks of 32; each has four groups of eight (a byte of grid index and seven
/// bits of sign) and its own scale (the four high bits of the sign word).
IK2_HD inline float iq2xxs_decode(const uint8_t* b, int i) {
    const int ib = i / 32, il = (i % 32) / 8, j = i % 8;
    const uint8_t* q2 = b + 2 + 8 * ib;
    const uint32_t aux = (uint32_t) q2[4] | ((uint32_t) q2[5] << 8) | ((uint32_t) q2[6] << 16) |
                         ((uint32_t) q2[7] << 24);
    const float d = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8))) * (0.5f + (float) (aux >> 28)) * 0.25f;
    const uint8_t signs = ksigns_at((aux >> (7 * il)) & 127);
    const uint8_t grid = (uint8_t) (iq2xxs_grid_at(q2[il]) >> (8 * j));
    return d * (float) grid * ((signs & kmask_at(j)) ? -1.0f : 1.0f);
}

/// IQ1_S: value `i` of the block `b` (i in 0..255).  `d` is the block's scale, times the group scale.
IK2_HD inline float iq1s_decode(const uint8_t* b, int i) {
    const int ib = i / 32, il = (i % 32) / 8, j = i % 8;
    const uint8_t* qs = b + 2;
    const uint16_t h = ((const uint16_t*) (b + 34))[ib];
    const float delta = (h & 0x8000u) ? -1.0f - IK2_IQ1S_DELTA : -1.0f + IK2_IQ1S_DELTA;
    const float d = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8))) * (float) (2 * ((h >> 12) & 7) + 1);
    const uint32_t g = iq1s_grid_at(qs[4 * ib + il] | (((h >> (3 * il)) & 7) << 8));
    const uint32_t lo = g & 0x0f0f0f0fu, hi = (g >> 4) & 0x0f0f0f0fu;
    const uint8_t nib = (uint8_t) (j < 4 ? (lo >> (8 * j)) : (hi >> (8 * (j - 4))));
    return d * ((float) nib + delta);
}

/// IQ3_S: value `i` of the block `b` (i in 0..255).
///
/// The block is four groups of 64 values; each group is two halves of 32 (one scale nibble each), and
/// each half is four groups of 8 (a grid lookup of four values plus one sign byte).
IK2_HD inline float iq3s_decode(const uint8_t* b, int i) {
    const int grp = i / 64, r = i % 64, half = r / 32;
    const int l = (r % 32) / 8, p = r % 8;
    const float d = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8)));
    const uint8_t sc = b[106 + grp];
    const float db = d * (float) (half ? (1 + 2 * (sc >> 4)) : (1 + 2 * (sc & 0xf)));
    const uint8_t* qs = b + 2 + 16 * grp + (half ? 8 : 0);
    const uint8_t qh = b[66 + 2 * grp + half];
    // the sign bytes: eight per group of 64 (four for each half)
    const uint8_t* signs = b + 74 + 8 * grp + (half ? 4 : 0);
    const uint8_t code = qs[2 * l + (p < 4 ? 0 : 1)];
    // the grid's ninth bit (the top of the index) comes from qh, at a different bit for each of the
    // two grids of a group of eight
    const int idx = code | (((qh >> (p < 4 ? 2 * l : 1 + 2 * l)) & 1) << 8);
    const uint32_t g = iq3s_grid_at(idx);
    const float gv = (float) ((g >> (8 * (p & 3))) & 0xffu);
    return db * gv * ((signs[l] & (1u << p)) ? -1.0f : 1.0f);
}

/// IQ1_M: value `i` of the block `b` (i in 0..255).
///
/// The scales hold the block's fp16 scale (spread over the four u16) and the 3-bit scale of each
/// half of every 32-value group.
IK2_HD inline float iq1m_decode(const uint8_t* b, int i) {
    const int ib = i / 32, il = (i % 32) / 8, j = i % 8;
    // the fp16 scale d, spread over the four u16 of `scales`: one nibble each out of four bytes - the
    // high nibble of bytes 49, 51, 53 and 55, in that order
    const uint16_t hb = (uint16_t) (((b[49] >> 4) & 0xf) | (b[51] & 0xf0) |
                                    (((b[53] >> 4) & 0xf) << 8) | (((b[55] >> 4) & 0xf) << 12));
    const float d = half_bits_to_float(hb);
    // the 3-bit block scale: two halves per u16, the low three bits of one half and the next three
    const uint16_t w = (uint16_t) (b[48 + 2 * (ib / 2)] | (b[49 + 2 * (ib / 2)] << 8));
    const float dl = d * (float) (2 * ((w >> (6 * (ib % 2) + (il < 2 ? 0 : 3))) & 7) + 1);
    // the grid index: the low eight bits from qs, the high three from qh
    const uint8_t qh = b[32 + 2 * ib + il / 2];
    const int idx = b[4 * ib + il] | (((qh >> (4 * (il % 2))) & 7) << 8);
    const float delta = (qh & (0x08 << (4 * (il % 2)))) ? -1.0f - IK2_IQ1S_DELTA : -1.0f + IK2_IQ1S_DELTA;
    const uint32_t g = iq1s_grid_at(idx);
    const uint32_t lo = g & 0x0f0f0f0fu, hi = (g >> 4) & 0x0f0f0f0fu;
    const uint8_t nib = (uint8_t) (j < 4 ? (lo >> (8 * j)) : (hi >> (8 * (j - 4))));
    return dl * ((float) nib + delta);
}

/// Q2_K: value `i` of the block `b` (i in 0..255).  ggml type 10, 84 B / 256 values.
///
/// The block is two halves of 128; each half is four groups of 32 (a 4-bit scale and a 4-bit min packed in
/// one byte) and each group of 32 is two runs of 16 (the low two bits of one quants byte each).
IK2_HD inline float q2k_decode(const uint8_t* b, int i) {
    const int n = i / 128;          // the half (0 or 1)
    const int j = (i % 128) / 32;   // the group of 32 inside the half
    const int t = i % 32;           // the value inside the group
    const uint8_t sc = b[8 * n + 2 * j + t / 16];
    const float d = half_bits_to_float((uint16_t) (b[80] | (b[81] << 8)));
    const float dmin = half_bits_to_float((uint16_t) (b[82] | (b[83] << 8)));
    const float dl = d * (float) (sc & 0xF);
    const float ml = dmin * (float) (sc >> 4);
    const uint8_t q = b[16 + 32 * n + t];
    return dl * (float) (int8_t) ((q >> (2 * j)) & 3) - ml;
}

/// Q3_K: value `i` of the block `b` (i in 0..255).  ggml type 11, 110 B / 256 values.
///
/// The block is two halves of 128; each half is four groups of 32 (a 6-bit scale) and each group of 32 is
/// two runs of 16 (two bits of quant plus one bit of sign in the hmask).  The scales are twelve bytes
/// holding sixteen 6-bit values: four of them split across two bytes, so they are unpacked here.
IK2_HD inline float q3k_decode(const uint8_t* b, int i) {
    const int n = i / 128;
    const int j = (i % 128) / 32;
    const int t = i % 32;
    const int is = 8 * n + 2 * j + t / 16;
    const uint8_t* s = b + 96;
    int us;
    if (is < 4) {
        us = (s[is] & 0xF) | (((s[is + 8] >> 0) & 3) << 4);
    } else if (is < 8) {
        us = (s[is] & 0xF) | (((s[is + 4] >> 2) & 3) << 4);
    } else if (is < 12) {
        us = (s[is - 8] >> 4) | (((s[is] >> 4) & 3) << 4);
    } else {
        us = (s[is - 8] >> 4) | (((s[is - 4] >> 6) & 3) << 4);
    }
    const float d = half_bits_to_float((uint16_t) (b[108] | (b[109] << 8)));
    const float dl = d * (float) ((int8_t) us - 32);
    const uint8_t m = (uint8_t) (1 << (4 * n + j));
    const uint8_t q = b[32 + 32 * n + t];
    const uint8_t hm = b[t];
    return dl * ((float) (int8_t) ((q >> (2 * j)) & 3) - ((hm & m) ? 0.0f : 4.0f));
}

// ---- los tres floats planos (ggml 0, 1 y 30).
//
// El `decode_value` de ik2_kernels.cu solo tenia la tabla de formatos de bloque y terminaba con
// `return 0.0f`.  Eso esta bien para un tipo que no conoces, pero los tres floats planos SI se leen en
// este motor: el `token_embd.weight` del paquete GSQ-RCO es F16 y su tabla se decodifica fila a fila con
// `decode_host`.  Leido como bloque, un embedding F16 salia TODO CEROS - sin NaN, sin fallo, y el token 0
// en cada paso, que es lo que veia el usuario.  La conversion vive aqui, con `half_bits_to_float`, para
// que un test de host pueda comprobarla sin GPU (igual que los IQ de arriba).
//
// Los ids (`kF32`, `kF16`, `kBF16`) y `is_plain_type` estan en ik2_block_geom.hpp: son la tabla de tipos.

/// El valor del elemento `v` de un tensor de floats planos: F32 son cuatro bytes little-endian; F16 y
/// BF16 dos, y el BF16 es la mitad alta de un f32.
IK2_HD inline float plain_value(int type, const uint8_t* blocks, size_t v) {
    if (type == kBF16) {
        const uint8_t* b = blocks + v * 2;
        const uint16_t h = (uint16_t) (b[0] | (b[1] << 8));
#if defined(__CUDA_ARCH__)
        return __uint_as_float((uint32_t) h << 16);
#else
        uint32_t u = (uint32_t) h << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
#endif
    }
    if (type == kF16) return half_bits_to_float((uint16_t) (blocks[v * 2] | (blocks[v * 2 + 1] << 8)));
    const uint8_t* b = blocks + v * 4;
#if defined(__CUDA_ARCH__)
    return __uint_as_float((uint32_t) b[0] | ((uint32_t) b[1] << 8) | ((uint32_t) b[2] << 16) |
                           ((uint32_t) b[3] << 24));
#else
    uint32_t u = (uint32_t) b[0] | ((uint32_t) b[1] << 8) | ((uint32_t) b[2] << 16) | ((uint32_t) b[3] << 24);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
#endif
}

}   // namespace ik2::k
