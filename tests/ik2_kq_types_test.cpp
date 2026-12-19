// tests/ik2_kq_types_test.cpp - the Q2_K / Q3_K decodes (src/ik2/ik2_iq_decode.hpp) against ggml's own
// dequantizers, on the host, with no GPU.
//
// The oracle is ggml's: the block layouts of third_party/ggml/ggml-common.h and the reference
// dequantizers transcribed below from ggml/src/ggml-quants.c (MIT License,
// Copyright (c) 2023-2026 The ggml authors).  A second oracle is the engine's own
// engine/src/quant/dequant.cpp, which is an INDEPENDENT transcription (it unpacks the six-bit scales
// the way ggml's aux[] trick does, where the port's decode unpacks them directly).  The port's decodes
// must agree with both VALUE FOR VALUE, bit for bit: they read the same blocks and do the same
// arithmetic, so a single flipped bit in a scale or a mask shows up as a mismatch.
//
// Why these two: the GSQ-RCO Q4_K_S file stores ten of its 911 tensors (the MoE gate/up of the
// layers 0, 1, 2, 12 and 13) in Q2_K and Q3_K, and the Q3_K family stores most of them so.
//
// Build (host only, no CUDA):
//   g++ -std=c++20 -Wall -Wextra -I third_party/ggml -I src/ik2 -I engine/include
//       tests/ik2_kq_types_test.cpp engine/src/quant/dequant.cpp -o /tmp/t_kq
//   /tmp/t_kq
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

#include "../src/ik2/ik2_iq_decode.hpp"

#include "strata/quant/dequant.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, ...)                                                     \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                 \
            std::printf(__VA_ARGS__);                                        \
            std::printf("\n");                                               \
            g_fail++;                                                        \
        }                                                                    \
    } while (0)

// ---- ggml's reference dequantizers (ggml/src/ggml-quants.c), transcribed.

void ref_q2_K(const block_q2_K* x, float* y) {
    const float d = ik2::k::half_bits_to_float(x->d);
    const float min = ik2::k::half_bits_to_float(x->dmin);
    const uint8_t* q = x->qs;
    int is = 0;
    float dl, ml;
    for (int n = 0; n < QK_K; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc = x->scales[is++];
            dl = d * (sc & 0xF);
            ml = min * (sc >> 4);
            for (int l = 0; l < 16; ++l) *y++ = dl * ((int8_t) ((q[l] >> shift) & 3)) - ml;
            sc = x->scales[is++];
            dl = d * (sc & 0xF);
            ml = min * (sc >> 4);
            for (int l = 0; l < 16; ++l) *y++ = dl * ((int8_t) ((q[l + 16] >> shift) & 3)) - ml;
            shift += 2;
        }
        q += 32;
    }
}

void ref_q3_K(const block_q3_K* x, float* y) {
    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;
    uint32_t aux[4];
    const int8_t* scales = (const int8_t*) aux;
    const float d_all = ik2::k::half_bits_to_float(x->d);
    const uint8_t* q = x->qs;
    const uint8_t* hm = x->hmask;
    uint8_t m = 1;
    std::memcpy(aux, x->scales, 12);
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    int is = 0;
    float dl;
    for (int n = 0; n < QK_K; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            dl = d_all * (scales[is++] - 32);
            for (int l = 0; l < 16; ++l) {
                *y++ = dl * ((int8_t) ((q[l + 0] >> shift) & 3) - ((hm[l + 0] & m) ? 0 : 4));
            }
            dl = d_all * (scales[is++] - 32);
            for (int l = 0; l < 16; ++l) {
                *y++ = dl * ((int8_t) ((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
            }
            shift += 2;
            m <<= 1;
        }
        q += 32;
    }
}

// ---- the comparison

/// One block of `type` (10 or 11) filled with `bytes`, dequantized three ways and compared bit for bit.
void check_block(int type, const uint8_t* raw, const char* what) {
    float ref[256], eng[256], mine[256];
    if (type == 10) {
        ref_q2_K((const block_q2_K*) raw, ref);
    } else {
        ref_q3_K((const block_q3_K*) raw, ref);
    }
    // the engine's own dequant (an independent transcription)
    const bool ok_eng = strata::quant::dequant_row(type == 10 ? strata::quant::Type::Q2_K : strata::quant::Type::Q3_K,
                                                    raw, eng, 256);
    CHECK(ok_eng, "%s: the engine's dequant_row refused the type", what);
    for (int i = 0; i < 256; ++i) {
        mine[i] = type == 10 ? ik2::k::q2k_decode(raw, i) : ik2::k::q3k_decode(raw, i);
    }
    for (int i = 0; i < 256; ++i) {
        uint32_t a = 0, b = 0, c = 0;
        std::memcpy(&a, &ref[i], 4);
        std::memcpy(&b, &eng[i], 4);
        std::memcpy(&c, &mine[i], 4);
        if (a != c || b != c) {
            CHECK(false, "%s: value %d: ggml %.9g (0x%08x), engine %.9g (0x%08x), port %.9g (0x%08x)", what, i,
                  ref[i], (unsigned) a, eng[i], (unsigned) b, mine[i], (unsigned) c);
            return;
        }
    }
}

/// A random block whose bytes come from `rng`, with the fp16 scale(s) drawn from a small set of
/// interesting values (zero, tiny, one, big) so that the scale arithmetic is exercised too.
void fill_random(int type, uint8_t* raw, std::mt19937& rng, int scale_choice) {
    static const uint16_t halves[] = {0x0000, 0x3c00, 0x3800, 0x7b00, 0x0400, 0xbc00};
    for (int i = 0; i < 84; ++i) raw[i] = (uint8_t) (rng() & 0xff);
    const uint16_t h = halves[scale_choice % 6];
    if (type == 10) {
        std::memcpy(raw + 80, &h, 2);
        std::memcpy(raw + 82, &h, 2);
    } else {
        std::memcpy(raw + 108, &h, 2);
    }
}

}   // namespace

int main() {
    // the layouts the port assumes
    CHECK(sizeof(block_q2_K) == 84, "block_q2_K is %zu bytes, the port assumes 84", sizeof(block_q2_K));
    CHECK(sizeof(block_q3_K) == 110, "block_q3_K is %zu bytes, the port assumes 110", sizeof(block_q3_K));

    std::mt19937 rng(20261220);

    // 1. random blocks, both types, with the scale drawn from a set of interesting halves
    for (int type = 10; type <= 11; ++type) {
        for (int i = 0; i < 400; ++i) {
            uint8_t raw[128] = {0};
            fill_random(type, raw, rng, i);
            check_block(type, raw, type == 10 ? "Q2_K random" : "Q3_K random");
        }
    }

    // 2. the extremes: every byte 0x00 and every byte 0xff
    for (int type = 10; type <= 11; ++type) {
        for (int fill = 0; fill < 2; ++fill) {
            uint8_t raw[128];
            std::memset(raw, fill ? 0xff : 0x00, sizeof(raw));
            check_block(type, raw, type == 10 ? "Q2_K extremes" : "Q3_K extremes");
        }
    }

    // 3. one hot bit at a time: the block's byte layout is fixed, so a bit that moves a value shows up
    for (int type = 10; type <= 11; ++type) {
        const int nbytes = type == 10 ? 84 : 110;
        for (int byte = 0; byte < nbytes; ++byte) {
            for (int bit = 0; bit < 8; bit += 3) {
                uint8_t raw[128] = {0};
                fill_random(type, raw, rng, byte);
                raw[byte] ^= (uint8_t) (1u << bit);
                check_block(type, raw, "one-hot");
            }
        }
    }

    if (g_fail) {
        std::printf("%d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("all OK\n");
    return 0;
}
