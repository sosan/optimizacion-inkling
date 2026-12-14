// tests/ik2_iq_types_test.cpp - the IQ1_S / IQ3_S / IQ1_M decodes (src/ik2/ik2_iq_decode.hpp) against
// ggml's own dequantizers, on the host, with no GPU.
//
// The oracle is ggml's: the codebooks and block layouts of third_party/ggml/ggml-common.h, and the
// reference dequantizers transcribed below from ggml/src/ggml-quants.c (MIT License,
// Copyright (c) 2023-2024 The ggml authors).  The port's decodes must agree with them VALUE FOR VALUE,
// bit for bit: they read the same blocks and do the same arithmetic.
//
// Build (host only, no CUDA):
//   g++ -std=c++20 -Wall -Wextra -I third_party/ggml -I src/ik2 tests/ik2_iq_types_test.cpp -o /tmp/t_iq
//   /tmp/t_iq
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

#include "../src/ik2/ik2_iq_decode.hpp"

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

void ref_iq1_s(const block_iq1_s* x, float* y) {
    const float d = ik2::k::half_bits_to_float(x->d);
    const uint8_t* qs = x->qs;
    const uint16_t* qh = x->qh;
    for (int ib = 0; ib < QK_K / 32; ++ib) {
        const float dl = d * (2 * ((qh[ib] >> 12) & 7) + 1);
        const float delta = qh[ib] & 0x8000 ? -IQ1S_DELTA : IQ1S_DELTA;
        for (int l = 0; l < 4; ++l) {
            const int8_t* grid = (const int8_t*) (iq1s_grid + (qs[l] | (((qh[ib] >> 3 * l) & 7) << 8)));
            for (int j = 0; j < 8; ++j) y[j] = dl * (grid[j] + delta);
            y += 8;
        }
        qs += 4;
    }
}

void ref_iq3_s(const block_iq3_s* x, float* y) {
    const float d = ik2::k::half_bits_to_float(x->d);
    const uint8_t* qs = x->qs;
    const uint8_t* qh = x->qh;
    const uint8_t* signs = x->signs;
    for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
        const float db1 = d * (1 + 2 * (x->scales[ib32 / 2] & 0xf));
        const float db2 = d * (1 + 2 * (x->scales[ib32 / 2] >> 4));
        for (int l = 0; l < 4; ++l) {
            const uint8_t* grid1 = (const uint8_t*) (iq3s_grid + (qs[2 * l + 0] | ((qh[0] << (8 - 2 * l)) & 256)));
            const uint8_t* grid2 = (const uint8_t*) (iq3s_grid + (qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256)));
            for (int j = 0; j < 4; ++j) {
                y[j + 0] = db1 * grid1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                y[j + 4] = db1 * grid2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            }
            y += 8;
        }
        qs += 8;
        signs += 4;
        for (int l = 0; l < 4; ++l) {
            const uint8_t* grid1 = (const uint8_t*) (iq3s_grid + (qs[2 * l + 0] | ((qh[1] << (8 - 2 * l)) & 256)));
            const uint8_t* grid2 = (const uint8_t*) (iq3s_grid + (qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256)));
            for (int j = 0; j < 4; ++j) {
                y[j + 0] = db2 * grid1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                y[j + 4] = db2 * grid2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            }
            y += 8;
        }
        qh += 2;
        qs += 8;
        signs += 4;
    }
}

void ref_iq1_m(const block_iq1_m* x, float* y) {
    float delta[4];
    uint16_t idx[4];
    iq1m_scale_t scale;
    const uint16_t* sc = (const uint16_t*) x->scales;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const float d = ik2::k::half_bits_to_float(scale.u16);
    const uint8_t* qs = x->qs;
    const uint8_t* qh = x->qh;
    for (int ib = 0; ib < QK_K / 32; ++ib) {
        const float dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
        const float dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
        idx[0] = qs[0] | ((qh[0] << 8) & 0x700);
        idx[1] = qs[1] | ((qh[0] << 4) & 0x700);
        idx[2] = qs[2] | ((qh[1] << 8) & 0x700);
        idx[3] = qs[3] | ((qh[1] << 4) & 0x700);
        delta[0] = qh[0] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA;
        delta[1] = qh[0] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA;
        delta[2] = qh[1] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA;
        delta[3] = qh[1] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA;
        for (int l = 0; l < 2; ++l) {
            const int8_t* grid = (const int8_t*) (iq1s_grid + idx[l]);
            for (int j = 0; j < 8; ++j) y[j] = dl1 * (grid[j] + delta[l]);
            y += 8;
        }
        for (int l = 2; l < 4; ++l) {
            const int8_t* grid = (const int8_t*) (iq1s_grid + idx[l]);
            for (int j = 0; j < 8; ++j) y[j] = dl2 * (grid[j] + delta[l]);
            y += 8;
        }
        qs += 4;
        qh += 2;
    }
}

// ---- the harness.

// a random NORMAL half (no subnormal, no inf, no nan): the products then compare bit for bit
uint16_t random_half(std::mt19937& rng) {
    const uint32_t r = rng();
    const uint16_t sign = (uint16_t) ((r & 1u) << 15);
    const uint16_t expo = (uint16_t) (1u + ((r >> 1) % 30u));   // 1..30: normal, finite
    const uint16_t mant = (uint16_t) ((r >> 8) & 0x3ffu);
    return (uint16_t) (sign | (expo << 10) | mant);
}

void fill_iq1_s(uint8_t* raw, std::mt19937& rng) {
    for (size_t i = 0; i < sizeof(block_iq1_s); ++i) raw[i] = (uint8_t) (rng() & 0xff);
    const uint16_t h = random_half(rng);
    std::memcpy(raw, &h, 2);
}

void fill_iq3_s(uint8_t* raw, std::mt19937& rng) {
    for (size_t i = 0; i < sizeof(block_iq3_s); ++i) raw[i] = (uint8_t) (rng() & 0xff);
    const uint16_t h = random_half(rng);
    std::memcpy(raw, &h, 2);
}

void fill_iq1_m(uint8_t* raw, std::mt19937& rng) {
    for (size_t i = 0; i < sizeof(block_iq1_m); ++i) raw[i] = (uint8_t) (rng() & 0xff);
    // the fp16 scale lives in four bits of four bytes: write a normal half into them
    const uint16_t h = random_half(rng);
    raw[49] = (uint8_t) ((raw[49] & 0x0f) | ((h & 0x0f) << 4));
    raw[51] = (uint8_t) ((raw[51] & 0x0f) | ((h & 0xf0)));
    raw[53] = (uint8_t) ((raw[53] & 0x0f) | ((h >> 8) & 0xf0));
    raw[55] = (uint8_t) ((raw[55] & 0x0f) | ((h >> 12) & 0xf0));
}

}   // namespace

int main() {
    // the port's block sizes, against ggml's structs
    CHECK(sizeof(block_iq1_s) == 50, "block_iq1_s is %zu B", sizeof(block_iq1_s));
    CHECK(sizeof(block_iq3_s) == 110, "block_iq3_s is %zu B", sizeof(block_iq3_s));
    CHECK(sizeof(block_iq1_m) == 56, "block_iq1_m is %zu B", sizeof(block_iq1_m));

    std::mt19937 rng(20261214);
    const int n_blocks = 64;

    {
        std::vector<uint8_t> raw(sizeof(block_iq1_s));
        std::vector<float> want(256), got(256);
        int mismatches = 0;
        for (int b = 0; b < n_blocks; ++b) {
            fill_iq1_s(raw.data(), rng);
            ref_iq1_s((const block_iq1_s*) raw.data(), want.data());
            for (int i = 0; i < 256; ++i) got[i] = ik2::k::iq1s_decode(raw.data(), i);
            for (int i = 0; i < 256; ++i) {
                if (std::memcmp(&want[i], &got[i], sizeof(float)) != 0) {
                    if (mismatches == 0) {
                        std::printf("iq1_s block %d value %d: ggml %.9g, port %.9g\n", b, i, want[i], got[i]);
                    }
                    ++mismatches;
                }
            }
        }
        CHECK(mismatches == 0, "iq1_s: %d values differ", mismatches);
    }
    {
        std::vector<uint8_t> raw(sizeof(block_iq3_s));
        std::vector<float> want(256), got(256);
        int mismatches = 0;
        for (int b = 0; b < n_blocks; ++b) {
            fill_iq3_s(raw.data(), rng);
            ref_iq3_s((const block_iq3_s*) raw.data(), want.data());
            for (int i = 0; i < 256; ++i) got[i] = ik2::k::iq3s_decode(raw.data(), i);
            for (int i = 0; i < 256; ++i) {
                if (std::memcmp(&want[i], &got[i], sizeof(float)) != 0) {
                    if (mismatches == 0) {
                        std::printf("iq3_s block %d value %d: ggml %.9g, port %.9g\n", b, i, want[i], got[i]);
                    }
                    ++mismatches;
                }
            }
        }
        CHECK(mismatches == 0, "iq3_s: %d values differ", mismatches);
    }
    {
        std::vector<uint8_t> raw(sizeof(block_iq1_m));
        std::vector<float> want(256), got(256);
        int mismatches = 0;
        for (int b = 0; b < n_blocks; ++b) {
            fill_iq1_m(raw.data(), rng);
            ref_iq1_m((const block_iq1_m*) raw.data(), want.data());
            for (int i = 0; i < 256; ++i) got[i] = ik2::k::iq1m_decode(raw.data(), i);
            for (int i = 0; i < 256; ++i) {
                if (std::memcmp(&want[i], &got[i], sizeof(float)) != 0) {
                    if (mismatches == 0) {
                        std::printf("iq1_m block %d value %d: ggml %.9g, port %.9g\n", b, i, want[i], got[i]);
                    }
                    ++mismatches;
                }
            }
        }
        CHECK(mismatches == 0, "iq1_m: %d values differ", mismatches);
    }

    if (g_fail) {
        std::printf("%d checks failed\n", g_fail);
        return 1;
    }
    std::printf("ik2_iq_types_test: all OK\n");
    return 0;
}
