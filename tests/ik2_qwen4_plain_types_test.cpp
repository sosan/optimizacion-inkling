// tests/ik2_qwen4_plain_types_test.cpp - the three PLAIN float types (F32, F16, BF16) as
// `ik2::k::plain_value` reads them (src/ik2/ik2_iq_decode.hpp), and as `decode_value` routes them
// (src/ik2/ik2_kernels.cu).  Host-only C++, no GPU.
//
// WHY THIS EXISTS.  `decode_value` had only the block-format table and ended in `return 0.0f`.  The three
// plain floats are not block formats - `block_values` answers 0 for them - so a GGUF whose
// `token_embd.weight` is F16 decoded to an ALL-ZERO row.  Nothing gave it away: the load succeeded (the
// loader's own `tensor_bytes_of` does know F16), nothing faulted, no NaN appeared, and the engine emitted
// token 0 on every single step.  This test pins the conversion AND the wiring, so the type table cannot
// go back to being incomplete.

#include "../src/ik2/ik2_block_geom.hpp"
#include "../src/ik2/ik2_iq_decode.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

namespace {

int g_fail = 0;

#define CHECK(cond, ...)                                            \
    do {                                                            \
        if (!(cond)) {                                              \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);        \
            std::printf(__VA_ARGS__);                               \
            std::printf("\n");                                      \
            g_fail++;                                               \
        }                                                           \
    } while (0)

/// The little-endian bytes of a float, for the F32 fixtures.
void write_f32(uint8_t* b, float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    b[0] = (uint8_t) (u & 0xFF);
    b[1] = (uint8_t) ((u >> 8) & 0xFF);
    b[2] = (uint8_t) ((u >> 16) & 0xFF);
    b[3] = (uint8_t) (u >> 24);
}

// ---- the type table.
//
// The two tables must stay DISJOINT: a plain float is not a block format and vice versa.  That is what
// lets a caller say "a type I do not know" - and it is exactly the seam where the bug lived.
void test_ids() {
    CHECK(ik2::k::kF32 == 0 && ik2::k::kF16 == 1 && ik2::k::kBF16 == 30, "the plain ids are ggml's");
    CHECK(ik2::k::is_plain_type(ik2::k::kF32), "F32 is a plain type");
    CHECK(ik2::k::is_plain_type(ik2::k::kF16), "F16 is a plain type");
    CHECK(ik2::k::is_plain_type(ik2::k::kBF16), "BF16 is a plain type");
    CHECK(!ik2::k::is_plain_type(ik2::k::kQ8_0), "Q8_0 is not a plain type");
    CHECK(!ik2::k::is_plain_type(ik2::k::kIQ2_XXS), "IQ2_XXS is not a plain type");
    CHECK(!ik2::k::is_plain_type(99), "an unknown type is not plain");
    CHECK(!ik2::k::is_plain_type(-1), "a negative type is not plain");
    CHECK(ik2::k::block_values(ik2::k::kF32) == 0, "F32 is not a block format");
    CHECK(ik2::k::block_values(ik2::k::kF16) == 0, "F16 is not a block format");
    CHECK(ik2::k::block_values(ik2::k::kBF16) == 0, "BF16 is not a block format");
}

// ---- F32: four little-endian bytes, little-endian.
void test_f32() {
    uint8_t b[16];
    write_f32(b + 0, 1.0f);
    write_f32(b + 4, -0.5f);
    write_f32(b + 8, 3.25f);
    write_f32(b + 12, 0.0f);
    CHECK(ik2::k::plain_value(ik2::k::kF32, b, 0) == 1.0f, "F32 1.0f");
    CHECK(ik2::k::plain_value(ik2::k::kF32, b, 1) == -0.5f, "F32 -0.5f");
    CHECK(ik2::k::plain_value(ik2::k::kF32, b, 2) == 3.25f, "F32 3.25f");
    CHECK(ik2::k::plain_value(ik2::k::kF32, b, 3) == 0.0f, "F32 0.0f");
}

// ---- F16: sign 1, exponent 5 (bias 15), mantissa 10.  The oracle is the IEEE half itself.
void test_f16() {
    const uint16_t bits[] = {0x0000, 0x3C00, 0xBC00, 0x4000, 0x3800, 0x7BFF, 0x0001, 0x7C00, 0xFC00};
    const float want[] = {0.0f, 1.0f, -1.0f, 2.0f, 0.5f, 65504.0f,
                          /* the smallest subnormal, 2^-24 */ 5.9604644775390625e-08f,
                          /* infinity */ INFINITY, -INFINITY};
    const int n = (int) (sizeof(bits) / sizeof(bits[0]));
    for (int i = 0; i < n; ++i) {
        const uint8_t b[2] = {(uint8_t) (bits[i] & 0xFF), (uint8_t) (bits[i] >> 8)};
        const float got = ik2::k::plain_value(ik2::k::kF16, b, 0);
        if (std::isnan(want[i])) {
            CHECK(std::isnan(got), "F16 %04X: expected NaN, got %g", bits[i], got);
        } else {
            CHECK(got == want[i], "F16 %04X: expected %g, got %g", bits[i], want[i], got);
        }
    }
    // THE REGRESSION ITSELF: a non-zero half must NOT read as zero.  This is the assertion that would
    // have failed the day the embedding came out all zeros.
    const uint8_t nz[2] = {0x00, 0x3C};   // 1.0f's F16
    CHECK(ik2::k::plain_value(ik2::k::kF16, nz, 0) != 0.0f, "an F16 1.0 must not decode to 0.0f");
    CHECK(ik2::k::plain_value(ik2::k::kF16, nz, 0) == 1.0f, "F16 1.0 decodes to 1.0f");
}

// ---- BF16: the high 16 bits of an f32, so the two little-endian bytes ARE the top half.
void test_bf16() {
    const float vals[] = {0.0f, 1.0f, -2.5f, 65536.0f, -0.0f};
    uint8_t b[2 * (int) (sizeof(vals) / sizeof(vals[0]))];
    for (int i = 0; i < (int) (sizeof(vals) / sizeof(vals[0])); ++i) {
        uint32_t u;
        std::memcpy(&u, &vals[i], 4);
        // The GGUF stores the top half little-endian; the low 16 bits are dropped (they are the precision
        // BF16 does not have).  Only values whose low bits are zero survive exactly.
        CHECK((u & 0xFFFFu) == 0, "the fixture %g needs more than BF16's 7 mantissa bits", vals[i]);
        b[2 * i] = (uint8_t) ((u >> 16) & 0xFF);
        b[2 * i + 1] = (uint8_t) (u >> 24);
        const float got = ik2::k::plain_value(ik2::k::kBF16, b, i);
        CHECK(got == vals[i], "BF16 from bits %04X: expected %g, got %g", u >> 16, vals[i], got);
    }
    // 1.0f is 0x3F800000, so its BF16 half is 0x3F80 and its two little-endian bytes are 0x80, 0x3F.
    // (Not 0x00,0x3C: that half is 1.0's F16, and as the TOP half of an f32 it is 2^-7.)
    const uint8_t nz[2] = {0x80, 0x3F};
    CHECK(ik2::k::plain_value(ik2::k::kBF16, nz, 0) != 0.0f, "a BF16 1.0 must not decode to 0.0f");
    CHECK(ik2::k::plain_value(ik2::k::kBF16, nz, 0) == 1.0f, "BF16 1.0 decodes to 1.0f");
}

// ---- The wiring: `decode_value` must route the plain types to `plain_value` instead of falling through
// to `return 0.0f`.  `decode_value` lives in the CUDA translation unit, so a host test cannot call it -
// it reads the source instead.  A check on source is the only way a GPU-less CI can see this.
void test_decode_value_routes_plain() {
    std::ifstream in("src/ik2/ik2_kernels.cu");
    CHECK(in.good(), "cannot open src/ik2/ik2_kernels.cu (run the tests from the repository root)");
    if (!in.good()) return;
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string src = ss.str();

    const std::string sig = "decode_value(int type, const uint8_t* blocks, size_t v)";
    const std::size_t at = src.find(sig);
    CHECK(at != std::string::npos, "ik2_kernels.cu has no `decode_value(int type, const uint8_t* blocks, size_t v)`");
    if (at == std::string::npos) return;

    // The body's own type table starts at the first block branch.  Anything that routes the plain types
    // has to be between the signature and there.
    const std::size_t table = src.find("if (type == kNVFP4)", at);
    CHECK(table != std::string::npos, "decode_value no longer starts with a kNVFP4 branch");
    if (table == std::string::npos) return;
    const std::string head = src.substr(at, table - at);
    CHECK(head.find("plain_value") != std::string::npos,
          "decode_value does not route the plain float types through plain_value - an F16 tensor would "
          "read as 0.0f");
}

}  // namespace

int main() {
    test_ids();
    test_f32();
    test_f16();
    test_bf16();
    test_decode_value_routes_plain();
    if (g_fail) {
        std::printf("%d checks failed\n", g_fail);
        return 1;
    }
    std::printf("ik2_qwen4_plain_types_test: ok\n");
    return 0;
}