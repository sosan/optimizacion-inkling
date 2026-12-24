// tests/ik2_qwen4_load_host_test.cpp - the load's plain-form reader (ik2_qwen4_load_host.hpp).
//
// Pins the case that broke the IQ3_XXS load: an F32 vector read by a consumer that wants BF16 bits.  F32 is not
// a block type, so the block table says "0 values per block" for it; a loader that routes it through the block
// path either fails loudly or, worse, loads ZEROS.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "ik2_qwen4_load_host.hpp"
#include "ik2_qwen4_proj_ref.cuh"

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

/// The bits of `f` as an f32, for a bit-exact comparison (no float tolerance).
uint32_t bits_of_f32(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

// F32 is read as it lies, bit for bit: the router biases and norms are F32 and must reach the device exactly.
void test_f32_is_copied_exactly() {
    const float src[4] = {0.0f, -1.5f, 0.0712345f, 3.4028235e38f};
    std::vector<float> out(4, -7.0f);
    check(ik2::qwen4::host_widen(ik2::qwen4::kTypeF32, (const uint8_t*) src, 4, out.data()),
          "F32 is a plain form and is read");
    for (int i = 0; i < 4; ++i) check(bits_of_f32(out[i]) == bits_of_f32(src[i]), "F32 is bit-exact");
}

// F16 is widened; the round trip through float_to_half comes back to the same value.
void test_f16_is_widened() {
    const float vals[3] = {1.0f, -2.5f, 0.5f};
    uint16_t h[3];
    for (int i = 0; i < 3; ++i) h[i] = ik2::qwen4::proj_ref::float_to_half(vals[i]);
    std::vector<float> out(3, 0.0f);
    check(ik2::qwen4::host_widen(ik2::qwen4::kTypeF16, (const uint8_t*) h, 3, out.data()),
          "F16 is a plain form and is read");
    for (int i = 0; i < 3; ++i) check(out[i] == vals[i], "F16 widens to its exact value");
}

// BF16 is the high 16 bits of an f32: reading it must give back the f32 the packer rounded it from.
void test_bf16_is_the_high_half() {
    const float vals[3] = {0.0f, -0.07177734375f, 2.0f};   // all representable in BF16
    uint16_t h[3];
    for (int i = 0; i < 3; ++i) h[i] = ik2::qwen4::proj_ref::float_to_bf16(vals[i]);
    std::vector<float> out(3, 0.0f);
    check(ik2::qwen4::host_widen(ik2::qwen4::kTypeBF16, (const uint8_t*) h, 3, out.data()),
          "BF16 is a plain form and is read");
    for (int i = 0; i < 3; ++i) check(out[i] == vals[i], "BF16 widens to its exact value");
}

// A block type is NOT a plain form: it must fall through to the dequantizer, not be read as bytes.
void test_block_types_fall_through() {
    const uint8_t block[34] = {};
    float out[32];
    check(!ik2::qwen4::host_widen(8, block, 32, out), "Q8_0 is not a plain form (the block path takes it)");
    check(!ik2::qwen4::host_widen(18, block, 256, out), "IQ3_XXS is not a plain form");
    check(!ik2::qwen4::host_widen(999, block, 32, out), "an unknown type is not a plain form");
}

// The whole point: an F32 tensor read for a BF16 consumer produces the BF16 bits of its value, not zeros.
void test_f32_to_bf16_bits_is_not_zero() {
    const float src[2] = {0.25f, -0.5f};
    std::vector<float> f(2);
    check(ik2::qwen4::host_widen(ik2::qwen4::kTypeF32, (const uint8_t*) src, 2, f.data()), "F32 read");
    uint16_t h[2];
    for (int i = 0; i < 2; ++i) h[i] = ik2::qwen4::proj_ref::float_to_bf16(f[(size_t) i]);
    check(h[0] != 0 && h[1] != 0, "a non-zero F32 weight does not become zero bits");
    // and the BF16 bits widen back to the value (BF16 keeps 8 mantissa bits; 0.25 and -0.5 are exact)
    std::vector<float> back(2);
    check(ik2::qwen4::host_widen(ik2::qwen4::kTypeBF16, (const uint8_t*) h, 2, back.data()), "BF16 read");
    check(back[0] == 0.25f && back[1] == -0.5f, "F32 -> BF16 bits -> float round-trips for exact values");
}

} // namespace

int main() {
    test_f32_is_copied_exactly();
    test_f16_is_widened();
    test_bf16_is_the_high_half();
    test_block_types_fall_through();
    test_f32_to_bf16_bits_is_not_zero();
    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("all OK\n");
    return 0;
}
