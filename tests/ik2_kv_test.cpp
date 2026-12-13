// ik2_kv_test.cpp - host-only tests for ik2_kv.cuh (the KV seam: the formats, their Spec, the seal helpers and
// the CacheView).
// Builds without nvcc:  g++ -std=c++20 -Wall -Wextra tests/ik2_kv_test.cpp -o /tmp/ik2_kv_test && run
#include "../src/ik2/ik2_kv.cuh"
#include <cstdio>

static int fails = 0;
#define CHECK(cond) do { if (!(cond)) { ++fails; std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } } while (0)

using namespace ik2::kv;

static void test_spec_bytes() {
    // upstream's spec(): the byte math per format (head_dim = 128, so h = 1)
    const Spec bf16 = spec(Format::bf16, 128);
    CHECK(bf16.block_tokens == 1 && bf16.k_block_bytes == 256 && bf16.v_block_bytes == 256);
    CHECK(!bf16.is_low_bit && !bf16.has_rotation);

    const Spec fp8 = spec(Format::fp8, 128);
    CHECK(fp8.block_tokens == 1 && fp8.k_block_bytes == 128 && fp8.v_block_bytes == 128);
    CHECK(!fp8.is_low_bit);

    const Spec int8 = spec(Format::int8, 128);
    CHECK(int8.block_tokens == 16);
    CHECK(int8.k_block_bytes == 16 * 128 + 32);
    CHECK(int8.v_block_bytes == 16 * 128 + 32);
    CHECK(int8.is_low_bit && int8.has_rotation);

    const Spec k8v4 = spec(Format::k8v4, 128);
    CHECK(k8v4.k_block_bytes == 16 * 128 + 32 && k8v4.v_block_bytes == 8 * 128);

    const Spec fp4 = spec(Format::fp4, 128);
    CHECK(fp4.k_block_bytes == 9 * 128 && fp4.v_block_bytes == 9 * 128);

    const Spec int4 = spec(Format::int4, 128);
    CHECK(int4.k_block_bytes == 8 * 128 + 32 && int4.v_block_bytes == 8 * 128 + 32);

    const Spec tq3 = spec(Format::tq3, 128);
    CHECK(tq3.k_block_bytes == 6 * 128 + 32 && tq3.v_block_bytes == 6 * 128 + 32);

    // the sealed formats: the aux block (the trellis codebook) is 144 bytes per group
    const Spec seal2 = spec(Format::seal2, 128);
    CHECK(seal2.block_tokens == 16);
    CHECK(seal2.k_block_bytes == 4 * 128 + 32 && seal2.v_block_bytes == 4 * 128 + 32);
    CHECK(seal2.aux_block_bytes == 144);
    const Spec seal4 = spec(Format::seal4, 128);
    CHECK(seal4.k_block_bytes == 8 * 128 + 32 && seal4.aux_block_bytes == 144);
    const Spec seal42 = spec(Format::seal42, 128);
    CHECK(seal42.v_block_bytes == 4 * 128 + 32 && seal42.aux_block_bytes == 144);
    const Spec seal3 = spec(Format::seal3, 128);
    CHECK(seal3.k_block_bytes == 6 * 128 + 32 && seal3.aux_block_bytes == 144);

    // a bigger head dim scales the bytes and the group count
    const Spec seal2_256 = spec(Format::seal2, 256);
    CHECK(seal2_256.k_block_bytes == 4 * 256 + 32 * 2);
    CHECK(seal2_256.aux_block_bytes == 144 * 2);
    // a head dim below 128 is one group
    const Spec seal2_64 = spec(Format::seal2, 64);
    CHECK(seal2_64.aux_block_bytes == 144);
}

static void test_flags_and_names() {
    CHECK(is_low_bit(Format::int8));
    CHECK(!is_low_bit(Format::bf16));
    CHECK(!is_low_bit(Format::fp8));
    CHECK(is_sealed(Format::seal2));
    CHECK(is_sealed(Format::seal4));
    CHECK(is_sealed(Format::seal42));
    CHECK(is_sealed(Format::seal3));
    CHECK(!is_sealed(Format::int8));
    CHECK(!is_sealed(Format::k8v4));

    CHECK(name_of(Format::seal2) == "seal2");
    CHECK(name_of(Format::k8v4) == "k8v4");
    CHECK(parse("seal42").value() == Format::seal42);
    CHECK(!parse("nope").has_value());
    // every format round-trips through its name
    for (int i = 0; i <= (int) Format::seal2; ++i) {
        const Format f = (Format) i;
        CHECK(parse(name_of(f)).value() == f);
    }
}

static void test_blocks_and_bytes() {
    CHECK(blocks(Format::bf16, 0) == 0);
    CHECK(blocks(Format::bf16, 10) == 10);
    CHECK(blocks(Format::int8, 10) == 1);      // 16 tokens per block
    CHECK(blocks(Format::int8, 16) == 1);
    CHECK(blocks(Format::int8, 17) == 2);
    CHECK(blocks(Format::int8, 32) == 2);

    Shape s;
    s.kv_heads = 8;
    s.head_dim = 128;
    s.full_visits = 4;

    // one full visit of 16 tokens in int8: 1 block * 8 heads * (2080 + 2080)
    CHECK(visit_bytes(Format::int8, 16, s) == 8 * (16 * 128 + 32) * 2);
    CHECK(total_bytes(Format::int8, 16, s) == 4 * visit_bytes(Format::int8, 16, s));

    // the sealed formats add the aux block
    CHECK(aux_bytes(Format::seal2, 16, s) == 8 * 144);
    CHECK(visit_bytes(Format::seal2, 16, s) == 8 * (4 * 128 + 32 + 4 * 128 + 32 + 144));

    // the fixed bytes (the sink + window) only exist for the sealed formats
    CHECK(fixed_bytes(Format::int8, s) == 0);
    const size_t sink = seal_sink_visit_bytes(s);
    const size_t win = seal_win_visit_bytes(s);
    CHECK(sink == 8 * 128 * 128 * 2);
    CHECK(win == 8 * 256 * 128 * 2);
    CHECK(fixed_bytes(Format::seal2, s) == 4 * 2 * (sink + win));
}

static void test_seal_boundary() {
    // upstream's seal_boundary(): below the sink + tail the sink covers everything
    CHECK(seal_boundary(0) == 0);
    CHECK(seal_boundary(64) == 64);
    CHECK(seal_boundary(128) == 128);
    CHECK(seal_boundary(200) == 128);          // under sink + eff_tail
    // from there on the boundary is the block-aligned tail: ceil(tokens / 16) * 16 - 240
    CHECK(seal_boundary(1000) == 1008 - 240);   // ceil(1000/16) = 63 blocks
    CHECK(seal_boundary(1008) == 1008 - 240);
    CHECK(seal_boundary(368) == 368 - 240);     // exactly sink + eff_tail: the boundary is still the sink
    // the boundary is always a multiple of the block size minus the tail
    const int b = seal_boundary(4096);
    CHECK(b == 4096 - 240);
    CHECK((4096 - b) % k_seal_block_tokens == 0);
}

static void test_cache_view() {
    CacheView v;
    CHECK(v.full_visits == 0 && v.capacity_tokens == 0);
    CHECK(v.format == Format::int8);
    CHECK(v.k[0] == nullptr && v.v[0] == nullptr && v.aux[0] == nullptr);
    CHECK(v.k_sink[0] == nullptr && v.v_win[0] == nullptr);
    int buf[4] = {0, 0, 0, 0};
    v.k[0] = buf;
    v.full_visits = 1;
    v.capacity_tokens = 16;
    v.format = Format::seal2;
    CHECK(v.k[0] == buf && v.full_visits == 1 && v.capacity_tokens == 16 && v.format == Format::seal2);
    CHECK(k_max_full_visits == 128);
}

int main() {
    test_spec_bytes();
    test_flags_and_names();
    test_blocks_and_bytes();
    test_seal_boundary();
    test_cache_view();
    if (fails) { std::fprintf(stderr, "%d FAILURES\n", fails); return 1; }
    std::printf("ik2_kv_test: all OK\n");
    return 0;
}
