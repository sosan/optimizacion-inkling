// ik2_weights_test.cpp - host-only tests for ik2_weights.cuh (the weights seam: the Storage taxonomy, the exact
// storage_bytes math, the engine's ggml type table and the names).
// Builds without nvcc:  g++ -std=c++20 -Wall -Wextra tests/ik2_weights_test.cpp -o /tmp/ik2_weights_test && run
#include "../src/ik2/ik2_weights.cuh"
#include <cstdio>

static int fails = 0;
#define CHECK(cond) do { if (!(cond)) { ++fails; std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } } while (0)

using namespace ik2::weights;

static void test_block_geometry_matches_upstream() {
    // upstream's include/seppia/weights.h table (verbatim)
    CHECK(block_geom(Storage::f32).qk == 1 && block_geom(Storage::f32).bytes == 4);
    CHECK(block_geom(Storage::f16).qk == 1 && block_geom(Storage::f16).bytes == 2);
    CHECK(block_geom(Storage::bf16).qk == 1 && block_geom(Storage::bf16).bytes == 2);
    CHECK(block_geom(Storage::fp8_e4m3).qk == 1 && block_geom(Storage::fp8_e4m3).bytes == 1);
    CHECK(block_geom(Storage::i16).qk == 1 && block_geom(Storage::i16).bytes == 2);
    CHECK(block_geom(Storage::i32).qk == 1 && block_geom(Storage::i32).bytes == 4);
    CHECK(block_geom(Storage::i64).qk == 1 && block_geom(Storage::i64).bytes == 8);
    CHECK(block_geom(Storage::q4_0).qk == 32 && block_geom(Storage::q4_0).bytes == 18);
    CHECK(block_geom(Storage::q5_0).qk == 32 && block_geom(Storage::q5_0).bytes == 22);
    CHECK(block_geom(Storage::q8_0).qk == 32 && block_geom(Storage::q8_0).bytes == 34);
    CHECK(block_geom(Storage::q4_k).qk == 256 && block_geom(Storage::q4_k).bytes == 144);
    CHECK(block_geom(Storage::q5_k).qk == 256 && block_geom(Storage::q5_k).bytes == 176);
    CHECK(block_geom(Storage::q6_k).qk == 256 && block_geom(Storage::q6_k).bytes == 210);
    CHECK(block_geom(Storage::iq4_nl).qk == 32 && block_geom(Storage::iq4_nl).bytes == 18);
    CHECK(block_geom(Storage::iq4_xs).qk == 256 && block_geom(Storage::iq4_xs).bytes == 136);
    CHECK(block_geom(Storage::mxfp4).qk == 32 && block_geom(Storage::mxfp4).bytes == 17);
    CHECK(block_geom(Storage::nvfp4_ggml).qk == 64 && block_geom(Storage::nvfp4_ggml).bytes == 36);
    // the IQ formats timoncool/seppia adds
    CHECK(block_geom(Storage::iq1_s).qk == 256 && block_geom(Storage::iq1_s).bytes == 50);
    CHECK(block_geom(Storage::iq1_m).qk == 256 && block_geom(Storage::iq1_m).bytes == 56);
    CHECK(block_geom(Storage::iq2_xxs).qk == 256 && block_geom(Storage::iq2_xxs).bytes == 66);
    CHECK(block_geom(Storage::iq2_xs).qk == 256 && block_geom(Storage::iq2_xs).bytes == 74);
    CHECK(block_geom(Storage::iq2_s).qk == 256 && block_geom(Storage::iq2_s).bytes == 82);
    CHECK(block_geom(Storage::iq3_xxs).qk == 256 && block_geom(Storage::iq3_xxs).bytes == 98);
    CHECK(block_geom(Storage::iq3_s).qk == 256 && block_geom(Storage::iq3_s).bytes == 110);
}

static void test_storage_bytes_exact() {
    // upstream's semantics: a row_elems that is not a multiple of the block's -> nullopt (no rounding up)
    CHECK(!storage_bytes(Storage::q8_0, 33).has_value());
    CHECK(storage_bytes(Storage::q8_0, 32).value() == 34);
    CHECK(storage_bytes(Storage::q8_0, 64).value() == 68);
    CHECK(storage_bytes(Storage::q8_0, 64, 3).value() == 204);
    CHECK(!storage_bytes(Storage::q4_k, 100).has_value());
    CHECK(storage_bytes(Storage::q4_k, 256).value() == 144);
    CHECK(storage_bytes(Storage::q4_k, 512).value() == 288);
    CHECK(storage_bytes(Storage::mxfp4, 32).value() == 17);
    CHECK(storage_bytes(Storage::nvfp4_ggml, 64).value() == 36);
    // the fork's IQ formats
    CHECK(storage_bytes(Storage::iq2_xxs, 256).value() == 66);
    CHECK(storage_bytes(Storage::iq3_s, 256).value() == 110);
    // rows == 0 -> 0 bytes
    CHECK(storage_bytes(Storage::q8_0, 32, 0).value() == 0);
    // a not-a-block format still works (it is a per-value format)
    CHECK(storage_bytes(Storage::f32, 10).value() == 40);
    CHECK(storage_bytes(Storage::bf16, 10).value() == 20);
    // an overflowing size -> nullopt
    const size_t huge = size_t{1} << 60;
    CHECK(!storage_bytes(Storage::f32, huge, huge).has_value());
}

static void test_engine_type_table() {
    // the engine's own table (src/ik2/ik2_kernels.cu: block_values / block_bytes)
    CHECK(engine_block_geom(kNVFP4).qk == 64 && engine_block_geom(kNVFP4).bytes == 36);
    CHECK(engine_block_geom(kQ8_0).qk == 32 && engine_block_geom(kQ8_0).bytes == 34);
    CHECK(engine_block_geom(kMXFP4).qk == 32 && engine_block_geom(kMXFP4).bytes == 17);
    CHECK(engine_block_geom(kQ2_0).qk == 64 && engine_block_geom(kQ2_0).bytes == 18);
    CHECK(engine_block_geom(kQ4_K).qk == 256 && engine_block_geom(kQ4_K).bytes == 144);
    CHECK(engine_block_geom(kQ5_K).qk == 256 && engine_block_geom(kQ5_K).bytes == 176);
    CHECK(engine_block_geom(kQ6_K).qk == 256 && engine_block_geom(kQ6_K).bytes == 210);
    CHECK(engine_block_geom(kIQ2_XXS).qk == 256 && engine_block_geom(kIQ2_XXS).bytes == 66);
    CHECK(engine_block_geom(kIQ2_XS).qk == 256 && engine_block_geom(kIQ2_XS).bytes == 74);
    CHECK(engine_block_geom(kIQ3_XXS).qk == 256 && engine_block_geom(kIQ3_XXS).bytes == 98);
    CHECK(engine_block_geom(kIQ1_S).qk == 256 && engine_block_geom(kIQ1_S).bytes == 50);
    CHECK(engine_block_geom(kIQ2_S).qk == 256 && engine_block_geom(kIQ2_S).bytes == 82);
    CHECK(engine_block_geom(kIQ4_XS).qk == 256 && engine_block_geom(kIQ4_XS).bytes == 136);
    CHECK(engine_block_geom(999).qk == 0 && engine_block_geom(999).bytes == 0);

    // the engine's ids meet the seam's taxonomy
    CHECK(storage_of_engine_type(kQ8_0).value() == Storage::q8_0);
    CHECK(storage_of_engine_type(kNVFP4).value() == Storage::nvfp4_ggml);
    CHECK(storage_of_engine_type(kIQ3_XXS).value() == Storage::iq3_xxs);
    CHECK(!storage_of_engine_type(999).has_value());
    // the two tables agree on the formats they share
    CHECK(engine_block_geom(kQ4_K).bytes == block_geom(Storage::q4_k).bytes);
    CHECK(engine_block_geom(kQ4_K).qk == block_geom(Storage::q4_k).qk);
    CHECK(engine_block_geom(kIQ3_XXS).bytes == block_geom(Storage::iq3_xxs).bytes);
}

static void test_names() {
    CHECK(name_of(Storage::q8_0) == "q8_0");
    CHECK(name_of(Storage::nvfp4_ggml) == "nvfp4_ggml");
    CHECK(name_of(Storage::iq3_xxs) == "iq3_xxs");
    CHECK(name_of(DenseFormat::int8) == "int8");
    CHECK(name_of(ExpertFormat::nvfp4) == "nvfp4");
    CHECK(name_of(Exl3DenseMode::q8_0) == "q8_0");
    CHECK(parse_storage("iq2_xxs").value() == Storage::iq2_xxs);
    CHECK(!parse_storage("nope").has_value());
    CHECK(parse_dense("exl3").value() == DenseFormat::exl3);
    CHECK(parse_expert("mxfp8").value() == ExpertFormat::mxfp8);
    // every storage type has a name and back
    for (int i = 0; i <= (int) Storage::iq3_s; ++i) {
        const Storage s = (Storage) i;
        CHECK(parse_storage(name_of(s)).value() == s);
    }
}

static void test_dense_pod() {
    Dense d;
    CHECK(d.rows == 0 && d.cols == 0);
    CHECK(d.format == DenseFormat::bf16);
    CHECK(d.layout == 0);
    d.rows = 4; d.cols = 8; d.group_elems = 32; d.format = DenseFormat::q8_0;
    CHECK(d.rows == 4 && d.cols == 8 && d.group_elems == 32 && d.format == DenseFormat::q8_0);
}

int main() {
    test_block_geometry_matches_upstream();
    test_storage_bytes_exact();
    test_engine_type_table();
    test_names();
    test_dense_pod();
    if (fails) { std::fprintf(stderr, "%d FAILURES\n", fails); return 1; }
    std::printf("ik2_weights_test: all OK\n");
    return 0;
}
