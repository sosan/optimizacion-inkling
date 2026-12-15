// tests/ik2_df2_pack_test.cpp - the DF2P pack reader, checked on the host.
//
// The test builds a synthetic pack (the same geometry the published dflash2-q4_0-sel4.pack carries),
// writes it and reads it back, and checks that the reader accepts it and rejects the malformed ones.
#include "ik2_df2_pack.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// The check the other ik2 tests use: a message, and the file's own counter.
static int g_fail = 0;
#define CHECK(ok, ...)                                                                     \
    do {                                                                                   \
        if (!(ok)) {                                                                       \
            std::printf("FAIL: ");                                                        \
            std::printf(__VA_ARGS__);                                                     \
            std::printf("\n");                                                            \
            ++g_fail;                                                                     \
        }                                                                                  \
    } while (0)

namespace {

using ik2::df2::Pack;

constexpr int kN = 2048, kL = 5, kNH = 16, kNKV = 2, kHD = 128, kI = 4096, kGroup = 16, kRank = 256;
constexpr int64_t kVocab = 4096;
constexpr int kStride = 4 * (kN / kGroup);   // 512

// A synthetic pack: the geometry the published pack carries (2048-wide, 5 layers, 16/2 heads, window 2048).
struct Built {
    std::vector<uint8_t> bytes;
};

Built build_pack(bool break_magic = false, bool break_version = false, bool break_geometry = false,
                 bool break_tensor_size = false, bool truncate = false) {
    std::string index;
    index += "cfg hidden 2048\n";
    index += "cfg layers 5\n";
    index += "cfg heads 16\n";
    index += "cfg kv_heads 2\n";
    index += "cfg head_dim 128\n";
    index += "cfg inter 4096\n";
    index += "cfg window 2048\n";
    index += "cfg rope_theta 1000000\n";
    index += "cfg eps 0.000001\n";
    index += "cfg conv_kernel 2\n";
    index += "cfg block 8\n";
    index += "cfg top_k 16\n";
    index += "cfg conv_group 16\n";
    index += "cfg rank 256\n";
    index += "cfg mask_token 1000\n";
    index += "cfg vocab " + std::to_string(kVocab) + "\n";
    index += "cfg taps 19,23,27,31,35\n";

    std::vector<uint8_t> data;
    data.reserve(256u << 20);   // the whole plane at once: a resize per tensor would be quadratic
    auto add = [&](const char* name, const char* dtype, int rows, int cols) {
        char line[256];
        std::snprintf(line, sizeof line, "t %s %s %d %d %llu %llu\n", name, dtype, rows, cols,
                      (unsigned long long) data.size(), (unsigned long long) Pack::storage_bytes(dtype, rows, cols));
        index += line;
        const uint64_t bytes = Pack::storage_bytes(dtype, rows, cols);
        if (break_tensor_size && std::strcmp(name, "norm.weight") == 0) {
            std::snprintf(line, sizeof line, "t %s %s %d %d %llu %llu\n", name, dtype, rows, cols,
                          (unsigned long long) data.size(), (unsigned long long) (bytes + 16));
            index.erase(index.size() - std::strlen(line), std::strlen(line));
            index += line;
        }
        data.resize(data.size() + (size_t) bytes, 0x5a);
    };

    add("fc.weight", "q8_0", kN, 5 * kN);
    add("hidden_norm.weight", "f32", kN, 1);
    add("norm.weight", "f32", kN, 1);
    for (int l = 0; l < kL; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        add((p + "attention_conv.kernel_projection.weight").c_str(), "q8_0", kStride, kN);
        add((p + "attention_conv.base_kernel").c_str(), "f32", 4 * kN, 1);
        add((p + "mlp_conv.kernel_projection.weight").c_str(), "q8_0", kStride, kN);
        add((p + "mlp_conv.base_kernel").c_str(), "f32", 4 * kN, 1);
        add((p + "input_layernorm.weight").c_str(), "f32", kN, 1);
        add((p + "post_attention_layernorm.weight").c_str(), "f32", kN, 1);
        add((p + "self_attn.q_norm.weight").c_str(), "f32", kHD, 1);
        add((p + "self_attn.k_norm.weight").c_str(), "f32", kHD, 1);
        add((p + "self_attn.q_proj.weight").c_str(), "q8_0", kNH * kHD, kN);
        add((p + "self_attn.k_proj.weight").c_str(), "q8_0", kNKV * kHD, kN);
        add((p + "self_attn.v_proj.weight").c_str(), "q8_0", kNKV * kHD, kN);
        add((p + "self_attn.o_proj.weight").c_str(), "q8_0", kN, kNH * kHD);
        add((p + "mlp.gate_proj.weight").c_str(), "q8_0", kI, kN);
        add((p + "mlp.up_proj.weight").c_str(), "q8_0", kI, kN);
        add((p + "mlp.down_proj.weight").c_str(), "q8_0", kN, kI);
    }
    add("candidate_selector.hidden_projection.weight", "q8_0", kRank, kN);
    add("candidate_selector.predecessor_codebook", "bf16", (int) kVocab, kRank);
    add("candidate_selector.successor_codebook", "bf16", (int) kVocab, kRank);

    if (break_geometry) index = index.substr(0, index.find("cfg taps")) + "cfg taps 19,19\n";

    Built b;
    uint32_t hdr[3];
    std::memcpy(hdr, "DF2P", 4);
    hdr[1] = break_version ? 2 : 1;
    hdr[2] = (uint32_t) index.size();
    b.bytes.resize(12 + index.size() + data.size());
    std::memcpy(b.bytes.data(), hdr, 12);
    std::memcpy(b.bytes.data() + 12, index.data(), index.size());
    std::memcpy(b.bytes.data() + 12 + index.size(), data.data(), data.size());
    if (break_magic) b.bytes[0] = 'X';
    if (truncate) b.bytes.resize(b.bytes.size() / 2);
    return b;
}

}  // namespace

int main() {
    // ---- a well-formed pack
    {
        const Built b = build_pack();
        Pack pack;
        std::string err;
        CHECK(ik2::df2::parse(b.bytes.data(), b.bytes.size(), pack, err), "a sound pack parses: %s", err.c_str());
        CHECK(pack.geo.hidden == kN, "the hidden width is read");
        CHECK(pack.geo.layers == kL, "the layer count is read");
        CHECK(pack.geo.heads == kNH && pack.geo.kv_heads == kNKV, "the head counts are read");
        CHECK(pack.geo.head_dim == kHD, "the head width is read");
        CHECK(pack.geo.inter == kI, "the MLP's inner width is read");
        CHECK(pack.geo.window == 2048, "the window is read");
        CHECK(pack.geo.conv_group == kGroup, "the conv's group count is read");
        CHECK(pack.geo.rank == kRank, "the selector's rank is read");
        CHECK(pack.geo.top_k == 16, "the selector's top-k is read");
        CHECK(pack.geo.mask_token == 1000, "the mask token is read");
        CHECK(pack.geo.vocab == kVocab, "the vocabulary is read");
        CHECK(pack.geo.eps == 1e-6f, "the epsilon is read");
        CHECK(pack.geo.rope_theta == 1e6f, "the rope theta is read");
        CHECK(pack.geo.taps.size() == 5 && pack.geo.taps[0] == 19 && pack.geo.taps[4] == 35, "the taps are read");
        CHECK(pack.geo.conv_stride() == kStride, "the conv's stride is derived");
        CHECK(pack.find("fc.weight") != nullptr, "the fc matrix is in the index");
        CHECK(pack.find("layers.0.self_attn.q_proj.weight") != nullptr, "the layer matrices are in the index");
        CHECK(pack.find("candidate_selector.predecessor_codebook") != nullptr, "the codebooks are in the index");
        CHECK(pack.find("nope") == nullptr, "a missing tensor is not found");
        CHECK(!pack.tensors.empty() && pack.data_bytes() == pack.tensors.back().off + pack.tensors.back().bytes,
              "the data plane's size is the last tensor's end");
    }

    // ---- the malformed ones
    {
        Pack pack;
        std::string err;
        const Built bad_magic = build_pack(true);
        CHECK(!ik2::df2::parse(bad_magic.bytes.data(), bad_magic.bytes.size(), pack, err), "a wrong magic is rejected");
        CHECK(!err.empty(), "the rejection says why");

        const Built bad_version = build_pack(false, true);
        CHECK(!ik2::df2::parse(bad_version.bytes.data(), bad_version.bytes.size(), pack, err), "a wrong version is rejected");

        const Built bad_geometry = build_pack(false, false, true);
        CHECK(!ik2::df2::parse(bad_geometry.bytes.data(), bad_geometry.bytes.size(), pack, err), "repeated tap layers are rejected");

        const Built bad_size = build_pack(false, false, false, true);
        CHECK(!ik2::df2::parse(bad_size.bytes.data(), bad_size.bytes.size(), pack, err), "a wrong storage size is rejected");

        const Built cut = build_pack(false, false, false, false, true);
        CHECK(!ik2::df2::parse(cut.bytes.data(), cut.bytes.size(), pack, err), "a cut pack is rejected");

        const uint8_t tiny[4] = {0, 0, 0, 0};
        CHECK(!ik2::df2::parse(tiny, sizeof tiny, pack, err), "a stub is rejected");
    }

    // ---- the file reader
    {
        const Built b = build_pack();
        const std::string path = "/tmp/ik2_df2_pack_test.pack";
        std::FILE* f = std::fopen(path.c_str(), "wb");
        CHECK(f != nullptr, "the test pack is writable");
        std::fwrite(b.bytes.data(), 1, b.bytes.size(), f);
        std::fclose(f);
        Pack pack;
        std::string err;
        CHECK(ik2::df2::read_pack(path, pack, err), "the pack loads from a file: %s", err.c_str());
        CHECK(pack.path == path, "the loaded pack remembers its path");
        std::remove(path.c_str());
        CHECK(!ik2::df2::read_pack("/tmp/ik2_df2_pack_test_missing.pack", pack, err), "a missing file is rejected");
    }

    if (g_fail) {
        std::printf("ik2_df2_pack_test: %d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("ik2_df2_pack_test: all OK\n");
    return 0;
}
