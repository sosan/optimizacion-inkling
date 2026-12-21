// tests/ik2_qwen4_guard_test.cpp - the architecture guard picks its profile by MEASURING the file.
//
// The bug this pins: the profile was chosen from a substring of `general.name`, and GSQ-RCO ships that
// name as "Qwen4 35B A3B GSQ-RCO" - spaces where the model card hyphenates. It fell through to the
// 48-block default and refused a file this engine does serve, with "block_count = 41, expected 48".
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../include/strata/artifact/gguf_reader.hpp"

static int g_fails = 0;

#define CHECK(cond)                                                                     \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                  \
            ++g_fails;                                                                  \
        }                                                                               \
    } while (0)

// Writes a metadata-only GGUF v3 and returns the path: the guard reads metadata and never a tensor.
static std::string write_model(const std::string& path, uint64_t block_count, uint64_t hidden,
                               uint64_t experts, uint64_t experts_used, uint64_t heads,
                               uint64_t nextn, const std::string& name) {
    std::vector<uint8_t> out;
    auto u = [&out](uint64_t v, int bytes) {
        for (int i = 0; i < bytes; ++i) out.push_back((uint8_t)(v >> (8 * i)));
    };
    auto kv = [&out, &u](const std::string& k, uint64_t v) {
        u(k.size(), 8);
        for (char c : k) out.push_back((uint8_t) c);
        u(4, 4);                                  // value type 4 = uint32
        u(v, 4);
    };
    auto kv_str = [&out, &u](const std::string& k, const std::string& v) {
        u(k.size(), 8);
        for (char c : k) out.push_back((uint8_t) c);
        u(8, 4);                                  // value type 8 = string
        u(v.size(), 8);
        for (char c : v) out.push_back((uint8_t) c);
    };
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    u(3, 4);                                      // version
    u(0, 8);                                      // n_tensors: the guard reads none
    u(7 + (nextn ? 1 : 0) + (name.empty() ? 0 : 1), 8);   // n_kv
    kv_str("general.architecture", "qwen4exp");
    if (!name.empty()) kv_str("general.name", name);
    kv("qwen4exp.block_count", block_count);
    kv("qwen4exp.embedding_length", hidden);
    kv("qwen4exp.expert_count", experts);
    kv("qwen4exp.expert_used_count", experts_used);
    kv("qwen4exp.attention.head_count", heads);
    kv("qwen4exp.attention.head_count_kv", 2);
    if (nextn) kv("qwen4exp.nextn_predict_layers", nextn);

    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { std::printf("cannot write %s\n", path.c_str()); std::exit(1); }
    std::fwrite(out.data(), 1, out.size(), f);
    std::fclose(f);
    return path;
}

int main() {
    {   // GSQ-RCO's own name, with the spaces where the model card hyphenates: the case that failed.
        strata::GgufFile g(write_model("/tmp/ik2_guard_space.gguf", 41, 2048, 256, 8, 16, 1,
                                       "Qwen4 35B A3B GSQ-RCO"));
        const strata::Qwen4ExpGuard sel = strata::Qwen4ExpGuard::select(g);
        CHECK(sel.block_count == 41);
        CHECK(sel.hidden == 2048);
        CHECK(strata::check_architecture(g, sel).empty());
    }
    {   // The hyphenated spelling lands on the same profile: the name is not the input.
        strata::GgufFile g(write_model("/tmp/ik2_guard_hyphen.gguf", 41, 2048, 256, 8, 16, 1,
                                       "Qwen4-35B-A3B"));
        const strata::Qwen4ExpGuard sel = strata::Qwen4ExpGuard::select(g);
        CHECK(sel.block_count == 41);
        CHECK(strata::check_architecture(g, sel).empty());
    }
    {   // No name at all still resolves, because the geometry is what is measured.
        strata::GgufFile g(write_model("/tmp/ik2_guard_noname.gguf", 41, 2048, 256, 8, 16, 1, ""));
        const strata::Qwen4ExpGuard sel = strata::Qwen4ExpGuard::select(g);
        CHECK(sel.block_count == 41);
        CHECK(strata::check_architecture(g, sel).empty());
    }
    {   // The other profile stays reachable: 48 blocks, 2560 wide, 24/2 heads.
        strata::GgufFile g(write_model("/tmp/ik2_guard_flash.gguf", 48, 2560, 0, 0, 24, 0, "qwen3-8"));
        const strata::Qwen4ExpGuard sel = strata::Qwen4ExpGuard::select(g);
        CHECK(sel.block_count == 48);
        CHECK(sel.hidden == 2560);
        CHECK(strata::check_architecture(g, sel).empty());
    }
    {   // A trunk WITHOUT the MTP block counted in says 40 and must be refused, not silently served.
        strata::GgufFile g(write_model("/tmp/ik2_guard_trunk.gguf", 40, 2048, 256, 8, 16, 0, "trunk"));
        const std::string err = strata::check_architecture(g, strata::Qwen4ExpGuard::select(g));
        CHECK(!err.empty());
        CHECK(err.find("block_count") != std::string::npos);
    }
    {   // An unknown shape fails precisely, naming the key it disagrees on.
        strata::GgufFile g(write_model("/tmp/ik2_guard_odd.gguf", 7, 999, 32, 4, 8, 0, "odd"));
        const std::string err = strata::check_architecture(g, strata::Qwen4ExpGuard::select(g));
        CHECK(!err.empty());
        CHECK(err.find("expected") != std::string::npos);
    }
    if (g_fails) { std::printf("%d FAILURES\n", g_fails); return 1; }
    std::printf("all OK\n");
    return 0;
}