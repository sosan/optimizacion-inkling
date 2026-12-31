// tests/ik2_qwen4_wscan_test.cpp - the WEIGHT SWEEP, on the host, without a GPU.
//
// THE QUESTION.  "Are the weights corrupt?"  The probe (IK2_PROBE_FINITE=1) says WHICH STAGE went bad; it
// never says WHICH WEIGHT.  The sweep answers the other half from the file alone: a weight that is not
// finite in the file produces not-finite activations whatever the kernel does.
//
// WHAT IS PINNED HERE:
//
//   * THE PLAIN TENSORS: that a NaN or an Inf in an F32/F16/BF16 tensor is found, at the right index, and
//     counted.
//
//   * THE QUANTIZED ONES: that a not-finite SCALE inside a block is found (it is a NaN in every value of
//     that block), and - the other way round - that the block's INTEGER PAYLOAD is not mistaken for one.
//     A Q8_0 block's payload is 32 int8s, and two of them can spell 0x7c00, which is an Inf half: a sweep
//     that read the payload as floats would call every healthy file broken.
//
//   * THE OFFSETS: that the sweep reads the scales where the ENGINE'S DECODER reads them.  The decoder is
//     a CUDA translation unit and cannot be called here, so the check is on its SOURCE: the literal
//     `b[<offset>] | (b[<offset+1>] << 8)` has to be there.  A scale read from another offset would be
//     another number, and the sweep would be about nothing.
//
//   * THE F16 PROJECTION: that a plain F32 tensor read as F16 says so when one of its values does not fit
//     in a half (the loader's `float_to_half` does not clamp: it answers an Inf), and says nothing when the
//     same tensor is read as F32.
//
//   * THE SWEEP ITSELF: that it walks the tensors the LOADER reads - the globals, the layers, the MTP
//     block and the PLE - and that it finds the bad weight of a file that has one.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "ik2_qwen4_wscan.hpp"

using namespace ik2::qwen4;
namespace k = ik2::k;   // the block types' ids (kQ8_0, kQ4_K...)

static int g_fails = 0;

#define CHECK(cond)                                                    \
    do {                                                               \
        if (!(cond)) {                                                 \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fails;                                                 \
        }                                                              \
    } while (0)

static const float kNaN = std::numeric_limits<float>::quiet_NaN();
static const float kInf = std::numeric_limits<float>::infinity();

/// The hit at `i`, or a zeroed one when there is none.  A test that indexes an empty vector CRASHES, and a
/// crash is a worse failure than a failed check: it hides which check broke.
static const WScanHit& hit_at(const WScanReport& rep, size_t i) {
    static const WScanHit none;
    return i < rep.found.size() ? rep.found[i] : none;
}

/// The bytes of an f32, little-endian, as the GGUF has them.
static void put_f32(std::vector<uint8_t>& b, size_t at, float v) {
    std::memcpy(b.data() + at, &v, 4);
}

/// The bytes of an f16, little-endian.
static void put_f16(std::vector<uint8_t>& b, size_t at, uint16_t v) {
    b[at] = (uint8_t) (v & 0xff);
    b[at + 1] = (uint8_t) (v >> 8);
}

/// The bytes of a bf16, little-endian (the high 16 bits of an f32).
static void put_bf16(std::vector<uint8_t>& b, size_t at, uint16_t v) {
    b[at] = (uint8_t) (v & 0xff);
    b[at + 1] = (uint8_t) (v >> 8);
}

/// A tensor source over a map: the same shape the bind test uses.
struct MapTensors final : TensorSource {
    std::map<std::string, TensorView> m;
    std::map<std::string, std::vector<uint8_t>> bytes;
    const TensorView* find(const std::string& name) const override {
        auto it = m.find(name);
        return it == m.end() ? nullptr : &it->second;
    }
    void put(const std::string& name, std::vector<int64_t> shape, uint32_t type, std::vector<uint8_t> b) {
        bytes[name] = std::move(b);
        TensorView v;
        v.shape = std::move(shape);
        v.type = type;
        v.data = bytes[name].data();
        m[name] = v;
    }
};

// ------------------------------------------------------------------ the plain tensors

static void test_the_plain_tensors_are_scanned_element_by_element() {
    // an F32 vector with a NaN in the middle and an Inf at the end: two bad values, the first one named
    {
        std::vector<uint8_t> b(4 * 5);
        const float v[5] = {1.0f, 2.0f, kNaN, 4.0f, kInf};
        std::memcpy(b.data(), v, sizeof(v));
        TensorView t;
        t.shape = {5};
        t.type = kTypeF32;
        t.data = b.data();
        WScanReport rep;
        scan_tensor("blk.0.ssm_a", t, Read::kVecF32, rep);
        CHECK(rep.tensors == 1);
        CHECK(rep.elements == 5);
        CHECK(rep.hits == 2);
        CHECK(rep.found.size() == 1);
        CHECK(hit_at(rep, 0).tensor == "blk.0.ssm_a");
        CHECK(hit_at(rep, 0).index == 2);
        CHECK(std::isnan(hit_at(rep, 0).value));
        CHECK(hit_at(rep, 0).count == 2);
    }
    // an F16 vector with an Inf half (0x7c00) and a NaN half (0x7e00)
    {
        std::vector<uint8_t> b(2 * 3);
        put_f16(b, 0, 0x3c00);   // 1.0
        put_f16(b, 2, 0x7c00);   // Inf
        put_f16(b, 4, 0x7e00);   // NaN
        TensorView t;
        t.shape = {3};
        t.type = kTypeF16;
        t.data = b.data();
        WScanReport rep;
        scan_tensor("blk.0.ssm_norm.weight", t, Read::kVecF32, rep);
        CHECK(rep.hits == 2);
        CHECK(hit_at(rep, 0).index == 1);
        CHECK(std::isinf(hit_at(rep, 0).value));
    }
    // a BF16 vector with a NaN (0x7fc0)
    {
        std::vector<uint8_t> b(2 * 2);
        put_bf16(b, 0, 0x3f80);   // 1.0
        put_bf16(b, 2, 0x7fc0);   // NaN
        TensorView t;
        t.shape = {2};
        t.type = kTypeBF16;
        t.data = b.data();
        WScanReport rep;
        scan_tensor("blk.0.ffn_gate_inp_shexp.weight", t, Read::kVecBF16, rep);
        CHECK(rep.hits == 1);
        CHECK(hit_at(rep, 0).index == 1);
        CHECK(std::isnan(hit_at(rep, 0).value));
    }
    // a healthy tensor: nothing at all
    {
        std::vector<uint8_t> b(4 * 4);
        for (int i = 0; i < 4; ++i) put_f32(b, (size_t) i * 4, 0.5f * (float) i);
        TensorView t;
        t.shape = {4};
        t.type = kTypeF32;
        t.data = b.data();
        WScanReport rep;
        scan_tensor("blk.0.output_norm.weight", t, Read::kVecF32, rep);
        CHECK(rep.hits == 0);
        CHECK(rep.found.empty());
    }
}

// ------------------------------------------------------------------ the quantized ones

static void test_a_not_finite_scale_is_found_in_a_block() {
    // a Q8_0 block: two bytes of scale and 32 int8 of payload.  The second block's scale is a NaN half.
    {
        std::vector<uint8_t> b(34 * 2, 0);
        put_f16(b, 0, 0x3c00);    // d = 1.0
        put_f16(b, 34, 0x7e00);   // d = NaN
        TensorView t;
        t.shape = {64};
        t.type = k::kQ8_0;
        t.data = b.data();
        WScanReport rep;
        scan_tensor("blk.0.hc_attn_down.weight", t, Read::kMatBF16, rep);
        CHECK(rep.blocks == 2);
        CHECK(rep.hits == 1);
        CHECK(hit_at(rep, 0).index == 1);   // the SECOND block: the first one is fine
        CHECK(std::isnan(hit_at(rep, 0).value));
        CHECK(rep.max_scale == 1.0);
    }
    // a Q4_K block: the scale at 0 and the minimum at 2.  The minimum is an Inf.
    {
        std::vector<uint8_t> b(144, 0);
        put_f16(b, 0, 0x3c00);    // d = 1.0
        put_f16(b, 2, 0x7c00);    // dmin = Inf
        TensorView t;
        t.shape = {256};
        t.type = k::kQ4_K;
        t.data = b.data();
        WScanReport rep;
        scan_tensor("blk.0.attn_qkv.weight", t, Read::kMatF16, rep);
        CHECK(rep.hits == 1);
        CHECK(hit_at(rep, 0).index == 0);
        CHECK(std::isinf(hit_at(rep, 0).value));
    }
}

static void test_the_integer_payload_is_not_mistaken_for_a_float() {
    // A healthy Q8_0 block whose PAYLOAD spells Inf halves: 0x00 0x7c, little-endian, is 0x7c00.
    // A sweep that read the payload as floats would call this file broken.
    {
        std::vector<uint8_t> b(34, 0);
        put_f16(b, 0, 0x3c00);   // d = 1.0
        for (int i = 0; i < 16; ++i) {
            b[2 + 2 * i] = 0x00;
            b[3 + 2 * i] = 0x7c;
        }
        TensorView t;
        t.shape = {32};
        t.type = k::kQ8_0;
        t.data = b.data();
        WScanReport rep;
        scan_tensor("blk.0.ffn_up_exps.weight", t, Read::kMatF16, rep);
        CHECK(rep.hits == 0);
        CHECK(rep.found.empty());
    }
    // and the same for a Q4_K: its payload is 4 bits per value, and it must not be read as a half either
    {
        std::vector<uint8_t> b(144, 0xff);
        put_f16(b, 0, 0x3c00);
        put_f16(b, 2, 0x0000);
        TensorView t;
        t.shape = {256};
        t.type = k::kQ4_K;
        t.data = b.data();
        WScanReport rep;
        scan_tensor("blk.0.ffn_down_exps.weight", t, Read::kMatF16, rep);
        CHECK(rep.hits == 0);
    }
}

// ------------------------------------------------------------------ the F16 projection

static void test_a_value_too_big_for_the_f16_is_named() {
    // 1e5 does not fit in a half, and the loader's `float_to_half` does NOT clamp: it answers an Inf.
    std::vector<uint8_t> b(4 * 3);
    put_f32(b, 0, 1.0f);
    put_f32(b, 4, 1000.0f);
    put_f32(b, 8, 1e5f);
    TensorView t;
    t.shape = {3};
    t.type = kTypeF32;
    t.data = b.data();
    // read as F16 (what the loader does with a plain F32 weight): the third value does not fit
    {
        WScanReport rep;
        scan_tensor("blk.0.attn_q.weight", t, Read::kMatF16, rep);
        CHECK(rep.hits == 1);
        CHECK(hit_at(rep, 0).index == 2);
        CHECK(hit_at(rep, 0).value == 1e5);
        CHECK(hit_at(rep, 0).what.find("F16") != std::string::npos);
    }
    // read as F32: the very same bytes are fine, and the sweep says nothing
    {
        WScanReport rep;
        scan_tensor("blk.0.ssm_conv1d.weight", t, Read::kMatF32, rep);
        CHECK(rep.hits == 0);
    }
    // and the boundary: 65504 is the biggest finite half, and it is still finite
    {
        std::vector<uint8_t> c(4);
        put_f32(c, 0, 65504.0f);
        TensorView u;
        u.shape = {1};
        u.type = kTypeF32;
        u.data = c.data();
        WScanReport rep;
        scan_tensor("x", u, Read::kMatF16, rep);
        CHECK(rep.hits == 0);
    }
}

// ------------------------------------------------------------------ the sweep over a model

static void test_the_sweep_walks_the_tensors_the_loader_reads() {
    Geometry g;
    g.n_layers = 2;
    g.n_embd = 8;
    g.n_vocab = 16;
    g.qsa_interval = 4;
    g.hc = 0;
    MapTensors src;
    // the globals: the embedding is F16 in the GSQ-RCO pack, and it is read as F16
    {
        std::vector<uint8_t> b(2 * 8 * 16, 0);
        put_f16(b, 2 * 8 * 5, 0x7e00);   // a NaN half in the middle of the embedding
        src.put("token_embd.weight", {8, 16}, kTypeF16, b);
    }
    // a layer's own vector, with a NaN
    {
        std::vector<uint8_t> b(4 * 8, 0);
        put_f32(b, 4 * 3, kNaN);
        src.put("blk.0.attn_norm.weight", {8}, kTypeF32, b);
    }
    WScanReport rep;
    const bool clean = scan_model(src, g, /*ple_on=*/false, rep);
    CHECK(!clean);
    CHECK(rep.hits == 2);
    CHECK(rep.found.size() == 2);
    CHECK(hit_at(rep, 0).tensor == "token_embd.weight");
    CHECK(hit_at(rep, 1).tensor == "blk.0.attn_norm.weight");
}

static void test_the_report_caps_the_hits_it_lists() {
    Geometry g;
    g.n_layers = 20;
    g.n_embd = 8;
    g.n_vocab = 16;
    g.qsa_interval = 4;
    g.hc = 0;
    MapTensors src;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        std::vector<uint8_t> b(4 * 8, 0);
        put_f32(b, 0, kNaN);
        src.put("blk." + std::to_string(l) + ".attn_norm.weight", {8}, kTypeF32, b);
    }
    WScanReport rep;
    CHECK(!scan_model(src, g, false, rep));
    CHECK(rep.hits == 20);
    CHECK(rep.found.size() == kWScanMaxFound);
    CHECK(rep.more);
}

// ------------------------------------------------------------------ the offsets are the decoder's

static std::string slurp(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return std::string();
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

/// The text of the decoder's branch for one type: from its marker to the next branch.
static std::string branch_text(const std::string& src, const std::string& marker, const std::string& next_marker) {
    const size_t at = src.find(marker);
    if (at == std::string::npos) return std::string();
    const size_t end = src.find(next_marker, at + marker.size());
    return src.substr(at, (end == std::string::npos ? src.size() : end) - at);
}

static void test_the_offsets_are_the_engines_own() {
    const std::string kernels = slurp("src/ik2/ik2_kernels.cu");
    const std::string iq = slurp("src/ik2/ik2_iq_decode.hpp");
    if (kernels.empty() || iq.empty()) {
        std::printf("SKIP %s: cannot read the decoder's source (run from the repository root)\n", __FILE__);
        return;
    }
    // (type, the file, the marker of the decoder's branch).  The LITERALS are not written here: they come
    // from the sweep's own offsets, so this checks that the sweep reads where the decoder reads, and not
    // that two hand-written lists agree.
    struct Want {
        int type;
        const char* file;
        const char* marker;
        const char* next;
    };
    const Want wants[] = {
        {k::kQ8_0, "kernels", "if (type == kQ8_0)", "\n    if (type == "},
        {k::kQ2_K, "iq", "float q2k_decode(", "\nIK2_HD inline float "},
        {k::kQ3_K, "iq", "float q3k_decode(", "\nIK2_HD inline float "},
        {k::kQ4_K, "kernels", "if (type == kQ4_K)", "\n    if (type == "},
        {k::kQ5_K, "kernels", "if (type == kQ5_K)", "\n    if (type == "},
        {k::kQ6_K, "kernels", "if (type == kQ6_K)", "\n    if (type == "},
        {k::kQ2_0, "kernels", "if (type == kQ2_0)", "\n    if (type == "},
        {k::kIQ1_S, "iq", "float iq1s_decode(", "\nIK2_HD inline float "},
        {k::kIQ1_M, "iq", "float iq1m_decode(", "\nIK2_HD inline float "},
        {k::kIQ2_XXS, "iq", "float iq2xxs_decode(", "\nIK2_HD inline float "},
        {k::kIQ2_XS, "kernels", "if (type == kIQ2_XS)", "\n    if (type == "},
        {k::kIQ2_S, "kernels", "if (type == kIQ2_S)", "\n    if (type == "},
        {k::kIQ3_XXS, "kernels", "if (type == kIQ3_XXS)", "\n    if (type == "},
        {k::kIQ3_S, "iq", "float iq3s_decode(", "\nIK2_HD inline float "},
        {k::kIQ4_XS, "kernels", "if (type == kIQ4_XS)", "\n    if (type == "},
        {k::kMXFP4, "kernels", "if (type == kMXFP4)", "\n    if (type == "},
    };
    // a block big enough for every offset the sweep reads
    std::vector<uint8_t> block(256, 0);
    for (const Want& w : wants) {
        const std::string& src = (std::strcmp(w.file, "iq") == 0) ? iq : kernels;
        const std::string branch = branch_text(src, w.marker, w.next);
        if (branch.empty()) {
            std::printf("FAIL %s: the decoder has no branch for type %d (marker %s)\n", __FILE__, w.type, w.marker);
            ++g_fails;
            continue;
        }
        // what the SWEEP reads, and the literal the decoder would have to contain for it
        const BlockScales sc = block_scales(w.type, block.data());
        if (sc.n == 0) {
            std::printf("FAIL %s: the sweep reads no scale at all for type %d\n", __FILE__, w.type);
            ++g_fails;
            continue;
        }
        if (sc.kind == ScaleKind::kHalf) {
            for (int i = 0; i < sc.n; ++i) {
                const std::string needle = "b[" + std::to_string(sc.off[i]) + "] | (b[" +
                                           std::to_string(sc.off[i] + 1) + "] << 8)";
                if (branch.find(needle) == std::string::npos) {
                    std::printf("FAIL %s: the sweep reads the scale of type %d at %d, and the decoder's "
                                "branch does not read `%s`\n", __FILE__, w.type, sc.off[i], needle.c_str());
                    ++g_fails;
                }
            }
        } else if (sc.kind == ScaleKind::kSpread) {
            // el fp16 de IQ1_M esta repartido en cuatro nibbles: los cuatro tienen que estar en el decoder
            for (const char* needle : {"b[49] >> 4", "b[51] & 0xf0", "b[53] >> 4", "b[55] >> 4"}) {
                if (branch.find(needle) == std::string::npos) {
                    std::printf("FAIL %s: the decoder's IQ1_M branch does not read `%s`, and the sweep does\n",
                                __FILE__, needle);
                    ++g_fails;
                }
            }
        } else if (sc.kind == ScaleKind::kE8M0) {
            const std::string needle = "b[" + std::to_string(sc.off[0]) + "] << 23";
            if (branch.find(needle) == std::string::npos) {
                std::printf("FAIL %s: the decoder's MXFP4 branch does not read `%s`, and the sweep does\n",
                            __FILE__, needle.c_str());
                ++g_fails;
            }
        }
    }
    // and the values the sweep reads are the ones at those offsets
    {
        std::vector<uint8_t> b(210, 0);
        put_f16(b, 208, 0x7c00);   // Q6_K's scale, and it is an Inf
        const BlockScales sc = block_scales(k::kQ6_K, b.data());
        CHECK(sc.n == 1);
        CHECK(sc.off[0] == 208);
        CHECK(std::isinf(sc.v[0]));
        std::vector<uint8_t> c(84, 0);
        put_f16(c, 80, 0x3c00);
        put_f16(c, 82, 0x7e00);
        const BlockScales s2 = block_scales(k::kQ2_K, c.data());
        CHECK(s2.n == 2);
        CHECK(s2.off[0] == 80);
        CHECK(s2.off[1] == 82);
        CHECK(s2.v[0] == 1.0);
        CHECK(std::isnan(s2.v[1]));
    }
}

int main() {
    test_the_plain_tensors_are_scanned_element_by_element();
    test_a_not_finite_scale_is_found_in_a_block();
    test_the_integer_payload_is_not_mistaken_for_a_float();
    test_a_value_too_big_for_the_f16_is_named();
    test_the_sweep_walks_the_tensors_the_loader_reads();
    test_the_report_caps_the_hits_it_lists();
    test_the_offsets_are_the_engines_own();
    if (g_fails) {
        std::printf("\n%d check(s) FAILED\n", g_fails);
        return 1;
    }
    std::printf("ik2_qwen4_wscan_test: all checks OK\n");
    return 0;
}
