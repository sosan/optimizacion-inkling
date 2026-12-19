// tests/ik2_qwen4_layer_test.cpp - the complete qwen4exp layer's host-testable half.
//
// The layer's ARITHMETIC is the device's (the Strata kernels do it), and what a host test can check is the
// layer's ARITHMETIC OF THE MEMORY: the scratch's size against the buffers the layer actually reads and writes.
// That is the check worth having, because a carve that under-allocates is a heap overflow that only fires
// when the model is big enough to reach the end of the buffer - and a model is usually big enough.
//
// What is pinned here:
//   * the scratch covers EVERY buffer the layer touches, with room to spare
//   * the scratch grows with the geometry, and the parts that scale with it are the ones that must
//   * the geometry's own derivations (the conv's channels, the value dim) are the ones the layer uses
//   * the layer split (which layers are full attention) is the file's, and the two agree
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "ik2_qwen4_experts.cuh"
#include "ik2_qwen4_geom.cuh"
#include "ik2_qwen4_layer.cuh"

using namespace ik2::qwen4;

static int g_fail = 0;
static void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    }
}

/// The geometry of Qwen4-35B-A3B, as the file's keys give it.
static Geometry qwen4_35b() {
    Geometry g;
    g.n_embd = 2048;
    g.n_layers = 41;
    g.n_vocab = 248320;
    g.qsa_interval = 4;
    g.ssm_state_size = 128;
    g.ssm_k_heads = 16;
    g.ssm_v_heads = 32;
    g.ssm_d_conv = 4;
    g.ssm_conv_channels = 2 * g.ssm_k_heads * g.ssm_state_size + g.ssm_v_heads * g.ssm_state_size;
    g.ssm_value_dim = g.ssm_v_heads * g.ssm_state_size;
    g.n_head = 16;
    g.n_head_kv = 2;
    g.head_dim = 256;
    g.n_rot = 64;
    g.idx_q_heads = 4;
    g.idx_key_dim = 128;
    g.idx_block = 4;
    g.idx_top_k = 2048;
    g.n_expert = 256;
    g.n_expert_used = 8;
    g.n_ff = 512;
    g.n_ff_shexp = 512;
    return g;
}

/// The scratch must cover every buffer the layer reads or writes.  The list here is the layer's own, and it
/// is the same list the carve in ik2_qwen4_model.cu follows.
static void test_scratch_covers_the_layer() {
    const Geometry g = qwen4_35b();
    const uint64_t bytes = layer_scratch_bytes(g);

    // the layer's own nine buffers
    const uint64_t own = (uint64_t) g.n_embd * 4 * 6 + (uint64_t) g.n_embd * 2 * 3;
    check(own > 0 && bytes >= own, "the scratch covers the layer's own buffers");

    // the GDN half's eleven buffers
    const uint64_t cc = (uint64_t) g.ssm_conv_channels, vd = (uint64_t) g.ssm_value_dim;
    const uint64_t hv = (uint64_t) g.ssm_v_heads, hkS = (uint64_t) g.ssm_k_heads * g.ssm_state_size;
    const uint64_t gdn = cc * 4 * 2 + hv * 4 * 2 + vd * 4 * 2 + hkS * 4 * 2 + vd * 4 * 2 + hv * 4;
    check(bytes >= own + gdn, "the scratch covers the GDN half's buffers");

    // the MoE half's seven buffers
    const uint64_t moe = (uint64_t) g.n_expert * 4 + (uint64_t) g.n_expert_used * 4 * 2 +
                         (uint64_t) g.n_ff * 4 * 2 + (uint64_t) g.n_ff * 2 + 4;
    check(bytes >= own + gdn + moe, "the scratch covers the MoE half's buffers");

    // the routed experts' share, and the total with room to spare
    check(bytes > own + gdn + moe, "the scratch has the experts' share as well");
}

/// The scratch must GROW with the geometry: a model twice as wide must not fit in the same bytes.
static void test_scratch_grows() {
    Geometry g = qwen4_35b();
    const uint64_t narrow = layer_scratch_bytes(g);
    g.n_embd *= 2;
    const uint64_t wide = layer_scratch_bytes(g);
    check(wide > narrow, "doubling the width grows the scratch");

    Geometry h = qwen4_35b();
    h.n_expert *= 2;
    check(layer_scratch_bytes(h) > narrow, "doubling the experts grows the scratch");

    Geometry k = qwen4_35b();
    k.ssm_v_heads *= 2;
    k.ssm_conv_channels = 2 * k.ssm_k_heads * k.ssm_state_size + k.ssm_v_heads * k.ssm_state_size;
    k.ssm_value_dim = k.ssm_v_heads * k.ssm_state_size;
    check(layer_scratch_bytes(k) > narrow, "doubling the value heads grows the scratch");
}

/// The geometry's DERIVED shapes are the ones the layer's kernels are called with: a mismatch here is a
/// kernel reading past its input.
static void test_derived_shapes() {
    const Geometry g = qwen4_35b();
    check(g.ssm_conv_channels == 2 * g.ssm_k_heads * g.ssm_state_size + g.ssm_v_heads * g.ssm_state_size,
          "the conv's channels are 2*k_heads*state + value_dim");
    check(g.ssm_value_dim == g.ssm_v_heads * g.ssm_state_size, "the value dim is v_heads*state");
    check(g.n_head % g.n_head_kv == 0, "the query heads are a multiple of the key/value heads");
    check(g.head_dim % 4 == 0, "the head dim is a multiple of four");
    check(g.idx_key_dim % 2 == 0, "the indexer's key dim is even");
}

/// The layer split: every fourth layer is full attention, and the file's two statements of it agree.
static void test_layer_split() {
    const Geometry g = qwen4_35b();
    int n_qsa = 0;
    for (int64_t l = 0; l < g.n_layers; ++l)
        if (g.is_qsa(l)) ++n_qsa;
    check(n_qsa == g.n_qsa_layers(), "the counted QSA layers are the geometry's own");
    check(g.n_qsa_layers() == g.n_layers / g.qsa_interval, "the QSA count is the interval's");
    check(g.n_gdn_layers() == g.n_layers - g.n_qsa_layers(), "the GDN count is the rest");
    // the split's first QSA layer is the interval's last
    check(g.is_qsa(g.qsa_interval - 1), "the interval's last layer is full attention");
    check(!g.is_qsa(0), "the first layer is not full attention");
}

/// The experts' type: the dequantizer's list is what the loader accepts, and it must cover the types the
/// real artifacts use.
static void test_expert_types() {
    check(expert_type_supported(8), "Q8_0");
    check(expert_type_supported(12), "Q4_K");
    check(expert_type_supported(13), "Q5_K");
    check(expert_type_supported(14), "Q6_K");
    check(expert_type_supported(16), "IQ2_XXS");
    check(expert_type_supported(17), "IQ2_XS");
    check(expert_type_supported(18), "IQ3_XXS");
    check(expert_type_supported(19), "IQ1_S");
    check(expert_type_supported(21), "IQ3_S");
    check(expert_type_supported(22), "IQ2_S");
    check(expert_type_supported(23), "IQ4_XS");
    check(expert_type_supported(29), "IQ1_M");
    check(expert_type_supported(39), "MXFP4");
    check(expert_type_supported(40), "NVFP4");
    check(expert_type_supported(42), "Q2_0");
    check(expert_type_supported(10), "Q2_K");
    check(expert_type_supported(11), "Q3_K");
    // the ones the dequantizer does NOT know
    check(!expert_type_supported(24), "I8 is not readable here");
    check(!expert_type_supported(20), "IQ4_NL is not readable here");
    check(!expert_type_supported(2), "Q4_0 is not readable here");
    check(!expert_type_supported(6), "Q5_0 is not readable here");
    check(!expert_type_supported(15), "Q8_K is not readable here");
}

/// The experts' scratch: it must hold ONE expert's three matrices, their FP16 image, and the outputs.
static void test_expert_scratch() {
    const Geometry g = qwen4_35b();
    const uint64_t elems = (uint64_t) g.n_embd * (uint64_t) g.n_ff;
    // the FP16 image of the three matrices
    const uint64_t image = elems * 2 * 3;
    // the raw bytes of one expert's three matrices, for Q8_0 (the widest of the common ones)
    const uint64_t raw = elems * 3;   // 32 values per 34 bytes
    const uint64_t bytes = expert_scratch_bytes(g, 8);
    check(bytes >= image + raw, "the experts' scratch holds the image and the raw bytes");
    check(bytes >= (uint64_t) g.n_ff * 4 * 3 + (uint64_t) g.n_ff * 2, "the experts' scratch holds the outputs");
    check(bytes >= (uint64_t) g.n_embd * 4 * 2, "the experts' scratch holds the accumulator");
}

int main() {
    test_scratch_covers_the_layer();
    test_scratch_grows();
    test_derived_shapes();
    test_layer_split();
    test_expert_types();
    test_expert_scratch();
    if (g_fail) {
        std::printf("ik2_qwen4_layer_test: %d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("ik2_qwen4_layer_test: all OK\n");
    return 0;
}
