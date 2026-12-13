// tests/ik2_qwen4_state_test.cpp - the qwen4exp GDN state pool's LAYOUT, on the host.
//
// The pool's device half needs a GPU, but the part that is easy to get wrong is arithmetic: which layer gets
// which region, whether the regions overlap, and how big the whole thing is.  That is all here.
//
// The one thing worth stating twice: the recurrent state is NOT a scratch buffer.  It is the layer's memory of
// the sequence, it is updated in place by every token, and it is zeroed ONCE - at the start of a sequence.
#include <cstdio>
#include <vector>

#include "../src/ik2/ik2_qwen4_state.cuh"

using namespace ik2::qwen4;

static int g_fails = 0;

#define CHECK(cond)                                                    \
    do {                                                               \
        if (!(cond)) {                                                 \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fails;                                                 \
        }                                                              \
    } while (0)

/// Flash-Next's shape.
static Geometry flash_next() {
    Geometry g;
    g.n_embd = 2560;
    g.n_layers = 48;
    g.qsa_interval = 4;
    g.ssm_state_size = 128;
    g.ssm_k_heads = 16;
    g.ssm_v_heads = 48;
    g.ssm_d_conv = 4;
    g.ssm_value_dim = 128 * 48;
    g.ssm_conv_channels = 2 * 128 * 16 + 128 * 48;
    return g;
}

/// Qwen4-35B-A3B's shape (the q4_lite one): 40 trunk layers, 32 value heads, width 2048.
static Geometry qwen4_35b() {
    Geometry g;
    g.n_embd = 2048;
    g.n_layers = 40;
    g.qsa_interval = 4;
    g.n_head = 16;
    g.n_head_kv = 2;
    g.head_dim = 256;
    g.ssm_state_size = 128;
    g.ssm_k_heads = 16;
    g.ssm_v_heads = 32;
    g.ssm_d_conv = 4;
    g.ssm_value_dim = 128 * 32;
    g.ssm_conv_channels = 2 * 128 * 16 + 128 * 32;
    g.n_expert = 256;
    g.n_expert_used = 8;
    g.n_ff = 512;
    g.n_ff_shexp = 512;
    return g;
}

static void test_ordinals_follow_the_layer_split() {
    const Geometry g = flash_next();
    // every 4th layer is full attention and has NO recurrent state.
    CHECK(g.is_qsa(3));
    CHECK(!g.is_qsa(0));
    // the ordinal counts the GDN layers before it, so the GDN layers get 0,1,2,... with no gaps.
    CHECK(gdn_ordinal(g, 0) == 0);
    CHECK(gdn_ordinal(g, 1) == 1);
    CHECK(gdn_ordinal(g, 2) == 2);
    CHECK(gdn_ordinal(g, 4) == 3);   // layer 3 is QSA and takes no ordinal
    CHECK(gdn_ordinal(g, 5) == 4);
    // layer 47 is QSA: the GDN layers before it are 36 of them (3,7,...,43 are QSA).
    CHECK(gdn_ordinal(g, 47) == 36);
    // the QSA layers map to the ordinal of the NEXT GDN layer, which is why gdn_state_of refuses them.
    CHECK(gdn_ordinal(g, 3) == 3);
}

static void test_regions_do_not_overlap_and_are_aligned() {
    const Geometry g = flash_next();
    const int64_t per = gdn_state_floats(g);
    const int64_t stride = (per + 3) & ~(int64_t) 3;
    const int64_t rec = g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    for (int64_t i = 0; i < g.n_gdn_layers(); ++i) {
        const StateOffsets o = gdn_state_offsets(g, i);
        // the recurrent state first, the conv's history right after it.
        CHECK(o.state == i * stride);
        CHECK(o.conv == o.state + rec);
        // the two regions together fit in the stride, and do not reach into the next layer's.
        CHECK(o.conv + g.ssm_conv_channels * (g.ssm_d_conv - 1) <= o.state + stride);
        CHECK((o.state * 4) % 16 == 0);   // 16-byte aligned: a float4 load of the state is aligned
        CHECK((o.conv * 4) % 16 == 0);
    }
}

static void test_the_total_is_the_layers_times_the_stride() {
    const Geometry g = flash_next();
    const int64_t per = gdn_state_floats(g);
    const int64_t stride = (per + 3) & ~(int64_t) 3;
    CHECK(gdn_state_bytes(g) == (uint64_t) stride * (uint64_t) g.n_gdn_layers() * 4u);
    // Flash-Next: 36 GDN layers, each (128, 48, 128) f32 = 3 MiB, plus the conv's 120 KiB.
    CHECK(g.n_gdn_layers() == 36);
    CHECK(g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size == 786432);
    // 3 MiB + 120 KiB per layer, 36 layers: about 113 MiB.
    const uint64_t per_layer = (uint64_t) gdn_state_floats(g) * 4u;
    CHECK(per_layer == 786432u * 4u + 10240u * 3u * 4u);
    CHECK(gdn_state_bytes(g) > 100u * 1024u * 1024u);
    CHECK(gdn_state_bytes(g) < 200u * 1024u * 1024u);
}

static void test_the_35b_shape() {
    const Geometry g = qwen4_35b();
    // 40 trunk layers, every 4th full attention: 10 QSA, 30 GDN.
    CHECK(g.n_qsa_layers() == 10);
    CHECK(g.n_gdn_layers() == 30);
    // the value heads are 32, not 48: the state is half the size per layer.
    CHECK(g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size == 524288);
    CHECK(g.ssm_conv_channels == 2 * 128 * 16 + 128 * 32);
    // 30 layers x (2 MiB + 96 KiB) ≈ 61 MiB.
    const uint64_t per_layer = (uint64_t) gdn_state_floats(g) * 4u;
    CHECK(per_layer == 524288u * 4u + 8192u * 3u * 4u);
    CHECK(gdn_state_bytes(g) > 50u * 1024u * 1024u);
    CHECK(gdn_state_bytes(g) < 80u * 1024u * 1024u);
    // the ordinals run to 29 (the last GDN layer is 38), with no gap for the QSA layers; layer 39 is QSA and
    // counts the 30 GDN layers before it, which is why gdn_state_of refuses it.
    CHECK(gdn_ordinal(g, 38) == 29);
    CHECK(gdn_ordinal(g, 39) == 30);
}

int main() {
    test_ordinals_follow_the_layer_split();
    test_regions_do_not_overlap_and_are_aligned();
    test_the_total_is_the_layers_times_the_stride();
    test_the_35b_shape();
    if (g_fails) {
        std::printf("%d checks failed\n", g_fails);
        return 1;
    }
    std::printf("ik2_qwen4_state_test: all OK\n");
    return 0;
}
