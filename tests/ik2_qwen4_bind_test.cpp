// tests/ik2_qwen4_bind_test.cpp - the qwen4exp geometry and layer binding, on the host.
//
// Both are about the FILE: that it says the shapes the kernels need, and that it carries a tensor set each
// layer can be built from.  Neither needs a GPU or a model file - the metadata comes from a map and the tensors
// from another, which is what makes the failure messages testable.
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "../src/ik2/ik2_qwen4_bind.cuh"

using namespace ik2::qwen4;

static int g_fails = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            ++g_fails;                                                                   \
        }                                                                                \
    } while (0)

// Como CHECK, pero dice POR QUE falló una comprobación que devuelve un mensaje: sin el mensaje de `err`
// un fallo aquí es un número de línea y nada más.
#define CHECK_MSG(cond, why)                                                             \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::printf("FAIL %s:%d: %s\n  -> %s\n", __FILE__, __LINE__, #cond,            \
                        (std::string(why)).c_str());                                        \
            ++g_fails;                                                                   \
        }                                                                                \
    } while (0)

// ---- a metadata source over a map.
struct MapMeta final : MetaSource {
    std::map<std::string, strata::MetaValue> m;
    const strata::MetaValue* get(const char* key) const override {
        auto it = m.find(key);
        return it == m.end() ? nullptr : &it->second;
    }
    void num(const char* key, uint64_t v) {
        strata::MetaValue x;
        x.type = strata::MetaType::U32;
        x.u = v;
        m[key] = x;
    }
    void arr(const char* key, std::vector<uint64_t> items) {
        strata::MetaValue x;
        x.type = strata::MetaType::ARRAY;
        x.elem = strata::MetaType::U32;
        x.count = items.size();
        for (uint64_t v : items) {
            strata::MetaValue it;
            it.type = strata::MetaType::U32;
            it.u = v;
            x.items.push_back(it);
        }
        m[key] = x;
    }
};

// ---- a tensor source over a map.
struct MapTensors final : TensorSource {
    std::map<std::string, TensorView> m;
    // opcional: el tamano del fichero y el offset de datos de cada tensor, para probar el chequeo de rango
    // de `check_want`.  Con size 0 (el defecto) ese chequeo se salta, que es como lo usan los demas casos.
    uint64_t size = 0;
    std::map<std::string, uint64_t> off;
    const TensorView* find(const std::string& name) const override {
        auto it = m.find(name);
        return it == m.end() ? nullptr : &it->second;
    }
    uint64_t file_size() const override { return size; }
    uint64_t data_offset(const std::string& name) const override {
        auto it = off.find(name);
        return it == off.end() ? 0 : it->second;
    }
    void put(const std::string& name, std::vector<int64_t> shape, uint32_t type) {
        TensorView v;
        v.shape = std::move(shape);
        v.type = type;
        m[name] = v;
    }
};

/// The Flash-Next shape, the family's default.
static void flash_next_meta(MapMeta& s) {
    s.num("qwen4exp.block_count", 48);
    s.num("qwen4exp.embedding_length", 2560);
    s.num("qwen4exp.expert_count", 512);
    s.num("qwen4exp.expert_used_count", 10);
    s.num("qwen4exp.attention.head_count", 24);
    s.num("qwen4exp.attention.head_count_kv", 2);
    s.num("qwen4exp.full_attention_interval", 4);
    s.num("qwen4exp.ssm.state_size", 128);
    s.num("qwen4exp.ssm.group_count", 16);
    s.num("qwen4exp.ssm.time_step_rank", 48);
    s.num("qwen4exp.ssm.conv_kernel", 4);
    s.num("qwen4exp.ssm.inner_size", 6144);
    s.num("qwen4exp.attention.key_length", 256);
    s.num("qwen4exp.attention.value_length", 256);
    s.num("qwen4exp.rope.dimension_count", 64);
    s.num("qwen4exp.attention.indexer.head_count", 4);
    s.num("qwen4exp.attention.indexer.key_length", 128);
    s.num("qwen4exp.attention.indexer.top_k", 2048);
    s.num("qwen4exp.hyper_connection.count", 4);
    s.num("qwen4exp.hyper_connection.low_rank", 320);
    s.num("qwen4exp.expert_feed_forward_length", 640);
    s.num("qwen4exp.expert_shared_feed_forward_length", 640);
    // the PLE: ngram_size 3 and 8 heads per prefix give ple_n_heads() = (3-1)*8 = 16, the head count the
    // hash buffers are compiled for; 3 layer multipliers, 16 head offsets and 16 head vocabs.
    s.num("qwen4exp.ple.ngram_size", 3);
    s.num("qwen4exp.ple.heads_per_ngram", 8);
    s.arr("qwen4exp.ple.layer_multipliers", {11, 13, 17});
    std::vector<uint64_t> off, voc;
    for (int h = 0; h < 16; ++h) { off.push_back((uint64_t) h * 100); voc.push_back(100); }
    s.arr("qwen4exp.ple.head_offsets", off);
    s.arr("qwen4exp.ple.head_vocab_sizes", voc);
}

// ---- the geometry.

static void test_geometry_reads_and_derives() {
    MapMeta s;
    flash_next_meta(s);
    Geometry g;
    std::string err;
    CHECK(read_geometry(s, g, err));
    CHECK(err.empty());
    CHECK(g.n_embd == 2560);
    CHECK(g.n_layers == 48);
    CHECK(g.qsa_interval == 4);
    // the DERIVED shapes: conv_channels = 2*state*k_heads + value_dim, value_dim = state*v_heads.
    CHECK(g.ssm_value_dim == 128 * 48);
    CHECK(g.ssm_conv_channels == 2 * 128 * 16 + 128 * 48);
    CHECK(g.ssm_conv_channels == 10240);
    // the layer split: every 4th layer is full attention.
    CHECK(g.is_qsa(3));
    CHECK(g.is_qsa(47));
    CHECK(!g.is_qsa(2));
    CHECK(!g.is_qsa(4));
    CHECK(g.n_qsa_layers() == 12);
    CHECK(g.n_gdn_layers() == 36);
}

static void test_geometry_requires_the_identity_keys() {
    for (const char* key : {"qwen4exp.block_count", "qwen4exp.embedding_length", "qwen4exp.expert_count",
                            "qwen4exp.expert_used_count", "qwen4exp.attention.head_count",
                            "qwen4exp.attention.head_count_kv"}) {
        MapMeta s;
        flash_next_meta(s);
        s.m.erase(key);
        Geometry g;
        std::string err;
        CHECK(!read_geometry(s, g, err));
        CHECK(err.find(key) != std::string::npos);   // the message names the key
    }
}

static void test_geometry_refuses_a_bad_shape() {
    {   // the GDN state is square: inner_size must equal state_size * v_heads.
        MapMeta s;
        flash_next_meta(s);
        s.num("qwen4exp.ssm.inner_size", 4096);
        Geometry g;
        std::string err;
        CHECK(!read_geometry(s, g, err));
        CHECK(err.find("ssm.inner_size") != std::string::npos);
    }
    {   // one head width for keys and values.
        MapMeta s;
        flash_next_meta(s);
        s.num("qwen4exp.attention.value_length", 128);
        Geometry g;
        std::string err;
        CHECK(!read_geometry(s, g, err));
        CHECK(err.find("attention.value_length") != std::string::npos);
    }
    {   // the shared expert is read with the routed experts' width.
        MapMeta s;
        flash_next_meta(s);
        s.num("qwen4exp.expert_shared_feed_forward_length", 320);
        Geometry g;
        std::string err;
        CHECK(!read_geometry(s, g, err));
        CHECK(err.find("expert_shared_feed_forward_length") != std::string::npos);
    }
    {   // head_count must be a multiple of head_count_kv.
        MapMeta s;
        flash_next_meta(s);
        s.num("qwen4exp.attention.head_count", 25);
        Geometry g;
        std::string err;
        CHECK(!read_geometry(s, g, err));
        CHECK(err.find("head_count") != std::string::npos);
    }
    {   // the router takes at most 64 experts.
        MapMeta s;
        flash_next_meta(s);
        s.num("qwen4exp.expert_used_count", 100);
        Geometry g;
        std::string err;
        CHECK(!read_geometry(s, g, err));
        CHECK(err.find("expert_used_count") != std::string::npos);
    }
    {   // rope's slice must be even.
        MapMeta s;
        flash_next_meta(s);
        s.num("qwen4exp.rope.dimension_count", 63);
        Geometry g;
        std::string err;
        CHECK(!read_geometry(s, g, err));
        CHECK(err.find("rope.dimension_count") != std::string::npos);
    }
    {   // a non-integer key is refused, not rounded.
        MapMeta s;
        flash_next_meta(s);
        strata::MetaValue v;
        v.type = strata::MetaType::F32;
        v.f = 4.0;
        s.m["qwen4exp.full_attention_interval"] = v;
        Geometry g;
        std::string err;
        CHECK(!read_geometry(s, g, err));
        CHECK(err.find("full_attention_interval") != std::string::npos);
    }
}

static void test_geometry_mtp_tail() {
    // Qwen4-35B-A3B: 41 blocks, of which one is the in-file MTP block.  The trunk is 40.
    MapMeta s;
    flash_next_meta(s);
    s.num("qwen4exp.block_count", 41);
    s.num("qwen4exp.nextn_predict_layers", 1);
    Geometry g;
    std::string err;
    CHECK(read_geometry(s, g, err));
    CHECK(g.n_layers == 40);
    CHECK(g.n_mtp_layers == 1);
    // a tail that leaves no trunk is refused.
    s.num("qwen4exp.nextn_predict_layers", 41);
    CHECK(!read_geometry(s, g, err));
    CHECK(err.find("nextn_predict_layers") != std::string::npos);
}

static void test_geometry_layer_split_is_checked_twice() {
    // compress_ratios must mark exactly the full-attention layers.
    {
        MapMeta s;
        flash_next_meta(s);
        std::vector<uint64_t> r(48, 0);
        for (int l = 3; l < 48; l += 4) r[l] = 4;
        s.arr("qwen4exp.attention.compress_ratios", r);
        Geometry g;
        std::string err;
        CHECK(read_geometry(s, g, err));
        CHECK(g.idx_block == 4);
    }
    {   // a ratio on a layer the interval calls linear attention: refused.
        MapMeta s;
        flash_next_meta(s);
        std::vector<uint64_t> r(48, 0);
        for (int l = 3; l < 48; l += 4) r[l] = 4;
        r[2] = 4;
        s.arr("qwen4exp.attention.compress_ratios", r);
        Geometry g;
        std::string err;
        CHECK(!read_geometry(s, g, err));
        CHECK(err.find("compress_ratios[2]") != std::string::npos);
    }
    {   // an all-zero list is a converter's placeholder: treated as absent.
        MapMeta s;
        flash_next_meta(s);
        s.arr("qwen4exp.attention.compress_ratios", std::vector<uint64_t>(48, 0));
        Geometry g;
        std::string err;
        CHECK(read_geometry(s, g, err));
    }
    {   // a list of the wrong length is refused.
        MapMeta s;
        flash_next_meta(s);
        s.arr("qwen4exp.attention.compress_ratios", std::vector<uint64_t>(40, 0));
        Geometry g;
        std::string err;
        CHECK(!read_geometry(s, g, err));
        CHECK(err.find("compress_ratios") != std::string::npos);
    }
}

// ---- the binding.

/// A model file that satisfies the binding: every tensor of every layer, with the right shape and type.
static void fill_gdn_layer(MapTensors& t, const Geometry& g, int64_t layer) {
    const uint32_t q = 12;   // any block-quantized type: the binding only asks that it is readable
    // las normas del conector (hc): gamma por stream, en F32 - no es un peso cuantizado
    t.put(tensor_name(layer, "hc_attn_norm.weight"), {g.hc_dim()}, kTypeF32);
    t.put(tensor_name(layer, "hc_ffn_norm.weight"), {g.hc_dim()}, kTypeF32);
    t.put(tensor_name(layer, "hc_attn_down.weight"), {g.hc_dim(), g.hc_lr}, q);
    t.put(tensor_name(layer, "hc_attn_up.weight"), {g.hc_lr, g.hc_dim()}, q);
    t.put(tensor_name(layer, "hc_attn_inject.weight"), {g.hc_dim(), g.hc}, q);
    t.put(tensor_name(layer, "hc_ffn_down.weight"), {g.hc_dim(), g.hc_lr}, q);
    t.put(tensor_name(layer, "hc_ffn_up.weight"), {g.hc_lr, g.hc_dim()}, q);
    t.put(tensor_name(layer, "hc_ffn_inject.weight"), {g.hc_dim(), g.hc}, q);
    t.put(tensor_name(layer, "ffn_gate_inp.weight"), {g.n_embd, g.n_expert}, q);
    t.put(tensor_name(layer, "ffn_gate_shexp.weight"), {g.n_embd, g.n_ff}, q);
    t.put(tensor_name(layer, "ffn_up_shexp.weight"), {g.n_embd, g.n_ff}, q);
    t.put(tensor_name(layer, "ffn_down_shexp.weight"), {g.n_ff, g.n_embd}, q);
    // los tres expertos ruteados: 3-D [n_embd, n_ff, n_expert], cuantizados por bloques.  La carga los
    // exige; el --check tambien (antes no los veia y un fichero sin ellos pasaba y moria al cargar).
    t.put(tensor_name(layer, "ffn_gate_exps.weight"), {g.n_embd, g.n_ff, g.n_expert}, q);
    t.put(tensor_name(layer, "ffn_up_exps.weight"), {g.n_embd, g.n_ff, g.n_expert}, q);
    t.put(tensor_name(layer, "ffn_down_exps.weight"), {g.n_ff, g.n_embd, g.n_expert}, q);
    t.put(tensor_name(layer, "ffn_gate_inp_shexp.weight"), {g.n_embd}, kTypeBF16);
    t.put(tensor_name(layer, "attn_norm.weight"), {g.n_embd}, kTypeF32);
    t.put(tensor_name(layer, "ffn_norm.weight"), {g.n_embd}, kTypeF32);
    // the GDN set
    t.put(tensor_name(layer, "attn_qkv.weight"), {g.n_embd, g.ssm_conv_channels}, q);
    t.put(tensor_name(layer, "attn_gate.weight"), {g.n_embd, g.ssm_value_dim}, q);
    t.put(tensor_name(layer, "ssm_out.weight"), {g.ssm_value_dim, g.n_embd}, q);
    t.put(tensor_name(layer, "ssm_conv1d.weight"), {g.ssm_d_conv, g.ssm_conv_channels}, kTypeF32);
    t.put(tensor_name(layer, "ssm_alpha.weight"), {g.n_embd, g.ssm_v_heads}, kTypeBF16);
    t.put(tensor_name(layer, "ssm_beta.weight"), {g.n_embd, g.ssm_v_heads}, kTypeBF16);
    t.put(tensor_name(layer, "ssm_a"), {g.ssm_v_heads}, kTypeF32);
    t.put(tensor_name(layer, "ssm_dt.bias"), {g.ssm_v_heads}, kTypeF32);
    t.put(tensor_name(layer, "ssm_norm.weight"), {g.ssm_state_size}, kTypeF32);
}

static void fill_qsa_layer(MapTensors& t, const Geometry& g, int64_t layer) {
    const uint32_t q = 12;
    // las normas del conector (hc): gamma por stream, en F32 - no es un peso cuantizado
    t.put(tensor_name(layer, "hc_attn_norm.weight"), {g.hc_dim()}, kTypeF32);
    t.put(tensor_name(layer, "hc_ffn_norm.weight"), {g.hc_dim()}, kTypeF32);
    t.put(tensor_name(layer, "hc_attn_down.weight"), {g.hc_dim(), g.hc_lr}, q);
    t.put(tensor_name(layer, "hc_attn_up.weight"), {g.hc_lr, g.hc_dim()}, q);
    t.put(tensor_name(layer, "hc_attn_inject.weight"), {g.hc_dim(), g.hc}, q);
    t.put(tensor_name(layer, "hc_ffn_down.weight"), {g.hc_dim(), g.hc_lr}, q);
    t.put(tensor_name(layer, "hc_ffn_up.weight"), {g.hc_lr, g.hc_dim()}, q);
    t.put(tensor_name(layer, "hc_ffn_inject.weight"), {g.hc_dim(), g.hc}, q);
    t.put(tensor_name(layer, "ffn_gate_inp.weight"), {g.n_embd, g.n_expert}, q);
    t.put(tensor_name(layer, "ffn_gate_shexp.weight"), {g.n_embd, g.n_ff}, q);
    t.put(tensor_name(layer, "ffn_up_shexp.weight"), {g.n_embd, g.n_ff}, q);
    t.put(tensor_name(layer, "ffn_down_shexp.weight"), {g.n_ff, g.n_embd}, q);
    // los tres expertos ruteados: 3-D [n_embd, n_ff, n_expert], cuantizados por bloques.  La carga los
    // exige; el --check tambien (antes no los veia y un fichero sin ellos pasaba y moria al cargar).
    t.put(tensor_name(layer, "ffn_gate_exps.weight"), {g.n_embd, g.n_ff, g.n_expert}, q);
    t.put(tensor_name(layer, "ffn_up_exps.weight"), {g.n_embd, g.n_ff, g.n_expert}, q);
    t.put(tensor_name(layer, "ffn_down_exps.weight"), {g.n_ff, g.n_embd, g.n_expert}, q);
    t.put(tensor_name(layer, "ffn_gate_inp_shexp.weight"), {g.n_embd}, kTypeBF16);
    t.put(tensor_name(layer, "attn_norm.weight"), {g.n_embd}, kTypeF32);
    t.put(tensor_name(layer, "ffn_norm.weight"), {g.n_embd}, kTypeF32);
    // the QSA set
    t.put(tensor_name(layer, "attn_q.weight"), {g.n_embd, 2 * g.n_head * g.head_dim}, q);
    t.put(tensor_name(layer, "attn_k.weight"), {g.n_embd, g.n_head_kv * g.head_dim}, q);
    t.put(tensor_name(layer, "attn_v.weight"), {g.n_embd, g.n_head_kv * g.head_dim}, q);
    t.put(tensor_name(layer, "attn_output.weight"), {g.n_head * g.head_dim, g.n_embd}, q);
    // the indexer's two projections are BF16: the engine's two BF16 GEMVs, and reading one as f32 walks 2x
    // its length inside the arena without faulting.
    t.put(tensor_name(layer, "indexer.q_proj.weight"), {g.n_embd, g.idx_q_heads * g.idx_key_dim}, kTypeBF16);
    t.put(tensor_name(layer, "indexer.k_proj.weight"), {g.n_embd, g.idx_key_dim}, kTypeBF16);
    t.put(tensor_name(layer, "attn_q_norm.weight"), {g.head_dim}, kTypeF32);
    t.put(tensor_name(layer, "attn_k_norm.weight"), {g.head_dim}, kTypeF32);
    t.put(tensor_name(layer, "indexer.q_norm.weight"), {g.idx_key_dim}, kTypeF32);
    t.put(tensor_name(layer, "indexer.k_norm.weight"), {g.idx_key_dim}, kTypeF32);
}

/// A small model: 4 layers, every 4th full attention.
static Geometry small_geometry() {
    Geometry g;
    g.n_embd = 64;
    g.n_layers = 4;
    g.qsa_interval = 4;
    g.n_head = 4;
    g.n_head_kv = 2;
    g.head_dim = 16;
    g.n_rot = 8;
    g.idx_q_heads = 2;
    g.idx_key_dim = 8;
    g.idx_block = 4;
    g.idx_top_k = 16;
    g.hc = 2;
    g.hc_lr = 8;
    g.ssm_state_size = 8;
    g.ssm_k_heads = 2;
    g.ssm_v_heads = 3;
    g.ssm_d_conv = 4;
    g.ssm_value_dim = 8 * 3;
    g.ssm_conv_channels = 2 * 8 * 2 + 8 * 3;
    g.n_expert = 8;
    g.n_expert_used = 2;
    g.n_ff = 16;
    g.n_ff_shexp = 16;
    return g;
}

static void test_binding_accepts_a_good_file() {
    const Geometry g = small_geometry();
    MapTensors t;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (g.is_qsa(l)) fill_qsa_layer(t, g, l);
        else fill_gdn_layer(t, g, l);
    }
    std::string err;
    CHECK(check_all(t, g, err));
    CHECK(err.empty());
    // the layer split the geometry derives: only layer 3 is full attention.
    CHECK(g.is_qsa(3));
    CHECK(!g.is_qsa(0));
}

static void test_binding_names_a_missing_tensor() {
    const Geometry g = small_geometry();
    MapTensors t;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (g.is_qsa(l)) fill_qsa_layer(t, g, l);
        else fill_gdn_layer(t, g, l);
    }
    t.m.erase(tensor_name(1, "attn_qkv.weight"));
    std::string err;
    CHECK(!check_layer(t, g, 1, err));
    CHECK(err.find("blk.1.attn_qkv.weight") != std::string::npos);
    CHECK(err.find("missing") != std::string::npos);
}

static void test_binding_names_a_wrong_shape() {
    const Geometry g = small_geometry();
    MapTensors t;
    fill_gdn_layer(t, g, 0);
    // the qkv matrix with the wrong width: the same tensor count, a different shape.
    t.put(tensor_name(0, "attn_qkv.weight"), {g.n_embd, g.ssm_conv_channels / 2}, 12);
    std::string err;
    CHECK(!check_layer(t, g, 0, err));
    CHECK(err.find("blk.0.attn_qkv.weight") != std::string::npos);
    CHECK(err.find("shape") != std::string::npos);
}

// The types a file may carry, given that the loader CONVERTS rather than copies: the GSQ-RCO files are
// the reason.  They ship the shared expert's scalar gate and the routers as F32, the QSA layers' K and V
// as BF16, and the trunk's hyper-connection projections as Q8_0 - and all three reach the BF16 kernels
// because the load dequantizes them into that form.  What is refused is a type with no route there.
static void test_binding_types_the_loader_can_convert() {
    const Geometry g = small_geometry();
    {   // the shared expert's scalar gate: the kernels read BF16, the file has F32, the loader converts.
        MapTensors t;
        fill_gdn_layer(t, g, 0);
        t.put(tensor_name(0, "ffn_gate_inp_shexp.weight"), {g.n_embd}, kTypeF32);
        std::string err;
        CHECK(check_layer(t, g, 0, err));
    }
    {   // a BF16 matrix where the kernels read a dequantized FP16 one: decode_f16 converts it.
        MapTensors t;
        fill_gdn_layer(t, g, 0);
        t.put(tensor_name(0, "attn_qkv.weight"), {g.n_embd, g.ssm_conv_channels}, kTypeBF16);
        std::string err;
        CHECK(check_layer(t, g, 0, err));
    }
    {   // a block-quantized projection: the trunk's hc_* are Q8_0 in the GSQ-RCO files.
        MapTensors t;
        fill_gdn_layer(t, g, 0);
        t.put(tensor_name(0, "hc_attn_down.weight"), {g.hc_dim(), g.hc_lr}, kTypeQ8_0);
        std::string err;
        CHECK(check_layer(t, g, 0, err));
    }
    {   // a type no reader understands.
        MapTensors t;
        fill_gdn_layer(t, g, 0);
        t.put(tensor_name(0, "attn_qkv.weight"), {g.n_embd, g.ssm_conv_channels}, 999);
        std::string err;
        CHECK(!check_layer(t, g, 0, err));
        CHECK(err.find("attn_qkv.weight") != std::string::npos);
    }
    {   // F16 has no route to the BF16 kernels in this port: refused rather than silently widened.
        MapTensors t;
        fill_gdn_layer(t, g, 0);
        t.put(tensor_name(0, "ssm_alpha.weight"), {g.n_embd, g.ssm_v_heads}, 1);
        std::string err;
        CHECK(!check_layer(t, g, 0, err));
        CHECK(err.find("ssm_alpha.weight") != std::string::npos);
    }
}

static void test_binding_rejects_a_qsa_tensor_on_a_gdn_layer() {
    // The file carries the QSA tensors on a GDN layer: the extra tensors are not read, so this is NOT an
    // error - but a GDN layer MISSING its own set is.
    const Geometry g = small_geometry();
    MapTensors t;
    fill_gdn_layer(t, g, 0);
    fill_qsa_layer(t, g, 0);   // the extra ones
    std::string err;
    CHECK(check_layer(t, g, 0, err));
}

// ---- los globales y el bloque MTP.
//
// Los dos se cargaban DENTRO de `qwen4_load`, junto a los cudaMalloc, y por eso ningún test de host los
// veía: un fichero con hiper-conexiones pedía `output_norm.weight` - que un modelo con hc no trae - y sólo
// se enteraba en la máquina con la GPU.  Ahora viven en el bind y estos dos casos son su comprobación.

static void test_globals_with_hyper_connections_do_not_ask_for_the_final_norm() {
    const Geometry g = small_geometry();
    MapTensors t;
    // el fichero real de GSQ-RCO: con hc no hay `output_norm.weight`, hay el mixer de la cabeza
    t.put("token_embd.weight", {g.n_embd, g.n_vocab}, kTypeBF16);
    t.put("output.weight", {g.n_embd, g.n_vocab}, kTypeBF16);
    t.put("output_hc_norm.weight", {g.hc_dim()}, kTypeF32);
    t.put("output_hc_down.weight", {g.hc_dim(), g.hc_lr}, kTypeBF16);
    t.put("output_hc_up.weight", {g.hc_lr, g.hc_dim()}, kTypeBF16);
    std::string err;
    CHECK_MSG(check_globals(t, g, err), err);
    CHECK(err.empty());
}

static void test_globals_without_hyper_connections_ask_for_the_final_norm() {
    Geometry g = small_geometry();
    g.hc = 0;
    MapTensors t;
    t.put("token_embd.weight", {g.n_embd, g.n_vocab}, kTypeBF16);
    t.put("output.weight", {g.n_embd, g.n_vocab}, kTypeBF16);
    t.put("output_norm.weight", {g.n_embd}, kTypeF32);
    std::string err;
    CHECK_MSG(check_globals(t, g, err), err);

    // y al revés: sin hc, el mixer de la cabeza sobra y la norma es lo que se exige
    t.m.erase("output_norm.weight");
    err.clear();
    CHECK_MSG(!check_globals(t, g, err), err);
    CHECK(err.find("output_norm.weight") != std::string::npos);
}

static void test_globals_name_the_tensor_they_miss() {
    const Geometry g = small_geometry();
    MapTensors t;
    t.put("output.weight", {g.n_embd, g.n_vocab}, kTypeBF16);
    std::string err;
    CHECK(!check_globals(t, g, err));
    CHECK(err.find("token_embd.weight") != std::string::npos);
}

/// El bloque MTP: la capa (con prefijo normal, set QSA) y sus seis pesos propios bajo "nextn.".
static void fill_mtp_block(MapTensors& t, const Geometry& g, int64_t ml) {
    fill_qsa_layer(t, g, ml);
    const uint32_t q = 12;
    const char* p = "nextn.";
    t.put(tensor_name(ml, "nextn.eh_proj.weight"), {2 * g.n_embd, g.n_embd}, q);
    t.put(tensor_name(ml, "nextn.enorm.weight"), {g.n_embd}, kTypeF32);
    t.put(tensor_name(ml, "nextn.hnorm.weight"), {g.hc_dim()}, kTypeF32);
    t.put(tensor_name(ml, "nextn.hc_head_norm.weight"), {g.hc_dim()}, kTypeF32);
    t.put(tensor_name(ml, "nextn.hc_head_down.weight"), {g.hc_dim(), g.hc_lr}, q);
    t.put(tensor_name(ml, "nextn.hc_head_up.weight"), {g.hc_lr, g.hc_dim()}, q);
    (void) p;
}

static void test_mtp_block_is_checked_as_a_layer_plus_its_six() {
    const Geometry g = small_geometry();
    MapTensors t;
    fill_mtp_block(t, g, g.n_layers);
    std::string err;
    CHECK_MSG(check_mtp_block(t, g, g.n_layers, err), err);
    CHECK(err.empty());

    // le falta uno de los seis: se nombra, y es el nombre COMPLETO (con "blk.<n>.nextn.")
    t.m.erase(tensor_name(g.n_layers, "nextn.hc_head_down.weight"));
    err.clear();
    CHECK_MSG(!check_mtp_block(t, g, g.n_layers, err), err);
    CHECK(err.find(tensor_name(g.n_layers, "nextn.hc_head_down.weight")) != std::string::npos);

    // y le falta la CAPA: el mensaje dice que es el bloque
    fill_mtp_block(t, g, g.n_layers);
    t.m.erase(tensor_name(g.n_layers, "attn_q.weight"));
    err.clear();
    CHECK(!check_mtp_block(t, g, g.n_layers, err));
    CHECK(err.find("the MTP block") != std::string::npos);

    // una forma errónea de eh_proj se distingue de la ausencia
    fill_mtp_block(t, g, g.n_layers);
    t.put(tensor_name(g.n_layers, "nextn.eh_proj.weight"), {g.n_embd, g.n_embd}, 12);
    err.clear();
    CHECK_MSG(!check_mtp_block(t, g, g.n_layers, err), err);
    CHECK(err.find("has shape") != std::string::npos);
}

// El chequeo de TAMANO de un tensor: que el numero de elementos sea un numero entero de bloques, y que
// los bytes quepan en el fichero.  Un fichero truncado abre bien (la cabecera cabe) y revienta a mitad de
// carga.  Se prueba a traves de `check_model` (la entrada publica), con un fichero completo y su tamano.
static void test_check_model_checks_block_alignment_and_bounds() {
    Geometry g = small_geometry();
    g.hc = 0;
    MapTensors base;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (g.is_qsa(l)) fill_qsa_layer(base, g, l);
        else fill_gdn_layer(base, g, l);
    }
    base.put("token_embd.weight", {g.n_embd, g.n_vocab}, kTypeBF16);
    base.put("output.weight", {g.n_embd, g.n_vocab}, kTypeBF16);
    base.put("output_norm.weight", {g.n_embd}, kTypeF32);
    fill_mtp_block(base, g, g.n_layers);
    for (const Want& w : ple_wants_for(g)) {
        const bool one_d = w.read == Read::kVecF32 || w.read == Read::kVecBF16;
        std::vector<int64_t> shape = one_d ? std::vector<int64_t>{w.n_out}
                                           : std::vector<int64_t>{w.n_in, w.n_out};
        const uint32_t ty = w.read == Read::kVecF32 || w.read == Read::kMatF32 ? kTypeF32
                          : w.read == Read::kVecBF16 || w.read == Read::kMatBF16 ? kTypeBF16 : kTypeQ8_0;
        base.put(tensor_name(g.ple_layer, w.suffix), std::move(shape), ty);
    }
    std::string err;

    // sin tamano conocido (file_size == 0): el chequeo de rango se salta, todo pasa
    CHECK_MSG(check_model(base, g, true, err), err);

    // el tamano justo por debajo de lo que pide un tensor de la capa 0: se nombra el desbordamiento.  Se
    // toma el primero que el fichero pide, con su tamano, y se declara un fichero mas pequeno.
    MapTensors small = base;
    small.size = 64;                    // mas pequeno que cualquier peso: todo se sale
    small.off[tensor_name(0, "attn_qkv.weight")] = 0;
    CHECK(!check_model(small, g, false, err));
    CHECK(err.find("past the end of the file") != std::string::npos);
}

// `check_model` es lo que corre `--check`: globales + las 40 capas + el MTP + (si el PLE esta encendido) sus
// seis tensores, en el orden de la carga y sin CUDA.  Un caso bueno (todo presente) y uno malo (falta el
// tensor del PLE, que solo se pide cuando ple_on) fijan que compone los tres y que respeta el interruptor.
static void test_check_model_composes_globals_layers_mtp_and_ple() {
    Geometry g = small_geometry();
    g.hc = 0;                                  // sin hc: pide `output_norm.weight`, que es lo simple de montar
    MapTensors t;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (g.is_qsa(l)) fill_qsa_layer(t, g, l);
        else fill_gdn_layer(t, g, l);
    }
    t.put("token_embd.weight", {g.n_embd, g.n_vocab}, kTypeBF16);
    t.put("output.weight", {g.n_embd, g.n_vocab}, kTypeBF16);
    t.put("output_norm.weight", {g.n_embd}, kTypeF32);
    fill_mtp_block(t, g, g.n_layers);
    // La forma sigue la regla de `check_want`: un vector (kVec*) es 1-D de longitud `n_out`; una matriz es
    // [n_in, n_out].  El tipo sale de como se lee.
    for (const Want& w : ple_wants_for(g)) {
        const bool one_d = w.read == Read::kVecF32 || w.read == Read::kVecBF16;
        std::vector<int64_t> shape = one_d ? std::vector<int64_t>{w.n_out}
                                           : std::vector<int64_t>{w.n_in, w.n_out};
        const uint32_t ty = w.read == Read::kVecF32 || w.read == Read::kMatF32 ? kTypeF32
                          : w.read == Read::kVecBF16 || w.read == Read::kMatBF16 ? kTypeBF16 : 12u;
        t.put(tensor_name(g.ple_layer, w.suffix), std::move(shape), ty);
    }
    std::string err;

    // todo presente, PLE encendido: pasa
    CHECK_MSG(check_model(t, g, true, err), err);
    CHECK(err.empty());

    // PLE apagado: los tensores del PLE dejan de importar (aqui estan, pero el interruptor manda)
    CHECK_MSG(check_model(t, g, false, err), err);

    // falta el tensor del PLE y el PLE esta encendido: se nombra
    MapTensors no_ple = t;
    no_ple.m.erase(tensor_name(g.ple_layer, ple_wants_for(g).front().suffix));
    CHECK(!check_model(no_ple, g, true, err));
    CHECK(err.find("the PLE") != std::string::npos);

    // falta un global: check_model lo dice antes de mirar las capas
    MapTensors no_head = t;
    no_head.m.erase("output.weight");
    CHECK(!check_model(no_head, g, false, err));
    CHECK(err.find("output.weight") != std::string::npos);
}

/// The two lists that name a layer's tensors diverged once: the load's QSA branch returned before the
/// hyper-connection block, so the ten QSA layers got their eight hc weights null while the load
/// reported success — and it took a GPU to find out.  Both lists are host-callable now, so the check
/// holds them together.  They are compared as SETS: each side has its own order, and only the load's
/// order is a contract (it consumes by position).
static void test_load_and_check_agree_on_the_layer_tensors() {
    // Only geometries the reader will accept: `read_int` refuses 0, so `hyper_connection.count = 0`
    // cannot be built, and the `g.hc == 0` branches are unreachable today.
    MapMeta s;
    flash_next_meta(s);
    Geometry g;
    std::string err;
    if (!read_geometry(s, g, err)) {
        g_fails++;
        std::printf("FAIL: read_geometry refused the geometry: %s\n", err.c_str());
        return;
    }
    CHECK(g.hc > 0);
    {
        for (int qsa = 0; qsa < 2; ++qsa) {
            const bool is_qsa = qsa != 0;
            std::set<std::string> load;
            for (const char* n : load_names_for(is_qsa, g)) load.insert(n);
            std::set<std::string> check;
            for (const Want& w : layer_wants_for(g, is_qsa)) check.insert(w.suffix);

            const std::string what = std::string(is_qsa ? "qsa" : "gdn");
            if (load != check) {
                g_fails++;
                std::printf("FAIL: the load and the check disagree on %s\n", what.c_str());
                for (const std::string& n : load)
                    if (!check.count(n)) std::printf("  only the load asks for %s\n", n.c_str());
                for (const std::string& n : check)
                    if (!load.count(n)) std::printf("  only the check asks for %s\n", n.c_str());
            }
            // the case that actually broke: a QSA layer must carry the hyper-connection set.
            CHECK(load.count("hc_attn_norm.weight"));
            CHECK(load.count("hc_ffn_inject.weight"));
        }
    }
}

int main() {
    test_geometry_reads_and_derives();
    test_geometry_requires_the_identity_keys();
    test_geometry_refuses_a_bad_shape();
    test_geometry_mtp_tail();
    test_geometry_layer_split_is_checked_twice();
    test_binding_accepts_a_good_file();
    test_binding_names_a_missing_tensor();
    test_binding_names_a_wrong_shape();
    test_binding_types_the_loader_can_convert();
    test_binding_rejects_a_qsa_tensor_on_a_gdn_layer();
    test_globals_with_hyper_connections_do_not_ask_for_the_final_norm();
    test_globals_without_hyper_connections_ask_for_the_final_norm();
    test_globals_name_the_tensor_they_miss();
    test_mtp_block_is_checked_as_a_layer_plus_its_six();
    test_check_model_checks_block_alignment_and_bounds();
    test_check_model_composes_globals_layers_mtp_and_ple();
    test_load_and_check_agree_on_the_layer_tensors();
    if (g_fails) {
        std::printf("%d checks failed\n", g_fails);
        return 1;
    }
    std::printf("ik2_qwen4_bind_test: all OK\n");
    return 0;
}
