// ik2_edit_test.cpp - host-only tests for ik2_edit.cuh (the activation-edit seam: the Visit POD, the plan, the
// safetensors parser and the steer-file semantics).
// Builds without nvcc:  g++ -std=c++20 -Wall -Wextra tests/ik2_edit_test.cpp -o /tmp/ik2_edit_test && run
#include "../src/ik2/ik2_edit.cuh"
#include <cstdio>
#include <cstring>
#include <string>

static int fails = 0;
#define CHECK(cond) do { if (!(cond)) { ++fails; std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } } while (0)

using namespace ik2::edit;

// ---- a safetensors file builder (the test writes one in memory) ----
// A tensor: its name, its shape and its values (the values are laid out row-major).
struct TestTensor {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<float> data;
};

static std::vector<uint8_t> build_safetensors(const std::vector<TestTensor>& tensors) {
    // the header: the tensor entries in order, each with its dtype, shape and data offsets
    std::string header = "{";
    size_t offset = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const size_t bytes = tensors[i].data.size() * 4;
        if (i) header += ",";
        header += "\"" + tensors[i].name + "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t d = 0; d < tensors[i].shape.size(); ++d) {
            if (d) header += ",";
            header += std::to_string(tensors[i].shape[d]);
        }
        header += "],\"data_offsets\":[" + std::to_string(offset) + "," +
                  std::to_string(offset + bytes) + "]}";
        offset += bytes;
    }
    header += "}";

    std::vector<uint8_t> out(8 + header.size() + offset, 0);
    const uint64_t len = header.size();
    for (int i = 0; i < 8; ++i) out[(size_t) i] = (uint8_t) (len >> (8 * i));
    std::memcpy(out.data() + 8, header.data(), header.size());
    size_t p = 8 + header.size();
    for (const auto& t : tensors) {
        std::memcpy(out.data() + p, t.data.data(), t.data.size() * 4);
        p += t.data.size() * 4;
    }
    return out;
}

static void test_visit_pod() {
    Visit v;
    CHECK(!v.has_ablation());
    CHECK(!v.has_steer());
    CHECK(!v.is_active());
    CHECK(v.ablation == AblationKind::none);
    CHECK(v.steer_alpha == 0.0f);

    float vec[4] = {1, 2, 3, 4};
    v.steer_vec = vec;
    v.steer_alpha = 0.5f;
    CHECK(v.has_steer());
    CHECK(v.is_active());
    // a vector with a zero alpha is not a steer
    v.steer_alpha = 0.0f;
    CHECK(!v.has_steer());
    // an ablation alone activates the visit
    v.steer_vec = nullptr;
    v.ablation = AblationKind::gated;
    CHECK(v.has_ablation());
    CHECK(v.is_active());
    CHECK(sizeof(Visit) <= 40);
}

static void test_kind_names() {
    CHECK(name_of(Kind::none) == "none");
    CHECK(name_of(Kind::ablation) == "ablation");
    CHECK(name_of(Kind::steer) == "steer");
    CHECK(name_of(Kind::combined) == "combined");
}

static void test_plan() {
    Plan p;
    CHECK(p.kind == Kind::none);
    CHECK(!p.is_active());
    CHECK(p.attn_at(0).steer_alpha == 0.0f);
    CHECK(p.mlp_at(0).steer_alpha == 0.0f);

    float vec[2] = {1, 2};
    Visit v;
    v.steer_vec = vec;
    v.steer_alpha = 0.25f;
    p.attn.push_back(v);
    p.kind = Kind::steer;
    CHECK(p.is_active());
    CHECK(p.attn_at(0).steer_alpha == 0.25f);
    CHECK(p.attn_at(1).steer_alpha == 0.0f);   // out of range -> a default visit
    CHECK(p.attn_at(-1).steer_alpha == 0.0f);
}

static void test_safetensors_parse() {
    const auto raw = build_safetensors({{"attn_alpha", {3}, {1.0f, 0.0f, 0.5f}}});
    SafeTensors st;
    CHECK(parse_safetensors(raw, st));
    CHECK(st.tensors.size() == 1);
    CHECK(st.tensors.count("attn_alpha") == 1);
    CHECK(st.tensors["attn_alpha"].dtype == "F32");
    CHECK(st.tensors["attn_alpha"].shape.size() == 1);
    CHECK(st.tensors["attn_alpha"].shape[0] == 3);
    CHECK(st.tensors["attn_alpha"].begin == 0);
    CHECK(st.tensors["attn_alpha"].end == 12);
    CHECK(st.data.size() == 12);

    std::vector<float> alpha;
    CHECK(tensor_as_f32_1d(st, "attn_alpha", alpha));
    CHECK(alpha.size() == 3 && alpha[0] == 1.0f && alpha[1] == 0.0f && alpha[2] == 0.5f);

    // a malformed file is rejected
    SafeTensors bad;
    CHECK(!parse_safetensors(std::vector<uint8_t>{1, 2, 3}, bad));
    std::vector<uint8_t> bogus = raw;
    bogus[0] = 0xFF; bogus[1] = 0xFF;   // a header length past the file
    CHECK(!parse_safetensors(bogus, bad));
}

static void test_steer_plan_semantics() {
    // attn_vecs [2, 4] + attn_alpha [2]; the second alpha is zero -> that visit is inactive
    const auto raw = build_safetensors({
        {"attn_vecs", {2, 4}, {1, 2, 3, 4, 5, 6, 7, 8}},
        {"attn_alpha", {2}, {1.0f, 0.0f}},
    });
    SafeTensors st;
    CHECK(parse_safetensors(raw, st));

    Settings s;
    s.steer_scale = 1.0f;
    LoadedPlan loaded = build_steer_plan(st, s);
    CHECK(loaded.plan.kind == Kind::steer);
    CHECK(loaded.plan.attn.size() == 2);
    // visit 0: the alpha is 1.0 -> active, the vector is the first row
    CHECK(loaded.plan.attn[0].has_steer());
    CHECK(loaded.plan.attn[0].steer_alpha == 1.0f);
    // visit 1: the alpha is zero -> the vector is unset (the visit is inactive)
    CHECK(!loaded.plan.attn[1].has_steer());
    CHECK(loaded.plan.attn[1].steer_vec == nullptr);

    // the steer scale multiplies the file's alpha
    s.steer_scale = 0.5f;
    LoadedPlan scaled = build_steer_plan(st, s);
    CHECK(scaled.plan.attn[0].steer_alpha == 0.5f);

    // a scale of zero leaves everything inactive -> the kind normalizes to none
    s.steer_scale = 0.0f;
    LoadedPlan zeroed = build_steer_plan(st, s);
    CHECK(zeroed.plan.kind == Kind::none);
    CHECK(!zeroed.plan.is_active());

    // an empty file -> no visits, no kind
    const auto empty_raw = build_safetensors(std::vector<TestTensor>{});
    SafeTensors empty;
    CHECK(parse_safetensors(empty_raw, empty));
    Settings s2;
    LoadedPlan none = build_steer_plan(empty, s2);
    CHECK(none.plan.kind == Kind::none);
    CHECK(none.plan.attn.empty() && none.plan.mlp.empty());
}

static void test_steer_plan_mlp() {
    const auto raw = build_safetensors({
        {"mlp_vecs", {2, 2}, {1, 1, 2, 2}},
        {"mlp_alpha", {2}, {0.25f, 0.75f}},
    });
    SafeTensors st;
    CHECK(parse_safetensors(raw, st));
    Settings s;
    LoadedPlan loaded = build_steer_plan(st, s);
    CHECK(loaded.plan.mlp.size() == 2);
    CHECK(loaded.plan.mlp[0].steer_alpha == 0.25f);
    CHECK(loaded.plan.mlp[1].steer_alpha == 0.75f);
    CHECK(loaded.plan.attn.empty());
    CHECK(loaded.plan.kind == Kind::steer);
}

int main() {
    test_visit_pod();
    test_kind_names();
    test_plan();
    test_safetensors_parse();
    test_steer_plan_semantics();
    test_steer_plan_mlp();
    if (fails) { std::fprintf(stderr, "%d FAILURES\n", fails); return 1; }
    std::printf("ik2_edit_test: all OK\n");
    return 0;
}
