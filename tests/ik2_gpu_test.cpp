// ik2_gpu_test.cpp - host-only tests for ik2_gpu.cuh (the GPU profile seam: Facts, the paths, the presets,
// is_supported(), pick(), fit_ctx() and describe()).
// Builds without nvcc:  g++ -std=c++20 -Wall -Wextra tests/ik2_gpu_test.cpp -o /tmp/ik2_gpu_test && run
#include "../src/ik2/ik2_gpu.cuh"
#include <cstdio>

static int fails = 0;
#define CHECK(cond) do { if (!(cond)) { ++fails; std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } } while (0)

using namespace ik2;      // so weights:: / kv:: / drafter:: resolve
using namespace ik2::gpu;
using namespace ik2::weights;
using namespace ik2::kv;

static Facts make_facts(int cc_major, int cc_minor, size_t vram_gib, int sms) {
    Facts f;
    f.cc_major = cc_major;
    f.cc_minor = cc_minor;
    f.vram_bytes = vram_gib * k_gib;
    f.sms = sms;
    return f;
}

static ModelShape make_shape() {
    ModelShape s;
    s.q_heads = 32;
    s.kv_heads = 8;
    s.head_dim = 128;
    s.full_visits = 4;
    return s;
}

static void test_facts_pod() {
    Facts f;
    CHECK(f.cc() == 0);
    CHECK(f.name[0] == '\0');
    CHECK(!f.has_fp8 && !f.has_clusters && !f.has_pdl);
    CHECK(f.l2_bytes == 0 && f.vram_bytes == 0);
    f.cc_major = 8; f.cc_minor = 9;
    CHECK(f.cc() == 89);
    f.has_fp8 = true;
    CHECK(f.has_fp8);
}

static void test_detect_preset() {
    // the 3090: sm_86, 20-28 GiB, 78-86 SMs
    CHECK(detect_preset(make_facts(8, 6, 24, 82)).value() == Preset::rtx_3090);
    // the 4090: sm_89, 20-28 GiB, 120-136 SMs
    CHECK(detect_preset(make_facts(8, 9, 24, 128)).value() == Preset::rtx_4090);
    // the 5090: sm_120, 28-36 GiB, 160-180 SMs
    CHECK(detect_preset(make_facts(12, 0, 32, 170)).value() == Preset::rtx_5090);
    // an unknown GPU
    CHECK(!detect_preset(make_facts(7, 5, 8, 20)).has_value());
    // the 4090's VRAM outside the range is not a 4090
    CHECK(!detect_preset(make_facts(8, 9, 48, 128)).has_value());
}

static void test_pick_presets() {
    const ModelShape shape = make_shape();

    // the 4090 preset: int8 dense, k8v4 KV, the pinned-algo prefill GEMM
    Facts f4090 = make_facts(8, 9, 24, 128);
    Profile p = pick(f4090, Preset::rtx_4090, Overrides{}, shape);
    CHECK(p.support == Support::tested);
    CHECK(p.precision.dense == weights::DenseFormat::int8);
    CHECK(p.precision.kv == kv::Format::k8v4);
    CHECK(p.precision.paths.prefill_gemm == PrefillGemmPath::pinned_algo);
    CHECK(p.ctx.mode == CtxMode::auto_fit && p.ctx.tokens == 512000);
    CHECK(p.drafter == drafter::Kind::dspark);
    CHECK(p.is_embed_host);

    // the 3090 preset: the heuristic prefill GEMM and the whole-chunk sliding prefill
    Facts f3090 = make_facts(8, 6, 24, 82);
    Profile p3 = pick(f3090, Preset::rtx_3090, Overrides{}, shape);
    CHECK(p3.support == Support::tested);
    CHECK(p3.precision.paths.prefill_gemm == PrefillGemmPath::heuristic);
    CHECK(p3.precision.paths.sliding_prefill == SlidingPrefillPath::whole_chunk);

    // the 5090 preset: fp8 dense and KV
    Facts f5090 = make_facts(12, 0, 32, 170);
    f5090.has_fp8 = true;
    Profile p5 = pick(f5090, Preset::rtx_5090, Overrides{}, shape);
    CHECK(p5.precision.dense == weights::DenseFormat::fp8);
    CHECK(p5.precision.kv == kv::Format::fp8);
    CHECK(p5.ctx.mode == CtxMode::fixed && p5.ctx.tokens == 262144);
    CHECK(p5.prefill_chunk_tokens == 3072);

    // the "none" preset: no drafter, a fixed 64K context
    Profile pn = pick(f4090, Preset::none, Overrides{}, shape);
    CHECK(pn.drafter == drafter::Kind::none);
    CHECK(pn.ctx.mode == CtxMode::fixed && pn.ctx.tokens == 65536);
    CHECK(pn.support == Support::untested);

    // auto_pick on an unknown GPU -> the untested auto profile
    Profile pa = pick(f3090, Preset::auto_pick, Overrides{}, shape);
    CHECK(pa.support == Support::tested);   // the 3090 is detected
}

static void test_pick_overrides() {
    Facts f = make_facts(8, 9, 24, 128);
    const ModelShape shape = make_shape();

    Overrides ov;
    ov.dense = weights::DenseFormat::fp8;
    ov.kv = kv::Format::seal2;
    ov.ctx = CtxLimit{CtxMode::fixed, 131072};
    ov.prefill_chunk_tokens = 4096;
    ov.drafter = drafter::Kind::dflash2;
    ov.is_embed_host = false;
    ov.has_vision = true;
    Profile p = pick(f, Preset::rtx_4090, ov, shape);
    CHECK(p.precision.dense == weights::DenseFormat::fp8);
    CHECK(p.precision.kv == kv::Format::seal2);
    CHECK(p.ctx.tokens == 131072);
    CHECK(p.prefill_chunk_tokens == 4096);
    CHECK(p.drafter == drafter::Kind::dflash2);
    CHECK(!p.is_embed_host);
    CHECK(p.has_vision);

    // the path overrides (the GPU has clusters, so cluster_reduce is allowed)
    Facts fc = f;
    fc.has_clusters = true;
    Overrides po;
    po.paths.attn = AttnPath::cluster_reduce;
    po.paths.gates_router = GatesRouterPath::non_coop;
    Profile p2 = pick(fc, Preset::rtx_4090, po, shape);
    CHECK(p2.precision.paths.attn == AttnPath::cluster_reduce);

    // an unsupported path override is refused (this GPU has no clusters)
    Overrides bad;
    bad.paths.attn = AttnPath::cluster_reduce;
    bool threw = false;
    try {
        pick(f, Preset::rtx_4090, bad, shape);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);

    // a context below the minimum is refused
    Overrides small;
    small.ctx = CtxLimit{CtxMode::fixed, 8};
    threw = false;
    try {
        pick(f, Preset::rtx_4090, small, shape);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);

    // a non-positive prefill chunk is refused
    Overrides zero;
    zero.prefill_chunk_tokens = 0;
    threw = false;
    try {
        pick(f, Preset::rtx_4090, zero, shape);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}

static void test_is_supported() {
    Facts f = make_facts(8, 9, 24, 128);
    // every KV format is supported (none requires hardware FP8 in upstream's table)
    for (int i = 0; i <= (int) kv::Format::seal2; ++i)
        CHECK(is_supported((kv::Format) i, f));
    // the vision formats: fp8 needs hardware FP8
    CHECK(is_supported(VisionFormat::bf16, f));
    CHECK(!is_supported(VisionFormat::fp8, f));
    f.has_fp8 = true;
    CHECK(is_supported(VisionFormat::fp8, f));

    // the path rules
    Paths p;
    CHECK(is_supported(p, f));
    p.attn = AttnPath::cluster_reduce;
    CHECK(!is_supported(p, f));
    f.has_clusters = true;
    CHECK(is_supported(p, f));
    p = Paths{};
    p.gates_router = GatesRouterPath::coop_grid;
    CHECK(!is_supported(p, f));
    f.has_coop_launch = true;
    CHECK(is_supported(p, f));
    p = Paths{};
    p.moe_mma = MoeMmaPath::block_scaled_120a;
    CHECK(!is_supported(p, f));
    f.has_block_scaled_mma = true;
    CHECK(is_supported(p, f));
    p = Paths{};
    p.pdl = PdlMode::on;
    CHECK(!is_supported(p, f));
    f.has_pdl = true;
    CHECK(is_supported(p, f));
    p = Paths{};
    p.l2_hints = L2HintMode::evict_first;
    CHECK(!is_supported(p, f));
    f.has_l2_evict_first = true;
    CHECK(is_supported(p, f));
}

static void test_fit_ctx() {
    const ModelShape shape = make_shape();
    // int8: per block (16 tokens) per head: (2080 + 2080) bytes; 4 full visits, 8 heads
    const size_t block_bytes = 4 * 8 * (16 * 128 + 32) * 2;
    // a big budget: the cap wins
    CHECK(fit_ctx(64ull * k_gib, 1ull * k_gib, kv::Format::int8, 512000, shape) == 512000);
    // a small budget: the tokens that fit (10 blocks * 16 tokens)
    const int fitted = fit_ctx(block_bytes * 10, 0, kv::Format::int8, 512000, shape);
    CHECK(fitted == 160);
    // a budget with room to spare takes whole blocks
    const int fitted2 = fit_ctx(block_bytes * 17, 0, kv::Format::int8, 512000, shape);
    CHECK(fitted2 == 272);   // 17 blocks * 16 tokens
    // no room at all
    CHECK(fit_ctx(1000, 0, kv::Format::int8, 512000, shape) == 0);
    // a non-positive cap
    CHECK(fit_ctx(64ull * k_gib, 0, kv::Format::int8, 0, shape) == 0);
    // the sealed formats reserve the fixed (sink + window) bytes
    const int sealed = fit_ctx(64ull * k_gib, 0, kv::Format::seal2, 512000, shape);
    CHECK(sealed == 512000);
    const int sealed_small = fit_ctx(block_bytes * 10, 0, kv::Format::seal2, 512000, shape);
    CHECK(sealed_small < 160);   // the fixed bytes took their share
}

static void test_describe_and_names() {
    Precision p;
    p.dense = weights::DenseFormat::int8;
    p.w13_expert = weights::ExpertFormat::nvfp4;
    p.w2_expert = weights::ExpertFormat::nvfp4;
    p.kv = kv::Format::k8v4;
    const std::string s = describe(p);
    CHECK(s.find("dense=int8") != std::string::npos);
    CHECK(s.find("expert=nvfp4") != std::string::npos);
    CHECK(s.find("kv=k8v4") != std::string::npos);

    // a different w2 expert is spelled out
    p.w2_expert = weights::ExpertFormat::mxfp4;
    CHECK(describe(p).find("expert=nvfp4/mxfp4") != std::string::npos);

    CHECK(name_of(Preset::rtx_4090) == "4090");
    CHECK(ik2::gpu::parse("5090").value() == Preset::rtx_5090);
    CHECK(name_of(VisionFormat::int4) == "int4");
    CHECK(parse_vision("w4a8").value() == VisionFormat::int4);
}

static void test_cuda_version_format() {
    CHECK(format_cuda_version(12080) == "12.8");
    CHECK(format_cuda_version(13040) == "13.4");
    CHECK(format_cuda_version(0).empty());
    // the L2 hints reason chain
    Facts f;
    CHECK(l2_hints_off_reason(f).find("13.4") != std::string::npos);
    f.has_l2_hints_compiled = true;
    f.cc_major = 7; f.cc_minor = 5;
    CHECK(l2_hints_off_reason(f).find("sm_80") != std::string::npos);
    f.cc_major = 8; f.cc_minor = 9;
    f.cuda_runtime_version = 12080;
    CHECK(l2_hints_off_reason(f).find("13.4") != std::string::npos);
    f.cuda_runtime_version = 13040;
    f.cuda_driver_version = 12040;
    CHECK(l2_hints_off_reason(f) == "unsupported on this GPU/driver");
}

int main() {
    test_facts_pod();
    test_detect_preset();
    test_pick_presets();
    test_pick_overrides();
    test_is_supported();
    test_fit_ctx();
    test_describe_and_names();
    test_cuda_version_format();
    if (fails) { std::fprintf(stderr, "%d FAILURES\n", fails); return 1; }
    std::printf("ik2_gpu_test: all OK\n");
    return 0;
}
