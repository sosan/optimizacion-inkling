// ik2_gpu.cuh - GPU profile seam (port of seppia's gpu seam, DESIGN.md "5.1 GPU Profile", include/seppia/gpu.h +
// include/seppia/gpu_facts.h): the kernel-safe Facts, the dispatch Paths, Preset / Precision / CtxLimit, and the
// host math (pick(), is_supported(), fit_ctx(), describe()).  No CUDA calls, so tests/ik2_gpu_test.cpp builds
// without nvcc.  The device query read() lives in ik2_gpu_device.cu (the only file that needs a GPU).
//
// This port mirrors upstream's contract (gpu.h / gpu_facts.h) and its host implementation (src/gpu/profile.cpp).
// The engine keeps its own inline query and dispatch; this seam is the descriptor + policy that dispatch selects.
//
// The rules upstream encodes:
//   - is_supported(kv::Format): the format must not require hardware FP8 (spec().is_hw_fp8_required) unless the GPU
//     has FP8.
//   - the path rules: cluster_reduce attention / gates_router need multi-CTA clusters, coop_grid gates_router needs
//     cooperative launch, block_scaled_120a needs sm_120a, l2_hints=evict_first needs L2 evict-first, pdl=on needs
//     sm_90+.
//   - the presets: 3090 / 4090 / 5090 (detected by cc + VRAM + SM count) and auto_pick (by VRAM).
//   - fit_ctx(): the tokens that fit in the free VRAM once the fixed (sink + window) bytes and a margin are out.
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "ik2_kv.cuh"
#include "ik2_drafter.cuh"
#include "ik2_weights.cuh"

namespace ik2::gpu {

// The shape the profile math needs (upstream's ModelConfig, reduced).
struct ModelShape {
    int q_heads = 0;
    int kv_heads = 0;
    int head_dim = 0;
    int full_visits = 0;   // upstream's effective_full_visits()

    constexpr kv::Shape kv_shape() const noexcept { return kv::Shape{kv_heads, head_dim, full_visits}; }
};

// The device's facts (upstream's gpu::Facts): a kernel-safe POD.
struct Facts {
    std::array<char, 128> name{};
    int cc_major = 0;
    int cc_minor = 0;
    int sms = 0;
    int smem_per_sm_bytes = 0;
    int smem_block_bytes = 0;
    int smem_block_optin_bytes = 0;
    int sm_clock_khz = 0;
    int cuda_toolkit_version = 0;
    int cuda_runtime_version = 0;
    int cuda_driver_version = 0;
    std::size_t l2_bytes = 0;
    std::size_t vram_bytes = 0;
    std::size_t mem_bw_gbps = 0;
    bool has_fp8 = false;
    bool has_clusters = false;
    bool has_pdl = false;
    bool has_l2_hints_compiled = false;
    bool has_l2_evict_first = false;
    bool has_coop_launch = false;
    bool has_graph_conditionals = false;
    bool has_block_scaled_mma = false;

    constexpr int cc() const noexcept { return cc_major * 10 + cc_minor; }
};

// The dispatch paths (upstream's gpu::Paths).
enum class AttnPath : uint8_t { atomic_reduce, cluster_reduce };
enum class DenseM1Path : uint8_t { cuda_core, tensor_core };
enum class MoeDownPath : uint8_t { fused_persistent, split_k };
enum class MoeMmaPath : uint8_t { bf16_dequant, block_scaled_120a };
enum class PrefillGemmPath : uint8_t { heuristic, pinned_algo };
enum class SlidingPrefillPath : uint8_t { whole_chunk, split_1024_l2 };
enum class GatesRouterPath : uint8_t { coop_grid, non_coop, cluster_reduce };
enum class L2HintMode : uint8_t { off, evict_first };
enum class PdlMode : uint8_t { off, on };
enum class VisionFormat : uint8_t { auto_pick, bf16, fp8, int8, int4 };

struct Paths {
    AttnPath attn = AttnPath::atomic_reduce;
    DenseM1Path dense_m1 = DenseM1Path::cuda_core;
    MoeDownPath moe_down_nvfp4 = MoeDownPath::split_k;
    MoeDownPath moe_down_mxfp8 = MoeDownPath::fused_persistent;
    MoeMmaPath moe_mma = MoeMmaPath::bf16_dequant;
    PrefillGemmPath prefill_gemm = PrefillGemmPath::heuristic;
    SlidingPrefillPath sliding_prefill = SlidingPrefillPath::whole_chunk;
    GatesRouterPath gates_router = GatesRouterPath::non_coop;
    L2HintMode l2_hints = L2HintMode::off;
    PdlMode pdl = PdlMode::off;

    constexpr bool operator==(const Paths&) const noexcept = default;
};

static_assert(std::is_trivially_copyable_v<Facts>);
static_assert(std::is_trivially_copyable_v<Paths>);

// How well the preset is known (upstream's Support).
enum class Support : uint8_t { tested, untested };

// The GPU presets (upstream's Preset).
enum class Preset : uint8_t { auto_pick, rtx_3090, rtx_4090, rtx_5090, none };

inline constexpr std::array<std::pair<std::string_view, Preset>, 5> k_preset_names = {{
    {"auto", Preset::auto_pick},
    {"3090", Preset::rtx_3090},
    {"4090", Preset::rtx_4090},
    {"5090", Preset::rtx_5090},
    {"none", Preset::none},
}};

inline constexpr std::array<std::pair<std::string_view, VisionFormat>, 6> k_vision_format_names = {{
    {"auto", VisionFormat::auto_pick},
    {"bf16", VisionFormat::bf16},
    {"fp8", VisionFormat::fp8},
    {"int8", VisionFormat::int8},
    {"int4", VisionFormat::int4},
    {"w4a8", VisionFormat::int4},
}};

inline constexpr std::string_view name_of(Preset preset) noexcept {
    for (const auto& [name, entry] : k_preset_names) if (entry == preset) return name;
    return "unknown";
}
inline constexpr std::optional<Preset> parse(std::string_view s) noexcept {
    for (const auto& [name, entry] : k_preset_names) if (name == s) return entry;
    return std::nullopt;
}
inline constexpr std::string_view name_of(VisionFormat fmt) noexcept {
    for (const auto& [name, entry] : k_vision_format_names) if (entry == fmt) return name;
    return "unknown";
}
inline constexpr std::optional<VisionFormat> parse_vision(std::string_view s) noexcept {
    for (const auto& [name, entry] : k_vision_format_names) if (name == s) return entry;
    return std::nullopt;
}

enum class CtxMode : uint8_t { fixed, auto_fit };

struct CtxLimit {
    CtxMode mode = CtxMode::fixed;
    int tokens = 65536;

    constexpr bool operator==(const CtxLimit&) const noexcept = default;
};

struct PathOverrides {
    std::optional<AttnPath> attn;
    std::optional<DenseM1Path> dense_m1;
    std::optional<MoeDownPath> moe_down_nvfp4;
    std::optional<MoeDownPath> moe_down_mxfp8;
    std::optional<MoeMmaPath> moe_mma;
    std::optional<PrefillGemmPath> prefill_gemm;
    std::optional<SlidingPrefillPath> sliding_prefill;
    std::optional<GatesRouterPath> gates_router;
    std::optional<L2HintMode> l2_hints;
    std::optional<PdlMode> pdl;
};

struct Precision {
    weights::DenseFormat dense = weights::DenseFormat::bf16;
    weights::ExpertFormat w13_expert = weights::ExpertFormat::nvfp4;
    weights::ExpertFormat w2_expert = weights::ExpertFormat::nvfp4;
    kv::Format kv = kv::Format::int8;
    VisionFormat vision = VisionFormat::auto_pick;
    weights::Exl3DenseMode exl3_dense = weights::Exl3DenseMode::native;
    Paths paths{};

    constexpr bool operator==(const Precision&) const noexcept = default;
};

struct Overrides {
    std::optional<weights::DenseFormat> dense;
    std::optional<weights::DenseFormat> draft;
    std::optional<kv::Format> kv;
    std::optional<VisionFormat> vision;
    std::optional<weights::Exl3DenseMode> exl3_dense;
    std::optional<CtxLimit> ctx;
    std::optional<int> prefill_chunk_tokens;
    std::optional<drafter::Kind> drafter;
    std::optional<bool> is_embed_host;
    std::optional<bool> has_vision;
    PathOverrides paths{};
};

struct Profile {
    Support support = Support::untested;
    Precision precision{};
    CtxLimit ctx{};
    int prefill_chunk_tokens = 2048;
    drafter::Kind drafter = drafter::Kind::none;
    bool is_embed_host = false;
    bool has_vision = true;
};

// The device query (implemented in ik2_gpu_device.cu; it needs a GPU).
Facts read(int device_index = 0);

// ---- the host math (upstream's src/gpu/profile.cpp) ----

inline constexpr std::size_t k_gib = std::size_t{1} << 30;
inline constexpr int k_min_ctx_tokens = 16;

inline bool is_supported(kv::Format fmt, const Facts& facts) noexcept {
    return !kv::spec(fmt).is_hw_fp8_required || facts.has_fp8;
}
inline bool is_supported(weights::DenseFormat, const Facts&) noexcept { return true; }
inline bool is_supported(weights::ExpertFormat, const Facts&) noexcept { return true; }
inline bool is_supported(VisionFormat fmt, const Facts& facts) noexcept {
    if (fmt == VisionFormat::fp8) return facts.has_fp8;
    return true;
}

// The reason the paths are unsupported on this GPU (nullptr when they are fine).
inline const char* unsupported_path_reason(const Paths& paths, const Facts& facts) noexcept {
    if (paths.attn == AttnPath::cluster_reduce && !facts.has_clusters)
        return "gpu::pick: cluster_reduce attention requires multi-CTA clusters";
    if (paths.gates_router == GatesRouterPath::cluster_reduce && !facts.has_clusters)
        return "gpu::pick: cluster_reduce gates_router requires multi-CTA clusters";
    if (paths.gates_router == GatesRouterPath::coop_grid && !facts.has_coop_launch)
        return "gpu::pick: coop_grid gates_router requires cooperative launch";
    if (paths.moe_mma == MoeMmaPath::block_scaled_120a && !facts.has_block_scaled_mma)
        return "gpu::pick: block_scaled_120a requires sm_120a";
    if (paths.l2_hints == L2HintMode::evict_first && !facts.has_l2_evict_first)
        return "gpu::pick: l2_hints=evict_first is unsupported on this GPU/driver";
    if (paths.pdl == PdlMode::on && !facts.has_pdl)
        return "gpu::pick: pdl=on requires sm_90+";
    return nullptr;
}

inline bool is_supported(const Paths& paths, const Facts& facts) noexcept {
    return unsupported_path_reason(paths, facts) == nullptr;
}

inline std::string format_cuda_version(int version) {
    if (version <= 0) return {};
    return std::to_string(version / 1000) + "." + std::to_string((version % 1000) / 10);
}

inline std::string l2_hints_build_off_reason(int cuda_toolkit_version) {
    if (cuda_toolkit_version >= 13040) return "disabled at build time (SEPPIA_L2_HINTS=0)";
    if (cuda_toolkit_version <= 0) return "needs CUDA 13.4+ toolkit";
    return "built with CUDA " + format_cuda_version(cuda_toolkit_version) + ", needs 13.4+";
}

inline std::string l2_hints_off_reason(const Facts& facts) {
    if (facts.has_l2_evict_first) return "disabled by profile";
    if (!facts.has_l2_hints_compiled) return l2_hints_build_off_reason(facts.cuda_toolkit_version);
    if (facts.cc() < 80) return "requires sm_80+";
    if (facts.cuda_runtime_version < 13040) {
        return facts.cuda_runtime_version > 0
                   ? "runtime " + format_cuda_version(facts.cuda_runtime_version) + ", needs 13.4+"
                   : "runtime < 13.4";
    }
    if (facts.cuda_driver_version < 12040) {
        return facts.cuda_driver_version > 0
                   ? "driver " + format_cuda_version(facts.cuda_driver_version) + ", needs 12.4+"
                   : "driver < 12.4";
    }
    return "unsupported on this GPU/driver";
}

// The preset the GPU matches (upstream's detect_preset).
inline bool matches_rtx_3090(const Facts& f) noexcept {
    return f.cc() == 86 && f.vram_bytes >= 20 * k_gib && f.vram_bytes <= 28 * k_gib &&
           f.sms >= 78 && f.sms <= 86;
}
inline bool matches_rtx_4090(const Facts& f) noexcept {
    return f.cc() == 89 && f.vram_bytes >= 20 * k_gib && f.vram_bytes <= 28 * k_gib &&
           f.sms >= 120 && f.sms <= 136;
}
inline bool matches_rtx_5090(const Facts& f) noexcept {
    return f.cc() == 120 && f.vram_bytes >= 28 * k_gib && f.vram_bytes <= 36 * k_gib &&
           f.sms >= 160 && f.sms <= 180;
}

inline std::optional<Preset> detect_preset(const Facts& f) noexcept {
    if (matches_rtx_3090(f)) return Preset::rtx_3090;
    if (matches_rtx_4090(f)) return Preset::rtx_4090;
    if (matches_rtx_5090(f)) return Preset::rtx_5090;
    return std::nullopt;
}

// The bytes the 1024-token sliding-window split needs (upstream's slide_bias_1024_bytes).
inline constexpr std::size_t slide_bias_1024_bytes(const ModelShape& model) noexcept {
    return std::size_t{1024} * static_cast<std::size_t>(model.q_heads) * std::size_t{1024} *
           sizeof(uint16_t);
}

// The paths the GPU gets by default (upstream's default_paths).
inline Paths default_paths(const Facts& facts, const ModelShape& model) noexcept {
    Paths paths{};
    paths.attn = facts.has_clusters ? AttnPath::cluster_reduce : AttnPath::atomic_reduce;
    paths.dense_m1 = DenseM1Path::cuda_core;
    paths.moe_down_nvfp4 = (facts.has_clusters || facts.cc() >= 90)
                               ? MoeDownPath::fused_persistent
                               : MoeDownPath::split_k;
    paths.moe_down_mxfp8 = MoeDownPath::fused_persistent;
    paths.moe_mma = facts.has_block_scaled_mma ? MoeMmaPath::block_scaled_120a
                                               : MoeMmaPath::bf16_dequant;
    paths.prefill_gemm =
        (facts.cc() == 89) ? PrefillGemmPath::pinned_algo : PrefillGemmPath::heuristic;
    paths.sliding_prefill = (facts.l2_bytes >= slide_bias_1024_bytes(model))
                                ? SlidingPrefillPath::split_1024_l2
                                : SlidingPrefillPath::whole_chunk;
    paths.gates_router = GatesRouterPath::non_coop;
    paths.l2_hints = facts.has_l2_evict_first ? L2HintMode::evict_first : L2HintMode::off;
    paths.pdl = facts.has_pdl ? PdlMode::on : PdlMode::off;
    return paths;
}

// The profile a preset builds (upstream's build_preset).
inline Profile build_preset(const Facts& facts, Preset preset, Support support,
                             const ModelShape& model) noexcept {
    Profile p{};
    p.support = support;
    p.precision.w13_expert = weights::ExpertFormat::nvfp4;
    p.precision.w2_expert = weights::ExpertFormat::nvfp4;
    p.precision.vision = VisionFormat::auto_pick;

    if (preset == Preset::none) {
        p.precision.dense = weights::DenseFormat::bf16;
        p.precision.kv = facts.has_fp8 ? kv::Format::fp8 : kv::Format::int8;
        p.precision.paths.gates_router = GatesRouterPath::non_coop;
        p.precision.paths.l2_hints =
            facts.has_l2_evict_first ? L2HintMode::evict_first : L2HintMode::off;
        p.ctx = CtxLimit{CtxMode::fixed, 65536};
        p.prefill_chunk_tokens = 2048;
        p.drafter = drafter::Kind::none;
        p.is_embed_host = false;
        p.has_vision = true;
        return p;
    }

    p.precision.paths = default_paths(facts, model);

    switch (preset) {
        case Preset::rtx_3090:
            p.precision.dense = weights::DenseFormat::int8;
            p.precision.kv = kv::Format::k8v4;
            p.precision.paths.moe_down_nvfp4 = MoeDownPath::split_k;
            p.precision.paths.moe_down_mxfp8 = MoeDownPath::fused_persistent;
            p.precision.paths.prefill_gemm = PrefillGemmPath::heuristic;
            p.precision.paths.sliding_prefill = SlidingPrefillPath::whole_chunk;
            p.ctx = CtxLimit{CtxMode::auto_fit, 512000};
            p.prefill_chunk_tokens = 2048;
            p.drafter = drafter::Kind::dspark;
            p.is_embed_host = true;
            p.has_vision = false;
            break;

        case Preset::rtx_4090:
            p.precision.dense = weights::DenseFormat::int8;
            p.precision.kv = kv::Format::k8v4;
            p.precision.paths.moe_down_nvfp4 = MoeDownPath::split_k;
            p.precision.paths.moe_down_mxfp8 = MoeDownPath::split_k;
            p.precision.paths.prefill_gemm = PrefillGemmPath::pinned_algo;
            p.precision.paths.sliding_prefill = SlidingPrefillPath::split_1024_l2;
            p.ctx = CtxLimit{CtxMode::auto_fit, 512000};
            p.prefill_chunk_tokens = 2048;
            p.drafter = drafter::Kind::dspark;
            p.is_embed_host = true;
            p.has_vision = false;
            break;

        case Preset::rtx_5090:
            p.precision.dense = weights::DenseFormat::fp8;
            p.precision.kv = kv::Format::fp8;
            p.precision.paths.moe_down_nvfp4 = MoeDownPath::fused_persistent;
            p.precision.paths.moe_down_mxfp8 = MoeDownPath::fused_persistent;
            p.precision.paths.prefill_gemm = PrefillGemmPath::heuristic;
            p.precision.paths.sliding_prefill =
                (facts.l2_bytes == 0 || facts.l2_bytes >= slide_bias_1024_bytes(model))
                    ? SlidingPrefillPath::split_1024_l2
                    : SlidingPrefillPath::whole_chunk;
            p.ctx = CtxLimit{CtxMode::fixed, 262144};
            p.prefill_chunk_tokens = 3072;
            p.drafter = drafter::Kind::dspark;
            p.is_embed_host = false;
            p.has_vision = true;
            break;

        case Preset::auto_pick:
            if (facts.vram_bytes >= 30 * k_gib) {
                p.precision.dense =
                    facts.has_fp8 ? weights::DenseFormat::fp8 : weights::DenseFormat::bf16;
                p.precision.kv = facts.has_fp8 ? kv::Format::fp8 : kv::Format::int8;
                p.ctx = CtxLimit{CtxMode::fixed, 65536};
                p.prefill_chunk_tokens = 2048;
                p.drafter = drafter::Kind::dspark;
                p.is_embed_host = false;
                p.has_vision = true;
            } else {
                p.precision.dense = weights::DenseFormat::int8;
                p.precision.kv = kv::Format::k8v4;
                p.ctx = CtxLimit{CtxMode::auto_fit, 512000};
                p.prefill_chunk_tokens = 2048;
                p.drafter = drafter::Kind::dspark;
                p.is_embed_host = true;
                p.has_vision = false;
            }
            break;

        case Preset::none:
            break;
    }
    return p;
}

// pick(): the profile for a GPU + preset + overrides (upstream's pick()).  Throws std::invalid_argument when an
// override asks for something the GPU does not support (upstream's behaviour).
inline Profile pick(const Facts& facts, Preset preset, const Overrides& overrides = {},
                    const ModelShape& model = ModelShape{}) {
    Profile p{};
    if (preset == Preset::auto_pick) {
        if (const auto detected = detect_preset(facts)) {
            p = build_preset(facts, *detected, Support::tested, model);
        } else {
            p = build_preset(facts, Preset::auto_pick, Support::untested, model);
        }
    } else if (preset == Preset::none) {
        p = build_preset(facts, Preset::none, Support::untested, model);
    } else {
        const auto detected = detect_preset(facts);
        const Support sup = (detected && *detected == preset) ? Support::tested : Support::untested;
        p = build_preset(facts, preset, sup, model);
    }

    if (overrides.dense) {
        if (!is_supported(*overrides.dense, facts)) {
            throw std::invalid_argument("gpu::pick: unsupported dense format '" +
                                        std::string(weights::name_of(*overrides.dense)) + "'");
        }
        p.precision.dense = *overrides.dense;
    }
    if (overrides.kv) {
        if (!is_supported(*overrides.kv, facts)) {
            throw std::invalid_argument("gpu::pick: unsupported KV format '" +
                                        std::string(kv::name_of(*overrides.kv)) + "'");
        }
        p.precision.kv = *overrides.kv;
    }
    if (overrides.vision) {
        if (!is_supported(*overrides.vision, facts)) {
            throw std::invalid_argument("gpu::pick: unsupported vision format '" +
                                        std::string(name_of(*overrides.vision)) + "'");
        }
        p.precision.vision = *overrides.vision;
    }
    if (overrides.exl3_dense) p.precision.exl3_dense = *overrides.exl3_dense;
    if (overrides.ctx) {
        if (overrides.ctx->tokens < k_min_ctx_tokens) {
            throw std::invalid_argument("gpu::pick: ctx tokens must be >= 16");
        }
        p.ctx = *overrides.ctx;
    }
    if (overrides.prefill_chunk_tokens) {
        if (*overrides.prefill_chunk_tokens <= 0) {
            throw std::invalid_argument("gpu::pick: prefill_chunk_tokens must be positive");
        }
        p.prefill_chunk_tokens = *overrides.prefill_chunk_tokens;
    }
    if (overrides.drafter) p.drafter = *overrides.drafter;
    if (overrides.is_embed_host) p.is_embed_host = *overrides.is_embed_host;
    if (overrides.has_vision) p.has_vision = *overrides.has_vision;

    const PathOverrides& po = overrides.paths;
    if (po.attn) p.precision.paths.attn = *po.attn;
    if (po.dense_m1) p.precision.paths.dense_m1 = *po.dense_m1;
    if (po.moe_down_nvfp4) p.precision.paths.moe_down_nvfp4 = *po.moe_down_nvfp4;
    if (po.moe_down_mxfp8) p.precision.paths.moe_down_mxfp8 = *po.moe_down_mxfp8;
    if (po.moe_mma) p.precision.paths.moe_mma = *po.moe_mma;
    if (po.prefill_gemm) p.precision.paths.prefill_gemm = *po.prefill_gemm;
    if (po.sliding_prefill) p.precision.paths.sliding_prefill = *po.sliding_prefill;
    if (po.gates_router) p.precision.paths.gates_router = *po.gates_router;
    if (po.l2_hints) p.precision.paths.l2_hints = *po.l2_hints;
    if (po.pdl) p.precision.paths.pdl = *po.pdl;

    if (p.precision.paths.l2_hints == L2HintMode::evict_first && !facts.has_l2_evict_first) {
        throw std::invalid_argument("gpu::pick: l2_hints=evict_first is unsupported (" +
                                    l2_hints_off_reason(facts) + ")");
    }
    if (const char* err = unsupported_path_reason(p.precision.paths, facts)) {
        throw std::invalid_argument(err);
    }
    return p;
}

// fit_ctx(): the tokens of context that fit in the free VRAM (upstream's fit_ctx()).
inline int fit_ctx(std::size_t free_vram_bytes, std::size_t margin_bytes, kv::Format kv_fmt,
                   int cap_tokens = 512000, const ModelShape& model = ModelShape{}) noexcept {
    const kv::Shape shape = model.kv_shape();
    const std::size_t fixed = kv::fixed_bytes(kv_fmt, shape);
    if (cap_tokens <= 0 || free_vram_bytes <= margin_bytes + fixed) return 0;
    const std::size_t avail_bytes = free_vram_bytes - margin_bytes - fixed;
    const kv::Spec s = kv::spec(kv_fmt, model.head_dim);
    const std::size_t block_bytes = static_cast<std::size_t>(model.full_visits) *
                                    static_cast<std::size_t>(model.kv_heads) *
                                    (s.k_block_bytes + s.v_block_bytes + s.aux_block_bytes);
    if (block_bytes == 0 || s.block_tokens <= 0) return 0;

    const std::size_t max_blocks = avail_bytes / block_bytes;
    if (kv::blocks(kv_fmt, cap_tokens) <= max_blocks) return cap_tokens;

    const auto bt = static_cast<std::size_t>(s.block_tokens);
    const std::size_t cap_u = static_cast<std::size_t>(cap_tokens);
    const std::size_t max_tokens = max_blocks > cap_u / bt ? cap_u : max_blocks * bt;
    return static_cast<int>(max_tokens);
}

// describe(): the profile's precision, as the engine prints it (upstream's describe()).
inline std::string describe(const Precision& p) {
    std::string out = "dense=";
    out.append(weights::name_of(p.dense));
    out.append(" expert=");
    out.append(weights::name_of(p.w13_expert));
    if (p.w2_expert != p.w13_expert) {
        out.push_back('/');
        out.append(weights::name_of(p.w2_expert));
    }
    out.append(" kv=");
    out.append(kv::name_of(p.kv));
    if (p.w13_expert == weights::ExpertFormat::exl3 || p.dense == weights::DenseFormat::exl3 ||
        p.exl3_dense != weights::Exl3DenseMode::native) {
        out.append(" exl3_dense=");
        out.append(weights::name_of(p.exl3_dense));
    }
    if (p.paths.moe_mma == MoeMmaPath::block_scaled_120a) {
        out.append(" [sm120a]");
    }
    return out;
}

}  // namespace ik2::gpu
