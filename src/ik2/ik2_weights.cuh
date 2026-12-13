// ik2_weights.cuh - weight-format seam (port of seppia's weights seam, DESIGN.md "5.5 Weight Format & Container",
// include/seppia/weights.h): the storage taxonomy (Storage / DenseFormat / ExpertFormat / Container) and the
// host-side byte math (storage_bytes).  No CUDA calls, so tests/ik2_weights_test.cpp builds without nvcc.
//
// This port mirrors upstream's include/seppia/weights.h (the authoritative contract) and adds the IQ formats that
// timoncool/seppia adds on top of it (iq1_s, iq1_m, iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s).  The GEMM dispatch and
// the container readers stay in the engine; this seam is the descriptor that dispatch switches on.
//
// storage_bytes() follows upstream exactly: a row whose element count is not a multiple of the block's returns
// std::nullopt (it does NOT round up), and an overflowing size returns std::nullopt too.
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>
#include <utility>

namespace ik2::weights {

// The container the weights come from.
enum class Container : uint8_t { safetensors, gguf };

// The storage format of a tensor (upstream's Storage + the fork's IQ formats).
enum class Storage : uint8_t {
    f32,
    f16,
    bf16,
    fp8_e4m3,
    u8,
    i8,
    i16,
    i32,
    i64,
    q4_0,
    q5_0,
    q8_0,
    q4_k,
    q5_k,
    q6_k,
    iq4_nl,
    iq4_xs,
    mxfp4,
    nvfp4_ggml,
    // the IQ formats timoncool/seppia adds for the MoE experts
    iq1_s,
    iq1_m,
    iq2_xxs,
    iq2_xs,
    iq2_s,
    iq3_xxs,
    iq3_s,
};

// The dense (non-expert) formats the engine's GEMM dispatches on (upstream's DenseFormat).
enum class DenseFormat : uint8_t {
    bf16,
    fp8,
    int8,
    int4,
    q4_0,
    q5_0,
    q8_0,
    q4_k,
    q5_k,
    q6_k,
    iq4_nl,
    iq4_xs,
    mxfp4,
    exl3,
};

// The expert (MoE) formats (upstream's kernels::ExpertFormat).
enum class ExpertFormat : uint8_t {
    nvfp4,
    mxfp8,
    bf16,
    fp8,
    int8,
    q4_0,
    q5_0,
    q8_0,
    q4_k,
    q5_k,
    q6_k,
    iq4_nl,
    iq4_xs,
    mxfp4,
    exl3,
};

enum class Exl3DenseMode : uint8_t { native = 0, q8_0 = 1 };

// The names of the taxonomies (upstream's k_dense_names / k_expert_names / k_exl3_dense_names).
inline constexpr std::array<std::pair<std::string_view, Storage>, 26> k_storage_names = {{
    {"f32", Storage::f32}, {"f16", Storage::f16}, {"bf16", Storage::bf16},
    {"fp8_e4m3", Storage::fp8_e4m3}, {"u8", Storage::u8}, {"i8", Storage::i8},
    {"i16", Storage::i16}, {"i32", Storage::i32}, {"i64", Storage::i64},
    {"q4_0", Storage::q4_0}, {"q5_0", Storage::q5_0}, {"q8_0", Storage::q8_0},
    {"q4_k", Storage::q4_k}, {"q5_k", Storage::q5_k}, {"q6_k", Storage::q6_k},
    {"iq4_nl", Storage::iq4_nl}, {"iq4_xs", Storage::iq4_xs},
    {"mxfp4", Storage::mxfp4}, {"nvfp4_ggml", Storage::nvfp4_ggml},
    {"iq1_s", Storage::iq1_s}, {"iq1_m", Storage::iq1_m},
    {"iq2_xxs", Storage::iq2_xxs}, {"iq2_xs", Storage::iq2_xs}, {"iq2_s", Storage::iq2_s},
    {"iq3_xxs", Storage::iq3_xxs}, {"iq3_s", Storage::iq3_s},
}};

inline constexpr std::array<std::pair<std::string_view, DenseFormat>, 14> k_dense_names = {{
    {"bf16", DenseFormat::bf16}, {"fp8", DenseFormat::fp8}, {"int8", DenseFormat::int8},
    {"int4", DenseFormat::int4}, {"q4_0", DenseFormat::q4_0}, {"q5_0", DenseFormat::q5_0},
    {"q8_0", DenseFormat::q8_0}, {"q4_k", DenseFormat::q4_k}, {"q5_k", DenseFormat::q5_k},
    {"q6_k", DenseFormat::q6_k}, {"iq4_nl", DenseFormat::iq4_nl}, {"iq4_xs", DenseFormat::iq4_xs},
    {"mxfp4", DenseFormat::mxfp4}, {"exl3", DenseFormat::exl3},
}};

inline constexpr std::array<std::pair<std::string_view, ExpertFormat>, 15> k_expert_names = {{
    {"nvfp4", ExpertFormat::nvfp4}, {"mxfp8", ExpertFormat::mxfp8}, {"bf16", ExpertFormat::bf16},
    {"fp8", ExpertFormat::fp8}, {"int8", ExpertFormat::int8}, {"q4_0", ExpertFormat::q4_0},
    {"q5_0", ExpertFormat::q5_0}, {"q8_0", ExpertFormat::q8_0}, {"q4_k", ExpertFormat::q4_k},
    {"q5_k", ExpertFormat::q5_k}, {"q6_k", ExpertFormat::q6_k}, {"iq4_nl", ExpertFormat::iq4_nl},
    {"iq4_xs", ExpertFormat::iq4_xs}, {"mxfp4", ExpertFormat::mxfp4}, {"exl3", ExpertFormat::exl3},
}};

inline constexpr std::array<std::pair<std::string_view, Exl3DenseMode>, 2> k_exl3_dense_names = {{
    {"native", Exl3DenseMode::native}, {"q8_0", Exl3DenseMode::q8_0},
}};

inline constexpr std::string_view name_of(Storage s) noexcept {
    for (const auto& [name, entry] : k_storage_names) if (entry == s) return name;
    return "unknown";
}
inline constexpr std::string_view name_of(DenseFormat f) noexcept {
    for (const auto& [name, entry] : k_dense_names) if (entry == f) return name;
    return "unknown";
}
inline constexpr std::string_view name_of(ExpertFormat f) noexcept {
    for (const auto& [name, entry] : k_expert_names) if (entry == f) return name;
    return "unknown";
}
inline constexpr std::string_view name_of(Exl3DenseMode m) noexcept {
    for (const auto& [name, entry] : k_exl3_dense_names) if (entry == m) return name;
    return "unknown";
}

inline constexpr std::optional<Storage> parse_storage(std::string_view s) noexcept {
    for (const auto& [name, entry] : k_storage_names) if (name == s) return entry;
    return std::nullopt;
}
inline constexpr std::optional<DenseFormat> parse_dense(std::string_view s) noexcept {
    for (const auto& [name, entry] : k_dense_names) if (name == s) return entry;
    return std::nullopt;
}
inline constexpr std::optional<ExpertFormat> parse_expert(std::string_view s) noexcept {
    for (const auto& [name, entry] : k_expert_names) if (name == s) return entry;
    return std::nullopt;
}

// The block geometry of a storage type: the elements one block holds (qk) and the bytes one block takes.
// This is upstream's table, verbatim (the fork's IQ entries included).
struct BlockGeom {
    int    qk = 0;          // elements per block
    int    bytes = 0;       // bytes per block; 0 = not a block format
};

inline BlockGeom block_geom(Storage t) {
    switch (t) {
        case Storage::f32:        return {1, 4};
        case Storage::f16:        return {1, 2};
        case Storage::bf16:       return {1, 2};
        case Storage::fp8_e4m3:   return {1, 1};
        case Storage::u8:         return {1, 1};
        case Storage::i8:         return {1, 1};
        case Storage::i16:        return {1, 2};
        case Storage::i32:        return {1, 4};
        case Storage::i64:        return {1, 8};
        case Storage::q4_0:       return {32, 18};
        case Storage::q5_0:       return {32, 22};
        case Storage::q8_0:       return {32, 34};
        case Storage::q4_k:       return {256, 144};
        case Storage::q5_k:       return {256, 176};
        case Storage::q6_k:       return {256, 210};
        case Storage::iq4_nl:     return {32, 18};
        case Storage::iq4_xs:     return {256, 136};
        case Storage::mxfp4:      return {32, 17};
        case Storage::nvfp4_ggml: return {64, 36};
        case Storage::iq1_s:      return {256, 50};
        case Storage::iq1_m:      return {256, 56};
        case Storage::iq2_xxs:    return {256, 66};
        case Storage::iq2_xs:     return {256, 74};
        case Storage::iq2_s:      return {256, 82};
        case Storage::iq3_xxs:    return {256, 98};
        case Storage::iq3_s:      return {256, 110};
    }
    return {0, 0};
}

// storage_bytes(type, row_elems, rows): the bytes a (rows x row_elems) tensor takes in that format.
// Upstream's semantics, verbatim:
//   - a row_elems that is not a multiple of the block's -> nullopt (no rounding up);
//   - rows == 0 -> 0;
//   - a size that would overflow -> nullopt.
inline std::optional<std::size_t> storage_bytes(Storage type, std::size_t row_elems,
                                                 std::size_t rows = 1) noexcept {
    const BlockGeom g = block_geom(type);
    if (g.bytes == 0 || g.qk == 0) return std::nullopt;
    if ((row_elems % (std::size_t) g.qk) != 0) return std::nullopt;
    if (rows == 0) return std::size_t{0};
    const std::size_t blocks_per_row = row_elems / (std::size_t) g.qk;
    if (blocks_per_row > (std::numeric_limits<std::size_t>::max() / (std::size_t) g.bytes) / rows) {
        return std::nullopt;
    }
    return blocks_per_row * (std::size_t) g.bytes * rows;
}

// The engine's own ggml type ids (src/ik2/ik2_kernels.cuh:539) and their geometry, taken from the engine's
// block_values() / block_bytes() (src/ik2/ik2_kernels.cu:6420).  The engine is the authority for these: they are
// ggml's ids, not upstream's Storage enum.
enum EngineType : int {
    kF32   = 0,
    kQ8_0  = 8,
    kQ4_K  = 12,
    kQ5_K  = 13,
    kQ6_K  = 14,
    kIQ2_XXS = 16,
    kIQ2_XS  = 17,
    kIQ3_XXS = 18,
    kIQ1_S   = 19,
    kIQ2_S   = 22,
    kIQ4_XS  = 23,
    kMXFP4   = 39,
    kNVFP4   = 40,
    kQ2_0    = 42,
};

// The engine's block geometry: the values one block holds and the bytes it takes (0 = not a block format).
inline BlockGeom engine_block_geom(int type) {
    switch (type) {
        case kNVFP4:    return {64, 36};
        case kQ8_0:     return {32, 34};
        case kMXFP4:    return {32, 17};
        case kQ2_0:     return {64, 18};
        case kQ4_K:     return {256, 144};
        case kQ5_K:     return {256, 176};
        case kQ6_K:     return {256, 210};
        case kIQ2_XXS:  return {256, 66};
        case kIQ2_XS:   return {256, 74};
        case kIQ3_XXS:  return {256, 98};
        case kIQ1_S:    return {256, 50};
        case kIQ2_S:    return {256, 82};
        case kIQ4_XS:   return {256, 136};
        default:        return {0, 0};
    }
}

// A dense weight matrix (upstream's weights::Dense): the data plus its quantisation's scales / zeros / maps.
struct Dense {
    const void* data = nullptr;
    const void* scales = nullptr;
    const void* zeros = nullptr;
    const int32_t* row_map = nullptr;
    int rows = 0;
    int cols = 0;
    int group_elems = 0;
    DenseFormat format = DenseFormat::bf16;
    uint8_t exl3_bits = 0;
    uint8_t exl3_codebook = 0;
    uint8_t exl3_flags = 0;
    int layout = 0;              // upstream's DenseLayout: row_major = 0, s8tc_16x32 = 1
    const int32_t* strip_map = nullptr;
    int map_strips = 0;
};
static_assert(std::is_trivially_copyable_v<Dense>);

// The engine's ggml id -> upstream's Storage (so a GGUF tensor's type and the seam's taxonomy meet).
inline std::optional<Storage> storage_of_engine_type(int type) {
    switch (type) {
        case kQ8_0:     return Storage::q8_0;
        case kQ4_K:     return Storage::q4_k;
        case kQ5_K:     return Storage::q5_k;
        case kQ6_K:     return Storage::q6_k;
        case kIQ2_XXS:  return Storage::iq2_xxs;
        case kIQ2_XS:   return Storage::iq2_xs;
        case kIQ3_XXS:  return Storage::iq3_xxs;
        case kIQ1_S:    return Storage::iq1_s;
        case kIQ2_S:    return Storage::iq2_s;
        case kIQ4_XS:   return Storage::iq4_xs;
        case kMXFP4:    return Storage::mxfp4;
        case kNVFP4:    return Storage::nvfp4_ggml;
        default:        return std::nullopt;
    }
}

}  // namespace ik2::weights
