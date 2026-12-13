// ik2_kv.cuh - KV format seam (port of seppia's kv seam, DESIGN.md "5.2 KV Format", include/seppia/kv.h): the KV
// formats, their Spec (the byte math), the seal helpers and the CacheView.  No CUDA calls, so
// tests/ik2_kv_test.cpp builds without nvcc.
//
// This port mirrors upstream's include/seppia/kv.h (the authoritative contract).  The formats are the ones
// upstream's attention kernels implement: bf16 / fp8 / int8 / k8v4 / int4 / fp4 / tq4 / tq3 and the four SealKV
// ones (seal4 / seal42 / seal3 / seal2).  The engine's own KV formats (IK2_KV=f16/fp8/turbo6) stay in the engine;
// this seam is the descriptor the dispatch switches on.
//
// The byte math (upstream's spec()):
//   bf16   1 token/block   K = 2*d                V = 2*d                aux = 0
//   fp8    1 token/block   K = d                  V = d                  aux = 0
//   int8   16 tokens/block K = 16*d + 32         V = 16*d + 32          aux = 0
//   k8v4   16 tokens/block K = 16*d + 32         V = 8*d                aux = 0
//   fp4    16 tokens/block K = 9*d               V = 9*d                aux = 0
//   int4   16 tokens/block K = 8*d + 32          V = 8*d + 32           aux = 0
//   tq4    16 tokens/block K = 8*d + 32          V = 8*d + 32           aux = 0
//   tq3    16 tokens/block K = 6*d + 32          V = 6*d + 32           aux = 0
//   seal4  16 tokens/block K = 8*d + 32*h        V = 8*d + 32*h         aux = 144*h
//   seal42 16 tokens/block K = 8*d + 32*h        V = 4*d + 32*h         aux = 144*h
//   seal3  16 tokens/block K = 6*d + 32*h        V = 6*d + 32*h         aux = 144*h
//   seal2  16 tokens/block K = 4*d + 32*h        V = 4*d + 32*h         aux = 144*h
// where d = head_dim and h = head_dim / 128 (the number of 128-wide groups; 1 when head_dim < 128).
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>

namespace ik2::kv {

// The KV formats (upstream's Format).
enum class Format : uint8_t {
    bf16,
    fp8,
    int8,
    k8v4,
    int4,
    fp4,
    tq4,
    tq3,
    seal4,
    seal42,
    seal3,
    seal2,
};

inline constexpr std::array<std::pair<std::string_view, Format>, 12> k_format_names = {{
    {"bf16", Format::bf16},
    {"fp8", Format::fp8},
    {"int8", Format::int8},
    {"k8v4", Format::k8v4},
    {"int4", Format::int4},
    {"fp4", Format::fp4},
    {"tq4", Format::tq4},
    {"tq3", Format::tq3},
    {"seal4", Format::seal4},
    {"seal42", Format::seal42},
    {"seal3", Format::seal3},
    {"seal2", Format::seal2},
}};

inline constexpr int k_max_full_visits = 128;
inline constexpr int k_seal_sink_tokens = 128;
inline constexpr int k_seal_ring_tokens = 256;
inline constexpr int k_seal_eff_tail_tokens = 240;
inline constexpr int k_seal_distance_tokens = 208;
inline constexpr int k_seal_block_tokens = 16;

// The shape the byte math needs (upstream's ModelConfig, reduced to what the KV seam uses).
struct Shape {
    int kv_heads = 0;
    int head_dim = 0;
    int full_visits = 0;   // upstream's effective_full_visits()

    constexpr int groups() const noexcept { return head_dim >= 128 ? head_dim / 128 : 1; }
};

// The descriptor of a format: its flags and its per-block byte sizes (upstream's Spec).
struct Spec {
    Format format = Format::int8;
    bool is_low_bit = false;
    bool has_rotation = false;
    bool is_hw_fp8_required = false;
    int block_tokens = 1;
    std::size_t k_block_bytes = 0;
    std::size_t v_block_bytes = 0;
    std::size_t aux_block_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<Spec>);

// spec(fmt, head_dim): the format's descriptor at a given head dim (upstream's spec(), verbatim).
inline constexpr Spec spec(Format fmt, int head_dim = 128) noexcept {
    const std::size_t d = head_dim > 0 ? static_cast<std::size_t>(head_dim) : std::size_t{0};
    const std::size_t h = head_dim >= 128 ? static_cast<std::size_t>(head_dim / 128) : std::size_t{1};
    switch (fmt) {
        case Format::bf16:   return {fmt, false, false, false, 1,  2 * d,           2 * d,           0};
        case Format::fp8:    return {fmt, false, false, false, 1,  d,               d,               0};
        case Format::int8:   return {fmt, true,  true,  false, 16, 16 * d + 32,     16 * d + 32,     0};
        case Format::k8v4:   return {fmt, true,  true,  false, 16, 16 * d + 32,     8 * d,           0};
        case Format::fp4:    return {fmt, true,  true,  false, 16, 9 * d,           9 * d,           0};
        case Format::int4:   return {fmt, true,  true,  false, 16, 8 * d + 32,      8 * d + 32,      0};
        case Format::tq4:    return {fmt, true,  true,  false, 16, 8 * d + 32,      8 * d + 32,      0};
        case Format::tq3:    return {fmt, true,  true,  false, 16, 6 * d + 32,      6 * d + 32,      0};
        case Format::seal4:  return {fmt, true,  true,  false, 16, 8 * d + 32 * h,  8 * d + 32 * h,  144 * h};
        case Format::seal42: return {fmt, true,  true,  false, 16, 8 * d + 32 * h,  4 * d + 32 * h,  144 * h};
        case Format::seal3:  return {fmt, true,  true,  false, 16, 6 * d + 32 * h,  6 * d + 32 * h,  144 * h};
        case Format::seal2:  return {fmt, true,  true,  false, 16, 4 * d + 32 * h,  4 * d + 32 * h,  144 * h};
    }
    return Spec{fmt, false, false, false, 1, 0, 0, 0};
}

// Every format's bytes are a multiple of 16 (upstream's static_assert).
static_assert([]() constexpr noexcept {
    for (const auto& [name, fmt] : k_format_names) {
        (void)name;
        const Spec s = spec(fmt);
        if (s.block_tokens <= 0 || s.k_block_bytes % 16 != 0 ||
            s.v_block_bytes % 16 != 0 || s.aux_block_bytes % 16 != 0) {
            return false;
        }
    }
    return true;
}());

inline constexpr bool is_low_bit(Format fmt) noexcept { return spec(fmt).is_low_bit; }

// The sealed formats (SealKV): the ones with a sink / window / sealed-middle layout.
inline constexpr bool is_sealed(Format fmt) noexcept {
    return fmt == Format::seal4 || fmt == Format::seal42 ||
           fmt == Format::seal3 || fmt == Format::seal2;
}

// seal_boundary(tokens): where the sealed middle starts for a context of `tokens` tokens (upstream's).
inline constexpr int seal_boundary(int tokens) noexcept {
    if (tokens < k_seal_sink_tokens + k_seal_eff_tail_tokens) {
        return tokens < k_seal_sink_tokens ? (tokens > 0 ? tokens : 0) : k_seal_sink_tokens;
    }
    const int stage = ((tokens + k_seal_block_tokens - 1) / k_seal_block_tokens) * k_seal_block_tokens;
    return stage - k_seal_eff_tail_tokens;
}

// The bytes the sink (or the window) holds per full visit (upstream's seal_sink_visit_bytes / seal_win_visit_bytes).
inline constexpr std::size_t seal_sink_visit_bytes(const Shape& s) noexcept {
    return static_cast<std::size_t>(s.kv_heads) * k_seal_sink_tokens *
           static_cast<std::size_t>(s.head_dim) * sizeof(uint16_t);
}

inline constexpr std::size_t seal_win_visit_bytes(const Shape& s) noexcept {
    return static_cast<std::size_t>(s.kv_heads) * k_seal_ring_tokens *
           static_cast<std::size_t>(s.head_dim) * sizeof(uint16_t);
}

// The bytes that do not grow with the context: the sink + window per full visit (upstream's fixed_bytes).
inline constexpr std::size_t fixed_bytes(Format fmt, const Shape& s) noexcept {
    if (!is_sealed(fmt)) return 0;
    return static_cast<std::size_t>(s.full_visits) * 2 *
           (seal_sink_visit_bytes(s) + seal_win_visit_bytes(s));
}

// The blocks a context of `tokens` tokens takes (upstream's blocks()).
inline constexpr std::size_t blocks(Format fmt, int tokens) noexcept {
    if (tokens <= 0) return 0;
    const auto bt = static_cast<std::size_t>(spec(fmt).block_tokens);
    return (static_cast<std::size_t>(tokens) + bt - 1) / bt;
}

inline constexpr std::size_t k_bytes(Format fmt, int tokens, const Shape& s) noexcept {
    return blocks(fmt, tokens) * static_cast<std::size_t>(s.kv_heads) *
           spec(fmt, s.head_dim).k_block_bytes;
}

inline constexpr std::size_t v_bytes(Format fmt, int tokens, const Shape& s) noexcept {
    return blocks(fmt, tokens) * static_cast<std::size_t>(s.kv_heads) *
           spec(fmt, s.head_dim).v_block_bytes;
}

inline constexpr std::size_t aux_bytes(Format fmt, int tokens, const Shape& s) noexcept {
    return blocks(fmt, tokens) * static_cast<std::size_t>(s.kv_heads) *
           spec(fmt, s.head_dim).aux_block_bytes;
}

// The bytes one full visit of a context takes (upstream's visit_bytes).
inline constexpr std::size_t visit_bytes(Format fmt, int tokens, const Shape& s) noexcept {
    return k_bytes(fmt, tokens, s) + v_bytes(fmt, tokens, s) + aux_bytes(fmt, tokens, s);
}

// The bytes the whole cache takes (upstream's total_bytes).
inline constexpr std::size_t total_bytes(Format fmt, int tokens, const Shape& s) noexcept {
    return static_cast<std::size_t>(s.full_visits) * visit_bytes(fmt, tokens, s);
}

// The cache's layout (upstream's CacheView).
struct CacheView {
    void* k[k_max_full_visits]{};
    void* v[k_max_full_visits]{};
    void* aux[k_max_full_visits]{};
    void* k_sink[k_max_full_visits]{};
    void* v_sink[k_max_full_visits]{};
    void* k_win[k_max_full_visits]{};
    void* v_win[k_max_full_visits]{};
    int full_visits = 0;
    int capacity_tokens = 0;
    Format format = Format::int8;
};
static_assert(std::is_trivially_copyable_v<CacheView>);

inline constexpr std::string_view name_of(Format fmt) noexcept {
    for (const auto& [name, entry] : k_format_names) if (entry == fmt) return name;
    return "unknown";
}

inline constexpr std::optional<Format> parse(std::string_view s) noexcept {
    for (const auto& [name, entry] : k_format_names) if (name == s) return entry;
    return std::nullopt;
}

}  // namespace ik2::kv
