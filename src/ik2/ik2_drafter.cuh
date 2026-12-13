// ik2_drafter.cuh - drafter seam (port of seppia's draft seam, DESIGN.md "5.4 Drafter", include/seppia/draft.h):
// the host-only contract - Kind, Mode, Settings, Proposal, SharedWeights, RoundBinding - with no CUDA calls, so
// tests/ik2_drafter_test.cpp builds without nvcc.  The device drafter (propose/advance/note_prompt) lives in the
// engine (src/ik2/ik2_draft.{hpp,cu}: ik2::draft::Drafter, the DSpark 3-layer drafter).
// This namespace is ik2::drafter (NOT ik2::draft) so it coexists with the engine's own drafter namespace.
//
// Contract (upstream's include/seppia/draft.h):
//   - Kind: none, dspark, dflash2, mtp, suffix, hybrid.
//   - Mode: distribution (accept per the target's probability), greedy_only (argmax matches accepted directly).
//   - Settings: min_confidence (0.8) + its "explicit" flag, the drafter's weights / shortlist / suffix-corpus
//     paths, max_tokens (7) + its "explicit" flag, and the weights' dense format.
//   - Proposal: the drafted tokens, their logits, their confidences, the device count, the logits stride, the
//     sparse (tree) proposal, and the tree spec; host_count == -1 means "the device decides".
//   - SharedWeights: the embed / unembed the drafter shares with the target model, the embed norm, the valid
//     vocab size and whether the embedding lives on the host.
//   - RoundBinding: the per-round binding of the verified widths and their device counters.
#pragma once
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <optional>
#include <string_view>
#include <utility>

#include "ik2_weights.cuh"

namespace ik2::drafter {

// Decimal parse (host-only helper; the engine reads IK2_DRAFT_WIDTH/ADAPT with atoi).
inline bool parse_int(const char* s, int& out) {
    if (!s) return false;
    int v = 0, sign = 1;
    const char* p = s;
    if (*p == '-' || *p == '+') { sign = (*p == '-') ? -1 : 1; ++p; }
    if (*p < '0' || *p > '9') return false;
    while (*p >= '0' && *p <= '9') { v = v * 10 + (*p - '0'); ++p; }
    if (*p != '\0') return false;   // trailing garbage: not a plain integer
    out = sign * v;
    return true;
}

// Which drafter produces proposals (upstream's Kind).
enum class Kind : uint8_t { none, dspark, dflash2, mtp, suffix, hybrid };

inline constexpr std::pair<std::string_view, Kind> k_kind_names[] = {
    {"none", Kind::none},
    {"dspark", Kind::dspark},
    {"dflash2", Kind::dflash2},
    {"mtp", Kind::mtp},
    {"suffix", Kind::suffix},
    {"hybrid", Kind::hybrid},
};

inline constexpr std::string_view name_of(Kind k) noexcept {
    for (const auto& [name, entry] : k_kind_names) if (entry == k) return name;
    return "unknown";
}

inline constexpr std::optional<Kind> parse(std::string_view s) noexcept {
    for (const auto& [name, entry] : k_kind_names) if (name == s) return entry;
    return std::nullopt;
}

// How proposals are accepted (upstream's Mode).
enum class Mode : uint8_t { distribution, greedy_only };

// Host-side settings (upstream's draft::Settings).
struct Settings {
    float min_confidence = 0.8f;
    bool min_confidence_explicit = false;
    std::optional<std::filesystem::path> weights_path;
    std::optional<std::filesystem::path> shortlist_path;
    std::optional<std::filesystem::path> suffix_corpus_path;
    int max_tokens = 7;
    bool max_tokens_explicit = false;
    weights::DenseFormat weight_format = weights::DenseFormat::bf16;
};

// The engine's block cap (src/ik2/ik2_main.cu kBlockMax).
inline constexpr int kBlockMax = 8;

// One speculative proposal (upstream's draft::Proposal).
struct Proposal {
    Mode mode = Mode::greedy_only;
    const int32_t* tokens_dev = nullptr;        // the drafted tokens (device)
    const float* logits_dev = nullptr;          // the drafter's logits for them (device)
    const float* confidences_dev = nullptr;     // the per-token confidences (device)
    const int32_t* count_dev = nullptr;         // device count of verified drafts; nullptr => max_tokens
    int logits_stride_elems = 0;                // stride between drafted positions' logits
    int max_tokens = 0;                         // capacity of tokens_dev
    int host_count = -1;                        // how many drafts this step proposes; -1 => the device decides
    const int32_t* sparse_ids_dev = nullptr;    // the sparse (tree) proposal's ids
    const float* sparse_probs_dev = nullptr;    // the sparse proposal's probabilities
    int sparse_stride_elems = 0;
    int sparse_k_elems = 0;
    const void* tree_spec_dev = nullptr;        // the tree spec (the device's tree drafters)
};

// The invariants a proposal must hold (the parts the DESIGN.md "5.4 Drafter" contract pins down):
//   - the logits stride is a multiple of 4 (16B-aligned) and covers max_tokens;
//   - host_count == -1 means "the device decides"; otherwise 0 <= host_count <= max_tokens;
//   - count_dev == nullptr means "count == max_tokens".
inline constexpr bool proposal_invariants_ok(const Proposal& p) {
    return p.max_tokens >= 0
        && p.host_count >= -1
        && (p.host_count < 0 || p.host_count <= p.max_tokens)
        && p.logits_stride_elems % 4 == 0
        && p.logits_stride_elems >= p.max_tokens;
}

// The weights the drafter shares with the target model (upstream's draft::SharedWeights).
struct SharedWeights {
    weights::Dense embed{};
    const float* embed_norm_dev = nullptr;
    weights::Dense unembed{};
    int valid_vocab_size = 0;
    bool embed_on_host = false;
};

// The per-round binding: the verified widths and the device counters the drafter writes (upstream's RoundBinding).
inline constexpr int k_max_round_widths = 4;

struct RoundBinding {
    const uint16_t* taps_bf16[k_max_round_widths] = {};
    int widths[k_max_round_widths] = {};
    int num_widths = 0;
    const int32_t* width_dev = nullptr;
    const int32_t* accepted_dev = nullptr;
    const int32_t* next_greedy_dev = nullptr;
    const int32_t* next_sampled_dev = nullptr;
};

// Capability of a kind on THIS build: only none is answerable host-only; the device drafters (dspark / dflash2 /
// mtp / suffix / hybrid) need the engine's device drafter (src/ik2/ik2_draft.cu) and, to run, a GPU.
inline bool kind_available_host(Kind k) { return k == Kind::none; }

// The seam factory (DESIGN.md "5.4 Drafter").  Returns nullptr for Kind::none (no drafter).  The device kinds
// return nullptr here too: the real drafter is the engine's ik2::draft::Drafter (load() in ik2_draft.hpp), which
// needs nvcc / a GPU; this seam's factory is the host-side decision point ("should the engine build a drafter?").
struct Drafter {
    Kind   kind = Kind::none;
    Mode   mode = Mode::greedy_only;
    bool   has_taps = true;              // taps: drafter context rows the target's forward records
    int    max_tokens = 0;
    int    width = 0;
    bool   adapt = true;
    SharedWeights shared;                // set by the engine before the first propose()
    uint64_t fingerprint_hash = 0;       // weights fingerprint (device-computed; 0 host-side)
};

// The seam factory (DESIGN.md "5.4 Drafter").  The kind is an argument (upstream's make(kind, settings, ...)).
// Returns nullptr for Kind::none (no drafter).  The device kinds return nullptr here too: the real drafter is the
// engine's ik2::draft::Drafter (load() in ik2_draft.hpp), which needs nvcc / a GPU; this seam's factory is the
// host-side decision point ("should the engine build a drafter?").
inline Drafter* make(Kind kind, const Settings& s) {
    if (kind == Kind::none) return nullptr;                  // no drafter
    if (!kind_available_host(kind)) return nullptr;          // device kinds: the engine's Drafter, not this seam
    Drafter* d = new Drafter();
    d->kind = kind; d->max_tokens = s.max_tokens;
    d->width = s.max_tokens < kBlockMax ? s.max_tokens : kBlockMax;
    d->adapt = true;
    return d;
}

// kind_from_env(): the drafter kind from IK2_DRAFT (dspark / dflash2 / mtp / suffix / hybrid); none if unset or
// unknown.  Upstream's draft::Settings carries no kind (it is an argument of make()).
template <class Lookup>
inline Kind kind_from_env(Lookup&& lookup) {
    if (const char* k = lookup("IK2_DRAFT")) {
        if (const auto kind = parse(k)) return *kind;
    }
    return Kind::none;
}

// settings_from_env(): the host-side settings from IK2_DRAFT_* (no CUDA).  max_tokens mirrors IK2_DRAFT_WIDTH
// (clamped [2, kBlockMax]); lookup(name) returns the value string or nullptr (the engine passes getenv; tests
// pass a table).
template <class Lookup>
inline Settings settings_from_env(Lookup&& lookup) {
    Settings s;
    if (const char* w = lookup("IK2_DRAFT_WIDTH")) {
        int v = 0;
        if (parse_int(w, v)) {
            s.max_tokens = (v < 2) ? 2 : (v > kBlockMax ? kBlockMax : v);
            s.max_tokens_explicit = true;
        }
    }
    return s;
}

// adapt_from_env(): the engine's step controller knob (IK2_DRAFT_ADAPT, on unless explicitly disabled).  Upstream's
// draft::Settings does not carry it (the engine reads the env directly), so it lives here on its own.
template <class Lookup>
inline bool adapt_from_env(Lookup&& lookup) {
    if (const char* a = lookup("IK2_DRAFT_ADAPT")) {
        int v = 0;
        if (parse_int(a, v)) return v != 0;
    }
    return true;
}

}  // namespace ik2::drafter
