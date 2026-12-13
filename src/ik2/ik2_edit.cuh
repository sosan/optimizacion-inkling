// ik2_edit.cuh - activation-edit seam (port of seppia's edit seam, DESIGN.md "5.6 Activation Edits",
// include/seppia/{edit_visit,edit}.h): the steering / ablation control vectors, the per-visit plan and the
// host-side loader of the on-disk control files.  No CUDA calls, so tests/ik2_edit_test.cpp builds without nvcc.
//
// This is NOT the weight-patch format: the seam edits the model's ACTIVATIONS (steering vectors and ablations)
// during a forward pass.  Upstream's contract:
//   - AblationKind: none, plain, gated, detected.
//   - Visit: the per-visit POD the kernels read (the ablation pointers, the steering vector and its alpha).
//   - Kind: none, ablation, steer, combined.
//   - Settings: the ablation / steer paths, the steer scale, the extra control vectors and the layer range.
//   - Plan: what a load produced - the kind, a hash, and the attn / mlp visit lists.
//
// The on-disk schema (the DESIGN.md "On-disk --steer FILE schema"): a safetensors file with the optional tensors
//   attn_vecs  (F32/BF16 [n_layers, hidden]) + attn_alpha (F32[n_layers])
//   mlp_vecs   (F32/BF16 [n_layers, hidden]) + mlp_alpha (F32[n_layers])
// The effective alpha of a vector is file_alpha[v] * steer_scale; a zero alpha leaves the vector unset (nullptr),
// and a plan whose visits are all inactive normalizes its kind to Kind::none.
//
// The device part (the kernels that apply the visits) lives in the engine.
#pragma once
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace ik2::edit {

// The kinds of ablation upstream's kernels know (upstream's AblationKind).
enum class AblationKind : uint8_t { none, plain, gated, detected };

// What a single visit does (upstream's Visit): a kernel-safe POD the attention / MLP kernels read.
struct Visit {
    const float* ablation_dir = nullptr;
    const float* ablation_detector = nullptr;
    const float* ablation_params = nullptr;
    const float* steer_vec = nullptr;
    float steer_alpha = 0.0f;
    AblationKind ablation = AblationKind::none;

    constexpr bool has_ablation() const noexcept { return ablation != AblationKind::none; }
    constexpr bool has_steer() const noexcept { return steer_vec != nullptr && steer_alpha != 0.0f; }
    constexpr bool is_active() const noexcept { return has_ablation() || has_steer(); }
};

static_assert(std::is_trivially_copyable_v<Visit>);
static_assert(sizeof(Visit) <= 40);

// What a plan does overall (upstream's Kind).
enum class Kind : uint8_t { none, ablation, steer, combined };

inline constexpr std::pair<std::string_view, Kind> k_kind_names[] = {
    {"none", Kind::none}, {"ablation", Kind::ablation}, {"steer", Kind::steer}, {"combined", Kind::combined},
};

inline constexpr std::string_view name_of(Kind k) noexcept {
    for (const auto& [name, entry] : k_kind_names) if (entry == k) return name;
    return "unknown";
}

// One control vector's file and scale (upstream's ControlVector).
struct ControlVector {
    std::filesystem::path path;
    float scale = 1.0f;
};

// The host-side settings (upstream's edit::Settings).
struct Settings {
    std::optional<std::filesystem::path> ablation_path;
    std::optional<std::filesystem::path> steer_path;
    float steer_scale = 1.0f;
    std::vector<ControlVector> control_vectors;
    int control_layer_start = -1;
    int control_layer_end = -1;
};

// What a load produced (upstream's edit::Plan): the kind, a hash and the per-visit lists.
struct Plan {
    Kind kind = Kind::none;
    uint64_t hash = 0;
    std::vector<Visit> attn;
    std::vector<Visit> mlp;

    bool is_active() const noexcept { return kind != Kind::none; }

    Visit attn_at(int visit) const noexcept {
        return visit >= 0 && static_cast<size_t>(visit) < attn.size() ? attn[(size_t) visit] : Visit{};
    }

    Visit mlp_at(int visit) const noexcept {
        return visit >= 0 && static_cast<size_t>(visit) < mlp.size() ? mlp[(size_t) visit] : Visit{};
    }
};

// ---- the on-disk format: safetensors ----

// A tensor's metadata (the safetensors header's entry).
struct TensorInfo {
    std::string dtype;
    std::vector<int64_t> shape;
    size_t begin = 0;   // the data offsets, relative to the data blob
    size_t end = 0;
};

// A parsed safetensors file: the header's tensors plus the data blob.
struct SafeTensors {
    std::map<std::string, TensorInfo> tensors;
    std::vector<uint8_t> data;
};

// parse_safetensors(): read a safetensors file (8-byte little-endian header length + JSON header + data blob).
// Returns false when the file is malformed.  Only the fields the seam needs are parsed (dtype, shape,
// data_offsets); unknown keys are skipped.
inline bool parse_safetensors(const std::vector<uint8_t>& raw, SafeTensors& out) {
    if (raw.size() < 8) return false;
    uint64_t header_len = 0;
    for (int i = 0; i < 8; ++i) header_len |= (uint64_t) raw[(size_t) i] << (8 * i);
    if (header_len == 0 || 8 + header_len > raw.size()) return false;

    const std::string header(reinterpret_cast<const char*>(raw.data() + 8), (size_t) header_len);
    out.data.assign(raw.begin() + 8 + (ptrdiff_t) header_len, raw.end());

    // a tiny JSON scanner for the header: {"name": {...}, "__metadata__": {...}}
    size_t i = 0;
    auto skip_ws = [&] { while (i < header.size() && (header[i] == ' ' || header[i] == '\t' || header[i] == '\n' ||
                                                       header[i] == '\r')) ++i; };
    auto parse_string = [&](std::string& s) -> bool {
        if (i >= header.size() || header[i] != '"') return false;
        ++i;
        s.clear();
        while (i < header.size() && header[i] != '"') {
            if (header[i] == '\\' && i + 1 < header.size()) {   // a minimal escape
                ++i;
                switch (header[i]) {
                    case 'n': s.push_back('\n'); break;
                    case 't': s.push_back('\t'); break;
                    case 'r': s.push_back('\r'); break;
                    default: s.push_back(header[i]); break;
                }
            } else {
                s.push_back(header[i]);
            }
            ++i;
        }
        if (i >= header.size()) return false;
        ++i;   // the closing quote
        return true;
    };
    auto parse_ints = [&](std::vector<int64_t>& v) -> bool {
        if (i >= header.size() || header[i] != '[') return false;
        ++i;
        v.clear();
        skip_ws();
        while (i < header.size() && header[i] != ']') {
            if (header[i] == ',') { ++i; skip_ws(); continue; }
            int sign = 1;
            if (header[i] == '-') { sign = -1; ++i; }
            else if (header[i] == '+') { ++i; }
            if (i >= header.size() || header[i] < '0' || header[i] > '9') return false;
            int64_t x = 0;
            while (i < header.size() && header[i] >= '0' && header[i] <= '9') {
                x = x * 10 + (header[i] - '0');
                ++i;
            }
            v.push_back(sign * x);
            skip_ws();
        }
        if (i >= header.size()) return false;
        ++i;   // the ']'
        return true;
    };

    skip_ws();
    if (i >= header.size() || header[i] != '{') return false;
    ++i;
    skip_ws();
    if (i < header.size() && header[i] == '}') return true;   // an empty header

    while (i < header.size()) {
        skip_ws();
        if (i < header.size() && header[i] == '}') break;   // the header's closing brace
        std::string key;
        if (!parse_string(key)) return false;
        skip_ws();
        if (i >= header.size() || header[i] != ':') return false;
        ++i;
        skip_ws();
        if (i >= header.size()) return false;
        if (header[i] == '{') {
            // a tensor entry
            ++i;
            TensorInfo info;
            skip_ws();
            while (i < header.size() && header[i] != '}') {
                std::string field;
                if (!parse_string(field)) return false;
                skip_ws();
                if (i >= header.size() || header[i] != ':') return false;
                ++i;
                skip_ws();
                if (field == "dtype") {
                    std::string v;
                    if (!parse_string(v)) return false;
                    info.dtype = v;
                } else if (field == "shape") {
                    if (!parse_ints(info.shape)) return false;
                } else if (field == "data_offsets") {
                    std::vector<int64_t> offs;
                    if (!parse_ints(offs)) return false;
                    if (offs.size() != 2) return false;
                    info.begin = (size_t) offs[0];
                    info.end = (size_t) offs[1];
                } else {
                    // an unknown field: skip its value (a string, a number, an array or an object)
                    if (header[i] == '"') { std::string v; if (!parse_string(v)) return false; }
                    else if (header[i] == '[') { std::vector<int64_t> v; if (!parse_ints(v)) return false; }
                    else if (header[i] == '{') {
                        int depth = 0;
                        while (i < header.size()) {
                            if (header[i] == '{') ++depth;
                            else if (header[i] == '}') { --depth; if (depth == 0) { ++i; break; } }
                            ++i;
                        }
                    } else {
                        while (i < header.size() && header[i] != ',' && header[i] != '}') ++i;
                    }
                }
                skip_ws();
                if (i < header.size() && header[i] == ',') { ++i; skip_ws(); }
            }
            if (i >= header.size()) return false;
            ++i;   // the '}'
            out.tensors[key] = info;
        } else if (header[i] == '[') {
            std::vector<int64_t> v;
            if (!parse_ints(v)) return false;
        } else if (header[i] == '"') {
            std::string v;
            if (!parse_string(v)) return false;
        } else {
            while (i < header.size() && header[i] != ',' && header[i] != '}') ++i;
        }
        skip_ws();
        if (i < header.size() && header[i] == ',') { ++i; skip_ws(); }
    }
    return true;
}

// The dtype's element size (the seam only needs F32 and BF16; 0 for the others).
inline size_t dtype_size(std::string_view dtype) {
    if (dtype == "F32" || dtype == "F64") return 4;
    if (dtype == "BF16" || dtype == "F16") return 2;
    if (dtype == "I64" || dtype == "I32") return 4;
    if (dtype == "I16" || dtype == "I8" || dtype == "U8") return 1;
    return 0;
}

// The file's tensor as floats (F32 / BF16); false when the dtype is not supported or the shape is not 2D.
inline bool tensor_as_f32(const SafeTensors& st, const std::string& name, std::vector<float>& out,
                          std::vector<int64_t>* shape = nullptr) {
    auto it = st.tensors.find(name);
    if (it == st.tensors.end()) return false;
    const TensorInfo& info = it->second;
    if (info.shape.size() != 2) return false;
    const size_t esz = dtype_size(info.dtype);
    if (esz == 0) return false;
    const size_t rows = (size_t) info.shape[0], cols = (size_t) info.shape[1];
    if (info.end > st.data.size()) return false;
    if (info.end - info.begin < rows * cols * esz) return false;
    out.resize(rows * cols);
    const uint8_t* p = st.data.data() + info.begin;
    for (size_t i = 0; i < rows * cols; ++i) {
        if (info.dtype == "F32") {
            float v;
            std::memcpy(&v, p + i * 4, 4);
            out[i] = v;
        } else if (info.dtype == "BF16") {
            uint16_t raw;
            std::memcpy(&raw, p + i * 2, 2);
            // BF16 -> F32: the high 16 bits are the float's
            uint32_t bits = (uint32_t) raw << 16;
            float v;
            std::memcpy(&v, &bits, 4);
            out[i] = v;
        } else if (info.dtype == "F16") {
            uint16_t raw;
            std::memcpy(&raw, p + i * 2, 2);
            // IEEE half -> float
            const uint32_t sign = (uint32_t)(raw & 0x8000u) << 16;
            const uint32_t exp = (uint32_t)((raw >> 10) & 0x1fu);
            const uint32_t man = (uint32_t)(raw & 0x3ffu);
            uint32_t bits;
            if (exp == 0) {
                bits = sign | (man ? (((uint32_t) 127 - 15) << 23) | (man << 13) : 0);
            } else if (exp == 0x1fu) {
                bits = sign | 0x7f800000u | (man << 13);
            } else {
                bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
            }
            float v;
            std::memcpy(&v, &bits, 4);
            out[i] = v;
        } else {
            return false;
        }
    }
    if (shape) *shape = info.shape;
    return true;
}

// The file's tensor as floats when it is 1D (the alphas).
inline bool tensor_as_f32_1d(const SafeTensors& st, const std::string& name, std::vector<float>& out) {
    auto it = st.tensors.find(name);
    if (it == st.tensors.end()) return false;
    const TensorInfo& info = it->second;
    if (info.shape.size() != 1) return false;
    const size_t esz = dtype_size(info.dtype);
    if (esz == 0 || info.end > st.data.size()) return false;
    const size_t n = (size_t) info.shape[0];
    if (info.end - info.begin < n * esz) return false;
    out.resize(n);
    const uint8_t* p = st.data.data() + info.begin;
    for (size_t i = 0; i < n; ++i) {
        if (info.dtype == "F32") {
            float v;
            std::memcpy(&v, p + i * 4, 4);
            out[i] = v;
        } else if (info.dtype == "BF16") {
            uint16_t raw;
            std::memcpy(&raw, p + i * 2, 2);
            uint32_t bits = (uint32_t) raw << 16;
            float v;
            std::memcpy(&v, &bits, 4);
            out[i] = v;
        } else {
            return false;
        }
    }
    return true;
}

// The plan a steer / ablation file produces (host-only; the device keeps the vectors alive).
//
// The semantics (the DESIGN.md "On-disk --steer FILE schema"):
//   - the effective alpha of vector v is file_alpha[v] * steer_scale;
//   - a zero effective alpha leaves steer_vec unset (nullptr), so the visit is inactive;
//   - a plan whose visits are all inactive normalizes its kind to Kind::none.
struct LoadedPlan {
    Plan plan;
    // the vectors the plan's visits point at (the caller keeps them alive)
    std::vector<std::vector<float>> vectors;
};

// build_steer_plan(): the plan of a parsed steer file.
inline LoadedPlan build_steer_plan(const SafeTensors& st, const Settings& settings, uint64_t hash = 0) {
    LoadedPlan out;
    out.plan.hash = hash;

    std::vector<float> attn_vecs, attn_alpha, mlp_vecs, mlp_alpha;
    std::vector<int64_t> attn_shape, mlp_shape;
    const bool has_attn = tensor_as_f32(st, "attn_vecs", attn_vecs, &attn_shape);
    const bool has_attn_alpha = tensor_as_f32_1d(st, "attn_alpha", attn_alpha);
    const bool has_mlp = tensor_as_f32(st, "mlp_vecs", mlp_vecs, &mlp_shape);
    const bool has_mlp_alpha = tensor_as_f32_1d(st, "mlp_alpha", mlp_alpha);

    // the vectors are [n_layers, hidden] and the alphas are [n_layers]
    int64_t n_attn = has_attn ? attn_shape[0] : 0;
    int64_t n_mlp = has_mlp ? mlp_shape[0] : 0;
    if (has_attn && (!has_attn_alpha || (int64_t) attn_alpha.size() < n_attn)) n_attn = 0;
    if (has_mlp && (!has_mlp_alpha || (int64_t) mlp_alpha.size() < n_mlp)) n_mlp = 0;

    // the attn visits
    if (has_attn && has_attn_alpha && n_attn > 0) {
        const size_t cols = (size_t) attn_shape[1];
        for (int64_t v = 0; v < n_attn; ++v) {
            const float alpha = attn_alpha[(size_t) v] * settings.steer_scale;
            Visit visit;
            if (alpha != 0.0f) {
                out.vectors.push_back(std::vector<float>(
                    attn_vecs.begin() + (ptrdiff_t)(v * (int64_t) cols),
                    attn_vecs.begin() + (ptrdiff_t)((v + 1) * (int64_t) cols)));
                visit.steer_vec = out.vectors.back().data();
                visit.steer_alpha = alpha;
            }
            out.plan.attn.push_back(visit);
        }
    }
    // the mlp visits
    if (has_mlp && has_mlp_alpha && n_mlp > 0) {
        const size_t cols = (size_t) mlp_shape[1];
        for (int64_t v = 0; v < n_mlp; ++v) {
            const float alpha = mlp_alpha[(size_t) v] * settings.steer_scale;
            Visit visit;
            if (alpha != 0.0f) {
                out.vectors.push_back(std::vector<float>(
                    mlp_vecs.begin() + (ptrdiff_t)(v * (int64_t) cols),
                    mlp_vecs.begin() + (ptrdiff_t)((v + 1) * (int64_t) cols)));
                visit.steer_vec = out.vectors.back().data();
                visit.steer_alpha = alpha;
            }
            out.plan.mlp.push_back(visit);
        }
    }

    // the kind: steer if any visit is active; ablation comes from the ablation file (handled by the caller)
    bool any_steer = false;
    for (const Visit& v : out.plan.attn) if (v.has_steer()) any_steer = true;
    for (const Visit& v : out.plan.mlp) if (v.has_steer()) any_steer = true;
    out.plan.kind = any_steer ? Kind::steer : Kind::none;
    return out;
}

// load_steer_file(): read a steer file from disk and build its plan.
inline bool load_steer_file(const std::filesystem::path& path, const Settings& settings, LoadedPlan& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    SafeTensors st;
    if (!parse_safetensors(raw, st)) return false;
    out = build_steer_plan(st, settings);
    return true;
}

}  // namespace ik2::edit
