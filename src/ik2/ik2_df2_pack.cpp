// src/ik2/ik2_df2_pack.cpp - the DF2P v1 pack reader (see ik2_df2_pack.hpp).
#include "ik2_df2_pack.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ik2::df2 {
namespace {

// The GGUF block sizes: q8_0 is 34 B per 32 values, q4_0 is 18 B per 32 values.
constexpr uint64_t kQ8_0Block = 34, kQ4_0Block = 18;
constexpr uint64_t kQ8_0Values = 32, kQ4_0Values = 32;

bool parse_int_list(const char* s, std::vector<int>& out) {
    out.clear();
    while (*s) {
        char* end = nullptr;
        const long v = std::strtol(s, &end, 10);
        if (end == s) return false;
        out.push_back((int) v);
        s = end;
        while (*s == ',' || *s == ' ') ++s;
    }
    return !out.empty();
}

}  // namespace

const Tensor* Pack::find(const std::string& name) const {
    for (const Tensor& t : tensors)
        if (t.name == name) return &t;
    return nullptr;
}

uint64_t Pack::data_bytes() const {
    uint64_t total = 0;
    for (const Tensor& t : tensors) total = total > t.off + t.bytes ? total : t.off + t.bytes;
    return total;
}

uint64_t Pack::storage_bytes(const std::string& dtype, int rows, int cols) {
    const uint64_t ne = (uint64_t) rows * (uint64_t) cols;
    if (dtype == "f32") return ne * 4;
    if (dtype == "bf16") return ne * 2;
    if (dtype == "q8_0") return ne / kQ8_0Values * kQ8_0Block;
    if (dtype == "q4_0") return ne / kQ4_0Values * kQ4_0Block;
    return 0;
}

bool parse(const uint8_t* file, size_t file_bytes, Pack& out, std::string& err) {
    if (file_bytes < 12) {
        err = "dflash2: the pack is shorter than its header";
        return false;
    }
    uint32_t hdr[3];
    std::memcpy(hdr, file, 12);
    if (std::memcmp(hdr, "DF2P", 4) != 0 || hdr[1] != 1) {
        err = "dflash2: not a DF2P v1 pack";
        return false;
    }
    const size_t index_len = hdr[2];
    if (12 + index_len > file_bytes) {
        err = "dflash2: the pack's index is cut short";
        return false;
    }
    const std::string index((const char*) file + 12, index_len);
    const uint64_t data_off = 12 + (uint64_t) index_len;

    Pack pack;
    Geometry& geo = pack.geo;
    int block = kRows, conv_kernel = 2, top_k = kTopK;
    for (size_t i = 0; i < index.size();) {
        const size_t j = index.find('\n', i);
        if (j == std::string::npos) break;
        const std::string line = index.substr(i, j - i);
        i = j + 1;
        char key[64], val[256];
        if (std::sscanf(line.c_str(), "cfg %63s %255s", key, val) == 2) {
            const std::string k = key;
            if (k == "hidden") geo.hidden = std::atoi(val);
            else if (k == "layers") geo.layers = std::atoi(val);
            else if (k == "heads") geo.heads = std::atoi(val);
            else if (k == "kv_heads") geo.kv_heads = std::atoi(val);
            else if (k == "head_dim") geo.head_dim = std::atoi(val);
            else if (k == "inter") geo.inter = std::atoi(val);
            else if (k == "window") geo.window = std::atoi(val);
            else if (k == "rope_theta") geo.rope_theta = (float) std::atof(val);
            else if (k == "eps") geo.eps = (float) std::atof(val);
            else if (k == "conv_kernel") conv_kernel = std::atoi(val);
            else if (k == "block") block = std::atoi(val);
            else if (k == "top_k") top_k = std::atoi(val);
            else if (k == "conv_group") geo.conv_group = std::atoi(val);
            else if (k == "rank") geo.rank = std::atoi(val);
            else if (k == "mask_token") geo.mask_token = std::atoi(val);
            else if (k == "vocab") geo.vocab = std::atoll(val);
            else if (k == "taps") {
                if (!parse_int_list(val, geo.taps)) {
                    err = "dflash2: the pack's tap list is malformed";
                    return false;
                }
            }
        } else {
            char name[256], dtype[64];
            long long rows = 0, cols = 0, off = 0, bytes = 0;
            if (std::sscanf(line.c_str(), "t %255s %63s %lld %lld %lld %lld", name, dtype, &rows, &cols, &off, &bytes) == 6) {
                if (rows < 1 || rows > INT32_MAX || cols < 1 || cols > INT32_MAX || off < 0 || (off % 16) != 0 || bytes <= 0) {
                    err = std::string("dflash2: invalid tensor dimensions or offset for ") + name;
                    return false;
                }
                Tensor t;
                t.name = name;
                t.dtype = dtype;
                t.rows = (int) rows;
                t.cols = (int) cols;
                t.off = (uint64_t) off;
                t.bytes = (uint64_t) bytes;
                pack.tensors.push_back(std::move(t));
            }
        }
    }

    // ---- the geometry the drafter can run
    const int group = geo.conv_group;
    std::vector<int> taps = geo.taps;
    std::sort(taps.begin(), taps.end());
    if (!taps.empty() && taps.front() < 0) {
        err = "dflash2: a target tap layer is negative";
        return false;
    }
    for (size_t i = 1; i < taps.size(); ++i) {
        if (taps[i] == taps[i - 1]) {
            err = "dflash2: the target tap layers must be distinct";
            return false;
        }
    }
    const int N = geo.hidden, L = geo.layers, NH = geo.heads, NKV = geo.kv_heads, HD = geo.head_dim;
    if (pack.tensors.empty() || geo.taps.empty() || L < 1 || L > kMaxLayers || HD != kHeadDim || NH < 4 || NH % 4 ||
        NKV < 1 || (NH / 4) % NKV || N < 512 || N > 3072 || N % 512 || geo.inter <= 0 || geo.inter % 512 ||
        group <= 0 || N % group || (4 * (N / group)) % 16 || geo.window < 1 || geo.window > kRing - 16 ||
        conv_kernel != 2 || block != kRows || top_k != kTopK || geo.rank != kRank || geo.vocab <= 0 ||
        geo.mask_token < 0 || geo.mask_token >= geo.vocab) {
        err = "dflash2: unsupported DF2P geometry (attention heads, 512-wide GEMM tiles, convolution, block, window or selector)";
        return false;
    }

    // ---- every tensor's storage size and shape
    for (const Tensor& t : pack.tensors) {
        const bool quant = t.dtype == "q4_0" || t.dtype == "q8_0";
        const bool codebook = t.name.find("_codebook") != std::string::npos;
        if (quant && !codebook && ((t.cols % 512) || (t.rows % 16))) {
            err = "dflash2: invalid tile shape for " + t.name;
            return false;
        }
        if (quant && (t.cols % 32)) {
            err = "dflash2: invalid tile shape for " + t.name;
            return false;
        }
        const uint64_t want = Pack::storage_bytes(t.dtype, t.rows, t.cols);
        if (want == 0 || t.bytes != want) {
            err = "dflash2: invalid storage size for " + t.name;
            return false;
        }
        if (data_off + t.off + t.bytes > file_bytes) {
            err = "dflash2: the pack is shorter than its index says (" + t.name + ")";
            return false;
        }
    }

    // ---- the shapes the drafter binds
    std::string shape_err;
    auto matrix = [&](const std::string& name, int rows, int cols) -> bool {
        const Tensor* t = pack.find(name);
        if (!t) { shape_err = "dflash2: the pack has no " + name; return false; }
        if (t->dtype != "q8_0" && t->dtype != "q4_0") { shape_err = "dflash2: " + name + " is not a quantized matrix"; return false; }
        if (t->rows != rows || t->cols != cols) {
            shape_err = "dflash2: " + name + " is " + std::to_string(t->rows) + "x" + std::to_string(t->cols) +
                        ", expected " + std::to_string(rows) + "x" + std::to_string(cols);
            return false;
        }
        return true;
    };
    auto vector = [&](const std::string& name, int elements) -> bool {
        const Tensor* t = pack.find(name);
        if (!t) { shape_err = "dflash2: the pack has no " + name; return false; }
        if (t->dtype != "f32") { shape_err = "dflash2: " + name + " is not a float vector"; return false; }
        if (t->rows * t->cols != elements) {
            shape_err = "dflash2: " + name + " holds " + std::to_string(t->rows * t->cols) + " values, expected " +
                        std::to_string(elements);
            return false;
        }
        return true;
    };
    const int stride = geo.conv_stride();
    bool shapes_ok = matrix("fc.weight", N, (int) geo.taps.size() * N) && vector("hidden_norm.weight", N) &&
                     vector("norm.weight", N);
    for (int l = 0; shapes_ok && l < L; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        for (const char* conv : {"attention_conv.", "mlp_conv."}) {
            shapes_ok = shapes_ok && matrix(p + conv + "kernel_projection.weight", stride, N) &&
                        vector(p + conv + "base_kernel", 4 * N);
        }
        shapes_ok = shapes_ok && vector(p + "input_layernorm.weight", N) &&
                    vector(p + "post_attention_layernorm.weight", N) &&
                    vector(p + "self_attn.q_norm.weight", HD) && vector(p + "self_attn.k_norm.weight", HD) &&
                    matrix(p + "self_attn.q_proj.weight", NH * HD, N) &&
                    matrix(p + "self_attn.k_proj.weight", NKV * HD, N) &&
                    matrix(p + "self_attn.v_proj.weight", NKV * HD, N) &&
                    matrix(p + "self_attn.o_proj.weight", N, NH * HD) && matrix(p + "mlp.gate_proj.weight", geo.inter, N) &&
                    matrix(p + "mlp.up_proj.weight", geo.inter, N) &&
                    matrix(p + "mlp.down_proj.weight", N, geo.inter);
    }
    shapes_ok = shapes_ok && matrix("candidate_selector.hidden_projection.weight", geo.rank, N);
    const Tensor* pred = pack.find("candidate_selector.predecessor_codebook");
    const Tensor* succ = pack.find("candidate_selector.successor_codebook");
    shapes_ok = shapes_ok && pred && succ && (pred->dtype == "bf16" || pred->dtype == "q4_0") &&
                pred->dtype == succ->dtype && pred->rows == geo.vocab && succ->rows == geo.vocab &&
                pred->cols == geo.rank && succ->cols == geo.rank;
    if (!shapes_ok) {
        err = shape_err.empty() ? "dflash2: the pack does not carry the tensors the drafter binds" : shape_err;
        return false;
    }

    out = std::move(pack);
    return true;
}

bool read_pack(const std::string& path, Pack& out, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "dflash2: cannot open " + path;
        return false;
    }
    struct Closer {
        std::FILE* f;
        ~Closer() { std::fclose(f); }
    } closer{f};
    std::fseek(f, 0, SEEK_END);
    const long size = std::ftell(f);
    if (size < 12) {
        err = "dflash2: the pack is shorter than its header";
        return false;
    }
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> bytes((size_t) size);
    if (std::fread(bytes.data(), 1, bytes.size(), f) != bytes.size()) {
        err = "dflash2: cannot read " + path;
        return false;
    }
    if (!parse(bytes.data(), bytes.size(), out, err)) return false;
    out.path = path;
    return true;
}

}  // namespace ik2::df2
