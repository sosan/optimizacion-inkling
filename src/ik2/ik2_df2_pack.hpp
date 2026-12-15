// ik2_df2_pack.hpp - the DF2P v1 pack reader: the DFlash2 drafter's pre-packed weights.
//
// The pack (dflash2-q4_0-sel4.pack, 213 MiB) is a text index plus the raw tensor bytes:
//
//   "DF2P" u32 version=1 u32 index_len | index (index_len bytes, ASCII, '\n'-separated lines) | data
//
// The index's lines are either
//
//   cfg <key> <value>          a geometry field (hidden, layers, heads, kv_heads, head_dim, inter,
//                              window, rope_theta, eps, conv_kernel, block, top_k, conv_group, rank,
//                              mask_token, vocab, taps)
//   t <name> <dtype> <rows> <cols> <offset> <bytes>   a tensor at `offset` in the data plane
//
// The dtypes are f32, bf16, q8_0 (GGUF blocks) and q4_0 (GGUF blocks).  This header is HOST-ONLY: it
// parses the pack and validates its geometry, and it is the piece a host test can check without a GPU.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace ik2::df2 {

/// The pack's geometry: the draft model's shape and the target's tap layers.
struct Geometry {
    int hidden = 2560;        // the draft model's width (N)
    int layers = 5;           // the draft layers (L)
    int heads = 32;           // the query heads (NH)
    int kv_heads = 8;         // the K/V heads (NKV)
    int head_dim = 128;       // the head width (HD)
    int inter = 7680;         // the MLP's inner width (I)
    int window = 2048;        // the attention window (the ring's slots)
    int conv_kernel = 2;      // the causal conv's kernel (2, the only supported one)
    int block = 8;            // the speculative block's rows (the anchor + 7 masks)
    int top_k = 16;           // the selector's candidates per position
    int conv_group = 16;      // the conv's groups
    int rank = 256;           // the selector's codebook rank
    int mask_token = 0;       // the token the block's unfilled rows carry
    int64_t vocab = 0;        // the vocabulary the codebooks cover
    float rope_theta = 10000.0f;
    float eps = 1e-6f;
    std::vector<int> taps;    // the target's layers the draft model reads

    /// The conv's tap stride: two convolutions of two taps each, one tap per group.
    int conv_stride() const { return 4 * (hidden / conv_group); }
};

/// One tensor of the index.
struct Tensor {
    std::string name;
    std::string dtype;   // f32, bf16, q8_0 or q4_0
    int rows = 0;
    int cols = 0;
    uint64_t off = 0;    // the offset in the data plane
    uint64_t bytes = 0;
};

/// A parsed pack: the geometry, the tensor table and the file's path.
struct Pack {
    Geometry geo;
    std::vector<Tensor> tensors;
    std::string path;

    /// The tensor named `name`, or nullptr.
    const Tensor* find(const std::string& name) const;
    /// The data plane's size in bytes (the highest offset + its length).
    uint64_t data_bytes() const;
    /// The bytes a tensor of this dtype and shape occupies (0 for an unknown dtype).
    static uint64_t storage_bytes(const std::string& dtype, int rows, int cols);
};

/// The pack format's limits (the same ones the upstream reader enforces).
inline constexpr int kMaxLayers = 8;
inline constexpr int kRows = 8;         // the speculative block's rows
inline constexpr int kTopK = 16;        // the selector's candidates
inline constexpr int kRank = 256;       // the selector's codebook rank
inline constexpr int kHeadDim = 128;    // the head width
inline constexpr int kRing = 2064;      // the K/V ring's slots (the 2048 window + slack)

/// Parses the pack at `path`.  On failure `err` says why and the function returns false.  The reader
/// validates the geometry against the format's limits, so a pack that loads is one the drafter can run.
bool read_pack(const std::string& path, Pack& out, std::string& err);

/// Parses a pack that is already in memory (the index's bytes and the data plane's bytes).  The host
/// test uses it to check the reader without touching the filesystem.
bool parse(const uint8_t* file, size_t file_bytes, Pack& out, std::string& err);

}  // namespace ik2::df2
