// src/ik2/ik2_qwen4_ple_table.hpp - the PLE's n-gram table: the rows the hash points at.
//
// The table is a GGUF with ONE tensor, `per_layer_token_embd.weight`: [head_dim, n_rows].  The GSQ-RCO files
// ship it as Q8_0 (the Strata pack's own table is IQ4_NL with 160-wide rows; this one is 128-wide, because
// `embedding_length_per_layer_input` says 128 in the model file).
//
// The table is NOT in the model file: the engine's own header says so ("THE TABLE IS NOT IN THE PACK"), and
// llama.cpp reads it from the model file only when it is there ("if the key group is absent every field stays
// zero").  So the table is optional, and without it the PLE contributes nothing.
//
// The rows are read straight out of the file's mapping: the file is 20 GiB and the gather touches sixteen
// rows per token (16 * 136 B = 2 KB), so it is latency and page faults, not bandwidth.  Nothing is copied
// into RAM up front: the OS keeps the touched pages, and the rest of the table stays on disk.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "strata/artifact/gguf_reader.hpp"

namespace ik2::qwen4 {

/// The n-gram table: a GGUF with a single `per_layer_token_embd.weight` tensor.
class PleTable {
public:
    PleTable() = default;
    ~PleTable() = default;
    PleTable(const PleTable&) = delete;
    PleTable& operator=(const PleTable&) = delete;

    /// Opens `path` and checks that it carries the table.  False and a message on anything else.
    bool open(const std::string& path, std::string& err);
    void close();
    bool is_open() const { return file_ != nullptr; }

    /// The rows the table holds.
    uint64_t rows() const { return rows_; }
    /// One row's width (the gathered embedding's dimension).
    int head_dim() const { return head_dim_; }
    /// The bytes one row takes in the file.
    uint64_t row_bytes() const { return row_bytes_; }

    /// Gathers `n_heads` rows into `out`, head-SLOWEST: row h's values land at
    /// `out[h*head_dim, (h+1)*head_dim)`.  That is `ggml_get_rows`' order, and it is what makes the result a
    /// plain n_embd-wide vector for the block that consumes it (n_heads * head_dim == n_embd).
    ///
    /// A row index at or past the table's end reads as zeros: llama.cpp's own gather leaves the rows of a
    /// missing key group alone, and the hash can point past the end on a table shorter than the metadata says.
    void gather(const uint32_t* rows, int n_heads, float* out) const;

private:
    std::unique_ptr<strata::GgufFile> file_;
    const strata::TensorInfo* tensor_ = nullptr;
    uint64_t rows_ = 0;
    int head_dim_ = 0;
    uint64_t row_bytes_ = 0;
    /// The tensor's type: 8 (Q8_0) or 30 (BF16).  The two tables the model repo ships have the SAME shape
    /// ([128, 160003584]) and differ only in the encoding; the Q8_0 one is half the size.
    int type_ = 0;
};

}   // namespace ik2::qwen4
