// src/ik2/ik2_head_proj.hpp - THE HEAD'S PROJECTION: X [T][K] FP16 -> Y [T][N] F32.
//
// The head is the output matrix: 248320 rows of 2048 for Qwen4-35B-A3B.  As FP16 that is 970 MiB of VRAM
// which stays there for the whole run; the file carries it in Q6_K, which is 398 MiB.  The CHUNKED path
// keeps the quantized bytes where they are and dequantizes a STRIP of rows into a small FP16 buffer before
// each projection, so the head costs its file size plus a strip instead of its dequantized size.
//
// The rows of a strip begin on a block boundary: the row width is a multiple of the block's value count, so
// a row is a whole number of blocks and a strip is a whole number of rows of blocks.  That is what lets a
// strip be dequantized from an OFFSET into the head's bytes.
//
// This header is HOST-ONLY (no CUDA calls): it holds the head's two forms and the strip's geometry.  The
// projection itself is in src/ik2/ik2_head_proj.cu, because it needs cuBLAS.
#pragma once

#include <cstdint>
// The matrix-product handle, DECLARED and not included: a host-only test includes this header, and it has
// no CUDA toolkit.  A repeated typedef of the same type is legal in C++, so the real cublas_v2.h can still be
// included afterwards.
#if defined(__HIP_PLATFORM_AMD__)
#include <cublas_v2.h>
#else
typedef struct cublasContext* cublasHandle_t;
#endif

namespace ik2::head {

/// The head's two forms.  Exactly one of `fp16` and `quant` is set.
struct Head {
    const uint16_t* fp16 = nullptr;  ///< the whole head in FP16: rows x width
    const uint8_t* quant = nullptr;   ///< the head as the file carries it (quantized)
    int type = 0;                     ///< the type of `quant` (an ik2::k type id)
    int64_t rows = 0;                 ///< n_vocab
    int64_t width = 0;                ///< n_embd
    int64_t row_bytes = 0;            ///< the bytes of one row in `quant`
    uint16_t* strip = nullptr;         ///< the strip's FP16 buffer, `strip_rows` rows wide
    int64_t strip_rows = 0;           ///< the rows a strip holds

    /// Whether the head is in its quantized form (the chunked path).
    bool chunked() const { return quant != nullptr; }
    /// Whether the head is ready to project with.
    bool valid() const { return rows > 0 && width > 0 && (fp16 || (quant && strip && strip_rows > 0)); }
};

/// The strip's budget, in bytes (the size of the dequantized strip).
constexpr int64_t kStripBudgetBytes = 16 << 20;

/// The rows a strip holds for a head of `width` columns.
inline int64_t strip_rows_for(int64_t width) {
    if (width <= 0) return 0;
    const int64_t row_bytes = width * 2;  // FP16
    const int64_t rows = kStripBudgetBytes / row_bytes;
    return rows < 1 ? 1 : rows;
}

/// Y [T][N] (ldy) = X [T][K] FP16 . head^T, with the F32 sums cuBLAS makes.  `stream` is a cudaStream_t.
///
/// The whole head in FP16 is ONE call.  The quantized head is a STRIP at a time: the strip's rows are
/// dequantized and projected on their own, so the head never needs its dequantized size in VRAM.
void project(const Head& h, cublasHandle_t blas, const uint16_t* X, int T, float* Y, int64_t ldy, void* stream);

}  // namespace ik2::head
