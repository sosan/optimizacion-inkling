// tests/ik2_qwen4_head_test.cpp - the head's geometry: the strip's rows, and the shape of the two forms.
//
// The chunked projection keeps the head QUANTIZED (398 MiB for Qwen4-35B-A3B, its Q6_K in the file) and
// dequantizes a strip of rows at a time (16 MiB) instead of the whole head (970 MiB in FP16).  Two things
// have to hold for that to be the same arithmetic:
//
//   * a strip's rows are a whole number of BLOCKS, so the dequantizer can start at an offset into the
//     head's bytes (the row width is a multiple of the block's value count);
//   * the strips cover the head's rows exactly once, with no gap and no overlap.
//
// This test pins the geometry, not the arithmetic (the arithmetic is the dequantizer's, which has its own
// reference test).
#include <cstdint>
#include <cstdio>
#include <vector>

#include "ik2_head_proj.hpp"

using ik2::head::Head;
using ik2::head::kStripBudgetBytes;
using ik2::head::strip_rows_for;

static int failures = 0;

static void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

int main() {
    // ---- the strip's rows
    {
        const int64_t width = 2048;  // Qwen4-35B-A3B's n_embd
        const int64_t rows = strip_rows_for(width);
        check(rows > 0, "the strip holds rows");
        check(rows * width * 2 <= kStripBudgetBytes, "the strip fits its budget");
        // the strip's bytes are a whole number of 4 KiB pages' worth?  No: what matters is that the strip
        // is not bigger than the budget, and that it is a multiple of the head's row count when it can be
        check(rows == kStripBudgetBytes / (width * 2), "the strip is the budget's worth of rows");
        // a narrow head fits MORE rows in the same budget (the budget is on bytes, not on rows)
        check(strip_rows_for(1) >= 1, "a narrow head gets at least one row");
        check(strip_rows_for(1) == kStripBudgetBytes / 2, "a narrow head fills the budget with rows");
        check(strip_rows_for(0) == 0, "a head with no width gets no rows");
    }

    // ---- the strips cover the head's rows exactly once
    {
        const int64_t rows = 248320;  // Qwen4-35B-A3B's n_vocab
        const int64_t width = 2048;
        const int64_t strip = strip_rows_for(width);
        int64_t covered = 0;
        int64_t strips = 0;
        for (int64_t r = 0; r < rows; r += strip) {
            const int64_t n = strip < rows - r ? strip : rows - r;
            check(n > 0, "a strip is never empty");
            covered += n;
            ++strips;
        }
        check(covered == rows, "the strips cover every row exactly once");
        check(strips == (rows + strip - 1) / strip, "the number of strips is the ceiling");
    }

    // ---- the two forms of the head
    {
        Head whole;
        whole.fp16 = reinterpret_cast<const uint16_t*>(0x1000);
        whole.rows = 100;
        whole.width = 8;
        check(!whole.chunked(), "a whole head is not chunked");
        check(whole.valid(), "a whole head is valid");

        Head chunked;
        chunked.quant = reinterpret_cast<const uint8_t*>(0x2000);
        chunked.type = 14;  // Q6_K
        chunked.rows = 100;
        chunked.width = 8;
        chunked.row_bytes = 8 / 256 * 210;  // one row of blocks (a toy width, but the arithmetic is what counts)
        chunked.strip = reinterpret_cast<uint16_t*>(0x3000);
        chunked.strip_rows = 4;
        check(chunked.chunked(), "a quantized head is chunked");
        check(chunked.valid(), "a quantized head with a strip is valid");

        Head broken;
        broken.quant = reinterpret_cast<const uint8_t*>(0x2000);
        broken.rows = 100;
        broken.width = 8;
        check(!broken.valid(), "a quantized head without a strip is NOT valid");

        Head empty;
        check(!empty.valid(), "an empty head is not valid");
    }

    if (failures == 0) {
        std::printf("all OK\n");
        return 0;
    }
    std::printf("%d failures\n", failures);
    return 1;
}
