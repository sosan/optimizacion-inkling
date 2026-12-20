// src/ik2/ik2_head_proj.cu - the head's projection, in its two forms.
//
// The whole head in FP16 is ONE cuBLAS call.  The quantized head is a STRIP at a time: the strip's rows are
// dequantized into a small FP16 buffer and projected on their own, so the head never needs its dequantized
// size in VRAM.  The strips write DISJOINT column ranges of the logits, so each one starts from zero.
#include <algorithm>

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "ik2_head_proj.hpp"
#include "ik2_kernels.cuh"

namespace ik2::head {

void project(const Head& h, cublasHandle_t blas, const uint16_t* X, int T, float* Y, int64_t ldy, void* stream) {
    cudaStream_t st = (cudaStream_t) stream;
    if (!h.valid()) return;
    if (!h.chunked()) {
        k::gemm16(blas, h.fp16, (int) h.rows, (int) h.width, X, T, Y, (int) ldy);
        return;
    }
    for (int64_t r = 0; r < h.rows; r += h.strip_rows) {
        const int64_t n = std::min(h.strip_rows, h.rows - r);
        // la franja arranca en un BLOQUE (la fila es un numero entero de bloques), asi que el puntero
        // fuente se puede desplazar sin desalignar la dequantizacion
        k::decode_f16(h.type, h.quant + r * h.row_bytes, (size_t) (n * h.width), h.strip, st);
        k::gemm16(blas, h.strip, (int) n, (int) h.width, X, T, Y + r, (int) ldy);
    }
}

}  // namespace ik2::head
