// bf16_gemv_fp32_mmvf: GEMV con activación en fp32 y pesos en bf16.
// Implementación naive (correctitud sobre rendimiento); el path fp32_mmvf del engine
// vive en engine/src/kernels/cuda/native_bf16.cu con dependencias de engine/include.
#include "strata/kernels/bf16_gemv.hpp"

#include <cuda_runtime.h>

namespace strata::kernels {
namespace {

__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    // bf16 = fp32 truncado a 16 bits (signo + 8 exp + 7 mantisa)
    uint32_t u = (uint32_t) h << 16;
    return __uint_as_float(u);
}

__global__ void bf16_f32_mmvf_naive_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                           float* __restrict__ y, int n_in, int n_out) {
    const int o = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_out) return;
    const uint16_t* row = w + (size_t) o * n_in;
    float acc = 0.0f;
    for (int i = 0; i < n_in; ++i)
        acc += x[i] * bf16_to_f32(row[i]);
    y[o] = acc;
}

}  // namespace

void bf16_gemv_fp32_mmvf(const float* x, const uint16_t* w, float* y,
                         int64_t n_in, int64_t n_out, void* stream) {
    if (n_in <= 0 || n_out <= 0) return;
    const int threads = 256;
    const int blocks = (int) ((n_out + threads - 1) / threads);
    cudaStream_t st = (cudaStream_t) stream;
    bf16_f32_mmvf_naive_kernel<<<blocks, threads, 0, st>>>(x, w, y, (int) n_in, (int) n_out);
}

// La variante multi-token, NAIVE: una llamada por fila.  Cada output es bit-identical a su propia llamada
// de una fila (el contrato del header), y el camino multi sólo se ejecuta con gr_set_native_mmvf(true) y
// n_tok > 1 - el decode de un token nunca la toma.  La implementación optimizada del engine vive en
// engine/src/kernels/cuda/native_bf16.cu con dependencias que no existen en este árbol.
void bf16_gemv_fp32_mmvf_multi(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                               int64_t n_in, int64_t n_out, int n_tok, void* stream) {
    for (int t = 0; t < n_tok; ++t)
        bf16_gemv_fp32_mmvf(x + (size_t) t * (size_t) ldx, w, y + (size_t) t * (size_t) ldy, n_in, n_out, stream);
}

}  // namespace strata::kernels
