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

// La variante multi-token, NAIVE PERO EN UN SOLO LANZAMIENTO.
//
// El header promete "one launch, the weight read once, every output bit-identical to its single-row
// call", y la version anterior (un lanzamiento por fila) incumplia la primera mitad.  Aqui cada hilo
// lleva UNA fila de salida y recorre las n_tok activaciones por dentro: el peso de la fila se lee una vez
// (queda en cache entre tokens) y el UNICO cambio respecto al kernel de una fila es donde se acumulan los
// terminos.
//
// BIT-IDENTICO, Y POR QUE: el kernel de una fila suma i = 0..n_in-1 en orden, en un solo hilo, en float.  Aqui
// cada token recorre los mismos i en el mismo orden, en el mismo hilo, con el mismo tipo - la suma parcial
// es la misma secuencia de sumas.  Cambiar el reparto (un warp por fila, una reduccion por arbol) SI
// cambiaria los ultimos bits, y por eso NO se hace: la exactitud bit a bit es el contrato, y el
// rendimiento se busca en el numero de lanzamientos, no en el orden de la suma.
//
// LA PARALELIDAD ES EL ANCHO DE SALIDA.  Con pocas filas de salida (el indexer del QSA tiene 128) el
// dispositivo queda ocioso; el motor lo resuelve con su kernel partido (bf16_gemv_split), que cambia el
// orden de la suma y por eso no es bit-identico.
__global__ void bf16_f32_mmvf_multi_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                            float* __restrict__ y, int n_in, int n_out, int n_tok, int64_t ldx,
                                            int64_t ldy) {
    const int o = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_out) return;
    const uint16_t* row = w + (size_t) o * n_in;
    for (int t = 0; t < n_tok; ++t) {
        const float* xt = x + (size_t) t * (size_t) ldx;
        float acc = 0.0f;
        for (int i = 0; i < n_in; ++i) acc += xt[i] * bf16_to_f32(row[i]);
        y[(size_t) t * (size_t) ldy + o] = acc;
    }
}

void bf16_gemv_fp32_mmvf_multi(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                               int64_t n_in, int64_t n_out, int n_tok, void* stream) {
    if (n_in <= 0 || n_out <= 0 || n_tok <= 0) return;
    const int threads = 256;
    const int blocks = (int) ((n_out + threads - 1) / threads);
    bf16_f32_mmvf_multi_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(x, w, y, (int) n_in, (int) n_out,
                                                                            n_tok, ldx, ldy);
}

}  // namespace strata::kernels
