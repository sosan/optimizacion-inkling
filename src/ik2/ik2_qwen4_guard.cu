// src/ik2/ik2_qwen4_guard.cu - el kernel del sesgo sobre los logits.
//
// EL SESGO SE APLICA DESPUES DE LA CABEZA Y ANTES DEL MUESTREO.  Es un vector del tamano del vocabulario
// (248320 floats, casi 1 MiB) que se recorre entero una vez por token generado: son 248320 sumas, que es
// NADA al lado de la cabeza (una multiplicacion de 2048 por 248320).  Por eso no hace falta un kernel
// complicado: uno que sume, y ya.
//
// LA ESTRUCTURA DE LA FILA.  Los logits de un lote son [rows][vocab] con el paso de la fila = vocab (el
// mismo que usa la cabeza: `head::project` escribe Y [T][N] con ldy = N).  El kernel recibe el paso, para
// que la misma funcion valga para una fila (la del decode) y para el lote entero.
#include "ik2_qwen4_guard.cuh"

#include <cuda_runtime.h>

namespace ik2::qwen4 {

namespace {

constexpr int kBiasThreads = 256;
// el tope de bloques: el bucle del kernel da la vuelta, asi que no hace falta uno por elemento
constexpr int kBiasMaxBlocks = 1024;

__global__ void add_bias_kernel(float* __restrict__ logits, int vocab, int64_t stride,
                                const float* __restrict__ bias) {
    float* row = logits + (int64_t) blockIdx.y * stride;
    const int step = (int) gridDim.x * kBiasThreads;
    for (int i = (int) blockIdx.x * kBiasThreads + (int) threadIdx.x; i < vocab; i += step) {
        const float b = __ldg(bias + i);
        // el sesgo cero es el caso normal: no se escribe nada, y la fila no cambia
        if (b != 0.0f) row[i] += b;
    }
}

}  // namespace

void guard_add_bias(const float* bias, int vocab, float* logits, int rows, int64_t stride, void* stream) {
    if (!bias || !logits || vocab <= 0 || rows <= 0) return;
    const int blocks = (vocab + kBiasThreads - 1) / kBiasThreads;
    const int grid = blocks < kBiasMaxBlocks ? blocks : kBiasMaxBlocks;
    add_bias_kernel<<<dim3((unsigned) grid, (unsigned) rows), kBiasThreads, 0, (cudaStream_t) stream>>>(
        logits, vocab, stride, bias);
}

}  // namespace ik2::qwen4
