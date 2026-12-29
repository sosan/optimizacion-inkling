// src/ik2/ik2_qwen4_int8.cu - EL CAMINO INT8 DE LOS EXPERTOS: los kernels.
//
// LA GEOMETRIA DE UN WARP POR SALIDA.
//
// La matriz del experto es [n_out][K], con K multiple de 256 (2048 para gate y up, 512 para down).  Cada
// fila son K/256 super-bloques de 256 pesos, y cada super-bloque son ocho sub-bloques de 32 (que es lo que
// se decodifica de una vez).
//
// Un warp lleva UNA salida (una fila de la matriz): carga la fila entera en memoria compartida (la carga es
// coalesced: los 32 bytes de un lane van seguidos), y luego cada lane descodifica los sub-bloques que le
// tocan (K/32 sub-bloques repartidos entre 32 lanes) y los multiplica con TODAS las filas de la activacion.
// Al final los lanes se reducen con un shuffle (un arbol fijo: el resultado NO depende del orden de los
// shaders).
//
// POR QUE COMPARTIDA Y NO DIRECTO.  Los bytes de un sub-bloque estan separados por ocho bytes (los del
// sub-bloque siguiente), asi que leerlos directo del global seria una lectura dispersa: 32 bytes utiles
// por cada sector de 32, con cuatro veces de trafico de mas.  En compartida, la lectura es una vez por fila
// y el resto sale de la compartida.
//
// POR QUE UN WARP Y NO UN BLOQUE ENTERO.  El sub-bloque se decodifica entero (sus 32 pesos), y un bloque
// entero tendria que repartirse los sub-bloques de una fila entre mas threads, con la reduccion por
// sub-bloque en vez de por fila.  El warp hace la fila entera y su reduccion es un shuffle.
#include "ik2_qwen4_int8.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstring>

#include "ik2_block_geom.hpp"
#include "ik2_iq_decode.hpp"

namespace ik2::qwen4 {

namespace {

/// Los warps de un bloque: cada uno lleva una salida.
constexpr int kWarps = 8;
/// Las filas que un lane lleva en los registros (los acumuladores).  El grupo de un experto puede ser
/// mas grande, y entonces se repite la vuelta con las siguientes filas (descodificando otra vez: el
/// caso de un grupo grande es raro).
constexpr int kRowsMax = 16;

// ---- LA CUANTIZACION DE LA ACTIVACION.
//
// UNA FILA POR BLOQUE.  El maximo absoluto de la fila decide la escala, y la escala es una POTENCIA DE
// DOS: el producto por ella es exacto (solo cambia el exponente), de modo que el unico error del camino
// int8 es el redondeo al entero.
__global__ void quant_rows_i8_kernel(const uint16_t* __restrict__ x, int8_t* __restrict__ xq,
                                      float* __restrict__ xscale, int M, int K) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const uint16_t* row = x + (size_t) t * (size_t) K;
    int8_t* qrow = xq + (size_t) t * (size_t) K;

    // el maximo absoluto de la fila
    float mx = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) mx = fmaxf(mx, fabsf(__half2float(row[k])));

    // la reduccion del bloque
    __shared__ float sred[kWarps];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xFFFFFFFFu, mx, off));
    if (lane == 0) sred[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (int) (blockDim.x >> 5)) ? sred[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
        if (lane == 0) sred[0] = v;
    }
    __syncthreads();
    const float mx_all = sred[0];

    // LA ESCALA.  El maximo de la fila dividido entre 127: el valor mayor cae justo en 127 y se usan los
    // ocho bits.  Una escala en potencia de dos (que hacia el producto exacto) deja el maximo en [64, 128) y
    // llega a desperdiciar un bit entero: el error de la cuantizacion se duplica.
    //
    // La fila de ceros es el caso degenerado: escala 1 y activacion de ceros (el producto sale cero, que es
    // lo que toca).
    const float inv = (mx_all > 0.0f) ? (127.0f / mx_all) : 0.0f;
    const float scale = (mx_all > 0.0f) ? (mx_all / 127.0f) : 1.0f;
    if (threadIdx.x == 0) xscale[t] = scale;

    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        int q = __float2int_rn(__half2float(row[k]) * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        qrow[k] = (int8_t) q;
    }
}

// ---- LA MULTIPLICACION.
//
// UN WARP POR SALIDA.  La plantilla es el TIPO (el grid y la escala son distintos en cada uno) y el
// `kBlkBytes` son los bytes de un super-bloque.
template <int kFmt, int kBlkBytes>
__global__ void iq8_gemm_kernel(const uint8_t* __restrict__ W, int row_bytes, int n_out,
                                const int8_t* __restrict__ xq, const float* __restrict__ xscale, int M, int K,
                                float* __restrict__ out) {
    // la fila de pesos de esta salida, en sus bytes.  CADA WARP TIENE LA SUYA: el bloque entero comparte
    // la memoria, pero las filas son de warps distintos (y la de un warp no puede pisar la de otro).
    extern __shared__ uint8_t smem[];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    uint8_t* srow = smem + (size_t) warp * (size_t) row_bytes;
    const int j = blockIdx.x * kWarps + warp;
    const bool active = (j < n_out);

    // la carga coalesced de la fila.  LOS WARPS INACTIVOS NO SE VAN: el `__syncthreads` de abajo cuenta
    // los que llegaron, y si uno se va antes la barrera es indefinida.
    if (active) {
        const uint8_t* row = W + (size_t) j * (size_t) row_bytes;
        for (int i = lane; i < row_bytes; i += 32) srow[i] = row[i];
    }
    __syncthreads();
    if (!active) return;

    const int n_sub = K / 32;   // los sub-bloques de la fila
    float acc[kRowsMax];
    for (int t0 = 0; t0 < M; t0 += kRowsMax) {
        const int rows = (M - t0 < kRowsMax) ? (M - t0) : kRowsMax;
        for (int i = 0; i < kRowsMax; ++i) acc[i] = 0.0f;

        for (int s = lane; s < n_sub; s += 32) {
            // el sub-bloque `s`: el super-bloque `s/8` y el sub-bloque `s%8` de dentro
            const int sb = s >> 3, ib = s & 7;
            const uint8_t* blk = srow + (size_t) sb * (size_t) kBlkBytes;
            uint32_t w[8];
            float wscale = 0.0f;
            if (kFmt == k::kIQ2_XXS)
                k::iq2xxs_sub32_i8(blk, ib, w, wscale);
            else
                k::iq3s_sub32_i8(blk, ib, w, wscale);

            for (int t = 0; t < rows; ++t) {
                const int8_t* xrow = xq + (size_t) (t0 + t) * (size_t) K + (size_t) s * 32;
                int dot = 0;
                for (int u = 0; u < 8; ++u) {
                    int xw;
                    std::memcpy(&xw, xrow + 4 * u, 4);
                    dot = __dp4a((int) w[u], xw, dot);
                }
                acc[t] += wscale * (float) dot;
            }
        }

        // la reduccion del warp: un arbol fijo (mismo resultado en cada ejecucion)
        for (int t = 0; t < rows; ++t) {
            float v = acc[t];
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) out[(size_t) (t0 + t) * (size_t) n_out + (size_t) j] = v * xscale[t0 + t];
        }
    }
}

}  // namespace

void quant_rows_i8(const uint16_t* x, int8_t* xq, float* xscale, int M, int K, void* stream) {
    if (!x || !xq || !xscale || M <= 0 || K <= 0) return;
    const int threads = K >= 256 ? 256 : ((K + 31) / 32) * 32;
    quant_rows_i8_kernel<<<M, threads, 0, (cudaStream_t) stream>>>(x, xq, xscale, M, K);
}

void iq8_gemm(const uint8_t* W, uint64_t row_bytes, uint32_t type, int n_out, const int8_t* xq,
              const float* xscale, int M, int K, float* out, void* stream) {
    if (!W || !xq || !xscale || !out || n_out <= 0 || M <= 0 || K <= 0) return;
    if (K % 256 != 0) return;   // la fila tiene que ser un numero entero de super-bloques
    const int blocks = (n_out + kWarps - 1) / kWarps;
    // la compartida es POR WARP: cada warp carga la fila de su salida, y son filas distintas
    const size_t shmem = (size_t) kWarps * (size_t) row_bytes;
    if (type == (uint32_t) k::kIQ2_XXS) {
        iq8_gemm_kernel<k::kIQ2_XXS, 66><<<blocks, kWarps * 32, shmem, (cudaStream_t) stream>>>(
            W, (int) row_bytes, n_out, xq, xscale, M, K, out);
    } else if (type == (uint32_t) k::kIQ3_S) {
        iq8_gemm_kernel<k::kIQ3_S, 110><<<blocks, kWarps * 32, shmem, (cudaStream_t) stream>>>(
            W, (int) row_bytes, n_out, xq, xscale, M, K, out);
    }
}

}  // namespace ik2::qwen4
