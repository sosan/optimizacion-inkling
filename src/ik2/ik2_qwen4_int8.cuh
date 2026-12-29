// src/ik2/ik2_qwen4_int8.cuh - EL CAMINO INT8 DE LOS EXPERTOS: multiplicar sobre los bytes cuantizados.
//
// QUE HACE, Y POR QUE.
//
// El camino de siempre dequantiza el experto ENTERO a FP16 (megabytes que se escriben y se vuelven a leer
// por el GEMM) y luego multiplica.  En un modelo con expertos IQ2_XXS e IQ3_S, esa ida y vuelta es el
// grueso del coste de la capa MoE: el calculo es trivial (unos 16 MFLOP por matriz) y lo que manda es el
// trafico de memoria.
//
// Este camino NO dequantiza: multiplica sobre los bytes del fichero.  El peso se lee del grid en el
// momento de multiplicarlo, como un entero de ocho bits con su signo, y la escala del sub-bloque se aplica
// al resultado.  En los pesos no se pierde NADA (el valor int8 por la escala es EXACTAMENTE el valor FP16;
// lo comprueba tests/ik2_iq_int8_test.cpp).  Lo que se pierde es la ACTIVACION, que se cuantiza a ocho
// bits por fila con una escala que es una potencia de dos (asi el producto por la escala es exacto y el
// unico error es el redondeo al entero).
//
// POR QUE OCHO BITS Y NO MAS.  El modelo ya es de dos bits: los pesos son IQ2_XXS.  Cuantizar la activacion
// a ocho bits mete un error de alrededor del uno por ciento, muy por debajo del error de los pesos.
//
// LOS TIPOS.  Solo IQ2_XXS (16) e IQ3_S (20): son los que trae el artifact, y los unicos cuyo grid cabe en
// un entero de ocho bits con signo.  Con cualquier otro tipo, el camino de FP16 sigue en pie.
#pragma once

#include <cstdint>

namespace ik2::qwen4 {

/// Cuantiza las filas de una activacion a ocho bits.
///
/// `x` es [M][K] en FP16, `xq` es [M][K] en int8 y `xscale` es [M] (una potencia de dos por fila).  La
/// escala es `2^e` con `e` el exponente del maximo absoluto de la fila, para que el producto por ella sea
/// exacto.
///
/// `M` filas, una por bloque.
void quant_rows_i8(const uint16_t* x, int8_t* xq, float* xscale, int M, int K, void* stream);

/// La multiplicacion: `out[t][j] = sum_k x[t][k] * W[j][k]`, con `W` en sus bytes cuantizados.
///
/// `W` es la matriz [n_out][K] del experto, con `row_bytes` bytes por fila (K pesos en su formato).
/// `xq` es [M][K] en int8 (la activacion ya cuantizada) y `xscale` es [M].  `out` es [M][n_out] en F32.
///
/// `type` es el tipo GGUF de la matriz (16 = IQ2_XXS, 21 = IQ3_S); con otro tipo no hace nada.
void iq8_gemm(const uint8_t* W, uint64_t row_bytes, uint32_t type, int n_out, const int8_t* xq,
              const float* xscale, int M, int K, float* out, void* stream);

/// Whether the type has an int8 path at all (the grids' magnitudes must fit in a signed byte).
///
/// Only the two formats the artifact carries: IQ2_XXS (gate and up) and IQ3_S (down).  Their grids' largest
/// magnitude is 43 and 15 respectively, so the values fit in a signed byte (which is what dp4a needs).
inline bool iq8_type_supported(uint32_t type) {
    return type == 16u || type == 21u;   // 16 = IQ2_XXS, 21 = IQ3_S (ggml's ids)
}

}  // namespace ik2::qwen4
