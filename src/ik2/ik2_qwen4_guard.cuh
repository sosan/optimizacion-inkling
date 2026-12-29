// src/ik2/ik2_qwen4_guard.cuh - la parte de DISPOSITIVO del guardian de los logits.
//
// Solo la declaracion: el kernel vive en ik2_qwen4_guard.cu.  El header esta separado porque el estado del
// guardiano (el sesgo del host, su imagen en el dispositivo y el estado del bloque de pensamiento) lo
// USA el modelo, y el modelo lo compila con nvcc.
//
// LO QUE HACE LA FUNCION.  `logits` es [rows][vocab] con el paso de la fila `stride` (la cabeza escribe
// con ldy = vocab).  `bias` es el vector del vocabulario: se suma a cada fila.
#pragma once

#include <cstdint>

namespace ik2::qwen4 {

/// Adds the bias vector to every row of the logits.  `stride` is the row's step, in elements.
///
/// `bias` is the whole vocabulary (zero for the tokens without a bias); the kernel skips the zeros.
void guard_add_bias(const float* bias, int vocab, float* logits, int rows, int64_t stride, void* stream);

}  // namespace ik2::qwen4
