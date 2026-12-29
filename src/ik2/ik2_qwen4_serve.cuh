// EL CAMINO --serve DE LA RUTA QWEN4: la entrada del bucle del servidor.
//
// El bucle vive en ik2_qwen4_serve.cu; el formato de la linea y la cache de conversaciones, en
// ik2_qwen4_serve.hpp (que es de host, sin CUDA, y se prueba sin GPU).
#pragma once

#include "ik2_qwen4_model.cuh"

namespace ik2::qwen4 {

/// Los knobs del servidor.
struct ServeOptions {
    int ctx = 4096;           ///< el contexto que se anuncia en READY
    int slots = 1;            ///< las conversaciones guardadas a la vez
    double temperature = 0.8;  ///< por defecto, si la peticion no los manda
    double top_p = 0.95;
    int top_k = 40;
    unsigned long long seed = 0;
    int max_new = 64;         ///< el tope de tokens por peticion
};

/// El bucle del servidor: lee las peticiones de stdin y escribe las respuestas en stdout.  No vuelve:
/// sale con QUIT.
void qwen4_serve(Qwen4Model& m, const Geometry& g, const ServeOptions& opt);

}  // namespace ik2::qwen4
