// src/ik2/ik2_sealkv_dev.cuh - la geometria del trellis de SealKV, para el codificador de DISPOSITIVO.
//
// POR QUE ESTE HEADER Y NO SOLO EL KERNEL.  El codificador Viterbi es la pieza de SealKV que tiene que
// correr en la GPU: se ejecuta una vez por bloque de B tokens en cada capa QSA y en cada cabeza de KV, y
// para un contexto de 1M son millones de corridas.  En el host seria 0.3 ms por token y en la GPU no se
// nota, pero cada corrida son 256 estados por 4 ramas por T pasos: el host lo hace mil veces mas lento.
//
// LO QUE SE COMPARTEN EL HOST Y EL DEVICE.  La geometria del trellis (cuantos estados, cuantas ramas, que
// ventana corresponde a cada (estado, rama)) y el paso de la programacion dinamica.  Es la misma
// aritmetica en los dos lados, y así un test de host puede comprobar el kernel emulándolo: el kernel vive
// en ik2_sealkv_dev.cu y no se puede ejecutar sin GPU, pero su ARITMETICA si se puede.
//
// EL TRELLIS, IGUAL QUE EN LA REFERENCIA DE HOST (src/ik2/ik2_sealkv.cuh).  El codeword es un bitstream
// circular de n = b*T bits; cada valor d del token usa la ventana de L bits que empieza en d*b, y el
// estado es las ultimas S = (K-1)*b bits.  Una rama de b bits por paso desplaza el estado y llena sus b
// bits bajos; el paso recorre los T valores del token y cobra la ventana que termina en el paso actual.
#pragma once

#include <cstdint>

namespace ik2::sealkv {

/// La geometria del trellis, derivada de (L, b).  `exact` en la referencia de host es lo que hace que el
/// codeword sea circularmente consistente: los ultimos pasos quedan forzados a reproducir el estado
/// inicial.
struct Trellis {
    int L = 10;     ///< la ventana del codeword, en bits (el codebook tiene 2^L entradas)
    int b = 2;      ///< los bits por paso (la rama)
    int T = 128;    ///< los valores del token (= la dimension de la cabeza)

    /// Cuantos pasos dan una ventana completa: K = ceil(L / b).
    int K() const { return (L + b - 1) / b; }
    /// Cuantos bits de estado: las ultimas S = (K-1)*b bits del bitstream.
    int S() const { return (K() - 1) * b; }
    /// Cuantos estados tiene el trellis.
    int nstates() const { return 1 << S(); }
    /// Cuantas ramas sale de cada estado.
    int nbranch() const { return 1 << b; }
    /// La longitud del bitstream (los bits del codeword, circular).
    int n() const { return b * T; }
    /// La mascara de la ventana: L bits bajos.
    uint32_t wmask() const { return (L >= 31) ? ~0u : ((1u << L) - 1u); }
    /// Whether the trellis exists at all (L > b: si no, no hay estado que desplazar).
    bool valid() const { return L >= 2 && L <= 16 && b >= 1 && b <= L && T >= 1 && S() > 0; }
};

/// El estado siguiente: las S-b bits altos del estado actual, y la rama en los S-b bajos... al reves: la
/// rama ocupa los b bits altos del nuevo estado (la referencia de host los pone en S-b .. S-1).
inline constexpr int trellis_next(int st, int br, int b, int S) {
    return (st >> b) | (br << (S - b));
}

/// La ventana del codeword que cobra el paso: los bits del estado o la rama, recortada a L.
inline constexpr uint32_t trellis_window(int st, int br, int S, uint32_t wmask) {
    return ((uint32_t) st | ((uint32_t) br << S)) & wmask;
}

/// El destino de (st, br): que estados llevan a el, y con que rama.  Para un destino dado, la rama esta
/// fijada (los b bits altos) y los estados origen son los que comparte el desplazamiento.
struct TrellisBack {
    int branch;         ///< la rama que llega al destino
    int source[4];      ///< los estados origen que, con esa rama, llegan al destino
    int n_source;       ///< cuantos hay (2^b)
};

inline constexpr TrellisBack trellis_back(int dst, int b, int S) {
    TrellisBack out;
    out.branch = (dst >> (S - b)) & ((1 << b) - 1);
    const int high = dst & ((1 << (S - b)) - 1);   // las S-b bits bajas: el desplazamiento del origen
    out.n_source = 0;
    for (int j = 0; j < (1 << b); ++j) out.source[out.n_source++] = (high << b) + j;
    return out;
}

}  // namespace ik2::sealkv
