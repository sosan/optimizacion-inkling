// src/ik2/ik2_sealkv_dev.cu - EL CODIFICADOR VITERBI DE SEALKV, EN LA GPU.
//
// QUE HACE.  Para cada token sellado, el residuo se cuantiza a un codeword de L bits por valor mediante
// una busqueda Viterbi sobre el trellis de la referencia de host (src/ik2/ik2_sealkv.cuh,
// `detail::viterbi_pass`).  El resultado es el bitstream de n = b*T bits que `decode_token` y la atencion
// fundida leen.
//
// POR QUE EN LA GPU.  Una corrida son nstates (256) por nbranch (4) por T (128) pasos: 131.072
// operaciones.  En el host es 0.3 ms por token y para un contexto de 1M son millones de corridas.
//
// EL ALGORITMO, IGUAL QUE LA REFERENCIA.  El codeword es un ciclo (el bitstream es circular), y la pasada
// se hace con un estado inicial fijo.  La referencia iterata: pasada con el estado inicial 0, se vuelve
// atras para aprender el estado real, y se repite hasta el punto fijo (o 8 pasadas), guardando la mejor
// distorsion.  El kernel hace lo mismo, para que los dos den el MISMO codeword.
//
// LA ESTRUCTURA.  Un warp por token.  El estado son 256 valores y cada lane lleva 8 de ellos.  El paso se
// organiza POR DESTINO: para el destino `dst` la rama esta fijada (los b bits altos) y los origenes son
// los 2^b que comparten el desplazamiento - asi cada lane escribe destinos distintos y no hay carreras.
//
// LA MEMORIA COMPARTIDA.  cost[256] y ncost[256] (2 KB), las back-pointers (los b bits bajos del origen,
// 2 bits por (paso, destino): 8 KB) y el bitstream de cada token (256 bytes).  Cabe holgado.
#include "ik2_sealkv_dev.cuh"

#include <cuda_runtime.h>

namespace ik2::sealkv {

namespace {

/// Los warps por bloque: el codificador es un warp por token.
constexpr int kWarps = 4;
constexpr int kLanes = 32;
/// Los tokens que un bloque lleva (un warp por token).
constexpr int kTokensPerBlock = kWarps;

/// El codificador, para un (b, L) concretos.  T = 128 (la dimension de la cabeza del modelo).
///
/// `z` es [n][T] los residuos escalados, `codebook` son 2^L entradas, `stream` es [n][b*T] (un byte por
/// bit) y `distortion` es [n] la distorsion del codeword elegido.
template <int kB, int kL, int kT>
__global__ void seal_viterbi_kernel(const float* __restrict__ z, const float* __restrict__ codebook,
                                    uint8_t* __restrict__ stream, float* __restrict__ distortion, int n) {
    constexpr int k = (kL + kB - 1) / kB;    ///< K: los pasos que dan una ventana completa
    constexpr int S = (k - 1) * kB;          ///< los bits de estado
    constexpr int NS = 1 << S;               ///< los estados
    constexpr int NB = 1 << kB;              ///< las ramas
    constexpr int W = (1 << kL) - 1;         ///< la mascara de la ventana
    constexpr int N = kB * kT;               ///< los bits del bitstream

    __shared__ float cost[NS];
    __shared__ float ncost[NS];
    __shared__ uint32_t back[kT * (NS / 16)];   // los b bits bajos del origen, 2 bits por (paso, destino)
    __shared__ uint8_t bits[kTokensPerBlock][N];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tok = blockIdx.x * kTokensPerBlock + warp;
    if (tok >= n) return;
    const float* zz = z + (size_t) tok * (size_t) kT;

    // ---- una pasada de programacion dinamica, registrando los origenes
    //
    // El destino `dst` se fija: su rama son los b bits altos, y sus origenes son los 2^b que comparten el
    // desplazamiento.  La ventana que se cobra es la que termina en este paso, mas la cola cobrada por
    // adelantado cuando aun no hay K pasos recorridos (igual que la referencia).
    auto run_pass = [&](int init_state) {
        for (int s = lane; s < NS; s += kLanes) cost[s] = (s == init_state) ? 0.0f : 1e30f;
        __syncthreads();
        for (int step = 0; step < kT; ++step) {
            const int d = step - k + 1;                // la ventana que se cobra ahora
            const int de = kT - k + 1 + step;          // la cola, cobrada por adelantado
            for (int j = 0; j < NS / kLanes; ++j) {
                const int dst = lane + j * kLanes;
                const int br = (dst >> (S - kB)) & (NB - 1);
                const int high = dst & ((1 << (S - kB)) - 1);
                float best = 1e30f;
                int best_low = 0;
                for (int q = 0; q < NB; ++q) {
                    const int st = (high << kB) + q;
                    if (cost[st] >= 1e29f) continue;
                    const uint32_t w = ((uint32_t) st | ((uint32_t) br << S)) & W;
                    double add = 0.0;
                    if (d >= 0 && d < kT) {
                        const double e = (double) zz[d] - (double) codebook[w];
                        add += e * e;
                    }
                    if (step < k - 1 && de >= 0 && de < kT) {
                        const double e = (double) zz[de] - (double) codebook[w];
                        add += e * e;
                    }
                    const float c = (float) ((double) cost[st] + add);
                    if (c < best) {
                        best = c;
                        best_low = q;
                    }
                }
                ncost[dst] = best;
                back[step * (NS / 16) + (dst >> 4)] |= ((uint32_t) best_low) << (2 * (dst & 15));
            }
            __syncthreads();
            for (int s = lane; s < NS; s += kLanes) cost[s] = ncost[s];
            __syncthreads();
        }
    };

    // ---- el mejor estado final de una pasada, con la reduccion del warp
    auto best_end_state = [&]() -> int {
        float best_cost = 1e30f;
        int best_state = 0;
        for (int s = lane; s < NS; s += kLanes) {
            if (cost[s] < best_cost) {
                best_cost = cost[s];
                best_state = s;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float oc = __shfl_xor_sync(0xFFFFFFFFu, best_cost, off);
            const int os = __shfl_xor_sync(0xFFFFFFFFu, best_state, off);
            if (oc < best_cost || (oc == best_cost && os < best_state)) {
                best_cost = oc;
                best_state = os;
            }
        }
        return __shfl_sync(0xFFFFFFFFu, best_state, 0);
    };

    // ---- las pasadas, hasta el punto fijo (igual que la referencia de host)
    float best_dist = 1e30f;
    int init_state = 0;
    for (int pass = 0; pass < 8; ++pass) {
        // limpiar las back-pointers y la pasada
        for (int j = lane; j < kT * (NS / 16); j += kLanes) back[j] = 0u;
        __syncthreads();
        run_pass(init_state);
        const int s = best_end_state();
        // el traceback escribe en el bitstream de esta pasada
        uint8_t tmp[N];
        float dist = 0.0f;
        int cur = s;
        for (int step = kT - 1; step >= 0; --step) {
            const uint32_t word = back[step * (NS / 16) + (cur >> 4)];
            const uint32_t low = (word >> (2 * (cur & 15))) & ((1u << kB) - 1u);
            const int st = ((cur & ((1 << (S - kB)) - 1)) << kB) + (int) low;
            const uint32_t br = (cur >> (S - kB)) & ((1u << kB) - 1u);
            for (int i = 0; i < kB; ++i) tmp[step * kB + i] = (uint8_t) ((br >> i) & 1u);
            cur = st;
        }
        float d = 0.0f;
        for (int v = lane; v < kT; v += kLanes) {
            int w = 0;
            for (int i = 0; i < kL; ++i) w |= (int) tmp[(v * kB + i) % N] << i;
            const double e = (double) zz[v] - (double) codebook[w];
            d += (float) (e * e);
        }
        for (int off = 16; off > 0; off >>= 1) d += __shfl_down_sync(0xFFFFFFFFu, d, off);
        d = __shfl_sync(0xFFFFFFFFu, d, 0);
        if (d < best_dist) {
            best_dist = d;
            for (int i = lane; i < N; i += kLanes) bits[warp][i] = tmp[i];
        }
        // el estado inicial de la pasada siguiente: los ultimos S bits del codeword elegido
        int nxt = 0;
        for (int j = 0; j < S; ++j) nxt |= (int) bits[warp][N - S + j] << j;
        if (nxt == init_state && pass > 0) break;
        init_state = nxt;
    }

    for (int i = lane; i < N; i += kLanes) stream[(size_t) tok * (size_t) N + i] = bits[warp][i];
    if (lane == 0) distortion[tok] = best_dist;
}

}  // namespace

/// Runs the Viterbi for `n` tokens' residuals.  `codebook` is 2^L floats (the caller computed it with
/// `codebook_lloyd`); `stream` is [n][b*T] bytes and `distortion` is [n].
void seal_viterbi(const float* z, const float* codebook, uint8_t* stream, float* distortion, int n, int T,
                  int b, int L, void* stream_id) {
    if (!z || !codebook || !stream || !distortion || n <= 0 || T <= 0) return;
    const int blocks = (n + kWarps - 1) / kWarps;
    // la configuracion servida del paper: b = 2, L = 10, T = 128 (la dimension de la cabeza)
    if (b == 2 && L == 10 && T == 128) {
        seal_viterbi_kernel<2, 10, 128><<<blocks, kWarps * kLanes, 0, (cudaStream_t) stream_id>>>(
            z, codebook, stream, distortion, n);
    }
}

}  // namespace ik2::sealkv
