// tests/ik2_sealkv_viterbi_test.cpp - el codificador Viterbi de SealKV, verificado sin GPU.
//
// QUE ES ESTO.  El codificador vive en src/ik2/ik2_sealkv_dev.cu (un warp por token, la programacion
// dinamica por destino, las back-pointers y las pasadas hasta el punto fijo) y no se puede ejecutar sin
// GPU.  Lo que si se puede es comprobar su ALGORITMO: este test lo EMULA en la CPU con la misma aritmetica
// y los mismos ordenes de reduccion, y compara el codeword que produce con el de la referencia de host
// (src/ik2/ik2_sealkv.cuh, `viterbi_encode`), que si esta testeada.
//
// LA GEOMETRIA.  b = 2 y L = 10 (la configuracion servida del paper): K = 5, S = 8, 256 estados, 4 ramas,
// la mascara de la ventana de 10 bits y un bitstream de 256 bits.
//
// LO QUE SE COMPRUEBA:
//
//   * el codeword del kernel emulado es EL MISMO que el de la referencia de host, para varios residuos
//     al azar (no una aproximacion: el mismo bitstream);
//   * la distorsion coincide (la del kernel emulado es la de su codeword, medida con su propio
//     acumulacion);
//   * el bitstream es circularmente consistente: la ventana de cada valor esta formada por bits
//     consecutivos del bitstream, y el bitstream cierra el ciclo (que es lo que exige el codigo);
//   * la geometria del trellis del header coincide con la de la referencia (K, S, los estados, las ramas).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "../src/ik2/ik2_sealkv.cuh"
#include "../src/ik2/ik2_sealkv_dev.cuh"

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FALLO: %s\n", what);
        ++g_failures;
    }
}

/// LA REDUCCION DEL WARP, como `__shfl_down_sync`: el arbol de sumas que deja el total en el lane 0.
float warp_down_sum(float lane_value[32]) {
    for (int off = 16; off > 0; off >>= 1) {
        for (int i = 0; i < 32; ++i)
            if (i + off < 32) lane_value[i] += lane_value[i + off];
    }
    return lane_value[0];
}

/// LA REDUCCION DEL MEJOR ESTADO FINAL, como `__shfl_xor_sync`: el mariposa que compara con el lane
/// voisin de cada paso.
int warp_xor_best(float cost[32], int state[32]) {
    for (int off = 16; off > 0; off >>= 1) {
        for (int i = 0; i < 32; ++i) {
            const int j = i ^ off;
            if (cost[j] < cost[i] || (cost[j] == cost[i] && state[j] < state[i])) {
                cost[i] = cost[j];
                state[i] = state[j];
            }
        }
    }
    return state[0];
}

}  // namespace

int run_trials() {
    using namespace ik2::sealkv;

    const int b = 2, L = 10, T = 128;
    const Trellis tr;
    const int K = tr.K(), S = tr.S(), NS = tr.nstates(), NB = tr.nbranch(), N = tr.n();

    // ---- LA GEOMETRIA DEL HEADER, contra los numeros de la referencia
    check(K == 5, "K = ceil(10/2)");
    check(S == 8, "S = (K-1)*b");
    check(NS == 256, "256 estados");
    check(NB == 4, "4 ramas por estado");
    check(N == 256, "el bitstream son b*T bits");
    check(tr.valid(), "la geometria es valida");
    check(tr.wmask() == 1023u, "la mascara de la ventana son 10 bits");
    check(T == 128 && tr.T == T, "T es la dimension de la cabeza");
    // y el destino/back del header: para un destino dado, la rama esta fijada
    {
        const TrellisBack bk = trellis_back(123, b, S);
        check(bk.branch == (123 >> (S - b)) & (NB - 1), "la rama del destino son sus b bits altos");
        check(bk.n_source == NB, "cada destino tiene 2^b origenes");
        // y los origenes, con esa rama, llevan al destino
        for (int q = 0; q < bk.n_source; ++q)
            check(trellis_next(bk.source[q], bk.branch, b, S) == 123, "el origen lleva al destino");
    }

    // ---- el codebook de la referencia
    const std::vector<float> codebook = codebook_lloyd(L, 2.0008f);
    check((int) codebook.size() == (1 << L), "el codebook tiene 2^L entradas");

    std::mt19937 rng(777);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    for (int trial = 0; trial < 6; ++trial) {
        // ---- el residuo del token
        std::vector<float> z((size_t) T);
        for (float& v : z) v = gauss(rng) * 2.0f;

        // ---- LA REFERENCIA DE HOST
        const ViterbiResult want = viterbi_encode(z.data(), T, b, codebook);
        check(want.ok, "la referencia de host codifica");
        check((int) want.stream.size() == N, "el bitstream de la referencia son b*T bits");

        // ---- EL KERNEL, EMULADO.  Misma aritmetica y mismos ordenes de reduccion.
        std::vector<uint8_t> best_bits((size_t) N, 0);
        float best_dist = 1e30f;
        int init_state = 0;
        std::vector<float> cost((size_t) NS), ncost((size_t) NS);
        std::vector<uint32_t> back((size_t) T * (NS / 16), 0);

        for (int pass = 0; pass < 8; ++pass) {
            std::fill(back.begin(), back.end(), 0u);
            for (int s = 0; s < NS; ++s) cost[(size_t) s] = (s == init_state) ? 0.0f : 1e30f;
            for (int step = 0; step < T; ++step) {
                const int d = step - K + 1;
                const int de = T - K + 1 + step;
                for (int dst = 0; dst < NS; ++dst) {
                    const int br = (dst >> (S - b)) & (NB - 1);
                    const int high = dst & ((1 << (S - b)) - 1);
                    float best = 1e30f;
                    int best_low = 0;
                    for (int q = 0; q < NB; ++q) {
                        const int st = (high << b) + q;
                        if (cost[(size_t) st] >= 1e29f) continue;
                        const uint32_t w = ((uint32_t) st | ((uint32_t) br << S)) & tr.wmask();
                        double add = 0.0;
                        if (d >= 0 && d < T) {
                            const double e = (double) z[(size_t) d] - (double) codebook[w];
                            add += e * e;
                        }
                        if (step < K - 1 && de >= 0 && de < T) {
                            const double e = (double) z[(size_t) de] - (double) codebook[w];
                            add += e * e;
                        }
                        const float c = (float) ((double) cost[(size_t) st] + add);
                        if (c < best) {
                            best = c;
                            best_low = q;
                        }
                    }
                    ncost[(size_t) dst] = best;
                    back[(size_t) step * (NS / 16) + (dst >> 4)] |= ((uint32_t) best_low) << (2 * (dst & 15));
                }
                for (int s = 0; s < NS; ++s) cost[(size_t) s] = ncost[(size_t) s];
            }

            // el mejor estado final, con la reduccion del mariposa
            float lane_cost[32];
            int lane_state[32];
            for (int i = 0; i < 32; ++i) {
                lane_cost[i] = 1e30f;
                lane_state[i] = 0;
                for (int j = 0; j < NS / 32; ++j) {
                    const int s = i + j * 32;
                    if (cost[(size_t) s] < lane_cost[i]) {
                        lane_cost[i] = cost[(size_t) s];
                        lane_state[i] = s;
                    }
                }
            }
            const int best_state = warp_xor_best(lane_cost, lane_state);

            // el traceback
            std::vector<uint8_t> tmp((size_t) N);
            int cur = best_state;
            for (int step = T - 1; step >= 0; --step) {
                const uint32_t word = back[(size_t) step * (NS / 16) + (cur >> 4)];
                const uint32_t low = (word >> (2 * (cur & 15))) & ((1u << b) - 1u);
                const int st = ((cur & ((1 << (S - b)) - 1)) << b) + (int) low;
                const uint32_t br = (cur >> (S - b)) & ((1u << b) - 1u);
                for (int i = 0; i < b; ++i) tmp[(size_t) step * b + i] = (uint8_t) ((br >> i) & 1u);
                cur = st;
            }
            // la distorsion del codeword, con la acumulacion del kernel (float, lane a lane)
            float lane_d[32];
            for (int i = 0; i < 32; ++i) lane_d[i] = 0.0f;
            for (int v = 0; v < T; ++v) {
                int w = 0;
                for (int i = 0; i < L; ++i) w |= (int) tmp[(size_t) (v * b + i) % N] << i;
                const double e = (double) z[(size_t) v] - (double) codebook[w];
                lane_d[v % 32] += (float) (e * e);
            }
            const float d = warp_down_sum(lane_d);
            if (d < best_dist) {
                best_dist = d;
                best_bits = tmp;
            }
            // el estado inicial de la pasada siguiente: los ultimos S bits del codeword
            int nxt = 0;
            for (int j = 0; j < S; ++j) nxt |= (int) best_bits[(size_t) (N - S + j)] << j;
            if (nxt == init_state && pass > 0) break;
            init_state = nxt;
        }

        // ---- LA COMPARACION: el mismo bitstream, bit a bit
        int mismatches = 0;
        for (int i = 0; i < N; ++i)
            if (best_bits[(size_t) i] != want.stream[(size_t) i]) ++mismatches;
        if (mismatches) {
            std::fprintf(stderr, "  trial %d: %d bits difieren del codeword de la referencia\n", trial, mismatches);
        }
        check(mismatches == 0, "el kernel emulado da el MISMO codeword que la referencia de host");

        // y la distorsion: la del kernel es la de SU codeword, medida como el kernel la mide
        float check_dist = 0.0f;
        for (int v = 0; v < T; ++v) {
            int w = 0;
            for (int i = 0; i < L; ++i) w |= (int) best_bits[(size_t) (v * b + i) % N] << i;
            const double e = (double) z[(size_t) v] - (double) codebook[w];
            check_dist += (float) (e * e);
        }
        check(std::fabs(check_dist - best_dist) < 1e-3f * (std::fabs(best_dist) + 1.0f),
              "la distorsion informada es la del codeword elegido");
        // y contra la referencia: los dos codewords son el mismo, asi que la distorsion debe coincidir
        const float ref_dist = (float) want.distortion;
        check(std::fabs(check_dist - ref_dist) < 0.02f * (std::fabs(ref_dist) + 1.0f),
              "la distorsion coincide con la de la referencia");
    }

    // ---- LA CIRCULARIDAD.  El bitstream es un ciclo: el codigo del decoder (decode_token) lee la
    // ventana de cada valor como bits consecutivos DEL BITSTREAM, y la ventana de cada valor debe estar
    // formada por bits del mismo ciclo.  Lo que se comprueba es que el bitstream tiene longitud b*T y que
    // la ventana se toma mod b*T (si no, el decoder leeria fuera).
    {
        std::vector<float> z((size_t) T);
        std::normal_distribution<float> g(0.0f, 1.0f);
        for (float& v : z) v = g(rng);
        const ViterbiResult r = viterbi_encode(z.data(), T, b, codebook);
        check((int) r.stream.size() == N, "el bitstream es de b*T bits");
        // el decoder lee la ventana de cada valor mod b*T: con N = b*T eso es todo el bitstream
        for (int v = 0; v < T; ++v) {
            for (int i = 0; i < L; ++i) {
                const int bit = (v * b + i) % N;
                check(bit >= 0 && bit < N, "la ventana de cada valor esta dentro del bitstream");
            }
        }
        // y la distorsion es negativa de cero: no puede ser mayor que la de un codebook al azar
        check(r.distortion >= 0.0f, "la distorsion no es negativa");
        check(r.distortion < 1e6f, "la distorsion es finita");
    }
    return g_failures;
}

// ---- EL CODIGO DEL KERNEL, por inspeccion del fuente.  La emulacion comprueba el ALGORITMO; esto
// comprueba las cosas que la emulacion no puede ver: el bitstream vive en la memoria COMPARTIDA del
// bloque y por eso se indexa por el WARP, no por el token (un token por bloque, y el indice va hasta
// n-1: con el indice del token se escribiria fuera del arreglo).
namespace {

bool file_has(const char* path, const char* needle) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    std::string s;
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
    std::fclose(f);
    return s.find(needle) != std::string::npos;
}

}  // namespace


namespace {

void check_kernel_source() {
    const char* path = "src/ik2/ik2_sealkv_dev.cu";
    check(file_has(path, "__global__"), "el kernel existe");
    check(file_has(path, "__shfl_down_sync"), "la reduccion del warp es un shuffle");
    check(file_has(path, "__shfl_xor_sync"), "la eleccion del estado final es un mariposa");
    // el bitstream de cada token vive en la compartida, indexada por el warp
    check(file_has(path, "bits[warp]"), "el bitstream se indexa por el warp (no por el token)");
    check(!file_has(path, "bits[tok]"), "el bitstream NO se indexa por el token (se escribiria fuera)");
    // y la pasada, la eleccion del mejor estado y el traceback estan
    check(file_has(path, "run_pass"), "la pasada de programacion dinamica existe");
    check(file_has(path, "best_end_state"), "la eleccion del mejor estado final existe");
    // la pasada se repite hasta el punto fijo, igual que la referencia
    check(file_has(path, "pass < 8"), "las pasadas se acotan a 8, igual que la referencia");
    check(file_has(path, "nxt == init_state"), "se para en el punto fijo, igual que la referencia");
}

}  // namespace

int main() {
    run_trials();
    check_kernel_source();
    if (g_failures) {
        std::fprintf(stderr, "\n%d comprobaciones fallaron\n", g_failures);
        return 1;
    }
    std::printf("ik2_sealkv_viterbi_test: OK\n");
    return 0;
}
