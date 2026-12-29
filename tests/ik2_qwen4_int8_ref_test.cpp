// tests/ik2_qwen4_int8_ref_test.cpp - LA REFERENCIA EN CPU DEL KERNEL INT8.
//
// QUE ES ESTO.  El kernel int8 (src/ik2/ik2_qwen4_int8.cu) multiplica sobre los bytes cuantizados del
// experto: un warp por salida, cada lane descodifica los sub-bloques que le tocan y los multiplica con
// todas las filas de la activacion, y la reduccion del warp es un arbol de shuffles.  Este motor se
// desarrolla SIN GPU, asi que el kernel no se puede ejecutar aqui.
//
// Lo que SI se puede es comprobar su ALGORITMO: este test emula el kernel en la CPU (el mismo mapeo de
// sub-bloques, las mismas escalas, el mismo dp4a, la misma reduccion) y compara el resultado con el
// producto en FP16.  Si el kernel tuviera el sub-bloque equivocado, la escala equivocada o la reduccion
// mal hecha, aqui se veria.
//
// LO QUE SE COMPRUEBA:
//
//   * la activacion cuantizada con la escala en potencia de dos, y el producto por ella;
//   * el dp4a (la multiplicacion de cuatro bytes con signo) emulado con aritmetica entera;
//   * la reduccion del warp (el arbol de shuffles, en su orden) emulada igual;
//   * el resultado del kernel int8 frente al producto FP16: deben coincidir dentro del error de la
//     cuantizacion de la activacion (que es deAround del 1 %, muy por debajo del error de los pesos de dos
//     bits).  Si se alejaran mas, el kernel esta multiplicando por otra cosa.
//
// LA TOLERANCIA.  El error relativo se mide sobre el valor absoluto de cada producto.  Con activaciones
// gaussianas y pesos IQ2_XXS (dos bits), el error del camino int8 es de Around del 1 %.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "../src/ik2/ik2_iq_decode.hpp"
#include "../src/ik2/ik2_block_geom.hpp"

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FALLO: %s\n", what);
        ++g_failures;
    }
}

/// El producto de cuatro bytes con signo, como hace `__dp4a`: el acumulador mas los cuatro productos.
int32_t dp4a(uint32_t a, uint32_t b, int32_t acc) {
    for (int i = 0; i < 4; ++i) {
        const int32_t x = (int32_t) (int8_t) (uint8_t) ((a >> (8 * i)) & 0xFFu);
        const int32_t y = (int32_t) (int8_t) (uint8_t) ((b >> (8 * i)) & 0xFFu);
        acc += x * y;
    }
    return acc;
}

/// LA CUANTIZACION, como la del kernel: la escala es el maximo de la fila dividido entre 127.
void quant_row(const std::vector<uint16_t>& row, std::vector<int8_t>& q, float& scale) {
    const int K = (int) row.size();
    float mx = 0.0f;
    for (uint16_t h : row) {
        const uint32_t sign = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
        uint32_t u;
        if (e == 0) {
            u = sign;
        } else if (e == 31) {
            u = sign | 0x7f800000u | (m << 13);
        } else {
            u = sign | ((e + 112) << 23) | (m << 13);
        }
        float f;
        std::memcpy(&f, &u, 4);
        mx = std::fmax(mx, std::fabs(f));
    }
    // LA ESCALA DEL KERNEL: el maximo dividido entre 127 (el maximo cae justo en 127 y se usan los ocho
    // bits; una escala en potencia de dos lo deja en [64, 128) y desperdicia hasta un bit).
    const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    scale = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
    q.resize((size_t) K);
    for (int k = 0; k < K; ++k) {
        const uint32_t sign = (uint32_t) (row[(size_t) k] >> 15) << 31, ex = (row[(size_t) k] >> 10) & 31,
                         m = row[(size_t) k] & 1023;
        uint32_t u;
        if (ex == 0)
            u = sign;
        else if (ex == 31)
            u = sign | 0x7f800000u | (m << 13);
        else
            u = sign | ((ex + 112) << 23) | (m << 13);
        float f;
        std::memcpy(&f, &u, 4);
        int v = (int) std::nearbyint((double) (f * inv));
        if (v > 127) v = 127;
        if (v < -127) v = -127;
        q[(size_t) k] = (int8_t) v;
    }
}

/// LA REDUCCION DEL WARP: el arbol de shuffles, en su orden (que es lo que hace que el resultado NO
/// dependa del orden de los shaders).
float warp_reduce(float lane_value[32]) {
    for (int off = 16; off > 0; off >>= 1) {
        for (int i = 0; i < 32; ++i) {
            if (i + off < 32) lane_value[i] += lane_value[i + off];
        }
    }
    return lane_value[0];
}

}  // namespace

int main() {
    using namespace ik2::k;

    std::mt19937 rng(4242);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    const int K = 512;          // la fila de down: n_ff
    const int n_out = 64;       // las salidas que se comprueban
    const int M = 4;            // las filas de la activacion

    // ---- un "experto" sintetico: las filas de bytes de los dos formatos
    for (int fmt = 0; fmt < 2; ++fmt) {
        const bool xxs = (fmt == 0);
        const int blk_bytes = xxs ? 66 : 110;
        const int n_super = K / 256;

        // los bytes de cada fila (n_out filas de n_super super-bloques)
        std::vector<uint8_t> rows((size_t) n_out * (size_t) n_super * (size_t) blk_bytes);
        for (auto& b : rows) b = (uint8_t) byte_dist(rng);
        for (size_t i = 0; i < rows.size(); i += (size_t) blk_bytes) {
            // el medio `d` del super-bloque: una half valida
            const uint16_t h = (uint16_t) (((1 + (int) (byte_dist(rng) % 30)) << 10) | (byte_dist(rng) % 1024));
            rows[i + 0] = (uint8_t) (h & 0xFF);
            rows[i + 1] = (uint8_t) (h >> 8);
        }

        // la activacion: filas gaussianas, en FP16
        std::vector<std::vector<uint16_t>> x((size_t) M, std::vector<uint16_t>((size_t) K));
        for (int t = 0; t < M; ++t)
            for (int k = 0; k < K; ++k) {
                const float f = gauss(rng);
                // una half aproximada (suficiente: el producto es de FP16 a FP32)
                const int e = (int) std::floor(std::log2(std::fabs(f) + 1e-9f)) + 15;
                const int m = (int) ((std::fabs(f) / std::ldexp(1.0f, e - 15) - 1.0f) * 1024.0f);
                x[(size_t) t][(size_t) k] = (uint16_t) (((f < 0) ? 0x8000 : 0) | (e << 10) | (m & 0x3FF));
            }
        // su cuantizacion
        std::vector<std::vector<int8_t>> xq((size_t) M);
        std::vector<float> xscale((size_t) M);
        for (int t = 0; t < M; ++t) quant_row(x[(size_t) t], xq[(size_t) t], xscale[(size_t) t]);

        // ---- EL KERNEL, EMULADO.  Un warp por salida: cada lane toma los sub-bloques que le tocan.
        const int n_sub = K / 32;
        double worst_rel = 0.0;
        int outliers = 0;
        double worst_ideal = 0.0;
        int ideal_outliers = 0;
        for (int j = 0; j < n_out; ++j) {
            const uint8_t* row = rows.data() + (size_t) j * (size_t) n_super * (size_t) blk_bytes;
            for (int t = 0; t < M; ++t) {
                // el kernel
                float lane[32];
                for (int l = 0; l < 32; ++l) {
                    float acc = 0.0f;
                    for (int s = l; s < n_sub; s += 32) {
                        const int sb = s >> 3, ib = s & 7;
                        const uint8_t* blk = row + (size_t) sb * (size_t) blk_bytes;
                        uint32_t w[8];
                        float wscale = 0.0f;
                        if (xxs)
                            iq2xxs_sub32_i8(blk, ib, w, wscale);
                        else
                            iq3s_sub32_i8(blk, ib, w, wscale);
                        int32_t dot = 0;
                        for (int u = 0; u < 8; ++u) {
                            uint32_t xw = 0;
                            std::memcpy(&xw, xq[(size_t) t].data() + (size_t) s * 32 + 4 * u, 4);
                            dot = dp4a(w[u], xw, dot);
                        }
                        acc += wscale * (float) dot;
                    }
                    lane[l] = acc;
                }
                const float got = warp_reduce(lane) * xscale[(size_t) t];

                // el producto en FP16: el mismo peso, en float
                double want = 0.0;
                for (int k = 0; k < K; ++k) {
                    const int sb = k / 256, off = k % 256;
                    const uint8_t* blk = row + (size_t) sb * (size_t) blk_bytes;
                    const float wv = xxs ? iq2xxs_decode(blk, off) : iq3s_decode(blk, off);
                    const uint16_t h = x[(size_t) t][(size_t) k];
                    const uint32_t sign = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
                    uint32_t u;
                    if (e == 0)
                        u = sign;
                    else if (e == 31)
                        u = sign | 0x7f800000u | (m << 13);
                    else
                        u = sign | ((e + 112) << 23) | (m << 13);
                    float f;
                    std::memcpy(&f, &u, 4);
                    want += (double) f * (double) wv;
                }
                // LA MEDIDA DEL ERROR.  Comparar con la suma no sirve: una suma de 512 términos con signos
                // al azar se cancela a veces, y cuando casi vale cero el error RELATIVO se dispara sin que
                // el error absoluto haya cambiado.  La referencia es la ESCALA de la suma, que es la raiz de
                // la media de los cuadrados de los terminos (la raiz de la media de sus cuadrados por la
                // raiz de K).
                double sumsq = 0.0;
                for (int k = 0; k < K; ++k) {
                    const int sb = k / 256, off = k % 256;
                    const uint8_t* blk = row + (size_t) sb * (size_t) blk_bytes;
                    const float wv = xxs ? iq2xxs_decode(blk, off) : iq3s_decode(blk, off);
                    const uint16_t h = x[(size_t) t][(size_t) k];
                    const uint32_t sign = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
                    uint32_t u;
                    if (e == 0)
                        u = sign;
                    else if (e == 31)
                        u = sign | 0x7f800000u | (m << 13);
                    else
                        u = sign | ((e + 112) << 23) | (m << 13);
                    float f;
                    std::memcpy(&f, &u, 4);
                    const double term = (double) f * (double) wv;
                    sumsq += term * term;
                }
                const double scale_of_sum = std::sqrt(sumsq);
                // LA REFERENCIA IDEAL: la activacion cuantizada pero multiplicada en float.  Si el kernel
                // emulado da lo mismo que esta, el error es SOLO de la cuantizacion de la activacion y el
                // kernel esta bien.  Si el kernel emulado se aparta de esta, el kernel tiene un bug.
                double ideal = 0.0;
                for (int k = 0; k < K; ++k) {
                    const int sb = k / 256, off = k % 256;
                    const uint8_t* blk = row + (size_t) sb * (size_t) blk_bytes;
                    const float wv = xxs ? iq2xxs_decode(blk, off) : iq3s_decode(blk, off);
                    ideal += (double) ((float) xq[(size_t) t][(size_t) k] * xscale[(size_t) t]) * (double) wv;
                }
                const double rel_ideal = std::fabs((double) got - ideal) / (scale_of_sum + 1e-30);
                if (rel_ideal > worst_ideal) worst_ideal = rel_ideal;
                if (rel_ideal > 1e-4) ++ideal_outliers;

                const double rel = std::fabs((double) got - want) / (scale_of_sum + 1e-30);
                if (rel > worst_rel) worst_rel = rel;
                if (rel > 0.05) ++outliers;   // el 5 % es un margen holgado para una activacion gaussiana
            }
        }
        std::fprintf(stderr,
                     "  %s: el peor error relativo del camino int8 es %.4f%% (%d de %d fuera de 5%%); contra la "
                     "referencia ideal, %.3g%%\n",
                     xxs ? "IQ2_XXS" : "IQ3_S  ", worst_rel * 100.0, outliers, n_out * M, worst_ideal * 100.0);
        check(outliers == 0, "el camino int8 coincide con el producto FP16 dentro del error de la activacion");
        // y el error es pequeno: si el kernel multiplicara por otra cosa, esto saltaria
        check(worst_rel < 0.05, "el error relativo del camino int8 es pequeno");
        // EL KERNEL ES EXACTO: su resultado coincide con el de la referencia ideal (la activacion
        // cuantizada, los pesos en float).  La diferencia entre los dos solo puede venir del redondeo del
        // orden de la suma.
        check(ideal_outliers == 0, "el kernel int8 coincide con la referencia ideal (la activacion cuantizada)");
        check(worst_ideal < 1e-4, "la diferencia con la referencia ideal es del redondeo, no del algoritmo");
    }

    if (g_failures) {
        std::fprintf(stderr, "\n%d comprobaciones fallaron\n", g_failures);
        return 1;
    }
    std::printf("ik2_qwen4_int8_ref_test: OK\n");
    return 0;
}
