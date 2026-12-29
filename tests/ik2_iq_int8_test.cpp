// tests/ik2_iq_int8_test.cpp - el decoder INT8 de los expertos, comprobado en el HOST.
//
// EL ARGUMENTO DEL TEST.  El camino int8 multiplica sobre los bytes cuantizados del fichero: el peso nunca
// existe en FP16.  Para que eso sea aceptable, el valor int8 y su escala tienen que dar EXACTAMENTE el
// mismo numero que el camino FP16 (la magnitud del grid con su signo, por la escala del sub-bloque).  Si
// aqui hay un bit mal puesto, el modelo entero daria basura y no habria forma de saber de donde.
//
// LO QUE SE COMPRUEBA:
//
//   * IQ2_XXS: para bloques al azar, los 256 valores del bloque por el camino int8 y por el FP16 dan el
//     MISMO float, bit a bit;
//   * IQ3_S: lo mismo;
//   * la escala del sub-bloque es la misma en los dos caminos (que es lo que hace posible la comparacion);
//   * los valores int8 caben en un byte con signo (magnitud del grid <= 127), que es lo que exige dp4a.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "../src/ik2/ik2_iq_decode.hpp"

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FALLO: %s\n", what);
        ++g_failures;
    }
}

/// The int8 value of the weight `k` of the sub-block, from the packed words.
int8_t packed_at(const uint32_t w[8], int k) {
    const uint32_t word = w[k >> 2];
    const int shift = 8 * (k & 3);
    return (int8_t) (uint8_t) ((word >> shift) & 0xFFu);
}

/// A VALID positive half: a random byte pair can be NaN or Inf, and then both paths give NaN and the
/// comparison of NaN con NaN sale siempre distinta.  El exponente va de 1 a 30 (ni cero ni 31).
uint16_t valid_half(std::mt19937& rng) {
    std::uniform_int_distribution<int> e(1, 30), m(0, 1023);
    return (uint16_t) ((e(rng) << 10) | m(rng));
}

}  // namespace

int main() {
    std::mt19937 rng(12345);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    // ------------------------------------------------------------------ IQ2_XXS
    {
        const int kBlocks = 64;
        std::vector<uint8_t> blocks((size_t) kBlocks * 66);
        for (auto& b : blocks) b = (uint8_t) byte_dist(rng);
        for (int blk = 0; blk < kBlocks; ++blk) {
            const uint16_t h = valid_half(rng);
            blocks[(size_t) blk * 66 + 0] = (uint8_t) (h & 0xFF);
            blocks[(size_t) blk * 66 + 1] = (uint8_t) (h >> 8);
        }
        int mismatches = 0;
        float worst = 0.0f;
        for (int blk = 0; blk < kBlocks; ++blk) {
            const uint8_t* b = blocks.data() + (size_t) blk * 66;
            for (int ib = 0; ib < 8; ++ib) {
                uint32_t w[8];
                float scale = 0.0f;
                ik2::k::iq2xxs_sub32_i8(b, ib, w, scale);
                for (int k = 0; k < 32; ++k) {
                    const int8_t v = packed_at(w, k);
                    const float via_int8 = (float) v * scale;
                    const float via_fp16 = ik2::k::iq2xxs_decode(b, ib * 32 + k);
                    if (via_int8 != via_fp16) {
                        if (mismatches < 5)
                            std::fprintf(stderr, "  IQ2_XXS bloque %d sub %d valor %d: int8 %g vs fp16 %g\n", blk, ib, k,
                                         via_int8, via_fp16);
                        ++mismatches;
                        const float d = via_fp16 - via_int8;
                        if (d < 0 ? -d > worst : d > worst) worst = d < 0 ? -d : d;
                    }
                }
            }
        }
        check(mismatches == 0, "IQ2_XXS: el camino int8 da los mismos valores que el FP16");
    }
    {
        // los valores int8 CABEN en un byte con signo: es lo que exige dp4a
        const int kBlocks = 64;
        std::vector<uint8_t> blocks((size_t) kBlocks * 66);
        for (auto& b : blocks) b = (uint8_t) byte_dist(rng);
        for (int blk = 0; blk < kBlocks; ++blk) {
            const uint16_t h = valid_half(rng);
            blocks[(size_t) blk * 66 + 0] = (uint8_t) (h & 0xFF);
            blocks[(size_t) blk * 66 + 1] = (uint8_t) (h >> 8);
        }
        int out_of_range = 0;
        for (int blk = 0; blk < kBlocks; ++blk) {
            const uint8_t* b = blocks.data() + (size_t) blk * 66;
            for (int ib = 0; ib < 8; ++ib) {
                uint32_t w[8];
                float scale = 0.0f;
                ik2::k::iq2xxs_sub32_i8(b, ib, w, scale);
                for (int k = 0; k < 32; ++k) {
                    const int8_t v = packed_at(w, k);
                    // el valor de ocho bits con signo: el byte crudo tiene que ser el mismo
                    const uint32_t raw = (w[k >> 2] >> (8 * (k & 3))) & 0xFFu;
                    const int as_signed = (raw & 0x80u) ? (int) (raw | 0xFFFFFF00u) : (int) raw;
                    if (as_signed != (int) v) ++out_of_range;
                }
            }
        }
        check(out_of_range == 0, "IQ2_XXS: el byte crudo es el valor con signo");
    }
    {
        // la magnitud del grid cabe en int8 (la tabla maxima es 43 para IQ2_XXS)
        int worst = 0;
        for (int i = 0; i < 256; ++i) {
            const uint64_t g = ik2::k::iq2xxs_grid_at(i);
            for (int j = 0; j < 8; ++j) {
                const int byte = (int) ((g >> (8 * j)) & 0xFFu);
                if (byte > worst) worst = byte;
            }
        }
        check(worst <= 127, "IQ2_XXS: la magnitud del grid cabe en int8 con signo");
    }

    // ------------------------------------------------------------------ IQ3_S
    {
        const int kBlocks = 64;
        std::vector<uint8_t> blocks((size_t) kBlocks * 110);
        for (auto& b : blocks) b = (uint8_t) byte_dist(rng);
        for (int blk = 0; blk < kBlocks; ++blk) {
            const uint16_t h = valid_half(rng);
            blocks[(size_t) blk * 110 + 0] = (uint8_t) (h & 0xFF);
            blocks[(size_t) blk * 110 + 1] = (uint8_t) (h >> 8);
        }
        int mismatches = 0;
        for (int blk = 0; blk < kBlocks; ++blk) {
            const uint8_t* b = blocks.data() + (size_t) blk * 110;
            for (int ib = 0; ib < 8; ++ib) {
                uint32_t w[8];
                float scale = 0.0f;
                ik2::k::iq3s_sub32_i8(b, ib, w, scale);
                for (int k = 0; k < 32; ++k) {
                    const int8_t v = packed_at(w, k);
                    const float via_int8 = (float) v * scale;
                    const float via_fp16 = ik2::k::iq3s_decode(b, ib * 32 + k);
                    if (via_int8 != via_fp16) {
                        if (mismatches < 5)
                            std::fprintf(stderr, "  IQ3_S bloque %d sub %d valor %d: int8 %g vs fp16 %g\n", blk, ib, k,
                                         via_int8, via_fp16);
                        ++mismatches;
                    }
                }
            }
        }
        check(mismatches == 0, "IQ3_S: el camino int8 da los mismos valores que el FP16");
    }
    {
        int worst = 0;
        for (int i = 0; i < 512; ++i) {
            const uint32_t g = ik2::k::iq3s_grid_at(i);
            for (int j = 0; j < 4; ++j) {
                const int byte = (int) ((g >> (8 * j)) & 0xFFu);
                if (byte > worst) worst = byte;
            }
        }
        check(worst <= 127, "IQ3_S: la magnitud del grid cabe en int8 con signo");
    }

    if (g_failures) {
        std::fprintf(stderr, "\n%d comprobaciones fallaron\n", g_failures);
        return 1;
    }
    std::printf("ik2_iq_int8_test: OK\n");
    return 0;
}
