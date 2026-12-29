// tests/ik2_qwen4_int8_experts_test.cpp - el camino int8 de los expertos, sin GPU.
//
// LO QUE SE COMPRUEBA:
//
//   * los decodificadores int8 dan EXACTAMENTE los mismos pesos que los FP16 (esto lo hace
//     tests/ik2_iq_int8_test.cpp, aqui se comprueba que la DECLARACION existe y que los dos formatos
//     del artifact estan cubiertos);
//   * el camino int8 esta COMPLETO: cuantiza la activacion, multiplica gate, up y down, y el camino de
//     FP16 sigue en pie como alternativa (es lo que permite comparar los dos en la misma maquina);
//   * el camino int8 esta APAGADO por defecto: los numeros del motor no cambian sin que se pida;
//   * la geometria: la fila de la matriz del experto son K pesos, y el kernel se lanza con el numero de
//     filas y el ancho que la matriz tiene (un error ahi multiplica por el expert equivocado).
#include <cstdio>
#include <cstring>
#include <string>

#include "../src/ik2/ik2_qwen4_int8.cuh"
#include "../src/ik2/ik2_block_geom.hpp"

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FALLO: %s\n", what);
        ++g_failures;
    }
}

std::string read_file(const char* path) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) return std::string();
    std::string s;
    char buf[8192];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
    std::fclose(f);
    return s;
}

}  // namespace

int main() {
    // ---- los dos formatos del artifact tienen camino int8
    check(ik2::qwen4::iq8_type_supported((uint32_t) ik2::k::kIQ2_XXS), "IQ2_XXS tiene camino int8");
    check(ik2::qwen4::iq8_type_supported((uint32_t) ik2::k::kIQ3_S), "IQ3_S tiene camino int8");
    // y los que no, no
    check(!ik2::qwen4::iq8_type_supported((uint32_t) ik2::k::kQ4_K), "Q4_K no tiene camino int8");
    check(!ik2::qwen4::iq8_type_supported((uint32_t) ik2::k::kQ8_0), "Q8_0 no tiene camino int8");

    // ---- EL CODIGO DEL CAMINO
    {
        const std::string cu = read_file("src/ik2/ik2_qwen4_experts.cu");
        check(!cu.empty(), "el archivo de los expertos se puede leer");
        if (!cu.empty()) {
            // las tres matrices del camino int8
            check(cu.find("iq8_gemm(raw,") != std::string::npos, "gate se multiplica en int8");
            check(cu.find("iq8_gemm(raw + w.off_up()") != std::string::npos, "up se multiplica en int8");
            check(cu.find("iq8_gemm(raw + w.off_down()") != std::string::npos, "down se multiplica en int8");
            // la activacion, cuantizada antes de multiplicar
            check(cu.find("quant_rows_i8(xg") != std::string::npos,
                  "la activacion del grupo se cuantiza (gate y up)");
            check(cu.find("quant_rows_i8(s.h16") != std::string::npos,
                  "la activacion de down se cuantiza");
            // el camino de FP16 sigue en pie
            check(cu.find("k::decode_f16((int) w.type_gate") != std::string::npos,
                  "el camino de FP16 sigue en pie (es la alternativa)");
            // Y el int8 no se enciende solo: lo decide el flag.
            check(cu.find("g_int8_experts &&") != std::string::npos,
                  "el camino int8 pide el flag (no se enciende solo)");
        }
    }
    {
        // EL FLAG, APAGADO POR DEFECTO.  Si se encendiera sin querer, el motor daria numeros distintos
        // de los que daba antes, y eso no se puede saber sin comparar dos ejecuciones.
        const std::string cu = read_file("src/ik2/ik2_qwen4_experts.cu");
        check(cu.find("static bool g_int8_experts = false;") != std::string::npos,
              "el camino int8 nace apagado");
        const std::string main_cu = read_file("src/ik2/ik2_main.cu");
        check(main_cu.find("--int8-experts") != std::string::npos, "la CLI lo enciende con --int8-experts");
        check(main_cu.find("expert_int8_enable(") != std::string::npos, "la CLI lo enciende de verdad");
    }
    {
        // LA GEOMETRIA DE LA FILA.  La matriz del experto es [n_out][K]: la fila son K pesos, y sus bytes
        // son el stride del experto partido por las filas.  Si el kernel recibiera la fila equivocada,
        // multiplicaria por el peso de otro experto (y no habria ningun fallo, solo numeros raros).
        const std::string cu = read_file("src/ik2/ik2_qwen4_experts.cu");
        check(cu.find("w.stride_gate / (uint64_t) nff") != std::string::npos,
              "la fila de gate son los bytes del stride partidas por las filas");
        check(cu.find("w.stride_up / (uint64_t) nff") != std::string::npos,
              "la fila de up son los bytes del stride partidos por las filas");
        check(cu.find("w.stride_down / (uint64_t) ne") != std::string::npos,
              "la fila de down son los bytes del stride partidos por las filas");
    }
    {
        // EL KERNEL: un warp por salida, y la carga coalesced de la fila a la compartida.
        const std::string cu = read_file("src/ik2/ik2_qwen4_int8.cu");
        check(!cu.empty(), "el kernel se puede leer");
        if (!cu.empty()) {
            check(cu.find("__dp4a") != std::string::npos, "la multiplicacion es dp4a");
            check(cu.find("__shfl_down_sync") != std::string::npos, "la reduccion del warp es un shuffle");
            check(cu.find("127.0f / mx_all") != std::string::npos,
                  "la escala de la activacion es el maximo de la fila dividido entre 127");
            check(cu.find("iq2xxs_sub32_i8") != std::string::npos, "el kernel decodifica IQ2_XXS");
            check(cu.find("iq3s_sub32_i8") != std::string::npos, "el kernel decodifica IQ3_S");
            // el byte de la activacion que se multiplica tiene que estar en el rango de int8
            check(cu.find("if (q > 127) q = 127;") != std::string::npos, "la activacion se satura a 127");
        }
    }

    if (g_failures) {
        std::fprintf(stderr, "\n%d comprobaciones fallaron\n", g_failures);
        return 1;
    }
    std::printf("ik2_qwen4_int8_experts_test: OK\n");
    return 0;
}
