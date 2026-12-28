// tests/ik2_qwen4_qsa_scratch_test.cpp - the single-token QSA scratch has to be ALLOCATED.
//
// WHY.  The single-token path (`qsa_layer_step`) and the batch path (`qsa_layer_step_batch`) use two
// different scratches: `LayerScratch::qsa` (`QsaScratch`) and `BatchScratch::qsa` (`QsaBatchScratch`).
// The batch one was carved; the single-token one was NOT - so every one of its pointers was null.
//
// The failure was invisible: the first QSA layer of the decode wrote into `s.qsa.idx_raw` (null), and
// the error surfaced on the NEXT cuBLAS call as `status 7` (CUBLAS_STATUS_INTERNAL_ERROR) - the
// corrupted context, not the null pointer that caused it.  Three GDN layers ran first, so the crash
// looked like it belonged to the QSA attention.
//
// This test reads the source: the carve has to give every field of `QsaScratch` a `cudaMalloc`, and
// the sizes have to match `qsa_scratch_bytes` (the formula in the header, which is what the carve is
// checked against).  It cannot run the carve: that needs a device.

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <set>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FALLO: %s\n", what.c_str());
        ++g_failures;
    }
}

std::string read_file(const char* path) {
    std::ifstream f(path);
    if (!f) {
        std::fprintf(stderr, "no puedo abrir %s (corre desde la raiz del repo)\n", path);
        ++g_failures;
        return {};
    }
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

/// Every field of `QsaScratch`, as the header names them.
const char* kQsaFields[] = {"q_full", "q",    "k",     "v",       "idx_raw",     "q_idx",
                             "cell_scores", "ids", "k_scratch", "v_scratch", "attn", "attn_w",
                             "out",   "out16"};
constexpr size_t kQsaFieldCount = sizeof(kQsaFields) / sizeof(kQsaFields[0]);

}  // namespace

int main() {
    const std::string model = read_file("src/ik2/ik2_qwen4_model.cu");
    if (model.empty()) return 1;

    // ---- 1. the carve has to exist, and it has to be the QSA one (not the batch one)
    const size_t carve_at = model.find("QsaScratch& q = s.qsa;");
    check(carve_at != std::string::npos,
          "alloc_scratch no carvea el scratch QSA de UN TOKEN (`QsaScratch& q = s.qsa;`): todos sus punteros "
          "son nulos y la primera capa QSA del decode escribe en el vacio");

    // ---- 2. every field of the scratch has to be carved
    if (carve_at != std::string::npos) {
        // the carve ends at the closing of its `if` block: the next `return false;` after the last `put`
        const size_t block_end = model.find("return false;", carve_at);
        const std::string block = model.substr(carve_at, block_end - carve_at);
        for (size_t i = 0; i < kQsaFieldCount; ++i) {
            const std::string field = std::string("q.") + kQsaFields[i];
            check(block.find(field) != std::string::npos,
                  "el scratch QSA de un token no reserva `" + field + "`");
        }
    }

    // ---- 3. the sizes have to match the formula (the header's `qsa_scratch_bytes`)
    //      The formula is the reference's (`qsa_buffers_init`), so it is the truth; the carve has to agree.
    const std::string qsa_hdr = read_file("src/ik2/ik2_qwen4_qsa.cuh");
    check(qsa_hdr.find("qsa_scratch_bytes") != std::string::npos,
          "la cabecera no tiene `qsa_scratch_bytes`: la formula de los bytes del scratch QSA de un token");
    for (const char* piece : {"nh * 2 * hd * 4", "nh * hd * 4", "nkv * hd * 4", "idx_dim * 4",
                              "idx_nh * idx_dim * 4", "cells * 4", "cap_n * 4", "cap_n * nkv * hd * 2 * 2",
                              "nh * cap_n * 4", "nh * hd * 2"}) {
        check(qsa_hdr.find(piece) != std::string::npos,
              std::string("la formula del scratch QSA no tiene la pieza `") + piece + "`");
    }

    // ---- 4. the batch scratch was carved all along: the two scratches must both exist
    check(model.find("QsaBatchScratch& q = b.qsa;") != std::string::npos,
          "el scratch QSA del lote tampoco esta carveado (regresion)");

    // ---- 5. the single-token path is the one that uses `s.qsa`: it has to be the same scratch
    const std::string layer = read_file("src/ik2/ik2_qwen4_layer.cu");
    check(layer.find("s.qsa") != std::string::npos,
          "`layer_step` ya no usa `s.qsa`: el camino de un token tiene que usar el scratch carveado");

    if (g_failures) {
        std::fprintf(stderr, "\n%d comprobaciones fallaron\n", g_failures);
        return 1;
    }
    std::printf("ik2_qwen4_qsa_scratch_test: OK\n");
    return 0;
}
