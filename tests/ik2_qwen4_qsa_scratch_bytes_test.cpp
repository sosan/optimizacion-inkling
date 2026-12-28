// tests/ik2_qwen4_qsa_scratch_bytes_test.cpp - the single-token QSA scratch's formula.
//
// WHY.  `qsa_scratch_bytes` (the header) and the carve (the loader) are two files: if they disagree, the
// carve under-allocates and the overflow is a heap overflow that only shows up when the cache is deep.
// The batch scratch has had this cross-check since it was written; the single-token one had nothing, and
// it was never carved at all - so nothing noticed.
//
// This test checks the FORMULA against the sizes the reference engine uses (`qsa_buffers_init`, in
// `engine/src/core/layer.cpp`), for the GSQ-RCO's real geometry.  It cannot run the carve: that needs a
// device, so the cross-check of the two lives in the loader itself (it refuses to load if they differ).

#include <cstdint>
#include <cstdio>

#include "ik2_qwen4_batch.cuh"
#include "ik2_qwen4_qsa.cuh"

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FALLO: %s\n", what);
        ++g_failures;
    }
}

}  // namespace

int main() {
    // ---- la geometria real del GSQ-RCO
    ik2::qwen4::Geometry g;
    g.n_embd = 2048;
    g.n_head = 16;
    g.n_head_kv = 2;
    g.head_dim = 256;
    g.idx_q_heads = 4;
    g.idx_key_dim = 128;
    g.idx_block = 4;
    g.idx_top_k = 2048;

    // ---- un contexto de 4096 celdas
    const int64_t max_cells = 4096;
    // la capacidad de la seleccion: lo que `qsa_selection_width` da para estos numeros
    const int64_t cap = std::min<int64_t>(max_cells, g.idx_top_k + g.idx_block - 1);
    check(cap == 2051, "la capacidad de la seleccion");

    const uint64_t bytes = ik2::qwen4::qsa_scratch_bytes(g, max_cells, cap);

    // ---- el desglose, campo por campo, con los TAMANOS de la referencia (`qsa_buffers_init`)
    const uint64_t nh = g.n_head, nkv = g.n_head_kv, hd = g.head_dim;
    const uint64_t idx_dim = g.idx_key_dim, idx_nh = g.idx_q_heads;
    uint64_t expected = 0;
    expected += nh * 2 * hd * 4;            // q_full: el query Y la puerta
    expected += nh * hd * 4;                // q
    expected += nkv * hd * 4;               // k
    expected += nkv * hd * 4;               // v
    expected += idx_dim * 4;                // idx_raw
    expected += idx_nh * idx_dim * 4;       // q_idx
    expected += (uint64_t) max_cells * 4;   // cell_scores: una puntuacion por celda
    expected += (uint64_t) cap * 4;         // ids: las celdas elegidas
    expected += (uint64_t) cap * nkv * hd * 2;  // k_scratch
    expected += (uint64_t) cap * nkv * hd * 2;  // v_scratch
    expected += nh * hd * 4;                // attn
    expected += nh * (uint64_t) cap * 4;    // attn_w: un peso por (cabeza, celda elegida)
    expected += nh * hd * 4;                // out
    expected += nh * hd * 2;                // out16
    check(bytes == expected, "la formula del scratch QSA de un token no coincide con el desglose");

    // ---- las celdas reunidas son la parte dominante: son las que hacen crecer el scratch con el contexto
    const uint64_t gathered = (uint64_t) cap * nkv * hd * 2 * 2;
    check(gathered > bytes / 2, "las celdas reunidas deberian ser la parte dominante del scratch");

    // ---- el scratch del LOTE tiene que ser MAS grande que el de un token (B filas)
    const int64_t B = 24;
    const uint64_t batch_bytes = ik2::qwen4::batch_scratch_bytes(g, B, max_cells, cap);
    check(batch_bytes > bytes, "el scratch del lote deberia ser mas grande que el de un token");

    // ---- un contexto mas grande necesita mas scratch (las puntuaciones son por celda)
    const uint64_t bigger = ik2::qwen4::qsa_scratch_bytes(g, 8192, cap);
    check(bigger > bytes, "un contexto mas grande deberia necesitar mas scratch");
    check(bigger - bytes == (uint64_t) (8192 - max_cells) * 4,
          "la diferencia deberian ser solo las puntuaciones de las celdas de mas");

    if (g_failures) {
        std::fprintf(stderr, "\n%d comprobaciones fallaron\n", g_failures);
        return 1;
    }
    std::printf("ik2_qwen4_qsa_scratch_bytes_test: OK (%llu B para un token)\n", (unsigned long long) bytes);
    return 0;
}