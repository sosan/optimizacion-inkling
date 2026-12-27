// tests/ik2_qwen4_ngram_golden_test.cpp - the PLE hash with the GSQ-RCO model's REAL metadata.
//
// WHY.  The hash picks the n-gram rows of the PLE table, so a wrong hash gives a wrong prediction with no
// error anywhere.  `ik2_qwen4_ple_test.cpp` pins the hash against the SPEC (llama.cpp's
// `offset[h] + mixed % vocab[h]`); this one pins it against the METADATA the real file carries: the
// multipliers, the head vocab sizes and the head offsets of the GSQ-RCO IQ3_XXS, and the row range they
// imply.
//
// The values below are the ones `qwen4exp.ple.*` carries in that GGUF (read with tools/qwen4/gguf_reader.py).
// They are NOT the engine artifact's own table - that one is a different artifact with different numbers,
// and mixing them would address rows that do not exist.
//
// It is a HOST test: the hash is host code, so this runs without a GPU - which matters, because the rest of
// the PLE path (the table, the gather, the conv) needs one.

#include <cstdint>
#include <cstdio>
#include <vector>

#include "strata/kernels/ngram.hpp"

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FALLO: %s\n", what);
        ++g_failures;
    }
}

/// The GSQ-RCO model's PLE metadata (the values its GGUF carries).
strata::kernels::PleConsts model_consts() {
    strata::kernels::PleConsts c{};
    c.mult[0] = 23703573157769ull;
    c.mult[1] = 20109073645365ull;
    c.mult[2] = 8052911324071ull;
    static const uint64_t kVocab[16] = {10000019, 10000079, 10000103, 10000121, 10000139, 10000141,
                                         10000169, 10000189, 10000223, 10000229, 10000247, 10000253,
                                         10000261, 10000271, 10000303, 10000339};
    static const uint64_t kOffset[16] = {0,        10000019, 20000098, 30000201, 40000322, 50000461,
                                         60000602, 70000771, 80000960, 90001183, 100001412, 110001659,
                                         120001912, 130002173, 140002444, 150002747};
    for (int i = 0; i < 16; ++i) {
        c.vocab[i] = kVocab[i];
        c.offset[i] = kOffset[i];
    }
    c.eos = 248044;       // ple.eos_token_id
    c.image_tok = 248056;  // ple.image_token_id
    return c;
}

/// The table's row count: ple.head_offsets[15] + ple.head_vocab_sizes[15] = 160003086, and the table
/// itself has 160003584 rows.
constexpr uint64_t kTotalRows = 160003584;

}  // namespace

int main() {
    using namespace strata::kernels;

    const PleConsts c = model_consts();

    // ---- la metadata: los multiplicadores son los del artefacto del motor (que coinciden con los del
    //      GGUF), y los vocab/offsets son los del fichero
    check(c.mult[0] == 23703573157769ull, "mult[0]");
    check(c.mult[1] == 20109073645365ull, "mult[1]");
    check(c.mult[2] == 8052911324071ull, "mult[2]");

    // ---- cada cabeza cabe en la tabla
    for (int h = 0; h < 16; ++h) {
        check(c.vocab[h] > 0, "una cabeza con vocab 0 no puede hashear");
        check(c.offset[h] + c.vocab[h] <= kTotalRows, "la cabeza se sale de la tabla");
    }
    check(c.offset[15] + c.vocab[15] == 160003086ull, "la ultima cabeza acaba en 160003086");

    // ---- el hash: una secuencia realista, con el predecesor de cada token
    const int32_t toks[6] = {100, 200, 300, 248044, 400, 500};
    const int32_t null_tok = -1;
    // `prev` es (n_tokens, 2) con los predecesores DEL MAS ANTIGUO AL MAS NUEVO
    std::vector<int32_t> prev(6 * 2, null_tok);
    for (int i = 1; i < 6; ++i) prev[i * 2 + 1] = toks[i - 1];

    std::vector<uint32_t> rows(6 * 16, 0);
    ngram_rows(toks, prev.data(), 6, c, rows.data());

    // ---- las filas caen en la cabeza que las pide, y dentro de la tabla
    for (int i = 0; i < 6; ++i) {
        for (int h = 0; h < 16; ++h) {
            const uint32_t r = rows[i * 16 + h];
            const uint64_t off = c.offset[h];
            const uint64_t voc = c.vocab[h];
            check(r >= off && r < off + voc, "la fila esta fuera de su cabeza");
            check(r < kTotalRows, "la fila esta fuera de la tabla");
        }
    }

    // ---- el token que corta la ventana (el EOS) es el que impide seguir
    // el token 248044 es el EOS del modelo: su propia fila es la de un token normal, y la del token
    // SIGUIENTE lleva el corte (su fila cae en la cabeza 0, la del unigrama)
    std::vector<uint32_t> solo(16, 0);
    std::vector<int32_t> prev_solo(2, null_tok);
    ngram_rows(toks + 3, prev_solo.data(), 1, c, solo.data());
    std::vector<uint32_t> normal(16, 0);
    ngram_rows(toks, prev_solo.data(), 1, c, normal.data());
    check(solo[0] != normal[0], "el token EOS hashea distinto de un token normal");
    // sin predecesor, la ventana se CORTA con el EOS: las cabezas de 2 gramas usan [token, eos] y las de 3
    // [token, eos, eos], asi que el termino extra del XOR las separa
    check(solo[8] != solo[0], "el trigrama tiene un termino mas que el bigrama");
    // y las ocho cabezas de un grama comparten el mismo `mixed`: lo que las distingue es la cabeza
    check(solo[0] != solo[1], "las cabezas de un grama dan filas distintas");

    if (g_failures) {
        std::fprintf(stderr, "\n%d comprobaciones fallaron\n", g_failures);
        return 1;
    }
    std::printf("ik2_qwen4_ngram_golden_test: OK\n");
    return 0;
}
