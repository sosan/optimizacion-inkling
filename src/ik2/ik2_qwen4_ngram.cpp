// ik2_qwen4_ngram.cpp - the PLE n-gram hash, the canonical implementation.
//
// This is the engine's own code (engine/src/kernels/ngram.cpp:96-171), brought over WITHOUT the rest of that
// file: the PleTable, the SSD reader for the 28.8 GB table and the format catalogue are not needed here, and
// they would drag in <sys/mman.h> and the GGUF reader for a file this engine does not open.
//
// The hash is the one place in this model where a wrong bit is silently plausible, so the rules are written
// down where they are implemented (include/strata/kernels/ngram.hpp has the long version):
//
//   * XOR, not sum: two equal tokens with equal multipliers cancel to zero under XOR and double under sum.
//   * `% vocab_size`, not `& (vocab_size - 1)`: the vocab sizes are not powers of two.
//   * `prev` is OLDEST FIRST and the window is [token, newest predecessor, older predecessor], so the
//     predecessor s positions back is at index (n_prev - s).  The other reading walks the window backwards and
//     still produces indices in range.
//   * the cut is evaluated BEFORE the value is stored, and it stores the EOS id: the position whose
//     predecessor was EOS is ITSELF EOS, so the history is one token shorter than "cut afterwards" would give.
//   * a missing predecessor is TOKEN_NULL, tested as t < 0.  Token id 0 is a REAL token.
#include "strata/kernels/ngram.hpp"

#include "strata/kernels/f16_bits.hpp"

#include <cstring>

namespace strata::kernels {

namespace {
const int8_t kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
}  // namespace

PleConsts ple_artifact_consts() {
    PleConsts c{};
    c.mult[0] = 23703573157769ull;
    c.mult[1] = 20109073645365ull;
    c.mult[2] = 8052911324071ull;
    // The artifact's head_vocab_sizes.  These are NOT an arithmetic sequence - the differences are 20, 10,
    // 14, 12, 4, 6, 8, 4, 12, 14, 40, 6, 6, 2, 10 - and the offsets are their running sum.  The reference's
    // own selftest uses 20000003 + 10*i, which is a DIFFERENT function.
    static const uint64_t kVocab[PLE_N_HEADS] = {
        20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
        20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171};
    static const uint64_t kOffset[PLE_N_HEADS] = {
        0,        20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
        160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275};
    for (int i = 0; i < PLE_N_HEADS; ++i) {
        c.vocab[i] = kVocab[i];
        c.offset[i] = kOffset[i];
    }
    return c;
}

uint64_t ngram_mixed(const int64_t* ctx, const uint64_t* mult, int n) {
    // The first term is an ASSIGNMENT and the rest are XORed into it, which is how the source writes it.
    // Every product wraps mod 2^64.
    uint64_t mixed = static_cast<uint64_t>(ctx[0]) * mult[0];
    for (int j = 1; j < n; ++j) mixed ^= static_cast<uint64_t>(ctx[j]) * mult[j];
    return mixed;
}

void ngram_rows(const int32_t* tokens, const int32_t* prev, int n_tokens, const PleConsts& c, uint32_t* out) {
    const int n_prev = NGRAM_SIZE - 1;
    for (int i = 0; i < n_tokens; ++i) {
        int64_t ctx[NGRAM_SIZE];
        // A slot with no token stands for the image token when the file names one, and the EOS when it does
        // not.  The greedy path never passes a negative token, but a draft's unverified slots can.
        ctx[0] = tokens[i] >= 0 ? tokens[i] : (c.image_tok != 0 ? (int64_t) c.image_tok : (int64_t) c.eos);
        bool cut = false;
        for (int s = 1; s < NGRAM_SIZE; ++s) {
            // `prev` is OLDEST FIRST, so predecessor `s` positions back is entry (n_prev - s): s=1 reads the
            // NEWEST.
            const int32_t t = cut ? TOKEN_NULL : prev[i * n_prev + (n_prev - s)];
            // The cut is evaluated BEFORE the value is stored, so the position whose predecessor was EOS is
            // itself EOS.  The EOS is the file's (`ple.eos_token_id`), which happens to equal the artifact's.
            cut = cut || t < 0 || t == c.eos;
            ctx[s] = cut ? c.eos : t;
        }
        // The heads are (n-2)*HEADS_PER_NGRAM.., so the last window's last head is the column
        // (NGRAM_SIZE-2)*HEADS_PER_NGRAM + HEADS_PER_NGRAM - 1 = PLE_N_HEADS - 1.  The bound is still
        // written because a file whose `heads_per_ngram` disagrees with the window would otherwise walk
        // off the end of `out`, and the artifact's own guard is exactly this.
        for (int n = 2; n <= NGRAM_SIZE; ++n) {
            const uint64_t mixed = ngram_mixed(ctx, c.mult, n);
            const int base = (n - 2) * HEADS_PER_NGRAM;
            for (int g = 0; g < HEADS_PER_NGRAM; ++g) {
                const int h = base + g;
                if (h >= PLE_N_HEADS) break;
                // c.vocab and c.offset are the FILE's, not the artifact's: the GSQ-RCO files declare
                // head_vocab_sizes starting at 10000019 and head_offsets at 0, 10000019, 20000098, which is
                // a different table from the one pinned below, and reading the pinned one would address rows
                // that do not exist in the table the file points at.
                // A head whose vocab size is 0 would make the modulo a division by zero - a SIGFPE that
                // takes the process down instead of a wrong row.  The geometry rejects such a file when
                // it can, but the hash is also reachable with a hand-built `PleConsts`, so the guard is
                // here too: the row falls to the head's own offset, which the gather reads as zeros when
                // the table is shorter than that.
                const uint64_t vocab = c.vocab[h];
                const uint64_t row = (vocab > 0) ? (mixed % vocab + c.offset[h]) : c.offset[h];
                out[static_cast<size_t>(i) * PLE_N_HEADS + h] = static_cast<uint32_t>(row);
            }
        }
    }
}

int iq4nl_code(int code) { return kIq4Nl[code & 15]; }

void iq4nl_dequant_row(const uint8_t* row, float* out160) {
    for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
        const uint8_t* blk = row + static_cast<size_t>(b) * 18;
        uint16_t dbits;
        std::memcpy(&dbits, blk, 2);
        // The scale is an FP16.
        const float d = f32_from_f16(dbits);
        const uint8_t* qs = blk + 2;
        // SPLIT HALVES: qs[j] holds elements j and j+16, not 2j and 2j+1.
        for (int j = 0; j < 16; ++j) {
            out160[b * 32 + j] = d * static_cast<float>(kIq4Nl[qs[j] & 0x0F]);
            out160[b * 32 + j + 16] = d * static_cast<float>(kIq4Nl[qs[j] >> 4]);
        }
    }
}

}  // namespace strata::kernels