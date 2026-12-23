// ik2_qwen4_ple_test.cpp - the PLE's hash and its block, on the host.
//
// The hash is the one place in this model where a wrong bit is silently plausible, so the test asserts each
// of its properties as OBSERVABLE behaviour - not the implementation.
#include "ik2_qwen4_ple_ref.cuh"

#include <cstdio>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); return 1; } } while (0)

namespace {

constexpr float kEps = 1e-6f;
/// The artifact's own window: eight heads per n-gram width, sixteen columns in all.
constexpr int kHeadsPerNgram = 8;

}  // namespace

int main() {
    using namespace ik2::qwen4;

    // ---- the hash is XOR, not sum.
    {
        const uint64_t mult[3] = {5, 5, 7};
        const int64_t ctx[3] = {1, 1, 2};
        // Under XOR: (1*5) ^ (1*5) ^ (2*7) = 0 ^ 14 = 14.
        // Under sum: 5 + 5 + 14 = 24.
        CHECK(ref::ngram_mixed(ctx, mult, 3) == 14);
    }

    // ---- the rows: the modulo, not a mask.  The vocab sizes are not powers of two, so `& (v-1)` would be
    // a different function; with a vocab of 20000003 the two disagree on most inputs.
    {
        strata::kernels::PleConsts c = ref::ple_artifact_consts();
        // A vocab that is not a power of two, so a mask is visibly wrong.
        strata::kernels::PleConsts t = c;
        t.vocab[0] = 20000003;
        t.offset[0] = 0;
        const int32_t tokens[1] = {7};
        const int32_t prev[2] = {3, 5};
        uint32_t out[kPleNHeads] = {};
        ref::ngram_rows(tokens, prev, 1, t, out);
        CHECK(out[0] < t.vocab[0]);
        // Recompute by hand: the window is [token, newest predecessor, older predecessor], and `prev` is
        // OLDEST FIRST, so the newest predecessor is prev[1].  The bigram window is the window's first two.
        const int64_t ctx[2] = {tokens[0], prev[1]};
        const uint64_t m = ref::ngram_mixed(ctx, t.mult, 2);
        CHECK(out[0] == static_cast<uint32_t>(t.offset[0] + m % t.vocab[0]));
        // A mask would give a different answer for at least one of the heads.
        const uint64_t masked = m & (t.vocab[0] - 1);
        CHECK(masked != m % t.vocab[0]);
    }

    // ---- a missing predecessor is TOKEN_NULL (t < 0), and token id 0 is a REAL token.
    {
        strata::kernels::PleConsts c = ref::ple_artifact_consts();
        const int32_t tokens[1] = {0};          // token id 0 is real
        const int32_t prev[2] = {kPleTokenNull, 4};
        uint32_t out[kPleNHeads] = {};
        ref::ngram_rows(tokens, prev, 1, c, out);
        // The null is at the OLDEST position, so the cut reaches only the trigram window: the bigram window
        // is [token, newest predecessor], which the null does not touch.
        const int32_t prev2[2] = {3, 4};
        uint32_t out2[kPleNHeads] = {};
        ref::ngram_rows(tokens, prev2, 1, c, out2);
        CHECK(out[0] == out2[0]);                       // the bigram heads are untouched
        CHECK(out[kPleNHeads - 1] != out2[kPleNHeads - 1]);   // the trigram heads see the cut
    }

    // ---- the cut propagates BACKWARDS through the window: an EOS at the NEWEST position reaches the
    // older one too, so the bigram window changes as well.
    {
        strata::kernels::PleConsts c = ref::ple_artifact_consts();
        const int32_t tokens[1] = {5};
        const int32_t eos_newest[2] = {4, kPleEosTokenId};
        const int32_t plain[2] = {4, 9};
        uint32_t a[kPleNHeads] = {}, b[kPleNHeads] = {};
        ref::ngram_rows(tokens, eos_newest, 1, c, a);
        ref::ngram_rows(tokens, plain, 1, c, b);
        CHECK(a[0] != b[0]);                                   // the bigram window changed
        CHECK(a[kPleNHeads - 1] != b[kPleNHeads - 1]);         // and the trigram one
    }

    // ---- an EOS at the OLDEST position reaches only the trigram window (the bigram window is
    // [token, newest predecessor]).
    {
        strata::kernels::PleConsts c = ref::ple_artifact_consts();
        const int32_t tokens[1] = {11};
        const int32_t with_eos[2] = {kPleEosTokenId, 4};
        const int32_t without[2] = {3, 4};
        uint32_t a[kPleNHeads] = {}, b[kPleNHeads] = {};
        ref::ngram_rows(tokens, with_eos, 1, c, a);
        ref::ngram_rows(tokens, without, 1, c, b);
        CHECK(a[0] == b[0]);
        CHECK(a[kPleNHeads - 1] != b[kPleNHeads - 1]);
    }

    // ---- the token's OWN eos does not cut its own context: only the predecessors are examined.
    {
        strata::kernels::PleConsts c = ref::ple_artifact_consts();
        const int32_t eos_token[1] = {kPleEosTokenId};
        const int32_t prev[2] = {3, 4};
        uint32_t a[kPleNHeads] = {};
        ref::ngram_rows(eos_token, prev, 1, c, a);
        const int32_t other[1] = {12};
        uint32_t b[kPleNHeads] = {};
        ref::ngram_rows(other, prev, 1, c, b);
        CHECK(a[0] != b[0]);   // the token itself is in the mix, so the rows differ
    }

    // ---- the IQ4_NL codebook has no -8 in this version of ggml.
    {
        CHECK(ref::iq4nl_code(0) == -127);
        CHECK(ref::iq4nl_code(7) == -10);
        CHECK(ref::iq4nl_code(8) == 1);
        CHECK(ref::iq4nl_code(15) == 113);
    }

    // ---- the nibble order is SPLIT-HALF: byte j carries elements j and j+16, not 2j and 2j+1.
    {
        std::vector<uint8_t> row(90, 0);
        // Block 0: the scale is an FP16 (1.0 is 0x3C00).  Two bytes with four DIFFERENT codebook values, so
        // the split-half order and the interleaved order cannot be confused:
        //   byte 0 = 0x08 -> low nibble 8 (value 1),   high nibble 0 (value -127)
        //   byte 1 = 0x72 -> low nibble 2 (value -83),  high nibble 7 (value -10)
        row[0] = 0x00;
        row[1] = 0x3C;
        row[2] = 0x08;
        row[3] = 0x72;
        std::vector<float> out(kPleHeadDim, 0.0f);
        ref::iq4nl_dequant_row(row.data(), out.data());
        // The nibble order is SPLIT-HALF: byte j carries element j and element j+16 - not 2j and 2j+1.  The
        // interleaved reading would put the high nibble on element 1, and produce a perfectly plausible
        // embedding of the wrong 160 values.
        CHECK(out[0] == 1.0f);      // byte 0's low nibble
        CHECK(out[1] == -83.0f);    // byte 1's low nibble, NOT byte 0's high nibble
        CHECK(out[16] == -127.0f);  // byte 0's high nibble, on element 16 and not on element 1
        CHECK(out[17] == -10.0f);   // byte 1's high nibble
    }

    // ---- the block: the result is hidden + gated + silu(conv), and the conv input is NORMALIZED.
    {
        const int n_embd = kPleNEmbD, hc_dim = kPleHcDim;
        strata::kernels::PleWeights w;
        std::vector<uint16_t> key(static_cast<size_t>(hc_dim) * n_embd, 0);
        std::vector<uint16_t> val(static_cast<size_t>(n_embd) * n_embd, 0);
        std::vector<float> nkey(static_cast<size_t>(hc_dim), 1.0f);
        std::vector<float> nquery(static_cast<size_t>(hc_dim), 1.0f);
        std::vector<float> nconv(static_cast<size_t>(hc_dim), 1.0f);
        std::vector<uint16_t> conv_w(static_cast<size_t>(kPleConvKernel) * hc_dim, 0);
        w.key_bf16 = key.data();
        w.value_bf16 = val.data();
        w.norm_key = nkey.data();
        w.norm_query = nquery.data();
        w.norm_conv = nconv.data();
        w.conv1d_f16 = conv_w.data();

        // The key projection's row 0 is all ones, so key[0] is the sum of the embedding.
        for (int i = 0; i < n_embd; ++i) key[static_cast<size_t>(i)] = 0x3F80;
        // The value projection's row 0 is all ones too.
        for (int i = 0; i < n_embd; ++i) val[static_cast<size_t>(i)] = 0x3F80;

        std::vector<float> emb(static_cast<size_t>(n_embd), 1.0f);
        std::vector<float> hidden(static_cast<size_t>(hc_dim), 0.0f);
        std::vector<float> hist(static_cast<size_t>(kPleHist) * hc_dim, 0.0f);

        strata::kernels::PleOut out;
        std::vector<float> key_o(static_cast<size_t>(hc_dim)), value_o(static_cast<size_t>(n_embd));
        std::vector<float> gate_o(static_cast<size_t>(kPleHc)), gated_o(static_cast<size_t>(hc_dim));
        std::vector<float> norm_o(static_cast<size_t>(hc_dim)), conv_o(static_cast<size_t>(hc_dim));
        std::vector<float> result_o(static_cast<size_t>(hc_dim));
        out.key = key_o.data();
        out.value = value_o.data();
        out.gate = gate_o.data();
        out.gated = gated_o.data();
        out.normalized = norm_o.data();
        out.conv = conv_o.data();
        out.result = result_o.data();

        ref::ple_block(w, emb.data(), hidden.data(), hist.data(), out, kEps);

        // The embedding is all ones and the key weight's row 0 is all ones, so the key's row 0 is n_embd
        // before the norm.  The grouped norm divides the STREAM by its RMS, and the stream holds one
        // non-zero out of n_embd, so the peak comes out at sqrt(n_embd).
        CHECK(std::abs(key_o[0] - std::sqrt(static_cast<float>(n_embd))) < 1e-2f);
        // The value is NOT normalised: its row 0 is the plain sum, n_embd.
        CHECK(std::abs(value_o[0] - static_cast<float>(n_embd)) < 1e-3f);
        // The gate is a sigmoid of a signed square root, so it is in (0, 1) and never exactly 0 or 1.
        for (int c = 0; c < kPleHc; ++c) CHECK(gate_o[c] > 0.0f && gate_o[c] < 1.0f);
        // The gated row is the value broadcast over the streams, times the gate.
        CHECK(std::abs(gated_o[0] - value_o[0] * gate_o[0]) < 1e-4f);
        // The normalized row is the grouped norm of the gated one, so its stream has unit RMS - that is the
        // property, and it holds whatever the gated row was.
        {
            double sum = 0;
            for (int d = 0; d < n_embd; ++d) sum += static_cast<double>(norm_o[d]) * norm_o[d];
            const double rms = std::sqrt(sum / n_embd);
            CHECK(std::abs(rms - 1.0) < 1e-3);
        }
        // The conv is zero (the weight is zero and the history is zero), so silu(0) = 0 and the result is
        // hidden + gated.
        CHECK(std::abs(conv_o[0]) < 1e-6f);
        CHECK(std::abs(result_o[0] - (hidden[0] + gated_o[0])) < 1e-4f);
    }

    // ---- the history advance shifts the rows and appends the new one.
    {
        const int hc_dim = kPleHcDim;
        // The layout is `hist[row + NG_HIST*channel]`: the row varies fastest inside each channel.
        std::vector<float> hist(static_cast<size_t>(kPleHist) * hc_dim, 0.0f);
        for (int c = 0; c < hc_dim; ++c)
            for (int r = 0; r < kPleHist; ++r)
                hist[static_cast<size_t>(c) * kPleHist + r] = static_cast<float>(r + 1);
        std::vector<float> normalized(static_cast<size_t>(hc_dim), 99.0f);
        ref::ple_history_advance(hist.data(), normalized.data());
        // The oldest row is gone: row 0 now holds what row 1 held.
        CHECK(hist[0] == 2.0f);
        // The new row is the LAST one of every channel.
        CHECK(hist[static_cast<size_t>(kPleHist - 1)] == 99.0f);
        CHECK(hist[static_cast<size_t>(1) * kPleHist + kPleHist - 1] == 99.0f);
    }

    // ---- the geometry is RUNTIME: a model's own metadata says its dimensions, and the derived ones follow.
    {
        // A GSQ-RCO-shaped geometry: 2048 wide, gathered rows of 128.
        Geometry g;
        g.n_embd = 2048;
        g.ple_head_dim = 128;
        strata::kernels::PleGeom p = ple_geom(g);
        CHECK(p.n_embd == 2048);
        CHECK(p.head_dim == 128);
        CHECK(p.hc_dim() == 4 * 2048);
        CHECK(p.n_heads() == (3 - 1) * 8);
        CHECK(p.hist() == (4 - 1) * 3);
        CHECK(p.dil() == 3);
        CHECK(p.row_bytes() == (uint64_t) (128 / 32) * 18);
        CHECK(p.valid());
        // It is NOT the artifact's: the width alone says so, and the artifact's own geometry IS.
        CHECK(!strata::kernels::ple_is_artifact(p));
        CHECK(strata::kernels::ple_is_artifact(strata::kernels::kPleArtifactGeom));
        // A geometry the kernels cannot use is refused by `valid()`.
        strata::kernels::PleGeom bad = p;
        bad.head_dim = 100;   // not a multiple of 32
        CHECK(!bad.valid());
    }

    // ---- the block runs on a SMALL, non-artifact geometry: every property above holds there too, which is
    // what says the dimensions are parameters and not the constants they started as.
    {
        const int n_embd = 64, hc = 2, hc_dim = 128, nhist = 2;   // conv_kernel 2, ngram_size 2 -> hist 2
        strata::kernels::PleGeom g;
        g.n_embd = n_embd;
        g.head_dim = 32;
        g.ngram_size = 2;
        g.heads_per_ngram = 1;
        g.conv_kernel = 2;
        g.hc = hc;
        CHECK(g.valid());
        CHECK(g.hist() == nhist);

        strata::kernels::PleWeights w;
        std::vector<uint16_t> key(static_cast<size_t>(hc_dim) * n_embd, 0);
        std::vector<uint16_t> val(static_cast<size_t>(n_embd) * n_embd, 0);
        std::vector<float> nkey(static_cast<size_t>(hc_dim), 1.0f);
        std::vector<float> nquery(static_cast<size_t>(hc_dim), 1.0f);
        std::vector<float> nconv(static_cast<size_t>(hc_dim), 1.0f);
        std::vector<uint16_t> conv_w(static_cast<size_t>(g.conv_kernel) * hc_dim, 0);
        w.key_bf16 = key.data();
        w.value_bf16 = val.data();
        w.norm_key = nkey.data();
        w.norm_query = nquery.data();
        w.norm_conv = nconv.data();
        w.conv1d_f16 = conv_w.data();
        for (int i = 0; i < n_embd; ++i) key[static_cast<size_t>(i)] = 0x3F80;
        for (int i = 0; i < n_embd; ++i) val[static_cast<size_t>(i)] = 0x3F80;

        std::vector<float> emb(static_cast<size_t>(n_embd), 1.0f);
        std::vector<float> hidden(static_cast<size_t>(hc_dim), 0.0f);
        std::vector<float> hist(static_cast<size_t>(nhist) * hc_dim, 0.0f);
        strata::kernels::PleOut out;
        std::vector<float> key_o(static_cast<size_t>(hc_dim)), value_o(static_cast<size_t>(n_embd));
        std::vector<float> gate_o(static_cast<size_t>(hc)), gated_o(static_cast<size_t>(hc_dim));
        std::vector<float> norm_o(static_cast<size_t>(hc_dim)), conv_o(static_cast<size_t>(hc_dim));
        std::vector<float> result_o(static_cast<size_t>(hc_dim));
        out.key = key_o.data();
        out.value = value_o.data();
        out.gate = gate_o.data();
        out.gated = gated_o.data();
        out.normalized = norm_o.data();
        out.conv = conv_o.data();
        out.result = result_o.data();

        ref::ple_block(w, emb.data(), hidden.data(), hist.data(), out, kEps, g);

        // The same three properties as the artifact geometry, at the small dimensions.
        CHECK(std::abs(key_o[0] - std::sqrt(static_cast<float>(n_embd))) < 1e-2f);
        CHECK(std::abs(value_o[0] - static_cast<float>(n_embd)) < 1e-3f);
        for (int c = 0; c < hc; ++c) CHECK(gate_o[c] > 0.0f && gate_o[c] < 1.0f);
        {
            double sum = 0;
            for (int d = 0; d < n_embd; ++d) sum += static_cast<double>(norm_o[d]) * norm_o[d];
            CHECK(std::abs(std::sqrt(sum / n_embd) - 1.0) < 1e-3);
        }
        CHECK(std::abs(result_o[0] - (hidden[0] + gated_o[0])) < 1e-4f);

        // The history advance honours the small geometry too: nhist rows, row-fastest.
        std::vector<float> h2(static_cast<size_t>(nhist) * hc_dim, 0.0f);
        for (int c = 0; c < hc_dim; ++c)
            for (int r = 0; r < nhist; ++r) h2[static_cast<size_t>(c) * nhist + r] = static_cast<float>(r + 1);
        std::vector<float> normalized(static_cast<size_t>(hc_dim), 99.0f);
        ref::ple_history_advance(h2.data(), normalized.data(), g);
        CHECK(h2[0] == 2.0f);
        CHECK(h2[nhist - 1] == 99.0f);
        CHECK(h2[static_cast<size_t>(1) * nhist + nhist - 1] == 99.0f);
    }

    // ---- the rows come from the FILE's table, not the artifact's pinned one.  These are the real
    // `qwen4exp.ple.head_vocab_sizes` / `head_offsets` of the GSQ-RCO files, and they are a DIFFERENT table
    // from `ple_artifact_consts()`: the artifact starts at 20000003 with offsets 0, 20000003, 40000026, while
    // the files start at 10000019 with offsets 0, 10000019, 20000098.  A hash that read the pinned table
    // would address rows that do not exist in the table the file points at.
    {
        strata::kernels::PleConsts c = ref::ple_artifact_consts();
        const uint64_t file_vocab[16] = {10000019, 10000079, 10000103, 10000121, 10000139, 10000141,
                                         10000169, 10000189, 10000223, 10000229, 10000247, 10000253,
                                         10000261, 10000271, 10000303, 10000339};
        const uint64_t file_offset[16] = {0, 10000019, 20000098, 30000201, 40000322, 50000461,
                                          60000602, 70000771, 80000960, 90001183, 100001412,
                                          110001659, 120001912, 130002173, 140002444, 150002747};
        for (int i = 0; i < 16; ++i) {
            c.vocab[i] = file_vocab[i];
            c.offset[i] = file_offset[i];
        }
        c.eos = 248044;
        const int32_t tokens[3] = {1000, 2000, 3000};
        // OLDEST FIRST, so token 3000's newest predecessor is prev[1] = 2000.
        const int32_t prev[3 * 2] = {-1, -1, 1000, 2000, -1, 3000};
        uint32_t out[3 * kPleNHeads] = {};
        ref::ngram_rows(tokens, prev, 3, c, out);

        // Every one of the sixteen heads, on all three tokens: the row is inside ITS OWN head's range.
        for (int i = 0; i < 3; ++i)
            for (int h = 0; h < kPleNHeads; ++h) {
                CHECK(out[i * kPleNHeads + h] >= file_offset[h]);
                CHECK(out[i * kPleNHeads + h] < file_offset[h] + file_vocab[h]);
                // and it is exactly the modulo, recomputed from the window.  `prev` is OLDEST FIRST, so the
                // newest predecessor is prev[2i] and the older one prev[2i+1], and the window is filled
                // position by position with the EOS cut.
                int64_t ctx[3];
                ctx[0] = tokens[i];
                for (int s = 1; s < 3; ++s) {
                    const int32_t p = prev[i * 2 + (2 - s)];  // s=1 newest, s=2 older
                    ctx[s] = p < 0 ? (int64_t) c.eos : (int64_t) p;
                }
                // Every prefix width contributes a head group, so each head is checked at its own width.
                const int base = h / kHeadsPerNgram;
                const uint64_t m = ref::ngram_mixed(ctx, c.mult, base + 2);
                CHECK(out[i * kPleNHeads + h] == static_cast<uint32_t>(file_offset[h] + m % file_vocab[h]));
            }

        // The artifact's pinned table is a DIFFERENT function, so this is not a tautology: at least one head
        // would land outside its range under the pinned offsets.
        strata::kernels::PleConsts a = ref::ple_artifact_consts();
        const int64_t ctx[2] = {1000, (int64_t) c.eos};
        const uint64_t m = ref::ngram_mixed(ctx, a.mult, 2);
        CHECK(a.offset[1] + m % a.vocab[1] >= file_offset[1] + file_vocab[1]);
    }

    // ---- the cut token is the FILE's.  A file whose `ple.eos_token_id` differs cuts at its own token, so
    // the window behind it is empty rather than the artifact's.
    {
        strata::kernels::PleConsts c = ref::ple_artifact_consts();
        c.eos = 77;
        const int32_t tokens[1] = {500};
        // 77 sits at the newest predecessor: the trigram window's predecessor is EOS, and the bigram's is
        // the token itself.
        const int32_t prev[2] = {123, 77};
        uint32_t out[kPleNHeads] = {};
        ref::ngram_rows(tokens, prev, 1, c, out);
        // With the artifact's EOS (248044) the 123 would NOT have cut, so the two answers differ.
        strata::kernels::PleConsts a = ref::ple_artifact_consts();
        uint32_t out2[kPleNHeads] = {};
        ref::ngram_rows(tokens, prev, 1, a, out2);
        bool differs = false;
        for (int h = 0; h < kPleNHeads; ++h) differs = differs || out[h] != out2[h];
        CHECK(differs);
    }

    // ---- a head with no vocab must not take the process down.  The hash takes `mixed % vocab`, and a
    // zero divisor is SIGFPE: the file would be refused by the geometry, but the hash is reachable with a
    // hand-built `PleConsts` too, and the row it produces must still be defined.
    {
        strata::kernels::PleConsts c = ref::ple_artifact_consts();
        c.vocab[3] = 0;
        c.offset[3] = 12345;
        const int32_t tokens[1] = {7};
        const int32_t prev[2] = {11, 13};
        uint32_t out[kPleNHeads] = {};
        ref::ngram_rows(tokens, prev, 1, c, out);
        // The head with no vocab falls to its own offset, and the others are unaffected.
        CHECK(out[3] == 12345);
        strata::kernels::PleConsts d = ref::ple_artifact_consts();
        uint32_t ref_out[kPleNHeads] = {};
        ref::ngram_rows(tokens, prev, 1, d, ref_out);
        CHECK(out[0] == ref_out[0]);
        CHECK(out[15] == ref_out[15]);
    }

    std::printf("ik2_qwen4_ple_test: all OK\n");
    return 0;
}