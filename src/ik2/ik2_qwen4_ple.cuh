#pragma once
// ik2_qwen4_ple.cuh - the PLE (n-gram) block of a Qwen4-35B-A3B artefact.
//
// The PLE is the block that reads the model's OWN n-gram table: for every token it gathers sixteen rows
// (a bigram head and a trigram head per pair) and mixes them into a residual-stack update.
//
// WHAT THE BLOCK DOES (include/strata/kernels/ple.hpp, the header Strata wrote for it):
//
//   key       = grouped_norm(ple_key   @ emb)          hc_dim, per-stream RMS then a [n_embd,hc] gamma
//   query     = grouped_norm(hidden,   ple_norm_query)
//   value     = ple_value @ emb                        n_embd
//   s[c]      = sum_d(key[c]*query[c]) / sqrt(n_embd)
//   gate[c]   = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))     signed square root, then sigmoid
//   gated[c]  = value * gate[c]                        value broadcast over the hc streams
//   normalized= grouped_norm(gated, ple_norm_conv)     <-- THE CONV INPUT
//   conv      = sum_k kW[k][c] * padded[hist + t - (kern-1-k)*dil][c]
//   out       = hidden + gated + silu(conv)
//
// Two things that header insists on, and that a port has to keep:
//
//   * `normalized` IS THE CONV INPUT, not the gated values.  The reference's own docstring calls the conv
//     input "the padded gated values" while the source pads `normalized` - and the source is what runs.
//   * The history is ROW-FASTEST WITHIN A CHANNEL: `hist[row + NG_HIST*channel]`.  It is a reshape of the
//     ggml state whose ne0 is the history row, so the transposed reading is not a style choice but a
//     different tensor.
//
// The n-gram HASH is the other half, and it is host-only by construction ("ggml has no int64 and no xor").
// It is also the one place in this model where a wrong bit is silently plausible.  It lives in
// strata::kernels (include/strata/kernels/ngram.hpp) and is implemented by src/ik2/ik2_qwen4_ngram.cpp, the
// engine's own code; this header only names the geometry.
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"

#include <cstdint>

namespace ik2::qwen4 {

// The geometry, as the artifact's own constants (include/strata/kernels/ngram.hpp:31-48).
inline constexpr int kPleNEmbD = strata::kernels::NG_N_EMBD;   // 2560
inline constexpr int kPleHeadDim = strata::kernels::PLE_HEAD_DIM;   // 160
inline constexpr int kPleNgramSize = strata::kernels::NGRAM_SIZE;   // 3
inline constexpr int kPleHeadsPerNgram = strata::kernels::HEADS_PER_NGRAM;   // 8
inline constexpr int kPleNHeads = strata::kernels::PLE_N_HEADS;   // 16
inline constexpr int kPleConvKernel = strata::kernels::PLE_CONV_KERNEL;   // 4
inline constexpr int kPleHc = strata::kernels::NG_HC;   // 4
inline constexpr int kPleHcDim = strata::kernels::NG_HC_DIM;   // 10240
inline constexpr int kPleHist = strata::kernels::NG_HIST;   // 9
inline constexpr int kPleDil = strata::kernels::NGRAM_SIZE;   // 3: the conv's dilation
inline constexpr int32_t kPleTokenNull = strata::kernels::TOKEN_NULL;   // -1
inline constexpr int32_t kPleEosTokenId = strata::kernels::PLE_EOS_TOKEN_ID;
inline constexpr float kPleRmsEps = strata::kernels::NG_RMS_EPS;

/// The block's weight names, for a loader that checks them before reading.
const char* const kPleKey = "blk.1.ple_key.weight";
const char* const kPleValue = "blk.1.ple_value.weight";
const char* const kPleNormKey = "blk.1.ple_norm_key.weight";
const char* const kPleNormQuery = "blk.1.ple_norm_query.weight";
const char* const kPleNormConv = "blk.1.ple_norm_conv.weight";
const char* const kPleConv1d = "blk.1.ple_conv1d.weight";
const char* const kPleTable = "per_layer_token_embd.weight";

}  // namespace ik2::qwen4