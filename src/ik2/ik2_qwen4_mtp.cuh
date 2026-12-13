#pragma once
// ik2_qwen4_mtp.cuh - the MTP (multi-token-prediction) block of a Qwen4-35B-A3B artefact.
//
// The model is 40 trunk layers PLUS one MTP block, counted in block_count (41) and subtracted by
// nextn_predict_layers (strata::Qwen4ExpGuard::qwen4_35b_a3b, include/strata/artifact/gguf_reader.hpp).
// The MTP block shares the target's embedding and output head; what it owns is its own weights.
//
// WHAT THE BLOCK DOES (engine/src/hy4flash_gguf/mtp.cu:440-443, the same shape for a Qwen4 MTP):
//
//   e     = embedding[token]                      (the target's embedding, gathered)
//   h     = the target's hidden from the PREVIOUS token
//   e     = rms_norm(e,  nextn.enorm.weight)
//   h     = rms_norm(h,  nextn.hnorm.weight)
//   joined= concat(e, h)                          2d wide
//   state = joined @ nextn.eh_proj.weight          2d -> d
//   ... then a block whose shape is the target's (its attn_norm, its attention, its MoE), ...
//   ... and the logits come from the TARGET's output head (nextn.shared_head_norm.weight + the lm head).
//
// The block is a DRAFTER, not a second model: it proposes tokens ahead of the target, and the target
// verifies them.  ik2's own drafter seam (src/ik2/ik2_drafter.cuh, Kind::kDspark/kSuffix/kHybrid) is where
// a proposal would come from; what is missing was the block that produces them.
//
// The weights, the norm folding and the two norms' weight names are the part worth pinning down: `enorm`
// normalises the EMBEDDING and `hnorm` the PREVIOUS HIDDEN, and neither is the block's attn_norm.
#include <cstdint>

namespace ik2::qwen4 {

/// The MTP block's own weights.  Every field is a raw row-major matrix, FP32 - the loader dequantises on the
/// way in, exactly as for the trunk's projections.
struct MtpWeights {
    /// [d][2d], BF16 as raw bits: the projection that joins the embedding with the previous hidden.  The
    /// loader dequantises the trunk's projections to FP16; this one is read as BF16 by
    /// strata::kernels::bf16_gemv_fp32_mmvf, the same route the trunk's output projection takes.
    const uint16_t* eh_proj = nullptr;
    int64_t eh_proj_rows = 0;   // d, the n_out
    int64_t eh_proj_cols = 0;   // 2d, the n_in
    /// [hc] and [hc]: the two input norms.  The same width as the residual stack.
    const float* enorm = nullptr;
    const float* hnorm = nullptr;
    /// [hc]: the norm the draft head reads its logits under.
    const float* shared_head_norm = nullptr;
};

/// The block's own parameters, from the geometry.
struct MtpParams {
    int64_t d = 0;              // the width, the same as the trunk's
    int64_t hc = 0;             // the residual stack width, which may differ from d
};

/// The two norms and the join, on one token.  `e` and `h` are the embedding row and the previous hidden;
/// `joined` is 2d wide and `state` d wide.  Returns false when a pointer is null or the shapes do not fit.
bool mtp_join(const MtpWeights& w, const MtpParams& p, const float* e, const float* h, float* joined,
              float* state, float eps);

/// The MTP draft's shape: how many tokens ahead the block proposes.  The GGUF does not carry a number for it
/// beyond the single block; a draft of one token is what the block gives without a loop, and the target
/// verifies.  `want` is clamped to the block's capacity; zero means "off".
inline int mtp_draft_depth(int want) { return want <= 0 ? 0 : (want > 1 ? 1 : want); }

/// The block's own weight names, for a loader that wants to check them before reading.  `blk.<b>.nextn.*`
/// in the artefact.
const char* const kMtpEhProj = "nextn.eh_proj.weight";
const char* const kMtpEnorm = "nextn.enorm.weight";
const char* const kMtpHnorm = "nextn.hnorm.weight";
const char* const kMtpSharedHeadNorm = "nextn.shared_head_norm.weight";

}  // namespace ik2::qwen4