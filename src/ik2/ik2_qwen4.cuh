// src/ik2/ik2_qwen4.cuh - the qwen4exp path of the ik2 engine: it wires the qwen4exp kernel headers that sit
// dormant under include/strata/kernels/ (ple, ngram, gdn, gr, qsa, mrope, the native_* set, routers) into the
// main build, and reads the model's geometry from the GGUF's qwen4exp.* keys instead of the inkling2 ones.
//
// Slice 1: dims + architecture guard + header wiring.  The compute path (GDN/QSA/PLE/HC/MoE kernels) lands on
// top of these headers next; until then ik2_main refuses a qwen4exp file with a precise message after the guard.
#pragma once

#include <string>

#include "strata/artifact/gguf_reader.hpp"

// the qwen4exp kernel set, compiled into this target (this include list IS the wiring: a header that rots
// breaks the build here, not at token 4000)
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gdn.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_flash_attn.hpp"
#include "strata/kernels/native_gdn.hpp"
#include "strata/kernels/native_gdn_preprocess.hpp"
#include "strata/kernels/native_gr_norm.hpp"
#include "strata/kernels/native_gr_postops.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_qsa_score.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/router_sigmoid.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/shared_expert.hpp"

namespace ik2::qwen4 {

/// The qwen4exp geometry, all of it from the GGUF (nothing hardcoded: Qwen3.8-Flash-Next is 48/2560/24/2,
/// Qwen4-35B-A3B is 41/2048/16/2 with head dim 256 - the engine must not assume either).
struct Dims {
    int n_layer = 0;        // qwen4exp.block_count (includes the MTP block)
    int nextn = 0;          // qwen4exp.nextn_predict_layers
    int embd = 0;           // qwen4exp.embedding_length
    int heads = 0;          // qwen4exp.attention.head_count
    int kv_heads = 0;       // qwen4exp.attention.head_count_kv
    int head_dim = 0;       // qwen4exp.attention.key_length
    int experts = 0;        // qwen4exp.expert_count
    int experts_used = 0;   // qwen4exp.expert_used_count
    int ffn = 0;            // qwen4exp.expert_feed_forward_length
    int shared_ffn = 0;     // qwen4exp.expert_shared_feed_forward_length
    int ctx = 0;            // qwen4exp.context_length
    int vocab = 0;          // token_embd.weight's shape[1]
    int ssm_state = 0, ssm_groups = 0, ssm_rank = 0, ssm_inner = 0, ssm_conv = 0;
    int ple_ngram = 0;      // qwen4exp.ple.ngram_size (0: no PLE layer)
};

/// Reads `d` from the file's qwen4exp.* keys; false + err on a missing key.
bool load_dims(const strata::GgufFile& g, Dims& d, std::string& err);

/// The guard profile for the file's model: Qwen4-35B-A3B gets its own dims, anything else the default
/// (Qwen3.8-Flash-Next) profile - check_architecture then refuses a mismatch with a precise error.
strata::Qwen4ExpGuard guard_for(const strata::GgufFile& g);

/// Runs guard + dims and returns the one-line summary ik2_main prints; empty err on success.
std::string probe(const strata::GgufFile& g, Dims& d, std::string& err);

/// How many qwen4exp headers this target compiles (compile-time proof the wiring is live).
int wired_headers();

} // namespace ik2::qwen4
