// src/ik2/ik2_qwen4.cu - the qwen4exp path's translation unit: including ik2_qwen4.cuh here compiles the whole
// qwen4exp header set into the inkling-custom-engine target (CUDA and HIP alike), so a broken header fails the
// build instead of a run.
#include "ik2_qwen4.cuh"

#include <cstdio>

namespace ik2::qwen4 {

namespace {
int need(const strata::GgufFile& g, const char* key, int& out, std::string& err) {
    const strata::MetaValue* v = g.get(key);
    if (!v || !v->is_num()) {
        err = std::string("no key ") + key;
        return 0;
    }
    out = (int) v->u;
    return 1;
}
} // namespace

bool load_dims(const strata::GgufFile& g, Dims& d, std::string& err) {
    const std::string a = "qwen4exp.";
    int ok = 1;
    ok &= need(g, (a + "block_count").c_str(), d.n_layer, err);
    ok &= need(g, (a + "nextn_predict_layers").c_str(), d.nextn, err);
    ok &= need(g, (a + "embedding_length").c_str(), d.embd, err);
    ok &= need(g, (a + "attention.head_count").c_str(), d.heads, err);
    ok &= need(g, (a + "attention.head_count_kv").c_str(), d.kv_heads, err);
    ok &= need(g, (a + "attention.key_length").c_str(), d.head_dim, err);
    ok &= need(g, (a + "expert_count").c_str(), d.experts, err);
    ok &= need(g, (a + "expert_used_count").c_str(), d.experts_used, err);
    ok &= need(g, (a + "expert_feed_forward_length").c_str(), d.ffn, err);
    ok &= need(g, (a + "expert_shared_feed_forward_length").c_str(), d.shared_ffn, err);
    ok &= need(g, (a + "context_length").c_str(), d.ctx, err);
    ok &= need(g, (a + "ssm.state_size").c_str(), d.ssm_state, err);
    ok &= need(g, (a + "ssm.group_count").c_str(), d.ssm_groups, err);
    ok &= need(g, (a + "ssm.time_step_rank").c_str(), d.ssm_rank, err);
    ok &= need(g, (a + "ssm.inner_size").c_str(), d.ssm_inner, err);
    ok &= need(g, (a + "ssm.conv_kernel").c_str(), d.ssm_conv, err);
    if (const strata::MetaValue* v = g.get((a + "ple.ngram_size").c_str()); v && v->is_num())
        d.ple_ngram = (int) v->u;
    // vocab from the embedding tensor (GGUF shape order: dim 0 fastest, so [embd, vocab])
    for (const auto& t : g.tensors()) {
        if (t.name == "token_embd.weight" && t.shape.size() == 2) {
            d.vocab = (int) t.shape[1];
            break;
        }
    }
    if (!d.vocab) {
        err = "no token_embd.weight to read the vocab from";
        return false;
    }
    if (!ok) return false;
    if (d.head_dim * d.heads == 0 || d.embd % 64 || d.ffn % 64 || d.experts < d.experts_used)
        err = "unexpected shapes", ok = 0;
    return ok != 0;
}

strata::Qwen4ExpGuard guard_for(const strata::GgufFile& g) {
    // MEASURE the geometry, never trust the name: GSQ-RCO ships `general.name` as "Qwen4 35B A3B
    // GSQ-RCO" - spaces where the model card hyphenates - and the old substring test fell through
    // to the 48-block default, refusing a file this engine does serve.
    return strata::Qwen4ExpGuard::select(g);
}

std::string probe(const strata::GgufFile& g, Dims& d, std::string& err) {
    if (!load_dims(g, d, err)) return {};
    const std::string gerr = strata::check_architecture(g, guard_for(g));
    if (!gerr.empty()) {
        err = "guard: " + gerr;
        return {};
    }
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "qwen4exp: %d layers (+%d MTP), width %d, %d heads / %d kv x %d, %d experts (%d a token), "
                  "ffn %d (+shared %d), ssm %d/%d/%d/%d conv %d, ple ngram %d, ctx %d, vocab %d",
                  d.n_layer, d.nextn, d.embd, d.heads, d.kv_heads, d.head_dim, d.experts, d.experts_used,
                  d.ffn, d.shared_ffn, d.ssm_state, d.ssm_groups, d.ssm_rank, d.ssm_inner, d.ssm_conv,
                  d.ple_ngram, d.ctx, d.vocab);
    return buf;
}

int wired_headers() {
    return 27;   // the qwen4exp kernel includes in ik2_qwen4.cuh (plus gguf_reader.hpp)
}

} // namespace ik2::qwen4
