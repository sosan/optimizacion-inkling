// ik2_dflash2.cuh - DFlash2 drafter: the host-side contract + the reference math for the device pieces.
//
// DFlash2 (z-lab/dflash, "Block Diffusion for Flash Speculative Decoding") is the drafter Seppia calls `dflash2`
// (src/models/common/dflash2.{h,cpp}; DESIGN.md "5.4" lists dflash2/mtp/Dspark/SuffixIndex/hybrid/none).  It drafts a
// block of `block_size` positions with a block-diffusion model: the draft model's hidden states are conditioned on
// the target's hidden states (gathered from `target_layer_ids`), and the block is filled with a mask token.
//
// This header is HOST-ONLY (no CUDA calls): it holds the hyperparameters, the plan of a propose step, and the
// reference math for the two device pieces, so they can be validated without a GPU:
//
//   1. GroupedDynamicCausalConv (z-lab/dflash dflash/model.py: GroupedDynamicCausalConv + _grouped_dynamic_convolve)
//      a causal grouped convolution whose kernel is partly static (base_kernel) and partly dynamic (projected per
//      token and per group).  It wraps the draft model's attention and MLP ("prepare" before, "finish" after).
//   2. The CandidateSelector (z-lab/dflash dflash/model.py: CandidateSelector.select)
//      picks one of the top_k candidates per position; the pick at position t becomes the predecessor at t+1, so
//      the selection is sequential across positions - that is the kernel that gets fused.
//
// The device implementations live in ik2_dflash2.cu (the conv kernel and the fused selector kernel); the probe
// there validates them against the references below on real hardware.
//
// Naming: this namespace is ik2::dflash2 (the seam's drafter kind is ik2::drafter::Kind::kDflash2).
#pragma once
#include <cstdint>
#include <cmath>
#include <vector>

namespace ik2::dflash2 {

// The drafter's hyperparameters (they live in the drafter checkpoint: RadixArk/Qwen4-35B-A3B-Dflash2, 754 MB).
// The defaults marked "z-lab/dflash" come from the reference implementation's config fallback.
struct Config {
    int block_size          = 16;   // positions drafted per step (z-lab/dflash default)
    int mask_token_id       = -1;   // the token that fills the block (from the checkpoint)
    int num_target_layers   = 0;    // the target model's layer count
    int num_draft_layers    = 0;    // the draft model's layer count
    int conv_kernel_size    = 0;    // DFlash2's GroupedDynamicCausalConv kernel size
    int conv_group_size     = 0;    // DFlash2's GroupedDynamicCausalConv group size
    int selector_rank       = 0;    // CandidateSelector codebook rank
    int selector_top_k      = 0;    // CandidateSelector candidates per position
    float output_multiplier = 1.0f; // z-lab/dflash default
    float input_embedding_scale = 1.0f;  // z-lab/dflash default
    // The target layers whose hidden states condition the draft model.  Empty => build_target_layer_ids().
    std::vector<int> target_layer_ids;
};

// Python's round() is round-half-to-even; build_target_layer_ids() uses it, so a C++ port must match exactly
// (e.g. 18.5 -> 18, not 19).
inline int round_half_even(double x) {
    const double f = std::floor(x);
    const double diff = x - f;
    if (diff > 0.5) return (int) f + 1;
    if (diff < 0.5) return (int) f;
    const long fi = (long) f;
    return (int) ((fi % 2 == 0) ? fi : fi + 1);   // tie -> the even neighbour
}

// The target layers the draft model reads (z-lab/dflash dflash/model.py: build_target_layer_ids).
//   num_draft_layers == 1 -> the middle layer;
//   else -> evenly spread from 1 to num_target_layers - 3 (inclusive), rounded half-to-even.
inline std::vector<int> build_target_layer_ids(int num_target_layers, int num_draft_layers) {
    std::vector<int> ids;
    if (num_target_layers <= 0 || num_draft_layers <= 0) return ids;
    if (num_draft_layers == 1) {
        ids.push_back(num_target_layers / 2);
        return ids;
    }
    const int start = 1;
    const int end = num_target_layers - 3;
    const double span = (double) (end - start);
    for (int i = 0; i < num_draft_layers; ++i) {
        const double v = (double) start + (double) i * span / (double) (num_draft_layers - 1);
        ids.push_back(round_half_even(v));
    }
    return ids;
}

// The draft model's plan for one propose step (the block-diffusion step).
struct ProposePlan {
    int  block_size = 16;          // positions in the block
    int  hidden_size = 0;          // the draft model's hidden size
    int  vocab_size = 0;
    std::vector<int> target_layer_ids;   // the target layers whose hidden states are read
    int  num_draft_layers = 0;
    bool has_mask = false;         // the block is filled with mask_token_id
};

// The plan of one propose step, built from the checkpoint's hyperparameters.
inline ProposePlan build_propose_plan(const Config& cfg, int hidden_size, int vocab_size) {
    ProposePlan p;
    p.block_size = cfg.block_size;
    p.hidden_size = hidden_size;
    p.vocab_size = vocab_size;
    p.num_draft_layers = cfg.num_draft_layers;
    p.has_mask = (cfg.mask_token_id >= 0);
    p.target_layer_ids = cfg.target_layer_ids.empty()
        ? build_target_layer_ids(cfg.num_target_layers, cfg.num_draft_layers)
        : cfg.target_layer_ids;
    return p;
}

// RMSNorm (Qwen3RMSNorm): x * rsqrt(mean(x^2) + eps) * weight.  eps defaults to 1e-6.
inline void rms_norm(const std::vector<float>& x, std::vector<float>& out, int rows, int cols, float eps,
                     const float* weight = nullptr) {
    out.resize((size_t) rows * cols);
    for (int r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (int c = 0; c < cols; ++c) { const double v = x[(size_t) r * cols + c]; ss += v * v; }
        const double inv = 1.0 / std::sqrt(ss / (double) cols + (double) eps);
        for (int c = 0; c < cols; ++c) {
            const size_t i = (size_t) r * cols + c;
            out[i] = (float) (x[i] * inv) * (weight ? weight[c] : 1.0f);
        }
    }
}

// The grouped dynamic causal convolution (z-lab/dflash: _grouped_dynamic_convolve), host reference.
//
//   out[b][t][h] = sum_{o=0}^{min(K, t+1)-1} ( base[o][h] + dyn[b][t][o][g(h)] ) * hidden[b][t-o][h]
//
// with g(h) = h / group_size the group of channel h, base the static kernel (K x H) and dyn the dynamic part
// (batch, length, K, groups).  Causal: t-o < 0 contributes nothing.
inline void grouped_dynamic_convolve(const std::vector<float>& hidden, const std::vector<float>& base,
                                     const std::vector<float>& dyn, std::vector<float>& out,
                                     int batch, int length, int hidden_size, int kernel_size, int group_size) {
    const int groups = hidden_size / group_size;
    out.assign((size_t) batch * length * hidden_size, 0.0f);
    for (int b = 0; b < batch; ++b) {
        for (int t = 0; t < length; ++t) {
            const int kmax = (kernel_size < t + 1) ? kernel_size : (t + 1);
            for (int h = 0; h < hidden_size; ++h) {
                const int g = h / group_size;
                // float accumulation in the same order as the device kernel, so the reference and the kernel agree
                // to the last ulp (the probe compares them with a 1e-4 tolerance).
                float acc = 0.0f;
                for (int o = 0; o < kmax; ++o) {
                    const float v = hidden[((size_t) b * length + (t - o)) * hidden_size + h];
                    const float base_w = base[(size_t) o * hidden_size + h];
                    const float dyn_w = dyn[(((size_t) b * length + t) * kernel_size + o) * groups + g];
                    acc += (base_w + dyn_w) * v;
                }
                out[((size_t) b * length + t) * hidden_size + h] = acc;
            }
        }
    }
}

// The dynamic kernel projection (z-lab/dflash: kernel_projection = Linear(hidden_size, 2*K*groups, bias=False))
// reshaped to (2, K, groups): out[half][o][g] = proj[half*K*groups + o*groups + g].
// The projection itself is a GEMM (the engine's), so this only does the reshape; the host reference below does
// the GEMM naively for validation.
inline void reshape_dynamic_kernel(const std::vector<float>& proj, std::vector<float>& dyn_half0,
                                   std::vector<float>& dyn_half1, int batch, int length, int kernel_size,
                                   int groups) {
    const size_t per_pos = (size_t) kernel_size * groups;
    dyn_half0.assign((size_t) batch * length * per_pos, 0.0f);
    dyn_half1.assign((size_t) batch * length * per_pos, 0.0f);
    for (size_t p = 0; p < (size_t) batch * length; ++p) {
        for (size_t j = 0; j < per_pos; ++j) {
            dyn_half0[p * per_pos + j] = proj[p * 2 * per_pos + j];
            dyn_half1[p * per_pos + j] = proj[p * 2 * per_pos + per_pos + j];
        }
    }
}

// The projection GEMM, host reference: proj[pos][j] = sum_i W[j][i] * x[pos][i], W row-major (out_dim x hidden).
inline void project_kernel(const std::vector<float>& x, const std::vector<float>& w, std::vector<float>& proj,
                           int batch, int length, int hidden_size, int out_dim) {
    proj.assign((size_t) batch * length * out_dim, 0.0f);
    for (int b = 0; b < batch; ++b) {
        for (int t = 0; t < length; ++t) {
            const size_t p = (size_t) b * length + t;
            for (int j = 0; j < out_dim; ++j) {
                double acc = 0.0;
                for (int i = 0; i < hidden_size; ++i)
                    acc += (double) w[(size_t) j * hidden_size + i] * x[p * hidden_size + i];
                proj[p * out_dim + j] = (float) acc;
            }
        }
    }
}

// The DFlash2 candidate-selection settings (z-lab/dflash's config): the block size, the candidates per position,
// the codebook rank and the temperature (0 = greedy).
struct Dflash2Settings {
    int    block_size = 16;   // z-lab/dflash default
    int    top_k      = 8;    // CandidateSelector: candidates per position
    int    rank       = 64;   // CandidateSelector codebook rank (selector_rank)
    int    temperature = 0;   // 0 = greedy (argmax); >0 = sample from scores / temperature
};

// The score of one candidate: unary (the drafter's logit) plus the codebook dot.
inline float dflash2_score(float unary, double dot) { return (float) (unary + dot); }

// argmax over n scores (the greedy pick).  The first maximum wins on ties.
inline int argmax_scores(const float* scores, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) if (scores[i] > scores[best]) best = i;
    return best;
}

// Sample one index from n scores / temperature (the distribution-mode pick).  temperature <= 0 -> greedy.
// rng: a uniform [0, 1) source.
template <class Rng>
inline int sample_index(const float* scores, int n, float temperature, Rng& rng) {
    if (temperature <= 0.0f) return argmax_scores(scores, n);
    float m = scores[0];
    for (int i = 1; i < n; ++i) if (scores[i] > m) m = scores[i];
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += std::exp((scores[i] - m) / temperature);
    const double target = rng() * sum;
    double acc = 0.0;
    for (int i = 0; i < n; ++i) {
        acc += std::exp((scores[i] - m) / temperature);
        if (target <= acc) return i;
    }
    return n - 1;
}

// The selector's dot term for one (predecessor, candidate) pair:
// sum_r pred_codebook[pred][r] * hidden[r] * succ_codebook[cand][r].
inline double dflash2_dot(const float* pred_row, const float* hidden_row, const float* succ_row, int rank) {
    double dot = 0.0;
    for (int r = 0; r < rank; ++r) dot += (double) pred_row[r] * hidden_row[r] * succ_row[r];
    return dot;
}

// The CandidateSelector's score for one (batch, position, candidate) triple:
//   score = unary[position] + sum_r (pred_codebook[pred_token][r] * hidden_proj[position][r]) * succ_codebook[cand][r]
// where pred_codebook / succ_codebook are (vocab_size, rank) embedding tables (z-lab/dflash: CandidateSelector).
inline float selector_score(float unary, const float* pred_row, const float* hidden_row, const float* succ_row,
                            int rank) {
    // float accumulation in the same order as the device kernel, so the reference and the kernel agree bit for bit
    // (the argmax over the candidates would otherwise depend on the last ulp).
    float dot = 0.0f;
    for (int r = 0; r < rank; ++r) dot += pred_row[r] * hidden_row[r] * succ_row[r];
    return unary + dot;
}

// The CandidateSelector's scores for one (batch, position), with the predecessor token given:
//   unary:       (batch, length)          - the drafter's top-k logit per position
//   candidates:  (batch, length, top_k)   - the top_k token ids per position
//   pred_table:  (vocab_size, rank)       - the predecessor codebook
//   succ_table:  (vocab_size, rank)       - the successor codebook
//   hidden_proj: (batch, length, rank)    - the draft model's hidden states, projected to the codebook rank
inline void selector_scores_at(const std::vector<float>& unary, const std::vector<int32_t>& candidates,
                                const std::vector<float>& pred_table, const std::vector<float>& hidden_proj,
                                const std::vector<float>& succ_table, std::vector<float>& scores,
                                int b, int t, int length, int top_k, int rank, int32_t pred_token) {
    scores.resize(top_k);
    const float u = unary[(size_t) b * length + t];
    const float* pred = &pred_table[(size_t) pred_token * rank];
    const float* hid = &hidden_proj[((size_t) b * length + t) * rank];
    for (int k = 0; k < top_k; ++k) {
        const int32_t cand = candidates[((size_t) b * length + t) * top_k + k];
        const float* succ = &succ_table[(size_t) cand * rank];
        scores[k] = selector_score(u, pred, hid, succ, rank);
    }
}

// The full sequential selection (z-lab/dflash: CandidateSelector.select) - the reference the device fused kernel
// is validated against.  At each position the scores decide the token, and that token is the predecessor of the
// next position, so the walk is sequential across the positions.
//   anchors: (batch) - the anchor token each sequence starts from (the predecessor of position 0).
//   path:    (batch, length) - the picked token per position.
inline void selector_run(const std::vector<float>& unary, const std::vector<int32_t>& candidates,
                          const std::vector<float>& pred_table, const std::vector<float>& hidden_proj,
                          const std::vector<float>& succ_table, std::vector<int32_t>& path,
                          int batch, int length, int top_k, int rank, const std::vector<int32_t>& anchors) {
    path.assign((size_t) batch * length, 0);
    std::vector<float> scores;
    for (int b = 0; b < batch; ++b) {
        int32_t pred = anchors[b];
        for (int t = 0; t < length; ++t) {
            selector_scores_at(unary, candidates, pred_table, hidden_proj, succ_table, scores,
                               b, t, length, top_k, rank, pred);
            int best = 0;
            for (int k = 1; k < top_k; ++k) if (scores[k] > scores[best]) best = k;
            const int32_t tok = candidates[((size_t) b * length + t) * top_k + best];
            path[(size_t) b * length + t] = tok;
            pred = tok;
        }
    }
}

}  // namespace ik2::dflash2
