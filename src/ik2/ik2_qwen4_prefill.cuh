#pragma once
// ik2_qwen4_prefill.cuh - the PREFILL path of the qwen4exp model: a chunk of T tokens instead of one.

#include <cstdint>
//
// The decode path (src/ik2/ik2_qwen4_gdn.cuh and its siblings) is one token at a time.  The prompt is the
// same arithmetic over T tokens, and three of its steps are NOT the decode step repeated:
//
//   * the GDN's CONV is a 4-tap causal filter over the chunk, so the tokens share their history;
//   * the GDN's RECURRENCE is a serial chain: token t's state is token t-1's state, so the chunk is walked
//     in order and every step depends on the last;
//   * the ROUTER runs over the chunk's tokens at once, and each token's experts are a different set.
//
// What the engine does for a prompt is a production machine (engine/src/prefill/prefill.cpp, 10.5k lines,
// with a chunked expert ring, an SSD-backed table and a HostMMQ path).  What is HERE is the arithmetic:
// the four kernels below, with the geometry as parameters, and a host reference that pins the semantics
// without a GPU.
//
// THE LAYOUTS, which are the part a port has to get right:
//
//   ab      [T, 2*HV]     the first HV are the gate's, the second HV the beta's
//   dt      [HV]          the per-head time step
//   ssm_a   [HV]          the per-head decay scale
//   gate    [T, HV]       softplus(ab + dt) * ssm_a, BEFORE the exponential
//   beta    [T, HV]       sigmoid(ab[:, HV:])
//   qkv     [T, C]        q | k | v, the concatenation, C = 2*HK*S + HV*S
//   h       [T, C]        the conv's output (SiLU applied to the WHOLE thing)
//   hist    [C, 3]        the conv's history, channel-major: channel c's three oldest inputs
//   conv_w  [C, 4]        the conv's taps, four per channel
//   state   (S, HV, S)    state[(i * HV + h) * S + j], j fastest
//   oc      [T, HV, S]    the recurrence's output, already scaled by 1/sqrt(S)
//   logits  [T, n_expert] the router's scores
//   ids     [T, top_k]    the experts, best first
//   weights [T, top_k]    their softmax weights, renormalised over the selected ones
namespace ik2::qwen4 {

/// The GDN's geometry.  Everything is a parameter: the kernels take the dimensions at run time, so the same
/// code serves any qwen4exp artefact.
struct GdnChunkGeom {
    int64_t h_k = 0;     // the q/k heads
    int64_t h_v = 0;     // the value heads
    int64_t s = 0;       // the state size (the rows and the columns)
    int64_t c = 0;       // the conv channels: 2*h_k*s + h_v*s
};

/// The gates and the betas for the chunk.
///
/// gate = softplus(ab[t][h] + dt[h]) * ssm_a[h], beta = sigmoid(ab[t][HV + h]).
///
/// The softplus is SATURATED: `v > 20 ? v : log1p(exp(v))`, which is what keeps exp from overflowing.  A
/// plain softplus of a large v returns inf and the gate becomes inf.
void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T,
               int64_t h_v, void* stream);

/// The 4-tap causal conv over the chunk, with SiLU.
///
/// h[t][c] = silu(v0*w0 + v1*w1 + v2*w2 + x*w3), where v0..v2 are the three inputs before t (from the
/// history when t < 3) and x is the input at t.  The history is UPDATED to the chunk's last three inputs.
///
/// The SiLU is on the whole conv output, BEFORE the q|k|v split: the decode path does the same, and doing
/// it after the split is the same arithmetic on different data.
void gdn_conv(float* hist, const float* qkv, const float* conv_w, float* h, int64_t T, int64_t c, void* stream);

/// The L2 norm of the q and k heads of every token.  The v heads are NOT normalised.
///
/// h[t][head*S + i] = h[t][head*S + i] / sqrt(sum_i h[t][head*S + i]^2 + eps), for the 2*h_k heads.
void gdn_l2(float* h, int64_t T, const GdnChunkGeom& g, float eps, void* stream);

/// The recurrence over the chunk, in order.
///
/// For every value head h and every state column j:
///
///     W[:,j] = exp(gate[t][h]) * W[:,j] + k[t][h][:,j] * delta
///     delta  = (v[t][h][j] - exp(gate[t][h]) * (k[t][h] . W[:,j])) * beta[t][h]
///     o[t]   = sum_i W[i,j] * q[t][h][i]
///
/// and the output is o * 1/sqrt(S).  The q and k heads are paired with the value head by MODULO (h % h_k),
/// not by interleaving; the engine's own header carries the switch and the grouped form is only for the
/// q4lite target, not for the GGUF path.
///
/// The state is left in place for the next chunk.
void gdn_recurrence(float* state, const float* h, const float* gate, const float* beta, float* oc, int64_t T,
                    const GdnChunkGeom& g, void* stream);

/// The router over the chunk: a softmax over ALL the experts, the top `top_k` of them, and their weights
/// renormalised over those ten.
///
/// The ties go to the LOWER id, which is what makes the selection deterministic.
void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, int top_k,
           void* stream);

}  // namespace ik2::qwen4