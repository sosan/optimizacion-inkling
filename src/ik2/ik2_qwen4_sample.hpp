// src/ik2/ik2_qwen4_sample.hpp - the sampling of the qwen4 path.
//
// THE ARITHMETIC LIVES HERE, IN THE HEADER, because it is the one piece of the sampling that can be
// CHECKED WITHOUT A GPU: given a list of (logit, token) candidates, which token comes out?  The device's
// part (the top-K of the logits) is in ik2_qwen4_sample.cu.
//
// WHAT IT MATCHES.  The engine's own sampler (ik2_main.cu's `sample_dist` + `sample_from`): the same
// softmax over the candidates' logits divided by the temperature, the same top_p mass cut (the smallest
// prefix of the sorted candidates whose mass reaches top_p), the same top_k cut, and the same tie rule
// (the higher logit first; among equals, the lower token first).
//
// WHY THE CANDIDATES AND NOT THE WHOLE VOCABULARY.  The logits are (n_vocab) floats - 151936 of them for
// this model.  The distribution after the temperature is dominated by the first few dozen, and the top_p
// cut needs the largest ones in order.  So the device picks the top K (K = 64: the top_p cut of a
// distribution this peaked never needs more, and the extra candidates cost nothing) and the host does the
// rest over those.
//
// THE GREEDY PATH.  With a temperature of zero (or below) the sample IS the argmax: the largest logit,
// and among equals the lower token.  That is the same rule the qwen4 path used before it could sample, so
// a run without a temperature produces the same tokens it always did.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace ik2::qwen4 {

/// One candidate of the distribution: its logit and its token.
struct Cand {
    float logit = 0.0f;
    int token = 0;
};

/// How the sample is drawn.
struct SampleCfg {
    /// The temperature.  Zero (or below) means greedy: the argmax, no randomness.
    double temp = 0.0;
    /// The nucleus: the smallest prefix of the sorted candidates whose probability mass reaches this.
    /// One keeps everything.
    double top_p = 1.0;
    /// The top-k cut: only the k largest candidates are considered.  Zero (or below) means all of them.
    int top_k = 0;
};

/// True when every candidate carries a finite logit.
///
/// A NON-FINITE LOGIT SILENTLY WINS THE GREEDY ARGMAX: `a.logit > b.logit` is false for NaN on BOTH sides,
/// so `std::sort` leaves the list in an arbitrary order and `cands[0].token` is a token nobody asked for
/// (the observed "sampled token always 0" when the layer stack produced all-NaN logits).  The caller uses
/// this to fail loudly; `sample_token` itself returns -1 on such a list instead of a bogus token.
inline bool cands_finite(const std::vector<Cand>& cands) {
    for (const Cand& c : cands)
        if (!std::isfinite(c.logit)) return false;
    return true;
}

/// The token the sample produces.
///
/// `cands` is sorted IN PLACE (it is the caller's vector, and the sort is what the sampling needs).
/// `rng` is only touched when the temperature is positive: a greedy run draws no random numbers at all,
/// so two greedy runs are identical without a seed.
///
/// It returns -1 when there is no token to give: an empty list, or one with a non-finite logit.
inline int sample_token(std::vector<Cand>& cands, const SampleCfg& sc, std::mt19937_64& rng) {
    if (cands.empty()) return -1;
    // A non-finite logit is a corrupt distribution, not a choice: return the "no token" sentinel so the
    // caller reports it instead of emitting the token the broken sort happened to leave in front.
    if (!cands_finite(cands)) return -1;

    // THE ORDER: the larger logit first; among equals, the lower token first.  The second clause is what
    // makes the greedy path deterministic when two tokens share the top logit.
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        return a.logit > b.logit || (a.logit == b.logit && a.token < b.token);
    });

    if (!(sc.temp > 0.0)) {
        // GREEDY: the first of the sorted list.  No random numbers: the run is reproducible without a seed.
        return cands[0].token;
    }

    // THE TOP-K CUT.
    size_t kk = cands.size();
    if (sc.top_k > 0 && (size_t) sc.top_k < kk) kk = (size_t) sc.top_k;

    // THE SOFTMAX, over the maximum (so the exponentials do not overflow).  The mass is over the whole
    // candidate set: that is what the top_p cut is measured against.
    std::vector<double> pr(kk);
    const double top = cands[0].logit;
    double z = 0.0;
    for (size_t j = 0; j < kk; ++j) {
        // LA TEMPERATURA DENTRO DEL EXPONENCIAL.  Dividir el exponencial YA calculado por la temperatura
        // es un ESCALAR CONSTANTE: se cancela en toda la razon, y la distribucion sale IGUAL con o sin
        // temperatura - un error silencioso, porque los tokens siguen saliendo, no son los que el flag
        // pidio.  El exponencial va sobre (logit - max) / temp.
        pr[j] = std::exp(((double) cands[j].logit - top) / sc.temp);
        z += pr[j];
    }
    if (!(z > 0.0)) return cands[0].token;

    // THE TOP-P CUT: the smallest prefix whose mass reaches top_p.  A top_p of one keeps everything.
    size_t keep = kk;
    if (sc.top_p > 0.0 && sc.top_p < 1.0) {
        double acc = 0.0;
        for (size_t j = 0; j < kk; ++j) {
            acc += pr[j] / z;
            if (acc >= sc.top_p) {
                keep = j + 1;
                break;
            }
        }
    }

    // THE PICK: uniform over the kept ones, by their mass.
    double zk = 0.0;
    for (size_t j = 0; j < keep; ++j) zk += pr[j];
    if (!(zk > 0.0)) return cands[0].token;
    double u = std::uniform_real_distribution<double>(0.0, zk)(rng);
    double acc = 0.0;
    for (size_t j = 0; j < keep; ++j) {
        acc += pr[j];
        if (u < acc) return cands[j].token;
    }
    return cands[keep - 1].token;
}

/// The probability of ONE token under the same distribution: what the speculative verifier needs.
///
/// It is the mass the token carries AFTER the top-k and top-p cuts, so it is comparable with the
/// drafter's own probability of the same token.  A token outside the cuts has probability zero.
///
/// `logits` is the candidate list (unsorted is fine); `token` is the one to score.
inline double token_probability(const std::vector<Cand>& cands, const SampleCfg& sc, int token) {
    if (cands.empty() || !(sc.temp > 0.0)) return 0.0;
    // A non-finite logit makes the whole distribution NaN, and the verifier would compare NaN with NaN and
    // believe it: the probability of a token whose distribution is corrupt is zero.
    if (!cands_finite(cands)) return 0.0;
    std::vector<Cand> sorted = cands;
    std::sort(sorted.begin(), sorted.end(), [](const Cand& a, const Cand& b) {
        return a.logit > b.logit || (a.logit == b.logit && a.token < b.token);
    });
    size_t kk = sorted.size();
    if (sc.top_k > 0 && (size_t) sc.top_k < kk) kk = (size_t) sc.top_k;
    std::vector<double> pr(kk);
    const double top = sorted[0].logit;
    double z = 0.0;
    for (size_t j = 0; j < kk; ++j) {
        // LA TEMPERATURA DENTRO DEL EXPONENCIAL, igual que en `sample_token`: fuera del exponencial es un
        // escalar constante y se cancela en la razon, de modo que la probabilidad no cambiaria con la
        // temperatura y el verificador puntuaria con la distribucion equivoca.
        pr[j] = std::exp(((double) sorted[j].logit - top) / sc.temp);
        z += pr[j];
    }
    if (!(z > 0.0)) return 0.0;
    size_t keep = kk;
    if (sc.top_p > 0.0 && sc.top_p < 1.0) {
        double acc = 0.0;
        for (size_t j = 0; j < kk; ++j) {
            acc += pr[j] / z;
            if (acc >= sc.top_p) {
                keep = j + 1;
                break;
            }
        }
    }
    double zk = 0.0;
    for (size_t j = 0; j < keep; ++j) zk += pr[j];
    if (!(zk > 0.0)) return 0.0;
    for (size_t j = 0; j < keep; ++j)
        if (sorted[j].token == token) return pr[j] / zk;
    return 0.0;
}

}  // namespace ik2::qwen4
