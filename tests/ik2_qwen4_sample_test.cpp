// tests/ik2_qwen4_sample_test.cpp - the sampling's arithmetic, checked WITHOUT a GPU.
//
// The device's part (the top-K of the logits) is not what is tested here: it is the engine's own
// `cand_topk`.  What is tested is what the sampling decides GIVEN the candidates - the temperature, the
// top-k, the top-p and the greedy path - because that arithmetic is host-side and a mistake there is a
// silent one: the tokens still come out, they are just not the tokens the flags asked for.
#include "ik2_qwen4_sample.cuh"
#include "ik2_qwen4_sample.hpp"

#include <cstdio>
#include <vector>

namespace {

int g_fail = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    }
}

ik2::qwen4::Cand c(float logit, int token) { return {logit, token}; }

/// The tokens drawn by `n` draws, with the same seed every time (so the test is reproducible).
std::vector<int> draws(std::vector<ik2::qwen4::Cand> cs, const ik2::qwen4::SampleCfg& sc, int n,
                       unsigned long long seed = 12345) {
    std::mt19937_64 rng(seed);
    std::vector<int> out;
    for (int i = 0; i < n; ++i) out.push_back(ik2::qwen4::sample_token(cs, sc, rng));
    return out;
}

}  // namespace

int main() {
    // ---- GREEDY: the largest logit, and among equals the LOWER token.  This is the rule the qwen4 path
    // used before it could sample, so a run without a temperature must not change its tokens.
    {
        std::vector<ik2::qwen4::Cand> cs{c(1.0f, 7), c(9.0f, 3), c(9.0f, 11), c(2.0f, 5)};
        ik2::qwen4::SampleCfg sc;   // temp 0 = greedy
        const std::vector<int> d = draws(cs, sc, 8);
        for (int t : d) expect(t == 3, "greedy picks the largest logit");
        // among equals, the lower token: 3 before 11
        expect(d[0] == 3, "greedy's tie goes to the lower token");
    }

    // ---- THE SORT ORDER: the larger logit first; among equals, the lower token first.
    {
        std::vector<ik2::qwen4::Cand> cs{c(2.0f, 5), c(9.0f, 11), c(9.0f, 3), c(1.0f, 7)};
        ik2::qwen4::SampleCfg sc;
        ik2::qwen4::sample_token(cs, sc, *(new std::mt19937_64(1)));
        expect(cs[0].token == 3 && cs[1].token == 11 && cs[2].token == 5 && cs[3].token == 7,
               "the candidates are sorted: the largest logit first, then the lower token");
    }

    // ---- TOP-K: only the k largest are considered.  Tokens 1 and 2 carry logit 3.0 and tokens 3 and 4
    // carry 1.0, so with k = 2 the small ones can never be drawn.
    {
        std::vector<ik2::qwen4::Cand> cs{c(3.0f, 1), c(3.0f, 2), c(1.0f, 3), c(1.0f, 4)};
        ik2::qwen4::SampleCfg sc;
        sc.temp = 1.0;
        sc.top_k = 2;
        const std::vector<int> d = draws(cs, sc, 200);
        for (int t : d) expect(t == 1 || t == 2, "top_k = 2 only considers the two largest");
    }

    // ---- TOP-P: the nucleus.  With a very peaked distribution and top_p = 0.5, the runner-up (whose mass
    // is a tenth) is cut, so the token with mass 0.9 is drawn every time.
    {
        std::vector<ik2::qwen4::Cand> cs{c(20.0f, 1), c(10.0f, 2)};
        ik2::qwen4::SampleCfg sc;
        sc.temp = 1.0;   // the masses are e^10 : 1 and ~0.000045
        sc.top_p = 0.5;
        const std::vector<int> d = draws(cs, sc, 50);
        for (int t : d) expect(t == 1, "top_p cuts the tail");
    }

    // ---- TOP-P KEEPS EVERYTHING at top_p = 1: a peaked distribution still leaves the runner-up a chance.
    {
        std::vector<ik2::qwen4::Cand> cs{c(2.0f, 1), c(2.0f, 2)};
        ik2::qwen4::SampleCfg sc;
        sc.temp = 1.0;
        sc.top_p = 1.0;
        const std::vector<int> d = draws(cs, sc, 200);
        int ones = 0, twos = 0;
        for (int t : d) {
            if (t == 1) ++ones;
            if (t == 2) ++twos;
        }
        expect(ones > 50 && twos > 50, "two equal candidates are both drawn");
    }

    // ---- THE TEMPERATURE WIDENS: with a large temperature the distribution goes flat, and the runner-up
    // gets drawn about as often as the leader (at temp = 2, its mass is e^-0.5 times the leader's).
    {
        std::vector<ik2::qwen4::Cand> cs{c(2.0f, 1), c(2.0f - 1.0f, 2)};
        ik2::qwen4::SampleCfg sc;
        sc.temp = 2.0;
        const std::vector<int> d = draws(cs, sc, 2000);
        int ones = 0;
        for (int t : d)
            if (t == 1) ++ones;
        // p(1) = 1 / (1 + e^-0.5) = 0.622; over 2000 draws the deviation is ~11 draws
        expect(ones > 1050 && ones < 1450, "the temperature flattens the distribution");
    }

    // ---- THE SEED REPRODUCES: the same seed gives the same sequence, a different one does not.
    {
        std::vector<ik2::qwen4::Cand> cs{c(1.0f, 1), c(0.5f, 2), c(0.0f, 3)};
        ik2::qwen4::SampleCfg sc;
        sc.temp = 1.0;
        const std::vector<int> a = draws(cs, sc, 32, 7);
        const std::vector<int> b = draws(cs, sc, 32, 7);
        const std::vector<int> d = draws(cs, sc, 32, 8);
        expect(a == b, "the same seed gives the same sequence");
        bool same = true;
        for (size_t i = 0; i < a.size(); ++i)
            if (a[i] != d[i]) same = false;
        expect(!same, "a different seed gives a different sequence");
    }

    // ---- THE GREEDY PATH DRAWS NO RANDOM NUMBERS: a greedy run does not depend on the seed at all.
    {
        std::vector<ik2::qwen4::Cand> cs{c(3.0f, 1), c(2.0f, 2)};
        ik2::qwen4::SampleCfg sc;
        const std::vector<int> a = draws(cs, sc, 16, 1);
        const std::vector<int> b = draws(cs, sc, 16, 99999);
        expect(a == b, "greedy does not depend on the seed");
    }

    // ---- THE PROBABILITY: what the verifier needs to score the draft's token.
    {
        std::vector<ik2::qwen4::Cand> cs{c(1.0f, 1), c(1.0f, 2)};
        ik2::qwen4::SampleCfg sc;
        sc.temp = 1.0;
        const double p1 = ik2::qwen4::token_probability(cs, sc, 1);
        const double p2 = ik2::qwen4::token_probability(cs, sc, 2);
        expect(std::fabs(p1 - 0.5) < 1e-9, "two equal candidates carry a quarter each");
        expect(std::fabs(p1 + p2 - 1.0) < 1e-9, "the probabilities add up to one");
        expect(ik2::qwen4::token_probability(cs, sc, 99) == 0.0, "a token outside the list has no probability");

        // a greedy run has no distribution to score against
        ik2::qwen4::SampleCfg greedy;
        expect(ik2::qwen4::token_probability(cs, greedy, 1) == 0.0, "greedy has no probability");

        // the top-p cut zeroes what it cuts
        std::vector<ik2::qwen4::Cand> cs2{c(20.0f, 1), c(10.0f, 2)};
        ik2::qwen4::SampleCfg cut;
        cut.temp = 1.0;
        cut.top_p = 0.5;
        expect(ik2::qwen4::token_probability(cs2, cut, 1) > 0.99, "the nucleus keeps the leader");
        expect(ik2::qwen4::token_probability(cs2, cut, 2) < 1e-6, "the tail is cut away");
    }

    // ---- LA CLAVE MONOTONA: el orden de los `unsigned` tiene que conservar el orden de los `float`.
    //
    // Es la pieza del reduction que decide el rango del top-k, y `atomicMin` sobre los BITS de un float no
    // conserva el orden con negativos: -2.0 (0xC0000000) es mayor que -1.0 (0xBF800000) como entero con
    // signo.  Los logits son negativos todo el rato, así que un rango mal calculado hace que el histograma
    // agrupe mal y el top-k elija otro conjunto - en silencio.
    {
        // el orden de los float, ascendente
        const float vals[] = {-1e30f, -1000.0f, -2.0f, -1.0f, -0.5f, 0.0f, 0.25f, 1.0f, 2.0f, 1000.0f, 1e30f};
        for (size_t i = 1; i < sizeof(vals) / sizeof(vals[0]); ++i)
            expect(ik2::qwen4::monotone_key(vals[i - 1]) < ik2::qwen4::monotone_key(vals[i]),
                   "the monotone key preserves the order of the floats");
        // la inversa
        for (float v : vals) expect(ik2::qwen4::from_monotone_key(ik2::qwen4::monotone_key(v)) == v,
                                   "the key is invertible");
        // el centinela: el minimo empieza en la clave de +inf (la MAYOR) y el maximo en la de -inf (la
        // MENOR), para que el atomicMin/atomicMax encuentren siempre un valor real
        expect(ik2::qwen4::monotone_key(INFINITY) > ik2::qwen4::monotone_key(1e30f),
               "the min's sentinel starts above every value");
        expect(ik2::qwen4::monotone_key(-INFINITY) < ik2::qwen4::monotone_key(-1e30f),
               "the max's sentinel starts below every value");
    }

    if (g_fail == 0)
        std::printf("all OK\n");
    return g_fail == 0 ? 0 : 1;
}
