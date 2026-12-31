// tests/ik2_qwen4_finite_test.cpp - the NaN hunt's arithmetic, on the host, without a GPU.
//
// THE FAILURE THIS TEST EXISTS FOR.  The layer stack produced all-NaN logits, the sampler took the argmax
// over them, `logits[v] > logits[best]` is FALSE for NaN on BOTH sides, and the run emitted token 0 forever
// with no error anywhere.  The symptom ("no text, no message") is the worst kind: nothing says the model
// broke, so the hunt starts at the sampler instead of at the layer.
//
// WHAT IS PINNED HERE, all without a device:
//
//   * THE SCAN (`scan_finite`): that it counts the NaNs and the Infs, that it finds the FIRST one, and that
//     it says "all finite" when they all are.  The scan is the arithmetic the probe log is built on: if it
//     lies, every probe line lies with it.
//
//   * THE SAMPLER: that a candidate list with a non-finite logit does NOT come out as a token.  Before the
//     guard it came out as token 0 - the exact silent failure.
//
//   * THE ROUTER: that one non-finite expert logit does not poison the WHOLE weight vector to NaN.  It did:
//     `exp(l[e] - mx)` with `mx` itself NaN (or +Inf) is NaN for every expert, and the renormalisation
//     spreads it to all k weights.  One bad logit became eight bad weights, and from there the expert's
//     contribution was NaN and the layer's output was NaN.
//
//   * THE GDN'S GATES: that softplus, sigmoid and the l2 norm stay finite at the extremes (a gate that
//     overflows to Inf makes the recurrence's state Inf, and Inf * 0 is NaN).
//
//   * THE PROBES' PLACEMENT: by inspecting the source, that every stage of the layer that writes an
//     activation is followed by a probe.  A probe that is not there is a stage that cannot be named when
//     the next NaN shows up.
//
// The parts that need a device (the actual kernels, the layer's arithmetic) are checked by the GPU run
// with IK2_PROBE_FINITE=1; this test is the part that CAN be checked here, in seconds, without a build.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "ik2_qwen4_finite.hpp"
#include "ik2_qwen4_gdn_ref.cuh"
#include "ik2_qwen4_moe_ref.cuh"
#include "ik2_qwen4_sample.hpp"

using namespace ik2::qwen4;

static int g_fails = 0;

#define CHECK(cond)                                                    \
    do {                                                               \
        if (!(cond)) {                                                 \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fails;                                                 \
        }                                                              \
    } while (0)

static const float kNaN = std::numeric_limits<float>::quiet_NaN();
static const float kInf = std::numeric_limits<float>::infinity();

// ------------------------------------------------------------------ the scan

static void test_the_scan_counts_and_finds_the_first() {
    // all finite: nothing bad, no first bad index
    {
        const float v[4] = {1.0f, -2.5f, 0.0f, 1e30f};
        const FiniteScan s = scan_finite(v, 4);
        CHECK(s.bad == 0);
        CHECK(s.first_bad == -1);
        CHECK(all_finite(v, 4));
    }
    // one NaN in the middle: the count is one, the index is the middle one, the value is the NaN
    {
        const float v[5] = {1.0f, 2.0f, kNaN, 4.0f, 5.0f};
        const FiniteScan s = scan_finite(v, 5);
        CHECK(s.bad == 1);
        CHECK(s.first_bad == 2);
        CHECK(std::isnan(s.first_bad_val));
        CHECK(!all_finite(v, 5));
    }
    // +Inf and -Inf count as bad too: an Inf in the logits is as broken as a NaN
    {
        const float v[4] = {kInf, 1.0f, -kInf, 2.0f};
        const FiniteScan s = scan_finite(v, 4);
        CHECK(s.bad == 2);
        CHECK(s.first_bad == 0);
        CHECK(std::isinf(s.first_bad_val));
        CHECK(s.first_bad_val > 0.0f);
    }
    // the FIRST bad index is the first one, even when the bad ones are adjacent
    {
        const float v[6] = {1.0f, kNaN, kNaN, kInf, 5.0f, 6.0f};
        const FiniteScan s = scan_finite(v, 6);
        CHECK(s.bad == 3);
        CHECK(s.first_bad == 1);
    }
    // an empty range is finite (nothing to be bad)
    {
        const FiniteScan s = scan_finite(nullptr, 0);
        CHECK(s.bad == 0);
        CHECK(s.first_bad == -1);
    }
    // the largest finite float is finite: it must not be counted as bad (the check is not "is it big")
    {
        const float v[1] = {std::numeric_limits<float>::max()};
        const FiniteScan s = scan_finite(v, 1);
        CHECK(s.bad == 0);
    }
    // the smallest normal float is finite too
    {
        const float v[1] = {std::numeric_limits<float>::min()};
        const FiniteScan s = scan_finite(v, 1);
        CHECK(s.bad == 0);
    }
    // a denormal is finite
    {
        const float v[1] = {std::numeric_limits<float>::denorm_min()};
        const FiniteScan s = scan_finite(v, 1);
        CHECK(s.bad == 0);
    }
}

// ------------------------------------------------------------------ the sampler

static void test_the_sampler_refuses_a_non_finite_logit() {
    SampleCfg sc;   // greedy: the temperature is zero
    std::mt19937_64 rng(12345);

    // ALL NaN: the old behaviour was token 0, silently.  Now it is the "no token" sentinel.
    {
        std::vector<Cand> cs;
        for (int i = 0; i < 8; ++i) cs.push_back({kNaN, i});
        CHECK(!cands_finite(cs));
        CHECK(sample_token(cs, sc, rng) == -1);
    }
    // ONE NaN among finite ones: it must not become the token either.  The token that comes out is the
    // largest FINITE logit, not the one that happened to be in front of the broken sort.
    {
        std::vector<Cand> cs = {{1.0f, 5}, {kNaN, 6}, {2.0f, 7}};
        CHECK(!cands_finite(cs));
        CHECK(sample_token(cs, sc, rng) == -1);
    }
    // +Inf: also a broken logit (the softmax's max would be Inf and every weight NaN)
    {
        std::vector<Cand> cs = {{1.0f, 5}, {kInf, 6}};
        CHECK(!cands_finite(cs));
        CHECK(sample_token(cs, sc, rng) == -1);
    }
    // all finite: the sampler works as before (this is the regression guard of the guard itself)
    {
        std::vector<Cand> cs = {{1.0f, 5}, {3.0f, 6}, {2.0f, 7}};
        CHECK(cands_finite(cs));
        CHECK(sample_token(cs, sc, rng) == 6);   // the largest logit
    }
    // an empty list is the "no token" sentinel too (the contract it always had)
    {
        std::vector<Cand> cs;
        CHECK(sample_token(cs, sc, rng) == -1);
    }
}

// ------------------------------------------------------------------ the router

static void test_the_router_survives_a_non_finite_logit() {
    // The softmax's `mx` is the largest logit.  With a NaN among them, `mx` is the NaN (or the comparison
    // leaves it at whatever it was), `exp(l[e] - mx)` is NaN for EVERY expert, and the renormalisation
    // divides NaN by a NaN sum: every weight comes out NaN.  One bad logit became k bad weights.
    //
    // The fix: the router treats a non-finite logit as -infinity (the expert simply does not win) and
    // keeps the rest of the distribution intact.
    {
        std::vector<float> logits(64, 0.0f);
        for (size_t i = 0; i < logits.size(); ++i) logits[i] = (float) i / 32.0f;
        logits[7] = kNaN;
        std::vector<int32_t> ids;
        std::vector<float> w;
        moe::route(logits.data(), (int64_t) logits.size(), 8, ids, w);
        CHECK(ids.size() == 8);
        for (size_t i = 0; i < w.size(); ++i) CHECK(std::isfinite(w[i]));
        // the NaN expert is not among the picks (it lost, it did not win)
        for (size_t i = 0; i < ids.size(); ++i) CHECK(ids[i] != 7);
        // the weights still sum to one: the renormalisation is intact
        double sum = 0.0;
        for (float v : w) sum += v;
        CHECK(std::fabs(sum - 1.0) < 1e-3);
    }
    // the same with +Inf
    {
        std::vector<float> logits(64, 0.0f);
        for (size_t i = 0; i < logits.size(); ++i) logits[i] = (float) i / 32.0f;
        logits[3] = kInf;
        std::vector<int32_t> ids;
        std::vector<float> w;
        moe::route(logits.data(), (int64_t) logits.size(), 8, ids, w);
        for (size_t i = 0; i < w.size(); ++i) CHECK(std::isfinite(w[i]));
        double sum = 0.0;
        for (float v : w) sum += v;
        CHECK(std::fabs(sum - 1.0) < 1e-3);
    }
    // ALL NaN: there is no distribution to speak of, so there are no weights (not eight NaN weights).
    {
        std::vector<float> logits(64, kNaN);
        std::vector<int32_t> ids;
        std::vector<float> w;
        moe::route(logits.data(), (int64_t) logits.size(), 8, ids, w);
        for (size_t i = 0; i < w.size(); ++i) CHECK(std::isfinite(w[i]));
    }
    // a FINITE router with extreme magnitudes (the real weights can be large): the softmax is stable, so
    // the weights stay finite and sum to one.  This is the case the stable form was written for.
    {
        std::vector<float> logits(64, 0.0f);
        for (size_t i = 0; i < logits.size(); ++i) logits[i] = (float) i * 1000.0f;
        std::vector<int32_t> ids;
        std::vector<float> w;
        moe::route(logits.data(), (int64_t) logits.size(), 8, ids, w);
        for (size_t i = 0; i < w.size(); ++i) CHECK(std::isfinite(w[i]));
        double sum = 0.0;
        for (float v : w) sum += v;
        CHECK(std::fabs(sum - 1.0) < 1e-3);
    }
}

// ------------------------------------------------------------------ the GDN's gates

static void test_the_gdn_gates_stay_finite() {
    // softplus: the asymptote is x, so a big x is x, not Inf
    CHECK(std::isfinite(gdn::softplus(100.0f)));
    CHECK(std::isfinite(gdn::softplus(-100.0f)));
    CHECK(gdn::softplus(-100.0f) >= 0.0f);
    CHECK(std::isfinite(gdn::softplus(0.0f)));
    // sigmoid: 0 and 1 at the extremes, never NaN
    CHECK(std::isfinite(gdn::sigmoid(100.0f)));
    CHECK(std::isfinite(gdn::sigmoid(-100.0f)));
    CHECK(gdn::sigmoid(100.0f) > 0.99f);
    CHECK(gdn::sigmoid(-100.0f) < 0.01f);
    // the gate: softplus(alpha + dt) * ssm_a, with the extremes of the inputs
    {
        float alpha[2] = {100.0f, -100.0f};
        float dt[2] = {100.0f, -100.0f};
        float a[2] = {1.0f, 1.0f};
        float gate[2];
        gdn::gate_from_alpha(alpha, dt, a, gate, 2);
        for (int i = 0; i < 2; ++i) CHECK(std::isfinite(gate[i]));
        CHECK(gate[0] >= 0.0f);
    }
    // the l2 norm of an all-zero row is 0 (the eps floors the squared sum), not a division by zero
    {
        float row[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        gdn::l2_norm_inplace(row, 1, 8, 1e-6f);
        for (int i = 0; i < 8; ++i) CHECK(std::isfinite(row[i]) && row[i] == 0.0f);
    }
    // the beta gate: sigmoid of a projection, always in (0, 1)
    {
        float beta[3] = {-100.0f, 0.0f, 100.0f};
        gdn::beta_gate_inplace(beta, 3);
        for (int i = 0; i < 3; ++i) CHECK(std::isfinite(beta[i]) && beta[i] >= 0.0f && beta[i] <= 1.0f);
    }
    // the closing norm: a row of zeros gives zeros, not NaN
    {
        const int64_t S = 16;
        std::vector<float> o(S, 0.0f), z(S, 0.0f), ssm_norm(S, 1.0f), y(S, 1.0f);
        gdn::out_norm(o.data(), z.data(), ssm_norm.data(), y.data(), 1, S, 1e-6f);
        for (int64_t i = 0; i < S; ++i) CHECK(std::isfinite(y[i]));
    }
}

// ------------------------------------------------------------------ the probes' placement

/// The layer's source: the file that decides what the probes are placed on.
static const char* kLayerSource = "src/ik2/ik2_qwen4_layer.cu";

/// The shared probe's header: where the probe's own properties live.
static const char* kProbeSource = "src/ik2/ik2_qwen4_probe.cuh";

static std::string slurp(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return std::string();
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static void test_every_activation_stage_is_probed() {
    const std::string src = slurp(kLayerSource);
    if (src.empty()) {
        std::printf("SKIP %s: cannot read %s (run from the repository root)\n", __FILE__, kLayerSource);
        return;
    }

    // The stages that WRITE an activation.  Each one has to be followed by a probe, or a NaN that starts
    // there cannot be named: the next probe would report the NEXT stage and point at the wrong thing.
    //
    // Y los probes tienen que seguir el ORDEN DE LA TUBERIA.  Un probe fuera de sitio (uno que midiese la
    // activacion antes de que la etapa la escribiera) no es un probe: es una lectura del estado viejo.
    const char* kStages[] = {
        "gdn (recurrencia) y",    // the recurrence's output, before the closing projection
        "gdn (proyeccion de salida) proj",   // the closing projection's output
        "residuo (atencion)",     // the first residual: h_mid
        "moe (ruta + compartido + ruteados)",   // the MoE's contribution
        "gr_write (ffn)",         // the second write-back
    };
    size_t previous = 0;
    for (const char* stage : kStages) {
        // the probe that NAMES this stage
        size_t probe = std::string::npos;
        size_t at = 0;
        while ((at = src.find("probe_finite(", at)) != std::string::npos) {
            const size_t end = src.find(';', at);
            const size_t name = src.find(stage, at);
            if (name != std::string::npos && end != std::string::npos && name < end) {
                probe = at;
                break;
            }
            if (end == std::string::npos) break;
            at = end + 1;
        }
        if (probe == std::string::npos) {
            std::printf("FAIL %s: the stage '%s' is not probed in %s (the layer changed and this test no "
                        "longer checks what it thinks)\n",
                        __FILE__, stage, kLayerSource);
            ++g_fails;
            continue;
        }
        // the probe of this stage comes AFTER the probe of the previous one: the pipeline order
        CHECK(probe > previous);
        previous = probe;
    }

    // The probe lives in a shared header (both paths use it), so THAT is where its properties are checked.
    const std::string probe = slurp(kProbeSource);
    if (probe.empty()) {
        std::printf("SKIP %s: cannot read %s (run from the repository root)\n", __FILE__, kProbeSource);
        return;
    }
    // It must be GATED: without the env var there is no work per stage (a D2H copy of the whole activation
    // per stage would make the engine crawl).
    CHECK(probe.find("IK2_PROBE_FINITE") != std::string::npos);

    // The probe's copy must be ORDERED WITH THE STAGE'S WORK.  A blocking `cudaMemcpy` waits for the NULL
    // stream, and with a non-blocking stream (cudaStreamNonBlocking) that is NOT the layer's stream: the
    // copy would read the buffer BEFORE the stage wrote it, and the probe would measure the previous stage's
    // values.  The copy has to be an async one on the SAME stream, with its sync after it.
    CHECK(probe.find("cudaMemcpyAsync(buf.data()") != std::string::npos);
    CHECK(probe.find("cudaStreamSynchronize(st)") != std::string::npos);

    // The probe's arithmetic must be the header's: a scan written twice is a scan that can disagree.
    CHECK(probe.find("scan_finite") != std::string::npos);

    // The engine's own paths must REFUSE a non-finite logit instead of emitting token 0.
    {
        const std::string main_src = slurp("src/ik2/ik2_main.cu");
        if (!main_src.empty()) {
            CHECK(main_src.find("no finitos") != std::string::npos);
            CHECK(main_src.find("isfinite") != std::string::npos);
        }
        const std::string serve_src = slurp("src/ik2/ik2_qwen4_serve.cu");
        if (!serve_src.empty()) {
            CHECK(serve_src.find("no finitos") != std::string::npos);
            CHECK(serve_src.find("isfinite") != std::string::npos);
        }
    }
}

// ------------------------------------------------------------------ the device router's source

/// The device router's source.  A path, because the kernel is a .cu and the test does not link it.
static const char* kRouterSource = "src/kernels/cuda/router_top10.cu";

static void test_the_device_router_sanitises_its_logits() {
    const std::string src = slurp(kRouterSource);
    if (src.empty()) {
        std::printf("SKIP %s: cannot read %s (run from the repository root)\n", __FILE__, kRouterSource);
        return;
    }
    // EVERY VARIANT of the kernel has to sanitise: the generic one, the wave one (HIP gfx906) and the fast
    // one (AMD S6).  A variant that does not is a variant where one NaN logit poisons its whole row, and the
    // row's ids and weights are then NOT WRITTEN AT ALL - the caller's buffer keeps the PREVIOUS layer's
    // experts, and every layer after it routes garbage.
    const char* kVariants[] = {"router_top10_kernel", "router_top10_wave_kernel", "router_top10_fast_kernel"};
    for (const char* variant : kVariants) {
        const size_t at = src.find(variant);
        if (at == std::string::npos) {
            std::printf("FAIL %s: the kernel '%s' is not in %s (the router changed and this test no longer "
                        "checks what it thinks)\n",
                        __FILE__, variant, kRouterSource);
            ++g_fails;
            continue;
        }
        // the variant's body: up to the next `__global__` or the end of the file
        size_t end = src.find("__global__ void", at + 1);
        if (end == std::string::npos) end = src.size();
        const std::string body = src.substr(at, end - at);
        // it sanitises the logits it reads...
        CHECK(body.find("router_logit(") != std::string::npos);
        // ...it does not take the reciprocal of a zero sum (the guard's shape, whatever the sum is called:
        // the generic and the wave kernels call it `s_sum`, the fast one `sum`)...
        CHECK(body.find("> 0.0 && isfinite(") != std::string::npos);
        // ...and it brings a row with no finite logit back to zero before the exponentials.
        CHECK(body.find("!isfinite(mx)") != std::string::npos);
    }
    // the helper maps a non-finite logit to -infinity
    CHECK(src.find("isfinite(v) ? v : -INFINITY") != std::string::npos);
}

// ------------------------------------------------------------------ the prefill path's probes

/// The batched path's source: the PREFILL's, where the FIRST token's logits come from.
static const char* kBatchSource = "src/ik2/ik2_qwen4_batch.cu";

static void test_the_prefill_path_is_probed_too() {
    const std::string src = slurp(kBatchSource);
    if (src.empty()) {
        std::printf("SKIP %s: cannot read %s (run from the repository root)\n", __FILE__, kBatchSource);
        return;
    }
    // The prefill is where the FIRST token's logits come from: a probe only in the decode path would miss
    // the very first thing that breaks (the prompt's own pass through the layers).
    CHECK(src.find("ik2_qwen4_probe.cuh") != std::string::npos);
    CHECK(src.find("probe_finite") != std::string::npos);
    // and the shared header it uses has to exist
    CHECK(!slurp(kProbeSource).empty());

    // The stages of the batched path that write an activation.  Each one has to be probed, or a NaN that
    // starts there cannot be named.
    const char* kStages[] = {
        "lote: gdn (recurrencia) oc",           // the recurrence's readout, BEFORE the closing norm
        "lote: gdn (norm de cierre) y",         // the closing norm's output
        "lote: atencion attn_out",              // the attention half's contribution
        "lote: moe (entrada) f_norm",           // the MoE half's input, normalised
        "lote: router logits",                  // the router's scores, BEFORE the softmax
        "lote: router pesos",                   // the router's weights, AFTER it
        "lote: moe (ruteados) acc",             // the routed experts' contribution
        "lote: moe (compartido + ruteados) moe_out",   // the MoE half's contribution
    };
    size_t previous = 0;
    for (const char* stage : kStages) {
        // the probe that NAMES this stage
        size_t probe = std::string::npos;
        size_t at = 0;
        while ((at = src.find("probe_finite(", at)) != std::string::npos) {
            const size_t end = src.find(';', at);
            const size_t name = src.find(stage, at);
            if (name != std::string::npos && end != std::string::npos && name < end) {
                probe = at;
                break;
            }
            if (end == std::string::npos) break;
            at = end + 1;
        }
        if (probe == std::string::npos) {
            std::printf("FAIL %s: the stage '%s' is not probed in %s (the batched path changed and this "
                        "test no longer checks what it thinks)\n",
                        __FILE__, stage, kBatchSource);
            ++g_fails;
            continue;
        }
        // the probes follow the pipeline's order
        CHECK(probe > previous);
        previous = probe;
    }

    // The router's SCORES are probed BEFORE the softmax and its WEIGHTS after it: the two are what tells
    // "the activation that entered the router was already bad" from "the router made it bad".
    const size_t logits = src.find("lote: router logits");
    const size_t pesos = src.find("lote: router pesos");
    CHECK(logits != std::string::npos && pesos != std::string::npos && logits < pesos);
}

int main() {
    test_the_scan_counts_and_finds_the_first();
    test_the_sampler_refuses_a_non_finite_logit();
    test_the_router_survives_a_non_finite_logit();
    test_the_gdn_gates_stay_finite();
    test_every_activation_stage_is_probed();
    test_the_device_router_sanitises_its_logits();
    test_the_prefill_path_is_probed_too();

    if (g_fails) {
        std::printf("ik2_qwen4_finite_test: %d FAILURE(S)\n", g_fails);
        return 1;
    }
    std::printf("ik2_qwen4_finite_test: OK\n");
    return 0;
}
