// tests/ik2_cvec_test.cu - the control vector's kernel (strata/kernels/cvec.hpp) against a host reference.
//
// The port of the engine's parity test (engine/src/kernels/cvec_parity.cpp), minus the part that needs
// `fused_gr` (the engine's fused read): the pending write is checked against a host reference of the same
// arithmetic instead.
//
//   1. project: h - s (h.v) v per stream and token, against double precision; the steered component is gone.
//   2. add: h + d.
//   3. switched off: R unchanged (and, with a pending write, the write is the fused read's own).
//   4. a layer without a direction is untouched.
//
// NEEDS A GPU.  It is not part of the host-only ctest set.

#include "strata/kernels/cvec.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
    return p;
}

template <typename T>
void up(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up"); }
template <typename T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}

void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

float sigmoidf_host(float x) { return 1.0f / (1.0f + std::exp(-x)); }

}  // namespace

int main() {
    constexpr int64_t L = 48, N = 2560, HC = 4, T = 5, D = HC * N;
    constexpr int64_t kLayer = 7, kOff = 3;   // steered / not steered
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // a unit direction at kLayer with s = 2; nothing at kOff
    std::vector<float> dir((size_t) (L * N), 0.0f), s((size_t) L, 0.0f);
    {
        double nrm = 0.0;
        std::vector<float> v((size_t) N);
        for (auto& x : v) { x = nd(rng); nrm += (double) x * x; }
        nrm = std::sqrt(nrm);
        for (int64_t j = 0; j < N; ++j) dir[(size_t) (kLayer * N + j)] = (float) (v[(size_t) j] / nrm);
        s[(size_t) kLayer] = 2.0f;
    }
    std::string err;
    if (!k::cvec_upload(dir, s, /*project*/ 0, 4, 44, N, HC, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }
    check(k::cvec().covers(kLayer) && !k::cvec().covers(kOff) && !k::cvec().covers(45),
          "covers(): steered layers only");

    std::vector<float> R((size_t) (T * D)), bo((size_t) (T * N)), inj((size_t) (T * HC));
    for (auto& x : R) x = nd(rng) * 3.0f;
    for (auto& x : bo) x = nd(rng);
    for (auto& x : inj) x = nd(rng);
    float* dR = dalloc<float>(R.size());
    float* dbo = dalloc<float>(bo.size());
    float* dinj = dalloc<float>(inj.size());
    up(dbo, bo);
    up(dinj, inj);

    // ---- 1. project, no pending write
    std::printf("project\n");
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "project");
    {
        const auto got = down(dR, R.size());
        double worst = 0.0, worst_dot = 0.0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c) {
                const float* h = R.data() + t * D + c * N;
                const float* v = dir.data() + kLayer * N;
                double dot = 0.0;
                for (int64_t j = 0; j < N; ++j) dot += (double) h[j] * v[j];
                double after = 0.0;
                for (int64_t j = 0; j < N; ++j) {
                    const double want = h[j] - 2.0 * dot * v[j];
                    const double g = got[(size_t) (t * D + c * N + j)];
                    worst = std::fmax(worst, std::fabs(g - want));
                    after += g * v[j];
                }
                // s = 2 reflects the component: h.v -> -h.v
                worst_dot = std::fmax(worst_dot, std::fabs(after + dot));
            }
        std::printf("    max |err| %.3g, max |h'.v + h.v| %.3g\n", worst, worst_dot);
        check(worst < 1e-4, "project matches h - s (h.v) v (s = 2)");
        check(worst_dot < 1e-3, "the component along v is reflected (s = 2)");
    }
    // s = 1 removes it
    s[(size_t) kLayer] = 1.0f;
    if (!k::cvec_upload(dir, s, 0, 4, 44, N, HC, err)) return 2;
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "project s=1");
    {
        const auto got = down(dR, R.size());
        double worst = 0.0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c) {
                double after = 0.0;
                for (int64_t j = 0; j < N; ++j)
                    after += (double) got[(size_t) (t * D + c * N + j)] * dir[(size_t) (kLayer * N + j)];
                worst = std::fmax(worst, std::fabs(after));
            }
        std::printf("    max |h'.v| %.3g\n", worst);
        check(worst < 1e-3, "s = 1 projects the direction out");
    }

    // ---- 2. add
    std::printf("add\n");
    {
        std::vector<float> d2((size_t) (L * N), 0.0f);
        for (int64_t j = 0; j < N; ++j) d2[(size_t) (kLayer * N + j)] = 0.25f * dir[(size_t) (kLayer * N + j)];
        std::vector<float> s2((size_t) L, 0.0f);
        s2[(size_t) kLayer] = 1.0f;
        if (!k::cvec_upload(d2, s2, /*add*/ 1, 4, 44, N, HC, err)) return 2;
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
        ck(cudaDeviceSynchronize(), "add");
        const auto got = down(dR, R.size());
        double worst = 0.0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c)
                for (int64_t j = 0; j < N; ++j) {
                    const double want = (double) R[(size_t) (t * D + c * N + j)] + 0.25 * dir[(size_t) (kLayer * N + j)];
                    worst = std::fmax(worst, std::fabs((double) got[(size_t) (t * D + c * N + j)] - want));
                }
        std::printf("    max |err| %.3g\n", worst);
        check(worst < 1e-5, "add matches h + d");
    }

    // ---- back to project for the rest
    s[(size_t) kLayer] = 2.0f;
    if (!k::cvec_upload(dir, s, 0, 4, 44, N, HC, err)) return 2;

    // ---- 3. a layer without a direction
    up(dR, R);
    k::cvec_apply(dR, kOff, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "off layer");
    check(std::memcmp(down(dR, R.size()).data(), R.data(), R.size() * 4) == 0,
          "a layer without a direction is untouched");

    // ---- 4. switched off
    std::printf("switched off\n");
    k::cvec_set_enabled(false);
    check(!k::cvec_enabled(), "cvec_enabled() follows the switch");
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "off");
    check(std::memcmp(down(dR, R.size()).data(), R.data(), R.size() * 4) == 0, "off, no pending write: R unchanged");

    // ---- 5. the pending write, folded in: R += bo * 2 sigmoid(inj / hc), and then the projection
    {
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, dbo, N, dinj, HC, true, nullptr);
        ck(cudaDeviceSynchronize(), "write");
        const auto got = down(dR, R.size());
        double worst = 0.0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c) {
                const float w = 2.0f * sigmoidf_host(inj[(size_t) (t * HC + c)] / (float) HC);
                std::vector<double> h((size_t) N);
                for (int64_t j = 0; j < N; ++j)
                    h[(size_t) j] = (double) R[(size_t) (t * D + c * N + j)] + (double) bo[(size_t) (t * N + j)] * w;
                double dot = 0.0;
                for (int64_t j = 0; j < N; ++j) dot += h[(size_t) j] * dir[(size_t) (kLayer * N + j)];
                for (int64_t j = 0; j < N; ++j) {
                    const double want = h[(size_t) j] - 2.0 * dot * dir[(size_t) (kLayer * N + j)];
                    worst = std::fmax(worst, std::fabs((double) got[(size_t) (t * D + c * N + j)] - want));
                }
            }
        std::printf("    max |err| %.3g\n", worst);
        check(worst < 1e-4, "the pending write is folded in before the projection");
    }
    k::cvec_set_enabled(true);

    cudaFree(dR);
    cudaFree(dbo);
    cudaFree(dinj);
    if (g_fail) {
        std::printf("ik2_cvec_test: %d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("ik2_cvec_test: all OK\n");
    return 0;
}