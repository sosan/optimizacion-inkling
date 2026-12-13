// src/ik2/ik2_qwen4_proj.cu - the GDN layer's projections, on the device.
//
// Three of the five products are FP16 GEMMs over the residual's FP16 image (the engine's `k::gemm16`, a cuBLAS
// `cublasGemmEx`), and two are BF16 GEMVs over the F32 activation (the Strata `bf16_gemv_fp32_mmvf`, the
// pinned llama.cpp single-token MMVF contract).
//
// THE BF16 PROJECTIONS TAKE AN F32 ACTIVATION.  That is not an accident: the engine's `project_bf16` picks
// `bf16_gemv_fp32_mmvf` when the native BF16 path is on and the BF16-activation variants otherwise, and the
// F32 one is the pinned contract - the activation is not rounded, only the weight is BF16.  The FP16 ones go
// over the activation's FP16 image, because that is the image the weight was dequantized against and the one
// every other dense layer in this engine uses.
//
// Built as a probe too (IK2_QWEN4_PROJ_PROBE): the probe validates the device products against the host
// reference in ik2_qwen4_proj_ref.cuh with synthetic weights, so the layout and the two GEMV paths are checked
// on real hardware without the model.
#include "ik2_qwen4_proj.cuh"

#include "ik2_kernels.cuh"
#include "strata/kernels/bf16_gemv.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace ik2::qwen4 {

void gdn_project(cublasHandle_t blas, const GdnParams& p, const GdnWeights& w, const float* x, const uint16_t* x16,
                 float* qkv, float* alpha, float* beta, float* z, void* stream) {
    const int64_t n_embd = p.n_embd;

    // the three FP16 projections, over the activation's FP16 image
    // the eighth argument is the leading dimension, not beta: a zero there leaves cuBLAS to divide by nothing
    k::gemm16(blas, w.w_qkv, (int) p.conv_channels(), (int) n_embd, x16, 1, qkv, (int) p.conv_channels());
    k::gemm16(blas, w.w_gate, (int) p.value_dim(), (int) n_embd, x16, 1, z, (int) p.value_dim());

    // the two BF16 gates, over the F32 activation
    strata::kernels::bf16_gemv_fp32_mmvf(x, w.w_alpha, alpha, n_embd, p.h_v, stream);
    strata::kernels::bf16_gemv_fp32_mmvf(x, w.w_beta, beta, n_embd, p.h_v, stream);
}

void gdn_project_out(cublasHandle_t blas, const GdnParams& p, const GdnWeights& w, const float* y, uint16_t* y16,
                     float* out, void* stream) {
    const int64_t value_dim = p.value_dim();
    // the closing norm's output, as FP16: the weight was dequantized against an FP16 activation
    k::to_f16(y, (size_t) value_dim, y16, (cudaStream_t) stream);
    k::gemm16(blas, w.w_out, (int) p.n_embd, (int) value_dim, y16, 1, out, (int) p.n_embd);
}

}  // namespace ik2::qwen4

// ---- the probe: the device products against the host reference, on synthetic weights

#if defined(IK2_QWEN4_PROJ_PROBE)

#include "ik2_qwen4_proj_ref.cuh"

#include <cuda_runtime.h>
#include <random>

namespace {

void cu(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "ik2_qwen4_proj: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <class T>
T* dev_upload(const std::vector<T>& v) {
    T* p = nullptr;
    cu(cudaMalloc(&p, v.size() * sizeof(T)), "cudaMalloc");
    cu(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy");
    return p;
}

}  // namespace

int main() {
    // a small geometry: the real artifact is S=128, h_k=16, h_v=48 - this one keeps the probe quick
    ik2::qwen4::GdnParams p;
    p.S = 8;
    p.h_k = 2;
    p.h_v = 4;
    p.d_conv = 4;
    p.n_embd = 16;
    const int64_t conv_channels = p.conv_channels(), value_dim = p.value_dim();

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // the weights: FP16 for the three dense ones, BF16 for the two gates
    std::vector<uint16_t> w_qkv((size_t)(conv_channels * p.n_embd)), w_gate((size_t)(value_dim * p.n_embd)),
        w_out((size_t)(p.n_embd * value_dim)), w_alpha((size_t)(p.h_v * p.n_embd)), w_beta((size_t)(p.h_v * p.n_embd));
    std::vector<float> x((size_t) p.n_embd);
    for (auto& v : x) v = dist(rng);
    for (auto& v : w_qkv) v = ik2::qwen4::proj_ref::float_to_half(dist(rng));
    for (auto& v : w_gate) v = ik2::qwen4::proj_ref::float_to_half(dist(rng));
    for (auto& v : w_out) v = ik2::qwen4::proj_ref::float_to_half(dist(rng));
    for (auto& v : w_alpha) v = ik2::qwen4::proj_ref::float_to_bf16(dist(rng));
    for (auto& v : w_beta) v = ik2::qwen4::proj_ref::float_to_bf16(dist(rng));
    std::vector<uint16_t> x16((size_t) p.n_embd);
    for (int64_t i = 0; i < p.n_embd; ++i) x16[(size_t) i] = ik2::qwen4::proj_ref::float_to_half(x[(size_t) i]);

    ik2::qwen4::GdnWeights w;
    w.w_qkv = dev_upload(w_qkv);
    w.w_gate = dev_upload(w_gate);
    w.w_out = dev_upload(w_out);
    w.w_alpha = dev_upload(w_alpha);
    w.w_beta = dev_upload(w_beta);
    float* dx = dev_upload(x);
    uint16_t* dx16 = dev_upload(x16);

    std::vector<float> qkv((size_t) conv_channels), z((size_t) value_dim), alpha((size_t) p.h_v),
        beta((size_t) p.h_v);
    float* dqkv = dev_upload(std::vector<float>((size_t) conv_channels));
    float* dz = dev_upload(std::vector<float>((size_t) value_dim));
    float* dalpha = dev_upload(std::vector<float>((size_t) p.h_v));
    float* dbeta = dev_upload(std::vector<float>((size_t) p.h_v));

    cublasHandle_t blas;
    cublasCreate(&blas);
    ik2::qwen4::gdn_project(blas, p, w, dx, dx16, dqkv, dalpha, dbeta, dz, nullptr);
    cu(cudaDeviceSynchronize(), "sync");

    cu(cudaMemcpy(qkv.data(), dqkv, qkv.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy qkv");
    cu(cudaMemcpy(z.data(), dz, z.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy z");
    cu(cudaMemcpy(alpha.data(), dalpha, alpha.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy alpha");
    cu(cudaMemcpy(beta.data(), dbeta, beta.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy beta");

    // the reference
    std::vector<float> r_qkv((size_t) conv_channels), r_z((size_t) value_dim), r_alpha((size_t) p.h_v),
        r_beta((size_t) p.h_v);
    ik2::qwen4::proj_ref::project(p.n_embd, conv_channels, value_dim, p.h_v, w_qkv.data(), w_gate.data(),
                                  w_alpha.data(), w_beta.data(), x.data(), x16.data(), r_qkv.data(), r_alpha.data(),
                                  r_beta.data(), r_z.data());

    double worst = 0.0;
    auto cmp = [&](const char* what, const std::vector<float>& a, const std::vector<float>& b) {
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = std::fabs((double)a[i] - (double)b[i]);
            const double scale = std::fabs((double)b[i]) + 1e-3;
            if (d / scale > worst) worst = d / scale;
        }
        std::printf("%s: max |device - reference| = %.3e\n", what, worst);
    };
    cmp("qkv", qkv, r_qkv);
    cmp("z", z, r_z);
    cmp("alpha", alpha, r_alpha);
    cmp("beta", beta, r_beta);

    // the closing projection
    std::vector<float> y((size_t) value_dim);
    for (auto& v : y) v = dist(rng);
    float* dy = dev_upload(y);
    uint16_t* dy16 = dev_upload(std::vector<uint16_t>((size_t) value_dim));
    std::vector<float> out((size_t) p.n_embd);
    float* dout = dev_upload(std::vector<float>((size_t) p.n_embd));
    ik2::qwen4::gdn_project_out(blas, p, w, dy, dy16, dout, nullptr);
    cu(cudaDeviceSynchronize(), "sync");
    cu(cudaMemcpy(out.data(), dout, out.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy out");

    std::vector<float> r_out((size_t) p.n_embd);
    ik2::qwen4::proj_ref::project_out(p.n_embd, value_dim, w_out.data(), y.data(), r_out.data());
    double worst_out = 0.0;
    for (size_t i = 0; i < out.size(); ++i) {
        const double d = std::fabs((double)out[i] - (double)r_out[i]);
        const double scale = std::fabs((double)r_out[i]) + 1e-3;
        if (d / scale > worst_out) worst_out = d / scale;
    }
    std::printf("out: max |device - reference| = %.3e\n", worst_out);

    cublasDestroy(blas);
    if (worst > 2e-3 || worst_out > 2e-3) {
        std::printf("ik2_qwen4_proj: MISMATCH\n");
        return 1;
    }
    std::printf("ik2_qwen4_proj: the device projections match the host reference\n");
    return 0;
}

#endif  // IK2_QWEN4_PROJ_PROBE
