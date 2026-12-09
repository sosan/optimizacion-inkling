// tests/ik2_tma_test.cu - parity harness for the sm_120+ TMA host->VRAM path (src/ik2/ik2_tma.cu).
//
// On a Blackwell (sm_120+) box with IK2_TMA_H2D=1: copies pinned host -> device through ik2_tma_h2d_async
// and byte-compares against a cudaMemcpyAsync reference, over several sizes (one chunk, chunk + tail,
// several chunks).  Also asserts the fallback contract: small or unaligned copies return false so the
// caller's cudaMemcpyAsync runs.  On any other arch (or without the env) the test passes trivially after
// checking that ik2_tma_h2d_supported() is false and the fallback returns false.
//
//   nvcc -arch=sm_120 tests/ik2_tma_test.cu src/ik2/ik2_tma.cu -o ik2_tma_test && IK2_TMA_H2D=1 ./ik2_tma_test
#include "ik2_tma.cuh"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); return 1; } } while (0)

int main() {
    const bool sup = ik2_tma_h2d_supported();
    std::printf("ik2_tma_h2d_supported() = %d (IK2_TMA_H2D=%s, arch sm_%d%d)\n", (int) sup,
                std::getenv("IK2_TMA_H2D") ? std::getenv("IK2_TMA_H2D") : "(unset)",
                [&] { int d = 0; cudaDeviceProp p{}; cudaGetDevice(&d); cudaGetDeviceProperties(&p, d); return p.major; }(),
                [&] { int d = 0; cudaDeviceProp p{}; cudaGetDevice(&d); cudaGetDeviceProperties(&p, d); return p.minor; }());

    // fallback contract, independent of arch
    if (ik2_tma_h2d_async(nullptr, nullptr, 1024, 0)) { std::fprintf(stderr, "FAIL: small copy accepted\n"); return 1; }
    {
        void* h = nullptr; uint8_t* d = nullptr;
        CK(cudaHostAlloc(&h, 4096, cudaHostAllocDefault));
        CK(cudaMalloc(&d, 4096));
        if (ik2_tma_h2d_async(d + 8, h, 4096, 0)) { std::fprintf(stderr, "FAIL: unaligned copy accepted\n"); return 1; }
        CK(cudaFreeHost(h)); CK(cudaFree(d));
    }
    if (!sup) { std::printf("TMA path not active on this device/env: fallback checks passed\n"); return 0; }

    const size_t sizes[] = { 128 * 1024, 128 * 1024 + 4096, 5 * 128 * 1024 + 16, 3 * 1024 * 1024 };
    for (size_t bytes : sizes) {
        void* h = nullptr; uint8_t *d = nullptr, *d_ref = nullptr;
        CK(cudaHostAlloc(&h, bytes, cudaHostAllocDefault));
        CK(cudaMalloc(&d, bytes));
        CK(cudaMalloc(&d_ref, bytes));
        auto* hp = (uint8_t*) h;
        for (size_t i = 0; i < bytes; ++i) hp[i] = (uint8_t) (i * 2654435761u >> 13);
        CK(cudaMemcpy(d_ref, h, bytes, cudaMemcpyHostToDevice));
        if (!ik2_tma_h2d_async(d, h, bytes, 0)) { std::fprintf(stderr, "FAIL: supported copy refused (%zu bytes)\n", bytes); return 1; }
        CK(cudaDeviceSynchronize());
        std::vector<uint8_t> back(bytes);
        CK(cudaMemcpy(back.data(), d, bytes, cudaMemcpyDeviceToHost));
        if (std::memcmp(back.data(), hp, bytes) != 0) {
            size_t i = 0; while (i < bytes && back[i] == hp[i]) ++i;
            std::fprintf(stderr, "FAIL: mismatch at byte %zu of %zu\n", i, bytes);
            return 1;
        }
        std::printf("ok %zu bytes (TMA path, bit-exact vs cudaMemcpyAsync)\n", bytes);
        CK(cudaFreeHost(h)); CK(cudaFree(d)); CK(cudaFree(d_ref));
    }
    std::printf("PASS\n");
    return 0;
}
