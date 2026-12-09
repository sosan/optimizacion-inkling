// src/ik2/ik2_tma.cu - cp.async.bulk host->VRAM staging for sm_120+ (see ik2_tma.cuh).
// One CTA hops pinned host -> shared -> device global in 128 KiB chunks: the load is a
// cp.async.bulk.shared::cta.global tracked by an mbarrier, the store a cp.async.bulk.global.shared::cta
// bulk_group.  sm_90+ PTX only; on older archs (or HIP) the host side returns false and callers memcpy.
#include "ik2_tma.cuh"

#include <cstdlib>
#include <cstdint>

#if !defined(STRATA_USE_HIP)

namespace {
constexpr size_t kChunk = 128 * 1024;   // dynamic smem per hop (sm_90+ allows 227 KiB)

__global__ void __launch_bounds__(32) tma_h2d_kernel(char* __restrict__ dst, const char* __restrict__ src, size_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ char smem[];   // dynamic smem base is 16-byte aligned by contract
    __shared__ alignas(8) unsigned long long mbar;
    const unsigned a_mbar = (unsigned) __cvta_generic_to_shared(&mbar);
    const unsigned a_buf  = (unsigned) __cvta_generic_to_shared(smem);
    if (threadIdx.x == 0)
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(a_mbar));
    __syncthreads();
    unsigned phase = 0;
    for (size_t off = 0; off < bytes; off += kChunk) {
        const size_t rem = bytes - off;
        const unsigned n = (unsigned) (rem < kChunk ? rem : kChunk);   // multiple of 16 by contract
        if (threadIdx.x == 0) {
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a_mbar), "r"(n));
            asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         :: "r"(a_buf), "l"(src + off), "r"(n), "r"(a_mbar) : "memory");
            for (;;) {
                unsigned done;
                asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                             : "=r"(done) : "r"(a_mbar), "r"(phase));
                if (done) break;
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                         :: "l"(dst + off), "r"(a_buf), "r"(n) : "memory");
            asm volatile("cp.async.bulk.commit_group;" ::: "memory");
            asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
            phase ^= 1u;
        }
        __syncthreads();
    }
#endif  // __CUDA_ARCH__ >= 900
}
}  // namespace

bool ik2_tma_h2d_supported() {
    static int ok = -1;
    if (ok < 0) {
        ok = 0;
        const char* e = std::getenv("IK2_TMA_H2D");
        if (e && std::atoi(e)) {
            int dev = 0;
            if (cudaGetDevice(&dev) == cudaSuccess) {
                cudaDeviceProp pr{};
                // SM120 (GB202, RTX 5090) and descendants: pr.major >= 12.  B300 (sm_103a) is major 10.
                if (cudaGetDeviceProperties(&pr, dev) == cudaSuccess && pr.major >= 12 &&
                    cudaFuncSetAttribute(tma_h2d_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kChunk) == cudaSuccess)
                    ok = 1;
            }
        }
    }
    return ok == 1;
}

bool ik2_tma_h2d_async(void* dst, const void* src, size_t bytes, cudaStream_t s) {
    if (bytes < kChunk) return false;
    if ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src) | bytes) & 15u) return false;
    if (!ik2_tma_h2d_supported()) return false;
    tma_h2d_kernel<<<1, 32, kChunk, s>>>((char*) dst, (const char*) src, bytes);
    return cudaGetLastError() == cudaSuccess;
}

#else   // STRATA_USE_HIP: no TMA path, callers keep their hipMemcpyAsync

bool ik2_tma_h2d_supported() { return false; }
bool ik2_tma_h2d_async(void*, const void*, size_t, cudaStream_t) { return false; }

#endif  // STRATA_USE_HIP
