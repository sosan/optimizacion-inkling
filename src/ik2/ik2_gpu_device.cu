// ik2_gpu_device.cu - the device query for the gpu seam (DESIGN.md "5.1"): fills Facts from cudaGetDeviceProperties /
// cudaMemGetInfo / driver+runtime versions.  This is the ONLY file in the gpu seam that needs a GPU / nvcc; the rest
// of the seam (ik2_gpu.cuh) is host-only and tests without it.  Build on a CUDA machine:
//   nvcc -std=c++20 -I src/ik2 src/ik2/ik2_gpu_device.cu -o /tmp/ik2_gpu_device && /tmp/ik2_gpu_device 0
// Or via CMake: the ik2_gpu_device target (CUDA branch) builds this and links it as a probe executable.
#include "ik2_gpu.cuh"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ik2::gpu {

// CUDA error check (mirrors the engine's CU() macro in ik2_main.cu:113).
#define IK2_CU(x)                                                        \
    do {                                                                 \
        cudaError_t e_ = (x);                                            \
        if (e_ != cudaSuccess) {                                         \
            std::fprintf(stderr, "cuda error %s at %s:%d\n",             \
                cudaGetErrorString(e_), __FILE__, __LINE__);             \
            return Facts{};                                              \
        }                                                                \
    } while (0)

Facts read(int device) {
    Facts f;
    cudaDeviceProp prop{};
    IK2_CU(cudaGetDeviceProperties(&prop, device));

    std::strncpy(f.name.data(), prop.name, f.name.size() - 1);
    f.name[f.name.size() - 1] = '\0';

    f.cc_major = prop.major;
    f.cc_minor = prop.minor;
    f.sms = prop.multiProcessorCount;
    f.smem_per_sm_bytes = (int) prop.sharedMemPerMultiprocessor;
    f.smem_block_bytes = (int) prop.sharedMemPerBlock;
    f.smem_block_optin_bytes = prop.sharedMemPerBlockOptin;
    f.sm_clock_khz = prop.clockRate;
    f.l2_bytes = (size_t) prop.l2CacheSize;
    f.vram_bytes = prop.totalGlobalMem;

    // the free VRAM at read() time (upstream's Facts carries the total; the probe prints the free too).
    size_t free_vram = 0, total_vram = 0;
    IK2_CU(cudaMemGetInfo(&free_vram, &total_vram));
    if (total_vram) f.vram_bytes = total_vram;

    // driver + runtime versions (e.g. 12080 for CUDA 12.8).
    int drv = 0, rt = 0;
    IK2_CU(cudaDriverGetVersion(&drv));
    IK2_CU(cudaRuntimeGetVersion(&rt));
    f.cuda_driver_version = drv;
    f.cuda_runtime_version = rt;
    // the toolkit that built this binary (the L2 hints need 13.4+)
    f.cuda_toolkit_version = CUDART_VERSION;
    f.has_l2_hints_compiled = (rt >= 13040);

    const int cc = f.cc();
    // hardware FP8 MMA: sm_89+ (sm_86 decodes FP8 in software).
    f.has_fp8 = (cc >= 89);
    // multi-CTA clusters: Hopper sm_90 (false on sm_86 / sm_89 / sm_120).
    f.has_clusters = (cc == 90);
    // programmatic dependent launch: sm_90+.
    f.has_pdl = (cc >= 90);
    // L2 evict-first: sm_80+.
    f.has_l2_evict_first = (cc >= 80);
    // cooperative launch: sm_60+.
    f.has_coop_launch = (cc >= 60);
    // CUDA 12.8 conditional graph nodes.
    f.has_graph_conditionals = (rt >= 12080);
    // block-scaled MMA: cc == 120 && the SM120A build flag (set by CMake when IK2_HAS_SM120A is defined).
#ifdef IK2_HAS_SM120A
    f.has_block_scaled_mma = (cc == 120);
#else
    f.has_block_scaled_mma = false;
#endif
    return f;
}

}  // namespace ik2::gpu

// Probe main: print the facts of device 0 (or argv[1]).  Useful on a GPU machine to verify read().
int main(int argc, char** argv) {
    const int dev = (argc > 1) ? std::atoi(argv[1]) : 0;
    ik2::gpu::Facts f = ik2::gpu::read(dev);
    if (f.name[0] == '\0') {
        std::fprintf(stderr, "ik2_gpu_device: read() failed on device %d\n", dev);
        return 1;
    }
    size_t free_vram = 0, total_vram = 0;
    cudaMemGetInfo(&free_vram, &total_vram);
    std::printf("device %d: %s\n", dev, f.name.data());
    std::printf("  cc sm_%d%d  vram %.1f GiB (free %.1f GiB)\n",
        f.cc_major, f.cc_minor, f.vram_bytes / 1073741824.0, free_vram / 1073741824.0);
    std::printf("  sms=%d l2=%.1f MiB smem_optin=%d runtime=%d driver=%d\n",
        f.sms, f.l2_bytes / 1048576.0, f.smem_block_optin_bytes, f.cuda_runtime_version, f.cuda_driver_version);
    std::printf("  fp8=%d clusters=%d pdl=%d l2_evict=%d coop=%d graph_cond=%d block_scaled_mma=%d\n",
        f.has_fp8, f.has_clusters, f.has_pdl, f.has_l2_evict_first, f.has_coop_launch,
        f.has_graph_conditionals, f.has_block_scaled_mma);
    return 0;
}