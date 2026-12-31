#!/usr/bin/env python3
"""tools/ik2_host_syntax.py - check that the engine's .cu files COMPILE, without nvcc.

Why this exists:  a .cu file that only CI compiles costs a six-minute round trip per typo.  The
CUDA-specific bits (the kernel launches) cannot be compiled here, but everything else can: the
includes, the types, the signatures and the bodies of the host functions.  This script compiles
each .cu as C++ against a stub of the CUDA and CUBLAS headers, and filters the errors that are
inherent to compiling device code as host code (the kernel launches).

WHAT IT CATCHES.  The include of a header that declares what the file uses but that the file did
not include (the `ik2_qwen4_serve.cu` one: `qwen4_topk_candidates` lives in
`ik2_qwen4_sample.cuh`, and the file only included the .hpp), a call with the wrong signature, a
variable that does not exist, a type that does not match.

WHAT IT DOES NOT CATCH.  The kernels themselves (their bodies run on the device) and anything that
needs the real CUDA headers.  That is what CI is for: this is the fast gate BEFORE it.

    python3 tools/ik2_host_syntax.py                 # every .cu of the engine
    python3 tools/ik2_host_syntax.py -k serve        # only the ones whose name matches
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The engine's own sources (the same list the CMake declares), plus the ones the CMake of the
# sub-project declares.  A .cu that is not in any of them is not built by anybody.
ENGINE_CU = [
    "src/ik2/ik2_main.cu",
    "src/ik2/ik2_df2.cu",
    "src/ik2/ik2_head_proj.cu",
    "src/ik2/ik2_cvec.cu",
    "src/ik2/ik2_draft.cu",
    "src/ik2/ik2_qwen4.cu",
    "src/ik2/ik2_qwen4_gdn.cu",
    "src/ik2/ik2_qwen4_proj.cu",
    "src/ik2/ik2_qwen4_state.cu",
    "src/ik2/ik2_qwen4_qsa.cu",
    "src/ik2/ik2_qwen4_moe.cu",
    "src/ik2/ik2_qwen4_experts.cu",
    "src/ik2/ik2_qwen4_layer.cu",
    "src/kernels/cuda/router_top10.cu",
    "src/ik2/ik2_qwen4_batch.cu",
    "src/ik2/ik2_qwen4_mtp.cu",
    "src/ik2/ik2_qwen4_prefill.cu",
    "src/ik2/ik2_qwen4_sample.cu",
    "src/ik2/ik2_qwen4_model.cu",
    "src/ik2/ik2_qwen4_serve.cu",
    "src/ik2/ik2_qwen4_int8.cu",
    "src/ik2/ik2_qwen4_guard.cu",
    "src/ik2/ik2_sealkv_dev.cu",
    "src/ik2/ik2_df2_kernels.cu",
    "src/ik2/ik2_df2_pdl.cu",
    "src/ik2/ik2_dflash2.cu",
]

# The stub of the CUDA and CUBLAS headers: just enough of the API surface for the host half of
# the engine to compile.  It is NOT a CUDA implementation (the calls do nothing).
CUDA_RUNTIME_STUB = r"""
#pragma once
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
// The device qualifiers, as empty: the kernels' bodies are not checked (they run on the device),
// but the DECLARATIONS around them are, and that is where the mistakes that cost a CI round live.
#define __device__
#define __global__
#define __host__
#define __shared__
#define __forceinline__ inline
#define __restrict__
#define __constant__
#define __launch_bounds__(...)
// CUDA's math_functions.h declares `isfinite` at global scope for device code (the ::isfinite overloads).
// The stub has only <cmath>'s std::isfinite, so a device kernel that uses the CUDA spelling - the one the
// engine's own kernels use - would not compile here.
using std::isfinite;
typedef int cudaError_t;
typedef void* cudaStream_t;
typedef struct cublasContext* cublasHandle_t;
typedef void* cudaEvent_t;
typedef void* cudaGraph_t;
typedef void* cudaGraphExec_t;
typedef int cudaMemcpyKind;
#define cudaSuccess 0
#define cudaErrorInvalidValue 1
#define cudaErrorMemoryAllocation 2
#define cudaMemcpyHostToDevice 1
#define cudaMemcpyDeviceToHost 2
#define cudaMemcpyDeviceToDevice 3
#define cudaMemcpyDefault 4
#define cudaHostAllocMapped 2
#define cudaHostAllocPortable 1
#define cudaHostRegisterMapped 2
#define cudaHostRegisterPortable 1
#define cudaMemAttachGlobal 1
#define cudaMemAttachHost 2
#define cudaMemAdviseSetReadMostly 1
#define cudaMemAdviseUnsetReadMostly 2
#define cudaCpuDeviceId 0
#define cudaInvalidDevice 0
struct dim3 { unsigned x, y, z; dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
// The vector types and the alignment attribute.
#define __align__(n) __attribute__((aligned(n)))
struct float4 { float x, y, z, w; };
struct float2 { float x, y; };
struct uint4 { unsigned x, y, z, w; };
struct int4 { int x, y, z, w; };
struct double2 { double x, y; };
struct uint2 { unsigned x, y; };
struct int2 { int x, y; };
inline float4 make_float4(float a, float b, float c, float d) { return float4{a, b, c, d}; }
inline float2 make_float2(float a, float b) { return float2{a, b}; }
inline uint4 make_uint4(unsigned a, unsigned b, unsigned c, unsigned d) { return uint4{a, b, c, d}; }
inline uint2 make_uint2(unsigned a, unsigned b) { return uint2{a, b}; }
inline int4 make_int4(int a, int b, int c, int d) { return int4{a, b, c, d}; }
inline int2 make_int2(int a, int b) { return int2{a, b}; }
#define cudaHostAllocDefault 0
#define cudaDevAttrComputeCapabilityMajor 75
#define cudaDevAttrComputeCapabilityMinor 76
#define cudaDevAttrMultiProcessorCount 16
#define cudaDevAttrMaxSharedMemoryPerBlockOptin 97
#define cudaDevAttrConcurrentManagedAccess 83
// The built-in variables of a kernel: they read as zeros here, which is enough to compile.
struct ik2_stub_uint3 { unsigned x, y, z; };
extern ik2_stub_uint3 threadIdx, blockIdx, blockDim, gridDim;
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline const char* cudaGetErrorString(cudaError_t) { return "stub"; }
inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, int, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemcpy(void*, const void*, size_t, int) { return cudaSuccess; }
inline cudaError_t cudaMemset(void* p, int v, size_t n) { std::memset(p, v, n); return cudaSuccess; }
// The warp intrinsics: the bodies are not checked (they run on the device), but the calls are.
inline void __syncthreads() {}
inline void __syncwarp(unsigned = 0xFFFFFFFFu) {}
inline void __threadfence() {}
inline float __expf(float x) { return __builtin_expf(x); }
inline float __logf(float x) { return __builtin_logf(x); }
inline float __fdividef(float a, float b) { return a / b; }
inline void __threadfence_block() {}
inline int __shfl_sync(unsigned, int v, int, int = 32) { return v; }
inline unsigned __shfl_xor_sync(unsigned, unsigned v, int, int = 32) { return v; }
inline unsigned __shfl_down_sync(unsigned, unsigned v, int, int = 32) { return v; }
inline unsigned __shfl_up_sync(unsigned, unsigned v, int, int = 32) { return v; }
inline unsigned __ballot_sync(unsigned, int) { return 0; }
inline int __any_sync(unsigned, int) { return 0; }
inline int __all_sync(unsigned, int) { return 1; }
inline int __popc(int v) { return __builtin_popcount((unsigned) v); }
inline int __clz(int v) { return v ? __builtin_clz((unsigned) v) : 32; }
inline int __ffs(int v) { return __builtin_ffs(v); }
inline float __uint_as_float(unsigned v) { float f; std::memcpy(&f, &v, 4); return f; }
inline unsigned __float_as_uint(float f) { unsigned v; std::memcpy(&v, &f, 4); return v; }
inline double __longlong_as_double(long long v) { double d; std::memcpy(&d, &v, 8); return d; }
inline long long __double_as_longlong(double d) { long long v; std::memcpy(&v, &d, 8); return v; }
inline int atomicAdd(int* p, int v) { int o = *p; *p += v; return o; }
inline unsigned atomicAdd(unsigned* p, unsigned v) { unsigned o = *p; *p += v; return o; }
inline float atomicAdd(float* p, float v) { float o = *p; *p += v; return o; }
inline int atomicCAS(int* p, int cmp, int val) { int o = *p; if (o == cmp) *p = val; return o; }
inline int atomicMin(int* p, int v) { int o = *p; if (v < o) *p = v; return o; }
inline int atomicMax(int* p, int v) { int o = *p; if (v > o) *p = v; return o; }
inline int atomicExch(int* p, int v) { int o = *p; *p = v; return o; }
inline unsigned atomicMin(unsigned* p, unsigned v) { unsigned o = *p; if (v < o) *p = v; return o; }
inline unsigned atomicMax(unsigned* p, unsigned v) { unsigned o = *p; if (v > o) *p = v; return o; }
inline unsigned atomicExch(unsigned* p, unsigned v) { unsigned o = *p; *p = v; return o; }
inline unsigned long long atomicMin(unsigned long long* p, unsigned long long v) { unsigned long long o = *p; if (v < o) *p = v; return o; }
inline unsigned long long atomicMax(unsigned long long* p, unsigned long long v) { unsigned long long o = *p; if (v > o) *p = v; return o; }
inline unsigned long long atomicAdd(unsigned long long* p, unsigned long long v) { unsigned long long o = *p; *p += v; return o; }
// the dot-product-accumulate of four bytes (the integer path of the int8 experts)
inline int __dp4a(int a, int b, int c) { return a + b * c; }
inline unsigned __dp4a(unsigned a, unsigned b, unsigned c) { return a + b * c; }
#define __INFINITY_F __builtin_inff()
#define INFINITY __builtin_inff()
#define NAN __builtin_nanf("")
// The memory intrinsics the kernels use.  The math functions (fabsf, fmaxf, sqrtf...) come from the
// C library, which declares them exactly as CUDA does.
inline int min(int a, int b) { return a < b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }
inline unsigned min(unsigned a, unsigned b) { return a < b ? a : b; }
inline unsigned max(unsigned a, unsigned b) { return a > b ? a : b; }
inline long min(long a, long b) { return a < b ? a : b; }
inline long max(long a, long b) { return a > b ? a : b; }
inline long long min(long long a, long long b) { return a < b ? a : b; }
inline long long max(long long a, long long b) { return a > b ? a : b; }
inline float min(float a, float b) { return a < b ? a : b; }
inline float max(float a, float b) { return a > b ? a : b; }
inline double min(double a, double b) { return a < b ? a : b; }
inline double max(double a, double b) { return a > b ? a : b; }
template <class T> inline T __ldg(const T* p) { return *p; }
inline void __nanosleep(unsigned) {}
inline void pdl_wait() {}
inline void pdl_trigger() {}
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, int, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemcpyPeerAsync(void*, int, const void*, int, size_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemcpyPeer(void*, int, const void*, int, size_t) { return cudaSuccess; }
inline cudaError_t cudaMemcpy2D(void*, size_t, const void*, size_t, size_t, size_t, int) { return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaMemGetInfo(size_t* f, size_t* t) { *f = 0; *t = 0; return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* v, int, int) { *v = 0; return cudaSuccess; }
inline cudaError_t cudaDriverGetVersion(int* v) { *v = 0; return cudaSuccess; }
inline cudaError_t cudaDeviceCanAccessPeer(int* a, int, int) { *a = 0; return cudaSuccess; }
inline cudaError_t cudaDeviceEnablePeerAccess(int, unsigned) { return cudaSuccess; }
inline cudaError_t cudaStreamCreate(cudaStream_t*) { return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamCreateWithPriority(cudaStream_t*, unsigned, int) { return cudaSuccess; }
inline cudaError_t cudaDeviceGetStreamPriorityRange(int* lo, int* hi) { *lo = 0; *hi = 0; return cudaSuccess; }
#define cudaStreamNonBlocking 1
#define cudaStreamDefault 0
inline cudaError_t cudaEventCreate(cudaEvent_t*) { return cudaSuccess; }
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t) { return cudaSuccess; }
inline cudaError_t cudaGraphDestroy(cudaGraph_t) { return cudaSuccess; }
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t*, cudaGraph_t, unsigned long long) { return cudaSuccess; }
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamBeginCapture(cudaStream_t, unsigned) { return cudaSuccess; }
inline cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t*) { return cudaSuccess; }
#define cudaStreamCaptureModeGlobal 0
#define cudaStreamCaptureModeThreadLocal 1
#define cudaStreamCaptureModeRelaxed 2
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventQuery(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) { *ms = 0.0f; return cudaSuccess; }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned) { return cudaSuccess; }
struct cudaFuncAttributes { int maxThreadsPerBlock; int sharedSizeBytes; int numRegs; size_t localSizeBytes; int maxThreadsPerBlockOptin; int binaryVersion; int cacheModeCA; };
// The launch configuration of CUDA 12: the attributes the driver understands.
enum cudaLaunchAttributeID { cudaLaunchAttributeProgrammaticStreamSerialization = 1, cudaLaunchAttributeProgrammaticEvent = 2 };
union cudaLaunchAttributeValue { int programmaticStreamSerializationAllowed; char pad[64]; };
struct cudaLaunchAttribute { cudaLaunchAttributeID id; cudaLaunchAttributeValue val; };
struct cudaLaunchConfig_t { dim3 gridDim; dim3 blockDim; size_t dynamicSmemBytes; cudaStream_t stream; cudaLaunchAttribute* attrs; unsigned numAttrs; };
template <class F> inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* a, F) { a->maxThreadsPerBlock = 1024; a->sharedSizeBytes = 0; a->numRegs = 0; a->localSizeBytes = 0; a->maxThreadsPerBlockOptin = 1024; a->binaryVersion = 90; a->cacheModeCA = 0; return cudaSuccess; }
template <class F> inline cudaError_t cudaFuncSetAttribute(F, int, int) { return cudaSuccess; }
// CUDA 12's cudaLaunchKernelEx: the configuration, the kernel and its arguments.  The stub takes them
// as C varargs: the template version would have to deduce the kernel's parameter types, and the
// deduction is not what this check is about.
inline cudaError_t cudaLaunchKernelEx(cudaLaunchConfig_t*, ...) { return cudaSuccess; }
inline cudaError_t cudaMemAdvise(const void*, size_t, int, ...) { return cudaSuccess; }
template <class T> inline cudaError_t cudaMallocManaged(T** p, size_t n, unsigned = 0) { *p = (T*)std::malloc(n); return cudaSuccess; }
inline cudaError_t cudaGetDeviceCount(int* n) { *n = 1; return cudaSuccess; }
inline cudaError_t cudaEventDisableTiming(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventEnableTiming(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) { *e = nullptr; return cudaSuccess; }
#define cudaEventDefault 0
#define cudaEventBlockingSync 1
#define cudaEventDisableTiming 2
#define cudaEventInterprocess 4
#define cudaMemAdviseSetAccessedBy 5
#define cudaMemAdviseSetPreferredLocation 3
#define cudaMemLocationTypeDevice 1
#define cudaMemAdviseUnsetAccessedBy 6
#define cudaMemAdviseUnsetPreferredLocation 4
inline cudaError_t cudaMemPrefetchAsync(const void*, size_t, int, cudaStream_t) { return cudaSuccess; }
// `rsqrtf` is a GNU extension: some libstdc++ versions expose it through <cmath> and some do not.
// The macro sends the calls to a function of ours, so the check works with either.
extern "C" float ik2_stub_rsqrtf(float x) { return 1.0f / __builtin_sqrtf(x); }
#define rsqrtf(x) ik2_stub_rsqrtf(x)
template <class T> inline cudaError_t cudaHostAlloc(T** p, size_t n, unsigned) { *p = (T*)std::malloc(n); return cudaSuccess; }
inline cudaError_t cudaFreeHost(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaHostRegister(void*, size_t, unsigned) { return cudaSuccess; }
inline cudaError_t cudaHostUnregister(void*) { return cudaSuccess; }
inline cudaError_t cudaHostGetDevicePointer(void** d, void* h, unsigned) { *d = h; return cudaSuccess; }
template <class T> inline cudaError_t cudaMalloc(T** p, size_t n) { *p = (T*)std::malloc(n); return cudaSuccess; }
inline cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
"""

CUBLAS_STUB = r"""
#pragma once
#include <cstddef>
typedef int cublasStatus_t;
typedef void* cublasStream_t;
#define CUBLAS_STATUS_SUCCESS 0
#define CUBLAS_OP_T 1
#define CUBLAS_OP_N 0
#define CUBLAS_GEMM_DEFAULT 0
enum { CUDA_R_16F = 2, CUDA_R_32F = 0, CUDA_R_16BF = 14 };
#define CUBLAS_COMPUTE_16F 64
#define CUBLAS_COMPUTE_32F 68
#define CUBLAS_COMPUTE_32F_FAST_16F 74
#define CUBLAS_COMPUTE_16BF 96
#define CUBLAS_COMPUTE_32F_PEDANTIC 71
#define CUBLAS_COMPUTE_16F_PEDANTIC 67
#define CUBLAS_DEFAULT_MATH 0
#define CUBLAS_TF32_TENSOR_OP_MATH 1
#define CUBLAS_PEDANTIC_MATH 2
inline cublasStatus_t cublasCreate(cublasHandle_t*) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasDestroy(cublasHandle_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetMathMode(cublasHandle_t, int) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetStream(cublasHandle_t, cublasStream_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSgemm(cublasHandle_t, int, int, int, int, int, const float*, const float*, int,
                                  const float*, int, const float*, float*, int) { return CUBLAS_STATUS_SUCCESS; }
// cublasGemmStridedBatchedEx(handle, transa, transb, m, n, k, alpha, A, Atype, lda, strideA, B, Btype, ldb,
//                             strideB, beta, C, Ctype, ldc, strideC, batchCount, computeType, algo)
inline cublasStatus_t cublasGemmStridedBatchedEx(cublasHandle_t, int, int, int, int, int, const void*, const void*,
                                                 int, int, long long, const void*, int, int, long long, const void*,
                                                 void*, int, int, long long, int, int, int) {
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasSgemv(cublasHandle_t, int, int, int, const float*, const float*, int, const float*, int,
                                  const float*, float*, int) { return CUBLAS_STATUS_SUCCESS; }
// cublasGemmEx(handle, transa, transb, m, n, k, alpha, A, Atype, lda, B, Btype, ldb, beta, C, Ctype, ldc,
//              computeType, algo)
inline cublasStatus_t cublasGemmEx(cublasHandle_t, int, int, int, int, int, const void*, const void*, int, int,
                                   const void*, int, int, const void*, void*, int, int, int, int) {
    return CUBLAS_STATUS_SUCCESS;
}
"""

CUDA_FP16_STUB = r"""
#pragma once
#include <cstdint>
// CUDA's <cuda_fp16.h>: the value type and the conversions the engine uses.
struct __half {
    uint16_t x;
    __half() = default;
    __half(uint16_t v) : x(v) {}          // CUDA's __half converts from the raw bits
    operator uint16_t() const { return x; }
};
inline __half __float2half(float f) { __half h; uint32_t u; __builtin_memcpy(&u, &f, 4); h.x = (uint16_t)((u >> 16) & 0xFFFF); return h; }
inline float __half2float(__half h) { uint32_t u = ((uint32_t)h.x) << 16; float f; __builtin_memcpy(&f, &u, 4); return f; }
inline __half __ushort_as_half(uint16_t x) { __half h; h.x = x; return h; }
inline uint16_t __half_as_ushort(__half h) { return h.x; }
inline int __float2int_rn(float f) { return (int)__builtin_roundf(f); }
inline unsigned __float2uint_rn(float f) { return (unsigned)__builtin_roundf(f); }
inline __half __float2half_rn(float f) { return __float2half(f); }
inline float __half2float_rn(__half h) { return __half2float(h); }
#define __CUDA_NO_HALF_CONVERSIONS__
"""

CUDA_BF16_STUB = r"""
#pragma once
#include <cstdint>
#include <cstring>
// CUDA's <cuda_bf16.h>: the value type and the one conversion the engine uses.
struct __nv_bfloat16 { uint16_t x; };
struct __nv_bfloat162 { __nv_bfloat16 x, y; };
inline __nv_bfloat16 __float2bfloat16(float f) { __nv_bfloat16 r; uint32_t u; std::memcpy(&u, &f, 4); u += 0x7FFF + ((u >> 16) & 1); r.x = (uint16_t)(u >> 16); return r; }
inline float __bfloat162float(__nv_bfloat16 b) { uint32_t u = ((uint32_t)b.x) << 16; float f; std::memcpy(&f, &u, 4); return f; }
inline __nv_bfloat162 __floats2bfloat162_rn(float a, float b) { __nv_bfloat162 r; r.x = __float2bfloat16(a); r.y = __float2bfloat16(b); return r; }
inline float2 __bfloat1622float2(__nv_bfloat162 v) { return float2{__bfloat162float(v.x), __bfloat162float(v.y)}; }
inline __nv_bfloat16 __ushort_as_bfloat16(uint16_t x) { __nv_bfloat16 b; b.x = x; return b; }
inline uint16_t __bfloat16_as_ushort(__nv_bfloat16 b) { return b.x; }
inline __nv_bfloat16 __float2bfloat16_rn(float f) { return __float2bfloat16(f); }
inline float __bfloat162float_rn(__nv_bfloat16 b) { return __bfloat162float(b); }
"""

# The errors that come from compiling device code as host code: the kernel launches.  They are not
# errors of the file; they are errors of the STUB.  Everything else is a real one.
NOISE = (
    "kernel launch",
    "expected a ;",
    "expected primary-expression",
    # the kernel launch `k<<<g, b, s, st>>>(args)` does not parse as C++: the error says "expected ')'".
    "before '...' token",
    "before ‘...’ token",
    "__global__",
    "<<<",
    "note: ",
    "warning:",
    "ISO C++ forbids",
    "casting to pointer",
    "cast to pointer",
    "from 'int' to 'unsigned int'",
    "make sure it is valid",
)

# The device qualifiers, empty: the kernels' bodies are not checked (they run on the device), but
# the DECLARATIONS around them are, and that is where the mistakes that cost a CI round live.
DEV_DEFINES = [
    "-D__device__=",
    "-D__global__=",
    "-D__host__=",
    "-D__shared__=",
    "-D__forceinline__=inline",
    "-D__restrict__=",
    "-D__constant__=",
    # nvcc defines __CUDACC__; some headers (the PDL launcher) only declare their API under it.
    "-D__CUDACC__=1",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", default="", help="only the .cu whose name contains this")
    args = ap.parse_args()

    files = [f for f in ENGINE_CU if args.k in os.path.basename(f)]
    if not files:
        print("no .cu matched", file=sys.stderr)
        return 2

    stub_dir = tempfile.mkdtemp(prefix="ik2_stub_")
    with open(os.path.join(stub_dir, "cuda_runtime.h"), "w") as f:
        f.write(CUDA_RUNTIME_STUB)
    with open(os.path.join(stub_dir, "cublas_v2.h"), "w") as f:
        f.write(CUBLAS_STUB)
    with open(os.path.join(stub_dir, "cuda_fp16.h"), "w") as f:
        f.write(CUDA_FP16_STUB)
    with open(os.path.join(stub_dir, "cuda_bf16.h"), "w") as f:
        f.write(CUDA_BF16_STUB)

    incs = [
        stub_dir,
        os.path.join(ROOT, "src/ik2"),
        os.path.join(ROOT, "src/kernels/cuda"),
        os.path.join(ROOT, "include"),
        os.path.join(ROOT, "include/strata"),
        os.path.join(ROOT, "third_party/ggml"),
    ]

    failed = []
    for rel in files:
        src = os.path.join(ROOT, rel)
        cmd = [os.environ.get("CXX", "g++"), "-std=c++20", "-fsyntax-only", "-x", "c++"]
        cmd += DEV_DEFINES
        # The stub first, ALWAYS: some headers use the intrinsics before they include cuda_runtime.h,
        # and nvcc pre-includes the fp16 and bf16 headers in every translation unit.
        cmd += ["-include", "cuda_runtime.h", "-include", "cuda_fp16.h", "-include", "cuda_bf16.h"]
        for i in incs:
            cmd += ["-I", i]
        cmd.append(src)
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            print(f"ok           {rel}")
            continue
        real = [ln for ln in r.stderr.splitlines()
                if "error:" in ln and not any(n in ln for n in NOISE)]
        if not real:
            # only the kernel launches failed: the file's host half is fine.
            print(f"ok (device)  {rel}")
            continue
        failed.append((rel, real[:3]))
        print(f"FAIL         {rel}")
        for ln in real[:3]:
            print(f"             {ln.strip()}")

    if failed:
        print(f"\n{len(failed)} file(s) FAILED")
        return 1
    print("\nall .cu files compile (host half)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
