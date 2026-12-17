// src/ik2/ik2_qwen4_sample.cu - the device's half of the sampling: the top-K of the logits.
//
// The arithmetic of the distribution is in the header (ik2_qwen4_sample.hpp), where a host test can
// check it.  What needs a GPU is the SELECTION: the logits are (n_vocab) floats - 151936 of them - and
// picking the largest sixty of them on the host would cost more than the model step that produced them.
//
// THE SELECTION IS THE ENGINE'S.  `cand_topk` (src/ik2/ik2_kernels.cu) is a histogram of the values over
// a range, a threshold bin where the K-th value falls, and a gather of everything above it.  It is exact
// (the count can exceed K when the values tie inside the threshold bin, and the caller takes the largest
// of those), and it is what the engine's own path uses.
//
// THE RANGE IS COMPUTED, NOT ASSUMED.  The engine's path knows its logits are soft-capped to a known
// range; these are not, so a reduction over the values gives the range the histogram needs.  It is a
// block-wide reduction and it is the same cost as the copy of the logits to the host that the greedy path
// already paid.
//
// THE REDUCTION IS OVER MONOTONE KEYS, NOT OVER THE FLOATS' BITS.  `atomicMin` on a float's bits does NOT
// preserve the order when negatives are involved, and the logits are negative all the time: -2.0 is
// 0xC0000000 (-1073741824 as a signed int) and -1.0 is 0xBF800000 (-1082130432), so the integer of -1.0 is
// the SMALLER one and the minimum of the two would come out as -1.0.  A wrong range means the histogram
// bins the values wrongly and the top-K selects the wrong set - silently.
#include "ik2_qwen4_sample.cuh"

#include <cuda_runtime.h>

#include "ik2_kernels.cuh"

namespace ik2::qwen4 {

namespace {

/// La clave monótona y su inversa viven en la CABECERA (`ik2_qwen4_sample.cuh`), `__host__ __device__`: la
/// propiedad que hay que comprobar es aritmética (el orden), no paralelismo, y así un test de host las
/// comprueba sin GPU.

/// The smallest and the largest of the logits, as MONOTONE KEYS: out[0] is the min's key and out[1] the
/// max's.  The caller converts them back.
__global__ void logit_range_kernel(const float* __restrict__ x, int64_t n, unsigned* __restrict__ out) {
    float lo = INFINITY, hi = -INFINITY;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) blockDim.x * gridDim.x) {
        const float v = x[i];
        lo = fminf(lo, v);
        hi = fmaxf(hi, v);
    }
    // the block's reduction: the min and the max are independent, so two shared arrays
    unsigned lmin = monotone_key(lo), lmax = monotone_key(hi);
    // the warp's reduction first: a shuffle is cheaper than shared memory
    for (int off = 16; off > 0; off >>= 1) {
        const unsigned a = __shfl_down_sync(0xFFFFFFFFu, lmin, off);
        const unsigned b = __shfl_down_sync(0xFFFFFFFFu, lmax, off);
        lmin = min(lmin, a);
        lmax = max(lmax, b);
    }
    __shared__ unsigned wmin[32], wmax[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) {
        wmin[warp] = lmin;
        wmax[warp] = lmax;
    }
    __syncthreads();
    const int nwarp = (int) (blockDim.x + 31) / 32;
    if (threadIdx.x == 0) {
        unsigned bmin = wmin[0], bmax = wmax[0];
        for (int w = 1; w < nwarp; ++w) {
            bmin = min(bmin, wmin[w]);
            bmax = max(bmax, wmax[w]);
        }
        atomicMin(out + 0, bmin);
        atomicMax(out + 1, bmax);
    }
}

}  // namespace

/// El centinela del reduction: {+inf, -inf} como CLAVES, en el DEVICE, una vez por proceso.
///
/// NO ES UN ARRASTRO DE PILA.  Las primeras versiones hacian `cudaMemcpyAsync(out, &inf, ..., HostToDevice)`
/// con la direccion de un `float` local: la copia es ASINCRONA, así que el valor puede leerse despues de
/// que la funcion haya salido - un uso posterior de memoria.  El centinela vive en el device.
unsigned* range_sentinel() {
    static unsigned* ptr = nullptr;
    if (ptr == nullptr) {
        const unsigned h[2] = {monotone_key(INFINITY), monotone_key(-INFINITY)};
        if (cudaMalloc((void**) &ptr, 2 * sizeof(unsigned)) != cudaSuccess) return nullptr;
        cudaMemcpy(ptr, h, 2 * sizeof(unsigned), cudaMemcpyHostToDevice);
    }
    return ptr;
}

void qwen4_logit_range(const float* logits, int64_t n, float* out_minmax, void* stream) {
    if (!logits || !out_minmax || n <= 0) return;
    unsigned* sent = range_sentinel();
    if (!sent) return;
    cudaMemcpyAsync(out_minmax, sent, 2 * sizeof(unsigned), cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
    logit_range_kernel<<<8, 256, 0, (cudaStream_t) stream>>>(logits, n, (unsigned*) out_minmax);
}

void qwen4_topk_candidates(const float* logits, int64_t n, int K, int cap, int* scratch, int* out, void* stream) {
    if (!logits || !out || n <= 0 || K <= 0) return;
    // THE RANGE, como claves y convertidas de vuelta a float.
    unsigned* range = reinterpret_cast<unsigned*>(out + 2 + 2 * cap);   // the range rides at the buffer's end
    qwen4_logit_range(logits, n, reinterpret_cast<float*>(range), stream);
    unsigned h_range[2] = {0u, 0u};
    cudaMemcpyAsync(h_range, range, 8, cudaMemcpyDeviceToHost, (cudaStream_t) stream);
    cudaStreamSynchronize((cudaStream_t) stream);
    const float lo = from_monotone_key(h_range[0]), hi = from_monotone_key(h_range[1]);
    if (!(hi > lo)) {
        // ALL THE LOGITS ARE EQUAL (or there is only one): the histogram would divide by zero.  The
        // candidate is then the first token.
        cudaMemsetAsync(out, 0, (size_t) (2 + 2 * cap + 2) * 4, (cudaStream_t) stream);
        out[0] = 1;
        out[2] = 0;
        reinterpret_cast<float*>(out + 2 + 2 * cap)[0] = lo;
        return;
    }
    k::cand_topk(logits, (int) n, lo, hi, K, cap, scratch, out, (cudaStream_t) stream);
}

}  // namespace ik2::qwen4
