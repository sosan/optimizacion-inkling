// src/ik2/ik2_qwen4_experts.cu - the routed experts' device half.
#include "ik2_qwen4_experts.cuh"

#include <cuda_runtime.h>

#include "ik2_kernels.cuh"
#include "strata/kernels/elementwise.hpp"

namespace ik2::qwen4 {

namespace {

/// acc[i] += w * y[i] - the router's weight on one expert's output.
///
/// The weight is a DEVICE value (the router wrote it on the device), so it cannot be a kernel argument: a
/// host float would mean reading it back, which syncs the stream in the middle of the layer.
__global__ void axpy_kernel(const float* __restrict__ y, const float* __restrict__ w, float* __restrict__ acc,
                            int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    acc[i] += w[0] * y[i];
}

/// out[i] = silu(gate[i]) * up[i] - the expert's middle step.
///
/// silu is applied IN PLACE on the gate first (the Strata set has it), and then the product is this kernel's
/// own: the set has no product of two vectors.
__global__ void silu_mul_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = gate[i] * up[i];
}

/// GATHERS THE GROUP'S ROWS: `xg[j] = x16[token[j]]` - the group's tokens, contiguous, so the group's
/// projections can be ONE GEMM with as many rows as the group has tokens.
///
/// `token` is the pair list's token column, in pair order; the group's rows are the pairs `start .. start+n`
/// of it, so the group's rows in `xg` are contiguous.
__global__ void gather_rows_kernel(const uint16_t* __restrict__ x16, const int32_t* __restrict__ token,
                                   uint16_t* __restrict__ xg, int64_t ne, int64_t rows) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * ne) return;
    const int64_t r = i / ne, d = i - r * ne;
    const int64_t t = token[r];
    xg[i] = x16[t * ne + d];
}

/// THE GROUP'S WEIGHTED SUMS: `acc[token[j]] += w[slot[j]] * y[j]` for the group's j rows.
///
/// The group's rows are the pairs `start .. start+n`; `y` is the group's output, `n` rows of `ne` floats.
/// The weights are the ROUTER'S, on the device: one launch for the whole group, so a group of n tokens costs
/// ONE launch instead of n.
__global__ void axpy_group_kernel(const float* __restrict__ y, const float* __restrict__ weights,
                                   const int32_t* __restrict__ token, const int32_t* __restrict__ slot,
                                   float* __restrict__ acc, int64_t n_rows, int64_t ne, int64_t y_stride) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne) return;
    const int64_t j = (int64_t) blockIdx.y;
    if (j >= n_rows) return;
    const float wgt = weights[slot[j]];
    acc[(int64_t) token[j] * ne + i] += wgt * y[j * y_stride + i];
}

/// silu(gate) * up, AND the FP16 image of the result - both in one kernel.
///
/// The down projection reads h in FP16, and the conversion used to be a launch of its own; the product is
/// the kernel's own output, so it can write both images at once.
__global__ void silu_mul_f16_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                     float* __restrict__ out, uint16_t* __restrict__ out16, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    const float v = g * up[i];
    out[i] = v;
    // la MISMA conversion que usa el resto del motor (`f2h`): redondeo a mas cercano, par
    out16[i] = __half_as_ushort(__float2half_rn(v));
}

}  // namespace

void experts_run_grouped(cublasHandle_t blas, const Geometry& g, const ExpertWeights& w, const MoePair* pairs,
                          const MoeGroup* groups, int32_t n_groups, const int32_t* pair_token,
                          const int32_t* pair_slot, const float* weights, const uint16_t* x16, uint16_t* xg,
                          int32_t n_pairs, float* acc, ExpertScratch& s, ExpertPool* pool, int layer,
                          void* stream) {
    if (!expert_type_supported(w.type)) return;   // (the caller checked; this is the belt to the braces)
    const int64_t ne = g.n_embd, nff = g.n_ff;
    const uint64_t elems = (uint64_t) ne * (uint64_t) nff;
    const int threads = 256;
    const int64_t oblocks = (ne + threads - 1) / threads;

    // ---- the chunk's rows, gathered in pair order: the group's rows are then CONTIGUOUS, so the group's
    //      projections are one GEMM with as many rows as the group has tokens.
    //
    // ONE gather for the whole layer, not one per group: the pairs are already in pair order, so the
    // group's rows are a contiguous run of `xg`.
    {
        const int64_t total = (int64_t) n_pairs * ne;
        const int64_t blocks = (total + threads - 1) / threads;
        if (total > 0)
            gather_rows_kernel<<<(unsigned) blocks, threads, 0, (cudaStream_t) stream>>>(x16, pair_token, xg, ne,
                                                                                        n_pairs);
    }
    for (int32_t gi = 0; gi < n_groups; ++gi) {
        const int32_t start = groups[gi].start;
        const int32_t n = groups[gi].size;
        if (n <= 0) continue;
        const int32_t e = pairs[start].expert;
        if (e < 0 || e >= (int32_t) w.n_expert) continue;

        // THE EXPERT'S BYTES.  The pool holds them already (the slot's three matrices, contiguous), so a
        // resident expert costs NO copy: the dequantizer reads the slot.  A miss brings it in - the pool
        // does the copy, from the same host pointers, into its own slot.
        const uint8_t* raw = s.raw;
        if (pool) {
            uint8_t* slot = pool->acquire(layer, e, w.gate + (uint64_t) e * w.stride,
                                          w.up + (uint64_t) e * w.stride, w.down + (uint64_t) e * w.stride, w.stride,
                                          stream);
            if (slot) raw = slot;
        }
        if (raw == s.raw) {
            // no pool, or the pool is full: the expert's three quantized matrices, over as they are
            cudaMemcpyAsync(s.raw, w.gate + (uint64_t) e * w.stride, w.stride, cudaMemcpyHostToDevice,
                            (cudaStream_t) stream);
            cudaMemcpyAsync(s.raw + w.stride, w.up + (uint64_t) e * w.stride, w.stride, cudaMemcpyHostToDevice,
                            (cudaStream_t) stream);
            cudaMemcpyAsync(s.raw + 2 * w.stride, w.down + (uint64_t) e * w.stride, w.stride, cudaMemcpyHostToDevice,
                            (cudaStream_t) stream);
        }

        // and their FP16 image: gate, up, then down.  THE THREE ARE ONE CALL: the same type, and the raw
        // buffer and the image both hold the three matrices contiguously, so one dequantization of three
        // matrices' worth of elements is what the three calls did.
        k::decode_f16((int) w.type, s.raw, (size_t) elems * 3, s.w, (cudaStream_t) stream);

        // the gate and up projections, over the group's rows
        k::gemm16(blas, s.w, (int) nff, (int) ne, xg + (int64_t) start * ne, n, s.gate, (int) nff);
        k::gemm16(blas, s.w + elems, (int) nff, (int) ne, xg + (int64_t) start * ne, n, s.up, (int) nff);
        // h = silu(gate) * up, and its FP16 image in the same kernel
        const int64_t hn = (int64_t) n * nff;
        const int64_t hblocks = (hn + threads - 1) / threads;
        silu_mul_f16_kernel<<<(unsigned) hblocks, threads, 0, (cudaStream_t) stream>>>(s.gate, s.up, s.h, s.h16, hn);
        // the down projection reads h
        k::gemm16(blas, s.w + 2 * elems, (int) ne, (int) nff, s.h16, n, s.y, (int) ne);

        // and the router's weight on the result, for the group's tokens: ONE launch for the whole group
        axpy_group_kernel<<<(unsigned) oblocks, (unsigned) n, 0, (cudaStream_t) stream>>>(
            s.y, weights, pair_token + start, pair_slot + start, acc, n, ne, ne);
    }
}

void experts_run(cublasHandle_t blas, const Geometry& g, const ExpertWeights& w, const int* ids, const float* weights,
                 int k, const float* x, const uint16_t* x16, ExpertScratch& s, ExpertPool* pool, int layer,
                 void* stream) {
    if (!expert_type_supported(w.type)) return;   // (the caller checked; this is the belt to the braces)
    const int64_t ne = g.n_embd, nff = g.n_ff;
    const uint64_t elems = (uint64_t) ne * (uint64_t) nff;
    const int threads = 256;
    const int64_t blocks = (nff + threads - 1) / threads;
    const int64_t oblocks = (ne + threads - 1) / threads;

    for (int j = 0; j < k; ++j) {
        const int e = ids[j];
        if (e < 0 || e >= w.n_expert) continue;

        // THE EXPERT'S BYTES.  The pool holds them already (the slot's three matrices, contiguous), so a
        // resident expert costs NO copy: the dequantizer reads the slot.  A miss brings it in - the pool
        // does the copy, from the same host pointers, into its own slot.
        const uint8_t* raw = s.raw;
        if (pool) {
            uint8_t* slot = pool->acquire(layer, e, w.gate + (uint64_t) e * w.stride,
                                          w.up + (uint64_t) e * w.stride, w.down + (uint64_t) e * w.stride, w.stride,
                                          stream);
            if (slot) raw = slot;
        }
        if (raw == s.raw) {
            // no pool, or the pool is full: the expert's three quantized matrices, over as they are
            cudaMemcpyAsync(s.raw, w.gate + (uint64_t) e * w.stride, w.stride, cudaMemcpyHostToDevice,
                            (cudaStream_t) stream);
            cudaMemcpyAsync(s.raw + w.stride, w.up + (uint64_t) e * w.stride, w.stride, cudaMemcpyHostToDevice,
                            (cudaStream_t) stream);
            cudaMemcpyAsync(s.raw + 2 * w.stride, w.down + (uint64_t) e * w.stride, w.stride, cudaMemcpyHostToDevice,
                            (cudaStream_t) stream);
        }

        // and their FP16 image: gate, up, then down
        k::decode_f16((int) w.type, raw, (size_t) elems, s.w, (cudaStream_t) stream);
        k::decode_f16((int) w.type, raw + w.stride, (size_t) elems, s.w + elems, (cudaStream_t) stream);
        k::decode_f16((int) w.type, raw + 2 * w.stride, (size_t) elems, s.w + 2 * elems, (cudaStream_t) stream);

        // the gate and up projections
        k::gemm16(blas, s.w, (int) nff, (int) ne, x16, 1, s.gate, (int) nff);
        k::gemm16(blas, s.w + elems, (int) nff, (int) ne, x16, 1, s.up, (int) nff);
        // h = silu(gate) * up
        strata::kernels::silu_inplace(s.gate, nff, stream);
        silu_mul_kernel<<<(unsigned) blocks, threads, 0, (cudaStream_t) stream>>>(s.gate, s.up, s.h, nff);
        // the down projection reads h, so h needs its FP16 image
        strata::kernels::f32_to_f16_bulk(s.h, s.h16, nff, stream);
        k::gemm16(blas, s.w + 2 * elems, (int) ne, (int) nff, s.h16, 1, s.y, (int) ne);

        // and the router's weight on the result
        axpy_kernel<<<(unsigned) oblocks, threads, 0, (cudaStream_t) stream>>>(s.y, weights + j, s.acc, ne);
    }
}

}  // namespace ik2::qwen4
