// ik2_qwen4_prefill.cu - the prefill kernels: a chunk of T tokens instead of one.
//
// Four kernels, each a batched form of its decode counterpart:
//
//   gdn_gates       the gates and the betas, one thread per (token, head)
//   gdn_conv        the 4-tap causal conv, one thread per channel walking the chunk
//   gdn_l2          the L2 norm of the q and k heads, one block per (token, head)
//   gdn_recurrence  the serial recurrence, one block per (head, column block) walking the chunk
//   route           the router, one warp per token
//
// The arithmetic and the layouts are the ones src/ik2/ik2_qwen4_prefill_ref.cuh spells out; that file is the
// ground truth this is checked against on hardware.
#include "ik2_qwen4_prefill.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <float.h>

namespace ik2::qwen4 {

namespace {

/// The softplus the engine uses, saturated so exp cannot overflow.
__device__ __forceinline__ float softplus_sat(float v) { return v > 20.0f ? v : log1pf(expf(v)); }

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

/// One thread per (token, head).
__global__ void gdn_gates_kernel(const float* __restrict__ ab, const float* __restrict__ dt,
                                 const float* __restrict__ ssm_a, float* __restrict__ gate,
                                 float* __restrict__ beta, int64_t T, int64_t hv) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * hv) return;
    const int64_t t = i / hv, h = i % hv;
    const float v = ab[t * 2 * hv + h] + dt[h];
    gate[i] = softplus_sat(v) * ssm_a[h];
    beta[i] = sigm(ab[t * 2 * hv + hv + h]);
}

/// One thread per channel, walking the chunk.  The history is the channel's three oldest inputs.
__global__ void gdn_conv_kernel(float* __restrict__ hist, const float* __restrict__ qkv,
                                const float* __restrict__ w, float* __restrict__ h, int64_t T, int64_t c) {
    const int64_t ch = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= c) return;
    float v0 = hist[ch * 3 + 0], v1 = hist[ch * 3 + 1], v2 = hist[ch * 3 + 2];
    const float w0 = w[ch * 4 + 0], w1 = w[ch * 4 + 1], w2 = w[ch * 4 + 2], w3 = w[ch * 4 + 3];
    for (int64_t t = 0; t < T; ++t) {
        const float x = qkv[t * c + ch];
        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        h[t * c + ch] = s / (1.0f + expf(-s));
        v0 = v1;
        v1 = v2;
        v2 = x;
    }
    hist[ch * 3 + 0] = v0;
    hist[ch * 3 + 1] = v1;
    hist[ch * 3 + 2] = v2;
}

/// The L2 norm of one head's row: a block per (token, head), the reduction over the state size.
__global__ void gdn_l2_kernel(float* __restrict__ h, int64_t T, int64_t s, int64_t heads, float eps) {
    const int64_t t = blockIdx.y;
    const int64_t head = blockIdx.x;
    float* row = h + t * (heads * s) + head * s;
    float sq = 0.0f;
    for (int64_t i = threadIdx.x; i < s; i += blockDim.x) sq += row[i] * row[i];
    // The block's sum.
    __shared__ float part[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int o = 16; o; o >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, o);
    if (lane == 0) part[warp] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0;
        for (int w = 0; w < (blockDim.x + 31) / 32; ++w) total += part[w];
        part[0] = total;
    }
    __syncthreads();
    const float inv = rsqrtf(part[0] + eps);
    for (int64_t i = threadIdx.x; i < s; i += blockDim.x) row[i] *= inv;
}

/// The recurrence.  One block per (head, column block); the block walks the chunk in order, because token t's
/// state is token t-1's state.
///
/// The state is (S, HV, S) with j fastest: state[(i * HV + head) * S + j].  The head's q and k rows are the
/// ones paired with it by MODULO.
__global__ void gdn_recurrence_kernel(float* __restrict__ state, const float* __restrict__ h,
                                      const float* __restrict__ gate, const float* __restrict__ beta,
                                      float* __restrict__ oc, int64_t T, int64_t hk, int64_t hv, int64_t s,
                                      int64_t cols_per_block) {
    const int64_t head = blockIdx.x;
    const int64_t col0 = (int64_t) blockIdx.y * cols_per_block;
    const int64_t tid = threadIdx.x;
    const int64_t qh = head % hk;
    const int64_t c = 2 * hk * s + hv * s;

    // The column of the state this thread owns, and the rows it walks.
    const int64_t j = col0 + tid;
    const bool active = j < s;
    float acc = 0.0f;

    // The state lives in shared memory: the block's columns over all the rows.
    extern __shared__ float s_state[];
    float* sh = s_state + tid * s;   // the thread's column, s rows
    if (active)
        for (int64_t i = 0; i < s; ++i) sh[i] = state[(i * hv + head) * s + j];

    __shared__ float s_q[256], s_k[256];
    __shared__ float s_v[256];

    for (int64_t t = 0; t < T; ++t) {
        const float* ht = h + t * c;
        // The block's threads load the rows they need: the q and k rows of this head, and the v row.
        for (int64_t i = tid; i < s; i += blockDim.x) {
            s_q[i] = ht[qh * s + i];
            s_k[i] = ht[hk * s + qh * s + i];
        }
        if (tid == 0)
            for (int64_t i = 0; i < s; ++i) s_v[i] = ht[2 * hk * s + head * s + i];
        __syncthreads();

        if (active) {
            const float decay = expf(gate[t * hv + head]);
            const float b = beta[t * hv + head];
            float kv = 0.0f;
            for (int64_t i = 0; i < s; ++i) kv += sh[i] * s_k[i];
            const float delta = (s_v[j] - decay * kv) * b;
            float o = 0.0f;
            for (int64_t i = 0; i < s; ++i) {
                sh[i] = decay * sh[i] + s_k[i] * delta;
                o += sh[i] * s_q[i];
            }
            oc[t * hv * s + head * s + j] = o * rsqrtf((float) s);
            acc = 0.0f;
        }
        __syncthreads();
    }

    if (active)
        for (int64_t i = 0; i < s; ++i) state[(i * hv + head) * s + j] = sh[i];
}

/// One warp per token: the softmax over all the experts, the top-k, and the renormalisation.
///
/// The probabilities live in the warp's registers (one per expert the lane owns), so the top-k is a sequence
/// of warp-wide maxima with the winner masked off between rounds.  The ties go to the LOWER id, which is
/// what makes the selection deterministic.
template <int REG>
__global__ void route_kernel(const float* __restrict__ logits, int32_t* __restrict__ ids,
                             float* __restrict__ wout, int64_t T, int64_t n_expert, int top_k) {
    const int64_t t = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= T) return;
    const int lane = threadIdx.x & 31;
    const float* lg = logits + t * n_expert;

    float v[REG];
    float mx = -INFINITY;
    for (int i = 0; i < REG; ++i) {
        v[i] = lg[lane + i * 32];
        mx = fmaxf(mx, v[i]);
    }
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));

    float sum = 0.0f;
    for (int i = 0; i < REG; ++i) {
        v[i] = expf(v[i] - mx);
        sum += v[i];
    }
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float rcp = 1.0f / sum;
    for (int i = 0; i < REG; ++i) {
        v[i] *= rcp;
        // A NaN in the scores would poison every comparison; the engine maps it to -FLT_MAX.
        if (v[i] != v[i]) v[i] = -FLT_MAX;
    }

    for (int k = 0; k < top_k; ++k) {
        float bv = v[0];
        int32_t bid = lane;
        for (int i = 1; i < REG; ++i) {
            const int32_t id = lane + i * 32;
            if (v[i] > bv || (v[i] == bv && id < bid)) {
                bv = v[i];
                bid = id;
            }
        }
        for (int o = 16; o; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bid, o);
            if (ob > bv || (ob == bv && oi < bid)) {
                bv = ob;
                bid = oi;
            }
        }
        // The lane that owns the winner masks it off, so the next round takes the next best.
        if ((bid & 31) == lane) v[bid >> 5] = -FLT_MAX;
        if (k == lane) {
            ids[t * top_k + k] = bid;
            wout[t * top_k + k] = bv;
        }
        __syncwarp();
    }
    // The renormalisation over the selected ones.
    float selected = 0.0f;
    for (int k = 0; k < top_k; ++k) selected += wout[t * top_k + k];
    const float norm = selected > 0.0f ? 1.0f / selected : 0.0f;
    for (int k = 0; k < top_k; ++k) wout[t * top_k + k] *= norm;
}

}  // namespace

void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T,
               int64_t h_v, void* stream) {
    if (!ab || !dt || !ssm_a || !gate || !beta || T <= 0 || h_v <= 0) return;
    const int64_t n = T * h_v;
    gdn_gates_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(ab, dt, ssm_a, gate, beta,
                                                                                    T, h_v);
}

void gdn_conv(float* hist, const float* qkv, const float* conv_w, float* h, int64_t T, int64_t c, void* stream) {
    if (!hist || !qkv || !conv_w || !h || T <= 0 || c <= 0) return;
    gdn_conv_kernel<<<(unsigned)((c + 255) / 256), 256, 0, (cudaStream_t) stream>>>(hist, qkv, conv_w, h, T, c);
}

void gdn_l2(float* h, int64_t T, const GdnChunkGeom& g, float eps, void* stream) {
    if (!h || T <= 0 || g.s <= 0 || g.h_k <= 0) return;
    const int threads = 256;
    dim3 grid((unsigned)(2 * g.h_k), (unsigned)T);
    gdn_l2_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(h, T, g.s, 2 * g.h_k, eps);
}

void gdn_recurrence(float* state, const float* h, const float* gate, const float* beta, float* oc, int64_t T,
                    const GdnChunkGeom& g, void* stream) {
    if (!state || !h || !gate || !beta || !oc || T <= 0 || g.s <= 0) return;
    // One block per (head, column block); the block covers 32 columns and keeps its column of the state in
    // shared memory.
    const int64_t cols = 32;
    const int64_t blocks = (g.s + cols - 1) / cols;
    const size_t shared = (size_t) cols * (size_t) g.s * sizeof(float);
    dim3 grid((unsigned)g.h_v, (unsigned)blocks);
    gdn_recurrence_kernel<<<grid, (unsigned)cols, shared, (cudaStream_t) stream>>>(
        state, h, gate, beta, oc, T, g.h_k, g.h_v, g.s, cols);
}

void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, int top_k,
           void* stream) {
    if (!logits || !ids || !weights || T <= 0 || n_expert <= 0 || top_k <= 0) return;
    // The probabilities live in the warp's registers, so the number of experts must be a multiple of 32 and
    // fit the per-lane register budget (up to 512 experts).
    if (n_expert % 32 != 0 || n_expert > 512) return;
    const int threads = 256;
    const int warps_per_block = threads / 32;
    const unsigned blocks = (unsigned)((T + warps_per_block - 1) / warps_per_block);
    cudaStream_t st = (cudaStream_t) stream;
    switch (n_expert / 32) {
        case 1: route_kernel<1><<<blocks, threads, 0, st>>>(logits, ids, weights, T, n_expert, top_k); break;
        case 2: route_kernel<2><<<blocks, threads, 0, st>>>(logits, ids, weights, T, n_expert, top_k); break;
        case 4: route_kernel<4><<<blocks, threads, 0, st>>>(logits, ids, weights, T, n_expert, top_k); break;
        case 8: route_kernel<8><<<blocks, threads, 0, st>>>(logits, ids, weights, T, n_expert, top_k); break;
        case 12: route_kernel<12><<<blocks, threads, 0, st>>>(logits, ids, weights, T, n_expert, top_k); break;
        case 16: route_kernel<16><<<blocks, threads, 0, st>>>(logits, ids, weights, T, n_expert, top_k); break;
        default: break;   // the caller asked for a shape this kernel does not cover
    }
}

}  // namespace ik2::qwen4