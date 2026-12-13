// ik2_dflash2.cu - the device pieces of the DFlash2 drafter (z-lab/dflash):
//   1. the grouped dynamic causal convolution (GroupedDynamicCausalConv), and
//   2. the fused CandidateSelector (the sequential pick across the positions).
//
// This is the ONLY file of the DFlash2 port that needs a GPU / nvcc; the contract and the reference math live in
// ik2_dflash2.cuh (host-only).  The probe main at the bottom validates both kernels against that reference on real
// hardware, so the port can be checked on a GPU machine without the drafter checkpoint.
//
// Build on a CUDA machine:
//   nvcc -std=c++20 -O2 -I src/ik2 src/ik2/ik2_dflash2.cu -o /tmp/ik2_dflash2_device && /tmp/ik2_dflash2_device
// Or via CMake: the ik2_dflash2_device target (CUDA branch) builds this.
#include "ik2_dflash2.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace ik2::dflash2 {

// CUDA error check (mirrors the engine's CU() macro in ik2_main.cu:113).
#define IK2_CU(x)                                                            \
    do {                                                                     \
        cudaError_t e_ = (x);                                                \
        if (e_ != cudaSuccess) {                                             \
            std::fprintf(stderr, "cuda error %s at %s:%d\n",                 \
                cudaGetErrorString(e_), __FILE__, __LINE__);                 \
        }                                                                    \
    } while (0)

// The grouped dynamic causal convolution, one thread per (batch, position, channel):
//   out[b][t][h] = sum_{o<min(K,t+1)} (base[o][h] + dyn[b][t][o][g(h)]) * hidden[b][t-o][h]
// Consecutive threads cover consecutive channels, so the hidden reads are coalesced.
__global__ void dflash2_grouped_dynamic_conv_kernel(const float* __restrict__ hidden,
                                                     const float* __restrict__ base,
                                                     const float* __restrict__ dyn,
                                                     float* __restrict__ out,
                                                     int length, int hidden_size, int kernel_size,
                                                     int group_size) {
    const int groups = hidden_size / group_size;
    const long total = (long) gridDim.y * blockDim.x * hidden_size;
    for (long idx = (long) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (long) blockDim.x * gridDim.x) {
        const int h = (int) (idx % hidden_size);
        const long bt = idx / hidden_size;
        const int t = (int) (bt % length);
        const int b = (int) (bt / length);
        const int g = h / group_size;
        const float* hb = hidden + bt * hidden_size;
        const float* db = dyn + ((long) b * length + t) * kernel_size * groups;
        float acc = 0.0f;
        const int kmax = (kernel_size < t + 1) ? kernel_size : (t + 1);
        for (int o = 0; o < kmax; ++o) {
            const float v = hb[(long) (t - o) * hidden_size + h];
            const float w = base[(long) o * hidden_size + h] + db[(long) o * groups + g];
            acc += w * v;
        }
        out[idx] = acc;
    }
}

// The fused CandidateSelector: one block per batch element walks the positions; at each position it scores the
// top_k candidates (unary + the codebook dot with the current predecessor) and picks the best one, which becomes
// the predecessor of the next position.  The predecessor row is gathered from the (vocab_size, rank) codebook, so
// the walk stays sequential - that is why it is fused into one kernel.
//   unary:       (batch, length)
//   candidates:  (batch, length, top_k)
//   pred_table:  (vocab_size, rank)
//   hidden_proj: (batch, length, rank)
//   succ_table:  (vocab_size, rank)
//   path_out:    (batch, length) - the picked token per position
//   scores_out:  (batch, length, top_k) - optional (nullptr to skip)
__global__ void dflash2_fused_selector_kernel(const float* __restrict__ unary,
                                               const int32_t* __restrict__ candidates,
                                               const float* __restrict__ pred_table,
                                               const float* __restrict__ hidden_proj,
                                               const float* __restrict__ succ_table,
                                               const int32_t* __restrict__ anchors,
                                               int32_t* __restrict__ path_out,
                                               float* __restrict__ scores_out,
                                               int length, int top_k, int rank) {
    const int b = blockIdx.x;
    extern __shared__ float smem[];
    float* w = smem;                 // rank floats: pred_row[r] * hidden_row[r]
    int32_t pred = anchors[b];       // the anchor is the predecessor of position 0
    for (int t = 0; t < length; ++t) {
        const float* hid = hidden_proj + ((long) b * length + t) * rank;
        const float* prow = pred_table + (long) pred * rank;
        for (int r = threadIdx.x; r < rank; r += blockDim.x) w[r] = prow[r] * hid[r];
        __syncthreads();
        const float u = unary[(long) b * length + t];
        const int32_t* cands = candidates + ((long) b * length + t) * top_k;
        if (threadIdx.x == 0) {
            float best_score = -3.0e38f;
            int best = 0;
            for (int k = 0; k < top_k; ++k) {
                const float* srow = succ_table + (long) cands[k] * rank;
                float dot = 0.0f;
                for (int r = 0; r < rank; ++r) dot += w[r] * srow[r];
                const float s = u + dot;
                if (scores_out) scores_out[((long) b * length + t) * top_k + k] = s;
                if (s > best_score) { best_score = s; best = k; }
            }
            path_out[(long) b * length + t] = cands[best];
        }
        __syncthreads();
        // the next position's predecessor is the token just picked
        if (threadIdx.x == 0) pred = path_out[(long) b * length + t];
        __syncthreads();
    }
}

// Device entry points (the engine calls these; the probe validates them against the host reference).
bool grouped_dynamic_conv(const float* d_hidden, const float* d_base, const float* d_dyn, float* d_out,
                           int batch, int length, int hidden_size, int kernel_size, int group_size,
                           cudaStream_t stream) {
    if (hidden_size % group_size != 0) return false;
    const long total = (long) batch * length * hidden_size;
    const int threads = 256;
    const long blocks = (total + threads - 1) / threads;
    if (blocks < 1) return false;
    const int grid_x = (int) std::min<long>(blocks, 65535);
    const int grid_y = (int) ((blocks + grid_x - 1) / grid_x);
    dflash2_grouped_dynamic_conv_kernel<<<dim3(grid_x, grid_y), threads, 0, stream>>>(
        d_hidden, d_base, d_dyn, d_out, length, hidden_size, kernel_size, group_size);
    return cudaGetLastError() == cudaSuccess;
}

// The fused selector.  anchors_d holds the anchor token per batch element (the predecessor of position 0).
bool fused_selector(const float* d_unary, const int32_t* d_candidates, const float* d_pred_table,
                    const float* d_hidden_proj, const float* d_succ_table, const int32_t* d_anchors,
                    int32_t* d_path, float* d_scores, int batch, int length, int top_k, int rank,
                    cudaStream_t stream) {
    if (rank <= 0 || top_k <= 0 || length <= 0) return false;
    const int threads = 256;
    dflash2_fused_selector_kernel<<<dim3(batch), threads, rank * sizeof(float), stream>>>(
        d_unary, d_candidates, d_pred_table, d_hidden_proj, d_succ_table, d_anchors, d_path, d_scores,
        length, top_k, rank);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace ik2::dflash2

// ---------------------------------------------------------------------------
// Probe: validate the device kernels against the host reference (ik2_dflash2.cuh) on real hardware.
//   /tmp/ik2_dflash2_device [device]
// Exits 0 when the kernels match the reference within the tolerance, 1 otherwise.
// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    const int dev = (argc > 1) ? std::atoi(argv[1]) : 0;
    if (cudaSetDevice(dev) != cudaSuccess) {
        std::fprintf(stderr, "ik2_dflash2_device: no device %d\n", dev);
        return 1;
    }

    // --- shapes (small but exercising the group/kernel structure) ---
    const int batch = 2, length = 17, hidden_size = 64, kernel_size = 4, group_size = 16;
    const int groups = hidden_size / group_size;
    const int top_k = 8, rank = 32, vocab = 512;

    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> idist(0, vocab - 1);

    std::vector<float> hidden((size_t) batch * length * hidden_size);
    for (auto& v : hidden) v = dist(rng);
    std::vector<float> base((size_t) kernel_size * hidden_size);
    for (auto& v : base) v = dist(rng);
    std::vector<float> dyn((size_t) batch * length * kernel_size * groups);
    for (auto& v : dyn) v = dist(rng);
    std::vector<float> ref_out;

    ik2::dflash2::grouped_dynamic_convolve(hidden, base, dyn, ref_out, batch, length, hidden_size,
                                            kernel_size, group_size);

    float *d_hidden = nullptr, *d_base = nullptr, *d_dyn = nullptr, *d_out = nullptr;
    IK2_CU(cudaMalloc(&d_hidden, hidden.size() * sizeof(float)));
    IK2_CU(cudaMalloc(&d_base, base.size() * sizeof(float)));
    IK2_CU(cudaMalloc(&d_dyn, dyn.size() * sizeof(float)));
    IK2_CU(cudaMalloc(&d_out, ref_out.size() * sizeof(float)));
    IK2_CU(cudaMemcpy(d_hidden, hidden.data(), hidden.size() * sizeof(float), cudaMemcpyHostToDevice));
    IK2_CU(cudaMemcpy(d_base, base.data(), base.size() * sizeof(float), cudaMemcpyHostToDevice));
    IK2_CU(cudaMemcpy(d_dyn, dyn.data(), dyn.size() * sizeof(float), cudaMemcpyHostToDevice));

    if (!ik2::dflash2::grouped_dynamic_conv(d_hidden, d_base, d_dyn, d_out, batch, length, hidden_size,
                                            kernel_size, group_size, nullptr)) {
        std::fprintf(stderr, "ik2_dflash2_device: conv launch failed\n");
        return 1;
    }
    std::vector<float> dev_out(ref_out.size(), 0.0f);
    IK2_CU(cudaMemcpy(dev_out.data(), d_out, dev_out.size() * sizeof(float), cudaMemcpyDeviceToHost));

    double max_err = 0.0;
    for (size_t i = 0; i < ref_out.size(); ++i) {
        const double e = std::fabs((double) dev_out[i] - (double) ref_out[i]);
        if (e > max_err) max_err = e;
    }
    std::printf("conv: max |device - reference| = %.3e\n", max_err);
    const bool conv_ok = (max_err < 1e-4);

    // --- the fused selector ---
    std::vector<float> unary((size_t) batch * length);
    for (auto& v : unary) v = dist(rng);
    std::vector<int32_t> candidates((size_t) batch * length * top_k);
    for (auto& c : candidates) c = idist(rng);
    std::vector<float> pred_table((size_t) vocab * rank), succ_table((size_t) vocab * rank);
    for (auto& v : pred_table) v = dist(rng);
    for (auto& v : succ_table) v = dist(rng);
    std::vector<float> hidden_proj((size_t) batch * length * rank);
    for (auto& v : hidden_proj) v = dist(rng);
    std::vector<int32_t> anchors(batch);
    for (auto& a : anchors) a = idist(rng);

    std::vector<int32_t> ref_path;
    ik2::dflash2::selector_run(unary, candidates, pred_table, hidden_proj, succ_table, ref_path,
                               batch, length, top_k, rank, anchors);

    float *d_unary = nullptr, *d_hidden_proj = nullptr, *d_pred = nullptr, *d_succ = nullptr;
    int32_t *d_candidates = nullptr, *d_anchors = nullptr, *d_path = nullptr;
    float* d_scores = nullptr;
    IK2_CU(cudaMalloc(&d_unary, unary.size() * sizeof(float)));
    IK2_CU(cudaMalloc(&d_candidates, candidates.size() * sizeof(int32_t)));
    IK2_CU(cudaMalloc(&d_pred, pred_table.size() * sizeof(float)));
    IK2_CU(cudaMalloc(&d_succ, succ_table.size() * sizeof(float)));
    IK2_CU(cudaMalloc(&d_hidden_proj, hidden_proj.size() * sizeof(float)));
    IK2_CU(cudaMalloc(&d_anchors, anchors.size() * sizeof(int32_t)));
    IK2_CU(cudaMalloc(&d_path, ref_path.size() * sizeof(int32_t)));
    IK2_CU(cudaMalloc(&d_scores, (size_t) batch * length * top_k * sizeof(float)));
    IK2_CU(cudaMemcpy(d_unary, unary.data(), unary.size() * sizeof(float), cudaMemcpyHostToDevice));
    IK2_CU(cudaMemcpy(d_candidates, candidates.data(), candidates.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    IK2_CU(cudaMemcpy(d_pred, pred_table.data(), pred_table.size() * sizeof(float), cudaMemcpyHostToDevice));
    IK2_CU(cudaMemcpy(d_succ, succ_table.data(), succ_table.size() * sizeof(float), cudaMemcpyHostToDevice));
    IK2_CU(cudaMemcpy(d_hidden_proj, hidden_proj.data(), hidden_proj.size() * sizeof(float), cudaMemcpyHostToDevice));
    IK2_CU(cudaMemcpy(d_anchors, anchors.data(), anchors.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    if (!ik2::dflash2::fused_selector(d_unary, d_candidates, d_pred, d_hidden_proj, d_succ, d_anchors,
                                      d_path, d_scores, batch, length, top_k, rank, nullptr)) {
        std::fprintf(stderr, "ik2_dflash2_device: selector launch failed\n");
        return 1;
    }
    std::vector<int32_t> dev_path(ref_path.size(), -1);
    IK2_CU(cudaMemcpy(dev_path.data(), d_path, dev_path.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    size_t mismatches = 0;
    for (size_t i = 0; i < ref_path.size(); ++i) if (ref_path[i] != dev_path[i]) ++mismatches;
    std::printf("selector: %zu / %zu positions differ from the reference\n", mismatches, ref_path.size());
    const bool sel_ok = (mismatches == 0);

    const bool ok = conv_ok && sel_ok;
    std::printf("%s\n", ok ? "ik2_dflash2_device: device kernels match the host reference"
                            : "ik2_dflash2_device: MISMATCH");
    return ok ? 0 : 1;
}
