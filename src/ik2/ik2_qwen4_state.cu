// src/ik2/ik2_qwen4_state.cu - the qwen4exp GDN state pool: one arena, carved per layer, zeroed for a fresh
// sequence.
#include "ik2_qwen4_state.cuh"

#include <cuda_runtime.h>

#include <cstdio>

namespace ik2::qwen4 {

namespace {
/// The device allocation, with the error named.
bool dev_alloc(float** p, size_t bytes, std::string& err) {
    if (bytes == 0) {
        *p = nullptr;
        return true;
    }
    cudaError_t e = cudaMalloc((void**) p, bytes);
    if (e != cudaSuccess) {
        err = std::string("cudaMalloc(") + std::to_string(bytes) + "): " + cudaGetErrorString(e);
        return false;
    }
    return true;
}
}  // namespace

const GdnLayerState* gdn_state_of(const GdnStatePool& pool, const Geometry& g, int64_t layer) {
    if (layer < 0 || layer >= g.n_layers) return nullptr;
    if (g.is_qsa(layer)) return nullptr;   // a full-attention layer has no recurrent state
    const int64_t ord = gdn_ordinal(g, layer);
    if (ord < 0 || ord >= (int64_t) pool.layers.size()) return nullptr;
    return &pool.layers[(size_t) ord];
}

bool gdn_state_alloc(GdnStatePool& pool, const Geometry& g, std::string& err) {
    pool.n_gdn_layers = g.n_gdn_layers();
    pool.bytes = gdn_state_bytes(g);
    pool.layers.clear();
    pool.base = nullptr;
    if (pool.bytes == 0) return true;
    if (!dev_alloc(&pool.base, pool.bytes, err)) {
        pool.bytes = 0;
        return false;
    }
    const StateOffsets o0 = gdn_state_offsets(g, 0);
    pool.layers.resize((size_t) pool.n_gdn_layers);
    for (int64_t i = 0; i < pool.n_gdn_layers; ++i) {
        const StateOffsets o = gdn_state_offsets(g, i);
        pool.layers[(size_t) i].state = pool.base + o.state;
        pool.layers[(size_t) i].conv_state = pool.base + o.conv;
    }
    // the first layer's offsets must land where the layout says, or the arithmetic above is wrong.
    if (pool.base + o0.state != pool.layers[0].state || pool.base + o0.conv != pool.layers[0].conv_state) {
        err = "the state pool's layout does not match its offsets";
        gdn_state_free(pool);
        return false;
    }
    return true;
}

void gdn_state_free(GdnStatePool& pool) {
    if (pool.base) cudaFree(pool.base);
    pool.base = nullptr;
    pool.layers.clear();
    pool.bytes = 0;
    pool.n_gdn_layers = 0;
}

void gdn_state_reset(const GdnStatePool& pool, const Geometry& g, void* stream) {
    if (!pool.base) return;
    const size_t per = (size_t) gdn_state_floats(g) * 4u;
    const size_t stride = (size_t) (((gdn_state_floats(g) + 3) & ~(int64_t) 3) * 4u);
    for (int64_t i = 0; i < pool.n_gdn_layers; ++i)
        cudaMemsetAsync(pool.base + i * (stride / 4u), 0, per, (cudaStream_t) stream);
}

}  // namespace ik2::qwen4
