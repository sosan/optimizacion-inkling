// src/ik2/ik2_qwen4_state.cuh - the state a qwen4exp sequence carries ACROSS TOKENS, and its lifetime.
//
// TWO KINDS OF STATE, AND THE DIFFERENCE IS THE POINT:
//
//   * the GDN layers carry a RECURRENT state - a matrix per value head - and the causal conv's own history.
//     Both are updated in place by every token and both outlive the call.  This file owns them.
//   * the QSA layers carry a KV cache and an indexer tail.  They belong to the attention layer, not here.
//
// THE LIFETIME IS THE TRAP.  The recurrent state is not a scratch buffer: it is the layer's memory of the
// sequence so far.  A fresh sequence starts from ZERO (the reference's own `zeros()`), and every later token
// continues from the previous one.  Resetting it per token gives a model that answers plausibly and is wrong;
// reusing it across two conversations leaks the first into the second.  `reset()` is therefore explicit, and
// the pool never resets itself.
//
// THE ARENA IS ONE BLOCK.  The per-layer regions are 16-byte aligned and laid out contiguously, so the whole
// pool can be moved, saved and restored as one - which is what a conversation snapshot needs.
//
// The LAYOUT of each region is the GDN layer's own (src/ik2/ik2_qwen4_gdn.cuh):
//     the recurrent state (S, h_v, S), j fastest: state[(i * h_v + h) * S + j]
//     the conv state (channels, d_conv - 1), CHANNEL-MAJOR: conv_state[c * (d_conv - 1) + i]
// The two are adjacent, so one pointer arithmetic reaches both.
//
// EVERYTHING HERE IS HOST-SAFE EXCEPT THE THREE DEVICE CALLS at the bottom, and the layout arithmetic - the
// part that is easy to get wrong - is inline and testable without a GPU.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "ik2_qwen4_gdn.cuh"
#include "ik2_qwen4_geom.cuh"

namespace ik2::qwen4 {

/// The recurrent state of ONE GDN layer, and where it sits in the pool.
struct GdnLayerState {
    float* state = nullptr;       ///< (S, h_v, S) f32 - the recurrence's memory
    float* conv_state = nullptr;  ///< (channels, d_conv - 1) f32 - the conv's history
};

/// The number of floats ONE GDN layer's state holds: the recurrence's matrix plus the conv's history.
inline int64_t gdn_state_floats(const Geometry& g) {
    return g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +   // (S, h_v, S)
           g.ssm_conv_channels * (g.ssm_d_conv - 1);               // (channels, d_conv - 1)
}

/// Where a GDN layer's two regions sit inside the arena, in floats.
struct StateOffsets {
    int64_t state = 0;  ///< the recurrent matrix
    int64_t conv = 0;   ///< the conv's history
};

/// The offsets of the GDN layer with this ordinal (0-based, in layer order).  The ordinal is NOT the trunk
/// layer index: the QSA layers take ordinals out of the sequence.
inline StateOffsets gdn_state_offsets(const Geometry& g, int64_t ordinal) {
    const int64_t per = gdn_state_floats(g);
    // 16-byte aligned per region, so a float4 load of the state is aligned.
    const int64_t stride = (per + 3) & ~(int64_t) 3;
    StateOffsets o;
    o.state = ordinal * stride;
    o.conv = o.state + g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    return o;
}

/// The GDN layers' total, in bytes, for a model of this geometry.
inline uint64_t gdn_state_bytes(const Geometry& g) {
    const int64_t per = gdn_state_floats(g);
    const int64_t stride = (per + 3) & ~(int64_t) 3;
    return (uint64_t) stride * (uint64_t) g.n_gdn_layers() * 4u;
}

/// The state of every GDN layer of a sequence, in one arena.
struct GdnStatePool {
    float* base = nullptr;               ///< the arena (device)
    std::vector<GdnLayerState> layers;   ///< one per GDN layer, in layer order
    int64_t n_gdn_layers = 0;
    uint64_t bytes = 0;                  ///< the arena's size
};

/// The GDN ordinal of a trunk layer: how many GDN layers come before it.  A QSA layer has no ordinal.
inline int64_t gdn_ordinal(const Geometry& g, int64_t layer) {
    int64_t n = 0;
    for (int64_t l = 0; l < layer && l < g.n_layers; ++l)
        if (!g.is_qsa(l)) ++n;
    return n;
}

/// The state of the trunk layer `layer`, or null when that layer is not a GDN layer.
const GdnLayerState* gdn_state_of(const GdnStatePool& pool, const Geometry& g, int64_t layer);

/// Allocates the pool on the device and lays it out.  `err` names what went wrong.
bool gdn_state_alloc(GdnStatePool& pool, const Geometry& g, std::string& err);

/// Frees the arena.  Safe on an empty pool.
void gdn_state_free(GdnStatePool& pool);

/// Zeroes every layer's state: a FRESH SEQUENCE.  The recurrent state starts from the reference's zeros() and
/// so does the conv's history.  This is not called per token, ever.
void gdn_state_reset(const GdnStatePool& pool, const Geometry& g, void* stream);

}  // namespace ik2::qwen4
