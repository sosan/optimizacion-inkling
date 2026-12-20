// ik2_df2.hpp - the DFlash2 drafter: the pack's weights on the device and the round that drafts.
//
// DFlash2 (the z-lab/dflash block-diffusion drafter, in the pack form the README ships:
// `dflash2-q4_0-sel4.pack`) drafts a block of positions from the TARGET's hidden states:
//
//   * the target's taps (the gated residual at a few layers) are projected by `fc.weight` into ONE
//     vector per position, and that vector is what every layer's K/V ring is built from;
//   * the block is the anchor row plus seven mask rows; they run through the draft model (a grouped
//     dynamic causal conv, a windowed GQA attention over the rings, a SwiGLU MLP) and the head;
//   * the head's top-16 candidates per row are then walked left to right by the candidate selector
//     (the predecessor/successor codebooks), which picks one token per row.
//
// The device kernels are the upstream ones (src/ik2/ik2_df2_kernels.cu, include/strata/kernels/dflash2.hpp);
// this class is the host side: the pack's upload, the buffers, and the launch order.
//
// The ring's discipline: a slot holds (epoch << 32 | position); the attention ignores a slot whose stamp
// is not the position it expects, so a rejected row cannot leak into a later round.  `reset()` bumps the
// epoch, which invalidates every slot at once.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "ik2_df2_pack.hpp"
#include "ik2_head_proj.hpp"

namespace ik2::df2 {

/// The target's embedding rows for the given token ids: writes `rows` rows of the draft model's width.
using EmbedFn = void (*)(const int32_t* toks, int rows, float* out, void* stream);

/// The drafter: the pack's weights and the round that turns the target's taps into proposals.
class Drafter {
public:
    Drafter() = default;
    ~Drafter();
    Drafter(const Drafter&) = delete;
    Drafter& operator=(const Drafter&) = delete;

    /// Reads the pack and puts its weights on the device (the quantized matrices are tiled for the
    /// drafter's GEMM).  `err` says why on failure.
    bool load(const std::string& pack_path, std::string& err);

    /// Binds the target's embedding and head.  `h` is the target's output matrix in whichever form it is
    /// in (whole in FP16, or quantized with its strip): the drafter projects the same head the target
    /// does, so it inherits the head's form and its VRAM cost.
    bool bind(EmbedFn embed, const head::Head& h, void* blas, std::string& err);

    /// The context update: the taps of the `n` committed positions go into the K/V rings.  Only the
    /// last `kRing` positions are written (the window's reach).
    bool context(const float* taps, int64_t n, int64_t pos0, void* stream, std::string& err);

    /// One round: the taps of the last `n_new` positions (the ones the target just committed) and the
    /// anchor token.  Writes `drafts` (the proposed tokens) and `probs` (their probability); both are
    /// device pointers, and the caller synchronizes the stream.
    bool draft(const float* taps, int n_new, int64_t pos0, int32_t anchor, int32_t* drafts, float* probs,
               void* stream, std::string& err);

    /// Invalidates the rings (a new request): the next round starts from an empty window.
    void reset();

    const Geometry& geometry() const { return pack_.geo; }
    /// The device memory the drafter holds (the weights and the buffers).
    size_t vram() const { return vram_; }
    /// The number of proposals a round makes (the block's rows minus the anchor).
    int proposals() const { return pack_.geo.block - 1; }

private:
    bool alloc(std::string& err);
    /// The weight matrix `name` (a pointer into the blob) and its output rows.
    const uint8_t* weight(const std::string& name, int* rows, int* cols, bool* q4) const;
    const float* f32(const std::string& name) const;
    void gemm(std::initializer_list<const char*> names, std::initializer_list<float*> outs, int ncols,
              const uint8_t* xq, const float* xd, void* stream);

    Pack pack_;
    uint8_t* blob_ = nullptr;
    size_t vram_ = 0;

    // the buffers (see the upstream's Dflash2Drafter::alloc)
    int32_t* meta_ = nullptr;          // the 32 ints the kernels read (positions, anchor, epoch, tokens)
    int32_t* meta_host_ = nullptr;     // the host mirror (pinned)
    uint8_t* xqp_ = nullptr;           // the GEMM's activation plane (int8) and its scales
    float* xdp_ = nullptr;
    uint8_t* xqc_ = nullptr;           // the context's activation plane (the taps)
    float* xdc_ = nullptr;
    float* rt_ctx_ = nullptr;          // the rope table: the context's rows then the block's
    double* rope_inv_ = nullptr;
    float* fcy_ = nullptr;             // the taps' projection
    float* kc_ = nullptr, *vc_ = nullptr;   // the context's K and V
    float* h_ = nullptr, *xn_ = nullptr;    // the block's hidden and its norm
    float* dyn_ = nullptr;             // the conv's projected kernel
    float* q_ = nullptr, *qn_ = nullptr;    // the block's Q (raw and normed+roped)
    float* k_ = nullptr, *v_ = nullptr;
    float* kblk_ = nullptr;            // the block's own keys
    float* o_ = nullptr;               // the attention's output
    float* gate_ = nullptr, *up_ = nullptr, *mlp_ = nullptr;
    float* part_ = nullptr;            // the attention's partials
    float* fn_ = nullptr;              // the final norm
    float* topval_ = nullptr;          // the top-16's values (the selector's unary term)
    int32_t* toptok_ = nullptr;        // the top-16's token ids
    float* hsel_ = nullptr;            // the selector's hidden projection
    uint32_t* topscratch_ = nullptr;   // the top-k's scratch
    uint16_t* head16_ = nullptr;       // the block's hidden in FP16 (the head's input)
    float* logits_ = nullptr;          // the head's logits
    int32_t* pos_ = nullptr;           // the context rows' positions
    std::vector<float*> kring_, vring_;    // the layers' K and V rings
    int64_t* tag_ = nullptr;           // the ring slots' stamps (epoch << 32 | position)
    int32_t epoch_ = 0;

    EmbedFn embed_ = nullptr;
    head::Head head_;            ///< the target's head, in the form it is in
    uint16_t* head_strip_ = nullptr;  ///< the drafter's own strip of the head's rows
    void* blas_ = nullptr;
    bool bound_ = false;
};

}  // namespace ik2::df2
