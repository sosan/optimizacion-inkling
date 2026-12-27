// src/ik2/ik2_df2.cu - the DFlash2 drafter's host side (see ik2_df2.hpp).
//
// The launch order is the upstream engine's (engine/src/core/dflash2.cpp): the context update (the taps
// -> fc -> hidden_norm -> the layers' K/V rings) and then the block (the anchor + the seven mask rows
// through the draft model, the head, the top-16 and the selector).  What this file drops from the
// upstream is everything the engine needs and the drafter does not: the CUDA graphs, the ring log, the
// lineage (the deferred rows), the tree mode and the profiler.
#include "ik2_df2.hpp"

#include "ik2_head_proj.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/stage.hpp"
#include "ik2_kernels.cuh"

namespace ik2::df2 {
namespace {

namespace k = ik2::k;
using namespace strata::kernels;

constexpr int kDrafts = 7;        // the proposals a round makes (kRows - 1)

void cu(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        // el error puede venir de un lanzamiento anterior: la ultima etapa registrada dice de donde
        std::fprintf(stderr, "dflash2: %s: %s (la ultima etapa: %s)\n", what, cudaGetErrorString(e),
                     strata::kernels::last_stage());
        std::exit(1);
    }
}

}  // namespace

Drafter::~Drafter() {
    if (blob_) cudaFree(blob_);
    // el espejo del meta esta en memoria fijada (cudaHostAlloc): se suelta con cudaFreeHost
    if (meta_host_) cudaFreeHost(meta_host_);
    for (void* p : {static_cast<void*>(meta_), static_cast<void*>(xqp_),
                    static_cast<void*>(xdp_), static_cast<void*>(xqc_), static_cast<void*>(xdc_),
                    static_cast<void*>(rt_ctx_), static_cast<void*>(rope_inv_), static_cast<void*>(fcy_),
                    static_cast<void*>(kc_), static_cast<void*>(vc_), static_cast<void*>(h_),
                    static_cast<void*>(xn_), static_cast<void*>(dyn_), static_cast<void*>(q_),
                    static_cast<void*>(qn_), static_cast<void*>(k_), static_cast<void*>(v_),
                    static_cast<void*>(kblk_), static_cast<void*>(o_), static_cast<void*>(gate_),
                    static_cast<void*>(up_), static_cast<void*>(mlp_), static_cast<void*>(part_),
                    static_cast<void*>(fn_), static_cast<void*>(topval_), static_cast<void*>(toptok_),
                    static_cast<void*>(hsel_), static_cast<void*>(topscratch_), static_cast<void*>(head16_),
                    static_cast<void*>(logits_), static_cast<void*>(tag_),
                    static_cast<void*>(pos_)})
        if (p) cudaFree(p);
    for (float* p : kring_) if (p) cudaFree(p);
    for (float* p : vring_) if (p) cudaFree(p);
}

const uint8_t* Drafter::weight(const std::string& name, int* rows, int* cols, bool* q4) const {
    const Tensor* t = pack_.find(name);
    if (!t) return nullptr;
    *rows = t->rows;
    *cols = t->cols;
    *q4 = t->dtype == "q4_0";
    return blob_ + t->off;
}

const float* Drafter::f32(const std::string& name) const {
    const Tensor* t = pack_.find(name);
    if (!t) return nullptr;
    return reinterpret_cast<const float*>(blob_ + t->off);
}

void Drafter::gemm(std::initializer_list<const char*> names, std::initializer_list<float*> outs, int ncols,
                   const uint8_t* xq, const float* xd, void* stream) {
    Df2Mat mats[3];
    int n = 0, n_in = 0;
    auto o = outs.begin();
    for (const char* name : names) {
        int rows = 0, cols = 0;
        bool q4 = false;
        const uint8_t* w = weight(name, &rows, &cols, &q4);
        if (!w) {
            std::fprintf(stderr, "dflash2: the pack has no %s\n", name);
            std::exit(1);
        }
        mats[n] = Df2Mat{w, *o++, rows, q4};
        if (n == 0) n_in = cols;
        ++n;
    }
    df2_gemm(mats, n, xq, xd, n_in, ncols, stream, false);
}

bool Drafter::load(const std::string& pack_path, std::string& err) {
    if (!ik2::df2::read_pack(pack_path, pack_, err)) return false;

    // the blob: the pack's data plane, with the quantized matrices tiled for the drafter's GEMM
    const uint64_t total = pack_.data_bytes();
    cu(cudaMalloc((void**) &blob_, total), "the pack's blob");
    vram_ += total;

    uint64_t max_bytes = 0;
    for (const Tensor& t : pack_.tensors) max_bytes = max_bytes > t.bytes ? max_bytes : t.bytes;
    std::vector<uint8_t> stage((size_t) max_bytes);
    uint8_t* tmp = nullptr;
    cu(cudaMalloc((void**) &tmp, (size_t) max_bytes), "the upload scratch");

    std::FILE* f = std::fopen(pack_path.c_str(), "rb");
    if (!f) {
        err = "dflash2: cannot reopen " + pack_path;
        return false;
    }
    uint32_t hdr[3];
    if (std::fread(hdr, 4, 3, f) != 3) {
        std::fclose(f);
        err = "dflash2: cannot read the pack's header";
        return false;
    }
    const long data_off = 12 + (long) hdr[2];
    for (const Tensor& t : pack_.tensors) {
        std::fseek(f, data_off + (long) t.off, SEEK_SET);
        if (std::fread(stage.data(), 1, (size_t) t.bytes, f) != t.bytes) {
            std::fclose(f);
            err = "dflash2: the pack is shorter than its index";
            return false;
        }
        if (t.dtype == "q8_0") {   // GGUF blocks -> the tiled int8 plane, then the scale plane
            cu(cudaMemcpy(tmp, stage.data(), (size_t) t.bytes, cudaMemcpyHostToDevice), "the upload");
            df2_q8_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols, t.cols,
                        (int64_t) t.rows * t.cols / 32, nullptr);
            cu(cudaDeviceSynchronize(), "the q8_0 tiling");
        } else if (t.dtype == "q4_0" && t.name.find("_codebook") == std::string::npos) {
            cu(cudaMemcpy(tmp, stage.data(), (size_t) t.bytes, cudaMemcpyHostToDevice), "the upload");
            df2_q4_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols / 2, t.cols,
                        (int64_t) t.rows * t.cols / 32, nullptr);
            cu(cudaDeviceSynchronize(), "the q4_0 tiling");
        } else {   // f32, bf16 and the Q4_0 codebooks: copied as they are
            cu(cudaMemcpy(blob_ + t.off, stage.data(), (size_t) t.bytes, cudaMemcpyHostToDevice), "the upload");
        }
    }
    std::fclose(f);
    cudaFree(tmp);
    return alloc(err);
}

bool Drafter::alloc(std::string& err) {
    const Geometry& g = pack_.geo;
    const size_t B = kRows;
    const size_t context_width = g.taps.size() * (size_t) g.hidden;
    const size_t block_width = (size_t) std::max({g.hidden, g.heads * g.head_dim, g.inter});
    auto dev = [&](void** p, size_t n) {
        if (cudaMalloc(p, n) != cudaSuccess) return false;
        vram_ += n;
        return true;
    };
    bool ok = dev((void**) &meta_, 32 * 4) && dev((void**) &xqp_, B * block_width + 4096) &&
              dev((void**) &xdp_, B * block_width / 32 + 64) && dev((void**) &xqc_, B * context_width + 4096) &&
              dev((void**) &xdc_, B * context_width / 32 + 64) && dev((void**) &rt_ctx_, 2 * B * 128 * 4) &&
              dev((void**) &rope_inv_, 64 * 8) && dev((void**) &fcy_, B * g.hidden * 4) &&
              dev((void**) &kc_, B * g.kv_heads * g.head_dim * 4) &&
              dev((void**) &vc_, B * g.kv_heads * g.head_dim * 4) && dev((void**) &h_, B * g.hidden * 4) &&
              dev((void**) &xn_, B * g.hidden * 4) && dev((void**) &dyn_, B * (size_t) g.conv_stride() * 4) &&
              dev((void**) &q_, B * g.heads * g.head_dim * 4) &&
              dev((void**) &qn_, B * g.heads * g.head_dim * 4) &&
              dev((void**) &k_, B * g.kv_heads * g.head_dim * 4) &&
              dev((void**) &v_, B * g.kv_heads * g.head_dim * 4) &&
              dev((void**) &kblk_, B * g.kv_heads * g.head_dim * 4) && dev((void**) &o_, B * g.hidden * 4) &&
              dev((void**) &gate_, B * g.inter * 4) && dev((void**) &up_, B * g.inter * 4) &&
              dev((void**) &mlp_, B * g.hidden * 4) &&
              dev((void**) &part_, (size_t) kDf2MaxChunks * (g.heads / 4) * 32 * 130 * 4) &&
              dev((void**) &fn_, B * g.hidden * 4) && dev((void**) &topval_, kDrafts * 16 * 4) &&
              dev((void**) &toptok_, kDrafts * 16 * 4) && dev((void**) &hsel_, kDrafts * (size_t) g.rank * 4) &&
              dev((void**) &topscratch_, (size_t) kDrafts * kDf2TopBlocks * kDf2TopK * 2 * 4) &&
              dev((void**) &head16_, (size_t) kDrafts * g.hidden * 2) &&
              dev((void**) &pos_, (size_t) kRows * 4);
    if (!ok) {
        err = "dflash2: the drafter's buffers do not fit in VRAM";
        return false;
    }
    // the rings: one K and one V per layer
    const size_t ring_bytes = (size_t) kRing * (size_t) g.kv_heads * (size_t) g.head_dim * sizeof(float);
    for (int l = 0; l < g.layers; ++l) {
        float* kr = nullptr;
        float* vr = nullptr;
        if (cudaMalloc((void**) &kr, ring_bytes) != cudaSuccess || cudaMalloc((void**) &vr, ring_bytes) != cudaSuccess) {
            err = "dflash2: the K/V rings do not fit in VRAM";
            return false;
        }
        kring_.push_back(kr);
        vring_.push_back(vr);
        vram_ += 2 * ring_bytes;
    }
    if (!dev((void**) &tag_, (size_t) kRing * 8)) {
        err = "dflash2: the ring tags do not fit in VRAM";
        return false;
    }
    cu(cudaMemset(tag_, 0xff, (size_t) kRing * 8), "the ring tags");   // -1: no slot holds a row yet
    cu(cudaMemset(rt_ctx_, 0, 2 * B * 128 * 4), "the rope table");
    df2_rope_inv(g.rope_theta, rope_inv_, nullptr);
    cu(cudaMemset(xqp_, 0, B * block_width + 4096), "the activation plane");
    cu(cudaMemset(xdp_, 0, (B * block_width / 32 + 64) * 4), "the activation scales");
    // the host mirror of the meta buffer
    if (cudaHostAlloc((void**) &meta_host_, 32 * 4, cudaHostAllocPortable) != cudaSuccess) {
        err = "dflash2: the meta buffer does not fit in pinned memory";
        return false;
    }
    std::memset(meta_host_, 0, 32 * 4);
    return true;
}

bool Drafter::bind(EmbedFn embed, const head::Head& h, void* blas, std::string& err) {
    if (h.rows <= 0 || h.width <= 0) {
        err = "dflash2: the head has no shape";
        return false;
    }
    if (h.width != pack_.geo.hidden) {
        err = "dflash2: the head's width (" + std::to_string(h.width) + ") is not the draft model's (" +
              std::to_string(pack_.geo.hidden) + ")";
        return false;
    }
    if (!h.valid()) {
        err = "dflash2: the head is neither whole nor quantized with a strip";
        return false;
    }
    if (logits_ == nullptr) {
        if (cudaMalloc((void**) &logits_, (size_t) kDrafts * (size_t) h.rows * 4) != cudaSuccess) {
            err = "dflash2: the head's logits do not fit in VRAM";
            return false;
        }
        vram_ += (size_t) kDrafts * (size_t) h.rows * 4;
    }
    embed_ = embed;
    head_ = h;
    // La franja del drafter es SUYA: la del modelo la usa la proyección del target, y las dos se
    // pisan en el mismo hilo si compartieran el buffer.
    if (h.chunked()) {
        if (head_strip_ == nullptr) {
            const int64_t rows = head::strip_rows_for(h.width);
            if (cudaMalloc((void**) &head_strip_, (size_t) rows * (size_t) h.width * 2) != cudaSuccess) {
                err = "dflash2: the head's strip does not fit in VRAM";
                return false;
            }
            vram_ += (size_t) rows * (size_t) h.width * 2;
        }
        // la franja es SIEMPRE la del drafter, aunque el modelo le pase la suya
        head_.strip = head_strip_;
        head_.strip_rows = head::strip_rows_for(h.width);
    }
    blas_ = blas;
    bound_ = true;
    return true;
}

void Drafter::reset() {
    ++epoch_;
    if (tag_) cudaMemset(tag_, 0xff, (size_t) kRing * 8);
}

bool Drafter::context(const float* taps, int64_t n, int64_t pos0, void* stream, std::string& err) {
    if (!bound_) {
        err = "dflash2: not bound";
        return false;
    }
    if (n < 1) return true;
    const Geometry& g = pack_.geo;
    const int tap_n = (int) g.taps.size() * g.hidden;
    // the window's reach: only the last kRing positions are in the rings
    const int64_t first = std::max<int64_t>(0, n - kRing);
    if (n <= first) return true;

    meta_host_[18] = epoch_;
    cu(cudaMemcpyAsync(meta_, meta_host_, 32 * 4, cudaMemcpyHostToDevice, (cudaStream_t) stream), "the meta buffer");

    // las filas van en tandas de kRows: los buffers (la activacion, la K/V) son de una tanda
    for (int64_t r0 = first; r0 < n; r0 += kRows) {
        const int m = (int) std::min<int64_t>(kRows, n - r0);
        // the positions of the rows we write (the buffer is the drafter's: a free while the stream still
        // reads it would be a use-after-free)
        int32_t* pos = pos_;
        std::vector<int32_t> h_pos((size_t) m);
        for (int i = 0; i < m; ++i) h_pos[(size_t) i] = (int32_t) (pos0 + r0 + i);
        cu(cudaMemcpyAsync(pos, h_pos.data(), (size_t) m * 4, cudaMemcpyHostToDevice, (cudaStream_t) stream),
           "the context positions");

        df2_quant_rows(taps + (size_t) r0 * (size_t) tap_n, tap_n, m, xqc_, xdc_, stream);
        gemm({"fc.weight"}, {fcy_}, m, xqc_, xdc_, stream);
        df2_rms_quant(fcy_, f32("hidden_norm.weight"), nullptr, m, g.hidden, g.eps, xqc_, xdc_, stream);

        // the rope table of those rows
        df2_rope_table_inv(pos, m, rope_inv_, rt_ctx_, stream);

        for (int l = 0; l < g.layers; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            gemm({(p + "self_attn.k_proj.weight").c_str(), (p + "self_attn.v_proj.weight").c_str()}, {kc_, vc_}, m,
                 xqc_, xdc_, stream);
            df2_kv_ring(kc_, vc_, f32(p + "self_attn.k_norm.weight"), pos, rt_ctx_, kring_[(size_t) l],
                        vring_[(size_t) l], kRing, m, g.kv_heads, g.eps, stream, tag_, meta_ + 18);
        }
    }
    return true;
}

bool Drafter::draft(const float* taps, int n_new, int64_t pos0, int32_t anchor, int32_t* drafts, float* probs,
                    void* stream, std::string& err) {
    if (!bound_) {
        err = "dflash2: not bound";
        return false;
    }
    if (n_new < 1 || n_new > kRows) {
        err = "dflash2: the round's rows are out of range";
        return false;
    }
    const Geometry& g = pack_.geo;
    const int tap_n = (int) g.taps.size() * g.hidden;
    const int64_t s = pos0 + n_new;

    // ---- the meta: the context's rows, the block's rows, the anchor, the epoch and the tokens
    for (int i = 0; i < 8; ++i) meta_host_[i] = (int32_t) (pos0 + std::min(i, n_new - 1));
    for (int i = 0; i < 8; ++i) meta_host_[8 + i] = (int32_t) (s + i);
    meta_host_[16] = anchor;
    meta_host_[17] = (int32_t) s;
    meta_host_[18] = epoch_;
    meta_host_[24] = anchor;
    for (int i = 1; i < 8; ++i) meta_host_[24 + i] = (int32_t) g.mask_token;
    cu(cudaMemcpyAsync(meta_, meta_host_, 32 * 4, cudaMemcpyHostToDevice, (cudaStream_t) stream), "the meta buffer");

    // ---- the context update: the taps of the last n_new rows go into the rings
    df2_rope_table_inv(meta_, 16, rope_inv_, rt_ctx_, stream);
    df2_quant_rows(taps, tap_n, n_new, xqc_, xdc_, stream);
    gemm({"fc.weight"}, {fcy_}, n_new, xqc_, xdc_, stream);
    df2_rms_quant(fcy_, f32("hidden_norm.weight"), nullptr, n_new, g.hidden, g.eps, xqc_, xdc_, stream);
    for (int l = 0; l < g.layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        gemm({(p + "self_attn.k_proj.weight").c_str(), (p + "self_attn.v_proj.weight").c_str()}, {kc_, vc_}, n_new,
             xqc_, xdc_, stream);
        df2_kv_ring(kc_, vc_, f32(p + "self_attn.k_norm.weight"), meta_, rt_ctx_, kring_[(size_t) l],
                    vring_[(size_t) l], kRing, n_new, g.kv_heads, g.eps, stream, tag_, meta_ + 18);
    }

    // ---- the block: the anchor row and the seven mask rows through the draft model
    embed_(meta_ + 24, kRows, h_, stream);
    df2_rms_quant(h_, f32("layers.0.input_layernorm.weight"), xn_, kRows, g.hidden, g.eps, xqp_, xdp_, stream);
    for (int l = 0; l < g.layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        const float* base_a = f32(p + "attention_conv.base_kernel");
        const float* base_m = f32(p + "mlp_conv.base_kernel");
        // the attention's conv: the kernel's projection, then the grouped dynamic causal conv
        gemm({(p + "attention_conv.kernel_projection.weight").c_str()}, {dyn_}, kRows, xqp_, xdp_, stream);
        df2_conv_quant(xn_, dyn_, g.conv_stride(), base_a, kRows, g.hidden, g.conv_group, xqp_, xdp_, stream);
        // the attention
        gemm({(p + "self_attn.q_proj.weight").c_str(), (p + "self_attn.k_proj.weight").c_str(),
              (p + "self_attn.v_proj.weight").c_str()},
             {q_, k_, v_}, kRows, xqp_, xdp_, stream);
        df2_norm_rope_qk(q_, k_, f32(p + "self_attn.q_norm.weight"), f32(p + "self_attn.k_norm.weight"),
                         rt_ctx_ + kRows * 128, qn_, kblk_, kRows, g.heads, g.kv_heads, g.eps, stream);
        df2_attention(qn_, kring_[(size_t) l], vring_[(size_t) l], kblk_, v_, meta_ + 17, kRing, g.window, g.heads,
                      g.kv_heads, part_, xqp_, xdp_, stream, tag_, meta_ + 18, false);
        gemm({(p + "self_attn.o_proj.weight").c_str()}, {o_}, kRows, xqp_, xdp_, stream);
        df2_conv_rms_quant(o_, dyn_ + g.conv_stride() / 2, g.conv_stride(), base_a + 2 * g.hidden, h_,
                           f32(p + "post_attention_layernorm.weight"), xn_, kRows, g.hidden, g.conv_group, g.eps,
                           xqp_, xdp_, stream);
        // the MLP's conv
        gemm({(p + "mlp_conv.kernel_projection.weight").c_str()}, {dyn_}, kRows, xqp_, xdp_, stream);
        df2_conv_quant(xn_, dyn_, g.conv_stride(), base_m, kRows, g.hidden, g.conv_group, xqp_, xdp_, stream);
        gemm({(p + "mlp.gate_proj.weight").c_str(), (p + "mlp.up_proj.weight").c_str()}, {gate_, up_}, kRows, xqp_,
             xdp_, stream);
        df2_swiglu_quant(gate_, up_, kRows, g.inter, xqp_, xdp_, stream);
        gemm({(p + "mlp.down_proj.weight").c_str()}, {mlp_}, kRows, xqp_, xdp_, stream);
        const std::string next_gamma = (l + 1 < g.layers)
                                           ? (std::string("layers.") + std::to_string(l + 1) + ".input_layernorm.weight")
                                           : std::string("norm.weight");
        df2_conv_rms_quant(mlp_, dyn_ + g.conv_stride() / 2, g.conv_stride(), base_m + 2 * g.hidden, h_,
                           f32(next_gamma), (l + 1 < g.layers) ? xn_ : fn_, kRows, g.hidden, g.conv_group, g.eps, xqp_,
                           xdp_, stream);
    }

    // ---- the head: the seven drafts' hidden states through the target's output matrix
    strata::kernels::f32_to_f16_bulk(fn_ + g.hidden, head16_, kDrafts * g.hidden, stream);
    head::project(head_, static_cast<cublasHandle_t>(blas_), head16_, kDrafts, logits_, (int64_t) head_.rows,
                  stream);

    // ---- the top-16 per row, then the selector's walk
    df2_topk(logits_, (int) head_.rows, nullptr, kDrafts, topscratch_, topval_, toptok_, stream);
    df2_quant_rows(fn_ + g.hidden, g.hidden, kDrafts, xqp_, xdp_, stream);
    gemm({"candidate_selector.hidden_projection.weight"}, {hsel_}, kDrafts, xqp_, xdp_, stream);
    const Tensor* pred = pack_.find("candidate_selector.predecessor_codebook");
    const Tensor* succ = pack_.find("candidate_selector.successor_codebook");
    if (!pred || !succ) {
        err = "dflash2: the pack has no selector codebooks";
        return false;
    }
    df2_select(hsel_, topval_, toptok_, reinterpret_cast<const uint16_t*>(blob_ + pred->off),
               reinterpret_cast<const uint16_t*>(blob_ + succ->off), g.rank, kDrafts, meta_ + 16, drafts, probs,
               stream, pred->dtype == "q4_0", reinterpret_cast<float*>(topscratch_));
    return true;
}

}  // namespace ik2::df2