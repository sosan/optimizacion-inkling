// src/ik2/ik2_qwen4_wscan.hpp - the WEIGHT SWEEP: is there a weight in this GGUF that would come out
// NOT-FINITE, before a single kernel runs?
//
// THE QUESTION IT ANSWERS.  The NaN hunt asked "are the weights corrupt?", and the only tool for it was a
// GPU run with IK2_PROBE_FINITE=1.  The probe says WHICH stage went bad; it never says WHICH weight.  A
// weight that is not finite in the file produces not-finite activations whatever the kernel does, so the
// FILE is the place to look - and a file can be read without a GPU.
//
// WHAT IT LOOKS AT.  Only the tensors the LOADER reads: the globals, the trunk's layers, the MTP block and
// the PLE.  A corrupt weight in a tensor nobody reads cannot reach the logits.
//
// HOW, PER TYPE.
//   * A PLAIN tensor (F32, F16, BF16) is scanned element by element: that is the whole tensor, exact.
//   * A QUANTIZED one (Q4_K, Q8_0, IQ3_XXS...) is scanned BLOCK by block, and inside a block only the
//     FLOAT fields are read as numbers: the payload is an integer, and an integer cannot be not-finite.
//     The float fields are the FP16 halves the engine's own decoder reads (`ik2::k::decode_value`), so a
//     NaN or an Inf in one of them is a NaN in every value of that block.  The offsets in `block_scales`
//     are that decoder's, and the test pins them against its source.
//
// THE SECOND QUESTION: F16 OVERFLOW.  The loader dequantizes to F32 and then rounds to F16
// (`float_to_half`, which does NOT clamp: a weight of 1e5 becomes an Inf), and an Inf in the weights is a
// NaN in the first product.  For a plain F32 tensor read as F16 the check is exact - it IS the engine's
// own projection.  For a quantized one the exact maximum needs the whole block decoded, so the sweep
// reports the biggest SCALE it found instead: a healthy Qwen4's block scales are around 1e-2, and a
// corrupt one shows up as 1e4 (or as 0).
//
// IT IS HOST-ONLY: no CUDA, no GPU, no model file.  That is what makes it usable before a build.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "ik2_block_geom.hpp"     // k::block_values, k::block_bytes, k::is_plain_type, the type ids
#include "ik2_qwen4_bind.cuh"      // TensorView, Want, Read, TensorSource, the wants lists
#include "ik2_qwen4_proj_ref.cuh"  // half_to_float, bf16_to_float, float_to_half

namespace ik2::qwen4 {

/// How many hits the report lists before it stops listing them.
constexpr size_t kWScanMaxFound = 16;

/// What the sweep found in one tensor.
struct WScanHit {
    std::string tensor;    ///< the full name: "blk.3.attn_qkv.weight"
    std::string what;      ///< what is wrong with it
    int64_t index = -1;    ///< the element (plain) or the block (quantized) where it starts
    double value = 0.0;    ///< the offending value
    uint32_t type = 0;     ///< the GGUF type of the tensor
    int64_t count = 0;     ///< how many of them the tensor has
};

/// What the sweep found in the whole file.
struct WScanReport {
    int64_t tensors = 0;      ///< the tensors looked at
    int64_t elements = 0;     ///< the plain values looked at
    int64_t blocks = 0;       ///< the quantized blocks looked at
    int64_t hits = 0;         ///< how many bad things were found
    double max_scale = 0.0;   ///< the biggest block scale in the file (0 when there is none)
    std::vector<WScanHit> found;   ///< up to kWScanMaxFound of them
    bool more = false;            ///< there were more hits than the ones listed
};

/// How a block's scale is stored: a plain FP16 half at an offset, the IQ1_M's half spread over four
/// nibbles, or MXFP4's E8M0 byte.
enum class ScaleKind { kNone, kHalf, kSpread, kE8M0 };

/// The float fields of one block: the scales the engine's decoder reads out of it.
struct BlockScales {
    ScaleKind kind = ScaleKind::kNone;   ///< how they are stored
    int n = 0;                           ///< how many there are
    int off[2] = {0, 0};                 ///< the byte offsets inside the block (kHalf: the halves)
    double v[2] = {0.0, 0.0};            ///< their values
};

/// The float fields of the block `b` of the given type: the FP16 scales the engine's decoder reads.
///
/// The offsets are `ik2::k::decode_value`'s own (src/ik2/ik2_kernels.cu), which is the decoder the loader
/// uses: a scale read from another offset would be another number, and the check would be about nothing.
/// The IQ1_M's scale is NOT stored as a half - it is spread over four nibbles - so it is put back together
/// here, the way `iq1m_decode` does.
///
/// A type with no float field (NVFP4, whose UE4M3 scale has a 4-bit exponent and is finite by
/// construction) answers zero fields: there is nothing in it that could be not-finite.
inline BlockScales block_scales(int type, const uint8_t* b) {
    BlockScales s;
    auto half = [&](int off) {
        const uint16_t h = (uint16_t) (b[off] | (b[off + 1] << 8));
        return (double) proj_ref::half_to_float(h);
    };
    auto two_halves = [&](int a, int c) {
        s.kind = ScaleKind::kHalf;
        s.n = 2;
        s.off[0] = a;
        s.off[1] = c;
        s.v[0] = half(a);
        s.v[1] = half(c);
    };
    auto one_half = [&](int a) {
        s.kind = ScaleKind::kHalf;
        s.n = 1;
        s.off[0] = a;
        s.v[0] = half(a);
    };
    switch (type) {
        case k::kQ8_0:   one_half(0); break;
        case k::kQ2_K:   two_halves(80, 82); break;
        case k::kQ3_K:   one_half(108); break;
        case k::kQ4_K:   two_halves(0, 2); break;
        case k::kQ5_K:   two_halves(0, 2); break;
        case k::kQ6_K:   one_half(208); break;
        case k::kQ2_0:   one_half(0); break;
        case k::kIQ1_S:  one_half(0); break;
        case k::kIQ1_M: {
            // el fp16 de IQ1_M NO esta guardado como medio: esta repartido en los nibbles altos de los
            // bytes 49, 51, 53 y 55 (ik2_iq_decode.hpp's `iq1m_decode`)
            const uint16_t hb = (uint16_t) (((b[49] >> 4) & 0xf) | (b[51] & 0xf0) |
                                           (((b[53] >> 4) & 0xf) << 8) | (((b[55] >> 4) & 0xf) << 12));
            s.kind = ScaleKind::kSpread;
            s.n = 1;
            s.off[0] = 49;
            s.v[0] = (double) proj_ref::half_to_float(hb);
            break;
        }
        case k::kIQ2_XXS: one_half(0); break;
        case k::kIQ2_XS:  one_half(0); break;
        case k::kIQ2_S:   one_half(0); break;
        case k::kIQ3_XXS: one_half(0); break;
        case k::kIQ3_S:   one_half(0); break;
        case k::kIQ4_XS:  one_half(0); break;
        case k::kMXFP4: {
            // la escala E8M0 es un byte que es el exponente del f32: 0 es un cero, 255 es un Inf
            const uint32_t e = b[0];
            s.kind = ScaleKind::kE8M0;
            s.n = 1;
            s.off[0] = 0;
            s.v[0] = e == 0 ? 0.0
                            : (e == 255 ? std::numeric_limits<double>::infinity()
                                        : std::ldexp(1.0, (int) e - 127));
            break;
        }
        default: break;   // NVFP4: su escala UE4M3 tiene 4 bits de exponente, es finita por construccion
    }
    return s;
}

/// Whether the F16 projection of `v` is finite.  The engine's `float_to_half` does not clamp: a weight of
/// 1e5 becomes an Inf there, and an Inf in the weights is a NaN in the first product.
inline bool half_projection_finite(float v) {
    const uint16_t h = proj_ref::float_to_half(v);
    return (h & 0x7c00u) != 0x7c00u;   // the exponent is not all ones
}

inline void record_hit(WScanReport& rep, const WScanHit& hit) {
    rep.hits += hit.count;
    if (rep.found.size() < kWScanMaxFound) rep.found.push_back(hit);
    else rep.more = true;
}

/// The scan of ONE tensor.  `read` is how the loader reads it: a plain F32 tensor read as F16 is rounded
/// to a half by the loader, and a value that does not fit is an Inf there.
inline void scan_tensor(const std::string& name, const TensorView& t, Read read, WScanReport& rep) {
    ++rep.tensors;
    if (t.data == nullptr) return;
    const int bv = k::block_values((int) t.type);
    if (bv > 0) {
        // a quantized tensor: block by block, and inside a block only the float fields
        const uint64_t nelem = t.elements();
        if (nelem == 0 || nelem % (uint64_t) bv != 0) return;   // the bind already refused such a file
        const uint64_t nblocks = nelem / (uint64_t) bv;
        const size_t bb = k::block_bytes((int) t.type);
        rep.blocks += (int64_t) nblocks;
        WScanHit hit;
        hit.tensor = name;
        hit.type = t.type;
        for (uint64_t b = 0; b < nblocks; ++b) {
            const BlockScales sc = block_scales((int) t.type, t.data + b * bb);
            for (int i = 0; i < sc.n; ++i) {
                const double a = std::fabs(sc.v[i]);
                if (a > rep.max_scale) rep.max_scale = a;
                if (!std::isfinite(sc.v[i])) {
                    if (hit.count == 0) {
                        hit.index = (int64_t) b;
                        hit.value = sc.v[i];
                        hit.what = "a not-finite scale";
                    }
                    ++hit.count;
                }
            }
        }
        if (hit.count) record_hit(rep, hit);
        return;
    }
    if (!k::is_plain_type((int) t.type)) return;   // a type the loader does not read
    const uint64_t n = t.elements();
    rep.elements += (int64_t) n;
    WScanHit bad;   // the not-finite ones
    WScanHit big;   // the ones too big for the F16 the kernels read
    bad.tensor = big.tensor = name;
    bad.type = big.type = t.type;
    const bool to_f16 = (read == Read::kMatF16);
    for (uint64_t i = 0; i < n; ++i) {
        float v = 0.0f;
        bool finite = true;
        if (t.type == kTypeF32) {
            std::memcpy(&v, t.data + i * 4, 4);
            finite = std::isfinite(v);
        } else if (t.type == kTypeF16) {
            const uint16_t h = (uint16_t) (t.data[i * 2] | (t.data[i * 2 + 1] << 8));
            v = proj_ref::half_to_float(h);
            finite = (h & 0x7c00u) != 0x7c00u;
        } else {
            const uint16_t b = (uint16_t) (t.data[i * 2] | (t.data[i * 2 + 1] << 8));
            v = proj_ref::bf16_to_float(b);
            finite = (b & 0x7f80u) != 0x7f80u;
        }
        if (!finite) {
            if (bad.count == 0) {
                bad.index = (int64_t) i;
                bad.value = (double) v;
                bad.what = "a not-finite value";
            }
            ++bad.count;
            continue;
        }
        if (to_f16 && !half_projection_finite(v)) {
            if (big.count == 0) {
                big.index = (int64_t) i;
                big.value = (double) v;
                big.what = "a value too big for the F16 the kernels read";
            }
            ++big.count;
        }
    }
    if (bad.count) record_hit(rep, bad);
    if (big.count) record_hit(rep, big);
}

/// The sweep over every tensor the LOADER reads.  Returns true when nothing was found.
///
/// The list is the loader's own: the globals, the trunk's layers, the MTP block (its layer plus its own
/// six weights) and the PLE.  A tensor that is not in the file is skipped - the bind has already said
/// which one is missing.
inline bool scan_model(const TensorSource& src, const Geometry& g, bool ple_on, WScanReport& rep) {
    auto one = [&](const std::string& name, const Want& w) {
        const TensorView* t = src.find(name);
        if (!t) return;
        scan_tensor(name, *t, w.read, rep);
    };
    for (const Want& w : global_wants_for(g)) one(w.suffix, w);
    for (int64_t l = 0; l < g.n_layers; ++l)
        for (const Want& w : layer_wants_for(g, g.is_qsa(l))) one(tensor_name(l, w.suffix), w);
    if (g.n_mtp_layers > 0) {
        for (const Want& w : layer_wants_for(g, true)) one(tensor_name(g.n_layers, w.suffix), w);
        for (const Want& w : mtp_wants_for(g)) one(tensor_name(g.n_layers, w.suffix), w);
    }
    if (ple_on)
        for (const Want& w : ple_wants_for(g)) one(tensor_name(g.ple_layer, w.suffix), w);
    return rep.hits == 0;
}

}  // namespace ik2::qwen4
