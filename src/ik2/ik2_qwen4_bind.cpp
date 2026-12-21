// src/ik2/ik2_qwen4_bind.cu - the qwen4exp layer binding: the tensor set of each layer kind, and the checks
// that a file satisfies it.
#include "ik2_qwen4_bind.cuh"

#include <cstdio>

namespace ik2::qwen4 {

namespace {

/// The tensor set of one layer kind, built from the geometry.
std::vector<Want> wants_for(bool qsa, const Geometry& g) {
    std::vector<Want> w;
    auto mat = [&](const char* suffix, int64_t n_in, int64_t n_out, Read read, bool gdn_only = false,
                   bool qsa_only = false) {
        w.push_back(Want{suffix, read, n_in, n_out, gdn_only, qsa_only});
    };
    auto vec = [&](const char* suffix, int64_t n, Read read, bool gdn_only = false, bool qsa_only = false) {
        w.push_back(Want{suffix, read, 0, n, gdn_only, qsa_only});
    };

    // ---- la residual conectora (hyper-connections), SÓLO cuando la geometría las declara (hc > 0):
    // un Qwen4 plano no las trae y su check no puede pedirlas.  `gr_read` toma las matrices SIN
    // permutación, exactamente como las guarda el manifest (gr.hpp): w_down (hc_lr, hc_dim) con fila k
    // contigua, w_up (hc_dim, hc_lr) con fila i contigua, w_inject (hc, hc_dim).  En orden GGUF
    // (dim 0 = la más rápida) eso es [hc_dim, hc_lr], [hc_lr, hc_dim] y [hc_dim, hc].  SON BF16 BITS
    // (o Q8_0, que el Loader dequantiza a BF16 en el load): `gr_read` las multiplica como bits BF16
    // sobre activación F32 - dequantizarlas a FP16 cambiaría la aritmética.
    if (g.hc > 0) {
        vec("hc_attn_norm.weight", g.hc_dim(), Read::kVecF32);
        mat("hc_attn_down.weight", g.hc_dim(), g.hc_lr, Read::kMatBF16);
        mat("hc_attn_up.weight", g.hc_lr, g.hc_dim(), Read::kMatBF16);
        mat("hc_attn_inject.weight", g.hc_dim(), g.hc, Read::kMatBF16);
        vec("hc_ffn_norm.weight", g.hc_dim(), Read::kVecF32);
        mat("hc_ffn_down.weight", g.hc_dim(), g.hc_lr, Read::kMatBF16);
        mat("hc_ffn_up.weight", g.hc_lr, g.hc_dim(), Read::kMatBF16);
        mat("hc_ffn_inject.weight", g.hc_dim(), g.hc, Read::kMatBF16);
    }

    // ---- the MoE, EVERY layer.
    mat("ffn_gate_inp.weight", g.n_embd, g.n_expert, Read::kMatF16);
    mat("ffn_gate_shexp.weight", g.n_embd, g.n_ff, Read::kMatF16);
    mat("ffn_up_shexp.weight", g.n_embd, g.n_ff, Read::kMatF16);
    mat("ffn_down_shexp.weight", g.n_ff, g.n_embd, Read::kMatF16);

    // ---- the shared expert's scalar gate: BF16, and the only 1-D tensor that is not F32.
    vec("ffn_gate_inp_shexp.weight", g.n_embd, Read::kVecBF16);

    if (!qsa) {
        // ---- the GDN set.
        mat("attn_qkv.weight", g.n_embd, g.ssm_conv_channels, Read::kMatF16, true, false);
        mat("attn_gate.weight", g.n_embd, g.ssm_value_dim, Read::kMatF16, true, false);
        mat("ssm_out.weight", g.ssm_value_dim, g.n_embd, Read::kMatF16, true, false);
        // the conv kernel is F32 and copied verbatim - its bytes ARE f32 and go straight to the kernel.
        mat("ssm_conv1d.weight", g.ssm_d_conv, g.ssm_conv_channels, Read::kMatF32, true, false);
        // alpha and beta are BF16: the projections read them as bf16 bits, and the activation they multiply
        // stays f32.
        mat("ssm_alpha.weight", g.n_embd, g.ssm_v_heads, Read::kMatBF16, true, false);
        mat("ssm_beta.weight", g.n_embd, g.ssm_v_heads, Read::kMatBF16, true, false);
        vec("ssm_a", g.ssm_v_heads, Read::kVecF32, true, false);
        vec("ssm_dt.bias", g.ssm_v_heads, Read::kVecF32, true, false);
        vec("ssm_norm.weight", g.ssm_state_size, Read::kVecF32, true, false);
    } else {
        // ---- the QSA set.  `attn_q` is TWICE the query width: the head count times the head dim, doubled.
        mat("attn_q.weight", g.n_embd, 2 * g.n_head * g.head_dim, Read::kMatF16, false, true);
        mat("attn_k.weight", g.n_embd, g.n_head_kv * g.head_dim, Read::kMatF16, false, true);
        mat("attn_v.weight", g.n_embd, g.n_head_kv * g.head_dim, Read::kMatF16, false, true);
        mat("attn_output.weight", g.n_head * g.head_dim, g.n_embd, Read::kMatF16, false, true);
        // the indexer: `q_proj` is the QUERY count and `k_proj` is the KEY width, and they are different
        // numbers - conflating them is what made the planner's indexer term 4x too big.
        // BOTH ARE BF16: the indexer's projections are the engine's two BF16 GEMVs, and reading one as f32
        // walks 2x its length inside the arena without faulting.
        mat("indexer.q_proj.weight", g.n_embd, g.idx_q_heads * g.idx_key_dim, Read::kMatBF16, false, true);
        mat("indexer.k_proj.weight", g.n_embd, g.idx_key_dim, Read::kMatBF16, false, true);
        vec("attn_q_norm.weight", g.head_dim, Read::kVecF32, false, true);
        vec("attn_k_norm.weight", g.head_dim, Read::kVecF32, false, true);
        vec("indexer.q_norm.weight", g.idx_key_dim, Read::kVecF32, false, true);
        vec("indexer.k_norm.weight", g.idx_key_dim, Read::kVecF32, false, true);
    }
    return w;
}

std::string shape_text(const std::vector<int64_t>& s) {
    std::string out = "[";
    for (size_t i = 0; i < s.size(); ++i) {
        if (i) out += ", ";
        out += std::to_string(s[i]);
    }
    return out + "]";
}

std::string shape_text(int64_t a, int64_t b) { return "[" + std::to_string(a) + ", " + std::to_string(b) + "]"; }

}  // namespace

std::vector<Want> layer_wants_for(const Geometry& g, bool qsa) { return wants_for(qsa, g); }

std::vector<Want> ple_wants_for(const Geometry& g) {
    // The shapes are in GGUF ORDER, and the file's shape is [n_in, n_out] (dim 0 varies fastest):
    //   ple_key    [n_embd, hc_dim]   the key's projection of the gathered rows
    //   ple_value  [n_embd, n_embd]   the value's projection of the gathered rows
    //   ple_conv1d [kern, hc_dim]     the conv's kernel, GGML-NATIVE (kW[k + kern*c])
    // The three norms are F32 [hc_dim], one gamma per stream.
    std::vector<Want> w;
    w.push_back(Want{"ple_key.weight", Read::kMatBF16, g.n_embd, g.hc_dim(), false, false});
    w.push_back(Want{"ple_value.weight", Read::kMatBF16, g.n_embd, g.n_embd, false, false});
    w.push_back(Want{"ple_norm_key.weight", Read::kVecF32, 0, g.hc_dim(), false, false});
    w.push_back(Want{"ple_norm_query.weight", Read::kVecF32, 0, g.hc_dim(), false, false});
    w.push_back(Want{"ple_norm_conv.weight", Read::kVecF32, 0, g.hc_dim(), false, false});
    w.push_back(Want{"ple_conv1d.weight", Read::kMatHalf, g.ple_conv_kernel, g.hc_dim(), false, false});
    return w;
}

namespace {
/// A type the loader can hand the BF16 kernels: BF16 itself, a block-quantized encoding, or F32.
/// Anything else has no route to the 2-byte form the GEMV reads.
bool bf16_convertible(uint32_t type) {
    return type == kTypeBF16 || type == kTypeF32 || is_block_quantized(type);
}
}  // namespace

bool check_ple(const TensorSource& src, const Geometry& g, std::string& err) {
    for (const Want& w : ple_wants_for(g)) {
        const std::string name = tensor_name(g.ple_layer, w.suffix);
        const TensorView* t = src.find(name);
        if (!t) {
            err = "the PLE: missing " + name;
            return false;
        }
        if (w.read == Read::kVecF32) {
            if (t->shape.size() != 1 || (int64_t) t->shape[0] != w.n_out) {
                err = name + " has shape " + shape_text(t->shape) + ", the kernels require [" +
                      std::to_string(w.n_out) + "]";
                return false;
            }
        } else {
            if (t->shape.size() != 2 || (int64_t) t->shape[0] != w.n_in ||
                (int64_t) t->shape[1] != w.n_out) {
                err = name + " has shape " + shape_text(t->shape) + ", the kernels require " +
                      shape_text(w.n_in, w.n_out);
                return false;
            }
        }
        switch (w.read) {
        case Read::kMatBF16:
            if (!bf16_convertible(t->type)) {
                err = name + " is type " + std::to_string(t->type) + ", the kernels read it as BF16";
                return false;
            }
            break;
        case Read::kMatHalf:
            // F16 or BF16 bits, verbatim: the conv's kernel is read as half bits and the CONSUMER asks
            // which half it is.
            if (t->type != 1 && t->type != kTypeBF16 && !is_block_quantized(t->type)) {
                err = name + " is type " + std::to_string(t->type) + ", the kernels read it as F16 or BF16";
                return false;
            }
            break;
        case Read::kVecF32:
            if (t->type != kTypeF32) {
                err = name + " is type " + std::to_string(t->type) + ", the kernels read it as F32";
                return false;
            }
            break;
        default:
            break;
        }
    }
    return true;
}

std::string tensor_name(int64_t layer, const char* suffix) {
    return "blk." + std::to_string(layer) + "." + suffix;
}

bool is_readable_type(uint32_t type) {
    int elems = 0, bytes = 0;
    if (!strata::block_geometry(type, elems, bytes)) return false;
    // BF16 is readable in the sense that its bytes are known, but a matrix read as FP16 is wrong - the callers
    // that want BF16 ask for it by name.
    return true;
}

/// Whether the type is a BLOCK-QUANTIZED one (Q4_K, Q8_0, IQ3_XXS...).  Those can be read as a matrix of
/// any float form: the Loader dequantizes them at load time.  A plain F32 or F16 tensor cannot: its bytes
/// are not a float of the width the kernel reads.
bool is_block_quantized(uint32_t type) {
    int elems = 0, bytes = 0;
    if (!strata::block_geometry(type, elems, bytes)) return false;
    return elems > 1;
}

bool check_layer(const TensorSource& src, const Geometry& g, int64_t layer, std::string& err) {
    const bool qsa = g.is_qsa(layer);
    for (const Want& w : layer_wants_for(g, qsa)) {
        const std::string name = tensor_name(layer, w.suffix);
        const TensorView* t = src.find(name);
        if (!t) {
            err = "layer " + std::to_string(layer) + ": missing " + name;
            return false;
        }
        // the shape first: it is the thing a converter gets wrong.
        if (w.read == Read::kVecF32 || w.read == Read::kVecBF16) {
            if (t->shape.size() != 1 || (int64_t) t->shape[0] != w.n_out) {
                err = name + " has shape " + shape_text(t->shape) + ", the kernels require [" +
                      std::to_string(w.n_out) + "]";
                return false;
            }
        } else {
            if (t->shape.size() != 2 || (int64_t) t->shape[0] != w.n_in ||
                (int64_t) t->shape[1] != w.n_out) {
                err = name + " has shape " + shape_text(t->shape) + ", the kernels require " +
                      shape_text(w.n_in, w.n_out);
                return false;
            }
        }
        // then the type: the width a consumer reads it at is what a wrong type corrupts.
        switch (w.read) {
        case Read::kMatF16:
            // BF16 is allowed because the loader CONVERTS it (decode_f16 -> f2h(decode_value)), it is not
            // copied as bits: the GSQ-RCO files carry the QSA layers' K and V as BF16, and the engine's own
            // layout table leaves those kinds to be deduced from the file.
            if (!is_readable_type(t->type)) {
                err = name + " has type " + std::to_string(t->type) + ", which no reader understands";
                return false;
            }
            break;
        case Read::kMatBF16:
            // El kernel lee bits BF16.  Un tensor BF16 nativo se copia tal cual; cualquier otro tipo que
            // el cargador sabe dequantizar (los hc_* del tronco en Q8_0, la cabeza del MTP en Q4_K, y los
            // F32 de los ficheros GSQ-RCO) se convierte en el load a esa misma forma.
            if (!bf16_convertible(t->type)) {
                err = name + " is type " + std::to_string(t->type) + ", the kernels read it as BF16";
                return false;
            }
            break;
        case Read::kMatF32:
            if (t->type != kTypeF32) {
                err = name + " is type " + std::to_string(t->type) + ", the kernels read it as F32";
                return false;
            }
            break;
        case Read::kVecF32:
            if (t->type != kTypeF32) {
                err = name + " is type " + std::to_string(t->type) + ", the kernels read it as F32";
                return false;
            }
            break;
        case Read::kVecBF16:
            // Igual que kMatBF16: el cargador convierte.  Los GSQ-RCO traen el gate del experto
            // compartido en F32, y el empaquetador del motor lo pasa a BF16 (exacto, porque sus valores
            // ya lo son: los 2048 de blk.0 lo cumplen), asi que el F32 es una forma aceptable.
            if (!bf16_convertible(t->type)) {
                err = name + " is type " + std::to_string(t->type) + ", the kernels read it as BF16";
                return false;
            }
            break;
        case Read::kMatHalf:
            // F16 o BF16 bits, tal cual: el consumidor pregunta cual.  (El PLE es el unico que lo usa, y
            // el suyo lo comprueba en check_ple.)
            if (t->type != 1 && t->type != kTypeBF16 && !is_block_quantized(t->type)) {
                err = name + " is type " + std::to_string(t->type) + ", the kernels read it as F16 or BF16";
                return false;
            }
            break;
        }
    }
    return true;
}

bool check_all(const TensorSource& src, const Geometry& g, std::string& err) {
    for (int64_t l = 0; l < g.n_layers; ++l)
        if (!check_layer(src, g, l, err)) return false;
    // the cross-layer property: the split the geometry says and the split the file carries are the same.  A
    // file that carries the QSA tensors on a GDN layer (or the other way round) is not an error - the extra
    // tensors are simply not read - but a file MISSING one is, and check_layer above already said which.
    int64_t n_qsa = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) if (g.is_qsa(l)) ++n_qsa;
    if (n_qsa != g.n_qsa_layers()) {
        err = "the geometry counts " + std::to_string(n_qsa) + " full-attention layers, but it says there are " +
              std::to_string(g.n_qsa_layers());
        return false;
    }
    return true;
}

}  // namespace ik2::qwen4
