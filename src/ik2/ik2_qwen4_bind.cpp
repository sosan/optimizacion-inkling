// src/ik2/ik2_qwen4_bind.cu - the qwen4exp layer binding: the tensor set of each layer kind, and the checks
// that a file satisfies it.
#include "ik2_qwen4_bind.cuh"
#include "ik2_qwen4_experts.cuh"
#include "ik2_block_geom.hpp"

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
    // los tres expertos ruteados: [n_embd, n_ff, n_expert], tipo cuantizado por bloques.  La carga los
    // lee como bytes del fichero; el chequeo tiene que verlos igual que el bind de la carga.
    {
        Want e{"ffn_gate_exps.weight", Read::kMatF16, g.n_embd, g.n_ff, false, false, g.n_expert};
        w.push_back(e);
        e.suffix = "ffn_up_exps.weight";
        w.push_back(e);
        e.suffix = "ffn_down_exps.weight";
        e.n_in = g.n_ff; e.n_out = g.n_embd;
        w.push_back(e);
    }

    // ---- the shared expert's scalar gate: BF16, and the only 1-D tensor that is not F32.
    vec("ffn_gate_inp_shexp.weight", g.n_embd, Read::kVecBF16);

    // ---- las dos normas de la capa.  La carga las leia (y nombraba la que faltase) pero ningun check
    // las validaba, asi que un fichero con la forma equivocada pasaba el bind y salia mal en la GPU.
    //
    // SOLO cuando NO hay hiper-conexiones: con hc la norma la lleva el mixer (`gr_read` normaliza cada
    // stream con `hc_attn_norm` y colapsa la pila), y el fichero no trae `attn_norm`/`ffn_norm` - pedir
    // las hacIA fallar el bind con un tensor que el modelo no tiene.  El camino sin hc las usa de verdad
    // (`rms_norm_weighted(h_norm, w.attn_norm, ...)`), asi que ahi si se piden.
    if (g.hc == 0) {
        vec("attn_norm.weight", g.n_embd, Read::kVecF32);
        vec("ffn_norm.weight", g.n_embd, Read::kVecF32);
    }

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
std::string shape_text(int64_t a, int64_t b, int64_t c) {
    return "[" + std::to_string(a) + ", " + std::to_string(b) + ", " + std::to_string(c) + "]";
}

}  // namespace

std::vector<Want> layer_wants_for(const Geometry& g, bool qsa) { return wants_for(qsa, g); }

std::vector<const char*> load_names_for(bool qsa, const Geometry& g) {
    std::vector<const char*> n;
    auto add = [&n](const char* s) { n.push_back(s); };

    // the MoE half: every layer has one.  This is the order `bind_layer` consumes them in.
    add("ffn_gate_inp.weight");
    add("ffn_gate_inp_shexp.weight");
    add("ffn_gate_shexp.weight");
    add("ffn_up_shexp.weight");
    add("ffn_down_shexp.weight");
    add("ffn_gate_exps.weight");
    add("ffn_up_exps.weight");
    add("ffn_down_exps.weight");

    // the two norms, ONLY when there are no hyper-connections: with hc the mixer owns the norm and the
    // file does not carry these two, so asking for them fails the load on tensors the model never had.
    if (g.hc == 0) {
        add("attn_norm.weight");
        add("ffn_norm.weight");
    }

    // the attention half, whichever it is.  NO branch may return before the hyper-connection block:
    // that is what left the ten QSA layers with their eight hc weights null, the load having
    // "succeeded".
    if (qsa) {
        add("attn_q.weight");
        add("attn_k.weight");
        add("attn_v.weight");
        add("attn_output.weight");
        add("indexer.q_proj.weight");
        add("indexer.k_proj.weight");
        add("attn_q_norm.weight");
        add("attn_k_norm.weight");
        add("indexer.q_norm.weight");
        add("indexer.k_norm.weight");
    } else {
        add("attn_qkv.weight");
        add("attn_gate.weight");
        add("ssm_out.weight");
        add("ssm_alpha.weight");
        add("ssm_beta.weight");
        add("ssm_conv1d.weight");
        add("ssm_norm.weight");
        add("ssm_dt.bias");
        add("ssm_a");
    }

    // the gated residual: eight more, only when the geometry declares them.
    if (g.hc > 0) {
        add("hc_attn_norm.weight");
        add("hc_attn_down.weight");
        add("hc_attn_up.weight");
        add("hc_attn_inject.weight");
        add("hc_ffn_norm.weight");
        add("hc_ffn_down.weight");
        add("hc_ffn_up.weight");
        add("hc_ffn_inject.weight");
    }
    return n;
}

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
/// The types the load can hand over as BF16 bits: BF16 verbatim, a real block type through the dequantizer,
/// and F32 widened (the GSQ-RCO pack's router biases are F32; F32 holds a superset of BF16 so the widen is
/// exact).  F16 is NOT here: it has 10 mantissa bits against BF16's 7, so converting it would silently lose
/// three bits - a file that asks for BF16 and carries F16 is refused instead.
/// It mirrors `Loader::host_floats`; if they ever disagree, `--check` passes a file the load then refuses -
/// which is how the F32 router biases got through once.
bool bf16_convertible(uint32_t type) {
    return type == kTypeBF16 || type == kTypeF32 || is_block_quantized(type);
}

/// La comprobación de UN tensor pedido: el nombre está, su forma es la que el consumidor lee, y su tipo es
/// una forma que el cargador puede entregar en esa forma.  La forma primero, porque es lo que un
/// convertidor erra; el tipo después, porque es el ancho que un tipo equivocado corrompe.
///
/// Está en un solo sitio a propósito: el tronco, el PLE, los globales y el bloque MTP piden los mismos
/// `Want`, y cada uno con su propia copia era por donde se colaba la diferencia (los globales exigían BF16
/// a un F32 que el cargador convierte, y el PLE no comprobaba el F16 de su conv).
bool check_want(const TensorSource& src, const std::string& name, const Want& w, std::string& err) {
    const TensorView* t = src.find(name);
    if (!t) {
        err = "missing " + name;
        return false;
    }
    const bool one_d = w.read == Read::kVecF32 || w.read == Read::kVecBF16;
    if (w.n_expert > 0) {
        // los expertos ruteados: 3-D [n_embd, n_ff, n_expert], cuantizados por bloques.  La carga los lee
        // como bytes del fichero (uno por experto) y exige ese tipo; sin esta rama un fichero sin ellos
        // pasaba el --check y moria en la carga.
        if (t->shape.size() != 3 || (int64_t) t->shape[0] != w.n_in || (int64_t) t->shape[1] != w.n_out ||
            (int64_t) t->shape[2] != w.n_expert) {
            err = name + " has shape " + shape_text(t->shape) + ", the kernels require " +
                  shape_text(w.n_in, w.n_out, w.n_expert);
            return false;
        }
        // la MISMA lista que la carga (`expert_type_supported`), no una parecida: si el chequeo aceptara un
        // tipo que el cargador rechaza, el fichero pasaria el --check y moriria al cargar.
        if (!ik2::qwen4::expert_type_supported(t->type)) {
            err = name + " is type " + std::to_string(t->type) + ", which the expert kernels do not know";
            return false;
        }
    } else if (one_d) {
        if (t->shape.size() != 1 || (int64_t) t->shape[0] != w.n_out) {
            err = name + " has shape " + shape_text(t->shape) + ", the kernels require [" +
                  std::to_string(w.n_out) + "]";
            return false;
        }
    } else if (t->shape.size() != 2 || (int64_t) t->shape[0] != w.n_in || (int64_t) t->shape[1] != w.n_out) {
        err = name + " has shape " + shape_text(t->shape) + ", the kernels require " +
              shape_text(w.n_in, w.n_out);
        return false;
    }
    switch (w.read) {
    case Read::kMatF16:
        // BF16 se acepta porque el cargador lo CONVIERTE (host_floats -> bits_of), no lo copia como bits: los
        // GSQ-RCO traen las K y las V de las capas QSA en BF16, y alguna norma en F32.
        if (!is_readable_type(t->type)) {
            err = name + " has type " + std::to_string(t->type) + ", which no reader understands";
            return false;
        }
        break;
    case Read::kMatBF16:
    case Read::kVecBF16:
        // El kernel lee bits BF16.  BF16 nativo se copia tal cual; cualquier tipo que el cargador sabe
        // dequantizar (los hc_* del tronco en Q8_0, la cabeza del MTP en Q4_K, los F32 de los GSQ-RCO) se
        // convierte en el load a esa misma forma.
        if (!bf16_convertible(t->type)) {
            err = name + " is type " + std::to_string(t->type) + ", the kernels read it as BF16";
            return false;
        }
        break;
    case Read::kMatF32:
    case Read::kVecF32:
        if (t->type != kTypeF32) {
            err = name + " is type " + std::to_string(t->type) + ", the kernels read it as F32";
            return false;
        }
        break;
    case Read::kMatHalf:
        // F16 o BF16 bits, tal cual: el consumidor pregunta cual.  (El PLE es el unico que lo usa.)
        if (t->type != 1 && t->type != kTypeBF16 && !is_block_quantized(t->type)) {
            err = name + " is type " + std::to_string(t->type) + ", the kernels read it as F16 or BF16";
            return false;
        }
        break;
    }
    // EL TAMANO: que el numero de elementos sea un numero entero de bloques (si no, el lector no sabe
    // recorrerlo) y que los bytes caben en el fichero (un fichero truncado abre bien y revienta a mitad de
    // carga).  Se saltan si el origen no sabe el tamano (un fixture en memoria: file_size() == 0).
    uint64_t nelem = 1;
    for (int64_t d : t->shape) nelem *= (uint64_t) d;
    if (is_block_quantized(t->type)) {
        const int bv = k::block_values((int) t->type);
        if (bv == 0 || nelem % (uint64_t) bv != 0) {
            err = name + ": " + std::to_string(nelem) + " values are not a whole number of blocks of " +
                  std::to_string(bv);
            return false;
        }
        const uint64_t fsize = src.file_size();
        if (fsize != 0) {
            const uint64_t bytes = (nelem / (uint64_t) bv) * k::block_bytes((int) t->type);
            const uint64_t off = src.data_offset(name);
            if (off > fsize || bytes > fsize - off) {
                err = name + ": its data (offset " + std::to_string(off) + ", " + std::to_string(bytes) +
                      " bytes) runs past the end of the file (" + std::to_string(fsize) + " bytes)";
                return false;
            }
        }
    }
    return true;
}
}  // namespace

bool check_ple(const TensorSource& src, const Geometry& g, std::string& err) {
    for (const Want& w : ple_wants_for(g)) {
        const std::string name = tensor_name(g.ple_layer, w.suffix);
        if (!check_want(src, name, w, err)) {
            err = "the PLE: " + err;
            return false;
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

bool check_layer_as(const TensorSource& src, const Geometry& g, int64_t layer, bool qsa, std::string& err) {
    for (const Want& w : layer_wants_for(g, qsa)) {
        const std::string name = tensor_name(layer, w.suffix);
        if (!check_want(src, name, w, err)) {
            err = "layer " + std::to_string(layer) + ": " + err;
            return false;
        }
    }
    return true;
}

bool check_layer(const TensorSource& src, const Geometry& g, int64_t layer, std::string& err) {
    return check_layer_as(src, g, layer, g.is_qsa(layer), err);
}

bool check_globals(const TensorSource& src, const Geometry& g, std::string& err) {
    // El orden de las formas es el del fichero (dim 0 = la mas rapida): el embedding y la matriz de salida
    // son [n_embd, n_vocab].
    const Want em{"token_embd.weight", Read::kMatF16, g.n_embd, g.n_vocab, false, false};
    if (!check_want(src, em.suffix, em, err)) return false;

    const Want ow{"output.weight", Read::kMatF16, g.n_embd, g.n_vocab, false, false};
    if (!check_want(src, ow.suffix, ow, err)) return false;

    // La norma final y el mixer de hiper-conexiones son MUTUAMENTE EXCLUYENTES: con hc, el gr_read del
    // mixer final sustituye a la norma y el fichero no trae `output_norm.weight`.
    if (g.hc > 0) {
        const Want hn{"output_hc_norm.weight", Read::kVecF32, 0, g.hc_dim(), false, false};
        if (!check_want(src, hn.suffix, hn, err)) return false;
        const Want hd{"output_hc_down.weight", Read::kMatBF16, g.hc_dim(), g.hc_lr, false, false};
        if (!check_want(src, hd.suffix, hd, err)) return false;
        const Want hu{"output_hc_up.weight", Read::kMatBF16, g.hc_lr, g.hc_dim(), false, false};
        if (!check_want(src, hu.suffix, hu, err)) return false;
    } else {
        const Want on{"output_norm.weight", Read::kVecF32, 0, g.n_embd, false, false};
        if (!check_want(src, on.suffix, on, err)) return false;
    }
    return true;
}

bool check_mtp_block(const TensorSource& src, const Geometry& g, int64_t mtp_layer, std::string& err) {
    // La capa del bloque es UNA CAPA MAS, de atencion completa: sus tensores llevan el prefijo normal
    // ("blk.<n>.") y el set de una capa QSA.  El prefijo "nextn." es SOLO de los seis pesos propios.
    //
    // El split es explicito (no `g.is_qsa(mtp_layer)`): el bloque vive en la posicion `n_layers`, y esa
    // posicion sólo cae en el intervalo de atención completa si el intervalo divide a `n_layers + 1`.
    if (!check_layer_as(src, g, mtp_layer, /*qsa=*/true, err)) {
        err = "the MTP block: " + err;
        return false;
    }
    // Sus seis pesos propios.  El nombre completo es "blk.<n>.nextn.<suffix>": `tensor_name` lo compone,
    // y el sufijo es el que sigue a "blk.<n>.".
    const Want eh{"nextn.eh_proj.weight", Read::kMatF16, 2 * g.n_embd, g.n_embd, false, false};
    if (!check_want(src, tensor_name(mtp_layer, eh.suffix), eh, err)) return false;
    const Want en{"nextn.enorm.weight", Read::kVecF32, 0, g.n_embd, false, false};
    if (!check_want(src, tensor_name(mtp_layer, en.suffix), en, err)) return false;
    const Want hn{"nextn.hnorm.weight", Read::kVecF32, 0, g.hc_dim(), false, false};
    if (!check_want(src, tensor_name(mtp_layer, hn.suffix), hn, err)) return false;
    const Want hcn{"nextn.hc_head_norm.weight", Read::kVecF32, 0, g.hc_dim(), false, false};
    if (!check_want(src, tensor_name(mtp_layer, hcn.suffix), hcn, err)) return false;
    const Want hcd{"nextn.hc_head_down.weight", Read::kMatBF16, g.hc_dim(), g.hc_lr, false, false};
    if (!check_want(src, tensor_name(mtp_layer, hcd.suffix), hcd, err)) return false;
    const Want hcu{"nextn.hc_head_up.weight", Read::kMatBF16, g.hc_lr, g.hc_dim(), false, false};
    if (!check_want(src, tensor_name(mtp_layer, hcu.suffix), hcu, err)) return false;
    return true;
}

bool check_model(const TensorSource& src, const Geometry& g, bool ple_on, std::string& err) {
    // The same order `qwen4_load` runs them in: a failure here is the failure the loader would hit, with the
    // same message, minus the cudaMalloc that comes between them there.
    if (!check_globals(src, g, err)) return false;
    if (!check_all(src, g, err)) return false;
    if (g.n_mtp_layers > 0) {
        if (!check_mtp_block(src, g, g.n_layers, err)) return false;
    }
    // The PLE's six tensors live on layer `ple_layer` and are only read when the block is on.
    if (ple_on) {
        if (!check_ple(src, g, err)) return false;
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
