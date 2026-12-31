// src/ik2/ik2_qwen4_bind.cuh - the BINDING of a qwen4exp layer: which tensors it has, what shape they must be,
// and how each one is read.
//
// This is where a wiring mistake is caught, and a wiring mistake here does NOT show up as a wrong number: a
// missing tensor, a tensor with the wrong shape, or a tensor read as the wrong width produces a layer that runs
// and answers.  The engine found this the hard way - `ffn_gate_inp_shexp.weight` is BF16 (2 B/elem) while every
// other 1-D tensor is F32 (4 B/elem), and reading the BF16 one as F32 made all 2560 MoE outputs non-finite
// instead of wrong, which is the lucky version: reading 2x its length inside a 4.5 GiB arena does not fault.
//
// THE SHAPES ARE IN GGUF ORDER, and that is the opposite of the reading order everywhere else: `shape[0]` is the
// FASTEST-varying dimension, so a weight matrix stored [n_out][n_in] has shape [n_in, n_out].  The names below
// are the SUFFIX after "blk.N."; the full name is "blk." + layer + "." + suffix.
//
// The layer split is the geometry's, not a second list: a GDN layer has the GDN set and no QSA tensor, a QSA
// layer the other way round.  A file that carries both (a converter that kept the old tensors) is not an error -
// the extra tensors are simply not read - but a file MISSING one is.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "ik2_qwen4_geom.cuh"

namespace ik2::qwen4 {

/// The GGUF type ids the binding reasons about.
enum GgufType : uint32_t {
    kTypeF32 = 0,
    kTypeF16 = 1,
    kTypeQ8_0 = 8,
    kTypeBF16 = 30,
};

/// What the binding needs to know about a tensor: its shape and its type.
struct TensorView {
    std::vector<int64_t> shape;   ///< GGUF order: dim 0 varies fastest
    uint32_t type = kTypeF32;
    const uint8_t* data = nullptr;   ///< the tensor's bytes (the file is mmapped, so this points into it)
    uint64_t elements() const {
        uint64_t n = 1;
        for (int64_t d : shape) n *= (uint64_t) d;
        return n;
    }
};

/// Where the binding finds tensors.  The file-backed one is in the .cu; a test supplies a map.
struct TensorSource {
    virtual ~TensorSource() = default;
    /// The tensor called `name`, or null when the file does not carry it.
    virtual const TensorView* find(const std::string& name) const = 0;
    /// The file's size in bytes, so a check can tell that a tensor's data runs past the end (a truncated
    /// file opens and then faults mid-load).  0 = unknown: the bound checks are skipped.  The GgufFile-backed
    /// source answers it; a fixture that holds tensors in memory does not.
    virtual uint64_t file_size() const { return 0; }
    /// The tensor's data offset in the file (0 when unknown).  With `file_size`, proves the data is inside it.
    virtual uint64_t data_offset(const std::string&) const { return 0; }
};

/// How a tensor is read.  This is the width a consumer must use, and getting it wrong is the trap above.
enum class Read {
    kMatF16,    ///< a 2-D weight, dequantized to FP16 (the K-quants and the plain FP16 ones)
    kMatBF16,   ///< a 2-D weight kept as BF16 bits (ssm_alpha, ssm_beta)
    kMatF32,    ///< a 2-D weight copied verbatim as F32 (ssm_conv1d)
    kVecF32,    ///< a 1-D F32 tensor
    kVecBF16,   ///< a 1-D BF16 tensor (the shared expert's scalar gate)
    /// A 2-D weight kept as half bits, verbatim: F16 or BF16, and the CONSUMER ASKS WHICH.  The PLE's conv
    /// kernel is the one that needs it (the GSQ-RCO files have it in BF16, the engine's pack in F16), and
    /// converting between the two would be a rounding the reference does not do.
    kMatHalf,
};

/// One tensor a layer needs.
struct Want {
    const char* suffix;    ///< the name after "blk.N."
    Read read;             ///< how it is read
    int64_t n_in;          ///< the fastest-varying dimension (GGUF shape[0]); 0 for a 1-D tensor
    int64_t n_out;         ///< the other dimension (GGUF shape[1]); 0 for a 1-D tensor
    bool gdn_only;         ///< present on a GDN layer only
    bool qsa_only;         ///< present on a QSA layer only
    int64_t n_expert = 0;  ///< > 0: a 3-D routed-expert tensor, GGUF shape [n_in, n_out, n_expert]
};

/// Every tensor a layer of the given kind needs, in a stable order.
std::vector<Want> layer_wants_for(const Geometry& g, bool qsa);

/// El conjunto de tensores que la CARGA pide por capa, en SU orden.  Es la lista que `bind_layer`
/// usaba, extraida a un sitio host para que un test pueda compararla con `layer_wants_for`: las dos
/// divergieron una vez (la rama QSA volvia antes del bloque de hiper-conexiones, y las diez capas
/// QSA salian con sus ocho pesos a null con la carga habiendo "triunfado").  Ese test lo habria
/// cazado sin hacer falta una GPU.  El orden SI importa aca: `bind_layer` consume por posicion.
std::vector<const char*> load_names_for(bool qsa, const Geometry& g);

/// The PLE block's own tensors.  They live in the layer `ple.layers` names (the artifact says 1) but they are
/// NOT part of that layer's GDN or QSA set: the block is an EXTRA read of the residual, not one of its two
/// halves.
std::vector<Want> ple_wants_for(const Geometry& g);

/// The GLOBALS the load reads: the embedding, the output matrix, and the final norm (or the output
/// mixer's hyper-connections, which replace the norm when the geometry has them).  Their names are the
/// FILE's own - they are not "blk.N." names.
///
/// They live here, and not only inside `check_globals`, because the weight sweep needs the same list:
/// one list, two readers.
std::vector<Want> global_wants_for(const Geometry& g);

/// The MTP block's OWN six weights, the ones under "blk.<mtp_layer>.nextn.".  The block's LAYER is an
/// ordinary full-attention layer and comes from `layer_wants_for(g, true)`.
std::vector<Want> mtp_wants_for(const Geometry& g);

/// Checks the PLE's tensors: every one present, with the right shape and a type its reader can accept.
bool check_ple(const TensorSource& src, const Geometry& g, std::string& err);

/// The full name of a layer's tensor: "blk." + layer + "." + suffix.
std::string tensor_name(int64_t layer, const char* suffix);

/// Checks one layer's tensors: every one present, with the right shape and a type its reader can accept.
///
/// Returns false and fills `err` naming the tensor, what it has and what is required.  The error is deliberately
/// specific - "missing blk.3.attn_qkv.weight" and "blk.3.attn_qkv.weight has shape [2048, 5120], the kernels
/// require [2048, 10240]" are two different bugs and the message has to tell them apart.
bool check_layer(const TensorSource& src, const Geometry& g, int64_t layer, std::string& err);

/// Como `check_layer`, pero el split es EXPLÍCITO y no el que deriva la geometría de `layer`.
///
/// Hacen falta: el bloque MTP vive en `n_layers`, que es la posición que le sigue al tronco, y
/// `is_qsa(n_layers)` es falso mientras `qsa_interval` no divida a `n_layers + 1` - pero el bloque es, por
/// construcción, una capa de atención completa.  Validarlo con el split derivado lo exigía como GDN y
/// pedía un `attn_qkv.weight` que el bloque no trae.
bool check_layer_as(const TensorSource& src, const Geometry& g, int64_t layer, bool qsa, std::string& err);

/// `check_layer` over every trunk layer, plus the cross-layer properties: exactly the QSA layers at the right
/// indices, every GDN layer having the GDN set, every QSA layer the QSA set.  Returns the first failure.
bool check_all(const TensorSource& src, const Geometry& g, std::string& err);

/// Los GLOBALES de la carga, que `check_all` no cubre: el embedding y la matriz de salida, la norma final o
/// el mixer de hiper-conexiones de la salida.  Estaban escritos dentro de `qwen4_load`, junto a los
/// cudaMalloc, y por eso un fichero con hiper-conexiones pedía `output_norm.weight` - que un modelo con hc
/// no trae - sin que un test de host pudiera verlo.
bool check_globals(const TensorSource& src, const Geometry& g, std::string& err);

/// El bloque MTP: la capa `mtp_layer` (una capa de atencion completa mas, con prefijo normal) y sus seis
/// pesos propios bajo "blk.<mtp_layer>.nextn.".  Igual que los globales, estaba dentro de la carga.
bool check_mtp_block(const TensorSource& src, const Geometry& g, int64_t mtp_layer, std::string& err);

/// EVERY static check the loader makes, in the order `qwen4_load` makes them and WITHOUT touching CUDA: the
/// globals, the 40 trunk layers, the MTP block when the file carries one, and the PLE tensors when
/// `ple_on`.  This is what `--check` runs, so a GPU box can tell in seconds whether a file will load, and a
/// host-only run can tell before a single kernel is compiled.  It does NOT prove the arithmetic - only that
/// every tensor the loader will read is present with the right shape and a type the reader understands.
bool check_model(const TensorSource& src, const Geometry& g, bool ple_on, std::string& err);

/// True when `type` is a type the FP16 dequantizer understands (a plain F16/F32 or a block-quantized one).
/// The engine's pack mixes quantized and plain tensors within one layer, so this is checked per tensor and
/// never assumed.
bool is_readable_type(uint32_t type);

/// Whether the type is a BLOCK-QUANTIZED one (Q4_K, Q8_0, IQ3_XXS...): those can be read as a matrix of
/// any float form, because the Loader dequantizes them at load time.  A plain F32 or F16 cannot.
bool is_block_quantized(uint32_t type);

}  // namespace ik2::qwen4
