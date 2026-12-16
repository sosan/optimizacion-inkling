// src/ik2/ik2_qwen4_model.cuh - the qwen4exp MODEL: the weights on the device, the states that cross tokens,
// and the sequence loop.
//
// This is the layer (src/ik2/ik2_qwen4_layer.cuh) instantiated n_layers times, plus the two things a layer does
// not have: the EMBEDDING that starts the sequence and the HEAD that ends it.
//
// WHAT THE LOADER DOES, and why it is not a copy.  The file's weights are of four kinds, and each needs its
// own trip to the device:
//   * the quantized dense matrices (attn_qkv, the QSA's attn_q/k/v, the shared expert's three) are DEQUANTIZED
//     to FP16 here, once, at load time - the same `k::decode_f16` the dense layers use;
//   * the BF16 ones (ssm_alpha, ssm_beta, the router, the indexer's two) are copied as BITS: they are read by
//     a GEMV that takes a BF16 weight over an F32 activation, and re-rounding them to FP16 would change the
//     arithmetic;
//   * the F32 ones (the norms, the conv's kernel, the dt bias, the decay) are copied verbatim;
//   * the ROUTED EXPERTS are not loaded at all: they stay in the file's own bytes and are brought over one
//     expert at a time, when the router picks them (src/ik2/ik2_qwen4_experts.cuh).  Loading them would be
//     38 GB of FP16 for a model that does not fit in VRAM.
//
// THE STATES ARE NOT THE LAYER'S.  The GDN layers' recurrent state and the QSA layers' KV cache outlive the
// layer, and they are what a conversation is: `reset()` starts a new sequence from zero and nothing else does.
//
// THE HEAD is the last thing a token goes through: the final RMS norm and the output matrix.  The logits are
// n_vocab wide - 248320 floats for Qwen4-35B-A3B - and the caller takes them from `m.logits`.

#include <cstdint>

typedef struct cublasContext* cublasHandle_t;
#include <string>
#include <vector>

#include "ik2_qwen4_batch.cuh"
#include "ik2_qwen4_bind.cuh"
#include "ik2_qwen4_layer.cuh"
#include "ik2_qwen4_state.cuh"

#pragma once

namespace ik2::qwen4 {

/// What the loader needs to know beyond the file.
struct LoadOptions {
    /// The KV cache's capacity, in cells (a cell is one token's K and V).  The QSA layers' caches are sized
    /// by it, and it is the model's context length: a token at position p occupies cell p.
    int64_t max_cells = 4096;
};

/// One layer's device-side weights and its state.
struct Qwen4Layer {
    LayerWeights w;
    GdnState gdn;         ///< the recurrent state (a GDN layer's)
    QsaLayerState qsa;    ///< the KV cache and the indexer's state (a QSA layer's)
    // the snapshot of the indexer's state, for a speculative batch (a QSA layer's)
    void* snap = nullptr;
    uint64_t snap_bytes = 0;
    int64_t snap_n_bid = 0;   ///< el n_bid que guardó el snapshot: las filas poolables de la copia están alrededor de él
    // the device allocations this layer owns, so they can be released
    std::vector<void*> owned;
};

/// The whole model on the device.
struct Qwen4Model {
    Geometry g;
    std::vector<Qwen4Layer> layers;
    // the head
    float* out_norm = nullptr;   ///< [n_embd] the final RMS norm's weight
    uint16_t* head = nullptr;    ///< [n_vocab, n_embd] the output matrix, FP16
    // ---- la residual conectora (hyper-connections), sólo cuando g.hc > 0 y el archivo las trae
    float* R = nullptr;          ///< (hc, n_embd) la pila residual: stream c empieza en c*n_embd
    float* out_hc_norm = nullptr;   ///< [hc_dim] el gamma del mixer final, F32 como (1 + w)
    const uint16_t* out_hc_down = nullptr;   ///< [hc_dim, hc_lr] GGUF, BF16 bits
    const uint16_t* out_hc_up = nullptr;     ///< [hc_lr, hc_dim] GGUF, BF16 bits
    // the embedding: the file's bytes, read on the host (one row at a time)
    const uint8_t* embd = nullptr;
    uint32_t embd_type = 0;
    int64_t embd_row_bytes = 0;
    // the sequence's buffers
    float* h = nullptr;          ///< [n_embd] the residual stream
    uint16_t* h16 = nullptr;     ///< [n_embd] its FP16 image
    float* logits = nullptr;     ///< [n_vocab]
    // ---- el lote: los buffers del forward en lote (el verificador del drafter)
    BatchScratch batch;          ///< el scratch del lote, tallado una vez
    int64_t qsa_max_cells = 0;  ///< la caché de la QSA, en celdas (el scratch del lote la usa)
    int64_t qsa_cap = 0;         ///< la anchura máxima de la selección de la QSA
    float* logits_batch = nullptr;  ///< (kBatchMax, n_vocab) los logits de cada fila del lote
    // the scratch (one layer's worth: the layers run in turn, so one scratch serves them all)
    LayerScratch scratch;
    // the GDN layers' recurrent state, one arena for all of them
    void* state_arena = nullptr;
    void* state_shadow = nullptr;  ///< la copia del arena que usa el snapshot de una ronda especulativa
    // ---- los taps del drafter DFlash2: la media de las hc streams de R en las capas que el pack declara.
    // Una fila por posicion: [cap][n_taps][n_embd].  Vacio si el modelo no trae la residual conectora.
    float* taps = nullptr;          ///< (cap, n_taps, n_embd) los taps de cada posicion
    int64_t taps_cap = 0;           ///< las posiciones que caben
    int n_taps = 0;                 ///< los taps por posicion (las capas del pack)
    std::vector<int> tap_slot;      ///< por capa: su slot de tap (-1 si la capa no es un tap)
    // ---- el pool de los expertos ruteados en VRAM: sin el, cada token copia sus expertos del fichero
    // mapeado por PCIe.  Vacio cuando no cabe (o cuando el entorno lo desactiva).
    ExpertPool pool;
    void* pool_base = nullptr;   ///< la reserva del pool (n_slots * slot_bytes)
    // the device's matrix-product handle: the layers' projections and the head both need one, and it is the
    // model's because the layers run in turn
    cublasHandle_t blas = nullptr;
    uint64_t state_arena_bytes = 0;
    // the allocations this model owns
    std::vector<void*> owned;
};

/// Loads the model: the weights, the states and the scratch.
///
/// Returns false and fills `err` naming what was wrong - a missing tensor, a shape the binding rejects, a type
/// the dequantizer does not know, or a weight that does not fit in VRAM.
bool qwen4_load(const TensorSource& src, const Geometry& g, const LoadOptions& opt, Qwen4Model& m, std::string& err);

/// Releases every allocation the model owns.
void qwen4_free(Qwen4Model& m);

/// Turns on the drafter's taps: the layers whose residual stack the drafter reads (the pack's `taps`).
/// The model allocates one row of `n_taps` vectors per position (up to `cap` positions) and records
/// them as the decode goes.  Needs the gated residual (g.hc > 0): without it there are no streams to
/// average.  Returns false and fills `err` when the geometry does not allow it.
bool qwen4_set_taps(Qwen4Model& m, const std::vector<int>& layers, int64_t cap, std::string& err);

/// Starts a new sequence: the recurrent states and the KV cache back to zero.
///
/// This is the ONLY thing that starts a sequence.  A model that is not reset between two conversations
/// carries the first one's state into the second - and answers, and is wrong.
void qwen4_reset(Qwen4Model& m, void* stream);

/// Runs one token and leaves its logits in `m.logits`.
///
/// `pos` is the token's position in the sequence (it is the cell the token occupies in the QSA layers'
/// caches), and it must be the position the sequence has reached: the caches are indexed by it.
void qwen4_decode(Qwen4Model& m, int token, int64_t pos, void* stream);

/// Runs a CHUNK of tokens and leaves their logits in `m.logits_batch`.
///
/// The chunk is a SEQUENCE, not a set: the tokens occupy the positions `pos0`, `pos0 + 1`, ... and the
/// GDN's recurrence and the QSA's cache advance across it.  `m.logits_batch` is (B, n_vocab) row-major, so
/// row t is the logits of the token at position `pos0 + t`.
///
/// This is what the speculative decoder needs: the target scores B drafted tokens in ONE pass, so the
/// dense weights are read once for the whole chunk instead of once per token.
void qwen4_decode_batch(Qwen4Model& m, const int* tokens, int B, int64_t pos0, void* stream);

/// The logits of a batched forward: (B, n_vocab), row-major.
inline const float* qwen4_batch_logits(const Qwen4Model& m, int t) {
    return m.logits_batch + (size_t) t * (size_t) m.g.n_vocab;
}

/// A COPY of the sequence's state, taken before a speculative batch.
///
/// WHAT A SPECULATIVE BATCH TOUCHES, and what has to come back if the batch is not fully accepted:
///
///   * the GDN layers' recurrent states and the conv's histories - the whole arena, one copy;
///   * each QSA layer's step (the token count), its indexer's raw tail, and the pooled blocks the batch
///     could have completed.  The KV cache itself does NOT need a copy: its cells are positional, the
///     rejected ones are overwritten by the tokens that follow, and nothing reads a cell beyond the
///     current position.
///
/// The snapshot is a COPY, not a journal: the batch is run and then either kept (all accepted) or undone
/// (a partial acceptance) and re-run with the accepted tokens only.
bool qwen4_snapshot(Qwen4Model& m, void* stream);

/// Puts the state back where `qwen4_snapshot` found it.
void qwen4_restore(Qwen4Model& m, void* stream);

}  // namespace ik2::qwen4
