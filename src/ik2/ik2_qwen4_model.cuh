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

#if defined(__HIP_PLATFORM_AMD__)
#include <cublas_v2.h>
#else
typedef struct cublasContext* cublasHandle_t;
#endif


#include <string>
#include <vector>

#include "ik2_head_proj.hpp"
#include "ik2_qwen4_batch.cuh"
#include "ik2_qwen4_bind.cuh"
#include "ik2_qwen4_experts.cuh"
#include "ik2_qwen4_guard.hpp"
#include "ik2_qwen4_layer.cuh"
#include "ik2_qwen4_ple_table.hpp"
#include "ik2_qwen4_state.cuh"

#pragma once

namespace ik2::qwen4 {

/// CUANTOS tokens propone la cadena del bloque MTP.  Cada paso es UNA capa (la del bloque), asi que la
/// cadena es barata para el target, pero cada paso son las experts de una capa.
constexpr int kMtpDepth = 4;

/// What the loader needs to know beyond the file.
struct LoadOptions {
    /// The KV cache's capacity, in cells (a cell is one token's K and V).  The QSA layers' caches are sized
    /// by it, and it is the model's context length: a token at position p occupies cell p.
    int64_t max_cells = 4096;

    /// How many tokens one batched forward carries.  The drafter needs eight (its proposals plus the
    /// anchor); the PREFILL wants more, because a prompt of five hundred tokens goes through in sixty
    /// chunks instead of five hundred steps.
    ///
    /// The scratch is carved for it, and it is the limit of `qwen4_decode_batch`.  The scratch grows with
    /// it (the QSA's gathered cells are the biggest part), so the default is a compromise: enough chunks
    /// to matter, little enough to fit next to the weights on a 24 GiB card.
    int64_t batch_size = 32;

    /// Whether the head is DEQUANTIZED WHOLE (FP16, 970 MiB resident for Qwen4-35B-A3B) instead of kept
    /// quantized and projected in strips (398 MiB resident + a 16 MiB strip).  The strip path needs the
    /// head's row width to be a whole number of blocks; when it is not, this is the only way.
    bool head_fp16 = false;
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
    // LA INSTANTANEA DE LA CONVERSACION: una copia aparte del estado del indexer, para el camino --serve.
    // La de arriba es de la ronda especulativa, y esa ronda ocurre DURANTE la generacion: si las dos
    // compartieran el buffer, la ronda la pisaria y la peticion siguiente no tendriaestado que reusing.
    void* conv_snap = nullptr;
    int64_t conv_snap_n_bid = 0;
    // the device allocations this layer owns, so they can be released
    std::vector<void*> owned;
};

/// The MTP BLOCK's own weights: the `nextn.*` tensors, the ones the in-file tail brings.
///
/// The block is a full-attention layer whose INPUT is the join of the next token's embedding and the
/// previous token's residual stack, and whose HEAD is its own mixer over the stack.
///
///   eh_proj      [n_embd][2*n_embd]  FP16: the projection of [enorm(e) ; hnorm(h)] per stream
///   enorm        [n_embd]            F32: the embedding's norm gamma
///   hnorm        [hc_dim]            F32: the residual stack's norm gamma, one per stream ([hc][n_embd])
///   hc_head_norm [hc_dim]            F32: the head mixer's norm gamma
///   hc_head_down [hc_dim][hc_lr]     BF16 bits: the head mixer's down projection
///   hc_head_up   [hc_lr][hc_dim]     BF16 bits: the head mixer's up projection
struct MtpBlockWeights {
    const uint16_t* eh_proj = nullptr;
    const float* enorm = nullptr;
    const float* hnorm = nullptr;
    const float* hc_head_norm = nullptr;
    const uint16_t* hc_head_down = nullptr;
    const uint16_t* hc_head_up = nullptr;
    bool valid() const { return eh_proj && enorm && hnorm && hc_head_norm && hc_head_down && hc_head_up; }
};

/// El bloque PLE: la capa que mezcla las filas de la tabla n-gram en la pila residual.
///
/// El bloque es una LECTURA EXTRA de la pila, no una mitad mas de la capa: al principio de la capa que la
/// metadata declara (`ple.layers`), la pila se actualiza con `hidden + gated + silu(conv)`.  La conv tiene
/// su propia historia (las filas normalizadas de los tokens anteriores), y el hash tiene su propia ventana
/// (los dos predecesores del token).
struct PleState {
    bool enabled = false;         ///< el fichero trae el bloque Y hay una tabla que leer
    // los pesos (en el device)
    const uint16_t* key_bf16 = nullptr;    ///< [n_embd, hc_dim] BF16 bits
    const uint16_t* value_bf16 = nullptr;  ///< [n_embd, n_embd] BF16 bits
    const float* norm_key = nullptr;       ///< [hc_dim] F32
    const float* norm_query = nullptr;     ///< [hc_dim] F32
    const float* norm_conv = nullptr;      ///< [hc_dim] F32
    const uint16_t* conv1d = nullptr;      ///< [kern, hc_dim] bits F16 o BF16
    bool conv1d_is_bf16 = false;           ///< cuales de los dos es
    // el estado
    float* history = nullptr;    ///< (n_hist, hc_dim) la historia de la conv, ROW-FASTEST: hist[row + n_hist*c]
    float* rows = nullptr;       ///< (n_embd) las filas recogidas de la tabla (16 cabezas x head_dim)
    float* rows_host = nullptr;  ///< (n_embd) su copia de host (la tabla se lee en host)
    float* normalized = nullptr; ///< (hc_dim) la fila normalizada de este token: la conv la consume
    void* scratch = nullptr;     ///< el workspace del bloque
    uint64_t scratch_bytes = 0;
    // la tabla (en el host: el fichero mapeado, 0 VRAM)
    PleTable table;
    // la ventana del hash: los dos predecesores, el mas antiguo primero
    int32_t prev[2] = {-1, -1};
    // LA INSTANTANEA DE LA CONVERSACION (el camino --serve): la historia de la conv y la ventana del
    // hash, aparte de la copia de la ronda especulativa.  Sin esta copia, la peticion que sigue a otra
    // no podria volver al final del prompt anterior.
    void* conv_history = nullptr;
    int32_t conv_prev[2] = {-1, -1};
    // ---- el estado de una ronda especulativa, para devolver el bloque atras
    // El lote del PLE avanza la historia de la conv y la ventana del hash UNA VEZ POR TOKEN (B de las dos).
    // Una ronda rechazada dejaria el bloque avanzando B pasos sin haberlo hecho el modelo, y los tokens
    // siguientes se calcularian con una conv sobre filas que no existen.  Esas dos cosas viven aparte del
    // arena recurrente (la copia de `qwen4_snapshot`), asi que tienen su propia copia.
    float* history_shadow = nullptr;   ///< (n_hist, hc_dim) la historia antes de la ronda
    int32_t prev_shadow[2] = {-1, -1};  ///< la ventana del hash antes de la ronda
};

struct Qwen4Model {
    Geometry g;
    std::vector<Qwen4Layer> layers;
    // the head
    float* out_norm = nullptr;   ///< [n_embd] the final RMS norm's weight
    uint16_t* head = nullptr;    ///< [n_vocab, n_embd] the output matrix, FP16 (null in the chunked path)
    // The head in its QUANTIZED form: the file carries it in Q6_K (398 MiB for Qwen4-35B-A3B) and the
    // chunked projection dequantizes a strip of rows at a time, so the head costs its file size instead of
    // its dequantized size (970 MiB).  `head_row_bytes` is the size of one row of blocks, which is what
    // makes a strip's offset land on a block boundary.
    const uint8_t* head_q = nullptr;
    int head_type = 0;
    int64_t head_row_bytes = 0;
    uint16_t* head_strip = nullptr;
    int64_t head_strip_rows = 0;
    /// The head, in the form it is in: whole in FP16, or quantized with its strip.
    head::Head head_view() const {
        head::Head h;
        h.fp16 = head;
        h.quant = head_q;
        h.type = head_type;
        h.rows = g.n_vocab;
        h.width = g.n_embd;
        h.row_bytes = head_row_bytes;
        h.strip = head_strip;
        h.strip_rows = head_strip_rows;
        return h;
    }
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
    float* logits_batch = nullptr;  ///< (batch_size, n_vocab) los logits de cada fila del lote
    int64_t batch_size = 0;      ///< los tokens que un lote lleva (el scratch está tallado para esto)
    float* last_logits = nullptr;  ///< (n_vocab) los logits de la ÚLTIMA fila del lote: los del prompt
    // ---- EL GUARDIAN DE LOS LOGITS: el sesgo por token y el veto del bloque de pensamiento.
    //
    // `bias` es el sesgo del HOST (la fuente); `bias_dev` su imagen en el dispositivo, que es la que
    // kernel lee.  `think` lleva el estado del bloque de pensamiento: mientras esta abierto, los tokens de
    // parada estan vetados (su sesgo pasa a -infinito) y el modelo no se corta a mitad del razonamiento.
    //
    // El veto se SUBE al dispositivo cuando el estado cambia, no en cada token: el sesgo son 248320 floats
    // y subirlos en cada token seria una copia de 1 MiB por token.
    LogitBias bias;              ///< el sesgo del host
    float* bias_dev = nullptr;   ///< (n_vocab) su imagen en el dispositivo
    ThinkGuard think;            ///< el estado del bloque de pensamiento
    std::vector<int32_t> stop_ids;  ///< los ids que paran la generacion (el EOS y los de parada)
    bool guard_dirty = false;    ///< el sesgo del dispositivo no esta al dia (el veto cambio)
    // the scratch (one layer's worth: the layers run in turn, so one scratch serves them all)
    LayerScratch scratch;
    // the GDN layers' recurrent state, one arena for all of them
    void* state_arena = nullptr;
    void* state_shadow = nullptr;  ///< la copia del arena que usa el snapshot de una ronda especulativa
    void* conv_arena = nullptr;    ///< la copia del arena para la cache de conversaciones (--serve)
    void* conv_r = nullptr;        ///< idem, para la pila residual
    float* R_shadow = nullptr;     ///< la copia de la pila residual (el drafter MTP la relee tras el rollback)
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
    // ---- el bloque MTP: la cola del fichero (nextn_predict_layers).  Es una CAPA MAS (de atencion
    // completa) con sus propios pesos y su propio estado: la KV y el indexer son suyos, no los del
    // tronco, porque el drafter corre su propia secuencia.
    // ---- el bloque PLE: la lectura extra de la pila residual (ple.layers).  Vacio si el fichero no lo trae
    // o si no hay tabla: sin tabla el PLE no puede gathered nada y no hace falta.
    PleState ple;
    Qwen4Layer mtp;             ///< la capa del bloque MTP
    MtpBlockWeights mtp_w;      ///< sus pesos propios (los nextn.*)
    bool has_mtp = false;       ///< el fichero trae el bloque
    float* mtp_R = nullptr;     ///< (hc, n_embd) la pila residual del bloque (F32: lo que el mixer lee)
    float* mtp_h = nullptr;     ///< (n_embd) la activacion del bloque (la entrada del mixer de cabeza)
    uint16_t* mtp_h16 = nullptr;///< (n_embd) su imagen FP16
    uint16_t* mtp_concat = nullptr;///< (hc, 2*n_embd) el [enorm(e) ; hnorm(h)] de cada stream, en FP16
    float* mtp_tmp = nullptr;   ///< (n_embd) el temporal de la norma de la embedding
    uint16_t* mtp_hnorm16 = nullptr;///< (hc, n_embd) el h_norm de cada stream, en FP16
    float* mtp_logits = nullptr;///< (n_vocab) los logits de la propuesta
    float* mtp_host = nullptr;   ///< (n_embd) el buffer de host FIJADO de la embedding (la fila se lee en host)
    int32_t* mtp_tokens = nullptr;///< (kMtpDepth) los tokens que la cadena propone (en el device)
    int64_t mtp_pos = 0;         ///< la posicion del bloque MTP: su propia secuencia
    int64_t mtp_pos_shadow = 0;  ///< su posicion en el snapshot: un round rechazado devuelve el bloque atras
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

/// EL GUARDIAN DE LOS LOGITS, DESDE FUERA.
///
/// El sesgo se aplica DESPUES de la cabeza y ANTES del muestreo, en los logits de cada fila.
///
/// `qwen4_set_logit_bias` parsea el texto del sesgo ("id:valor, id:valor"; un valor por debajo del veto
/// banea el token) y lo deja listo para el siguiente token.
bool qwen4_set_logit_bias(Qwen4Model& m, const std::string& text, std::string& err);

/// Los ids que paran la generacion (el EOS y los de parada).  Mientras el bloque de pensamiento esta
/// abierto, estos ids estan vetados.
void qwen4_set_stop_ids(Qwen4Model& m, const std::vector<int32_t>& ids);

/// Le pasa al guardian el texto recien generado.  Devuelve true si el estado del bloque cambio (y entonces
/// el veto hay que volver a subir al dispositivo, que hace el propio modelo al siguiente token).
bool qwen4_guard_feed(Qwen4Model& m, const std::string& text);

/// Si el bloque de pensamiento esta abierto ahora mismo.
bool qwen4_thinking(const Qwen4Model& m);

/// Opens the PLE's n-gram table and turns the block on.  The table is a GGUF with one tensor
/// (`per_layer_token_embd.weight`), it is mmapped (so it costs 0 VRAM and only the touched pages of RAM),
/// and WITHOUT IT the block contributes nothing: the model runs exactly as it did before.
///
/// False and a message if the file is not a table.
bool qwen4_ple_open(Qwen4Model& m, const std::string& path, std::string& err);

/// The MTP BLOCK's proposal: the token it predicts for the position AFTER the target's last one.
///
/// `token` is the token that follows the target's last (the one to predict), and the block reads the
/// target's residual stack as the "previous hidden".  The logits land in `m.mtp_logits` (the model's
/// buffer, n_vocab floats).
///
/// `stack` is that residual stack ([hc][n_embd] F32): null means the target's own `m.R` (the state its
/// last decode left).  Passing it explicitly is what lets the drafter process the tokens of a round it
/// has just verified: the batch leaves each accepted position's stack in `m.batch.R`.
///
/// The block is a DRAFTER: one token ahead.  A chain of them would be a chain of blocks, and the file has
/// one.
void qwen4_mtp_propose(Qwen4Model& m, int token, const float* stack, void* stream);

/// LA CADENA del bloque MTP: `depth` tokens propuestos, uno por paso del bloque.
///
/// The block chains on ITSELF: the stack it leaves is the next step's `h` (the upstream says so), so one
/// layer (the block's) drafts several tokens and the target verifies them in one pass.
///
/// `target_stack` is the target's residual stack at the position of `token` (the first step reads it; the
/// rest read the block's own).  `out` is the device buffer of the proposed tokens (at least `depth` ints).
void qwen4_mtp_chain(Qwen4Model& m, int token, const float* target_stack, int depth, int32_t* out,
                     void* stream);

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

/// The same, but only the LAST row's logits are computed: they land in `m.last_logits`.
///
/// This is the prefill's mode: of a chunk of B tokens only the last one predicts anything, and the head is
/// the largest matrix in the model.
void qwen4_decode_batch_last(Qwen4Model& m, const int* tokens, int B, int64_t pos0, void* stream);

/// The progress of a prompt: called after each chunk has been read, with the tokens read so far and the
/// whole chunk's length.  WHY IT EXISTS: a long prompt (tens of seconds on a big model) says nothing while
/// it runs, and serve/server.py - the billion-context path - waits 10 s for the engine's lines.  The PP
/// lines are what keeps that wait from expiring and what fills its prompt-progress display.
typedef void (*PrefillProgress)(int64_t done, int64_t total, void* ctx);

/// Runs a PROMPT: a whole sequence of tokens, in chunks of `m.batch_size`.
///
/// The prompt is the one place where the tokens are NOT speculative: they all get committed.  So the
/// batched forward is used, but the chunk is walked to the end and the state is left as a token-by-token
/// run would leave it.
///
/// The LOGITS are computed for the LAST row only (the prompt's last token is the one that predicts what
/// comes next); they land in `m.last_logits`.  Computing all the rows would cost B x n_vocab floats for
/// nothing.
///
/// Returns the number of tokens actually processed: the prompt can be longer than the KV cache's cells,
/// and the part that does not fit is dropped (the caller decides whether that is an error).
///
/// `on`/`ctx` are the progress callback and its context, both optional: the CLI path does not report.
int64_t qwen4_prefill(Qwen4Model& m, const int* tokens, int64_t n_tokens, int64_t pos0, void* stream,
                      PrefillProgress on = nullptr, void* ctx = nullptr);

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

/// LA INSTANTANEA DE LA CONVERSACION (el camino --serve): como `qwen4_snapshot`, pero en buffers aparte.
/// La de `qwen4_snapshot` es de la ronda especulativa, que ocurre durante la generacion: sin una copia
/// aparte, al final de la peticion el estado guardado seria el del final de la generacion y no el del
/// final del prompt, que es lo que la peticion siguiente puede reusar.
void qwen4_conv_snapshot(Qwen4Model& m, void* stream);
/// Puts the state back where `qwen4_conv_snapshot` found it.
void qwen4_conv_restore(Qwen4Model& m, void* stream);

/// Puts the state back where `qwen4_snapshot` found it.
void qwen4_restore(Qwen4Model& m, void* stream);

/// THE MTP BLOCK'S OWN SNAPSHOT.  The block runs its own sequence, so its rewind is separate from the
/// target's: the chain runs twice per round (proposing `depth` tokens, then `n+1` after the rollback) and
/// the block has to be back exactly where it started between the two.
void qwen4_mtp_snapshot(Qwen4Model& m, void* stream);
void qwen4_mtp_restore(Qwen4Model& m, void* stream);

}  // namespace ik2::qwen4
