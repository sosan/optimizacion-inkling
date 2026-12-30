// src/ik2/ik2_qwen4_model.cu - the qwen4exp model: the weights on the device, the states and the sequence.
#include "ik2_qwen4_model.cuh"
#include "ik2_qwen4_guard.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "ik2_head_proj.hpp"
#include "ik2_kernels.cuh"
#include "ik2_qwen4_load_host.hpp"
#include "ik2_qwen4_ple.cuh"
#include "ik2_qwen4_proj_ref.cuh"
#include "strata/core/layout.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/stage.hpp"
#include "strata/kernels/rope.hpp"

namespace ik2::qwen4 {

/// EL GUARDIAN DE LOS LOGITS, EN EL MODELO.
///
/// `guard_sync` sube el sesgo al dispositivo, con el veto del bloque de pensamiento aplicado encima del
/// sesgo del usuario.  `guard_apply` lo suma a los logits, DESPUES de la cabeza.
///
/// POR QUE DOS PASOS.  El sesgo son 248320 floats (casi 1 MiB): subirlo en cada token seria una copia de
/// 1 MiB por token, que es mas caro que el propio veto.  Asi que el veto se sube SOLO cuando el estado
/// del bloque cambia (que pasa una vez por bloque de pensamiento), y `guard_apply` solo suma.
void guard_sync(Qwen4Model& m, void* stream) {
    if (m.guard_dirty && m.bias_dev && m.g.n_vocab > 0) {
        // el sesgo del usuario, y encima el veto: mientras el bloque de pensamiento esta abierto, los
        // tokens de parada no pueden salir.
        std::vector<float> v = m.bias.values;
        if (v.size() != (size_t) m.g.n_vocab) v.assign((size_t) m.g.n_vocab, 0.0f);
        if (m.think.thinking) {
            for (int32_t id : m.stop_ids) {
                if (id >= 0 && (size_t) id < v.size()) v[(size_t) id] = kLogitBan;
            }
        }
        cudaMemcpyAsync(m.bias_dev, v.data(), (size_t) m.g.n_vocab * 4, cudaMemcpyHostToDevice,
                        (cudaStream_t) stream);
        m.guard_dirty = false;
    }
}

/// Sums the bias into the logits.  `rows` rows of `n_vocab` each.
void guard_apply(Qwen4Model& m, float* logits, int rows, void* stream) {
    if (!m.bias_dev || m.g.n_vocab <= 0 || rows <= 0 || !logits) return;
    guard_sync(m, stream);
    guard_add_bias(m.bias_dev, (int) m.g.n_vocab, logits, rows, (int64_t) m.g.n_vocab, stream);
}

namespace {

/// Pinned host memory the DEVICE can also read, for the buffers that are uploaded every token.
///
/// cudaHostAlloc first; a driver that refuses it (WSL2 caps the mapped budget, and the engine has the same
/// comment for the same reason) gets ordinary pinned memory that is then registered.  A caller that cannot
/// get either is handed an error rather than a null pointer it would later write through.
cudaError_t mapped_alloc(void** out, uint64_t bytes) {
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    if (!bytes) return cudaSuccess;
    void* p = nullptr;
    cudaError_t e = cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (e == cudaSuccess) {
        *out = p;
        return cudaSuccess;
    }
    e = cudaHostAlloc(&p, bytes, cudaHostAllocPortable);
    if (e == cudaSuccess) {
        if (cudaHostRegister(p, bytes, cudaHostRegisterMapped) != cudaSuccess) {
            cudaFreeHost(p);
            return e;
        }
        *out = p;
    }
    return e;
}

/// Los bytes que el snapshot del indexer de una capa QSA necesita: el paso, la cola cruda y las filas
/// poolables que un lote puede haber completado.
static uint64_t qsa_snap_bytes(const Geometry& g, int64_t batch_size) {
    const int64_t blocks = (batch_size + g.idx_block - 1) / g.idx_block + 2;
    return strata::kernels::qsa_step_bytes() +
           (uint64_t) (g.idx_block - 1) * (uint64_t) g.idx_key_dim * 4 +
           (uint64_t) blocks * (uint64_t) g.idx_key_dim * 4;
}

/// The bytes one tensor holds in the file, from its type.
///
/// The same arithmetic ik2's `load_mat` does: a quantized tensor is a run of blocks, so its size is
/// (elements / block values) * block bytes.  A plain F16 or F32 tensor is its elements * 2 or 4.
bool tensor_bytes_of(const TensorView& t, uint64_t& out) {
    const uint64_t n = t.elements();
    switch (t.type) {
        case 0:   // F32
            out = n * 4;
            return true;
        case 1:   // F16
        case 30:  // BF16
            out = n * 2;
            return true;
        default: {
            int elems = 0, bytes = 0;
            if (!strata::block_geometry(t.type, elems, bytes)) return false;
            if (elems <= 0 || n % (uint64_t) elems) return false;
            out = n / (uint64_t) elems * (uint64_t) bytes;
            return true;
        }
    }
}

/// Copies a tensor's bytes to the device through one staging buffer, and reads it in the form its consumer wants.
///
/// The staging buffer is the load's whole cost: 41 layers times ~9 tensors is 371 copies, and they can all go
/// through one buffer rather than 371 allocations.
struct Loader {
    uint8_t* stage = nullptr;
    uint64_t stage_bytes = 0;

    uint8_t* upload(const TensorView& t, uint64_t bytes, std::string& err) {
        if (!t.data) {
            err = "the tensor has no bytes";
            return nullptr;
        }
        if (bytes > stage_bytes) {
            if (stage) cudaFree(stage);
            stage = nullptr;
            stage_bytes = 0;
            if (cudaMalloc(&stage, bytes) != cudaSuccess) {
                err = "the staging buffer of " + std::to_string(bytes) + " bytes could not be allocated";
                return nullptr;
            }
            stage_bytes = bytes;
        }
        if (cudaMemcpy(stage, t.data, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "the tensor's bytes could not be copied to the device";
            return nullptr;
        }
        return stage;
    }

    /// THE FLOATS OF A TENSOR THE HOST CAN READ, whatever form it has in the file: F32 as it lies, F16 widened,
    /// or one of the block types through the dequantizer.
    ///
    /// F32 IS NOT A BLOCK TYPE, so `k::block_values(F32)` answers 0 - "a type I do not know" - and
    /// `k::decode_value` answers 0.0f for it.  A file whose small vectors are F32 (the GSQ-RCO pack's router
    /// biases and norms are) therefore cannot go through the dequantizer at all: the check below would reject
    /// it, and skipping the check would have loaded ZEROS, which reads as a plausible model and generates
    /// garbage.  That is why this exists instead of a `block_values` test at each call site.
    static bool host_floats(const TensorView& t, uint64_t n, std::vector<float>& f32) {
        f32.resize((size_t) n);
        if (host_widen(t.type, t.data, n, f32.data())) return true;   // F32 / F16 / BF16
        const int bv = k::block_values((int) t.type);
        if (bv <= 0 || n % (uint64_t) bv) return false;
        k::decode_host((int) t.type, t.data, (size_t) n, f32.data());
        return true;
    }

    /// `floats` as the bits of `to` (kTypeBF16 or kTypeF16), round to nearest even - the form the mixer, the
    /// router and the PLE's conv read.
    static void bits_of(const std::vector<float>& floats, uint32_t to, std::vector<uint16_t>& bits) {
        bits.resize(floats.size());
        for (size_t i = 0; i < floats.size(); ++i)
            bits[i] = to == kTypeF16 ? proj_ref::float_to_half(floats[i]) : proj_ref::float_to_bf16(floats[i]);
    }

    /// The four forms the binding's `Read` names, and the difference between them is the difference between
    /// reading a BF16 vector as F32 (which walks twice its length inside a 4.5 GiB arena without faulting)
    /// and reading it right.
    void* read(const TensorView& t, Read how, uint64_t n_out, uint64_t n_in, std::string& err) {
        const uint64_t n = n_out * n_in;
        uint64_t bytes = 0;
        if (!tensor_bytes_of(t, bytes)) {
            err = "the tensor's type " + std::to_string(t.type) + " has no block geometry";
            return nullptr;
        }
        void* out = nullptr;
        if (how == Read::kMatBF16 || how == Read::kVecBF16) {
            // the bits, verbatim: a BF16 weight is read by a GEMV that takes it as 2 B/elem over an F32
            // activation, and re-rounding it to FP16 would change the arithmetic
            if (cudaMalloc(&out, n * 2) != cudaSuccess) {
                err = "the device could not hold " + std::to_string(n * 2) + " bytes for a BF16 tensor";
                return nullptr;
            }
            // UN TENSOR CUANTIZADO: los GGUF de GSQ-RCO traen los hc_* del tronco en Q8_0 y la cabeza del
            // bloque MTP en Q4_K.  Se dequantizan en el HOST, una vez, al load (el mismo `decode_host` que
            // usa la ruta F16), y se guardan en bits BF16 - la forma que el mixer lee.
            if (t.type != kTypeBF16) {
                if (t.type == kTypeF16) {
                    // F16 tiene 10 bits de mantisa y BF16 7: convertirla perderia tres bits en silencio.  El
                    // bind ya la rechaza (`bf16_convertible`), y esto lo dice igual, para que el load no
                    // acepte lo que `--check` rechaza.
                    err = "the tensor is F16, and the kernels read it as BF16 (F16 would lose mantissa bits)";
                    cudaFree(out);
                    return nullptr;
                }
                // cualquier forma que el host sepa leer (F32 o un cuantizado) se pasa a bits BF16,
                // redondeando al mas cercano par.  Q8_0, cuyo dequantizado tiene 8 bits de mantisa, sale
                // igual que con un truncamiento; los demas tipos necesitan el redondeo.
                std::vector<float> f32;
                if (!host_floats(t, n, f32)) {
                    err = "the tensor's type " + std::to_string(t.type) + " cannot be read on the host (" +
                          std::to_string(n) + " values)";
                    cudaFree(out);
                    return nullptr;
                }
                std::vector<uint16_t> bits;
                bits_of(f32, kTypeBF16, bits);
                if (cudaMemcpy(out, bits.data(), (size_t) n * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
                    cudaFree(out);
                    return nullptr;
                }
                return out;
            }
            const uint8_t* p = upload(t, bytes, err);
            if (!p || cudaMemcpy(out, p, n * 2, cudaMemcpyDeviceToDevice) != cudaSuccess) {
                if (out) cudaFree(out);
                return nullptr;
            }
            return out;
        }
        if (how == Read::kMatHalf) {
            // Bits de media, TAL CUAL: F16 o BF16.  El consumidor pregunta cual (el conv del PLE lee los dos
            // distinto), y convertir entre ellos seria un redondeo que la referencia no hace.
            if (cudaMalloc(&out, n * 2) != cudaSuccess) {
                err = "the device could not hold " + std::to_string(n * 2) + " bytes for a half tensor";
                return nullptr;
            }
            if (t.type == 1 || t.type == kTypeBF16) {
                // `t.data` points into the MMAP of the GGUF: it is HOST memory.  Copying it as
                // DeviceToDevice reads from a pointer the driver does not own; the copy fails and the
                // caller reports a generic "the PLE block: its weights could not be read".  The two
                // branches below copy the same pointer as HostToDevice.
                if (cudaMemcpy(out, t.data, n * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "the tensor's bytes could not be copied to the device";
                    cudaFree(out);
                    return nullptr;
                }
                return out;
            }
            // F32 o un cuantizado: se pasa por el host y se guardan bits BF16 (como hace kMatBF16)
            std::vector<float> f32;
            if (!host_floats(t, n, f32)) {
                err = "the tensor's type " + std::to_string(t.type) + " cannot be read on the host (" +
                      std::to_string(n) + " values)";
                cudaFree(out);
                return nullptr;
            }
            std::vector<uint16_t> bits;
            bits_of(f32, kTypeBF16, bits);
            if (cudaMemcpy(out, bits.data(), (size_t) n * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaFree(out);
                return nullptr;
            }
            return out;
        }
        if (how == Read::kMatF32 || how == Read::kVecF32) {
            if (cudaMalloc(&out, n * 4) != cudaSuccess) return nullptr;
            if (cudaMemcpy(out, t.data, n * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaFree(out);
                return nullptr;
            }
            return out;
        }
        // kMatF16: a plain F16 tensor is copied, anything else (F32, BF16, a quantized block type) is
        // converted here, once, at load time, to F16 bits.  `decode_f16` would answer 0 for F32 and for
        // BF16 - neither is a block type - so this goes through host_floats like the BF16 branch.
        if (cudaMalloc(&out, n * 2) != cudaSuccess) return nullptr;
        if (t.type == 1) {
            if (cudaMemcpy(out, t.data, n * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaFree(out);
                return nullptr;
            }
            return out;
        }
        {
            std::vector<float> f32;
            if (!host_floats(t, n, f32)) {
                err = "the tensor's type " + std::to_string(t.type) + " cannot be read on the host (" +
                      std::to_string(n) + " values)";
                cudaFree(out);
                return nullptr;
            }
            std::vector<uint16_t> bits;
            bits_of(f32, kTypeF16, bits);
            if (cudaMemcpy(out, bits.data(), (size_t) n * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaFree(out);
                return nullptr;
            }
        }
        return out;
    }

    ~Loader() {
        if (stage) cudaFree(stage);
    }
};

/// A QSA LAYER'S STATE: the KV cache, the indexer's tables and the step's counters.
///
/// Its own function because the MTP block has one too - a full-attention layer with its own KV, because
/// the drafter runs its own sequence.
bool alloc_qsa_state(Qwen4Model& m, Qwen4Layer& Ly, const Geometry& g, const LoadOptions& opt, std::string& err,
                     const QsaLayerState* share_rope) {
    QsaLayerState& st = Ly.qsa;
    st.max_cells = opt.max_cells;
    // LAS PAGINAS SON DEL INDEXER, NO DEL INKLING2: la QSA pagina sus celdas de `idx_block` (4 en el
    // GSQ-RCO), mientras `kKvPageSize` (256) es el page size del otro motor.  El kernel indexa la tabla
    // con `pos / page_size`, asi que con la constante equivocada la tabla se tallaba 64 veces mas
    // pequena de lo que hace falta: `table[pos/4]` se salia de sus 16 entradas (leia hasta la 1023) y
    // eso era el `illegal memory access` de `kv_append_steps`.
    //
    // El motor de referencia hace lo mismo (engine/src/core/layer.cpp:495): `pages = ceil(max_cells /
    // s.page_size)`, con el page size de la QSA.
    st.n_pages = ik2::qwen4::qsa_pages(opt.max_cells, g.idx_block);
    st.cap = std::min<int64_t>(opt.max_cells, g.idx_top_k + g.idx_block - 1);
    m.qsa_max_cells = st.max_cells;
    m.qsa_cap = st.cap;
    // las filas del pool: (pagina, cabeza, hueco), con `page_size` huecos por pagina - el motor de
    // referencia las cuenta igual (layer.cpp:514).  Con `max_cells` a pelo salia corto cuando el
    // contexto no es multiplo del page size.
    const uint64_t kv_rows = (uint64_t) st.n_pages * (uint64_t) g.idx_block * (uint64_t) g.n_head_kv;
    const uint64_t kv = kv_rows * (uint64_t) g.head_dim * 2;
    // +2, como el engine (engine/src/core/layer.cpp:753): la fila del repuesto es la `n_bid` y el bloque que
    // se acaba de completar escribe en la suya, asi que hace falta una mas alla del ultimo bloque completo.
    const uint64_t pooled = (uint64_t) ((opt.max_cells / g.idx_block) + 2) * (uint64_t) g.idx_key_dim * 4;
    bool ok = true;
    ok &= cudaMalloc(&st.k_pool, kv) == cudaSuccess;
    ok &= cudaMalloc(&st.v_pool, kv) == cudaSuccess;
    ok &= cudaMalloc(&st.page_table, (uint64_t) st.n_pages * 4) == cudaSuccess;
    ok &= cudaMalloc(&st.step, (uint64_t) strata::kernels::kStepCount * 4) == cudaSuccess;
    ok &= cudaMalloc(&st.pos_dev, (uint64_t) g.n_head * 4) == cudaSuccess;
    ok &= cudaMalloc(&st.indexer.tail, (uint64_t) (g.idx_block - 1) * (uint64_t) g.idx_key_dim * 4) == cudaSuccess;
    ok &= cudaMalloc(&st.indexer.dead, (uint64_t) g.idx_key_dim * 4) == cudaSuccess;
    ok &= cudaMalloc(&st.indexer.pooled, pooled) == cudaSuccess;
    ok &= cudaMalloc(&st.indexer.block_pos, 4) == cudaSuccess;
    // las COPIAS de host de las cuentas del paso, mapeadas al device.  SIN ELLAS el paso nunca se
    // sube: qsa_step_fill sale por el puntero nulo y `st.step` se queda con memoria sin inicializar -
    // la atención de las capas QSA leería celdas al azar, y un paso sin inicializar es un fallo que
    // no cruce: produce una atención plausible sobre las celdas que nadie eligió.
    void* hs = nullptr;
    void* hp = nullptr;
    ok &= mapped_alloc(&hs, (uint64_t) (strata::kernels::kStepCount + 1) * 4) == cudaSuccess;
    ok &= mapped_alloc(&hp, (uint64_t) g.n_head * 4) == cudaSuccess;
    st.host_step = (int32_t*) hs;
    st.host_pos = (int32_t*) hp;
    if (st.host_step) st.host_step[strata::kernels::kStepCount] = 0;
    // el snapshot del indexer de esta capa (para una ronda especulativa que no se acepte entera)
    //
    // POR EL TECHO, NO POR EL LOTE.  El estado del indexer tiene un bloque por cada grupo de `idx_block`
    // tokens, asi que el snapshot crece con el tamano del lote.  Pero el lote automatico se decide DESPUES
    // (cuando ya se sabe la VRAM libre), y aqui los pesos de esta capa todavia no estan dentro.  Dimensionar
    // por el techo es un superconjunto correcto y cuesta unos megabytes (el estado del indexer son cuatro
    // bytes por celda).
    Ly.snap_bytes = qsa_snap_bytes(g, kBatchMax);
    ok &= cudaMalloc(&Ly.snap, Ly.snap_bytes) == cudaSuccess;
    if (Ly.snap) m.owned.push_back(Ly.snap);
    // la copia de la conversacion (--serve): la misma forma, otro buffer.
    ok &= cudaMalloc(&Ly.conv_snap, Ly.snap_bytes) == cudaSuccess;
    if (Ly.conv_snap) m.owned.push_back(Ly.conv_snap);
    if (!ok) {
        // El mensaje dice cuanto pidio y que bandera lo arregla.  "no se pudo asignar" a secas deja a
        // quien lo lee adivinando: con el contexto por defecto esto son varios GiB, y lo que falta casi
        // siempre es `--ctx`.
        char m[512];
        std::snprintf(m, sizeof m,
                      "the QSA layer's state could not be allocated: %llu MiB for the K and the V of one "
                      "full-attention layer at %d cells (%d such layers plus the MTP block).  Lower --ctx.",
                      (unsigned long long)(kv * 2 >> 20), (int) st.max_cells, (int) g.n_qsa_layers());
        err = m;
        return false;
    }
    st.idx_bias = nullptr;

    // THE ROPE TABLE, built on the host in float64 and uploaded once.  The rotation kernel READS it - it
    // does not compute the angle - so a null table is an illegal access at the first RoPE, and it surfaces
    // later, at whatever kernel happens to synchronize first.  The engine builds it the same way
    // (engine/src/core/layer.cpp:976): the reference computes its frequencies in float64, and reproducing
    // that on device means double-precision pow/cos that need not agree with the host's libm.
    if (share_rope && share_rope->cos_tab && share_rope->sin_tab) {
        // LA TABLA ES LA MISMA EN TODAS LAS CAPAS: la construye la primera y las demas la piden prestada, como
        // hace el engine (engine/src/core/session.cpp:140).  Una por capa serian once copias de lo mismo - con
        // el contexto por defecto, 64 MiB cada una.
        st.cos_tab = share_rope->cos_tab;
        st.sin_tab = share_rope->sin_tab;
        st.owns_rope = false;
    } else {
        const int half = (int) (g.n_rot / 2);
        const size_t tab_n = (size_t) st.max_cells * (size_t) half;
        if (tab_n > 0) {
            ok &= cudaMalloc(&st.cos_tab, tab_n * 4) == cudaSuccess;
            ok &= cudaMalloc(&st.sin_tab, tab_n * 4) == cudaSuccess;
            if (st.cos_tab && st.sin_tab) {
                std::vector<float> hc(tab_n), hs(tab_n);
                strata::kernels::build_rope_table((int) g.n_rot, strata::kernels::rope_scaling(),
                                                  (int) st.max_cells, hc.data(), hs.data());
                ok &= cudaMemcpy(st.cos_tab, hc.data(), tab_n * 4, cudaMemcpyHostToDevice) == cudaSuccess;
                ok &= cudaMemcpy(st.sin_tab, hs.data(), tab_n * 4, cudaMemcpyHostToDevice) == cudaSuccess;
                st.owns_rope = true;
            }
        }
    }

    // THE PAGE TABLE STARTS AS THE IDENTITY: logical page -> itself.  Zeroed, every cell would land in the
    // first eight rows of the pool - no crash, but all the tokens sharing the same cells.
    {
        std::vector<int32_t> tab((size_t) st.n_pages);
        for (int64_t i = 0; i < st.n_pages; ++i) tab[(size_t) i] = (int32_t) i;
        ok &= cudaMemcpy(st.page_table, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess;
    }

    for (void* p : {(void*) st.k_pool, (void*) st.v_pool, (void*) st.page_table, (void*) st.step,
                    (void*) st.pos_dev, (void*) st.indexer.tail, (void*) st.indexer.dead,
                    (void*) st.indexer.pooled, (void*) st.indexer.block_pos})
        m.owned.push_back(p);
    // la tabla de rope solo la libera quien la construyo: las demas la tienen prestada
    if (st.owns_rope) {
        m.owned.push_back((void*) st.cos_tab);
        m.owned.push_back((void*) st.sin_tab);
    }
    return true;
}

/// One layer's weights, bound to the device pointers its halves read.
///
/// `prefix` is the tensor namespace: "blk.N." for a trunk layer, "blk.N.nextn." for the MTP block (which
/// is a layer too, with its own names).
bool bind_layer(const TensorSource& src, const Geometry& g, int64_t l, Qwen4Layer& out, Loader& ld, std::string& err,
                const std::string& prefix = "", bool qsa_override = false) {
    const std::string p = prefix.empty() ? ("blk." + std::to_string(l) + ".") : prefix;
    // Los nombres SON VARIABLES y HABIAN en un array fijo de 24: 8 del MoE + 2 normas + el set de
    // atencion (9 si la capa es GDN, 8 si es QSA) + 8 de la residual conectora.  Eso son 26 en una capa
    // QSA y 27 en una GDN, asi que las ultimas entradas se escribian fuera del array - un desbordamiento
    // de pila en la carga.  En la GDN pisaban `hc_ffn_down`, `hc_ffn_up` e `hc_ffn_inject`; en la QSA,
    // `hc_ffn_up` e `hc_ffn_inject`.  Con un vector esto deja de poder pasar.
    std::vector<const TensorView*> t;
    std::vector<const char*> names;
    auto want = [&](const char* suffix) {
        names.push_back(suffix);
        t.push_back(nullptr);
    };

    // El conjunto y el orden de los tensores de esta capa viven en `load_names_for`
    // (ik2_qwen4_bind.cpp), NO aqui.  Esta lista y la del check (`wants_for`) divergieron una vez:
    // la rama QSA volvia antes del bloque de hiper-conexiones y las diez capas QSA salian con sus
    // ocho pesos a null, con la carga habiendo "triunfado".  El test de `ik2_qwen4_bind_test` es lo
    // que mantiene las dos iguales, y lo hace sin hacer falta una GPU.
    //
    // `qsa_override` es el bloque MTP: es una capa de atencion completa, pero su indice no cae en el
    // patron del tronco (40 % 4 != 3).  El orden de `load_names_for` ES contrato: abajo se consume
    // por posicion, con `t[i++]`.
    const bool qsa_layer = qsa_override || g.is_qsa(l);
    for (const char* s : load_names_for(qsa_layer, g)) want(s);
    const bool hc = g.hc > 0;
    for (size_t i = 0; i < t.size(); ++i) {
        t[i] = src.find((p + names[i]).c_str());
        if (!t[i]) {
            err = "the file does not carry " + p + names[i];
            return false;
        }
    }
    int i = 0;
    const TensorView* router = t[i++];
    const TensorView* sh_gate = t[i++];
    const TensorView* s_gate = t[i++];
    const TensorView* s_up = t[i++];
    const TensorView* s_down = t[i++];
    const TensorView* e_gate = t[i++];
    const TensorView* e_up = t[i++];
    const TensorView* e_down = t[i++];
    // (con hc NO se pidieron, asi que no se consumen dos indices: los punteros quedan nulos y el
    //  forward con hc nunca los lee - la norma la hace `gr_read`)
    const TensorView* attn_norm = g.hc == 0 ? t[i++] : nullptr;
    const TensorView* ffn_norm = g.hc == 0 ? t[i++] : nullptr;

    // the routed experts stay in the FILE's bytes: they are brought over one expert at a time, when the
    // router picks them.  Loading them would be 38 GB of FP16.
    //
    // LAS TRES PUEDEN SER DE TIPOS DISTINTOS: el artifact real trae gate y up de un tipo y down de otro en
    // 20 de sus 41 capas, así que cada una se comprueba, se mide y se guarda POR SEPARADO.
    uint64_t e_gate_bytes = 0, e_up_bytes = 0, e_down_bytes = 0;
    if (!tensor_bytes_of(*e_gate, e_gate_bytes) || !tensor_bytes_of(*e_up, e_up_bytes) ||
        !tensor_bytes_of(*e_down, e_down_bytes)) {
        err = "one of the routed experts' gate/up/down tensors has a type with no block geometry";
        return false;
    }
    for (const TensorView* e : {e_gate, e_up, e_down}) {
        if (!expert_type_supported(e->type)) {
            err = "the routed experts are type " + std::to_string(e->type) +
                  ", which the dequantizer does not know";
            return false;
        }
    }
    out.w.experts.gate = e_gate->data;
    out.w.experts.up = e_up->data;
    out.w.experts.down = e_down->data;
    out.w.experts.type_gate = e_gate->type;
    out.w.experts.type_up = e_up->type;
    out.w.experts.type_down = e_down->type;
    out.w.experts.n_embd = g.n_embd;
    out.w.experts.n_ff = g.n_ff;
    out.w.experts.n_expert = g.n_expert;
    out.w.experts.stride_gate = e_gate_bytes / (uint64_t) g.n_expert;
    out.w.experts.stride_up = e_up_bytes / (uint64_t) g.n_expert;
    out.w.experts.stride_down = e_down_bytes / (uint64_t) g.n_expert;

    // the MoE half's weights
    out.w.moe.w_router = (const uint16_t*) ld.read(*router, Read::kMatBF16, g.n_expert, g.n_embd, err);
    out.w.moe.w_gate_inp_shexp =
        (const uint16_t*) ld.read(*sh_gate, Read::kVecBF16, g.n_embd, 1, err);
    out.w.moe.w_gate_shexp = (const uint16_t*) ld.read(*s_gate, Read::kMatF16, g.n_ff_shexp, g.n_embd, err);
    out.w.moe.w_up_shexp = (const uint16_t*) ld.read(*s_up, Read::kMatF16, g.n_ff_shexp, g.n_embd, err);
    out.w.moe.w_down_shexp = (const uint16_t*) ld.read(*s_down, Read::kMatF16, g.n_embd, g.n_ff_shexp, err);
    // the two norms (nulas con hc: el fichero no las trae)
    out.w.attn_norm =
        attn_norm ? (const float*) ld.read(*attn_norm, Read::kVecF32, g.n_embd, 1, err) : nullptr;
    out.w.ffn_norm = ffn_norm ? (const float*) ld.read(*ffn_norm, Read::kVecF32, g.n_embd, 1, err) : nullptr;

    bool ok = true;
    for (const void* w : {(const void*) out.w.moe.w_router, (const void*) out.w.moe.w_gate_inp_shexp,
                          (const void*) out.w.moe.w_gate_shexp, (const void*) out.w.moe.w_up_shexp,
                          (const void*) out.w.moe.w_down_shexp}) {
        if (!w) ok = false;
        else out.owned.push_back((void*) w);
    }
    if (!ok) {
        if (err.empty()) err = "a weight could not be read";
        return false;
    }

    if (qsa_layer) {
        // the full attention: the query AND its gate, the key, the value, the output projection, the indexer's
        // two BF16 projections and the four norms.
        const TensorView* q = t[i++];
        const TensorView* k = t[i++];
        const TensorView* v = t[i++];
        const TensorView* o = t[i++];
        const TensorView* iq = t[i++];
        const TensorView* ik = t[i++];
        const TensorView* qn = t[i++];
        const TensorView* kn = t[i++];
        const TensorView* iqn = t[i++];
        const TensorView* ikn = t[i++];
        out.w.qsa.w_q = (const uint16_t*) ld.read(*q, Read::kMatF16, 2 * g.n_head * g.head_dim, g.n_embd, err);
        out.w.qsa.w_k = (const uint16_t*) ld.read(*k, Read::kMatF16, g.n_head_kv * g.head_dim, g.n_embd, err);
        out.w.qsa.w_v = (const uint16_t*) ld.read(*v, Read::kMatF16, g.n_head_kv * g.head_dim, g.n_embd, err);
        out.w.qsa.w_o = (const uint16_t*) ld.read(*o, Read::kMatF16, g.n_embd, g.n_head * g.head_dim, err);
        out.w.qsa.w_idxq = (const uint16_t*) ld.read(*iq, Read::kMatBF16, g.idx_q_heads * g.idx_key_dim, g.n_embd, err);
        out.w.qsa.w_idxk = (const uint16_t*) ld.read(*ik, Read::kMatBF16, g.idx_key_dim, g.n_embd, err);
        out.w.qsa.q_norm = (const float*) ld.read(*qn, Read::kVecF32, g.head_dim, 1, err);
        out.w.qsa.k_norm = (const float*) ld.read(*kn, Read::kVecF32, g.head_dim, 1, err);
        out.w.qsa.idxq_norm = (const float*) ld.read(*iqn, Read::kVecF32, g.idx_key_dim, 1, err);
        out.w.qsa.idxk_norm = (const float*) ld.read(*ikn, Read::kVecF32, g.idx_key_dim, 1, err);
        for (const void* w : {(const void*) out.w.qsa.w_q, (const void*) out.w.qsa.w_k, (const void*) out.w.qsa.w_v,
                              (const void*) out.w.qsa.w_o, (const void*) out.w.qsa.w_idxq,
                              (const void*) out.w.qsa.w_idxk, (const void*) out.w.qsa.q_norm,
                              (const void*) out.w.qsa.k_norm, (const void*) out.w.qsa.idxq_norm,
                              (const void*) out.w.qsa.idxk_norm}) {
            if (!w) ok = false;
            else out.owned.push_back((void*) w);
        }
        if (!ok) {
            if (err.empty()) err = "a QSA weight could not be read";
            return false;
        }
    } else {
        // the linear attention: the five projections, the closing one and the four scalars
        const TensorView* qkv = t[i++];
        const TensorView* gate = t[i++];
        const TensorView* out_w = t[i++];
        const TensorView* alpha = t[i++];
        const TensorView* beta = t[i++];
        const TensorView* conv = t[i++];
        const TensorView* norm = t[i++];
        const TensorView* dt = t[i++];
        const TensorView* a = t[i++];
        out.w.gdn.w_qkv = (const uint16_t*) ld.read(*qkv, Read::kMatF16, g.ssm_conv_channels, g.n_embd, err);
        out.w.gdn.w_gate = (const uint16_t*) ld.read(*gate, Read::kMatF16, g.ssm_value_dim, g.n_embd, err);
        out.w.gdn.w_out = (const uint16_t*) ld.read(*out_w, Read::kMatF16, g.n_embd, g.ssm_value_dim, err);
        out.w.gdn.w_alpha = (const uint16_t*) ld.read(*alpha, Read::kMatBF16, g.ssm_v_heads, g.n_embd, err);
        out.w.gdn.w_beta = (const uint16_t*) ld.read(*beta, Read::kMatBF16, g.ssm_v_heads, g.n_embd, err);
        out.w.ssm_conv = (const float*) ld.read(*conv, Read::kMatF32, g.ssm_conv_channels, g.ssm_d_conv, err);
        out.w.ssm_norm = (const float*) ld.read(*norm, Read::kVecF32, g.ssm_value_dim, 1, err);
        out.w.ssm_dt = (const float*) ld.read(*dt, Read::kVecF32, g.ssm_v_heads, 1, err);
        out.w.ssm_a = (const float*) ld.read(*a, Read::kVecF32, g.ssm_v_heads, 1, err);
        for (const void* w : {(const void*) out.w.gdn.w_qkv, (const void*) out.w.gdn.w_gate, (const void*) out.w.gdn.w_out,
                              (const void*) out.w.gdn.w_alpha, (const void*) out.w.gdn.w_beta,
                              (const void*) out.w.ssm_conv, (const void*) out.w.ssm_norm, (const void*) out.w.ssm_dt,
                              (const void*) out.w.ssm_a}) {
            if (!w) ok = false;
            else out.owned.push_back((void*) w);
        }
        if (!ok) {
            if (err.empty()) err = "a GDN weight could not be read";
            return false;
        }
    }

    // La residual conectora vive fuera del if/else: las dos clases de capa la traen.
    if (hc) {
        // los ocho de la residual conectora: norm F32 verbatim, down/up/inject como BITS BF16 (gr_read los
        // multiplica BF16×F32; re-redondearlos a FP16 cambiaría la aritmética).
        const TensorView* hn = t[i++];
        const TensorView* hd = t[i++];
        const TensorView* hu = t[i++];
        const TensorView* hi = t[i++];
        const TensorView* fn = t[i++];
        const TensorView* fd = t[i++];
        const TensorView* fu = t[i++];
        const TensorView* fi = t[i++];
        out.w.hc_attn_norm = (const float*) ld.read(*hn, Read::kVecF32, g.hc_dim(), 1, err);
        out.w.hc_attn_down = (const uint16_t*) ld.read(*hd, Read::kMatBF16, g.hc_dim(), g.hc_lr, err);
        out.w.hc_attn_up = (const uint16_t*) ld.read(*hu, Read::kMatBF16, g.hc_lr, g.hc_dim(), err);
        out.w.hc_attn_inject = (const uint16_t*) ld.read(*hi, Read::kMatBF16, g.hc_dim(), g.hc, err);
        out.w.hc_ffn_norm = (const float*) ld.read(*fn, Read::kVecF32, g.hc_dim(), 1, err);
        out.w.hc_ffn_down = (const uint16_t*) ld.read(*fd, Read::kMatBF16, g.hc_dim(), g.hc_lr, err);
        out.w.hc_ffn_up = (const uint16_t*) ld.read(*fu, Read::kMatBF16, g.hc_lr, g.hc_dim(), err);
        out.w.hc_ffn_inject = (const uint16_t*) ld.read(*fi, Read::kMatBF16, g.hc_dim(), g.hc, err);
        for (const void* w : {(const void*) out.w.hc_attn_norm, (const void*) out.w.hc_attn_down,
                              (const void*) out.w.hc_attn_up, (const void*) out.w.hc_attn_inject,
                              (const void*) out.w.hc_ffn_norm, (const void*) out.w.hc_ffn_down,
                              (const void*) out.w.hc_ffn_up, (const void*) out.w.hc_ffn_inject}) {
            if (!w) ok = false;
            else out.owned.push_back((void*) w);
        }
        if (!ok) {
            if (err.empty()) err = "an hc weight could not be read";
            return false;
        }
    }
    return true;
}


/// EL TAMANO DEL LOTE, AUTOMATICO: el mayor que quepa en la VRAM libre.
///
/// POR QUE NO UN 8192 FIJO.  El trozo del prefill lleva el scratch del lote, y el trozo del scratch que
/// MAS CRECE es el de la QSA: cada token del trozo elige sus propias celdas, y las celdas reunidas se
/// guardan (una por token).  Asi que el scratch crece linealmente con el trozo, y un trozo de 8192 en un
/// contexto de 4096 pediria 37 GB: no cabe en una tarjeta de 24 GiB.  El limite aqui es la MEMORIA, no un
/// numero.
///
/// LA FORMULA ES LINEAL EN EL TAMANO.  Todos los términos del scratch del lote son `filas x algo`, asi que
/// los bytes son `a * B + c`: con dos medidas se sabe la pendiente, y el mayor B que cabe sale sin buscarlo
/// a ojo.
static int64_t pick_batch_size(Qwen4Model& m, const Geometry& g, std::string& err) {
    size_t freeb = 0, totalb = 0;
    if (cudaMemGetInfo(&freeb, &totalb) != cudaSuccess) {
        err = "the free VRAM could not be read";
        return 0;
    }
    // EL PRESUPUESTO.  La mitad de la VRAM libre: el pool de expertos (que se lleva un cuarto de lo que
    // quede) y el resto del scratch tambien necesitan sitio.
    const uint64_t budget = (uint64_t) (freeb / 2);
    const uint64_t b0 = batch_scratch_bytes(g, kBatchMin, m.qsa_max_cells, m.qsa_cap);
    const uint64_t b1 = batch_scratch_bytes(g, kBatchMin + 1, m.qsa_max_cells, m.qsa_cap);
    if (b0 > budget) {
        err = "the batch scratch does not fit in the free VRAM (" + std::to_string(b0) + " B needed, " +
              std::to_string(budget) + " B free)";
        return 0;
    }
    const uint64_t slope = b1 - b0;   // los bytes por token del lote
    int64_t best = kBatchMin;
    if (slope > 0) {
        const uint64_t room = (budget - b0) / slope;
        const int64_t cand = (int64_t) kBatchMin + (int64_t) room;
        best = cand > kBatchMax ? kBatchMax : cand;
    }
    if (best < kBatchMin) best = kBatchMin;
    return best;
}

bool alloc_scratch(Qwen4Model& m, std::string& err) {
    LayerScratch& s = m.scratch;
    const Geometry& g = m.g;
    const int64_t ne = g.n_embd, S = g.ssm_state_size, hv = g.ssm_v_heads, hk = g.ssm_k_heads;
    const int64_t cc = g.ssm_conv_channels, vd = g.ssm_value_dim;
    // every field of the scratch is a typed pointer (float*, uint16_t*), so the carve is a template: it takes
    // the field's own address and records it for `qwen4_free`.
    auto put = [&]<class T>(T*& p, uint64_t bytes) {
        if (cudaMalloc((void**) &p, bytes) != cudaSuccess) {
            err = "the scratch could not be allocated";
            return false;
        }
        m.owned.push_back(p);
        return true;
    };
    if (!put(s.h_norm, (uint64_t) ne * 4) || !put(s.h_norm16, (uint64_t) ne * 2) ||
        !put(s.attn_out, (uint64_t) ne * 4) || !put(s.h_mid, (uint64_t) ne * 4) ||
        !put(s.f_norm, (uint64_t) ne * 4) || !put(s.f_norm16, (uint64_t) ne * 2) ||
        !put(s.moe_out, (uint64_t) ne * 4) || !put(s.proj, (uint64_t) ne * 4) ||
        !put(s.proj16, (uint64_t) ne * 2))
        return false;
    // the GDN half
    if (!put(s.gdn.qkv, (uint64_t) cc * 4) || !put(s.gdn.alpha, (uint64_t) hv * 4) ||
        !put(s.gdn.beta, (uint64_t) hv * 4) || !put(s.gdn.z, (uint64_t) vd * 4) ||
        !put(s.gdn.conv, (uint64_t) cc * 4) || !put(s.gdn.q, (uint64_t) hk * S * 4) ||
        !put(s.gdn.k, (uint64_t) hk * S * 4) || !put(s.gdn.v, (uint64_t) vd * 4) ||
        !put(s.gdn.o, (uint64_t) vd * 4) || !put(s.gdn.y, (uint64_t) vd * 4) ||
        !put(s.gdn.gate, (uint64_t) hv * 4))
        return false;
    // the MoE half
    if (!put(s.moe.logits, (uint64_t) g.n_expert * 4) || !put(s.moe.ids, (uint64_t) g.n_expert_used * 4) ||
        !put(s.moe.weights, (uint64_t) g.n_expert_used * 4) || !put(s.moe.gate, (uint64_t) g.n_ff * 4) ||
        !put(s.moe.up, (uint64_t) g.n_ff * 4) || !put(s.moe.h16, (uint64_t) g.n_ff * 2) ||
        !put(s.moe.gate_logit, 4))
        return false;
    // la copia al host de los ids del router: `experts_run` los lee en el host
    s.moe.host_ids.resize((size_t) g.n_expert_used);
    // los expertos ruteados: los bytes crudos de UN experto de cada una de sus tres matrices, su imagen
    // FP16 y las salidas de las proyecciones.  Las TRES matrices pueden ser de TIPOS DISTINTOS (el artifact
    // real trae gate y up de un tipo y down de otro), así que el crudo se talla con la rebanada MAS ANCHA de
    // todas las capas y de las tres matrices: cada rebanada va en su offset (0, stride_gate,
    // stride_gate + stride_up) y ninguna puede desbordar.
    const uint64_t elems = (uint64_t) g.n_embd * (uint64_t) g.n_ff;
    uint64_t raw = elems * 2;
    for (const Qwen4Layer& Ly : m.layers) {
        const ExpertWeights& ew = Ly.w.experts;
        for (const uint64_t st : {ew.stride_gate, ew.stride_up, ew.stride_down})
            if (st > raw) raw = st;
    }
    // LOS PROYECTOS MIDE PARA UN GRUPO ENTERO.  El camino agrupado procesa un grupo de hasta B tokens con
    // un GEMM de tantas filas, así que gate/up/h/y son B filas; el camino de un token usa sólo la primera
    // fila y no cambia.  `s.experts.acc` es (B, n_embd) en el agrupado y (n_embd) en el de un token.
    const uint64_t ng = (uint64_t) m.batch_size;
    const uint64_t np = ng * (uint64_t) g.n_expert_used;
    if (!put(s.experts.raw, raw * 3) || !put(s.experts.w, elems * 2 * 3) ||
        !put(s.experts.gate, ng * (uint64_t) g.n_ff * 4) || !put(s.experts.up, ng * (uint64_t) g.n_ff * 4) ||
        !put(s.experts.h, ng * (uint64_t) g.n_ff * 4) || !put(s.experts.h16, ng * (uint64_t) g.n_ff * 2) ||
        !put(s.experts.y, ng * ne * 4) || !put(s.experts.acc, ng * ne * 4) ||
        !put(s.experts.xg, np * ne * 2) || !put(s.experts.pair_token, np * 4) ||
        !put(s.experts.pair_slot, np * 4))
        return false;
    // EL CAMINO INT8: la activacion cuantizada a ocho bits (gate y up: n_embd de ancho; down: n_ff) y las
    // escalas (una potencia de dos por fila).
    if (!put(s.experts.xq, ng * (uint64_t) g.n_embd) || !put(s.experts.xq2, ng * (uint64_t) g.n_ff) ||
        !put(s.experts.xscale, ng * 4) || !put(s.experts.xscale2, ng * 4))
        return false;
    // LA MITAD QSA DEL CAMINO DE UN TOKEN.  Sin esto, `s.qsa` era un scratch de PUNTEROS NULOS: la primera
    // capa QSA del decode escribía en `s.qsa.idx_raw` (nulo) y el siguiente GEMM de cuBLAS veía el contexto
    // ya corrupto y devolvia status 7 (INTERNAL_ERROR) - que no dice nada del puntero nulo que lo provoco.
    // Las celdas reunidas son las MAS GRANDES del scratch (cap celdas), asi que este bloque es el que
    // multiplica la VRAM del decode: el de un token, no el del lote (que tiene B filas).
    if (g.n_qsa_layers() > 0) {
        QsaScratch& q = s.qsa;
        const uint64_t nh = (uint64_t) g.n_head, nkv = (uint64_t) g.n_head_kv, hd = (uint64_t) g.head_dim;
        const uint64_t idx_dim = (uint64_t) g.idx_key_dim, idx_nh = (uint64_t) g.idx_q_heads;
        const uint64_t cap = (uint64_t) m.qsa_cap, cells = (uint64_t) m.qsa_max_cells;
        // el total que este carve reserva, para cruzarlo con la formula de la cabecera (que es la que un
        // test de host lee): si las dos se separan, el carve ha cambiado y la formula miente.
        uint64_t carved = 0;
        auto putq = [&]<class T>(T*& p, uint64_t bytes) {
            carved += bytes;
            return put(p, bytes);
        };
        if (!putq(q.q_full, nh * 2 * hd * 4) || !putq(q.q, nh * hd * 4) || !putq(q.k, nkv * hd * 4) ||
            !putq(q.v, nkv * hd * 4) || !putq(q.idx_raw, idx_dim * 4) || !putq(q.q_idx, idx_nh * idx_dim * 4) ||
            !putq(q.cell_scores, cells * 4) || !putq(q.ids, cap * 4) ||
            !putq(q.k_scratch, cap * nkv * hd * 2) || !putq(q.v_scratch, cap * nkv * hd * 2) ||
            !putq(q.attn, nh * hd * 4) || !putq(q.attn_w, nh * cap * 4) || !putq(q.out, nh * hd * 4) ||
            !putq(q.out16, nh * hd * 2))
            return false;
        const uint64_t formula = ik2::qwen4::qsa_scratch_bytes(g, m.qsa_max_cells, m.qsa_cap);
        if (formula != carved) {
            err = "the single-token QSA scratch's carve (" + std::to_string(carved) +
                  " B) and its formula (" + std::to_string(formula) + " B) disagree";
            return false;
        }
    }
    // la residual conectora: la inyección y el workspace de gr_read (tallado una sola vez, en el load)
    if (g.hc > 0) {
        if (!put(s.inject, (uint64_t) g.hc * 4) || !put(s.gr_raw, layer_scratch_bytes(g)))
            return false;
        const strata::kernels::GrShapes gs{g.n_embd, g.hc, g.hc_lr};
        strata::kernels::gr_workspace_init(gs, s.gr_raw, s.gr);
    }
    // ---- el lote: el scratch del forward en lote (el verificador del drafter) y los logits de sus filas
    {
        const int64_t B = m.batch_size;
        BatchScratch& b = m.batch;
        const uint64_t ne = (uint64_t) g.n_embd;
        // el total que este carve reserva, para cruzarlo con la fórmula del header (que es la que un test
        // de host lee): si las dos se separan, el carve ha cambiado y la fórmula miente.
        uint64_t carved = 0;
        auto putb = [&]<class T>(T*& p, uint64_t bytes) {
            carved += bytes;
            return put(p, bytes);
        };
        if (!putb(b.h, (uint64_t) B * ne * 4) || !putb(b.h16, (uint64_t) B * ne * 2) ||
            !putb(b.h_norm, (uint64_t) B * ne * 4) || !putb(b.h_norm16, (uint64_t) B * ne * 2) ||
            !putb(b.attn_out, (uint64_t) B * ne * 4) || !putb(b.f_norm, (uint64_t) B * ne * 4) ||
            !putb(b.f_norm16, (uint64_t) B * ne * 2) || !putb(b.moe_out, (uint64_t) B * ne * 4))
            return false;
        if (!putb(b.qkv, (uint64_t) B * (uint64_t) cc * 4) || !putb(b.conv, (uint64_t) B * (uint64_t) cc * 4) ||
            !putb(b.ab, (uint64_t) B * 2 * (uint64_t) hv * 4) || !putb(b.gate, (uint64_t) B * (uint64_t) hv * 4) ||
            !putb(b.beta, (uint64_t) B * (uint64_t) hv * 4) || !putb(b.z, (uint64_t) B * (uint64_t) vd * 4) ||
            !putb(b.oc, (uint64_t) B * (uint64_t) vd * 4) || !putb(b.y, (uint64_t) B * (uint64_t) vd * 4) ||
            !putb(b.y16, (uint64_t) B * (uint64_t) vd * 2))
            return false;
        if (!putb(b.logits, (uint64_t) B * (uint64_t) g.n_expert * 4) ||
            !putb(b.ids, (uint64_t) B * (uint64_t) g.n_expert_used * 4) ||
            !putb(b.weights, (uint64_t) B * (uint64_t) g.n_expert_used * 4) ||
            !putb(b.se_gate, (uint64_t) B * (uint64_t) g.n_ff * 4) ||
            !putb(b.se_up, (uint64_t) B * (uint64_t) g.n_ff * 4) ||
            !putb(b.se_h16, (uint64_t) B * (uint64_t) g.n_ff * 2) || !putb(b.se_logit, (uint64_t) B * 4))
            return false;
        if (g.hc > 0) {
            if (!putb(b.xn, (uint64_t) B * (uint64_t) g.hc * ne * 4) ||
                !putb(b.gated, (uint64_t) B * (uint64_t) g.hc * ne * 4) ||
                !putb(b.R, (uint64_t) B * (uint64_t) g.hc * ne * 4) ||
                !putb(b.lo, (uint64_t) B * (uint64_t) g.hc_lr * 4) ||
                !putb(b.inject, (uint64_t) B * (uint64_t) g.hc * 4))
                return false;
        }
        // la mitad QSA del lote: UN scratch para todas las capas QSA (corren una detrás de otra)
        if (g.n_qsa_layers() > 0) {
            QsaBatchScratch& q = b.qsa;
            const uint64_t nh = (uint64_t) g.n_head, nkv = (uint64_t) g.n_head_kv, hd = (uint64_t) g.head_dim;
            const uint64_t idx_dim = (uint64_t) g.idx_key_dim, idx_nh = (uint64_t) g.idx_q_heads;
            const uint64_t cap = (uint64_t) m.qsa_cap, cells = (uint64_t) m.qsa_max_cells;
            if (!putb(q.q_full, (uint64_t) B * nh * 2 * hd * 4) || !putb(q.q, (uint64_t) B * nh * hd * 4) ||
                !putb(q.k, (uint64_t) B * nkv * hd * 4) || !putb(q.v, (uint64_t) B * nkv * hd * 4) ||
                !putb(q.idx_raw, (uint64_t) B * idx_dim * 4) || !putb(q.q_idx, (uint64_t) B * idx_nh * idx_dim * 4) ||
                !putb(q.scores, (uint64_t) B * cells * 4) || !putb(q.ids, (uint64_t) B * cap * 4) ||
                !putb(q.k_scratch, (uint64_t) B * cap * nkv * hd * 2) ||
                !putb(q.v_scratch, (uint64_t) B * cap * nkv * hd * 2) ||
                !putb(q.attn, (uint64_t) B * nh * hd * 4) || !putb(q.attn_w, (uint64_t) B * nh * cap * 4) ||
                !putb(q.gate, (uint64_t) B * nh * hd * 4) || !putb(q.gate16, (uint64_t) B * nh * hd * 2))
                return false;
            if (!putb(q.steps, (uint64_t) B * strata::kernels::kStepCount * 4)) return false;
            if (!putb(q.pos, (uint64_t) B * (nkv + nh + idx_nh + 1) * 4)) return false;
            // las copias mapeadas en host: los recuentos y las posiciones se suben una vez por trozo
            {
                void* hs = nullptr;
                void* hp = nullptr;
                if (mapped_alloc(&hs, (uint64_t) B * strata::kernels::kStepCount * 4) != cudaSuccess) {
                    err = "the batch QSA's host step buffer could not be mapped";
                    return false;
                }
                q.host_steps = (int32_t*) hs;
                if (mapped_alloc(&hp, (uint64_t) B * (nkv + nh + idx_nh + 1) * 4) != cudaSuccess) {
                    err = "the batch QSA's host position buffer could not be mapped";
                    return false;
                }
                q.host_pos = (int32_t*) hp;
            }
        }
        if (!put(m.logits_batch, (uint64_t) B * (uint64_t) g.n_vocab * 4)) return false;
        // los logits de la ultima fila (el prefill): una fila, no B
        if (!put(m.last_logits, (uint64_t) g.n_vocab * 4)) return false;
        // el cruce: la fórmula del header y este carve tienen que decir lo mismo
        {
            const uint64_t formula = batch_scratch_bytes(g, B, m.qsa_max_cells, m.qsa_cap);
            if (formula != carved) {
                err = "the batch scratch's carve (" + std::to_string(carved) +
                      " B) and its formula (" + std::to_string(formula) + " B) disagree";
                return false;
            }
        }
    }
    return true;
}

}  // namespace

/// THE EXPERTS' VRAM POOL.  Without it, every token copies its experts over PCIe from the mmapped file -
/// 320 copies of ~1.3 MB for a 40-layer model, and the copy is from pageable memory, so it stages and
/// blocks.  The pool holds the experts' QUANTIZED bytes (their FP16 image would be five times bigger than
/// the whole budget) and the dequantizer reads the slot.
///
/// THE BUDGET.  `IK2_EXPERT_VRAM_GB` sets it explicitly (0 = auto).  Auto takes a quarter of the VRAM that
/// is free once the weights are in, capped at 4 GiB - enough for a few hundred experts, which is the hot
/// set of a few layers.  A pool that does not fit is not an error: the model runs without it, exactly as
/// before.
void alloc_expert_pool(Qwen4Model& m) {
    if (m.g.n_expert <= 0 || m.g.n_layers <= 0) return;
    const ExpertWeights& w = m.layers[0].w.experts;
    if (w.n_expert <= 0) return;
    // el slot mide las TRES rebanadas sumadas: cada matriz trae su propio stride (las tres pueden ser de
    // tipos distintos, así que sus bytes no son iguales)
    //
    // EL SLOT ES EL DEL EXPERTO MAS ANCHO DE TODAS LAS CAPAS, no el de la capa 0: el artifact real
    // mezcla tipos ENTRE capas (la capa 34 trae el down de otro tipo que la 0), así que un tipo mas
    // grande hacia el slot de la capa 0 mas estrecho de lo que es, la copia se salia del slot, y el
    // error de la copia -que el copiador no miraba- quedaba pendiente: la siguiente `check()` lo
    // atribuyo al kernel siguiente, que no tenia la culpa (L34, `decode_f16_iq`).
    std::vector<uint64_t> layer_slots;
    layer_slots.reserve(m.layers.size());
    for (const Qwen4Layer& Ly : m.layers) layer_slots.push_back(Ly.w.experts.slot_bytes());
    const uint64_t slot_bytes = ExpertPool::slot_bytes_for(layer_slots);
    if (slot_bytes == 0) return;

    // the budget, in bytes
    size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) return;
    size_t budget = 0;
    if (const char* env = std::getenv("IK2_EXPERT_VRAM_GB")) {
        const double gb = std::atof(env);
        if (gb > 0) budget = (size_t) (gb * 1073741824.0);
    } else {
        budget = free_bytes / 4;                 // a quarter of what is free
        if (budget > (size_t) (4ull * 1073741824ull)) budget = (size_t) (4ull * 1073741824ull);
    }
    if (budget < slot_bytes) return;            // not even one expert fits

    int n_slots = (int) (budget / slot_bytes);
    // a cap on the slot count: 100k slots would be absurd for a 24 GB card.
    if (n_slots > 4096) n_slots = 4096;
    if (n_slots < 1) return;

    void* base = nullptr;
    if (cudaMalloc(&base, (size_t) n_slots * slot_bytes) != cudaSuccess) {
        // does not fit: the model runs without the pool
        return;
    }
    m.pool_base = base;
    // el mapa de residencia es (capa, experto): el bloque MTP es una capa mas (la de indice n_layers)
    m.pool.init((int) (m.g.n_layers + (m.has_mtp ? 1 : 0)), (int) m.g.n_expert, n_slots, slot_bytes,
                [](void* dst, const void* src, size_t bytes, void* stream) {
                    // el error de la copia NO se puede dejar para la siguiente `check()`: ahi se
                    // atribuiria a un kernel que no fallo.  Se avisa aqui y se sale.
                    const cudaError_t e =
                        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, (cudaStream_t) stream);
                    if (e != cudaSuccess) {
                        std::fprintf(stderr, "ik2::qwen4: la copia del experto al pool fallo: %s (%zu bytes a %p)\n",
                                     cudaGetErrorString(e), bytes, dst);
                        std::abort();
                    }
                });
    m.pool.set_base(base);
}

bool qwen4_load(const TensorSource& src, const Geometry& g, const LoadOptions& opt, Qwen4Model& m, std::string& err) {
    m.g = g;
    m.layers.resize((size_t) g.n_layers);

    // ---- el tamano del lote.  El drafter necesita ocho (sus propuestas y el ancla); el prefill quiere
    // mas, porque un prompt de quinientos tokens entra en quince trozos en vez de quinientos pasos.
    // El minimo son ocho (el drafter), y el maximo esta acotado por la memoria del scratch.
    //
    // UN LOTE DE CERO (o menor que el minimo) es "AUTOMATICO": el mayor que quepa en la VRAM libre.  Se
    // decide mas tarde, cuando ya se sabe cuanta VRAM queda libre (los pesos ya estan cargados); aqui solo
    // se anota que hay que decidirlo.
    m.batch_size = 0;
    if (opt.batch_size >= kBatchMin) m.batch_size = (opt.batch_size > kBatchMax ? kBatchMax : opt.batch_size);

    // ---- the embedding and the head
    //
    // La comprobación está en `check_globals`, que vive en el bind: es la misma lista de nombres, formas y
    // tipos que la carga lee, y desde ahí un test de host la puede correr contra el fichero real.  El load
    // sólo busca y lee.
    if (!check_globals(src, g, err)) {
        if (err.empty()) err = "the file does not carry the embedding or the head";
        return false;
    }
    const TensorView* em = src.find("token_embd.weight");
    // La norma final y el mixer de hiper-conexiones son MUTUAMENTE EXCLUYENTES: un fichero con hc no trae
    // `output_norm.weight`, trae `output_hc_norm.weight` (que se lee mas abajo), y su papel en la salida lo
    // hace el `gr_read` del mixer final, que sustituye a la norma.
    const TensorView* on = g.hc > 0 ? nullptr : src.find("output_norm.weight");
    const TensorView* ow = src.find("output.weight");
    uint64_t embd_bytes = 0;
    if (!tensor_bytes_of(*em, embd_bytes)) {
        err = "the embedding's type has no block geometry";
        return false;
    }
    m.embd = em->data;
    m.embd_type = em->type;
    m.embd_row_bytes = embd_bytes / (uint64_t) g.n_vocab;
    // El embedding se decodifica fila a fila con `decode_host` (decode_host -> decode_value).  Un tipo que
    // no sea ni un bloque ni uno de los tres floats planos se leeria como CEROS, y el modelo responderia
    // token 0 en cada paso SIN fallar nunca - que es el fallo que producia la tabla de tipos incompleta de
    // `decode_value`.  La guarda hace que un fichero con un tipo que no sepamos leer se rechace aqui, en
    // vez de cargar un modelo que genera basura en silencio.
    if (!k::is_plain_type((int) em->type) && k::block_values((int) em->type) == 0) {
        err = "token_embd.weight has type " + std::to_string((int) em->type) +
              ", which the host cannot decode (not a block format, and not F32/F16/BF16)";
        return false;
    }
    std::printf("maya-ik2: el embedding es el tipo %d, %llu filas de %llu B\n", (int) m.embd_type,
                (unsigned long long) g.n_vocab, (unsigned long long) m.embd_row_bytes);

    if (cublasCreate(&m.blas) != CUBLAS_STATUS_SUCCESS) {
        err = "the matrix-product handle could not be created";
        return false;
    }

    Loader ld;
    // sin hiper-conexiones no hay nada que sustituya a la norma, asi que se pide y se carga
    m.out_norm = on ? (float*) ld.read(*on, Read::kVecF32, g.n_embd, 1, err) : nullptr;
    // ---- LA CABEZA, TROCEADA O ENTERA.
    //
    // La cabeza son 248320 filas de 2048.  Dequantizada a FP16 son 970 MiB que se quedan en la VRAM
    // toda la vida del proceso; el fichero la trae en Q6_K, que son 398 MiB.  Si la anchura de la fila es
    // un numero entero de bloques, la proyección puede ir por FRANJAS: una franja de filas se dequantiza
    // a un buffer de FP16 de 16 MiB y se proyecta sola, y la cabeza no necesita su forma dequantizada en
    // la VRAM.  La franja arranca en un bloque (una fila es un numero entero de bloques), asi que el
    // puntero fuente se desplaza sin desalinear la dequantización.
    const int head_type = (int) ow->type;
    const int head_bv = k::block_values(head_type);
    uint64_t head_bytes = 0;
    if (!tensor_bytes_of(*ow, head_bytes)) {
        err = "the head's type has no block geometry";
        return false;
    }
    const bool head_chunked = head_bv > 0 && (g.n_embd % (int64_t) head_bv == 0) && !opt.head_fp16;
    if (head_chunked) {
        const uint64_t row_blocks = (uint64_t) g.n_embd / (uint64_t) head_bv;
        m.head_row_bytes = (int64_t) (row_blocks * (uint64_t) k::block_bytes(head_type));
        m.head_type = head_type;
        m.head_strip_rows = head::strip_rows_for(g.n_embd);
        if (cudaMalloc((void**) &m.head_q, head_bytes) != cudaSuccess ||
            cudaMemcpy((void*) m.head_q, ow->data, head_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "the head's bytes could not be copied to the device";
            return false;
        }
        if (cudaMalloc((void**) &m.head_strip,
                        (size_t) m.head_strip_rows * (size_t) g.n_embd * 2) != cudaSuccess) {
            err = "the head's strip could not be allocated";
            return false;
        }
        m.owned.push_back((void*) m.head_q);
        m.owned.push_back((void*) m.head_strip);
    } else {
        m.head = (uint16_t*) ld.read(*ow, Read::kMatF16, g.n_vocab, g.n_embd, err);
        if (!m.head) {
            if (err.empty()) err = "the head could not be loaded";
            return false;
        }
        m.owned.push_back(m.head);
    }
    if (on && !m.out_norm) {
        if (err.empty()) err = "the final norm could not be loaded";
        return false;
    }
    if (m.out_norm) m.owned.push_back(m.out_norm);

    // ---- la residual conectora del mixer FINAL (output_hc_*), si la geometría la pide
    // `check_globals` ya verificó los tres: nombres, formas y tipos.  La guarda de null es por el
    // desreferenciado, no por un fallo esperado.
    if (g.hc > 0) {
        const TensorView* hnn = src.find("output_hc_norm.weight");
        const TensorView* hnd = src.find("output_hc_down.weight");
        const TensorView* hnu = src.find("output_hc_up.weight");
        if (!hnn || !hnd || !hnu) return false;
        m.out_hc_norm = (float*) ld.read(*hnn, Read::kVecF32, g.hc_dim(), 1, err);
        m.out_hc_down = (const uint16_t*) ld.read(*hnd, Read::kMatBF16, g.hc_dim(), g.hc_lr, err);
        m.out_hc_up = (const uint16_t*) ld.read(*hnu, Read::kMatBF16, g.hc_lr, g.hc_dim(), err);
        if (!m.out_hc_norm || !m.out_hc_down || !m.out_hc_up) {
            if (err.empty()) err = "the output_hc_* weights could not be read";
            return false;
        }
        m.owned.push_back(m.out_hc_norm);
        m.owned.push_back((void*) m.out_hc_down);
        m.owned.push_back((void*) m.out_hc_up);
    }

    // ---- the layers
    for (int64_t l = 0; l < g.n_layers; ++l)
        if (!bind_layer(src, g, l, m.layers[(size_t) l], ld, err)) {
            err = "layer " + std::to_string(l) + ": " + err;
            return false;
        }

    // ---- el bloque MTP (la cola del fichero).  Es una CAPA MAS: la de atencion completa del bloque
    // nextn, con sus propios pesos (bajo "blk.<trunk>.nextn.") y su propio estado.
    if (g.n_mtp_layers > 0) {
        const int64_t ml = g.n_layers;
        // `check_mtp_block` verifica la capa y sus seis pesos propios: nombres, formas y tipos.  Vive en el
        // bind para que un test de host lo pueda correr contra el fichero real; el load sólo busca y lee.
        if (!check_mtp_block(src, g, ml, err)) {
            if (err.empty()) err = "the MTP block: the file does not carry its nextn.* weights";
            return false;
        }
        // La capa del bloque: sus tensores llevan el prefijo NORMAL ("blk.<n>."), como cualquier otra capa.
        // El prefijo "nextn." es solo de los SEIS pesos propios del bloque (eh_proj, las dos normas y el
        // mixer de cabeza): el fichero los lista asi, pero la capa es una capa mas.
        if (!bind_layer(src, g, ml, m.mtp, ld, err, "", true)) {
            err = "the MTP block: " + err;
            return false;
        }
        const std::string mp = "blk." + std::to_string(ml) + ".nextn.";
        // sus pesos propios: la proyeccion del join, las dos normas y el mixer de cabeza
        const TensorView* eh = src.find(mp + "eh_proj.weight");
        const TensorView* en = src.find(mp + "enorm.weight");
        const TensorView* hn = src.find(mp + "hnorm.weight");
        const TensorView* hcn = src.find(mp + "hc_head_norm.weight");
        const TensorView* hcd = src.find(mp + "hc_head_down.weight");
        const TensorView* hcu = src.find(mp + "hc_head_up.weight");
        if (!eh || !en || !hn || !hcn || !hcd || !hcu) return false;  // check_mtp_block ya los verificó
        m.mtp_w.eh_proj = (const uint16_t*) ld.read(*eh, Read::kMatF16, 2 * g.n_embd, g.n_embd, err);
        m.mtp_w.enorm = (const float*) ld.read(*en, Read::kVecF32, g.n_embd, 1, err);
        m.mtp_w.hnorm = (const float*) ld.read(*hn, Read::kVecF32, g.hc_dim(), 1, err);
        m.mtp_w.hc_head_norm = (const float*) ld.read(*hcn, Read::kVecF32, g.hc_dim(), 1, err);
        m.mtp_w.hc_head_down = (const uint16_t*) ld.read(*hcd, Read::kMatBF16, g.hc_dim(), g.hc_lr, err);
        m.mtp_w.hc_head_up = (const uint16_t*) ld.read(*hcu, Read::kMatBF16, g.hc_lr, g.hc_dim(), err);
        if (!m.mtp_w.valid()) {
            if (err.empty()) err = "the MTP block: its nextn.* weights could not be read";
            return false;
        }
        m.has_mtp = true;
    }

    // ---- el bloque PLE: la lectura extra de la pila residual (ple.layers)
    //
    // El bloque se carga SIEMPRE que el fichero traiga sus tensores, pero solo CONTRIBUYE si hay una tabla:
    // sin tabla el hash no tiene filas que recoger y el bloque haria ruido sobre ceros.  La tabla la abre
    // el main (--ple-gguf) y la pasa despues; aqui solo se leen los pesos y se reservan los buffers.
    {
        const TensorView* pk = src.find(tensor_name(g.ple_layer, "ple_key.weight"));
        if (pk) {
            if (!check_ple(src, g, err)) return false;
            const TensorView* pv = src.find(tensor_name(g.ple_layer, "ple_value.weight"));
            const TensorView* nk = src.find(tensor_name(g.ple_layer, "ple_norm_key.weight"));
            const TensorView* nq = src.find(tensor_name(g.ple_layer, "ple_norm_query.weight"));
            const TensorView* nc = src.find(tensor_name(g.ple_layer, "ple_norm_conv.weight"));
            const TensorView* cv = src.find(tensor_name(g.ple_layer, "ple_conv1d.weight"));
            m.ple.key_bf16 = (const uint16_t*) ld.read(*pk, Read::kMatBF16, g.hc_dim(), g.n_embd, err);
            m.ple.value_bf16 = (const uint16_t*) ld.read(*pv, Read::kMatBF16, g.n_embd, g.n_embd, err);
            m.ple.norm_key = (const float*) ld.read(*nk, Read::kVecF32, g.hc_dim(), 1, err);
            m.ple.norm_query = (const float*) ld.read(*nq, Read::kVecF32, g.hc_dim(), 1, err);
            m.ple.norm_conv = (const float*) ld.read(*nc, Read::kVecF32, g.hc_dim(), 1, err);
            m.ple.conv1d = (const uint16_t*) ld.read(*cv, Read::kMatHalf, g.hc_dim(), g.ple_conv_kernel, err);
            m.ple.conv1d_is_bf16 = (cv->type == kTypeBF16);
            if (!m.ple.key_bf16 || !m.ple.value_bf16 || !m.ple.norm_key || !m.ple.norm_query ||
                !m.ple.norm_conv || !m.ple.conv1d) {
                if (err.empty()) err = "the PLE block: its weights could not be read";
                return false;
            }
            m.owned.push_back((void*) m.ple.key_bf16);
            m.owned.push_back((void*) m.ple.value_bf16);
            m.owned.push_back((void*) m.ple.norm_key);
            m.owned.push_back((void*) m.ple.norm_query);
            m.owned.push_back((void*) m.ple.norm_conv);
            m.owned.push_back((void*) m.ple.conv1d);
            // los buffers del bloque: la historia de la conv, las filas recogidas y el workspace
            const int64_t n_hist = g.ple_n_hist(), hc_dim = g.hc_dim();
            m.ple.scratch_bytes = strata::kernels::ple_block_scratch_bytes(ple_geom(g));
            if (cudaMalloc(&m.ple.history, (uint64_t) n_hist * (uint64_t) hc_dim * 4) != cudaSuccess ||
                cudaMalloc(&m.ple.rows, (uint64_t) g.n_embd * 4) != cudaSuccess ||
                cudaMalloc(&m.ple.normalized, (uint64_t) hc_dim * 4) != cudaSuccess ||
                cudaMalloc(&m.ple.scratch, m.ple.scratch_bytes) != cudaSuccess) {
                err = "the PLE block's buffers could not be allocated";
                return false;
            }
            m.owned.push_back(m.ple.history);
            m.owned.push_back(m.ple.rows);
            m.owned.push_back(m.ple.normalized);
            m.owned.push_back(m.ple.scratch);
            cudaMemsetAsync(m.ple.history, 0, (uint64_t) n_hist * (uint64_t) hc_dim * 4, nullptr);
            // la copia de la historia para el rollback de una ronda especulativa: el lote avanza la
            // historia del PLE una vez por token, y esa historia NO vive en el arena recurrente.
            if (cudaMalloc(&m.ple.history_shadow, (uint64_t) n_hist * (uint64_t) hc_dim * 4) != cudaSuccess) {
                err = "the PLE block's rollback buffer could not be allocated";
                return false;
            }
            m.owned.push_back(m.ple.history_shadow);
            cudaMemsetAsync(m.ple.history_shadow, 0, (uint64_t) n_hist * (uint64_t) hc_dim * 4, nullptr);
            // la copia de la conversacion (--serve)
            if (cudaMalloc(&m.ple.conv_history, (uint64_t) n_hist * (uint64_t) hc_dim * 4) != cudaSuccess) {
                err = "the conversation's copy of the PLE block's history could not be allocated";
                return false;
            }
            m.owned.push_back(m.ple.conv_history);
            cudaMemsetAsync(m.ple.conv_history, 0, (uint64_t) n_hist * (uint64_t) hc_dim * 4, nullptr);
            // la copia de host de las filas recogidas: la tabla se lee en host (el fichero esta mapeado)
            m.ple.rows_host = (float*) std::malloc((size_t) g.n_embd * sizeof(float));
            if (!m.ple.rows_host) {
                err = "the PLE block's host buffer could not be allocated";
                return false;
            }
        }
    }

    // ---- the recurrent states: one arena for every GDN layer
    {
        const int64_t floats = gdn_state_floats(g);
        const uint64_t bytes = (uint64_t) g.n_gdn_layers() * (uint64_t) floats * 4;
        m.state_arena_bytes = bytes;
        if (bytes == 0) {
            m.state_arena = nullptr;
        } else if (cudaMalloc(&m.state_arena, bytes) != cudaSuccess) {
            err = "the recurrent state's arena of " + std::to_string(bytes) + " bytes could not be allocated";
            return false;
        } else {
            m.owned.push_back(m.state_arena);
        }
        uint64_t off = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            if (g.is_qsa(l)) continue;
            Qwen4Layer& Ly = m.layers[(size_t) l];
            Ly.gdn.state = (float*) ((uint8_t*) m.state_arena + off);
            Ly.gdn.conv_state = Ly.gdn.state + (int64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
            off += (uint64_t) floats * 4;
        }
        // la sombra del snapshot: una copia del arena, para deshacer una ronda especulativa
        // la copia de la conversacion (--serve): otra del arena, para que la ronda especulativa (que
        // ocurre durante la generacion) no pise el estado del final del prompt.
        if (bytes && cudaMalloc(&m.conv_arena, bytes) != cudaSuccess) {
            err = "the conversation's copy of the recurrent state's arena could not be allocated";
            return false;
        }
        if (m.conv_arena) m.owned.push_back(m.conv_arena);
        if (bytes && cudaMalloc(&m.state_shadow, bytes) != cudaSuccess) {
            err = "the recurrent state's shadow of " + std::to_string(bytes) + " bytes could not be allocated";
            return false;
        } else if (bytes) {
            m.owned.push_back(m.state_shadow);
        }
    }

    // ---- the QSA layers' KV caches
    {
        // LA TABLA DE ROPE ES UNA SOLA PARA TODAS: la construye la primera capa QSA y las demas la piden
        // prestada (engine/src/core/session.cpp:140).  El bloque MTP tiene la suya propia, porque corre su
        // propia secuencia - pero la tabla SOLO depende de la geometria, asi que tambien puede tomarla.
        const QsaLayerState* rope_owner = nullptr;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            if (!g.is_qsa(l)) continue;
            if (!alloc_qsa_state(m, m.layers[(size_t) l], g, opt, err, rope_owner)) {
                err = "layer " + std::to_string(l) + ": " + err;
                return false;
            }
            if (!rope_owner) rope_owner = &m.layers[(size_t) l].qsa;
        }
        // el bloque MTP: su propia KV y su propio indexer (el drafter corre su propia secuencia)
        if (m.has_mtp && !alloc_qsa_state(m, m.mtp, g, opt, err, rope_owner)) {
            err = "the MTP block: " + err;
            return false;
        }
    }

    // ---- the sequence's buffers and the scratch
    {
        std::vector<float> row((size_t) g.n_embd);
        if (cudaMalloc(&m.h, (uint64_t) g.n_embd * 4) != cudaSuccess ||
            cudaMalloc(&m.h16, (uint64_t) g.n_embd * 2) != cudaSuccess ||
            cudaMalloc(&m.logits, (uint64_t) g.n_vocab * 4) != cudaSuccess) {
            err = "the sequence's buffers could not be allocated";
            return false;
        }
        m.owned.push_back(m.h);
        m.owned.push_back(m.h16);
        m.owned.push_back(m.logits);
        // EL SESGO DEL GUARDIAN: un vector del vocabulario (casi 1 MiB).  Se reserva siempre, aunque no haya
        // sesgo: asi el veto del bloque de pensamiento puede activarse en cualquier momento sin tener que
        // reservar en caliente.
        if (cudaMalloc(&m.bias_dev, (uint64_t) g.n_vocab * 4) != cudaSuccess) {
            err = "the logit guard's bias buffer could not be allocated";
            return false;
        }
        m.owned.push_back(m.bias_dev);
        // el sesgo arranca en cero (el veto lo pone cuando toca)
        {
            std::vector<float> zeros((size_t) g.n_vocab, 0.0f);
            cudaMemcpy(m.bias_dev, zeros.data(), (size_t) g.n_vocab * 4, cudaMemcpyHostToDevice);
        }
        m.bias.vocab = (int) g.n_vocab;
        m.bias.values.assign((size_t) g.n_vocab, 0.0f);
        m.guard_dirty = false;
        // los buffers del bloque MTP: su pila, su activacion, el concat del join y sus logits
        if (m.has_mtp) {
            const uint64_t nb = (uint64_t) g.n_embd, nh = (uint64_t) g.hc_dim();
            bool ok = cudaMalloc(&m.mtp_R, nh * 4) == cudaSuccess;
            ok &= cudaMalloc(&m.mtp_h, nb * 4) == cudaSuccess;
            ok &= cudaMalloc(&m.mtp_h16, nb * 2) == cudaSuccess;
            ok &= cudaMalloc(&m.mtp_concat, (uint64_t) g.hc * 2 * nb * 2) == cudaSuccess;
            ok &= cudaMalloc(&m.mtp_tmp, nb * 4) == cudaSuccess;
            ok &= cudaMalloc(&m.mtp_hnorm16, nh * 2) == cudaSuccess;
            ok &= cudaMalloc(&m.mtp_logits, (uint64_t) g.n_vocab * 4) == cudaSuccess;
            if (!ok) {
                err = "the MTP block's buffers could not be allocated";
                return false;
            }
            // el buffer de host de la embedding: FIJADO, porque la copia al device es asincrona
            void* mh = nullptr;
            ok &= mapped_alloc(&mh, nb * 4) == cudaSuccess;
            m.mtp_host = (float*) mh;
            // los tokens de la cadena: depth+1 (la cadena rehecha, tras el rollback, llega a n+1 pasos)
            ok &= cudaMalloc(&m.mtp_tokens, (uint64_t) (kMtpDepth + 1) * 4) == cudaSuccess;
            for (void* p : {(void*) m.mtp_R, (void*) m.mtp_h, (void*) m.mtp_h16, (void*) m.mtp_concat,
                            (void*) m.mtp_tmp, (void*) m.mtp_hnorm16, (void*) m.mtp_logits})
                m.owned.push_back(p);
        }
        // la pila residual: hc streams de n_embd, inicializada con el embedding del primer token
        if (g.hc > 0) {
            if (cudaMalloc(&m.R, (uint64_t) g.hc * (uint64_t) g.n_embd * 4) != cudaSuccess) {
                err = "the residual stack could not be allocated";
                return false;
            }
            m.owned.push_back(m.R);
            // su copia para el snapshot (el drafter MTP la relee tras el rollback)
            if (cudaMalloc(&m.R_shadow, (uint64_t) g.hc * (uint64_t) g.n_embd * 4) != cudaSuccess) {
                err = "the residual stack's shadow could not be allocated";
                return false;
            }
            m.owned.push_back(m.R_shadow);
            // su copia para la cache de conversaciones (--serve)
            if (cudaMalloc(&m.conv_r, (uint64_t) g.hc * (uint64_t) g.n_embd * 4) != cudaSuccess) {
                err = "the conversation's copy of the residual stack could not be allocated";
                return false;
            }
            m.owned.push_back(m.conv_r);
        }
        (void) row;
    }
    // EL LOTE AUTOMATICO.  Los pesos ya estan en la VRAM, asi que ya se sabe cuanto queda libre: el
    // mayor trozo que quepa es el que se usa.  Con `--batch-tokens N` el usuario lo fija (y si no cabe, la
    // carga falla con el mensaje del carve).
    if (m.batch_size == 0) {
        m.batch_size = pick_batch_size(m, g, err);
        if (m.batch_size <= 0) return false;
        std::printf("maya-ik2: el lote del prefill: %lld tokens (el mayor que cabe en la VRAM libre)\n",
                    (long long) m.batch_size);
    }
    m.batch.resize_pairs(m.batch_size);
    if (!alloc_scratch(m, err)) return false;
    alloc_expert_pool(m);
    return true;
}

bool qwen4_set_taps(Qwen4Model& m, const std::vector<int>& layers, int64_t cap, std::string& err) {
    if (m.g.hc <= 0 || m.R == nullptr) {
        err = "the model has no gated residual: the drafter's taps need the hc streams";
        return false;
    }
    if (layers.empty()) {
        err = "the pack declares no tap layers";
        return false;
    }
    if (cap <= 0) cap = 1;
    m.tap_slot.assign((size_t) m.g.n_layers, -1);
    for (size_t i = 0; i < layers.size(); ++i) {
        const int l = layers[i];
        if (l < 0 || l >= m.g.n_layers) {
            err = "a tap layer is outside the model (" + std::to_string(l) + ")";
            return false;
        }
        if (m.tap_slot[(size_t) l] >= 0) {
            err = "two tap layers are the same (" + std::to_string(l) + ")";
            return false;
        }
        m.tap_slot[(size_t) l] = (int) i;
    }
    m.n_taps = (int) layers.size();
    m.taps_cap = cap;
    const uint64_t bytes = (uint64_t) cap * (uint64_t) m.n_taps * (uint64_t) m.g.n_embd * 4;
    if (m.taps) {
        m.owned.erase(std::remove(m.owned.begin(), m.owned.end(), (void*) m.taps), m.owned.end());
        cudaFree(m.taps);
        m.taps = nullptr;
    }
    if (cudaMalloc((void**) &m.taps, bytes) != cudaSuccess) {
        err = "the taps' buffer does not fit in VRAM";
        m.taps = nullptr;
        return false;
    }
    m.owned.push_back(m.taps);
    cudaMemset(m.taps, 0, bytes);
    return true;
}

/// Abre la tabla del PLE.  La tabla es un GGUF con un solo tensor, y el fichero queda mapeado: la VRAM no
/// paga nada y solo se tocan las paginas que se leen (16 filas por token).
bool qwen4_ple_open(Qwen4Model& m, const std::string& path, std::string& err) {
    if (!m.ple.key_bf16) {
        err = "the PLE: the model does not carry the block's weights";
        return false;
    }
    if (!m.ple.table.open(path, err)) return false;
    // la tabla y la metadata tienen que hablar el mismo idioma: las filas que el hash pide son
    // [head_vocab_sizes[h]] y el bloque lee [head_dim] valores por fila.
    if ((int64_t) m.ple.table.head_dim() != m.g.ple_head_dim) {
        err = "the PLE: the table's rows are " + std::to_string(m.ple.table.head_dim()) + " wide, the model says " +
              std::to_string(m.g.ple_head_dim);
        m.ple.table.close();
        return false;
    }
    // EL DESBORDAMIENTO: `gather` escribe `ple_n_heads * head_dim` floats y el buffer de host mide
    // `n_embd`.  Nada mas arriba la geometría exige que las cabezas quepan (<= 16) y que cada fila sea
    // multiplo de 32, pero NINGUNA comprueba el producto: con el default de `embedding_length_per_layer_input`
    // (160) y 16 cabezas eso son 2560 floats en un buffer de 2048 - un desbordamiento del heap de host,
    // silencioso hasta que corrompe algo.  Se valida aqui, que es el unico punto donde se sabe que el PLE
    // esta en juego (un fichero sin bloque PLE no tiene por que cuadrar y no debe rechazar).
    const int64_t gathered = m.g.ple_n_heads() * m.g.ple_head_dim;
    if (gathered != m.g.n_embd) {
        err = "the PLE: the hash gathers " + std::to_string(m.g.ple_n_heads()) + " heads of " +
              std::to_string(m.g.ple_head_dim) + " values = " + std::to_string(gathered) +
              ", and the model's n_embd is " + std::to_string(m.g.n_embd) +
              " - the gathered rows would not fit the block's buffer";
        m.ple.table.close();
        return false;
    }
    // LA TABLA TIENE QUE TENER LAS FILAS QUE LA METADATA PIDE.  El hash produce `mixed % vocab[h]` y lee la
    // fila `offset[h] + mixed % vocab[h]`: si la tabla tiene menos filas de las que pide la metadata, la
    // lectura cae fuera del fichero mapeado - una fila falsa, o un SIGBUS al final del mapeo.  Este es el
    // unico punto donde se conocen las dos cosas (la geometria y la tabla).
    {
        uint64_t need = 0;
        for (int h = 0; h < m.g.ple_n_heads(); ++h)
            need = std::max(need, m.g.ple_head_offset[h] + m.g.ple_head_vocab[h]);
        if (need > (uint64_t) m.ple.table.rows()) {
            err = "the PLE: the metadata's last head ends at row " + std::to_string((long long) need) +
                  " and the table has " + std::to_string((long long) m.ple.table.rows()) + " rows";
            m.ple.table.close();
            return false;
        }
    }
    m.ple.enabled = true;
    return true;
}

bool qwen4_set_logit_bias(Qwen4Model& m, const std::string& text, std::string& err) {
    LogitBias b;
    if (!parse_logit_bias(text, (int) m.g.n_vocab, b, err)) return false;
    m.bias = std::move(b);
    m.guard_dirty = true;
    return true;
}

void qwen4_set_stop_ids(Qwen4Model& m, const std::vector<int32_t>& ids) {
    m.stop_ids = ids;
    m.guard_dirty = true;
}

bool qwen4_guard_feed(Qwen4Model& m, const std::string& text) {
    if (!m.think.feed(text)) return false;
    m.guard_dirty = true;
    return true;
}

bool qwen4_thinking(const Qwen4Model& m) { return m.think.thinking; }

void qwen4_free(Qwen4Model& m) {
    if (m.blas) {
        cublasDestroy(m.blas);
        m.blas = nullptr;
    }
    // el bloque PLE: la tabla (el fichero mapeado) y su copia de host
    m.ple.table.close();
    if (m.ple.rows_host) {
        std::free(m.ple.rows_host);
        m.ple.rows_host = nullptr;
    }
    // el pool de expertos: su reserva es suya
    m.pool.release();
    if (m.pool_base) {
        cudaFree(m.pool_base);
        m.pool_base = nullptr;
    }
    for (void* p : m.owned)
        if (p) cudaFree(p);
    m.owned.clear();
    // las copias mapeadas del lote se liberan con su propio método
    if (m.batch.qsa.host_steps) {
        cudaFreeHost(m.batch.qsa.host_steps);
        m.batch.qsa.host_steps = nullptr;
    }
    if (m.batch.qsa.host_pos) {
        cudaFreeHost(m.batch.qsa.host_pos);
        m.batch.qsa.host_pos = nullptr;
    }
    // el bloque MTP: sus pesos y su estado son suyos
    for (void* p : m.mtp.owned)
        if (p) cudaFree(p);
    m.mtp.owned.clear();
    if (m.mtp_host) {
        cudaFreeHost(m.mtp_host);
        m.mtp_host = nullptr;
    }
    if (m.mtp.qsa.host_step) {
        cudaFreeHost(m.mtp.qsa.host_step);
        m.mtp.qsa.host_step = nullptr;
    }
    if (m.mtp.qsa.host_pos) {
        cudaFreeHost(m.mtp.qsa.host_pos);
        m.mtp.qsa.host_pos = nullptr;
    }
    for (Qwen4Layer& Ly : m.layers) {
        for (void* p : Ly.owned)
            if (p) cudaFree(p);
        // las copias mapeadas del paso se liberan con su propio método
        if (Ly.qsa.host_step) {
            cudaFreeHost(Ly.qsa.host_step);
            Ly.qsa.host_step = nullptr;
        }
        if (Ly.qsa.host_pos) {
            cudaFreeHost(Ly.qsa.host_pos);
            Ly.qsa.host_pos = nullptr;
        }
        if (Ly.snap) {
            cudaFree(Ly.snap);
            Ly.snap = nullptr;
        }
        Ly.owned.clear();
        Ly.w = LayerWeights{};
        Ly.gdn = GdnState{};
        Ly.qsa = QsaLayerState{};
    }
    m.layers.clear();
    m.h = nullptr;
    m.h16 = nullptr;
    m.logits = nullptr;
    m.out_norm = nullptr;
    m.head = nullptr;
    m.state_arena = nullptr;
}

/// UNA CAPA QSA: su estado del indexer (el paso, la cola y las filas poolables alrededor de n_bid).
///
/// Su propia funcion porque el bloque MTP tiene una capa QSA mas, con su propio estado: el drafter corre
/// su propia secuencia, y una ronda especulativa que no se acepte tiene que devolverla.
// (a destino: la instantanea de la ronda especulativa y la de la conversacion son buffers distintos)
void qsa_layer_snapshot_to(Qwen4Model& m, Qwen4Layer& Ly, void* dst, int64_t* n_bid_out, void* stream);
void qsa_layer_restore_from(Qwen4Model& m, Qwen4Layer& Ly, const void* src, int64_t n_bid, void* stream);

void snapshot_qsa_layer(Qwen4Model& m, Qwen4Layer& Ly, void* stream) {
    qsa_layer_snapshot_to(m, Ly, Ly.snap, &Ly.snap_n_bid, stream);
}

void restore_qsa_layer(Qwen4Model& m, Qwen4Layer& Ly, void* stream) {
    qsa_layer_restore_from(m, Ly, Ly.snap, Ly.snap_n_bid, stream);
}

// LA INSTANTANEA DE UNA CAPA QSA, A DESTINO.  `dst` es el buffer donde se copia el estado del indexer
// (el paso, la cola y las filas poolables alrededor de n_bid) y `n_bid_out` donde se deja el n_bid que
// habia: al devolver, hay que usar ESE n_bid (el de la copia), no el de ahora, porque el lote pudo
// completar bloques mas.
void qsa_layer_snapshot_to(Qwen4Model& m, Qwen4Layer& Ly, void* dst, int64_t* n_bid_out, void* stream) {
    cudaStream_t cs = (cudaStream_t) stream;
    QsaLayerState& st = Ly.qsa;
    if (!st.k_pool || !dst) return;
    if (!st.host_step) return;   // sin copia de host no hay cuenta que copiar
    const int64_t n_bid = st.host_step[2];
    *n_bid_out = n_bid;
    uint8_t* p = (uint8_t*) dst;
    cudaMemcpyAsync(p, st.step, strata::kernels::qsa_step_bytes(), cudaMemcpyDeviceToDevice, cs);
    p += strata::kernels::qsa_step_bytes();
    cudaMemcpyAsync(p, st.indexer.tail, (uint64_t) (m.g.idx_block - 1) * (uint64_t) m.g.idx_key_dim * 4,
                    cudaMemcpyDeviceToDevice, cs);
    p += (uint64_t) (m.g.idx_block - 1) * (uint64_t) m.g.idx_key_dim * 4;
    cudaMemcpyAsync(p, st.indexer.pooled + (size_t) n_bid * (size_t) m.g.idx_key_dim,
                    (uint64_t) ((m.batch_size + m.g.idx_block - 1) / m.g.idx_block + 2) * (uint64_t) m.g.idx_key_dim * 4,
                    cudaMemcpyDeviceToDevice, cs);
}

void qsa_layer_restore_from(Qwen4Model& m, Qwen4Layer& Ly, const void* src, int64_t n_bid, void* stream) {
    cudaStream_t cs = (cudaStream_t) stream;
    QsaLayerState& st = Ly.qsa;
    if (!st.k_pool || !src) return;
    const uint8_t* p = (const uint8_t*) src;
    // el n_bid que hay que usar es el que GUARDÓ el snapshot, no el de ahora: el lote pudo completar
    // bloques más, y las filas que hay que devolver están alrededor del n_bid viejo.
    cudaMemcpyAsync(st.step, p, strata::kernels::qsa_step_bytes(), cudaMemcpyDeviceToDevice, cs);
    p += strata::kernels::qsa_step_bytes();
    cudaMemcpyAsync(st.indexer.tail, p, (uint64_t) (m.g.idx_block - 1) * (uint64_t) m.g.idx_key_dim * 4,
                    cudaMemcpyDeviceToDevice, cs);
    p += (uint64_t) (m.g.idx_block - 1) * (uint64_t) m.g.idx_key_dim * 4;
    cudaMemcpyAsync(st.indexer.pooled + (size_t) n_bid * (size_t) m.g.idx_key_dim, p,
                    (uint64_t) ((m.batch_size + m.g.idx_block - 1) / m.g.idx_block + 2) *
                        (uint64_t) m.g.idx_key_dim * 4,
                    cudaMemcpyDeviceToDevice, cs);
}

bool qwen4_snapshot(Qwen4Model& m, void* stream) {
    cudaStream_t cs = (cudaStream_t) stream;
    // los estados recurrentes: el arena entero, en una sola copia
    if (m.state_arena && m.state_arena_bytes)
        cudaMemcpyAsync(m.state_shadow, m.state_arena, m.state_arena_bytes, cudaMemcpyDeviceToDevice, cs);
    // la pila residual: el drafter MTP la relee tras el rollback (su cadena arranca en el ancla)
    if (m.R && m.R_shadow)
        cudaMemcpyAsync(m.R_shadow, m.R, (uint64_t) m.g.hc * (uint64_t) m.g.n_embd * 4, cudaMemcpyDeviceToDevice,
                        cs);
    // el estado del indexer de cada capa QSA
    for (Qwen4Layer& Ly : m.layers) snapshot_qsa_layer(m, Ly, stream);
    // EL PLE, QUE VIVE FUERA DEL ARENA.  Su bloque lee la tabla, mezcla las filas en la pila y avanza la
    // historia de su conv UNA VEZ POR TOKEN - y esa historia no esta en `state_arena`, asi que la copia de
    // arriba no la cubre.  Sin esto una ronda rechazada dejaria el conv del PLE con B filas mas de las que
    // el modelo acepto, y los tokens siguientes convolverian sobre filas que no existen.
    // La ventana del hash (los dos predecesores) avanza igual: se guarda en el host.
    if (m.ple.enabled && m.ple.history && m.ple.history_shadow) {
        cudaMemcpyAsync(m.ple.history_shadow, m.ple.history,
                        (uint64_t) m.g.ple_n_hist() * (uint64_t) m.g.hc_dim() * 4, cudaMemcpyDeviceToDevice, cs);
        m.ple.prev_shadow[0] = m.ple.prev[0];
        m.ple.prev_shadow[1] = m.ple.prev[1];
    }
    return true;
}

/// EL SNAPSHOT DEL BLOQUE MTP, PROPIO.
///
/// El bloque NO comparte estado con el target, asi que su rebobinado va aparte: la cadena se hace dos
/// veces (la primera propone `depth` tokens, la segunda `n+1` tras el rollback), y entre ambas el bloque
/// tiene que volver EXACTAMENTE al punto de partida - su posicion y el estado de su indexer.  El snapshot
/// del target no puede servir para eso (cubrria el estado del bloque DESPUES de la primera cadena).
void qwen4_mtp_snapshot(Qwen4Model& m, void* stream) {
    if (!m.has_mtp) return;
    snapshot_qsa_layer(m, m.mtp, stream);
    m.mtp_pos_shadow = m.mtp_pos;
}

void qwen4_mtp_restore(Qwen4Model& m, void* stream) {
    if (!m.has_mtp) return;
    restore_qsa_layer(m, m.mtp, stream);
    m.mtp_pos = m.mtp_pos_shadow;
}

// LA INSTANTANEA DE LA CONVERSACION (el camino --serve).
//
// Es como la de una ronda especulativa, pero en buffers APARTE: la ronda especulativa ocurre durante la
// generacion, y si compartieran el buffer, al terminar la peticion el estado guardado seria el del
// final de la generacion y no el del final del prompt - que es lo que la peticion siguiente necesita.
//
// LO QUE SE GUARDA: el arena recurrente entera (los estados de las capas GDN), la pila residual, el
// estado del indexer de cada capa QSA, y la historia del bloque PLE con su ventana del hash.  Es todo
// lo que un prefill deja Advanced y que un decode o un prefill posterior vuelven a mover.
void qwen4_conv_snapshot(Qwen4Model& m, void* stream) {
    cudaStream_t cs = (cudaStream_t) stream;
    if (m.state_arena && m.conv_arena && m.state_arena_bytes)
        cudaMemcpyAsync(m.conv_arena, m.state_arena, m.state_arena_bytes, cudaMemcpyDeviceToDevice, cs);
    if (m.R && m.conv_r && m.R_shadow)
        cudaMemcpyAsync(m.conv_r, m.R, (uint64_t) m.g.hc * (uint64_t) m.g.n_embd * 4, cudaMemcpyDeviceToDevice, cs);
    for (Qwen4Layer& Ly : m.layers) qsa_layer_snapshot_to(m, Ly, Ly.conv_snap, &Ly.conv_snap_n_bid, stream);
    if (m.ple.enabled && m.ple.history && m.ple.conv_history) {
        cudaMemcpyAsync(m.ple.conv_history, m.ple.history,
                        (uint64_t) m.g.ple_n_hist() * (uint64_t) m.g.hc_dim() * 4, cudaMemcpyDeviceToDevice, cs);
        m.ple.conv_prev[0] = m.ple.prev[0];
        m.ple.conv_prev[1] = m.ple.prev[1];
    }
}

void qwen4_conv_restore(Qwen4Model& m, void* stream) {
    cudaStream_t cs = (cudaStream_t) stream;
    if (m.state_arena && m.conv_arena && m.state_arena_bytes)
        cudaMemcpyAsync(m.state_arena, m.conv_arena, m.state_arena_bytes, cudaMemcpyDeviceToDevice, cs);
    if (m.R && m.conv_r)
        cudaMemcpyAsync(m.R, m.conv_r, (uint64_t) m.g.hc * (uint64_t) m.g.n_embd * 4, cudaMemcpyDeviceToDevice, cs);
    for (Qwen4Layer& Ly : m.layers) qsa_layer_restore_from(m, Ly, Ly.conv_snap, Ly.conv_snap_n_bid, stream);
    if (m.ple.enabled && m.ple.history && m.ple.conv_history) {
        cudaMemcpyAsync(m.ple.history, m.ple.conv_history,
                        (uint64_t) m.g.ple_n_hist() * (uint64_t) m.g.hc_dim() * 4, cudaMemcpyDeviceToDevice, cs);
        m.ple.prev[0] = m.ple.conv_prev[0];
        m.ple.prev[1] = m.ple.conv_prev[1];
    }
}

void qwen4_restore(Qwen4Model& m, void* stream) {
    cudaStream_t cs = (cudaStream_t) stream;
    if (m.state_arena && m.state_arena_bytes)
        cudaMemcpyAsync(m.state_arena, m.state_shadow, m.state_arena_bytes, cudaMemcpyDeviceToDevice, cs);
    // el PLE, en el mismo orden: su historia vuelve al punto de partida y su ventana del hash tambien
    if (m.ple.enabled && m.ple.history && m.ple.history_shadow) {
        cudaMemcpyAsync(m.ple.history, m.ple.history_shadow,
                        (uint64_t) m.g.ple_n_hist() * (uint64_t) m.g.hc_dim() * 4, cudaMemcpyDeviceToDevice, cs);
        m.ple.prev[0] = m.ple.prev_shadow[0];
        m.ple.prev[1] = m.ple.prev_shadow[1];
    }
    if (m.R && m.R_shadow)
        cudaMemcpyAsync(m.R, m.R_shadow, (uint64_t) m.g.hc * (uint64_t) m.g.n_embd * 4, cudaMemcpyDeviceToDevice,
                        cs);
    for (Qwen4Layer& Ly : m.layers) restore_qsa_layer(m, Ly, stream);
}

void qwen4_reset(Qwen4Model& m, void* stream) {
    // the recurrent states: every GDN layer's state and conv history, back to zero
    if (m.state_arena && m.state_arena_bytes)
        cudaMemsetAsync(m.state_arena, 0, m.state_arena_bytes, (cudaStream_t) stream);
    // the QSA layers' caches (and the MTP block's: its own sequence, its own cache)
    auto reset_qsa = [&](Qwen4Layer& Ly) {
        QsaLayerState& st = Ly.qsa;
        if (!st.k_pool) return;
        const uint64_t kv = (uint64_t) st.max_cells * (size_t) m.g.n_head_kv * (size_t) m.g.head_dim * 2;
        cudaMemsetAsync(st.k_pool, 0, kv, (cudaStream_t) stream);
        cudaMemsetAsync(st.v_pool, 0, kv, (cudaStream_t) stream);
        // LA TABLA DE PAGINAS VUELVE A SER LA IDENTIDAD: logica -> fisica.  A cero, todas las celdas
        // caerian en las ocho primeras filas del pool - sin crash, pero todos los tokens compartiendo celdas.
        {
            std::vector<int32_t> tab((size_t) st.n_pages);
            for (int64_t i = 0; i < st.n_pages; ++i) tab[(size_t) i] = (int32_t) i;
            cudaMemcpyAsync(st.page_table, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice, (cudaStream_t) stream);
        }
        // el slot de repuesto también: es la clave que el lote usa para el bloque de la cola, y sin
        // inicializar sería basura donde la ruta de un token leería ceros
        cudaMemsetAsync(st.indexer.dead, 0, (uint64_t) m.g.idx_key_dim * 4, (cudaStream_t) stream);
        cudaMemsetAsync(st.indexer.tail, 0, (uint64_t) (m.g.idx_block - 1) * (size_t) m.g.idx_key_dim * 4,
                        (cudaStream_t) stream);
        cudaMemsetAsync(st.indexer.pooled, 0,
                        (uint64_t) ((st.max_cells / m.g.idx_block) + 2) * (size_t) m.g.idx_key_dim * 4,
                        (cudaStream_t) stream);
    };
    for (Qwen4Layer& Ly : m.layers) reset_qsa(Ly);
    if (m.has_mtp) reset_qsa(m.mtp);
    // y la posicion del bloque: su secuencia empieza de cero
    m.mtp_pos = 0;
    // el bloque PLE: su historia de la conv y su ventana de hash son de la SECUENCIA, asi que una
    // secuencia nueva empieza con la historia a cero y sin predecesores
    if (m.ple.history)
        cudaMemsetAsync(m.ple.history, 0, (uint64_t) m.g.ple_n_hist() * (uint64_t) m.g.hc_dim() * 4,
                        (cudaStream_t) stream);
    m.ple.prev[0] = -1;
    m.ple.prev[1] = -1;
}

/// EL BLOQUE PLE, PARA UN TOKEN.
///
/// La cadena es: el hash (en host, porque ggml no tiene int64 ni xor) -> los indices de fila -> la lectura
/// de la tabla (el fichero mapeado, en host) -> las filas al device -> el bloque -> la historia de la conv.
///
/// La ventana del hash son el token y sus dos predecesores, y el corte por EOS lo aplica `ngram_rows` (que
/// ya esta portado): el predecesor que falta se lee como EOS, y el EOS de en medio corta lo que hay detras.
static void ple_step(Qwen4Model& m, int token, void* stream) {
    PleState& p = m.ple;
    const Geometry& g = m.g;
    const int n_heads = (int) g.ple_n_heads();

    // 1. el hash: los indices de las filas que este token lee
    strata::kernels::PleConsts c{};
    // PleConsts::mult tiene NGRAM_SIZE (3) entradas: un fichero con una ventana mayor no cabe en el hash
    // que el motor trae, y es un error que hay que decir, no un desbordamiento.
    for (int i = 0; i < 3 && i < g.ple_ngram_size; ++i) c.mult[i] = g.ple_mult[i];
    for (int i = 0; i < 16; ++i) {
        // The cut token and the draft's stand-in are the FILE's, and they are part of the hash: reading the
        // artifact's constants instead would cut at a token this file does not use.
        c.eos = (int32_t) g.ple_eos_token_id;
        c.image_tok = (int32_t) g.ple_image_token_id;
        c.vocab[i] = g.ple_head_vocab[i];
        c.offset[i] = g.ple_head_offset[i];
    }
    int32_t tok = (int32_t) token;
    // `ngram_rows` espera los predecesores DEL MAS ANTIGUO AL MAS NUEVO (la ventana es [token, el mas
    // nuevo, el mas antiguo]) y `p.prev` guarda el mas reciente en el indice 0: el orden se invierte aqui.
    int32_t prev[2] = {p.prev[1], p.prev[0]};
    uint32_t ids[16] = {0};
    strata::kernels::ngram_rows(&tok, prev, 1, c, ids);

    // 2. la lectura de la tabla (host): las dieciseis filas, como un vector de n_embd
    p.table.gather(ids, n_heads, p.rows_host);

    // 3. al device, y el bloque
    cudaMemcpyAsync(p.rows, p.rows_host, (uint64_t) g.n_embd * 4, cudaMemcpyHostToDevice, (cudaStream_t) stream);
    strata::kernels::PleWeights w;
    w.key_bf16 = p.key_bf16;
    w.value_bf16 = p.value_bf16;
    w.norm_key = p.norm_key;
    w.norm_query = p.norm_query;
    w.norm_conv = p.norm_conv;
    w.conv1d_f16 = p.conv1d;
    w.conv1d_is_bf16 = p.conv1d_is_bf16;
    strata::kernels::PleOut out;
    // `normalized` NO puede vivir dentro del workspace: el bloque rechaza un output que lo solape.
    out.normalized = p.normalized;
    strata::kernels::set_last_stage("ple (bloque)");
    strata::kernels::ple_block(p.rows, m.R, p.history, w, out, p.scratch, stream, ple_geom(g));

    // 4. la historia de la conv avanza con la fila normalizada de este token
    strata::kernels::ple_history_advance(p.history, p.normalized, stream, ple_geom(g));

    // 5. la ventana del hash: este token pasa a ser el predecesor mas reciente
    p.prev[1] = p.prev[0];
    p.prev[0] = token;
}

void qwen4_decode(Qwen4Model& m, int token, int64_t pos, void* stream) {
    // the embedding row, read on the HOST: one row at a time, because the whole table does not fit next to the
    // layers.  `decode_host` writes host memory, so the row goes through a host buffer to reach the device.
    std::vector<float> row((size_t) m.g.n_embd);
    k::decode_host((int) m.embd_type, m.embd + (size_t) token * (size_t) m.embd_row_bytes, (size_t) m.g.n_embd,
                   row.data());
    cudaMemcpyAsync(m.h, row.data(), (uint64_t) m.g.n_embd * 4, cudaMemcpyHostToDevice, (cudaStream_t) stream);

    const bool hc = m.g.hc > 0 && m.R != nullptr;
    if (hc) {
        // la condición inicial de la referencia: el embedding de ESTE token difundido a cada stream de la
        // pila.  Es POR TOKEN: la pila no se arrastra de un token al siguiente (el upstream la construye
        // como repeat_4d del embedding, y el motor hace broadcast_streams por token).
        broadcast_streams(m.h, m.R, m.g.n_embd, m.g.hc, 1, stream);
    }

    for (int64_t l = 0; l < m.g.n_layers; ++l) {
        Qwen4Layer& Ly = m.layers[(size_t) l];
        // el pool de expertos: la capa necesita saber cuál es (la clave del pool es (capa, experto))
        m.scratch.pool = &m.pool;
        m.scratch.layer_index = (int) l;
        // el bloque PLE: al PRINCIPIO de la capa que lo declara, la pila residual se actualiza con la
        // lectura de las filas n-gram.  Es lo que hace la referencia (llama.cpp: `res_hc = build_ple(...)`
        // dentro del bucle de capas, antes de la capa).
        if (hc && m.ple.enabled && l == m.g.ple_layer) ple_step(m, token, stream);
        if (hc) {
            layer_step_hc(m.blas, m.g, Ly.w, m.g.is_qsa(l), &Ly.gdn, &Ly.qsa, m.scratch, m.R, pos, 0,
                          (float) m.g.rms_eps, stream);
            // el tap del drafter: la media de las hc streams de R tras el write de esta capa (el mismo
            // valor que df2_tap_gr da con el write pendiente: R + bo * 2*sigmoid(inject/hc), promediado)
            if (m.taps && l < (int64_t) m.tap_slot.size() && m.tap_slot[(size_t) l] >= 0) {
                float* row = m.taps + (size_t) (pos % m.taps_cap) * (size_t) m.n_taps * (size_t) m.g.n_embd +
                             (size_t) m.tap_slot[(size_t) l] * (size_t) m.g.n_embd;
                strata::kernels::df2_tap_rows(m.R, row, (int64_t) m.n_taps * m.g.n_embd, m.g.n_embd, m.g.hc, 1,
                                              stream);
            }
        } else {
            layer_step(m.blas, m.g, Ly.w, m.g.is_qsa(l), &Ly.gdn, &Ly.qsa, m.scratch, m.h, m.h, pos, 0,
                       (float) m.g.rms_eps, stream);
        }
    }

    // the head: the final norm, then the output matrix
    if (hc) {
        // el mixer final: gr_read con los output_hc_* y w_inject NULL (no hay write-back que portear),
        // y su `mixed` es lo que lee la matriz de salida.  Sustituye a la norma final final.
        if (!m.R || !m.out_hc_norm || !m.out_hc_down || !m.out_hc_up || !m.h || !m.scratch.gr.xn) {
            std::fprintf(stderr, "maya-ik2: final mixer (un token): R=%p norm=%p down=%p up=%p h=%p xn=%p\n",
                         (const void*) m.R, (const void*) m.out_hc_norm, (const void*) m.out_hc_down,
                         (const void*) m.out_hc_up, (void*) m.h, (void*) m.scratch.gr.xn);
            std::exit(1);
        }
        const strata::kernels::GrShapes gs{m.g.n_embd, m.g.hc, m.g.hc_lr};
        strata::kernels::gr_read(m.R, m.out_hc_norm, m.out_hc_down, m.out_hc_up, nullptr,
                                 (float) m.g.rms_eps, gs, m.scratch.gr, m.h, nullptr, stream);
    } else {
        // the final norm, IN PLACE: the stream's last step is the head, so nothing downstream reads it
        strata::kernels::rms_norm_weighted(m.h, m.out_norm, 1, m.g.n_embd, (float) m.g.rms_eps, stream);
    }
    strata::kernels::f32_to_f16_bulk(m.h, m.h16, m.g.n_embd, stream);
    head::project(m.head_view(), m.blas, m.h16, 1, m.logits, (int64_t) m.g.n_vocab, stream);
    // EL SESGO, DESPUES DE LA CABEZA.  Antes de la cabeza no sesgaria nada (la cabeza lo mezclaría con todo
    // lo demas) y despues del muestreo ya no habria nada que sesgar.
    guard_apply(m, m.logits, 1, stream);
}

// EL LOTE, Y SI SOLO HACE FALTA LA ULTIMA FILA.
//
// `last_only` es el modo del PRE-FILL: el prompt entero se procesa, pero de sus filas solo interesa la
// ultima (la que predice lo que sigue).  La cabeza se lanza entonces sobre UNA fila - la fila B-1 - y no
// sobre B: el GEMM de la cabeza es (n_vocab, n_embd), la matriz mas grande del modelo, y multiplicarla
// por B filas para descartar B-1 es el trabajo mas caro que se puede tirar.
static void decode_batch_impl(Qwen4Model& m, const int* tokens, int B, int64_t pos0, bool last_only,
                               void* stream);

void qwen4_decode_batch(Qwen4Model& m, const int* tokens, int B, int64_t pos0, void* stream) {
    decode_batch_impl(m, tokens, B, pos0, false, stream);
}

void qwen4_decode_batch_last(Qwen4Model& m, const int* tokens, int B, int64_t pos0, void* stream) {
    decode_batch_impl(m, tokens, B, pos0, true, stream);
}

/// EL PLE EN UN TROZO.
///
/// El bloque es de UN token (su conv tiene una historia que avanza token a token, y su hash una ventana
/// que corre), asi que aqui se llama B veces, en orden: la historia de la conv avanza dentro del trozo y
/// la ventana del hash toma el token anterior del propio trozo.
///
/// La lectura de la tabla es de HOST (el fichero esta mapeado), asi que son B lecturas de dieciseis
/// filas: es la tarifa del PLE, no un coste de la GPU.
static void ple_step_batch(Qwen4Model& m, const int* tokens, int B, void* stream) {
    PleState& p = m.ple;
    const Geometry& g = m.g;
    const int n_heads = (int) g.ple_n_heads();
    const int64_t ne = g.n_embd;

    strata::kernels::PleConsts c{};
    for (int i = 0; i < 3 && i < g.ple_ngram_size; ++i) c.mult[i] = g.ple_mult[i];
    for (int i = 0; i < 16; ++i) {
        // The cut token and the draft's stand-in are the FILE's, and they are part of the hash: reading the
        // artifact's constants instead would cut at a token this file does not use.
        c.eos = (int32_t) g.ple_eos_token_id;
        c.image_tok = (int32_t) g.ple_image_token_id;
        c.vocab[i] = g.ple_head_vocab[i];
        c.offset[i] = g.ple_head_offset[i];
    }
    strata::kernels::PleWeights w;
    w.key_bf16 = p.key_bf16;
    w.value_bf16 = p.value_bf16;
    w.norm_key = p.norm_key;
    w.norm_query = p.norm_query;
    w.norm_conv = p.norm_conv;
    w.conv1d_f16 = p.conv1d;
    w.conv1d_is_bf16 = p.conv1d_is_bf16;

    // la ventana corre por el trozo: el predecesor mas reciente al principio es el del token anterior
    int32_t prev[2] = {p.prev[1], p.prev[0]};   // del mas antiguo al mas nuevo
    for (int t = 0; t < B; ++t) {
        const int32_t tok = (int32_t) tokens[t];
        uint32_t ids[16] = {0};
        strata::kernels::ngram_rows(&tok, prev, 1, c, ids);
        p.table.gather(ids, n_heads, p.rows_host);
        cudaMemcpyAsync(p.rows, p.rows_host, (uint64_t) ne * 4, cudaMemcpyHostToDevice, (cudaStream_t) stream);
        strata::kernels::PleOut out;
        out.normalized = p.normalized;
        strata::kernels::set_last_stage("ple (bloque, lote)");
        strata::kernels::ple_block(p.rows, m.batch.R + (size_t) t * (size_t) g.hc * (size_t) ne, p.history, w, out,
                                   p.scratch, stream, ple_geom(g));
        strata::kernels::ple_history_advance(p.history, p.normalized, stream, ple_geom(g));
        prev[1] = prev[0];
        prev[0] = tok;
    }
    p.prev[0] = prev[0];
    p.prev[1] = prev[1];
}

static void decode_batch_impl(Qwen4Model& m, const int* tokens, int B, int64_t pos0, bool last_only,
                               void* stream) {
    if (!tokens || B <= 0 || B > (int) m.batch_size) return;
    const int64_t ne = m.g.n_embd;

    // ---- los embeddings: leídos en el HOST, fila a fila (la tabla entera no cabe al lado de las capas).
    std::vector<float> rows((size_t) B * (size_t) ne);
    for (int t = 0; t < B; ++t)
        k::decode_host((int) m.embd_type, m.embd + (size_t) tokens[t] * (size_t) m.embd_row_bytes, (size_t) ne,
                       rows.data() + (size_t) t * (size_t) ne);
    cudaMemcpyAsync(m.batch.h, rows.data(), (size_t) B * (size_t) ne * 4, cudaMemcpyHostToDevice,
                    (cudaStream_t) stream);
    // DIAGNOSTICO: los embeddings del primer token, para ver si la fila sale a cero desde aqui o en las capas.
    if (B > 0 && ne > 0) {
        std::printf("maya-ik2: prefill embd[0] (primeros 8):");
        for (int j = 0; j < 8 && j < (int) ne; ++j) std::printf(" %g", rows[(size_t) j]);
        std::printf("\n");
    }

    // `m.batch.R`, no `m.R`: este camino usa la pila del LOTE.  Con `m.R` la condicion podia salir falsa
    // y entonces el `else` de mas abajo usaba `m.out_norm`, que con hiper-conexiones es nulo (el loader no
    // lo lee: el papel de la norma final lo hace `gr_read`).  Los dos buffers se reservan juntos, asi que
    // hoy las dos condiciones dan lo mismo; la que se lee aqui es la del buffer que se usa.
    const bool hc = m.g.hc > 0 && m.batch.R != nullptr;

    // ---- la pila de cada token: SU embedding, difundido a cada stream (la referencia: repeat_4d)
    if (hc) broadcast_streams(m.batch.h, m.batch.R, ne, m.g.hc, B, stream);

    // ---- las capas
    for (int64_t l = 0; l < m.g.n_layers; ++l) {
        Qwen4Layer& Ly = m.layers[(size_t) l];
        // el pool de expertos: la capa necesita saber cuál es (la clave del pool es (capa, experto))
        m.scratch.pool = &m.pool;
        m.scratch.layer_index = (int) l;
        // el bloque PLE: al principio de la capa que lo declara, como en el decode de un token
        if (hc && m.ple.enabled && l == m.g.ple_layer) ple_step_batch(m, tokens, B, stream);
        layer_step_batch(m.blas, m.g, Ly.w, m.g.is_qsa(l), &Ly.gdn, &Ly.qsa, m.scratch, m.batch, B, m.batch.R,
                         pos0, (float) m.g.rms_eps, stream);
        // el tap del drafter de cada token de la capa: la media de sus hc streams, lo mismo que graba el
        // decode de un token (la referencia es df2_tap_gr con el write pendiente)
        if (hc && m.taps && l < (int64_t) m.tap_slot.size() && m.tap_slot[(size_t) l] >= 0) {
            for (int t = 0; t < B; ++t) {
                float* row = m.taps + (size_t) ((pos0 + t) % m.taps_cap) * (size_t) m.n_taps * (size_t) m.g.n_embd +
                             (size_t) m.tap_slot[(size_t) l] * (size_t) m.g.n_embd;
                strata::kernels::df2_tap_rows(m.batch.R + (size_t) t * (size_t) m.g.hc * ne, row,
                                              (int64_t) m.n_taps * (size_t) m.g.n_embd, ne, m.g.hc, 1, stream);
            }
        }
    }

    // ---- la cabeza: el mixer final (o la norma final) y la matriz de salida, en lote
    strata::kernels::set_last_stage("mixer final (lote)");
    if (hc) {
        // el mixer final lee la pila del token y no escribe de vuelta (no hay write-back que portear)
        if (!m.batch.R || !m.out_hc_norm || !m.out_hc_down || !m.out_hc_up || !m.batch.h ||
            !m.scratch.gr.xn) {
            std::fprintf(stderr, "maya-ik2: final mixer (lote): R=%p norm=%p down=%p up=%p h=%p xn=%p\n",
                         (const void*) m.batch.R, (const void*) m.out_hc_norm, (const void*) m.out_hc_down,
                         (const void*) m.out_hc_up, (void*) m.batch.h, (void*) m.scratch.gr.xn);
            std::exit(1);
        }
        const strata::kernels::GrShapes gs{ne, m.g.hc, m.g.hc_lr};
        for (int t = 0; t < B; ++t)
            strata::kernels::gr_read(m.batch.R + (size_t) t * m.g.hc * ne, m.out_hc_norm, m.out_hc_down, m.out_hc_up,
                                     nullptr, (float) m.g.rms_eps, gs, m.scratch.gr, m.batch.h + (size_t) t * ne,
                                     nullptr, stream);
    } else {
        strata::kernels::rms_norm_weighted(m.batch.h, m.out_norm, B, (int) ne, (float) m.g.rms_eps, stream);
    }
    strata::kernels::f32_to_f16_bulk(m.batch.h, m.batch.h16, (size_t) B * (size_t) ne, stream);
    if (last_only) {
        // SOLO LA ULTIMA FILA: la del token que predice lo que sigue.  El GEMM de la cabeza es la matriz mas
        // grande del modelo, asi que multiplicarla por B filas para tirar B-1 es el trabajo mas caro que se
        // puede descartar.
        strata::kernels::set_last_stage("cabeza (la ultima fila)");
        head::project(m.head_view(), m.blas, m.batch.h16 + (size_t) (B - 1) * (size_t) ne, 1, m.last_logits,
                      (int64_t) m.g.n_vocab, stream);
        guard_apply(m, m.last_logits, 1, stream);
    } else {
        strata::kernels::set_last_stage("cabeza (el lote entero)");
        head::project(m.head_view(), m.blas, m.batch.h16, B, m.logits_batch, (int64_t) m.g.n_vocab, stream);
        guard_apply(m, m.logits_batch, B, stream);
    }
}

// EL PRE-FILL: el prompt entero, en trozos.
//
// POR QUE EL PROMPT NO ES UN LOTE MAS.  Un lote especulativo se puede deshacer (el snapshot devuelve el
// estado); un prompt no, todo lo que se procesa se queda.  Asi que aqui no hay snapshot ni rollback: el
// trozo se camina y el estado queda como lo dejaria una pasada token a token.
//
// LA CABECERA SOLO DE LA ULTIMA FILA.  De las B filas del trozo solo la ultima predice algo (la que
// sigue al prompt); las otras B-1 se descartan.  Con la cabeza entera (n_vocab, n_embd) - la matriz mas
// grande del modelo - multiplicarla por B filas para tirar B-1 es el trabajo mas caro que se puede tirar.
//
// EL TROZO ES UNA SECUENCIA.  Los tokens ocupan las posiciones pos0, pos0+1, ... y el recurrence del GDN y
// la cache de la QSA avanzan a lo largo del trozo: el trozo es una secuencia, no un conjunto.
int64_t qwen4_prefill(Qwen4Model& m, const int* tokens, int64_t n_tokens, int64_t pos0, void* stream,
                      PrefillProgress on, void* ctx) {
    if (!tokens || n_tokens <= 0) return 0;
    const int64_t B = m.batch_size;
    int64_t done = 0;
    while (done < n_tokens) {
        // la cache de la QSA tiene celdas: un token en la posicion p ocupa la celda p
        const int64_t room = m.qsa_max_cells > 0 ? m.qsa_max_cells - (pos0 + done) : n_tokens - done;
        if (room <= 0) break;
        int64_t chunk = n_tokens - done;
        if (chunk > B) chunk = B;
        if (chunk > room) chunk = room;
        const bool last = (done + chunk >= n_tokens);
        if (last)
            qwen4_decode_batch_last(m, tokens + done, (int) chunk, pos0 + done, stream);
        else
            qwen4_decode_batch(m, tokens + done, (int) chunk, pos0 + done, stream);
        done += chunk;
        if (on) on(done, n_tokens, ctx);
    }
    // LOS LOGITS DEL PROMPT.  La cabeza del prefill deja la ultima fila en `last_logits`; el bucle de
    // generacion los lee de `logits`, asi que se copian ahi.  (Un DeviceToDevice de 600 KB: nada.)
    if (done > 0 && m.last_logits && m.logits)
        cudaMemcpyAsync(m.logits, m.last_logits, (size_t) m.g.n_vocab * 4, cudaMemcpyDeviceToDevice,
                        (cudaStream_t) stream);
    return done;
}

}  // namespace ik2::qwen4
