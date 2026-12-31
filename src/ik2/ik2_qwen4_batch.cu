// src/ik2/ik2_qwen4_batch.cu - the qwen4exp forward over a batch of tokens.
//
// The batched counterpart of ik2_qwen4_layer.cu's single-token step.  What it batches and what it does not
// is written down in the header; the short version is that the DENSE work is done with B rows at a time and
// the STATEFUL work (the GDN's recurrence, the QSA's cache) walks the chunk in order.
//
// THE THREE KERNELS HERE that have no single-token counterpart are the closing norm of the GDN half, the
// shared expert's middle product, and the broadcast of the embeddings into the stacks.  Everything else is
// a call to a kernel that already exists, with the chunk's width.
#include "ik2_qwen4_batch.cuh"

#include "ik2_qwen4_probe.cuh"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#include "ik2_kernels.cuh"
#include "ik2_qwen4_prefill.cuh"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/stage.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/router_top10.hpp"

namespace ik2::qwen4 {

namespace {

/// dst[i] = a[i] + b[i] - the plain residual, for the model without a gated residual.
///
/// The gated residual's path does not come here: its write-back is the mixer's, and the mixer's gate is
/// per stream.
__global__ void add_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ dst,
                           int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = a[i] + b[i];
}

/// R[t][c][i] = emb[t][i] - every token's stack starts as its own embedding.
///
/// The reference's `res_hc = repeat_4d(inpL, n_embd, hc, n_tokens)` and the engine's `broadcast_streams`.
__global__ void broadcast_streams_kernel(const float* __restrict__ emb, float* __restrict__ R, int64_t n,
                                         int64_t hc) {
    const int64_t t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * hc) return;
    R[(size_t) t * n * hc + i] = emb[(size_t) t * n + i % n];
}

/// The GDN half's closing norm, over a chunk: y[t][h*S+i] = o[t][h*S+i] * rsqrt(mean(o^2) + eps) *
/// ssm_norm[i] * sigmoid(z[t][h*S+i]).
///
/// The accumulation is in DOUBLE, like the single-token kernel's (src/kernels/cuda/gdn.cu): the sum of S
/// squares in float loses the low bits that the reciprocal square root then amplifies.
__global__ void gdn_out_norm_batch_kernel(const float* __restrict__ o, const float* __restrict__ z,
                                          const float* __restrict__ ssm_norm, float* __restrict__ y, int64_t S,
                                          int64_t hv, float eps, int64_t T) {
    const int64_t t = blockIdx.y;
    const int64_t h = blockIdx.x;
    const float* po = o + (size_t) t * hv * S + (size_t) h * S;
    const float* pz = z + (size_t) t * hv * S + (size_t) h * S;
    float* py = y + (size_t) t * hv * S + (size_t) h * S;
    double acc = 0.0;
    for (int64_t i = threadIdx.x; i < S; i += blockDim.x) acc += (double) po[i] * (double) po[i];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ double ssum;
    if (threadIdx.x == 0) ssum = acc;
    __syncthreads();
    const float inv = (float) (1.0 / sqrt(ssum / (double) S + (double) eps));
    for (int64_t i = threadIdx.x; i < S; i += blockDim.x)
        py[i] = po[i] * inv * ssm_norm[i] * (1.0f / (1.0f + __expf(-pz[i])));
}

/// out[t][j] = silu(gate[t][j]) * up[t][j] - the shared expert's middle step, over the chunk.
__global__ void silu_mul_batch_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                      float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    out[i] = (g / (1.0f + __expf(-g))) * up[i];
}

/// out[t][j] = x[t][j] * s[t] - the shared expert's scalar gate, over the chunk.
__global__ void scale_by_device_batch_kernel(const float* __restrict__ x, const float* __restrict__ s,
                                             float* __restrict__ out, int64_t n, int64_t stride) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t t = i / stride;
    out[i] = x[i] * s[t];
}

}  // namespace

void broadcast_streams(const float* emb, float* R, int64_t n_embd, int64_t hc, int64_t n_tok, void* stream) {
    if (!emb || !R || n_embd <= 0 || hc <= 0 || n_tok <= 0) return;
    const int threads = 256;
    const int64_t blocks = (n_embd * hc + threads - 1) / threads;
    dim3 grid((unsigned) blocks, (unsigned) n_tok);
    broadcast_streams_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(emb, R, n_embd, hc);
}

void layer_step_batch(cublasHandle_t blas, const Geometry& g, const LayerWeights& w, bool is_qsa, GdnState* gdn_st,
                      QsaLayerState* qsa_st, LayerScratch& s, BatchScratch& bs, int64_t B, float* R, int64_t pos0,
                      float eps, void* stream) {
    const int64_t ne = g.n_embd;
    const int64_t cc = g.ssm_conv_channels;
    const int64_t vd = g.ssm_value_dim;
    const int64_t hv = g.ssm_v_heads;
    const int64_t hk = g.ssm_k_heads;
    const int64_t S = g.ssm_state_size;
    const bool hc = g.hc > 0;
    const int threads = 256;
    const int64_t blocks = (ne + threads - 1) / threads;
    if (B <= 0) return;

    // Un peso de hc nulo no se ve: `gr_norm_kernel` lo desreferencia y CUDA devuelve un acceso ilegal
    // con una direccion (0x80 = elemento 32 de un puntero nulo) que no dice CUAL de los cinco es.  Esta
    // guarda lo convierte en un mensaje con el nombre del tensor.  Un `if (!p)` por capa y por mitad es
    // nada frente a los cientos de lanzamientos que vienen detras.
    auto req = [&](const void* p, const char* what) {
        if (p != nullptr) return;
        std::fprintf(stderr, "maya-ik2: layer %lld: %s is null (the load reported success, so this is a bug)\n",
                     (long long) s.layer_index, what);
        std::exit(1);
    };

    // ---- la mitad de atención: el mixer colapsa cada pila a su vector
    if (hc) {
        req(R, "R (the batch residual stack)");
        req(w.hc_attn_norm, "hc_attn_norm");
        req(w.hc_attn_down, "hc_attn_down");
        req(w.hc_attn_up, "hc_attn_up");
        req(w.hc_attn_inject, "hc_attn_inject");
        req(bs.h_norm, "the batch scratch's h_norm");
        req(bs.inject, "the batch scratch's inject");
        req(s.gr.xn, "the gr workspace's xn");
        req(s.gr.xq, "the gr workspace's xq");
        req(s.gr.lq, "the gr workspace's lq");
        req(s.gr.gated, "the gr workspace's gated");
        req(s.gr.lo, "the gr workspace's lo");
        // IK2_GR_DUMP=1: lo que el kernel de hc va a recibir, en el camino de LOTE (el del prefill, que
        // es donde aparece el primer fallo).  Sin esto, un puntero nulo se ve como un acceso ilegal con
        // una direccion que no dice cual de los cinco es.
        // La capa 0 del lote imprime SIEMPRE (son tres lineas por trozo, no por capa): sin eso, un
        // fallo en gr_norm_kernel deja una direccion que no dice cual de los cinco punteros es nulo,
        // porque R[32] y w_norm[32] caen en el mismo offset cuando c = 0.
        static const bool gr_dump = true;
        // La capa 0 siempre; cualquier otra capa SÓLO si algo va nulo, para que un nulo que aparece más
        // tarde no se escape y la salida no crezca sin límite.
        const bool gr_null = R == nullptr || w.hc_attn_norm == nullptr || w.hc_attn_down == nullptr ||
                             w.hc_attn_up == nullptr || w.hc_attn_inject == nullptr || bs.h_norm == nullptr ||
                             bs.lo == nullptr || bs.gated == nullptr || bs.inject == nullptr;
        if (gr_dump && (s.layer_index == 0 || gr_null)) {
            std::fprintf(stderr,
                         "ik2: batch layer %lld gr: R=%p norm=%p down=%p up=%p inject=%p | mixed=%p lo=%p "
                         "gated=%p in=%p | ws.bytes=%zu need=%zu B=%lld n_embd=%lld hc=%lld hc_lr=%lld%s\n",
                         (long long) s.layer_index, (const void*) R, (const void*) w.hc_attn_norm,
                         (const void*) w.hc_attn_down, (const void*) w.hc_attn_up, (const void*) w.hc_attn_inject,
                         (void*) bs.h_norm, (void*) bs.lo, (void*) bs.gated, (void*) bs.inject, s.gr.bytes,
                         strata::kernels::gr_workspace_bytes({ne, g.hc, g.hc_lr}), (long long) B, (long long) ne,
                         (long long) g.hc, (long long) g.hc_lr, gr_null ? "   <-- NULO" : "");
        }
        const strata::kernels::GrShapes gs{ne, g.hc, g.hc_lr};
        strata::kernels::gr_read_multi(R, w.hc_attn_norm, w.hc_attn_down, w.hc_attn_up, w.hc_attn_inject, eps, gs,
                                       s.gr, bs.xn, bs.lo, bs.gated, bs.h_norm, bs.inject, (int) B, stream);
        strata::kernels::set_last_stage((int) s.layer_index, "gr_read (atencion, lote)");
    } else {
        // la norma es IN PLACE: se copia primero, porque el stream mismo es la entrada de las dos mitades
        cudaMemcpyAsync(bs.h_norm, bs.h, (size_t) B * (size_t) ne * 4, cudaMemcpyDeviceToDevice,
                        (cudaStream_t) stream);
        strata::kernels::rms_norm_weighted(bs.h_norm, w.attn_norm, B, (int) ne, eps, stream);
    }
    strata::kernels::f32_to_f16_bulk(bs.h_norm, bs.h_norm16, (size_t) B * (size_t) ne, stream);

    if (is_qsa) {
        // la atención completa, EN LOTE.  El trozo es una SECUENCIA: cada token ve las celdas anteriores y
        // ninguna posterior, así que el indexer, la selección y la recogida leen los recuentos de cada token
        // de su propio step - y por eso el lanzamiento es uno para todo el trozo y no uno por token.
        strata::kernels::set_last_stage((int) s.layer_index, "qsa (atencion, lote)");
        qsa_layer_step_batch(blas, g, w.qsa, *qsa_st, bs.qsa, bs.h_norm, bs.h_norm16, bs.attn_out, pos0, B, 0,
                              stream);
    } else {
        // la atención lineal: las proyecciones en lote y el recurrence en un kernel que camina el trozo.
        // Las dos puertas BF16 son matrices pequeñas (h_v columnas), y su GEMV multi es un bucle: no
        // importa.
        strata::kernels::set_last_stage((int) s.layer_index, "gdn (atencion lineal, lote)");
        k::gemm16(blas, w.gdn.w_qkv, (int) cc, (int) ne, bs.h_norm16, (int) B, bs.qkv, (int) cc);
        k::gemm16(blas, w.gdn.w_gate, (int) vd, (int) ne, bs.h_norm16, (int) B, bs.z, (int) vd);
        strata::kernels::bf16_gemv_fp32_mmvf_multi(bs.h_norm, ne, w.gdn.w_alpha, bs.ab, 2 * hv, ne, hv, (int) B,
                                                   stream);
        strata::kernels::bf16_gemv_fp32_mmvf_multi(bs.h_norm, ne, w.gdn.w_beta, bs.ab + hv, 2 * hv, ne, hv, (int) B,
                                                   stream);
        // las puertas, la conv causal, la norma L2 y el recurrence: los kernels del PRE-FILL, que son la
        // misma aritmética sobre un trozo en vez de sobre un token.
        strata::kernels::set_last_stage((int) s.layer_index, "gdn (puertas, lote)");
        gdn_gates(bs.ab, w.ssm_dt, w.ssm_a, bs.gate, bs.beta, B, hv, stream);
        gdn_conv(gdn_st->conv_state, bs.qkv, w.ssm_conv, bs.conv, B, cc, stream);
        GdnChunkGeom gg;
        gg.h_k = hk;
        gg.h_v = hv;
        gg.s = S;
        gg.c = cc;
        gdn_l2(bs.conv, B, gg, eps, stream);
        strata::kernels::set_last_stage((int) s.layer_index, "gdn (recurrencia, lote)");
        gdn_recurrence(gdn_st->state, bs.conv, bs.gate, bs.beta, bs.oc, B, gg, stream);
        // EL PROBE DENTRO DE LA MITAD GDN: `bs.oc` es la lectura de la RECURRENCIA, antes de la norma de
        // cierre.  Con este probe, un NaN aqui significa "la recurrencia", y un `bs.y` malo con este
        // limpio significa "la norma de cierre".
        probe_finite(s.layer_index, "lote: gdn (recurrencia) oc", bs.oc, B * vd, stream);
        // el norm de cierre: y = rms_norm(o) * ssm_norm * sigmoid(z)
        {
            dim3 grid((unsigned) hv, (unsigned) B);
            gdn_out_norm_batch_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(bs.oc, bs.z, w.ssm_norm, bs.y,
                                                                                  (int) S, hv, eps, B);
        }
        probe_finite(s.layer_index, "lote: gdn (norm de cierre) y", bs.y, B * vd, stream);
        strata::kernels::f32_to_f16_bulk(bs.y, bs.y16, (size_t) B * (size_t) vd, stream);
        k::gemm16(blas, w.gdn.w_out, (int) ne, (int) vd, bs.y16, (int) B, bs.attn_out, (int) ne);
    }

    // EL PROBE DE LA ATENCION: la salida de la mitad de atencion, antes de que se sume a la residual.  Es el
    // primer sitio donde un numero puede volverse no finito en el PRE-FILL (el camino del lote).
    probe_finite(s.layer_index, "lote: atencion attn_out", bs.attn_out, B * ne, stream);

    // ---- el write-back de la atención: cada pila recibe su propia contribución
    if (hc) {
        const strata::kernels::GrShapes gs{ne, g.hc, g.hc_lr};
        strata::kernels::gr_write_multi(R, bs.attn_out, bs.inject, gs, R, (int) B, stream);
        strata::kernels::set_last_stage((int) s.layer_index, "gr_write (atencion, lote)");
    } else {
        // la residual plana: el stream más la contribución, fila a fila
        for (int64_t t = 0; t < B; ++t)
            add_kernel<<<(unsigned) blocks, threads, 0, (cudaStream_t) stream>>>(bs.h + t * ne, bs.attn_out + t * ne,
                                                                                bs.h + t * ne, ne);
    }

    // ---- la mitad MoE: la segunda lectura del mixer (o la norma plana)
    if (hc) {
        req(R, "R (the batch residual stack)");
        req(w.hc_ffn_norm, "hc_ffn_norm");
        req(w.hc_ffn_down, "hc_ffn_down");
        req(w.hc_ffn_up, "hc_ffn_up");
        req(w.hc_ffn_inject, "hc_ffn_inject");
        req(bs.f_norm, "the batch scratch's f_norm");
        req(bs.inject, "the batch scratch's inject");
        req(s.gr.xn, "the gr workspace's xn");
        req(s.gr.xq, "the gr workspace's xq");
        req(s.gr.lq, "the gr workspace's lq");
        req(s.gr.gated, "the gr workspace's gated");
        req(s.gr.lo, "the gr workspace's lo");
        static const bool gr_dump2 = true;
        const bool gr_null2 = R == nullptr || w.hc_ffn_norm == nullptr || w.hc_ffn_down == nullptr ||
                              w.hc_ffn_up == nullptr || w.hc_ffn_inject == nullptr || bs.f_norm == nullptr ||
                              bs.lo == nullptr || bs.gated == nullptr || bs.inject == nullptr;
        if (gr_dump2 && (s.layer_index == 0 || gr_null2)) {
            std::fprintf(stderr,
                         "ik2: batch layer %lld gr ffn: R=%p norm=%p down=%p up=%p inject=%p | mixed=%p%s\n",
                         (long long) s.layer_index, (const void*) R, (const void*) w.hc_ffn_norm,
                         (const void*) w.hc_ffn_down, (const void*) w.hc_ffn_up, (const void*) w.hc_ffn_inject,
                         (void*) bs.f_norm, gr_null2 ? "   <-- NULO" : "");
        }
        const strata::kernels::GrShapes gs{ne, g.hc, g.hc_lr};
        strata::kernels::set_last_stage((int) s.layer_index, "gr_read (ffn, lote)");
        strata::kernels::gr_read_multi(R, w.hc_ffn_norm, w.hc_ffn_down, w.hc_ffn_up, w.hc_ffn_inject, eps, gs,
                                       s.gr, bs.xn, bs.lo, bs.gated, bs.f_norm, bs.inject, (int) B, stream);
    } else {
        cudaMemcpyAsync(bs.f_norm, bs.h, (size_t) B * (size_t) ne * 4, cudaMemcpyDeviceToDevice,
                        (cudaStream_t) stream);
        strata::kernels::rms_norm_weighted(bs.f_norm, w.ffn_norm, B, (int) ne, eps, stream);
    }
    strata::kernels::f32_to_f16_bulk(bs.f_norm, bs.f_norm16, (size_t) B * (size_t) ne, stream);
    probe_finite(s.layer_index, "lote: moe (entrada) f_norm", bs.f_norm, B * ne, stream);

    // ---- el enrutador, en lote
    strata::kernels::bf16_gemv_fp32_mmvf_multi(bs.f_norm, ne, w.moe.w_router, bs.logits, g.n_expert, ne, g.n_expert,
                                               (int) B, stream);
    // EL PROBE DE LOS LOGITS DEL ROUTER: antes del softmax.  Un logit no finito aqui es el que el router
    // convierte en una fila de pesos enteros (el `router_logit` del kernel lo trata como -infinito), y es
    // el primer indicio de que la activacion que entro al router ya venia mala.
    probe_finite(s.layer_index, "lote: router logits", bs.logits, B * g.n_expert, stream);
    strata::kernels::router_top10(bs.logits, (int) B, (int) g.n_expert, (int) g.n_expert_used, bs.ids, bs.weights,
                                   stream);
    // LOS PESOS DEL ROUTER, DESPUES DEL SOFTMAX: si aqui hay un no finito, el router los ha producido (o los
    // ha traido la activacion que entro).
    probe_finite(s.layer_index, "lote: router pesos", bs.weights, B * g.n_expert_used, stream);

    // LA COPIA DE LOS IDS AL HOST, ENCUENTRA EN ESTE PUNTO.  La agrupación de los expertos vive en el host
    // (la copia del experto la lanza el host), así que el host necesita los ids; y la copia se pide AQUÍ,
    // antes del experto compartido, para que el compartido la rellene mientras viaja: el sincronismo de
    // abajo sólo espera la copia, no los GEMMs del experto compartido.
    cudaMemcpyAsync(bs.host_ids.data(), bs.ids, (size_t) B * (size_t) g.n_expert_used * 4, cudaMemcpyDeviceToHost,
                    (cudaStream_t) stream);

    // ---- el experto compartido, en lote
    {
        const int64_t nff = g.n_ff;
        const int64_t total = B * nff;
        k::gemm16(blas, w.moe.w_gate_shexp, (int) nff, (int) ne, bs.f_norm16, (int) B, bs.se_gate, (int) nff);
        k::gemm16(blas, w.moe.w_up_shexp, (int) nff, (int) ne, bs.f_norm16, (int) B, bs.se_up, (int) nff);
        silu_mul_batch_kernel<<<(unsigned) ((total + threads - 1) / threads), threads, 0, (cudaStream_t) stream>>>(
            bs.se_gate, bs.se_up, bs.se_gate, total);
        strata::kernels::f32_to_f16_bulk(bs.se_gate, bs.se_h16, (size_t) total, stream);
        k::gemm16(blas, w.moe.w_down_shexp, (int) ne, (int) nff, bs.se_h16, (int) B, bs.moe_out, (int) ne);
        // la puerta escalar del experto compartido
        strata::kernels::bf16_gemv_fp32_mmvf_multi(bs.f_norm, ne, w.moe.w_gate_inp_shexp, bs.se_logit, 1, ne, 1,
                                                   (int) B, stream);
        const int64_t gblocks = (B * ne + threads - 1) / threads;
        scale_by_device_batch_kernel<<<(unsigned) gblocks, threads, 0, (cudaStream_t) stream>>>(
            bs.moe_out, bs.se_logit, bs.moe_out, B * ne, ne);
    }

    // ---- los expertos ruteados, AGRUPADOS por experto.
    //
    // Con B tokens y K expertos hay B*K pares, y la mayoría nombra al MISMO experto: con 256 expertos y
    // B = 8, los 80 pares nombran unos 69 distintos.  Sin agrupar, cada par copia los bytes del experto del
    // fichero, los desquantiza y lee la imagen FP16 completa; con el experto agrupado eso ocurre UNA vez y
    // sus proyecciones sirven a todos los tokens que lo eligieron, en un GEMM con tantas filas como tokens
    // tenga el grupo.
    //
    // La agrupación se hace en el HOST: la copia del experto la lanza el host, así que el host tiene que
    // saber qué experto viene.  Los ids del router están en el device, así que se copian hacia el host y el
    // experto compartido corre MIENTRAS, para que la copia no se note.
    cudaStreamSynchronize((cudaStream_t) stream);
    const int32_t n_groups =
        moe_group_pairs(bs.host_ids.data(), (int32_t) B, (int32_t) g.n_expert_used, bs.host_pairs.data(),
                        bs.host_groups.data(), (int32_t) (B * g.n_expert_used));
    if (n_groups > 0) {
        // la columna del par en el device: el token de cada par y el hueco de su peso en el router.  El
        // origen es el scratch, NO un temporal: la copia es asíncrona.
        const size_t np = (size_t) B * (size_t) g.n_expert_used;
        for (size_t i = 0; i < np; ++i) {
            bs.host_token[i] = bs.host_pairs[i].token;
            bs.host_slot[i] = bs.host_pairs[i].weight;
        }
        cudaMemcpyAsync(s.experts.pair_token, bs.host_token.data(), np * 4, cudaMemcpyHostToDevice,
                        (cudaStream_t) stream);
        cudaMemcpyAsync(s.experts.pair_slot, bs.host_slot.data(), np * 4, cudaMemcpyHostToDevice,
                        (cudaStream_t) stream);
        cudaMemsetAsync(s.experts.acc, 0, (size_t) B * (size_t) ne * 4, (cudaStream_t) stream);
        strata::kernels::set_last_stage((int) s.layer_index, "moe (ruteados, lote)");
        experts_run_grouped(blas, g, w.experts, bs.host_pairs.data(), bs.host_groups.data(), n_groups,
                            s.experts.pair_token,
                            s.experts.pair_slot, bs.weights, bs.f_norm16, s.experts.xg,
                            (int32_t) (B * g.n_expert_used), s.experts.acc, s.experts, s.pool, s.layer_index,
                            stream);
        // EL PROBE DE LOS EXPERTOS RUTEADOS: dentro del bloque, porque fuera `acc` es el ZORRO de la capa
        // anterior (el memset solo ocurre con grupos).  Aqui se distingue "el ruteado salio malo" de "el
        // compartido salio malo", que son dos fallos distintos.
        probe_finite(s.layer_index, "lote: moe (ruteados) acc", s.experts.acc, B * ne, stream);
    }
    // la contribución del ruteado se SUMA a la del compartido
    {
        const int64_t total = B * ne;
        add_kernel<<<(unsigned) ((total + threads - 1) / threads), threads, 0, (cudaStream_t) stream>>>(
            bs.moe_out, s.experts.acc, bs.moe_out, total);
    }

    probe_finite(s.layer_index, "lote: moe (compartido + ruteados) moe_out", bs.moe_out, B * ne, stream);

    // ---- el write-back del MoE
    if (hc) {
        const strata::kernels::GrShapes gs{ne, g.hc, g.hc_lr};
        strata::kernels::gr_write_multi(R, bs.moe_out, bs.inject, gs, R, (int) B, stream);
        strata::kernels::set_last_stage((int) s.layer_index, "gr_write (ffn, lote)");
        // el vector de control, sobre los B tokens del trozo (la pila es [B][hc][n_embd])
        if (strata::kernels::cvec().covers(s.layer_index)) {
            strata::kernels::cvec_apply(R, s.layer_index, B, (int64_t) g.hc * ne, nullptr, 0, nullptr, 0, false,
                                        stream);
        }
    } else {
        for (int64_t t = 0; t < B; ++t)
            add_kernel<<<(unsigned) blocks, threads, 0, (cudaStream_t) stream>>>(bs.h + t * ne, bs.moe_out + t * ne,
                                                                                bs.h + t * ne, ne);
    }
}

}  // namespace ik2::qwen4
