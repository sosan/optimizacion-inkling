// src/ik2/ik2_qwen4_layer.cu - the complete qwen4exp layer's device half.
#include "ik2_qwen4_layer.cuh"

#include "ik2_qwen4_finite.hpp"
#include "ik2_qwen4_probe.cuh"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

#include "ik2_kernels.cuh"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/stage.hpp"

namespace ik2::qwen4 {

namespace {

/// dst[i] = a[i] + b[i] - the residual.
///
/// A kernel of its own because the residual is the one step the layer does twice, and the Strata elementwise
/// set has an `add_inplace` that takes two pointers but no way to say "the first one is also the source".
__global__ void add_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ dst,
                           int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = a[i] + b[i];
}

}  // namespace

/// Whether every stage is checked against the stream it went to.
///
/// An illegal access inside a kernel is reported by the FIRST call that synchronizes, not by the launch that
/// faulted: without this, a bad index in the conv of layer 3 is reported as "gr_read" on layer 0, and the name
/// in the error is a lie that costs an hour. With `IK2_SYNC_EACH=1` the layer syncs after every stage and names
/// the one that broke. Off by default, because a sync per stage is a stall per stage.
bool sync_each() {
    static const bool on = [] {
        const char* v = std::getenv("IK2_SYNC_EACH");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();

    return on;
}

void stage_ok(int64_t layer, const char* what, void* stream) {
    // se registra SIEMPRE (un store de un puntero): si un error aparece mas tarde, en el sync de otra
    // etapa, el mensaje dira de donde viene en vez de senalar al que sincronizo primero.
    strata::kernels::set_last_stage(what);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "maya-ik2: layer %lld: %s: %s\n", (long long) layer, what, cudaGetErrorString(e));
        std::exit(1);
    }
    if (sync_each() && stream == nullptr) {
        const cudaError_t se = cudaDeviceSynchronize();
        if (se != cudaSuccess) {
            std::fprintf(stderr, "maya-ik2: layer %lld: %s: %s\n", (long long) layer, what, cudaGetErrorString(se));
            std::exit(1);
        }
    }
}


void layer_step(cublasHandle_t blas, const Geometry& g, const LayerWeights& w, bool is_qsa, GdnState* gdn_st,
                QsaLayerState* qsa_st, LayerScratch& s, const float* h_in, float* h_out, int64_t pos, int32_t pos_base,
                float eps, void* stream) {
    const int64_t ne = g.n_embd;
    const int threads = 256;
    probe_finite(s.layer_index, "layer entry h_in", h_in, ne, stream);
    const int64_t blocks = (ne + threads - 1) / threads;

    // ---- the attention half's input: the residual, normalised
    cudaMemcpyAsync(s.h_norm, h_in, (size_t) ne * 4, cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
    strata::kernels::rms_norm_weighted(s.h_norm, w.attn_norm, 1, ne, eps, stream);
    strata::kernels::f32_to_f16_bulk(s.h_norm, s.h_norm16, ne, stream);

    if (is_qsa) {
        // the full attention: it ends at the gated attention, and its output projection brings it to n_embd
        strata::kernels::set_last_stage((int) s.layer_index, "qsa (atencion)");
        qsa_layer_step(blas, g, w.qsa, *qsa_st, s.qsa, s.h_norm, s.h_norm16, s.attn_out, pos, pos_base, stream);
    } else {
        // the linear attention: five projections, the recurrence, and the closing projection
        GdnParams p;
        p.S = g.ssm_state_size;
        p.h_k = g.ssm_k_heads;
        p.h_v = g.ssm_v_heads;
        p.d_conv = g.ssm_d_conv;
        p.n_embd = ne;
        strata::kernels::set_last_stage((int) s.layer_index, "gdn (proyeccion)");
        gdn_project(blas, p, w.gdn, s.h_norm, s.h_norm16, s.gdn.qkv, s.gdn.alpha, s.gdn.beta, s.gdn.z, stream);
        strata::kernels::set_last_stage((int) s.layer_index, "gdn (recurrencia)");
        gdn_layer_step(p, w.ssm_conv, w.ssm_norm, w.ssm_dt, w.ssm_a, s.gdn.qkv, s.gdn.alpha, s.gdn.beta, s.gdn.z,
                       *gdn_st, s.gdn, eps, stream);
        // EL PROBE DENTRO DE LA MITAD GDN: `s.gdn.y` es la salida de la RECURRENCIA (con su norma de
        // cierre).  Con este probe, un NaN aqui significa "la recurrencia o su norma", y un `s.proj` malo
        // con este limpio significa "la proyeccion de salida".
        probe_finite(s.layer_index, "gdn (recurrencia) y", s.gdn.y, (int64_t) p.value_dim(), stream);
        strata::kernels::set_last_stage((int) s.layer_index, "gdn (proyeccion de salida)");
        gdn_project_out(blas, p, w.gdn, s.gdn.y, s.proj16, s.proj, stream);
        probe_finite(s.layer_index, "gdn (proyeccion de salida) proj", s.proj, ne, stream);
        // and the projection's output is the layer's contribution
        cudaMemcpyAsync(s.attn_out, s.proj, (size_t) ne * 4, cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
    }

    // ---- the first residual
    add_kernel<<<(unsigned) blocks, threads, 0, (cudaStream_t) stream>>>(h_in, s.attn_out, s.h_mid, ne);
    stage_ok(s.layer_index, "residuo (atencion)", stream);
    probe_finite(s.layer_index, "residuo (atencion) out h_mid", s.h_mid, ne, stream);

    // ---- the MoE half's input: the stream, normalised
    cudaMemcpyAsync(s.f_norm, s.h_mid, (size_t) ne * 4, cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
    strata::kernels::rms_norm_weighted(s.f_norm, w.ffn_norm, 1, ne, eps, stream);
    strata::kernels::f32_to_f16_bulk(s.f_norm, s.f_norm16, ne, stream);
    probe_finite(s.layer_index, "moe (entrada) f_norm", s.f_norm, ne, stream);

    // ---- the MoE: the routing, the shared expert and the routed ones
    strata::kernels::set_last_stage((int) s.layer_index, "moe (enrutador)");
    moe_route(blas, g, w.moe, s.f_norm, s.moe, stream);
    // LOS IDS AL HOST: `experts_run` los lee en el host (decide que experto trae), y `s.moe.ids` es del
    // dispositivo - leerlo desde el host es un segfault.  La copia se pide aqui y el experto compartido
    // la rellene mientras viaja (mismo reparto que el camino en lote y que `layer_step_hc`).
    cudaMemcpyAsync(s.moe.host_ids.data(), s.moe.ids, (size_t) g.n_expert_used * 4, cudaMemcpyDeviceToHost,
                    (cudaStream_t) stream);
    strata::kernels::set_last_stage((int) s.layer_index, "moe (experto compartido)");
    moe_shared_expert(blas, g, w.moe, s.f_norm, s.f_norm16, s.moe, s.moe_out, stream);
    // the routed experts' contribution is ADDED to the shared one's: the shared expert is not one of the
    // router's picks, it runs for every token.
    cudaStreamSynchronize((cudaStream_t) stream);
    cudaMemsetAsync(s.experts.acc, 0, (size_t) ne * 4, (cudaStream_t) stream);
    strata::kernels::set_last_stage((int) s.layer_index, "moe (ruteados)");
    experts_run(blas, g, w.experts, s.moe.host_ids.data(), s.moe.weights, g.n_expert_used, s.f_norm, s.f_norm16,
                s.experts, s.pool, s.layer_index, stream);
    add_kernel<<<(unsigned) blocks, threads, 0, (cudaStream_t) stream>>>(s.moe_out, s.experts.acc, s.moe_out, ne);
    probe_finite(s.layer_index, "moe experts.acc (no-hc)", s.experts.acc, ne, stream);
    probe_finite(s.layer_index, "moe moe_out (no-hc)", s.moe_out, ne, stream);

    // ---- the second residual
    add_kernel<<<(unsigned) blocks, threads, 0, (cudaStream_t) stream>>>(s.h_mid, s.moe_out, h_out, ne);
    probe_finite(s.layer_index, "salida h_out (no-hc)", h_out, ne, stream);
}

void layer_step_hc(cublasHandle_t blas, const Geometry& g, const LayerWeights& w, bool is_qsa, GdnState* gdn_st,
                   QsaLayerState* qsa_st, LayerScratch& s, float* R, int64_t pos, int32_t pos_base, float eps,
                   void* stream) {
    const int64_t ne = g.n_embd;
    const int threads = 256;
    const int64_t blocks = (ne + threads - 1) / threads;
    // IK2_GR_DUMP=1: los punteros que `gr_read` va a recibir.  Un `gr_read: an illegal memory access` en la
    // primera capa es indistinguible de un peso que no se cargo: esto lo separa sin sanitizer.
    static const bool gr_dump = [] {
        const char* v = std::getenv("IK2_GR_DUMP");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    const bool gr_null = R == nullptr || w.hc_attn_norm == nullptr || w.hc_attn_down == nullptr ||
                        w.hc_attn_up == nullptr || w.hc_attn_inject == nullptr || s.h_norm == nullptr ||
                        s.inject == nullptr || s.gr.xn == nullptr || s.gr.xq == nullptr;
    if (gr_dump || gr_null) {
        std::fprintf(stderr, "ik2: layer %d gr: R=%p norm=%p down=%p up=%p inject=%p | gated=%p lo=%p xn=%p xq=%p lq=%p ws.bytes=%zu need=%zu%s\n",
                     (int) s.layer_index, (const void*) R, (const void*) w.hc_attn_norm,
                     (const void*) w.hc_attn_down, (const void*) w.hc_attn_up, (const void*) w.hc_attn_inject,
                     (const void*) s.gr.gated, (const void*) s.gr.lo, (const void*) s.gr.xn,
                     (const void*) s.gr.xq, (const void*) s.gr.lq, s.gr.bytes,
                     strata::kernels::gr_workspace_bytes(strata::kernels::GrShapes{g.n_embd, g.hc, g.hc_lr}),
                     gr_null ? "   <-- NULO" : "");
        std::fprintf(stderr, "ik2: layer %d gr: n_embd=%lld hc=%lld hc_lr=%lld\n", (int) s.layer_index,
                     (long long) g.n_embd, (long long) g.hc, (long long) g.hc_lr);
    }
    const strata::kernels::GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    using strata::kernels::gr_read;
    using strata::kernels::gr_write;

    // ---- la mitad de atención: gr_read colapsa la pila R a `mixed` (norma por stream + media con gate)
    // y deja la inyección por stream.  `mixed` usa el buffer h_norm y su imagen FP16 h_norm16: el mixer no
    // distingue - lee una activación normalizada, y aquí la normalización la hizo gr_read.
    gr_read(R, w.hc_attn_norm, w.hc_attn_down, w.hc_attn_up, w.hc_attn_inject, (float) eps, gs, s.gr, s.h_norm,
            s.inject, stream);
    stage_ok(s.layer_index, "gr_read (atencion)", stream);
    probe_finite(s.layer_index, "gr_read (atencion) h_norm", s.h_norm, ne, stream);
    strata::kernels::f32_to_f16_bulk(s.h_norm, s.h_norm16, ne, stream);

    if (is_qsa) {
        qsa_layer_step(blas, g, w.qsa, *qsa_st, s.qsa, s.h_norm, s.h_norm16, s.attn_out, pos, pos_base, stream);
    } else {
        GdnParams p;
        p.S = g.ssm_state_size;
        p.h_k = g.ssm_k_heads;
        p.h_v = g.ssm_v_heads;
        p.d_conv = g.ssm_d_conv;
        p.n_embd = ne;
        gdn_project(blas, p, w.gdn, s.h_norm, s.h_norm16, s.gdn.qkv, s.gdn.alpha, s.gdn.beta, s.gdn.z, stream);
        gdn_layer_step(p, w.ssm_conv, w.ssm_norm, w.ssm_dt, w.ssm_a, s.gdn.qkv, s.gdn.alpha, s.gdn.beta, s.gdn.z,
                       *gdn_st, s.gdn, eps, stream);
        gdn_project_out(blas, p, w.gdn, s.gdn.y, s.proj16, s.proj, stream);
        cudaMemcpyAsync(s.attn_out, s.proj, (size_t) ne * 4, cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
    }
    stage_ok(s.layer_index, is_qsa ? "qsa_layer_step" : "gdn_layer_step", stream);
    probe_finite(s.layer_index, "gdn/qsa step out attn_out", s.attn_out, ne, stream);

    // ---- el write-back de la atención: R[c] += attn_out * 2*sigmoid(inject[c]/hc), in place
    gr_write(R, s.attn_out, s.inject, gs, R, stream);
    stage_ok(s.layer_index, "gr_write (atencion)", stream);
    probe_finite(s.layer_index, "gr_write (atencion) R", R, (int64_t) g.hc * ne, stream);

    // ---- la mitad MoE: el segundo gr_read sobreescribe mixed e inject con los del conector ffn
    gr_read(R, w.hc_ffn_norm, w.hc_ffn_down, w.hc_ffn_up, w.hc_ffn_inject, (float) eps, gs, s.gr, s.h_norm,
            s.inject, stream);
    stage_ok(s.layer_index, "gr_read (ffn)", stream);
    probe_finite(s.layer_index, "gr_read (ffn) h_norm", s.h_norm, ne, stream);
    strata::kernels::f32_to_f16_bulk(s.h_norm, s.h_norm16, ne, stream);

    // ---- el MoE: enrutador, experto compartido y los ruteados (lo que NO cambia: lee h_norm como siempre)
    moe_route(blas, g, w.moe, s.h_norm, s.moe, stream);
    // LOS IDS DEL ROUTER AL HOST.  `experts_run` decide en el HOST que experto trae (la copia de sus bytes
    // la lanza el host), asi que lee `ids[j]` ALLI: con el puntero del DEVICE eso era una lectura de
    // memoria de dispositivo desde el host - un segfault, no un numero malo.  La copia se pide aqui, antes
    // del experto compartido, para que el compartido la rellene mientras viaja: el mismo reparto que el
    // camino en lote.
    cudaMemcpyAsync(s.moe.host_ids.data(), s.moe.ids, (size_t) g.n_expert_used * 4, cudaMemcpyDeviceToHost,
                    (cudaStream_t) stream);
    moe_shared_expert(blas, g, w.moe, s.h_norm, s.h_norm16, s.moe, s.moe_out, stream);
    // el sincronismo espera la copia de los ids (y lo que se hubiera encolado antes)
    cudaStreamSynchronize((cudaStream_t) stream);
    cudaMemsetAsync(s.experts.acc, 0, (size_t) ne * 4, (cudaStream_t) stream);
    experts_run(blas, g, w.experts, s.moe.host_ids.data(), s.moe.weights, g.n_expert_used, s.h_norm, s.h_norm16,
                s.experts, s.pool, s.layer_index, stream);
    add_kernel<<<(unsigned) blocks, threads, 0, (cudaStream_t) stream>>>(s.moe_out, s.experts.acc, s.moe_out, ne);
    stage_ok(s.layer_index, "moe (ruta + compartido + ruteados)", stream);
    probe_finite(s.layer_index, "moe experts.acc", s.experts.acc, ne, stream);
    probe_finite(s.layer_index, "moe (ruta + compartido + ruteados) moe_out", s.moe_out, ne, stream);

    // ---- el write-back del MoE
    gr_write(R, s.moe_out, s.inject, gs, R, stream);
    stage_ok(s.layer_index, "gr_write (ffn)", stream);
    probe_finite(s.layer_index, "gr_write (ffn) R", R, (int64_t) g.hc * ne, stream);

    // ---- el vector de control: DESPUES del write del FFN (la referencia: build_cvec, justo detras del
    // segundo build_hc_combine).  Sin vector cargado, `covers` es falso y no se toca la pila.
    if (strata::kernels::cvec().covers(s.layer_index)) {
        strata::kernels::cvec_apply(R, s.layer_index, 1, (int64_t) g.hc * ne, nullptr, 0, nullptr, 0, false, stream);
    }
}

}  // namespace ik2::qwen4
