// EL CAMINO --serve DE LA RUTA QWEN4.
//
// El motor habla con serve/server.py por lineas de texto: el servidor escribe una peticion en stdin y el
// motor responde en stdout.  Este fichero es el bucle; el formato de la linea y el reparto del prefijo
// entre conversaciones estan en ik2_qwen4_serve.hpp (que es de host, y se puede probar sin GPU).
//
// LO QUE HACE, Y POR QUE:
//
//   * UNA PETICION.  "GEN <max_new> [clave=valor ...] <ids>" - el prompt entero, en ids.  El motor
//     responde con un "T <id>" por token y un "DONE" al final.
//
//   * LA CACHE DE CONVERSACIONES.  Una peticion suele empezar por los mismos tokens que la anterior (el
//     bucle de un agente, la conversa que crece).  Si el motor guarda el estado del final del prompt
//     anterior, la siguiente solo prefilla lo que no coincide.  Para eso esta la instantanea de la
//     conversacion (qwen4_conv_snapshot): el arena recurrente, la pila residual, el estado del indexer
//     de cada capa QSA y la historia del PLE.
//
//   * LO QUE SE REUSA Y LO QUE NO.  La cache de la QSA pagina sus celdas por POSICION (el token de la
//     posicion p ocupa la celda p), asi que las celdas de un prefijo siguen validas: la peticion que
//     empieza donde termino la anterior solo tiene que escribir las celdas de mas.  El estado recurrente
//     (las capas GDN) no se puede leer en cualquier posicion, asi que se vuelve al final del prompt
//     anterior con la instantanea y se re-prefilla desde ahi.
//
//   * LO QUE NO HAY.  El drafter (DFlash2, MTP) no corre aqui: su ronda especulativa pide el estado del
//     target en una posicion y la hace muchas veces por token, y un servidor que las pida todas
//     atenderia peor que uno que no las pide.  Cuando se quiera, se anade.
#include "ik2_qwen4_serve.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "ik2_kernels.cuh"
#include "ik2_qwen4_model.cuh"
#include "ik2_qwen4_sample.hpp"
// el lado de device del muestreo: `qwen4_topk_candidates` (los candidatos que se pesan) y
// `cand_scratch` (el buffer que necesita).  El .hpp de arriba es la parte de host.
#include "ik2_qwen4_sample.cuh"
#include "ik2_qwen4_serve.cuh"

namespace ik2::qwen4 {

namespace {

/// La peticion que se esta atendiendo: el bucle la mira para saber si hay que pararla.
bool g_stop_requested = false;

}  // namespace

/// El bucle del servidor.  No vuelve: sale con QUIT.
void qwen4_serve(Qwen4Model& m, const Geometry& g, const ServeOptions& opt) {
    // LO QUE EL SERVIDOR LEE AL ARRANCAR.  Las lineas INFO son hechos (clave=valor); el servidor las
    // guarda para su panel.  READY dice que el motor esta listo y de cuanto contexto.
    std::printf("INFO engine=qwen4-port ctx=%d layers=%d n_embd=%d n_vocab=%d\n", opt.ctx, (int) g.n_layers,
                (int) g.n_embd, (int) g.n_vocab);
    std::printf("READY %d stop\n", opt.ctx);
    std::fflush(stdout);

    ConvCache cache;
    cache.set_slots(opt.slots);

    std::vector<float> logits((size_t) g.n_vocab);
    std::mt19937_64 rng(opt.seed);
    // EL MUESTREO.  Los sesenta mayores logits de una fila, ya en el host: es lo que la distribucion
    // necesita (ik2_qwen4_sample.hpp es aritmetica, no memoria).  El greedy (la temperatura del servidor
    // en cero) no los necesita y se ahorra el trabajo.
    const int kSampK = 64, kSampCap = 128;
    int* samp_scratch = nullptr;
    int* samp_out = nullptr;
    {
        const size_t n_scratch = ik2::k::cand_scratch((int) g.n_vocab);
        if (cudaMalloc((void**) &samp_scratch, n_scratch * 4) != cudaSuccess) samp_scratch = nullptr;
        if (cudaMalloc((void**) &samp_out, (size_t) (2 + 2 * kSampCap + 2) * 4) != cudaSuccess) samp_out = nullptr;
    }
    auto pick_token = [&](double temp, double top_p, int top_k) -> int {
        if (temp <= 0.0 || !samp_scratch || !samp_out) {
            int best = 0;
            for (size_t v = 1; v < logits.size(); ++v)
                if (logits[v] > logits[best]) best = (int) v;
            return best;
        }
        qwen4_topk_candidates(m.logits, (int64_t) g.n_vocab, kSampK, kSampCap, samp_scratch, samp_out, nullptr);
        cudaStreamSynchronize(nullptr);
        std::vector<Cand> cs;
        const float* vals = reinterpret_cast<const float*>(samp_out + 2 + kSampCap);
        const int n = samp_out[0];
        for (int j = 0; j < n && j < kSampCap; ++j) cs.push_back({vals[j], samp_out[2 + j]});
        SampleCfg cfg;
        cfg.temp = temp;
        cfg.top_p = top_p;
        cfg.top_k = top_k;
        return sample_token(cs, cfg, rng);
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        // ---- las lineas de control
        if (line == "QUIT" || line.rfind("QUIT ", 0) == 0) break;
        if (line == "STOP" || line.rfind("STOP ", 0) == 0) {
            g_stop_requested = true;
            continue;
        }
        if (line.empty()) continue;

        ServeRequest req;
        std::string err;
        if (!parse_serve_gen(line, req, err)) {
            // una linea que no es una peticion no es un error del servidor (puede ser un comentario):
            // solo se responde cuando el problema esta en los DATOS de la peticion.
            if (err != "not a GEN line") {
                std::printf("ERR %s\n", err.c_str());
                std::fflush(stdout);
            }
            continue;
        }
        if (req.p.max_new <= 0) req.p.max_new = opt.max_new;
        if (req.p.max_new > opt.max_new) req.p.max_new = opt.max_new;

        g_stop_requested = false;
        const auto t_prompt0 = std::chrono::steady_clock::now();

        // ---- EL PREFIJO REUTILIZABLE.  La ranura cuyo historial comparte mas tokens con la peticion, y
        // desde que posicion hay que prefillar: la de la instantanea, si no pasa del prefijo comun.
        const ConvCache::Match mt = cache.match(req.ids);
        const int64_t reuse = cache.reuse_from(mt.slot, mt.common);
        int64_t pos = 0;
        if (reuse >= 0) {
            // el estado del final del prompt anterior: se vuelve ahi y se re-prefilla desde ahi.
            qwen4_conv_restore(m, nullptr);
            pos = reuse;
        } else {
            qwen4_reset(m, nullptr);
        }

        // ---- EL PREFILL.  El prompt entero, menos lo que ya estaba.
        if (pos < (int64_t) req.ids.size()) {
            qwen4_prefill(m, req.ids.data() + pos, (int64_t) req.ids.size() - pos, pos, nullptr);
        }
        // ---- LA INSTANTANEA DE LA CONVERSACION, al final del prompt (ANTES de generar: la generacion
        // tambien mueve el estado, y lo que la peticion siguiente puede reusar es el prompt).
        qwen4_conv_snapshot(m, nullptr);
        cache.commit(mt.slot, req.ids);
        const auto t_prompt1 = std::chrono::steady_clock::now();

        // ---- LA GENERACION.  Un token por paso: el primero sale de los logits que dejo el prefill.
        int emitted = 0;
        const char* reason = "stop";
        for (; emitted < req.p.max_new; ++emitted) {
            if (g_stop_requested) {
                reason = "cancel";
                break;
            }
            if (pos >= (int64_t) opt.ctx) {
                reason = "length";
                break;
            }
            cudaMemcpy(logits.data(), m.logits, (size_t) g.n_vocab * 4, cudaMemcpyDeviceToHost);
            const int tok = pick_token(req.p.temperature > 0.0 ? req.p.temperature : opt.temperature,
                                       req.p.top_p > 0.0 ? req.p.top_p : opt.top_p,
                                       req.p.top_k > 0 ? req.p.top_k : opt.top_k);
            bool stop_token = false;
            for (int32_t id : m.stop_ids)
                if (id == tok) stop_token = true;
            qwen4_decode(m, tok, pos++, nullptr);
            std::printf("T %d\n", tok);
            std::fflush(stdout);
            if (stop_token) {
                reason = "stop";
                ++emitted;
                break;
            }
        }
        const auto t_end = std::chrono::steady_clock::now();
        const double prompt_ms =
            std::chrono::duration<double, std::milli>(t_prompt1 - t_prompt0).count();
        const double decode_ms = std::chrono::duration<double, std::milli>(t_end - t_prompt1).count();
        // EL DONE.  Los campos: los tokens generados, los del prompt, los milisegundos del prompt, los
        // de la generacion y el motivo.  El servidor los cuenta para su panel.
        std::printf("DONE %d %zu %.1f %.1f %s\n", emitted, req.ids.size(), prompt_ms, decode_ms, reason);
        std::fflush(stdout);
    }
}

}  // namespace ik2::qwen4