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

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <iostream>
#include <mutex>
#include <queue>
#include <random>
#include <string>
#include <thread>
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

/// Escribe una linea de respuesta.  El hilo de lectura y el de generacion escriben en stdout y sin
/// esto dos lineas podrian entremezclarse.
struct Out {
    std::mutex& mtx;
    void line(const char* fmt, ...) const {
        std::lock_guard<std::mutex> lk(mtx);
        va_list ap;
        va_start(ap, fmt);
        std::vfprintf(stdout, fmt, ap);
        va_end(ap);
        std::fputc('\n', stdout);
        std::fflush(stdout);
    }
};

/// EL HILO DE LECTURA.  El servidor pide que pare (STOP) o que se vaya a apagar (WRAP) MIENTRAS la
/// peticion se esta atendiendo, y quien lee stdin no puede ser el bucle principal: estaria parado en
/// el prefill o en la generacion y no veria la orden hasta el final.  Un hilo lee y despacha: las
/// peticiones a una cola; las ordenes de parar, a una bandera.
struct ServeCtl {
    std::mutex mtx;
    std::condition_variable cv;
    std::queue<std::string> pending;   // las lineas de peticion, como llegaron
    std::atomic<bool> stop{false};     // STOP / WRAP: acaba la peticion en curso
    std::atomic<bool> quit{false};     // QUIT: sale del bucle
};

void serve_reader(ServeCtl& ctl) {
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        if (line == "QUIT" || line.rfind("QUIT ", 0) == 0) {
            ctl.quit = true;
            return;
        }
        // WRAP: el servidor se esta apagando y la peticion que este atendiendose acaba en el siguiente
        // token.  Para el bucle es lo mismo que un STOP: el servidor ya pidio el corte.
        if (line == "STOP" || line.rfind("STOP ", 0) == 0 || line == "WRAP" || line.rfind("WRAP ", 0) == 0) {
            ctl.stop = true;
            continue;
        }
        {
            std::lock_guard<std::mutex> lk(ctl.mtx);
            ctl.pending.push(line);
        }
        ctl.cv.notify_one();
    }
    ctl.quit = true;
    ctl.cv.notify_all();
}

/// El contexto del callback de progreso del prefill: desde cuando va y cuantos tokens de la cache de
/// conversaciones ya se tenian.
struct PrefillCtx {
    Out out;
    std::chrono::steady_clock::time_point t0;
    int64_t reused = 0;
};

/// EL PP.  El servidor espera estas lineas mientras se lee un prompt largo: son sus keep-alives (sin
/// ellas un prompt de 30 s no dice nada) y de aqui sale su panel de progreso.  Los campos van en el
/// orden que las lee el servidor: leidos, total, ms, tokens/s y cuantos tokens ya se tenian.
void prefill_progress(int64_t done, int64_t total, void* ctx) {
    PrefillCtx* c = (PrefillCtx*) ctx;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c->t0).count();
    const double tok_s = ms > 0.0 ? (double) done / (ms / 1000.0) : 0.0;
    c->out.line("%s", serve_pp_line(done, total, ms, tok_s, c->reused).c_str());
}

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
            // EL GREEDY TAMBIEN GUARDA LOS LOGITS: `logits[v] > logits[best]` es falso con NaN en los dos
            // lados, asi que un argmax sobre logits no finitos devuelve SIEMPRE el token 0 - texto basura
            // que parece texto.  El bucle ya pasa por cada logit: la cuenta no cuesta una pasada extra.
            int best = 0;
            int64_t bad = 0;
            for (size_t v = 0; v < logits.size(); ++v) {
                if (!std::isfinite(logits[v])) ++bad;
                if (v > 0 && logits[v] > logits[best]) best = (int) v;
            }
            if (bad > 0) {
                std::fprintf(stderr,
                             "maya-ik2: %lld de %zu logits no finitos (NaN o Inf): la pila de capas ha "
                             "producido numeros no validos.  Con IK2_PROBE_FINITE=1 el log dice en que capa y "
                             "etapa empieza.\n",
                             (long long) bad, logits.size());
                return -1;
            }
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
        const int tok = sample_token(cs, cfg, rng);
        if (tok < 0)
            std::fprintf(stderr,
                         "maya-ik2: los logits tienen valores no finitos (NaN o Inf): la pila de capas ha "
                         "producido numeros no validos.  Con IK2_PROBE_FINITE=1 el log dice en que capa y "
                         "etapa empieza.\n");
        return tok;
    };

    // EL HILO DE LECTURA: quien lee stdin no puede ser este bucle, que se queda con el prefill y la
    // generacion.  Este espera la siguiente peticion; el hilo ve las ordenes de parar.
    ServeCtl ctl;
    Out out{ctl.mtx};
    std::thread reader(serve_reader, std::ref(ctl));

    std::string line;
    while (true) {
        {
            std::unique_lock<std::mutex> lk(ctl.mtx);
            ctl.cv.wait(lk, [&] { return !ctl.pending.empty() || ctl.quit; });
            if (ctl.quit) break;
            if (ctl.pending.empty()) break;
            line = ctl.pending.front();
            ctl.pending.pop();
        }

        ServeRequest req;
        std::string err;
        if (!parse_serve_gen(line, req, err)) {
            // una linea que no es una peticion no es un error del servidor (puede ser un comentario):
            // solo se responde cuando el problema esta en los DATOS de la peticion.
            if (err != "not a GEN line") out.line("ERR %s", err.c_str());
            continue;
        }
        if (req.p.max_new <= 0) req.p.max_new = opt.max_new;
        if (req.p.max_new > opt.max_new) req.p.max_new = opt.max_new;

        // el STOP de la peticion anterior ya no vale: este empieza de cero.
        ctl.stop = false;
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

        // ---- EL PREFILL.  El prompt entero, menos lo que ya estaba.  Con el progreso por trozo: un
        // prompt largo dice algo mientras corre en vez de callarse (el servidor lo espera en silencio
        // 10 s y las lineas PP son lo que renueva esa espera).
        const int64_t reused = reuse > 0 ? reuse : 0;
        PrefillCtx pctx{out, t_prompt0, reused};
        if (pos < (int64_t) req.ids.size()) {
            qwen4_prefill(m, req.ids.data() + pos, (int64_t) req.ids.size() - pos, pos, nullptr, prefill_progress,
                          &pctx);
        }
        // ---- LA INSTANTANEA DE LA CONVERSACION, al final del prompt (ANTES de generar: la generacion
        // tambien mueve el estado, y lo que la peticion siguiente puede reusar es el prompt).
        qwen4_conv_snapshot(m, nullptr);
        cache.commit(mt.slot, req.ids);
        const auto t_prompt1 = std::chrono::steady_clock::now();

        // ---- LA GENERACION.  Un token por paso: el primero sale de los logits que dejo el prefill.
        // El STOP / WRAP del servidor se mira en cada token: el hilo de lectura los pone, y este bucle
        // es el que estaria parado en la generacion si los viera el mismo bucle que lee stdin.
        int emitted = 0;
        const char* reason = "stop";
        for (; emitted < req.p.max_new; ++emitted) {
            if (ctl.stop.load()) {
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
            // UN TOKEN NEGATIVO ES "NO HAY TOKEN": los logits traian NaN o Inf.  Decodificarlo seria
            // codificar un id que no existe, asi que la generacion se corta aqui con el motivo.
            //
            // EL MOTIVO ES "cancel", NO "error": el servidor lee un DONE con "cancel" y sin que nadie haya
            // pedido un corte como el motor parandose POR SU CUENTA (una llamada fallida, un numero no
            // finito) y lo reporta como su error (EngineFault).  Un motivo que el servidor no conoce
            // ("error") pasaria al mapeo de finish_reason, que es una busqueda DIRETA: un motivo
            // desconocido ahi es una excepcion, no un error bonito.
            if (tok < 0) {
                reason = "cancel";
                break;
            }
            bool stop_token = false;
            for (int32_t id : m.stop_ids)
                if (id == tok) stop_token = true;
            qwen4_decode(m, tok, pos++, nullptr);
            out.line("T %d", tok);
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
        // EL DONE.  Los campos, en el orden que los lee el servidor: los tokens generados, los del
        // prompt, los milisegundos del prompt, los de la generacion y el motivo; y los tres que van
        // despues: los aceptados y los ofrecidos del drafter (aqui no hay drafter, asi que ceros) y
        // cuantos tokens del prompt traia ya la cache de conversaciones.
        out.line("%s", serve_done_line(emitted, req.ids.size(), prompt_ms, decode_ms, reason, reused).c_str());
    }

    reader.join();
}

}  // namespace ik2::qwen4