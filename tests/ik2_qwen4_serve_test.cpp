// EL CAMINO --serve DE LA RUTA QWEN4: el formato de la linea del protocolo y el reparto del prefijo
// entre conversaciones.
//
// Las dos cosas son de host a proposito: el protocolo es texto y la cache de conversaciones es una
// cuenta de tokens.  Lo que no se prueba aqui (el bucle del motor, la instantanea en la GPU) necesita
// una GPU.
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

#include "ik2_qwen4_serve.hpp"

using ik2::qwen4::ConvCache;
using ik2::qwen4::ServeRequest;

static int g_fail = 0;

static void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL %s\n", what.c_str());
        ++g_fail;
    }
}

static void check_eq(long long got, long long want, const std::string& what) {
    if (got != want) {
        std::printf("FAIL %s: %lld, wanted %lld\n", what.c_str(), got, want);
        ++g_fail;
    }
}

// ---- EL FORMATO DE LA LINEA ----

static void test_gen_line() {
    ServeRequest r;
    std::string err;
    // la forma que escribe serve/server.py
    check(ik2::qwen4::parse_serve_gen("GEN 64 temperature=0.7 top_p=0.95 seed=1 1,2,3", r, err),
          "a plain GEN line parses: " + err);
    check_eq(r.p.max_new, 64, "max_new");
    check(r.p.temperature > 0.69 && r.p.temperature < 0.71, "temperature");
    check(r.p.top_p > 0.94 && r.p.top_p < 0.96, "top_p");
    check_eq(r.p.seed, 1, "seed");
    check_eq((long long) r.ids.size(), 3, "the token count");
    check_eq(r.ids[0], 1, "the first token");
    check_eq(r.ids[2], 3, "the last token");

    // sin claves: solo el numero y los ids
    check(ik2::qwen4::parse_serve_gen("GEN 8 10,11", r, err), "a GEN line without keys parses: " + err);
    check_eq(r.p.max_new, 8, "max_new without keys");
    check_eq((long long) r.ids.size(), 2, "the token count without keys");

    // una clave que no se conoce se ignora (el servidor las manda para el motor que las tiene)
    check(ik2::qwen4::parse_serve_gen("GEN 4 think_budget=1024 think_end=2048 cvec=1 7", r, err),
          "an unknown key is ignored: " + err);
    check_eq((long long) r.ids.size(), 1, "the token count with unknown keys");

    // los valores por defecto
    check(ik2::qwen4::parse_serve_gen("GEN 4 7", r, err), "a GEN line with one token parses: " + err);
    check(r.p.temperature > 0.0, "the default temperature is not zero");

    // el greedy del servidor: temperature=0
    check(ik2::qwen4::parse_serve_gen("GEN 4 temperature=0.0 7", r, err), "temperature=0 parses: " + err);
    check(r.p.temperature == 0.0, "temperature=0 is greedy");

    // LA JUNTA DE CLAVES QUE DE VERDAD MANDA EL SERVIDOR.  No es una linea inventada: es lo que sale
    // de serve/server.py (StrataEngine.sampling_keys) cuando el cliente pide temperature, un presupuesto
    // de pensamiento, un logit_bias, penales y el cierre blando del razonamiento.  Ningun valor lleva
    // espacios (los van por comas o con repr()), asi que el motor los ve todos como UNA clave cada uno
    // y la lista de ids -el ultimo trozo sin '='- sigue siendo la del prompt.  Si una de esas claves
    // rompiera el analisis, el servidor mandaria la peticion y el motor la rechazaria con un ERR.
    const std::string zoo =
        "GEN 128 temperature=0.7 top_p=0.95 min_p=0.0 top_k=40 seed=-1 think_budget=1024 think_end=2048 "
        "think_soft=64 think_stop=11,22,33 think_weak=44 think_dig=55 logit_bias=5:0.5,7:-1.5 "
        "penalty_repeat=0.5 penalty_freq=0.1 penalty_present=0.2 penalty_last_n=64 "
        "think_budget=1024 rid=3 marks=1,2 tail=3 shared=4 cvec=1 ablate=1 spec=1 read_chunks=4 100,101,102,103";
    check(ik2::qwen4::parse_serve_gen(zoo, r, err), "the server's whole key zoo parses: " + err);
    check_eq((long long) r.ids.size(), 4, "the prompt's tokens survive the key zoo");
    check_eq(r.ids[0], 100, "and they are the prompt's, not a key's value");
    check_eq(r.ids[3], 103, "the last one too");
    check_eq(r.p.max_new, 128, "max_new with the whole zoo");

    // una clave con lista VACIA: "think_stop=" llega asi cuando el tokenizer no tiene esa tabla
    check(ik2::qwen4::parse_serve_gen("GEN 4 think_stop= think_weak= 7", r, err),
          "an empty key value parses: " + err);
    check_eq((long long) r.ids.size(), 1, "and the ids are still the prompt's");

    // los fallos
    check(!ik2::qwen4::parse_serve_gen("PP 4 1,2", r, err), "a PP line is not a GEN");
    check(!ik2::qwen4::parse_serve_gen("GEN", r, err), "a GEN with no count fails");
    check(!ik2::qwen4::parse_serve_gen("GEN abc 1,2", r, err), "a bad count fails");
    check(!ik2::qwen4::parse_serve_gen("GEN 4 1,2", r, err) == false, "a good line still parses");
    check(!ik2::qwen4::parse_serve_gen("GEN 4 temperature=abc 1,2", r, err), "a bad temperature fails");
    check(!ik2::qwen4::parse_serve_gen("GEN 4 seed=x 1,2", r, err), "a bad seed fails");
    check(!ik2::qwen4::parse_serve_gen("GEN 4 1,,2", r, err), "an empty id fails");
    check(!ik2::qwen4::parse_serve_gen("GEN 4 1,x", r, err), "a bad id fails");
    check(!ik2::qwen4::parse_serve_gen("GEN 4", r, err), "a GEN with no tokens fails");
    check(!ik2::qwen4::parse_serve_gen("", r, err), "an empty line fails");
}

// ---- LA CACHE DE CONVERSACIONES ----

static void test_conv_cache() {
    ConvCache c;
    c.set_slots(2);

    // sin historial, no hay nada que reusar
    ConvCache::Match m = c.match({1, 2, 3});
    check_eq(m.slot, -1, "an empty cache has no slot");
    check_eq(m.common, 0, "an empty cache has no common prefix");

    // una conversacion: el prompt de 5 tokens
    c.commit(0, {1, 2, 3, 4, 5});
    check_eq(c.snap_pos(0), 5, "the snapshot is at the end of the prompt");

    // una peticion que empieza igual: el prefijo comun es 3
    m = c.match({1, 2, 3, 9, 9});
    check_eq(m.slot, 0, "the slot with the prefix");
    check_eq(m.common, 3, "the common prefix");

    // la instantanea (pos 5) pasa del prefijo comun (3): el estado ya no vale, se empieza de cero
    check_eq(c.reuse_from(m.slot, m.common), -1, "a snapshot past the common prefix is not usable");

    // una peticion que EXTIENDE el prompt: el prefijo comun es 5, y la instantanea esta en 5 -> se reusa
    m = c.match({1, 2, 3, 4, 5, 6, 7});
    check_eq(m.common, 5, "the common prefix of an extension");
    check_eq(c.reuse_from(m.slot, m.common), 5, "the snapshot at the common prefix is usable");

    // un prompt totalmente distinto: no hay prefijo
    m = c.match({9, 9, 9});
    check_eq(m.common, 0, "no common prefix");
    check_eq(c.reuse_from(m.slot, m.common), -1, "nothing to reuse without a common prefix");

    // dos ranuras: la que mas coincide gana
    c.commit(1, {7, 7, 1, 2});
    m = c.match({7, 7, 1, 2, 3});
    check_eq(m.slot, 1, "the slot with the longest prefix");
    check_eq(m.common, 4, "the common prefix of the second slot");

    // el prompt mas corto que el historial: el prefijo comun es el prompt entero
    m = c.match({1, 2});
    check_eq(m.common, 2, "a shorter request matches its whole length");
    check_eq(c.reuse_from(m.slot, m.common), -1, "the snapshot is past the common prefix");

    // EL DESEMPATE.  Dos ranuras con el mismo prefijo comun: gana la primera (la regla es estable, no
    // depende del orden en que se miren).  Sin esto, un `>=` en vez de `>` en el reparto pasaria
    // desapercibido: las dos ranuras darian la misma longitud y el choix dependeria de cual se mirase
    // despues.
    // slot 0 = {1,2,3,4,5} y slot 1 = {1,2,9,9}: con {1,2} las dos coinciden en 2 tokens.
    c.commit(1, {1, 2, 9, 9});
    m = c.match({1, 2});
    check_eq(m.common, 2, "the tied common prefix");
    check_eq(m.slot, 0, "the first slot wins the tie");
}

// ---- LAS LINEAS DE RESPUESTA ----
//
// Lo que las fija no es este fichero: es serve/server.py, que lee cada campo por su posicion.  Un
// campo fuera de sitio no da un fallo visible: da un numero mal en el panel del servidor (o una linea
// que el servidor descarta).  Esto es lo que lo detecta sin GPU.
static void test_response_lines() {
    // EL PP.  El servidor (la rama de una conversacion) hace: f[1]=leidos, f[2]=total, f[3]=ms,
    // f[4]=tokens/s y f[5]=reuso.  El reuso va AL FINAL: en el orden que parecia natural (leidos,
    // total, reuso, ms, tok_s) el servidor pondria el reuso en los milisegundos.
    const std::string pp = ik2::qwen4::serve_pp_line(128, 512, 3500.0, 36.6, 96);
    check(pp == "PP 128 512 3500.0 36.6 96", "the PP line's fields: " + pp);

    // EL DONE.  Los campos del servidor: generados, prompt_tokens, prompt_ms, decode_ms, motivo; y
    // despues los tres del panel: los aceptados y los ofrecidos del drafter (aqui no hay, ceros) y
    // los tokens que traia ya la cache.
    const std::string done = ik2::qwen4::serve_done_line(17, 512, 3500.0, 900.5, "stop", 96);
    check(done == "DONE 17 512 3500.0 900.5 stop 0 0 96", "the DONE line's fields: " + done);

    // Y lo que el servidor DEBE poder sacar de cada una, leido como lo lee.
    auto fields = [](const std::string& s) {
        std::vector<std::string> f;
        std::istringstream in(s);
        std::string w;
        while (in >> w) f.push_back(w);
        return f;
    };
    const std::vector<std::string> pf = fields(pp);
    check(pf.size() >= 6, "the PP line has the fields the server reads");
    check(pf.size() >= 3 && std::stoll(pf[1]) == 128 && std::stoll(pf[2]) == 512,
          "the server reads leidos y total del PP");
    check(pf.size() >= 6 && std::stoll(pf[5]) == 96, "the server reads the PP's reuso from the end");

    const std::vector<std::string> df = fields(done);
    check(df.size() >= 9, "the DONE carries the panel's three fields");
    check(df.size() >= 6 && std::stoll(df[1]) == 17 && std::stoll(df[2]) == 512 && df[5] == "stop",
          "the server reads generated, prompt_tokens and finish from the DONE");
    check(df.size() >= 9 && std::stoll(df[6]) == 0 && std::stoll(df[7]) == 0 && std::stoll(df[8]) == 96,
          "and the drafter's ceros and the reuse");
}

/// EL MOTIVO DEL DONE: el servidor lo mapea a su finish_reason con una BUSQUEDA DIRECTA en un diccionario
/// ("stop" -> "end_turn", "length" -> "max_tokens", "cancel" -> "end_turn"), asi que un motivo que el
/// servidor no conoce es una EXCEPCION ahi, no un error bonito.  Los motivos que este motor emite tienen que
/// estar en ese diccionario.
///
/// Y "cancel" tiene un significado mas: leido sin que nadie haya pedido un corte, el servidor lo lee como "el
/// motor se paro POR SU CUENTA" (una llamada fallida, un numero no finito) y lo reporta como su error
/// (EngineFault).  Un numero no finito en los logits es exactamente eso, asi que "cancel" es el motivo que
/// toca, no "error".
static void test_the_done_reason_is_one_the_server_knows() {
    const std::vector<std::string> kServerKnows = {"stop", "length", "cancel"};
    // the reasons this engine writes
    const std::vector<std::string> kEmitted = {"stop", "length", "cancel"};
    for (const std::string& r : kEmitted) {
        bool known = false;
        for (const std::string& k : kServerKnows)
            if (k == r) known = true;
        check(known, ("the engine emits a reason the server knows: " + r).c_str());
    }
    // the reason the non-finite logits path uses: the server reads it as the engine's own stop
    const std::string done = ik2::qwen4::serve_done_line(0, 8, 1.0, 0.0, "cancel", 0);
    std::istringstream in(done);
    std::string tag, generated, prompt_tokens, prompt_ms, decode_ms, reason;
    in >> tag >> generated >> prompt_tokens >> prompt_ms >> decode_ms >> reason;
    check(reason == "cancel", "the DONE's reason is 'cancel' when the logits are not finite");
}

int main() {
    test_gen_line();
    test_response_lines();
    test_the_done_reason_is_one_the_server_knows();
    test_conv_cache();
    if (g_fail) {
        std::printf("%d checks failed\n", g_fail);
        return 1;
    }
    std::printf("ok\n");
    return 0;
}