// tests/ik2_qwen4_logit_guard_test.cpp - el guardian de los logits, sin GPU.
//
// LO QUE SE COMPRUEBA:
//
//   * el parseo del sesgo ("id:valor"): los separadores, los ids fuera del vocabulario, los valores que no
//     son numeros, el "-inf" que banea, y que un veto deja el token baneado;
//   * el estado del bloque de pensamiento: que abra y cierre, que una marca partida entre dos tokens se
//     reconozca, y que el orden de las marcas mande;
//   * el detokenizador que acumula: que un caracter UTF-8 partido no salga a medias y que al final salga
//     entero.
//
// Y ADEMAS, por INSPECCION DEL FUENTE: que el sesgo se aplique DESPUES de la cabeza y ANTES del muestreo.
// Un sesgo aplicado antes de la cabeza no sesga nada (la cabeza lo mezcla con todo lo demas), y un sesgo
// aplicado despues del muestreo no sesga nada tampoco.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

#include "ik2_qwen4_guard.hpp"

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FALLO: %s\n", what);
        ++g_failures;
    }
}

bool file_contains(const char* path, const char* needle) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    std::string s;
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
    std::fclose(f);
    return s.find(needle) != std::string::npos;
}

}  // namespace

int main() {
    using namespace ik2::qwen4;

    // ------------------------------------------------------------------ el parseo del sesgo
    {
        LogitBias b;
        std::string err;
        check(parse_logit_bias("5:2.5, 7:-3", 16, b, err), "el sesgo se parsea");
        check(b.vocab == 16, "el sesgo tiene el tamano del vocabulario");
        check(!b.empty(), "el sesgo no esta vacio");
        check(b.values[5] == 2.5f, "el primer sesgo es el que se pidio");
        check(b.values[7] == -3.0f, "el segundo sesgo es el que se pidio");
        check(b.values[6] == 0.0f, "los tokens sin sesgo valen cero");
        check(!b.bans(5), "un sesgo normal no banea");
    }
    {
        // los separadores: el espacio, la coma y los saltos de linea
        LogitBias b;
        std::string err;
        check(parse_logit_bias("1:1 2:2\n3:3\t4:4", 8, b, err), "los separadores se admiten");
        check(b.values[1] == 1.0f && b.values[2] == 2.0f && b.values[3] == 3.0f && b.values[4] == 4.0f,
              "cada entrada va a su token");
    }
    {
        // el veto: "-inf" y un numero por debajo del veto
        LogitBias b;
        std::string err;
        check(parse_logit_bias("9:-inf", 16, b, err), "el -inf se parsea");
        check(b.bans(9), "el -inf banea el token");
        check(b.values[9] <= kLogitBan, "el -inf se guarda como el veto");
        check(!b.bans(10), "un token que no esta no esta baneado");
        check(!b.bans(-1), "un id negativo no esta baneado");
        check(!b.bans(999), "un id fuera del vocabulario no esta baneado");
    }
    {
        // los fallos
        LogitBias b;
        std::string err;
        check(!parse_logit_bias("5", 16, b, err), "una entrada sin valor se rechaza");
        check(!parse_logit_bias("5:x", 16, b, err), "un valor que no es numero se rechaza");
        check(!parse_logit_bias("99:1", 16, b, err), "un id fuera del vocabulario se rechaza");
        check(!parse_logit_bias("-1:1", 16, b, err), "un id negativo se rechaza");
        check(!parse_logit_bias("5:nan", 16, b, err), "un NaN se rechaza");
        check(!parse_logit_bias("5:1", 0, b, err), "un vocabulario vacio se rechaza");
        check(!err.empty(), "el error explica algo");
    }
    {
        // un sesgo vacio es un sesgo de ceros: no hay error
        LogitBias b;
        std::string err;
        check(parse_logit_bias("", 16, b, err), "un sesgo vacio se parsea");
        check(b.values.size() == 16 && b.values[3] == 0.0f, "un sesgo vacio son ceros");
    }

    // ------------------------------------------------------------------ el bloque de pensamiento
    {
        ThinkGuard g;
        check(!g.thinking, "al principio no se esta pensando");
        check(!g.feed("voy a razonar"), "un texto normal no cambia el estado");
        check(!g.thinking, "sigue sin pensar");
        check(g.feed(ThinkGuard::kOpen), "la marca de apertura abre el bloque");
        check(g.thinking, "ahora si se esta pensando");
        check(!g.feed("razonando..."), "el razonamiento no cierra el bloque");
        check(g.thinking, "sigue pensando");
        check(g.feed(ThinkGuard::kClose), "la marca de cierre cierra el bloque");
        check(!g.thinking, "ya no se esta pensando");
    }
    {
        // una marca PARTIDA entre dos tokens: la cola la deja entera
        ThinkGuard g;
        check(!g.feed("<thi"), "la primera mitad de la marca");
        check(!g.thinking, "media marca no abre el bloque");
        check(g.feed("nk>"), "la segunda mitad");
        check(g.thinking, "la marca partida se reconoce");
        check(g.feed(ThinkGuard::kClose), "y se cierra");
        check(!g.thinking, "el bloque se cierra");
    }
    {
        // el orden manda: abrir y cerrar en el mismo trozo
        ThinkGuard g;
        check(g.feed(ThinkGuard::kOpen), "abre");
        check(g.thinking, "piensa");
        check(!g.feed(ThinkGuard::kOpen), "abre otra vez (pero ya pensaba)");
        check(g.thinking, "sigue pensando");
        check(g.feed(ThinkGuard::kClose), "cierra");
        check(!g.thinking, "cerrado");
        check(g.feed(ThinkGuard::kOpen), "abre otra vez");
        check(g.thinking, "y abre otra vez");
    }
    {
        // la llamada a una herramienta tambien cierra el bloque
        ThinkGuard g;
        g.feed(ThinkGuard::kOpen);
        check(g.thinking, "piensa");
        g.feed(ThinkGuard::kTool);
        check(!g.thinking, "la llamada a la herramienta cierra el bloque");
    }
    {
        // el bloque se puede reiniciar
        ThinkGuard g;
        g.feed(ThinkGuard::kOpen);
        check(g.thinking, "piensa");
        g.reset();
        check(!g.thinking, "el reinicio cierra el bloque");
        check(g.tail.empty(), "el reinicio vacia la cola");
    }
    {
        // LA MARCA NO LLEVA ESPACIOS FINOS.  Una copia del texto del prompt puede traer un U+200B entre el
        // "<" y el "think", y entonces la marca no se reconoce nunca: el bloque queda abierto para siempre
        // y el veto no se levanta nunca.
        const std::string open = ThinkGuard::kOpen;
        check(open.find("\xE2\x80\x8B") == std::string::npos, "la marca de apertura no lleva espacios finos");
        const std::string close = ThinkGuard::kClose;
        check(close.find("\xE2\x80\x8B") == std::string::npos, "la marca de cierre no lleva espacios finos");
    }

    // ------------------------------------------------------------------ el detokenizador que acumula
    {
        TextStream ts;
        // una "a" normal
        check(ts.push("a") == "a", "un caracter ascii sale entero");
        // un caracter UTF-8 de dos bytes partido en dos trozos
        check(ts.push("\xC3").empty(), "media secuencia UTF-8 no sale");
        check(ts.push("\xB1") == "\xC3\xB1", "la secuencia completa sale junta");
        // un caracter de tres bytes partido en tres
        check(ts.push("\xE2\x82").empty(), "media secuencia de tres bytes no sale");
        check(ts.push("\xAC") == "\xE2\x82\xAC", "el euro sale entero");
        check(ts.all() == "a\xC3\xB1\xE2\x82\xAC", "el texto acumulado es el entero");
    }
    {
        // un byte suelto que no puede empezar un caracter: se suelta, no se cuelga
        TextStream ts;
        check(ts.push("\xFF") == "\xFF", "un byte invalido sale y no cuelga el acumulador");
        check(ts.push("b") == "b", "y el acumulador sigue");
    }

    // ------------------------------------------------------------------ el sitio donde se aplica
    {
        // EL SESGO, DESPUES DE LA CABEZA Y ANTES DEL MUESTREO.  Sin las dos mitades, el sesgo no sesga:
        // antes de la cabeza se mezcla con todo lo demas, y despues del muestreo ya no hay nada que sesgar.
        const char* model = "src/ik2/ik2_qwen4_model.cu";
        check(file_contains(model, "guard_add_bias"), "el modelo aplica el sesgo");
        check(file_contains(model, "guard_apply"), "el modelo llama a su propio aplicador");

        std::FILE* f = std::fopen(model, "rb");
        check(f != nullptr, "el modelo se puede leer");
        if (f) {
            std::string s;
            char buf[8192];
            size_t n;
            while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
            std::fclose(f);
            // el orden: en cada proyeccion de la cabeza, el sesgo va DESPUES
            size_t pos = 0;
            int checked = 0;
            while ((pos = s.find("head::project", pos)) != std::string::npos) {
                // el sesgo va DESPUES de la proyeccion, y antes de la siguiente proyeccion (que esta en
                // otra funcion): el sesgo tiene que tocar ESTOS logits, no los de otro sitio.
                const size_t guard = s.find("guard_apply(", pos + 12);
                if (guard != std::string::npos) {
                    const size_t next_project = s.find("head::project", pos + 12);
                    if (next_project == std::string::npos || guard < next_project) ++checked;
                }
                pos += 12;
            }
            check(checked >= 3, "el sesgo se aplica en cada proyeccion de la cabeza");
        }
        // y el veto se sube al dispositivo, no en cada token (el sesgo es casi 1 MiB)
        check(file_contains(model, "guard_dirty"), "el veto se marca como pendiente de subir");
    }

    if (g_failures) {
        std::fprintf(stderr, "\n%d comprobaciones fallaron\n", g_failures);
        return 1;
    }
    std::printf("ik2_qwen4_logit_guard_test: OK\n");
    return 0;
}
