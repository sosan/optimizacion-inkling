// src/ik2/ik2_qwen4_guard.hpp - EL GUARDIAN DE LOS LOGITS: el sesgo por token y el bloqueo del bloque de
// pensamiento.
//
// QUE HACE, Y POR QUE.
//
// Qwen4 escribe su razonamiento dentro de un bloque <think> y su respuesta despues.  El final del bloque
// es un token de parada (el EOS): si el motor se detiene en cuanto aparece un EOS, un modelo que
// razonamiento largo se corta a mitad del bloque de pensamiento y nunca llega a la respuesta.
//
// El guardian lleva el estado con el TEXTO, no con los ids: los ids de las marcas dependen del vocabulario
// del fichero (y este motor acepta cualquier GGUF), pero el texto no.  Mientras el bloque esta abierto,
// los tokens de parada quedan VETADOS: el sesgo de esos ids pasa a -infinito y el muestreo no puede
// sacarlos.
//
// EL SESGO.  Es un vector del tamano del vocabulario, cero en los tokens sin sesgo.  Un sesgo de menos que
// `kLogitBan` banea el token; los demas valores solo lo desplazan.  El mismo vector sirve para las dos
// cosas: el sesgo que el usuario pide y el veto del guardian son la misma estructura, y asi el veto se
// aplica en UN solo sitio (despues de la cabeza, antes del muestreo).
//
// LO QUE NO HACE.  No decide cuando termina una generacion: eso lo decide el bucle de generacion, que
// mira los tokens de parada.  El guardian solo cambia lo que el muestreo PUEDE sacar.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ik2::qwen4 {

/// Un sesgo que banea un token: cualquier valor por debajo de este lo hace.
inline constexpr float kLogitBan = -1e30f;

/// El sesgo por token: un vector del tamano del vocabulario, cero en los tokens sin sesgo.
struct LogitBias {
    int vocab = 0;
    std::vector<float> values;  ///< (vocab)

    bool empty() const noexcept { return values.empty(); }
    /// Whether the token is banned (its bias is at or below the ban).
    bool bans(int32_t id) const noexcept {
        if (id < 0 || (size_t) id >= values.size()) return false;
        return values[(size_t) id] <= kLogitBan;
    }
};

/// Parsea el sesgo: "id:valor, id:valor".
///
/// Los separadores son el espacio, la coma y los saltos de linea.  Un valor por debajo de `kLogitBan` (o
/// el texto "-inf") banea el token.  Falla si un id no cabe en el vocabulario, si el valor no es un numero
/// o si sobran separadores.
bool parse_logit_bias(const std::string& text, int vocab, LogitBias& out, std::string& err);

/// EL GUARDIAN DEL PENSAMIENTO.
///
/// El estado se lleva con el texto generado: se buscan las marcas de apertura y de cierre, y mientras la
/// ultima marca que se vio fue una de apertura el bloque esta abierto.  Las marcas se buscan en una cola
/// de los ultimos bytes, porque un token puede partir una marca en dos: la cola la deja entera.
struct ThinkGuard {
    /// La marca que abre el bloque de pensamiento.
    static constexpr const char* kOpen = "<think>";
    /// La que lo cierra.
    static constexpr const char* kClose = "</think>";
    /// La llamada a una herramienta: tambien cierra el bloque (el modelo ya no esta pensando, esta
    /// actuando).
    static constexpr const char* kTool = "<|tool_call|>";

    bool thinking = false;   ///< si el bloque esta abierto ahora mismo
    std::string tail;        ///< los ultimos bytes, para reconocer una marca partida

    /// La marca mas larga que se guarda en la cola: las tres de arriba, mas un margen.
    static constexpr size_t kTailMax = 64;

    /// Actualiza el estado con el texto recien generado.  Devuelve true si el estado cambio (y entonces
    /// el veto hay que volver a subir al dispositivo).
    bool feed(const std::string& text);

    /// Forget everything (a new request).
    void reset() {
        thinking = false;
        tail.clear();
    }
};

/// Un detokenizador que ACUMULA: un token puede ser medio caracter UTF-8, y printing a medias sale un
/// caracter roto en la terminal.
///
/// Los bytes se guardan hasta que forman un caracter completo; el texto completo se acumula aparte, que
/// es lo que necesita el guardian del pensamiento.
struct TextStream {
    std::string pending;  ///< bytes a medias, todavia no un caracter completo
    std::string text;     ///< todo el texto, para el guardian

    /// Anade el texto de un token.  Devuelve los caracteres completos que se pueden imprimir ya.
    std::string push(const std::string& piece);

    /// The whole text so far (for the think guard and for the summary).
    const std::string& all() const noexcept { return text; }
};

}  // namespace ik2::qwen4
