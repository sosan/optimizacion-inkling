// src/ik2/ik2_qwen4_guard.cpp - la parte de HOST del guardian de los logits.
//
// ESTA EN UN .cpp Y NO EN EL .cu A PROPÓSITO: lo que hay aqui (el parseo del sesgo, el estado del bloque
// de pensamiento y el detokenizador que acumula) es ARITMÉTICA DE HOST, y un test de host la puede
// comprobar sin GPU.  El kernel (el sesgo sobre los logits) vive en ik2_qwen4_guard.cu.
#include "ik2_qwen4_guard.hpp"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace ik2::qwen4 {

namespace {

bool is_separator(char c) noexcept {
    return c == ',' || c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

}  // namespace

bool parse_logit_bias(const std::string& text, int vocab, LogitBias& out, std::string& err) {
    out = LogitBias{};
    if (vocab <= 0) {
        err = "logit bias: the vocabulary must be positive";
        return false;
    }
    out.vocab = vocab;
    out.values.assign((size_t) vocab, 0.0f);

    size_t pos = 0;
    while (pos < text.size()) {
        while (pos < text.size() && is_separator(text[pos])) ++pos;
        if (pos >= text.size()) break;
        const size_t begin = pos;
        while (pos < text.size() && !is_separator(text[pos])) ++pos;
        const std::string entry = text.substr(begin, pos - begin);

        // ---- "id:valor"
        const size_t colon = entry.find(':');
        if (colon == std::string::npos || colon == 0 || colon + 1 >= entry.size()) {
            err = "logit bias: '" + entry + "' is not id:value";
            return false;
        }
        const std::string id_text = entry.substr(0, colon);
        char* id_end = nullptr;
        errno = 0;
        const long id = std::strtol(id_text.c_str(), &id_end, 10);
        if (id_end == id_text.c_str() || *id_end != '\0' || id < 0 || id >= vocab) {
            err = "logit bias: the token id '" + id_text + "' is outside the vocabulary";
            return false;
        }

        // ---- el valor.  "-inf" banea el token, y un numero por debajo del veto tambien.
        const std::string value_text = entry.substr(colon + 1);
        char* value_end = nullptr;
        errno = 0;
        float value = std::strtof(value_text.c_str(), &value_end);
        if (value_end == value_text.c_str() || *value_end != '\0') {
            err = "logit bias: '" + entry + "' has an invalid value";
            return false;
        }
        if (std::isnan(value)) {
            err = "logit bias: NaN is not a bias";
            return false;
        }
        if (value == -INFINITY) value = kLogitBan;
        out.values[(size_t) id] = value;
    }
    return true;
}

// ---- EL GUARDIAN DEL PENSAMIENTO.
//
// Las marcas se buscan en la cola (los ultimos bytes), y se procesan EN ORDEN: la que aparece antes es la
// que va primero.  Asi un `<think>` y un `</think>` en el mismo trozo se interpretan en el orden en el que
// el modelo los escribio.
//
// La cola se recorta a `kTailMax` bytes, que es mas largo que la marca mas larga: una marca partida entre
// dos tokens se reconoce, porque la parte que faltaba sigue en la cola.

bool ThinkGuard::feed(const std::string& text) {
    if (text.empty()) return false;
    tail += text;
    if (tail.size() > kTailMax) tail.erase(0, tail.size() - kTailMax);

    bool changed = false;
    size_t pos = 0;
    for (;;) {
        // las tres marcas, y la que aparece antes es la que va primero
        const size_t at[3] = {tail.find(kOpen, pos), tail.find(kClose, pos), tail.find(kTool, pos)};
        int hit = -1;
        for (int i = 0; i < 3; ++i)
            if (at[i] != std::string::npos && (hit < 0 || at[i] < at[(size_t) hit])) hit = i;
        if (hit < 0) break;
        // kOpen abre; kClose y kTool cierran
        const bool opens = (hit == 0);
        const char* mark = (hit == 0) ? kOpen : (hit == 1 ? kClose : kTool);
        pos = at[(size_t) hit] + std::strlen(mark);
        if (opens != thinking) {
            thinking = opens;
            changed = true;
        }
    }
    return changed;
}

// ---- EL DETOKENIZADOR QUE ACUMULA.
//
// Un token puede ser medio caracter UTF-8: se guardan los bytes a medias hasta que forman un caracter
// completo.  La regla es la del UTF-8: el byte inicial dice cuantos bytes forman el caracter, y los
// siguientes son de continuacion (10xxxxxx).

namespace {

/// The bytes a UTF-8 sequence needs, from its first byte.  0 when the byte cannot start one.
int utf8_seq_len(unsigned char c) noexcept {
    if (c < 0x80) return 1;
    if (c < 0xC0) return 0;  // a continuation byte on its own: not valid
    if (c < 0xE0) return 2;
    if (c < 0xF0) return 3;
    if (c < 0xF8) return 4;
    return 0;
}

}  // namespace

std::string TextStream::push(const std::string& piece) {
    text += piece;
    pending += piece;
    std::string out;
    size_t i = 0;
    while (i < pending.size()) {
        const unsigned char c = (unsigned char) pending[i];
        const int len = utf8_seq_len(c);
        if (len == 0) {
            // un byte que no puede empezar un caracter: se suelta (no hay nada mejor que hacer con el)
            out.push_back((char) c);
            ++i;
            continue;
        }
        if (i + (size_t) len > pending.size()) break;  // el caracter no esta completo todavia
        out.append(pending, i, (size_t) len);
        i += (size_t) len;
    }
    pending.erase(0, i);
    return out;
}

}  // namespace ik2::qwen4
