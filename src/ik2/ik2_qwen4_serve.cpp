// La parte de host del camino --serve: el formato de la linea y la cache de conversaciones.
// Sin CUDA a proposito: el test de host la enlaza tal cual.
#include "ik2_qwen4_serve.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ik2::qwen4 {

namespace {

/// El numero entero de una cadena, o `fallo` si no lo es (los signos y los espacios valen).
bool parse_int(const std::string& s, long long& out) {
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (errno != 0 || end == s.c_str() || *end != '\0') return false;
    out = v;
    return true;
}

/// El flotante de una cadena, o `fallo` si no lo es.
bool parse_double(const std::string& s, double& out) {
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (errno != 0 || end == s.c_str() || *end != '\0') return false;
    out = v;
    return true;
}

/// Los ids: "1,2,3" -> {1,2,3}.  Un id vacio es un error (no un token suelto).
bool parse_ids(const std::string& s, std::vector<int>& out, std::string& err) {
    out.clear();
    size_t i = 0;
    while (i <= s.size()) {
        const size_t j = s.find(',', i);
        const std::string tok = s.substr(i, j == std::string::npos ? std::string::npos : j - i);
        if (tok.empty()) {
            err = "the token list has an empty id";
            return false;
        }
        long long v = 0;
        if (!parse_int(tok, v) || v < 0 || v > 0x7fffffff) {
            err = "the token list has a bad id: " + tok;
            return false;
        }
        out.push_back((int) v);
        if (j == std::string::npos) break;
        i = j + 1;
    }
    if (out.empty()) {
        err = "the request has no tokens";
        return false;
    }
    return true;
}

}  // namespace

bool parse_serve_gen(const std::string& line, ServeRequest& out, std::string& err) {
    out = ServeRequest();
    err.clear();

    // la linea: "GEN <max_new> [clave=valor ...] <ids>"
    size_t i = 0;
    auto next = [&](std::string& tok) -> bool {
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
        if (i >= line.size()) return false;
        const size_t j = line.find_first_of(" \t", i);
        tok = line.substr(i, j == std::string::npos ? std::string::npos : j - i);
        i = (j == std::string::npos) ? line.size() : j;
        return true;
    };

    std::string head;
    if (!next(head)) {
        err = "the line is empty";
        return false;
    }
    if (head != "GEN") {
        err = "not a GEN line";
        return false;
    }
    std::string tok;
    if (!next(tok)) {
        err = "the GEN line has no token count";
        return false;
    }
    long long max_new = 0;
    if (!parse_int(tok, max_new) || max_new < 0) {
        err = "the GEN line's token count is not a number: " + tok;
        return false;
    }
    out.p.max_new = (int) max_new;

    // las claves y la lista de ids.  La lista de ids es el ultimo trozo sin '=': las claves van antes.
    std::string ids_text;
    bool have_ids = false;
    while (next(tok)) {
        const size_t eq = tok.find('=');
        if (eq == std::string::npos) {
            if (have_ids) {
                err = "the GEN line has two token lists";
                return false;
            }
            ids_text = tok;
            have_ids = true;
            continue;
        }
        const std::string key = tok.substr(0, eq);
        const std::string val = tok.substr(eq + 1);
        if (key == "temperature") {
            double v = 0;
            if (!parse_double(val, v)) {
                err = "temperature is not a number: " + val;
                return false;
            }
            out.p.temperature = v;
        } else if (key == "top_p") {
            double v = 0;
            if (!parse_double(val, v)) {
                err = "top_p is not a number: " + val;
                return false;
            }
            out.p.top_p = v;
        } else if (key == "min_p") {
            double v = 0;
            if (!parse_double(val, v)) {
                err = "min_p is not a number: " + val;
                return false;
            }
            out.p.min_p = v;
        } else if (key == "top_k") {
            long long v = 0;
            if (!parse_int(val, v) || v < 0) {
                err = "top_k is not a number: " + val;
                return false;
            }
            out.p.top_k = (int) v;
        } else if (key == "seed") {
            long long v = 0;
            if (!parse_int(val, v)) {
                err = "seed is not a number: " + val;
                return false;
            }
            out.p.seed = v;
        }
        // las claves que no se conocen se ignoran: el servidor las manda para el motor que las tiene.
    }
    if (!have_ids) {
        err = "the GEN line has no tokens";
        return false;
    }
    return parse_ids(ids_text, out.ids, err);
}

void ConvCache::set_slots(int n) {
    if (n < 1) n = 1;
    m_slots.assign((size_t) n, Slot());
}

ConvCache::Match ConvCache::match(const std::vector<int>& ids) const {
    Match best;
    for (size_t s = 0; s < m_slots.size(); ++s) {
        const std::vector<int>& h = m_slots[s].hist;
        size_t l = 0;
        while (l < h.size() && l < ids.size() && h[l] == ids[l]) ++l;
        if (l > (size_t) best.common) {
            best.slot = (int) s;
            best.common = (int64_t) l;
        }
    }
    return best;
}

int64_t ConvCache::reuse_from(int slot, int64_t common) const {
    if (slot < 0 || slot >= (int) m_slots.size()) return -1;
    const int64_t p = m_slots[(size_t) slot].snap_pos;
    // la instantanea tiene que estar en una posicion que no pase del prefijo comun: si esta mas
    // adelante, el estado que guarda ya no describe la posicion del prefijo (los tokens delante
    // cambiaron) y no vale.
    if (p < 0 || p > common) return -1;
    return p;
}

void ConvCache::commit(int slot, const std::vector<int>& ids) {
    if (slot < 0 || slot >= (int) m_slots.size()) return;
    m_slots[(size_t) slot].hist = ids;
    m_slots[(size_t) slot].snap_pos = (int64_t) ids.size();
}

int64_t ConvCache::snap_pos(int slot) const {
    if (slot < 0 || slot >= (int) m_slots.size()) return -1;
    return m_slots[(size_t) slot].snap_pos;
}

const std::vector<int>& ConvCache::hist(int slot) const {
    static const std::vector<int> empty;
    if (slot < 0 || slot >= (int) m_slots.size()) return empty;
    return m_slots[(size_t) slot].hist;
}

std::string serve_pp_line(int64_t done, int64_t total, double ms, double tok_s, int64_t reused) {
    char buf[160];
    std::snprintf(buf, sizeof buf, "PP %lld %lld %.1f %.1f %lld", (long long) done, (long long) total, ms, tok_s,
                  (long long) reused);
    return std::string(buf);
}

std::string serve_done_line(int generated, size_t prompt_tokens, double prompt_ms, double decode_ms,
                            const char* reason, int64_t reused) {
    char buf[256];
    std::snprintf(buf, sizeof buf, "DONE %d %zu %.1f %.1f %s 0 0 %lld", generated, prompt_tokens, prompt_ms,
                  decode_ms, reason ? reason : "", (long long) reused);
    return std::string(buf);
}

}  // namespace ik2::qwen4
