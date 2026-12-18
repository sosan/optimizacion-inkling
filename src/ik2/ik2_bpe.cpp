// src/ik2/ik2_bpe.cpp - the GPT-2 byte-level BPE of a GGUF's own tokenizer (see ik2_bpe.hpp).
//
// The pre-tokenizer's scanner is the engine's (engine/src/image/te/qwen2_tok.cpp): the same hand-written leftmost-
// alternative scanner over stable-diffusion.cpp's Oniguruma tables, so the pieces are the same ones the reference
// build cuts.  The byte-level alphabet is GPT-2's bytes_to_unicode (the same function), but the ids come from the
// GGUF: the vocabulary's order is read, not assumed.
#include "ik2_bpe.hpp"

#include "strata/artifact/gguf_reader.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

namespace strata {
namespace {

#include "qwen4_tok_unicode.inc"   // kUniL, kUniN, kUniS, kFold[8]: Oniguruma's, from the engine's probe

template <size_t N>
bool in_ranges(const uint32_t (&r)[N][2], uint32_t cp) {
    size_t lo = 0, hi = N;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (cp < r[mid][0]) hi = mid;
        else if (cp > r[mid][1]) lo = mid + 1;
        else return true;
    }
    return false;
}

bool is_L(uint32_t c) { return in_ranges(kUniL, c); }
bool is_N(uint32_t c) { return in_ranges(kUniN, c); }
bool is_S(uint32_t c) { return in_ranges(kUniS, c); }
bool is_crlf(uint32_t c) { return c == '\r' || c == '\n'; }
bool is_other(uint32_t c) { return !is_S(c) && !is_L(c) && !is_N(c); }      // [^\s\p{L}\p{N}]
bool folds_to(char letter, uint32_t c) {                                     // (?i:letter)
    switch (letter) {
    case 's': return in_ranges(kFold_s, c);
    case 't': return in_ranges(kFold_t, c);
    case 'r': return in_ranges(kFold_r, c);
    case 'e': return in_ranges(kFold_e, c);
    case 'v': return in_ranges(kFold_v, c);
    case 'm': return in_ranges(kFold_m, c);
    case 'l': return in_ranges(kFold_l, c);
    case 'd': return in_ranges(kFold_d, c);
    }
    return false;
}

// regex_valid_utf8 (core/regex.cpp) + decode: the code points and the byte offset of each (plus the end)
bool decode_utf8(const std::string& s, std::vector<uint32_t>& cps, std::vector<size_t>& at) {
    cps.clear();
    at.clear();
    size_t p = 0;
    while (p < s.size()) {
        at.push_back(p);
        const unsigned char lead = (unsigned char) s[p++];
        if (lead < 0x80) {
            cps.push_back(lead);
            continue;
        }
        int count = 0;
        if (lead >= 0xC2 && lead <= 0xDF) count = 1;
        else if (lead >= 0xE0 && lead <= 0xEF) count = 2;
        else if (lead >= 0xF0 && lead <= 0xF4) count = 3;
        if (count == 0 || s.size() - p < (size_t) count) return false;
        uint32_t cp = lead & (0x7F >> count);
        for (int i = 0; i < count; ++i) {
            const unsigned char b = (unsigned char) s[p++];
            if ((b & 0xC0) != 0x80) return false;
            cp = (cp << 6) | (b & 0x3F);
        }
        static const uint32_t minimum[] = {0, 0x80, 0x800, 0x10000};
        if (cp < minimum[count] || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
        cps.push_back(cp);
    }
    at.push_back(s.size());
    return true;
}

std::string utf8_of(uint32_t cp) {
    std::string s;
    if (cp < 0x80) s += (char) cp;
    else if (cp < 0x800) { s += (char) (0xC0 | (cp >> 6)); s += (char) (0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) {
        s += (char) (0xE0 | (cp >> 12));
        s += (char) (0x80 | ((cp >> 6) & 0x3F));
        s += (char) (0x80 | (cp & 0x3F));
    } else {
        s += (char) (0xF0 | (cp >> 18));
        s += (char) (0x80 | ((cp >> 12) & 0x3F));
        s += (char) (0x80 | ((cp >> 6) & 0x3F));
        s += (char) (0x80 | (cp & 0x3F));
    }
    return s;
}

// The Qwen pre-tokenizer on one piece of code points: the end index of the match that starts at i (every code point
// starts a match: the alternatives cover L, N, whitespace and everything else, and none matches empty).
size_t match_at(const std::vector<uint32_t>& c, size_t i) {
    const size_t n = c.size();
    auto L = [&](size_t k) { return k < n && is_L(c[k]); };
    // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d), alternatives in this order
    if (c[i] == '\'' && i + 1 < n) {
        if (folds_to('s', c[i + 1]) || folds_to('t', c[i + 1])) return i + 2;
        if (i + 2 < n && folds_to('r', c[i + 1]) && folds_to('e', c[i + 2])) return i + 3;
        if (i + 2 < n && folds_to('v', c[i + 1]) && folds_to('e', c[i + 2])) return i + 3;
        if (folds_to('m', c[i + 1])) return i + 2;
        if (i + 2 < n && folds_to('l', c[i + 1]) && folds_to('l', c[i + 2])) return i + 3;
        if (folds_to('d', c[i + 1])) return i + 2;
    }
    // 2. [^\r\n\p{L}\p{N}]?\p{L}+
    {
        size_t k = i;
        if (!is_crlf(c[i]) && !is_L(c[i]) && !is_N(c[i]) && L(i + 1)) k = i + 1;
        if (L(k)) {
            while (L(k)) ++k;
            return k;
        }
    }
    // 3. \p{N}
    if (is_N(c[i])) return i + 1;
    // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
    {
        size_t k = i;
        if (c[i] == ' ' && i + 1 < n && is_other(c[i + 1])) k = i + 1;
        if (is_other(c[k])) {
            while (k < n && is_other(c[k])) ++k;
            while (k < n && is_crlf(c[k])) ++k;
            return k;
        }
    }
    // the whitespace run W = [i, w)
    size_t w = i;
    while (w < n && is_S(c[w])) ++w;
    // 5. \s*[\r\n]+  (\s* gives back until the last CR / LF of the run)
    for (size_t k = w; k > i; --k)
        if (is_crlf(c[k - 1])) return k;
    // 6. \s+(?!\S)
    if (w == n) return w;
    if (w - i >= 2) return w - 1;
    // 7. \s+
    return w;
}

}  // namespace

struct BpeTokenizer::Impl {
    std::unordered_map<std::string, int32_t> id;      // the token string -> its id (the GGUF's)
    std::unordered_map<std::string, int32_t> rank;    // "a b" -> the merge's rank
    std::vector<std::string> vocab;                   // the id -> the token string
    std::vector<std::string> byte_str;                // the byte -> its byte-level character (UTF-8)
    std::vector<int32_t> byte_id;                     // the byte -> the id of its byte-level character
    std::unordered_map<std::string, int32_t> byte_of;  // the byte-level character -> the byte
    std::vector<std::string> specials;                // the control literals, longest first
    std::vector<int32_t> control_ids;                 // the control ids, in the GGUF's order
    std::unordered_map<int32_t, std::string> control_literal;

    // GPT-2's bytes_to_unicode: '!'..'~', 161..172 and 174..255 keep their value, the others become 256 + n, in this
    // order.  The ids are the GGUF's (the vocabulary's order is read, not assumed).
    void init_bytes() {
        std::vector<int> order;
        bool kept[256] = {};
        for (int b = '!'; b <= '~'; ++b) { order.push_back(b); kept[b] = true; }
        for (int b = 161; b <= 172; ++b) { order.push_back(b); kept[b] = true; }
        for (int b = 174; b <= 255; ++b) { order.push_back(b); kept[b] = true; }
        uint32_t cp_of[256] = {};
        for (int b : order) cp_of[b] = (uint32_t) b;
        int extra = 0;
        for (int b = 0; b < 256; ++b)
            if (!kept[b]) { order.push_back(b); cp_of[b] = 256 + extra++; }
        byte_str.assign(256, std::string());
        byte_id.assign(256, -1);
        for (int b = 0; b < 256; ++b) {
            byte_str[b] = utf8_of(cp_of[b]);
            byte_of[byte_str[b]] = b;
            auto it = id.find(byte_str[b]);
            byte_id[b] = it == id.end() ? -1 : it->second;
        }
    }

    // GPT-2's BPE: the pair with the lowest rank merges first, over and over.
    std::vector<std::string> bpe(std::vector<std::string> word) const {
        if (word.size() < 2) return word;
        while (true) {
            int32_t best = -1;
            size_t at = 0;
            for (size_t i = 0; i + 1 < word.size(); ++i) {
                auto it = rank.find(word[i] + " " + word[i + 1]);
                if (it != rank.end() && (best < 0 || it->second < best)) best = it->second, at = i;
            }
            if (best < 0) break;
            const std::string a = word[at], b = word[at + 1];
            std::vector<std::string> nw;
            for (size_t i = 0; i < word.size();) {
                if (i + 1 < word.size() && word[i] == a && word[i + 1] == b) {
                    nw.push_back(a + b);
                    i += 2;
                } else {
                    nw.push_back(word[i]);
                    i += 1;
                }
            }
            word.swap(nw);
            if (word.size() == 1) break;
        }
        return word;
    }

    bool emit(const std::string& tok, std::vector<int32_t>& ids, std::string* err) const {
        auto it = id.find(tok);
        if (it == id.end()) {
            if (err) *err = "bpe: the tokenizer's vocabulary has no token '" + tok + "'";
            return false;
        }
        ids.push_back(it->second);
        return true;
    }

    // One piece of plain text: the pre-tokenizer, the byte-level alphabet and the merges.
    bool encode_piece(const std::string& piece, std::vector<int32_t>& ids, std::string* err) const {
        std::vector<uint32_t> c;
        std::vector<size_t> at;
        if (!decode_utf8(piece, c, at)) {
            if (err) *err = "bpe: the text is not valid UTF-8";
            return false;
        }
        for (size_t i = 0; i < c.size();) {
            const size_t e = match_at(c, i);
            std::vector<std::string> word;
            word.reserve(e - i);
            for (size_t b = at[i]; b < at[e]; ++b) word.push_back(byte_str[(unsigned char) piece[b]]);
            for (const auto& t : bpe(std::move(word)))
                if (!emit(t, ids, err)) return false;
            i = e;
        }
        return true;
    }
};

BpeTokenizer::BpeTokenizer(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

BpeTokenizer::~BpeTokenizer() = default;

size_t BpeTokenizer::vocab_size() const { return impl_ ? impl_->vocab.size() : 0; }

const std::vector<int32_t>& BpeTokenizer::control_ids() const { return impl_->control_ids; }

const std::string& BpeTokenizer::control_literal(int32_t id) const {
    static const std::string kEmpty;
    auto it = impl_->control_literal.find(id);
    return it == impl_->control_literal.end() ? kEmpty : it->second;
}

std::unique_ptr<BpeTokenizer> BpeTokenizer::from_gguf(const std::string& path, std::string* err) {
    auto fail = [&](const std::string& m) -> std::unique_ptr<BpeTokenizer> {
        if (err) *err = "bpe: " + path + ": " + m;
        return nullptr;
    };
    std::unique_ptr<GgufFile> g;
    try {
        g = std::make_unique<GgufFile>(path);
    } catch (const std::exception& e) {
        return fail(e.what());
    }
    MetaValue toks, merges, types;
    if (!g->get_full("tokenizer.ggml.tokens", toks)) return fail("no tokenizer.ggml.tokens");
    if (!g->get_full("tokenizer.ggml.merges", merges)) return fail("no tokenizer.ggml.merges");
    const bool have_types = g->get_full("tokenizer.ggml.token_type", types);

    auto impl = std::make_unique<Impl>();
    impl->vocab.reserve(toks.items.size());
    for (size_t i = 0; i < toks.items.size(); ++i) {
        if (toks.items[i].type != MetaType::STRING) return fail("tokenizer.ggml.tokens is not a list of strings");
        impl->vocab.push_back(toks.items[i].s);
        impl->id.emplace(impl->vocab.back(), (int32_t) i);
    }
    for (size_t i = 0; i < merges.items.size(); ++i) {
        if (merges.items[i].type != MetaType::STRING) return fail("tokenizer.ggml.merges is not a list of strings");
        const std::string& m = merges.items[i].s;
        const size_t sp = m.find(' ');
        if (sp == std::string::npos) return fail("a merge without a space: '" + m + "'");
        // the rank is the merge's own order; a merge listed twice keeps its last rank
        impl->rank[m] = (int32_t) i;
    }
    // the control tokens: the ones of type 3 (llama.cpp's GGUF_TOKEN_TYPE_CONTROL)
    if (have_types) {
        for (size_t i = 0; i < types.items.size() && i < impl->vocab.size(); ++i) {
            if (types.items[i].type != MetaType::U32 && types.items[i].type != MetaType::I32) continue;
            if (types.items[i].u != 3) continue;
            impl->control_ids.push_back((int32_t) i);
            impl->control_literal[(int32_t) i] = impl->vocab[i];
            impl->specials.push_back(impl->vocab[i]);
        }
    }
    // the longest literal first: at the same position the longest one wins
    std::sort(impl->specials.begin(), impl->specials.end(),
              [](const std::string& a, const std::string& b) { return a.size() > b.size(); });
    impl->init_bytes();
    return std::unique_ptr<BpeTokenizer>(new BpeTokenizer(std::move(impl)));
}

bool BpeTokenizer::encode(const std::string& text, std::vector<int32_t>& ids, std::string* err) const {
    ids.clear();
    // the control literals are split out of the text (llama.cpp's tokenizer_st_partition): at each step the
    // earliest literal wins, and the longest one at the same position
    size_t pos = 0;
    while (pos < text.size()) {
        size_t next = text.size();
        int match = -1;
        size_t mlen = 0;
        for (size_t s = 0; s < impl_->specials.size(); ++s) {
            const size_t p = text.find(impl_->specials[s], pos);
            const size_t len = impl_->specials[s].size();
            if (p != std::string::npos && (p < next || (p == next && len > mlen))) next = p, match = (int) s, mlen = len;
        }
        if (next > pos && !impl_->encode_piece(text.substr(pos, next - pos), ids, err)) {
            ids.clear();
            return false;
        }
        if (match < 0) break;
        const std::string& lit = impl_->specials[match];
        auto it = impl_->id.find(lit);
        if (it == impl_->id.end()) {
            if (err) *err = "bpe: the control token '" + lit + "' has no id";
            ids.clear();
            return false;
        }
        ids.push_back(it->second);
        pos = next + lit.size();
    }
    return true;
}

bool BpeTokenizer::decode(const std::vector<int32_t>& ids, std::string& text, std::string* err) const {
    text.clear();
    for (int32_t id : ids) {
        if (id < 0 || (size_t) id >= impl_->vocab.size()) {
            if (err) *err = "bpe: the id " + std::to_string(id) + " is not in the vocabulary";
            return false;
        }
        const std::string& tok = impl_->vocab[id];
        auto ctl = impl_->control_literal.find(id);
        if (ctl != impl_->control_literal.end()) {
            text += ctl->second;
            continue;
        }
        // the byte-level inverse: every character is one byte
        size_t p = 0;
        while (p < tok.size()) {
            // the character is one UTF-8 sequence; the tables key it by its bytes
            size_t len = 1;
            const unsigned char c = (unsigned char) tok[p];
            if (c >= 0xF0) len = 4;
            else if (c >= 0xE0) len = 3;
            else if (c >= 0xC0) len = 2;
            auto it = impl_->byte_of.find(tok.substr(p, len));
            if (it == impl_->byte_of.end()) {
                if (err) *err = "bpe: the token '" + tok + "' has no byte-level form";
                return false;
            }
            text += (char) it->second;
            p += len;
        }
    }
    return true;
}

}  // namespace strata
