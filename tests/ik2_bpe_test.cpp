// tests/ik2_bpe_test.cpp - the byte-level BPE of a GGUF's own tokenizer.
//
// The golden vectors come from tools/qwen4/bpe_golden.py (the GGUF's vocabulary and merges, the Qwen pre-tokenizer
// over the `regex` module's Unicode properties and GPT-2's merge loop).  The fixture (tests/data/ik2_bpe_fixture.txt)
// carries the tokens and the merges those cases touch; this test expands it into a synthetic GGUF - a metadata-only
// file with the vocabulary's real ids - so the whole path is exercised (the reader, the ranks, the pre-tokenizer,
// the byte-level alphabet and the id lookup) without the 15 GB model.
//
//   ik2_bpe_test <fixture.txt> <golden.txt>
#include "ik2_bpe.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what.c_str());
        ++g_failures;
    }
}

std::string from_hex(const std::string& hex) {
    std::string out;
    out.reserve(hex.size() / 2);
    for (size_t i = 0; i + 1 < hex.size(); i += 2) {
        const int hi = std::isdigit((unsigned char) hex[i]) ? hex[i] - '0' : (std::tolower((unsigned char) hex[i]) - 'a' + 10);
        const int lo = std::isdigit((unsigned char) hex[i + 1]) ? hex[i + 1] - '0'
                                                             : (std::tolower((unsigned char) hex[i + 1]) - 'a' + 10);
        out += (char) ((hi << 4) | lo);
    }
    return out;
}

void put_u32(std::string& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out += (char) ((v >> (8 * i)) & 0xFF);
}
void put_u64(std::string& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out += (char) ((v >> (8 * i)) & 0xFF);
}
void put_str(std::string& out, const std::string& s) {
    put_u64(out, s.size());
    out += s;
}
void put_str_array(std::string& out, const std::string& key, const std::vector<std::string>& v) {
    put_str(out, key);
    put_u32(out, 9);       // ARRAY
    put_u32(out, 8);       // STRING
    put_u64(out, v.size());
    for (const auto& s : v) put_str(out, s);
}
void put_i32_array(std::string& out, const std::string& key, const std::vector<uint32_t>& v) {
    put_str(out, key);
    put_u32(out, 9);       // ARRAY
    put_u32(out, 4);       // I32
    put_u64(out, v.size());
    for (uint32_t x : v) put_u32(out, x);
}

// The fixture: the tokens (the id, the token string in hex) and the merges (in their rank order).
struct Fixture {
    std::map<int32_t, std::string> tokens;
    std::vector<std::string> merges;
};

Fixture read_fixture(const std::string& path) {
    Fixture f;
    std::ifstream in(path);
    if (!in) {
        std::printf("FAIL: cannot open %s\n", path.c_str());
        ++g_failures;
        return f;
    }
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        std::string kind;
        ls >> kind;
        if (kind == "T") {
            int32_t id = 0;
            std::string hex;
            ls >> id >> hex;
            f.tokens[id] = from_hex(hex);
        } else if (kind == "M") {
            std::string hex;
            ls >> hex;
            f.merges.push_back(from_hex(hex));
        }
    }
    return f;
}

// The synthetic GGUF: the vocabulary at its real ids (the gaps are empty strings), the merges, the token types (3 =
// control for the control tokens, 1 = normal for the rest).
bool write_gguf(const std::string& path, const Fixture& f) {
    int32_t max_id = 0;
    for (const auto& [id, tok] : f.tokens) (void) tok, max_id = std::max(max_id, id);
    std::vector<std::string> vocab((size_t) max_id + 1);
    std::vector<uint32_t> types((size_t) max_id + 1, 1);
    for (const auto& [id, tok] : f.tokens) {
        vocab[(size_t) id] = tok;
        // a control token is the one whose literal looks like one
        if (tok.size() > 3 && tok.compare(0, 2, "<|") == 0) types[(size_t) id] = 3;
    }
    std::string out;
    out += "GGUF";
    put_u32(out, 3);            // version
    put_u64(out, 0);            // n_tensors
    put_u64(out, 3);            // n_kv
    put_str_array(out, "tokenizer.ggml.tokens", vocab);
    put_str_array(out, "tokenizer.ggml.merges", f.merges);
    put_i32_array(out, "tokenizer.ggml.token_type", types);
    std::ofstream o(path, std::ios::binary);
    if (!o) {
        std::printf("FAIL: cannot write %s\n", path.c_str());
        ++g_failures;
        return false;
    }
    o.write(out.data(), (std::streamsize) out.size());
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string fixture_path = argc > 1 ? argv[1] : "tests/data/ik2_bpe_fixture.txt";
    const std::string golden_path = argc > 2 ? argv[2] : "tests/data/ik2_bpe_golden.txt";
    const std::string gguf_path = "/tmp/ik2_bpe_fixture.gguf";

    const Fixture f = read_fixture(fixture_path);
    if (g_failures) return 1;
    if (f.tokens.empty() || f.merges.empty()) {
        std::printf("FAIL: the fixture is empty\n");
        return 1;
    }
    if (!write_gguf(gguf_path, f)) return 1;

    std::string err;
    auto tok = strata::BpeTokenizer::from_gguf(gguf_path, &err);
    if (!tok) {
        std::printf("FAIL: from_gguf: %s\n", err.c_str());
        return 1;
    }
    check(tok->vocab_size() > 0, "the vocabulary is empty");

    std::ifstream golden(golden_path);
    if (!golden) {
        std::printf("FAIL: cannot open %s\n", golden_path.c_str());
        return 1;
    }
    int n_cases = 0;
    std::string line;
    while (std::getline(golden, line)) {
        if (line.empty() || line[0] == '#') continue;
        const size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        const std::string text = from_hex(line.substr(0, sp));
        std::vector<int32_t> want;
        {
            std::istringstream ls(line.substr(sp + 1));
            std::string tok_s;
            while (std::getline(ls, tok_s, ',')) {
                if (!tok_s.empty()) want.push_back((int32_t) std::stol(tok_s));
            }
        }
        std::vector<int32_t> got;
        if (!tok->encode(text, got, &err)) {
            std::printf("FAIL: encode(%s): %s\n", line.substr(0, sp).c_str(), err.c_str());
            ++g_failures;
            continue;
        }
        if (got != want) {
            std::ostringstream os;
            os << "the ids of '" << text.substr(0, 40) << "': want";
            for (int32_t v : want) os << " " << v;
            os << ", got";
            for (int32_t v : got) os << " " << v;
            std::printf("FAIL: %s\n", os.str().c_str());
            ++g_failures;
        }
        // the round trip: the ids give the text back (the byte-level inverse)
        std::string back;
        if (!tok->decode(want, back, &err)) {
            std::printf("FAIL: decode: %s\n", err.c_str());
            ++g_failures;
        } else if (back != text) {
            std::printf("FAIL: the round trip of '%s' gave '%s'\n", text.c_str(), back.c_str());
            ++g_failures;
        }
        ++n_cases;
    }
    if (n_cases == 0) {
        std::printf("FAIL: no cases\n");
        return 1;
    }
    if (g_failures) {
        std::printf("%d failures over %d cases\n", g_failures, n_cases);
        return 1;
    }
    std::printf("all OK (%d cases)\n", n_cases);
    return 0;
}
