// tests/ik2_qwen4_router_ids_host_test.cpp - the ids `experts_run` gets must be HOST memory.
//
// WHY.  `experts_run` (the single-token routed-expert path) decides on the HOST which expert to bring
// in - the copy of the expert's bytes from the GGUF is a host-launched memcpy - so it reads `ids[j]`
// THERE.  The batch path had been copying the ids to the host all along (`bs.host_ids`), but the
// single-token path passed `s.moe.ids`, a cudaMalloc'd DEVICE pointer: reading it on the host is a
// segfault, and it was the first thing decode did after the prefill survived.
//
// This test reads the CALLERS' source: every call to `experts_run` must pass a host buffer as its
// `ids` argument (a `std::vector`'s `.data()`, never a bare scratch field), and the scratch must
// resize the host buffer at load.  It cannot run the copy: that needs a device.

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FALLO: %s\n", what.c_str());
        ++g_failures;
    }
}

std::vector<std::string> read_lines(const char* path) {
    std::vector<std::string> out;
    std::ifstream f(path);
    if (!f) {
        std::fprintf(stderr, "no puedo abrir %s (corre desde la raiz del repo)\n", path);
        ++g_failures;
        return out;
    }
    std::string line;
    while (std::getline(f, line)) out.push_back(line);
    return out;
}

/// The text of the call that starts at line `i`, joined until its parentheses balance.
std::string call_text(const std::vector<std::string>& lines, size_t i) {
    std::string text;
    int depth = 0;
    bool started = false;
    for (size_t j = i; j < lines.size() && j < i + 8; ++j) {
        for (char c : lines[j]) {
            text += c;
            if (c == '(') {
                ++depth;
                started = true;
            } else if (c == ')') {
                --depth;
            }
        }
        if (started && depth <= 0) break;
    }
    return text;
}

/// The arguments of `f(...)`, split on the commas at paren depth zero.
std::vector<std::string> args_of(const std::string& text) {
    std::vector<std::string> args;
    std::string cur;
    int depth = 0;
    bool in_call = false;
    for (char c : text) {
        if (!in_call) {
            if (c == '(') in_call = true;
            continue;
        }
        if (c == '(') ++depth;
        if (c == ')') --depth;
        if (c == ',' && depth == 0) {
            args.push_back(cur);
            cur.clear();
            continue;
        }
        if (depth >= 0) cur += c;
    }
    if (!cur.empty()) args.push_back(cur);
    for (auto& a : args) {
        size_t b = a.find_first_not_of(" \t\n");
        size_t e = a.find_last_not_of(" \t\n");
        a = (b == std::string::npos) ? "" : a.substr(b, e - b + 1);
    }
    return args;
}

}  // namespace

int main() {
    const std::vector<const char*> kCallers = {
        "src/ik2/ik2_qwen4_layer.cu",   // layer_step_hc: the single-token decode (and the MTP through it)
        "src/ik2/ik2_qwen4_batch.cu",   // the batch path: must stay on host_pairs, never a device field
        "src/ik2/ik2_qwen4_mtp.cu",
    };
    int calls = 0;
    for (const char* path : kCallers) {
        const std::vector<std::string> lines = read_lines(path);
        for (size_t i = 0; i < lines.size(); ++i) {
            const std::string& L = lines[i];
            const size_t at = L.find("experts_run(");
            if (at == std::string::npos) continue;
            // `experts_run_grouped(` contains the same substring: skip it, its ids are host_pairs.
            if (L.compare(at, 19, "experts_run_grouped") == 0) continue;
            ++calls;
            const std::string text = call_text(lines, i);
            const std::vector<std::string> args = args_of(text);
            if (args.size() < 6) {
                check(false, std::string(path) + ": la llamada a experts_run tiene " +
                                 std::to_string(args.size()) + " argumentos, se esperaban >= 6");
                continue;
            }
            // arg[3] is `ids`: it must be a host buffer - a vector's .data(), never a bare field.
            const std::string& ids = args[3];
            check(ids.find(".data()") != std::string::npos,
                  std::string(path) + ": el ids de experts_run debe ser un buffer del HOST (" + ids +
                      "), no un campo del scratch del dispositivo");
            check(ids.find("host") != std::string::npos,
                  std::string(path) + ": el ids de experts_run debe llamarse host (" + ids + ")");
        }
    }
    check(calls > 0, "no encontre ninguna llamada a experts_run: el test ya no prueba nada");

    // the host buffer must be sized at load: an empty vector's .data() is nullptr.
    const std::vector<std::string> model = read_lines("src/ik2/ik2_qwen4_model.cu");
    bool resized = false;
    for (const std::string& L : model)
        if (L.find("host_ids.resize") != std::string::npos) resized = true;
    check(resized, "alloc_scratch no redimensiona el buffer host de los ids");

    if (g_failures) {
        std::fprintf(stderr, "\n%d comprobaciones fallaron\n", g_failures);
        return 1;
    }
    std::printf("ik2_qwen4_router_ids_host_test: OK (%d llamadas a experts_run)\n", calls);
    return 0;
}
