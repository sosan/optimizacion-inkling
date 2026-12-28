// tests/ik2_qwen4_scratch_alloc_test.cpp - every field of the single-token scratch has to be ALLOCATED.
//
// WHY.  The single-token path (`layer_step` / `layer_step_hc` / `qsa_layer_step`) has its own scratch:
// `LayerScratch` with its GDN, MoE, expert and QSA halves.  The batch path has ANOTHER one
// (`BatchScratch`).  They were carved separately, and the single-token QSA half was forgotten: every one
// of its pointers was null, the first QSA layer of the decode wrote into the void, and the error
// surfaced on the next cuBLAS call as `status 7` (the corrupted context, not the null pointer).
//
// This test reads the source: every pointer field of every scratch the single-token path uses has to be
// carved in `alloc_scratch`.  It cannot run the carve: that needs a device.

#include <cstdio>
#include <fstream>
#include <regex>
#include <set>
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

std::string read_file(const char* path) {
    std::ifstream f(path);
    if (!f) {
        std::fprintf(stderr, "no puedo abrir %s (corre desde la raiz del repo)\n", path);
        ++g_failures;
        return {};
    }
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

/// The pointer fields of `struct <name> { ... }` in `text`.
///
/// Line by line: the struct's opening brace to the first line that is only `};`.  A regex over the whole
/// text is fragile (the closing brace is on its own line, and the structs nest).
std::vector<std::string> pointer_fields(const std::string& text, const std::string& name) {
    std::vector<std::string> out;
    const std::string open = "struct " + name + " {";
    const size_t at = text.find(open);
    if (at == std::string::npos) return out;
    size_t line_begin = text.find('\n', at);
    if (line_begin == std::string::npos) return out;
    const size_t end = text.find("\n};", line_begin);
    const std::string body =
        text.substr(line_begin, (end == std::string::npos ? text.size() : end) - line_begin);
    const std::regex field("\\b([a-z_][a-z_0-9]*)\\s*=\\s*nullptr");
    for (std::sregex_iterator it(body.begin(), body.end(), field), end_it; it != end_it; ++it)
        out.push_back(it->str(1));
    return out;
}

}  // namespace

int main() {
    const std::string model = read_file("src/ik2/ik2_qwen4_model.cu");
    if (model.empty()) return 1;

    // ---- the carve: everything between `alloc_scratch` and the end of the namespace
    const size_t start = model.find("bool alloc_scratch");
    check(start != std::string::npos, "no encuentro `alloc_scratch` en el modelo");
    if (start == std::string::npos) return 1;
    const std::string carve = model.substr(start, model.find("}  // namespace", start) - start);

    struct Half {
        const char* file;
        const char* struct_name;
        const char* prefix;   ///< how the carve names it: `s.<prefix>.<field>`
        const char* local;    ///< the local the carve binds it to (`q` for the QSA half)
    };
    // The four halves of the single-token scratch.  `LayerScratch`'s own fields are in the layer header.
    const Half halves[] = {
        {"src/ik2/ik2_qwen4_gdn.cuh", "GdnScratch", "gdn", nullptr},
        {"src/ik2/ik2_qwen4_moe.cuh", "MoeScratch", "moe", nullptr},
        {"src/ik2/ik2_qwen4_experts.cuh", "ExpertScratch", "experts", nullptr},
        {"src/ik2/ik2_qwen4_qsa.cuh", "QsaScratch", "qsa", "q"},
    };
    for (const Half& h : halves) {
        const std::string text = read_file(h.file);
        const std::vector<std::string> fields = pointer_fields(text, h.struct_name);
        check(!fields.empty(), std::string("no encuentro los campos de `") + h.struct_name + "`");
        for (const std::string& f : fields) {
            // The carve can spell the field as `s.<half>.<field>` or, for a half bound to a local, as
            // `<local>.<field>` - both are the same allocation.
            const std::string spelled = std::string("s.") + h.prefix + "." + f;
            const std::string spelled_local = h.local ? std::string(h.local) + "." + f : std::string();
            check(carve.find(spelled) != std::string::npos ||
                      (!spelled_local.empty() && carve.find(spelled_local) != std::string::npos),
                  "el campo `" + spelled + "` no se reserva en `alloc_scratch`: su puntero sera nulo");
        }
    }

    // ---- `LayerScratch`'s own fields (the ones that are not a sub-scratch)
    {
        const std::string text = read_file("src/ik2/ik2_qwen4_layer.cuh");
        for (const std::string& f : pointer_fields(text, "LayerScratch")) {
            if (f == "pool") continue;   // the experts' VRAM pool: not a cudaMalloc
            check(carve.find("s." + f) != std::string::npos,
                  "el campo `s." + f + "` no se reserva en `alloc_scratch`: su puntero sera nulo");
        }
    }

    if (g_failures) {
        std::fprintf(stderr, "\n%d comprobaciones fallaron\n", g_failures);
        return 1;
    }
    std::printf("ik2_qwen4_scratch_alloc_test: OK\n");
    return 0;
}
