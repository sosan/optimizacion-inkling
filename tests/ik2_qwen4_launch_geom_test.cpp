// tests/ik2_qwen4_launch_geom_test.cpp - the LAUNCH GEOMETRY of every kernel has to match its indexing.
//
// WHY.  A CUDA kernel's indexing is written in terms of `blockIdx`, `blockDim` and `threadIdx`, and the
// launch says how many of each there are.  If the two disagree, the kernel reads or writes outside what
// it was given, and NOTHING says so: the launch succeeds, the kernel runs, and the result is just wrong.
//
// The bug this test was written for: `axpy_group_kernel` walks `blockIdx.x` for the element of a row and
// `blockIdx.y` for the row of the group, but it was launched 1-D.  So `blockIdx.y` was always 0 (only the
// group's first row was accumulated) and `blockDim.x` was the number of rows (the element index counted
// in strides of rows: 64 of 2048).  The MoE of the batched path - the PREFILL's - was quietly wrong.
//
// So the check is on the SOURCE, for EVERY kernel of the tree: a kernel that reads `blockIdx.y` (or
// `blockIdx.z`) has to be launched with a grid of at least that many dimensions.
//
// It is a source check because the alternative - running it - needs a GPU, and this is exactly the kind
// of bug that a GPU-less CI cannot see.

#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string slurp(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

/// The body of the kernel `name`: from its `__global__ void name(` to the line that closes it.
std::string kernel_body(const std::string& src, const std::string& name) {
    const size_t at = src.find("__global__ void " + name + "(");
    if (at == std::string::npos) return "";
    const size_t open = src.find('{', at);
    if (open == std::string::npos) return "";
    int depth = 0;
    for (size_t i = open; i < src.size(); ++i) {
        if (src[i] == '{') ++depth;
        else if (src[i] == '}') {
            --depth;
            if (depth == 0) return src.substr(open, i - open + 1);
        }
    }
    return "";
}

/// How many dimensions the grid expression has: 0 when it is not a `dim3` at all.
///
/// `dim3(a)` is ONE dimension, `dim3(a, b)` two, `dim3(a, b, c)` three - and the difference matters: a
/// kernel that walks `blockIdx.y` launched with a one-dimensional grid only ever sees row 0.
int grid_dims(const std::string& src, const std::string& grid, size_t before) {
    // un `dim3(...)` construido en la propia expresion: se cuentan sus comas de primer nivel
    const size_t at = grid.find("dim3(");
    if (at != std::string::npos) {
        const size_t open = grid.find('(', at);
        int depth = 0, commas = 0;
        for (size_t i = open; i < grid.size(); ++i) {
            const char c = grid[i];
            if (c == '(') ++depth;
            else if (c == ')') {
                --depth;
                if (depth == 0) break;
            } else if (c == ',' && depth == 1) ++commas;
        }
        return commas + 1;
    }
    // un identificador simple: se busca su declaracion (`dim3 grid(...)`)
    std::string name = grid;
    while (!name.empty() && (name.back() == ' ' || name.back() == '\t')) name.pop_back();
    if (name.empty()) return 0;
    if (name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") != std::string::npos)
        return 0;
    // la declaracion EN SCOPE es la mas cercana por delante del lanzamiento: el nombre se reutiliza
    size_t d = std::string::npos;
    char open_ch = '(';
    for (const char br : {'(', '{'}) {
        const std::string needle = "dim3 " + name + br;
        size_t at = src.find(needle);
        while (at != std::string::npos && at < before) {
            d = at;
            open_ch = br;
            at = src.find(needle, at + 1);
        }
    }
    if (d == std::string::npos) return 0;
    const size_t open = src.find(open_ch, d);
    int depth = 0, commas = 0;
    for (size_t i = open; i < src.size(); ++i) {
        const char c = src[i];
        if (c == '(' || c == '{') ++depth;
        else if (c == ')' || c == '}') {
            --depth;
            if (depth == 0) break;
        } else if (c == ',' && depth == 1) ++commas;
    }
    return commas + 1;
}

/// The launch's fields, split at the top level (the commas inside the parentheses are not separators).
std::vector<std::string> launch_fields(const std::string& l) {
    std::vector<std::string> out;
    int depth = 0;
    std::string cur;
    for (char c : l) {
        if (c == '(') ++depth;
        else if (c == ')') --depth;
        if (c == ',' && depth == 0) {
            out.push_back(cur);
            cur.clear();
            continue;
        }
        cur += c;
    }
    out.push_back(cur);
    return out;
}

/// Every launch of `name` in `src`: the text between `name<<<` and the matching `>>>`.
struct Launch {
    std::string text;
    size_t pos = 0;   // donde empieza el lanzamiento, para buscar la declaracion en scope
};

std::vector<Launch> launches(const std::string& src, const std::string& name) {
    std::vector<Launch> out;
    const std::string needle = name + "<<<";
    size_t at = 0;
    while ((at = src.find(needle, at)) != std::string::npos) {
        const size_t open = at + needle.size();
        const size_t close = src.find(">>>", open);
        if (close == std::string::npos) break;
        out.push_back({src.substr(open, close - open), open});
        at = close + 3;
    }
    return out;
}

/// The names of the kernels the file declares.
std::vector<std::string> kernel_names(const std::string& src) {
    std::vector<std::string> out;
    size_t at = 0;
    const std::string needle = "__global__ void ";
    while ((at = src.find(needle, at)) != std::string::npos) {
        size_t p = at + needle.size();
        std::string name;
        while (p < src.size() && (std::isalnum((unsigned char)src[p]) || src[p] == '_')) name += src[p++];
        if (!name.empty()) out.push_back(name);
        at = p;
    }
    return out;
}

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FALLO: %s\n", what.c_str());
        ++g_failures;
    }
}

}  // namespace

int main(int argc, char** argv) {
    // los ficheros a revisar: los que se le pasen, o los del arbol por defecto
    std::vector<std::string> files;
    for (int i = 1; i < argc; ++i) files.push_back(argv[i]);
    if (files.empty()) {
        namespace fs = std::filesystem;
        for (const char* dir : {"src/ik2", "src/kernels/cuda"}) {
            std::error_code ec;
            if (!fs::exists(dir, ec)) continue;
            for (const auto& e : fs::directory_iterator(dir, ec)) {
                if (e.path().extension() == ".cu") files.push_back(e.path().string());
            }
        }
        std::sort(files.begin(), files.end());
    }
    if (files.empty()) {
        std::fprintf(stderr, "uso: %s <fichero.cu>...\n", argv[0]);
        return 2;
    }

    int n_kernels = 0;
    int n_launches = 0;
    for (const std::string& path : files) {
        const std::string src = slurp(path);
        if (src.empty()) {
            std::fprintf(stderr, "no se pudo abrir %s\n", path.c_str());
            return 2;
        }
        for (const std::string& name : kernel_names(src)) {
            const std::string body = kernel_body(src, name);
            if (body.empty()) continue;
            ++n_kernels;
            // ---- la dimension que el kernel necesita
            const bool uses_y = body.find("blockIdx.y") != std::string::npos;
            const bool uses_z = body.find("blockIdx.z") != std::string::npos;
            if (!uses_y && !uses_z) continue;  // un indice lineal: la rejilla 1-D vale
            const auto ls = launches(src, name);
            for (const Launch& lc : ls) {
                const std::string& l = lc.text;
                ++n_launches;
                const std::vector<std::string> f = launch_fields(l);
                const std::string grid = f.empty() ? "" : f[0];
                // la rejilla tiene que tener TANTAS dimensiones como el kernel recorre
                const int dims = grid_dims(src, grid, lc.pos);
                if (uses_y)
                    check(dims >= 2,
                          path + ": " + name + " recorre blockIdx.y pero su rejilla tiene " +
                              std::to_string(dims) + " dimension(es): " + l);
                if (uses_z)
                    check(dims >= 3,
                          path + ": " + name + " recorre blockIdx.z pero su rejilla tiene " +
                              std::to_string(dims) + " dimension(es): " + l);
            }
        }
    }

    std::printf("ik2_qwen4_launch_geom_test: %d kernels, %d launches con indice multidimensional\n", n_kernels,
                n_launches);
    if (g_failures) {
        std::fprintf(stderr, "\n%d comprobaciones fallaron\n", g_failures);
        return 1;
    }
    std::printf("ik2_qwen4_launch_geom_test: OK\n");
    return 0;
}
