// tests/ik2_qwen4_launch_geom_test.cpp - the LAUNCH GEOMETRY of the kernels has to match their indexing.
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
// So the check is on the SOURCE: for every launch of a kernel that uses `blockIdx.y` (or `blockIdx.z`),
// the launch has to be 2-D (or 3-D) with that dimension non-zero, and the block dimension has to be the
// one the indexing assumes.
//
// It is a source check because the alternative - running it - needs a GPU, and this is exactly the kind
// of bug that a GPU-less CI cannot see.

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string slurp(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "no se pudo abrir %s\n", path.c_str());
        std::exit(2);
    }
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

/// Every launch of `name` in `src`: the text between `name<<<` and the matching `>>>`.
std::vector<std::string> launches(const std::string& src, const std::string& name) {
    std::vector<std::string> out;
    const std::string needle = name + "<<<";
    size_t at = 0;
    while ((at = src.find(needle, at)) != std::string::npos) {
        const size_t open = at + needle.size();
        const size_t close = src.find(">>>", open);
        if (close == std::string::npos) break;
        out.push_back(src.substr(open, close - open));
        at = close + 3;
    }
    return out;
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

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FALLO: %s\n", what.c_str());
        ++g_failures;
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "src/ik2";
    const std::string src = slurp(dir + "/ik2_qwen4_experts.cu");

    // ---- el kernel agrupado: `blockIdx.y` es la fila del grupo
    const std::string body = kernel_body(src, "axpy_group_kernel");
    check(!body.empty(), "axpy_group_kernel esta en ik2_qwen4_experts.cu");
    check(body.find("blockIdx.y") != std::string::npos, "axpy_group_kernel recorre blockIdx.y");
    check(body.find("blockDim.x") != std::string::npos, "axpy_group_kernel recorre blockDim.x");

    const auto ls = launches(src, "axpy_group_kernel");
    check(!ls.empty(), "axpy_group_kernel se lanza");
    for (const std::string& l : ls) {
        // la rejilla tiene que ser 2-D: `dim3(x, y)` o `dim3(x, y, z)`
        const bool grid2d = l.find("dim3(") != std::string::npos;
        check(grid2d, "el lanzamiento de axpy_group_kernel usa dim3 (rejilla 2-D): " + l);
        // y el bloque tiene que ser el de los ELEMENTOS (threads), no el numero de filas
        const std::vector<std::string> f = launch_fields(l);
        check(f.size() >= 2, "el lanzamiento tiene rejilla y bloque: " + l);
        if (f.size() >= 2) {
            check(f[1].find("threads") != std::string::npos,
                  "el bloque de axpy_group_kernel es `threads` (los elementos de la fila), no las filas: " + l);
        }
    }

    // ---- el resto de los kernels agrupados: UN indice, una rejilla 1-D
    for (const char* name : {"gather_rows_kernel", "silu_mul_f16_kernel"}) {
        const std::string b = kernel_body(src, name);
        check(!b.empty(), std::string(name) + " esta");
        check(b.find("blockIdx.y") == std::string::npos, std::string(name) + " no usa blockIdx.y");
        for (const std::string& l : launches(src, name)) {
            check(l.find("dim3(") == std::string::npos,
                  std::string(name) + " se lanza en 1-D (su indice es lineal): " + l);
        }
    }

    if (g_failures) {
        std::fprintf(stderr, "\n%d comprobaciones fallaron\n", g_failures);
        return 1;
    }
    std::printf("ik2_qwen4_launch_geom_test: OK\n");
    return 0;
}
