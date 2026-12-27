// The loader copies a tensor's raw bytes from the GGUF's MMAP - HOST memory - to the device.
// Every such copy must say so: a DeviceToDevice copy from a host pointer reads memory the driver
// does not own, fails, and the caller reports a generic "its weights could not be read" that names
// neither the tensor nor the cause.  The PLE's conv1d (the only tensor read as kMatHalf) hit exactly
// that: the copy was DeviceToDevice and the load died with "the PLE block: its weights could not
// be read" while --check (which validates shape and type, not the copy) said the file was fine.
//
// This test reads the loader's SOURCE and checks the property.  It cannot run the copy itself: that
// needs a device.  What it can do is keep the mistake from coming back.

#include <cstdio>
#include <string>
#include <vector>

namespace {

/// The file that holds the loader.  A path, because the loader's copy is a .cu and the test does not
/// link it.
const char* kLoaderSource = "src/ik2/ik2_qwen4_model.cu";

std::vector<std::string> read_lines(const std::string& path, bool& ok) {
    std::vector<std::string> out;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        ok = false;
        return out;
    }
    ok = true;
    std::string cur;
    int c;
    while ((c = std::fgetc(f)) != EOF) {
        if (c == '\n') {
            out.push_back(cur);
            cur.clear();
        } else {
            cur.push_back((char) c);
        }
    }
    if (!cur.empty()) out.push_back(cur);
    std::fclose(f);
    return out;
}

}  // namespace

int main() {
    bool ok = false;
    std::vector<std::string> lines = read_lines(kLoaderSource, ok);
    if (!ok) {
        std::fprintf(stderr, "cannot read %s (run from the repository root)\n", kLoaderSource);
        return 1;
    }

    // Every cudaMemcpy whose SOURCE is `t.data` reads the GGUF's MMAP: host memory.
    int checked = 0;
    for (size_t i = 0; i < lines.size(); ++i) {
        const std::string& L = lines[i];
        const size_t at = L.find("cudaMemcpy(");
        if (at == std::string::npos) continue;
        // the SOURCE is the SECOND argument: cudaMemcpy(dst, src, n, kind).  It ends at the comma
        // before the size, so take the text between the first and the second comma.
        size_t c1 = L.find(',', at);
        if (c1 == std::string::npos) continue;
        size_t c2 = L.find(',', c1 + 1);
        if (c2 == std::string::npos) continue;
        const std::string source = L.substr(c1 + 1, c2 - c1 - 1);
        if (source.find("t.data") == std::string::npos) continue;
        ++checked;
        if (L.find("cudaMemcpyHostToDevice") == std::string::npos) {
            std::fprintf(stderr, "FAIL %s:%zu: a copy from `t.data` (the GGUF's mmap, HOST memory) is not "
                                 "HostToDevice:\n  %s\n",
                         kLoaderSource, i + 1, L.c_str());
            return 1;
        }
    }

    if (checked == 0) {
        std::fprintf(stderr, "FAIL: no copy from `t.data` was found; the loader's shape changed and this "
                             "test no longer checks anything\n");
        return 1;
    }
    if (checked < 3) {
        std::fprintf(stderr, "FAIL: only %d copies from `t.data`; expected at least 3 (the BF16, the half "
                             "and the F32 branches)\n",
                     checked);
        return 1;
    }

    std::printf("ok           ik2_qwen4_host_copy_test (%d copies from host memory)\n", checked);
    return 0;
}
