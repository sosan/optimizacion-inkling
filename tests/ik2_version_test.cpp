// tests/ik2_version_test.cpp - the engine's identity line.
//
// A run on a GPU box has to say which build it is: the revision comes from CMake (the checkout the
// binary was built from) and the port version is bumped when the qwen4 half gains or loses a
// feature. The test pins the shape of the line and that both parts are present.
#include <cstdio>
#include <string>

#include "ik2_version.hpp"

int main() {
    const std::string line = ik2::version_line();

    if (line.find("inkling-custom-engine") == std::string::npos) {
        std::printf("FAIL: the line does not name the engine: %s\n", line.c_str());
        return 1;
    }
    if (line.find(ik2::build_revision()) == std::string::npos) {
        std::printf("FAIL: the line does not carry the revision '%s': %s\n", ik2::build_revision(), line.c_str());
        return 1;
    }
    if (line.find(std::string("qwen4 port v") + ik2::qwen4_port_version()) == std::string::npos) {
        std::printf("FAIL: the line does not carry the port version '%s': %s\n", ik2::qwen4_port_version(),
                    line.c_str());
        return 1;
    }
    // the revision is never empty: CMake injects it, and the fallback says so out loud
    if (std::string(ik2::build_revision()).empty()) {
        std::printf("FAIL: the revision is empty\n");
        return 1;
    }

    std::printf("ok: %s\n", line.c_str());
    return 0;
}
