// tests/ik2_qwen4_stage_test.cpp - the stage tracker: the last step that ran.
//
// A CUDA error that surfaces at a sync can come from ANY earlier launch, so the engine keeps the name of
// the last stage and prints it with the error.  This test fixes that contract: the tracker remembers the
// last name, and starts with "(ninguna)".
#include <cstdio>
#include <cstring>
#include <string>

#include "strata/kernels/stage.hpp"

static int failures = 0;

#define CHECK(cond)                                                                                    \
    do {                                                                                               \
        if (!(cond)) {                                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                      \
            ++failures;                                                                                \
        }                                                                                              \
    } while (0)

int main() {
    using strata::kernels::last_stage;
    using strata::kernels::set_last_stage;

    // before anything announces itself, the tracker says so
    CHECK(std::strcmp(last_stage(), "(ninguna)") == 0);

    // a stage registers itself, and the tracker remembers the LAST one
    set_last_stage("gr_read (atencion)");
    CHECK(std::string(last_stage()) == "gr_read (atencion)");
    set_last_stage("gr_write (ffn)");
    CHECK(std::string(last_stage()) == "gr_write (ffn)");

    // the tracker is ONE storage: two reads give the same pointer, so the model that announces and the
    // kernel that reports see the same name
    const char* p = last_stage();
    CHECK(p == last_stage());
    set_last_stage("otra");
    CHECK(std::string(last_stage()) == "otra");
    CHECK(last_stage() != p);   // the slot now holds the new name

    if (failures == 0) std::printf("all OK\n");
    return failures == 0 ? 0 : 1;
}
