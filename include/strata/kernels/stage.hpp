// src/stage.hpp - the stage tracker: WHICH step of the model was running when the GPU complained.
//
// A CUDA error that surfaces at a `cudaDeviceSynchronize` can come from ANY earlier launch: the runtime
// only reports it when the queue is drained.  So "gr_read: an illegal memory access was encountered"
// says almost nothing - the fault is usually somewhere else.
//
// The fix is cheap: every step announces itself, and whoever reports an error prints the last one.  The
// tracker is a pointer store, so it costs nothing when everything works.
//
// This header is HOST-ONLY and header-only (no CUDA), so both the model code and the kernels can use it.
#pragma once

#include <cstdio>
#include <cstdlib>

namespace strata::kernels {

/// The name of the last stage that ran.  "(none)" until something announces itself.
inline const char*& last_stage() {
    static const char* s = "(ninguna)";
    return s;
}

/// Announce the step that is about to run (or that just ran).
///
/// With IK2_STAGE_TRACE=1 it ALSO PRINTS the stage, as it happens.  That is what a host-side crash
/// needs: a segfault never reaches `cudaGetLastError`, so the tracker (which only names the stage when
/// the GPU complains) says nothing.  The last line printed before the crash IS the culprit.
inline void set_last_stage(const char* stage) {
    last_stage() = stage;
    static const bool trace = std::getenv("IK2_STAGE_TRACE") != nullptr;
    if (trace) std::fprintf(stderr, "ik2: etapa: %s\n", stage);
}

/// The same, with the layer's number in front: "L3 gr_read (atencion, lote)".
///
/// The trace of a batch has many layers and they all announce the same stages, so the layer's number is
/// what tells them apart.
inline void set_last_stage(int layer, const char* stage) {
    static char buf[160];
    std::snprintf(buf, sizeof(buf), "L%d %s", layer, stage);
    set_last_stage(buf);
}

}  // namespace strata::kernels
