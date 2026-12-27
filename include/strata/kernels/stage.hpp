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

namespace strata::kernels {

/// The name of the last stage that ran.  "(none)" until something announces itself.
inline const char*& last_stage() {
    static const char* s = "(ninguna)";
    return s;
}

/// Announce the step that is about to run (or that just ran).
inline void set_last_stage(const char* stage) { last_stage() = stage; }

}  // namespace strata::kernels
