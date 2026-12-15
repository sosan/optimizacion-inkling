// src/ik2/ik2_df2_pdl.cu - the DFlash2 drafter's programmatic dependent launch.
//
// The engine implements the PDL in engine/src/kernels/cuda/verify_kernels.cu, on top of its
// `gpu_stamp_kernel` and the GB10 defaults table.  The drafter does not need it: the PDL only changes HOW
// a kernel is launched (a programmatic dependency instead of the stream's), never the arithmetic.  With
// the scope off, the drafter's launches are the ordinary ones and the result is the same - only the
// launch overlap on sm_90+ is lost.
#include "strata/kernels/pdl.hpp"

namespace strata::kernels {

bool& pdl_scope() {
    static thread_local bool on = false;
    return on;
}

bool pdl_supported() { return false; }

bool pdl_launch_ok(const void* kernel, cudaStream_t stream) {
    (void) kernel;
    (void) stream;
    return false;
}

}  // namespace strata::kernels
