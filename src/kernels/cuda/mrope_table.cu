// Host-side storage for the mrope position table (one per CUDA device).
// The kernels in rope.cu/qsa.cu call mrope_table() to fetch the current device's table.
#include "strata/kernels/mrope.hpp"

#include <atomic>
#include <cuda_runtime.h>

namespace strata::kernels {
namespace {
constexpr int kMropeDevices = 64;
std::atomic<const int32_t*> mrope_tab[kMropeDevices] = {};
int mrope_dev() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kMropeDevices) d = 0;
    return d;
}
}  // namespace

void mrope_table_set(const int32_t* device_table) {
    mrope_tab[mrope_dev()].store(device_table, std::memory_order_relaxed);
}
const int32_t* mrope_table() {
    return mrope_tab[mrope_dev()].load(std::memory_order_relaxed);
}
}  // namespace strata::kernels
