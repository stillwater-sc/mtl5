// The CUDA add_rows (#1148), through MTL5's kernels mtl5_sadd_rows, mtl5_dadd_rows
// and mtl5_block_add_rows compiled by NVRTC (device_kernel_source.hpp): the shared
// cases in tests/unit/device/add_rows_cases.hpp, the dense ones in float and
// double. Each test skips itself without a CUDA device, unless MTL5_REQUIRE_CUDA
// is set. test_cuda_row_reduce.cpp checks, with no device, that the kernels compile.
#define MTL5_DISPATCH_TRACE 1
#include <cstdlib>
#include <tuple>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/cuda.hpp>

namespace add_rows_backend {
using rt = mtl::runtime::cuda;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_CUDA") != nullptr) FAIL("MTL5_REQUIRE_CUDA is set, but no CUDA device");
    SKIP("no CUDA device");
}
constexpr auto path       = mtl::detail::dispatch_trace::path::add_rows_cuda;
constexpr auto block_path = mtl::detail::dispatch_trace::path::block_add_rows_cuda;
using value_types = std::tuple<float, double>;
} // namespace add_rows_backend

#define ADD_ROWS_TAG "[cuda]"
#include "../device/add_rows_cases.hpp"
