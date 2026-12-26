// The HIP add_rows (#1148), through MTL5's kernels mtl5_sadd_rows, mtl5_dadd_rows
// and mtl5_block_add_rows compiled by hipRTC (device_kernel_source.hpp): the shared
// cases in tests/unit/device/add_rows_cases.hpp, the dense ones in float and
// double. Each test skips itself without a HIP device, unless MTL5_REQUIRE_HIP is
// set. test_hip_row_reduce.cpp checks, with no device, that the kernels compile.
#define MTL5_DISPATCH_TRACE 1
#include <cstdlib>
#include <tuple>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/hip.hpp>

namespace add_rows_backend {
using rt = mtl::runtime::hip;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_HIP") != nullptr) FAIL("MTL5_REQUIRE_HIP is set, but no HIP device");
    SKIP("no HIP device");
}
constexpr auto path       = mtl::detail::dispatch_trace::path::add_rows_hip;
constexpr auto block_path = mtl::detail::dispatch_trace::path::block_add_rows_hip;
using value_types = std::tuple<float, double>;
} // namespace add_rows_backend

#define ADD_ROWS_TAG "[hip]"
#include "../device/add_rows_cases.hpp"
