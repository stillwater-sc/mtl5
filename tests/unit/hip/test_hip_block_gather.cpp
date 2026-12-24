// gather_rows(W, tokens, Y) for block-quantized W on HIP (#1137): an
// embedding lookup through MTL5's kernel mtl5_block_gather
// (device_kernel_source.hpp, compiled by hipRTC): the shared cases in
// tests/unit/device/block_gather_cases.hpp. Each test skips itself without a
// HIP device, unless MTL5_REQUIRE_HIP is set.
#define MTL5_DISPATCH_TRACE 1
#include <cstdlib>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/hip.hpp>

namespace block_gather_backend {
using rt = mtl::runtime::hip;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_HIP") != nullptr) FAIL("MTL5_REQUIRE_HIP is set, but no HIP device");
    SKIP("no HIP device");
}
constexpr auto path = mtl::detail::dispatch_trace::path::block_gather_hip;
} // namespace block_gather_backend

#define BLOCK_GATHER_TAG "[hip]"
#include "../device/block_gather_cases.hpp"
