// gather_rows(W, tokens, Y) for block-quantized W on Vulkan (#1137): an
// embedding lookup through sblockgather.comp: the shared cases in
// tests/unit/device/block_gather_cases.hpp. Each test skips itself without a
// Vulkan device, unless MTL5_REQUIRE_VULKAN is set.
#define MTL5_DISPATCH_TRACE 1
#include <cstdlib>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/vulkan.hpp>

namespace block_gather_backend {
using rt = mtl::runtime::vulkan;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_VULKAN") != nullptr)
        FAIL("MTL5_REQUIRE_VULKAN is set, but Vulkan is not available: " << rt::init_error());
    SKIP("no Vulkan device: " << rt::init_error());
}
constexpr auto path = mtl::detail::dispatch_trace::path::block_gather_vulkan;
} // namespace block_gather_backend

#define BLOCK_GATHER_TAG "[vulkan]"
#include "../device/block_gather_cases.hpp"
