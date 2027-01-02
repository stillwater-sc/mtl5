// The inference nodes of issue 1226 on Vulkan: the shared cases in
// tests/unit/device/node_cases.hpp. Each test skips itself without a
// Vulkan device, unless MTL5_REQUIRE_VULKAN is set.
#include <cstdlib>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/vulkan.hpp>

namespace node_backend {
using rt    = mtl::runtime::vulkan;
using space = mtl::memory_space::device<rt>;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_VULKAN") != nullptr) FAIL("MTL5_REQUIRE_VULKAN is set, but Vulkan is not available: " << rt::init_error());
    SKIP("no Vulkan device: " << rt::init_error());
}
} // namespace node_backend

#define NODE_TAG "[vulkan]"
#include "../device/node_cases.hpp"
