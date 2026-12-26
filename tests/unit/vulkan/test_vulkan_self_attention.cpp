// The Vulkan self_attention (#1148), through src/vulkan/sattention.comp
// built with SELF: the shared cases in
// tests/unit/device/self_attention_cases.hpp. Each test skips itself without
// a Vulkan device, unless MTL5_REQUIRE_VULKAN is set.
#define MTL5_DISPATCH_TRACE 1
#include <cstdlib>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/vulkan.hpp>

namespace self_attention_backend {
using rt = mtl::runtime::vulkan;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_VULKAN") != nullptr)
        FAIL("MTL5_REQUIRE_VULKAN is set, but Vulkan is not available: " << rt::init_error());
    SKIP("no Vulkan device: " << rt::init_error());
}
constexpr auto path = mtl::detail::dispatch_trace::path::self_attention_vulkan;
} // namespace self_attention_backend

#define SELF_ATTENTION_TAG "[vulkan]"
#include "../device/self_attention_cases.hpp"
