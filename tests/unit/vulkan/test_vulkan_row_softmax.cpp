// The Vulkan row softmax (#1120), through src/vulkan/srowsoftmax.comp: the
// shared cases in tests/unit/device/row_softmax_cases.hpp. Each test skips
// itself without a Vulkan device, unless MTL5_REQUIRE_VULKAN is set.
#define MTL5_DISPATCH_TRACE 1
#include <cstdlib>
#include <tuple>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/vulkan.hpp>

namespace row_softmax_backend {
using rt = mtl::runtime::vulkan;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_VULKAN") != nullptr)
        FAIL("MTL5_REQUIRE_VULKAN is set, but Vulkan is not available: " << rt::init_error());
    SKIP("no Vulkan device: " << rt::init_error());
}
constexpr auto path = mtl::detail::dispatch_trace::path::row_softmax_vulkan;
using value_types = std::tuple<float>;   // the shaders are float only
} // namespace row_softmax_backend

#define ROW_SOFTMAX_TAG "[vulkan]"
#include "../device/row_softmax_cases.hpp"
