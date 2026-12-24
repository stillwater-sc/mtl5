// The Vulkan kv_append and causal_attention (#1137), through
// src/vulkan/skvappend.comp and sattention.comp: the shared cases in
// tests/unit/device/attention_cases.hpp. Each test skips itself without a
// Vulkan device, unless MTL5_REQUIRE_VULKAN is set.
#define MTL5_DISPATCH_TRACE 1
#include <cstdlib>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/vulkan.hpp>

namespace attention_backend {
using rt = mtl::runtime::vulkan;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_VULKAN") != nullptr)
        FAIL("MTL5_REQUIRE_VULKAN is set, but Vulkan is not available: " << rt::init_error());
    SKIP("no Vulkan device: " << rt::init_error());
}
constexpr auto kv_path        = mtl::detail::dispatch_trace::path::kv_append_vulkan;
constexpr auto attention_path = mtl::detail::dispatch_trace::path::attention_vulkan;
} // namespace attention_backend

#define ATTENTION_TAG "[vulkan]"
#include "../device/attention_cases.hpp"
