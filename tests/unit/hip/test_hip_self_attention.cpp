// The HIP self_attention (#1148), through MTL5's kernel mtl5_self_attention
// compiled by hipRTC (device_kernel_source.hpp), the causal attention's body
// built for float K and V: the shared cases in
// tests/unit/device/self_attention_cases.hpp. Each test skips itself without a
// HIP device, unless MTL5_REQUIRE_HIP is set. test_hip_row_reduce.cpp checks,
// with no device, that the kernel compiles.
#define MTL5_DISPATCH_TRACE 1
#include <cstdlib>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/hip.hpp>

namespace self_attention_backend {
using rt = mtl::runtime::hip;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_HIP") != nullptr) FAIL("MTL5_REQUIRE_HIP is set, but no HIP device");
    SKIP("no HIP device");
}
constexpr auto path = mtl::detail::dispatch_trace::path::self_attention_hip;
} // namespace self_attention_backend

#define SELF_ATTENTION_TAG "[hip]"
#include "../device/self_attention_cases.hpp"
