// The HIP kv_append and causal_attention (#1137), through MTL5's kernels
// mtl5_kv_append and mtl5_attention compiled by hipRTC
// (device_kernel_source.hpp): the shared cases in
// tests/unit/device/attention_cases.hpp. Each test skips itself without a
// HIP device, unless MTL5_REQUIRE_HIP is set.
#define MTL5_DISPATCH_TRACE 1
#include <cstdlib>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/hip.hpp>

namespace attention_backend {
using rt = mtl::runtime::hip;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_HIP") != nullptr) FAIL("MTL5_REQUIRE_HIP is set, but no HIP device");
    SKIP("no HIP device");
}
constexpr auto kv_path        = mtl::detail::dispatch_trace::path::kv_append_hip;
constexpr auto attention_path = mtl::detail::dispatch_trace::path::attention_hip;
} // namespace attention_backend

#define ATTENTION_TAG "[hip]"
#include "../device/attention_cases.hpp"
