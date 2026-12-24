// The Metal kv_append and causal_attention (#1137), through MTL5's MSL
// kernels skvappend and sattention (src/mtl5_metal.mm): the shared cases in
// tests/unit/device/attention_cases.hpp. Each test skips itself without a
// Metal device, unless MTL5_REQUIRE_METAL is set.
#define MTL5_DISPATCH_TRACE 1
#include <cstdlib>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/metal.hpp>

namespace attention_backend {
using rt = mtl::runtime::metal;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_METAL") != nullptr) FAIL("MTL5_REQUIRE_METAL is set, but no Metal device with MPS support");
    SKIP("no Metal device with MPS support");
}
constexpr auto kv_path        = mtl::detail::dispatch_trace::path::kv_append_metal;
constexpr auto attention_path = mtl::detail::dispatch_trace::path::attention_metal;
} // namespace attention_backend

#define ATTENTION_TAG "[metal]"
#include "../device/attention_cases.hpp"
