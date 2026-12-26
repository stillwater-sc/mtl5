// The Metal self_attention (#1148), through MTL5's MSL kernel sself_attention
// (src/mtl5_metal.mm), the causal attention's body built for float K and V:
// the shared cases in tests/unit/device/self_attention_cases.hpp. Each test
// skips itself without a Metal device, unless MTL5_REQUIRE_METAL is set.
#define MTL5_DISPATCH_TRACE 1
#include <cstdlib>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/metal.hpp>

namespace self_attention_backend {
using rt = mtl::runtime::metal;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_METAL") != nullptr) FAIL("MTL5_REQUIRE_METAL is set, but no Metal device with MPS support");
    SKIP("no Metal device with MPS support");
}
constexpr auto path = mtl::detail::dispatch_trace::path::self_attention_metal;
} // namespace self_attention_backend

#define SELF_ATTENTION_TAG "[metal]"
#include "../device/self_attention_cases.hpp"
