// The Metal pixel_shuffle (#1148), through MTL5's MSL kernel spixelshuffle
// (src/mtl5_metal.mm): the shared cases in
// tests/unit/device/pixel_shuffle_cases.hpp. Each test skips itself without a
// Metal device, unless MTL5_REQUIRE_METAL is set.
#define MTL5_DISPATCH_TRACE 1
#include <cstdlib>
#include <tuple>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/metal.hpp>

namespace pixel_shuffle_backend {
using rt = mtl::runtime::metal;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_METAL") != nullptr) FAIL("MTL5_REQUIRE_METAL is set, but no Metal device with MPS support");
    SKIP("no Metal device with MPS support");
}
constexpr auto path = mtl::detail::dispatch_trace::path::pixel_shuffle_metal;
using value_types = std::tuple<float>;   // the kernel is float only
} // namespace pixel_shuffle_backend

#define PIXEL_SHUFFLE_TAG "[metal]"
#include "../device/pixel_shuffle_cases.hpp"
