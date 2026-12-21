// The Metal row reductions (#1123), through MTL5's MSL kernel srowreduce
// (src/mtl5_metal.mm): the shared cases in tests/unit/device/row_reduce_cases.hpp.
// Each test skips itself without a Metal device, unless MTL5_REQUIRE_METAL is set.
#define MTL5_DISPATCH_TRACE 1
#include <cstdlib>
#include <tuple>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/metal.hpp>

namespace row_reduce_backend {
using rt = mtl::runtime::metal;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_METAL") != nullptr) FAIL("MTL5_REQUIRE_METAL is set, but no Metal device with MPS support");
    SKIP("no Metal device with MPS support");
}
constexpr auto path = mtl::detail::dispatch_trace::path::row_reduce_metal;
using value_types = std::tuple<float>;   // the kernel is float only
} // namespace row_reduce_backend

#define ROW_REDUCE_TAG "[metal]"
#include "../device/row_reduce_cases.hpp"
