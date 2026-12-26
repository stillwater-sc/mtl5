// The Metal add_rows (#1148), through MTL5's MSL kernels saddrows and
// sblockaddrows (src/mtl5_metal.mm): the shared cases in
// tests/unit/device/add_rows_cases.hpp. Each test skips itself without a Metal
// device, unless MTL5_REQUIRE_METAL is set.
#define MTL5_DISPATCH_TRACE 1
#include <cstdlib>
#include <tuple>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/metal.hpp>

namespace add_rows_backend {
using rt = mtl::runtime::metal;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_METAL") != nullptr) FAIL("MTL5_REQUIRE_METAL is set, but no Metal device with MPS support");
    SKIP("no Metal device with MPS support");
}
constexpr auto path       = mtl::detail::dispatch_trace::path::add_rows_metal;
constexpr auto block_path = mtl::detail::dispatch_trace::path::block_add_rows_metal;
using value_types = std::tuple<float>;   // the kernel is float only
} // namespace add_rows_backend

#define ADD_ROWS_TAG "[metal]"
#include "../device/add_rows_cases.hpp"
