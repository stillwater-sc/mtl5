// gather_rows(W, tokens, Y) for block-quantized W on Metal (#1137): an
// embedding lookup through MTL5's MSL kernel sblockgather (src/mtl5_metal.mm):
// the shared cases in tests/unit/device/block_gather_cases.hpp. Each test
// skips itself without a Metal device, unless MTL5_REQUIRE_METAL is set.
#define MTL5_DISPATCH_TRACE 1
#include <cstdlib>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/metal.hpp>

namespace block_gather_backend {
using rt = mtl::runtime::metal;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_METAL") != nullptr) FAIL("MTL5_REQUIRE_METAL is set, but no Metal device with MPS support");
    SKIP("no Metal device with MPS support");
}
constexpr auto path = mtl::detail::dispatch_trace::path::block_gather_metal;
} // namespace block_gather_backend

#define BLOCK_GATHER_TAG "[metal]"
#include "../device/block_gather_cases.hpp"
