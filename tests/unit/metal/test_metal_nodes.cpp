// The inference nodes of issue 1226 on Metal: the shared cases in
// tests/unit/device/node_cases.hpp. Each test skips itself without a
// Metal device, unless MTL5_REQUIRE_METAL is set.
#include <cstdlib>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/metal.hpp>

namespace node_backend {
using rt    = mtl::runtime::metal;
using space = mtl::memory_space::device<rt>;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_METAL") != nullptr) FAIL("MTL5_REQUIRE_METAL is set, but no Metal device with MPS support");
    SKIP("no Metal device with MPS support");
}
} // namespace node_backend

#define NODE_TAG "[metal]"
#include "../device/node_cases.hpp"
