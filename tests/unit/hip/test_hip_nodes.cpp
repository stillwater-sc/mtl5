// The inference nodes of issue 1226 on HIP: the shared cases in
// tests/unit/device/node_cases.hpp. Each test skips itself without a
// HIP device, unless MTL5_REQUIRE_HIP is set.
#include <cstdlib>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/hip.hpp>

namespace node_backend {
using rt    = mtl::runtime::hip;
using space = mtl::memory_space::device<rt>;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_HIP") != nullptr) FAIL("MTL5_REQUIRE_HIP is set, but no HIP device");
    SKIP("no HIP device");
}
} // namespace node_backend

#define NODE_TAG "[hip]"
#include "../device/node_cases.hpp"
