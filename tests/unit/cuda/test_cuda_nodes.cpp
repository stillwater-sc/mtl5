// The inference nodes of issue 1226 on CUDA: the shared cases in
// tests/unit/device/node_cases.hpp. Each test skips itself without a
// CUDA device, unless MTL5_REQUIRE_CUDA is set.
#include <cstdlib>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/cuda.hpp>

namespace node_backend {
using rt    = mtl::runtime::cuda;
using space = mtl::memory_space::device<rt>;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_CUDA") != nullptr) FAIL("MTL5_REQUIRE_CUDA is set, but no CUDA device");
    SKIP("no CUDA device");
}
} // namespace node_backend

#define NODE_TAG "[cuda]"
#include "../device/node_cases.hpp"
