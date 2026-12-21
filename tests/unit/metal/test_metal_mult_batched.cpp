// The Metal batched and strided gemm (#1119), through MPS, every product in one
// command buffer: the shared cases in
// tests/unit/device/mult_batched_cases.hpp, in float. Each test skips itself
// without a Metal device, unless MTL5_REQUIRE_METAL is set.
#define MTL5_DISPATCH_TRACE 1
#include <cstdlib>
#include <tuple>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/metal.hpp>

namespace mult_batched_backend {
using rt = mtl::runtime::metal;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_METAL") != nullptr) FAIL("MTL5_REQUIRE_METAL is set, but no Metal device with MPS support");
    SKIP("no Metal device with MPS support");
}
constexpr auto strided_path = mtl::detail::dispatch_trace::path::gemm_strided_batched_metal;
constexpr auto batched_path = mtl::detail::dispatch_trace::path::gemm_batched_metal;
using value_types = std::tuple<float>;   // MPS here is float only
} // namespace mult_batched_backend

#define MULT_BATCHED_TAG "[metal]"
#include "../device/mult_batched_cases.hpp"
