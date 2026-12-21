// The HIP batched and strided gemm (#1119), through rocBLAS's
// rocblas_?gemm_strided_batched and rocblas_?gemm_batched: the shared cases in
// tests/unit/device/mult_batched_cases.hpp, in float and double. Each test skips itself
// without a HIP device, unless MTL5_REQUIRE_HIP is set.
#define MTL5_DISPATCH_TRACE 1
#include <cstdlib>
#include <tuple>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/hip.hpp>

namespace mult_batched_backend {
using rt = mtl::runtime::hip;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_HIP") != nullptr) FAIL("MTL5_REQUIRE_HIP is set, but no HIP device");
    SKIP("no HIP device");
}
constexpr auto strided_path = mtl::detail::dispatch_trace::path::gemm_strided_batched_hip;
constexpr auto batched_path = mtl::detail::dispatch_trace::path::gemm_batched_hip;
using value_types = std::tuple<float, double>;
} // namespace mult_batched_backend

#define MULT_BATCHED_TAG "[hip]"
#include "../device/mult_batched_cases.hpp"
