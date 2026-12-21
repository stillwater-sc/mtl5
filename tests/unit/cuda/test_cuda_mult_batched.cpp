// The CUDA batched and strided gemm (#1119), through cuBLAS's cublas?gemmStridedBatched
// and cublas?gemmBatched: the shared cases in
// tests/unit/device/mult_batched_cases.hpp, in float and double. Each test skips itself
// without a CUDA device, unless MTL5_REQUIRE_CUDA is set.
#define MTL5_DISPATCH_TRACE 1
#include <cstdlib>
#include <tuple>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/cuda.hpp>

namespace mult_batched_backend {
using rt = mtl::runtime::cuda;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_CUDA") != nullptr) FAIL("MTL5_REQUIRE_CUDA is set, but no CUDA device");
    SKIP("no CUDA device");
}
constexpr auto strided_path = mtl::detail::dispatch_trace::path::gemm_strided_batched_cuda;
constexpr auto batched_path = mtl::detail::dispatch_trace::path::gemm_batched_cuda;
using value_types = std::tuple<float, double>;
} // namespace mult_batched_backend

#define MULT_BATCHED_TAG "[cuda]"
#include "../device/mult_batched_cases.hpp"
