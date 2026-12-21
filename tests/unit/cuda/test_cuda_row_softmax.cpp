// The CUDA row softmax (#1120), through MTL5's kernel compiled by NVRTC
// (cuda_rtc.hpp): the shared cases in tests/unit/device/row_softmax_cases.hpp,
// in float and double. Each test skips itself without a CUDA device, unless
// MTL5_REQUIRE_CUDA is set. test_cuda_row_reduce.cpp checks, with no device,
// that the kernels compile.
#define MTL5_DISPATCH_TRACE 1
#include <cstdlib>
#include <tuple>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/cuda.hpp>

namespace row_softmax_backend {
using rt = mtl::runtime::cuda;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_CUDA") != nullptr) FAIL("MTL5_REQUIRE_CUDA is set, but no CUDA device");
    SKIP("no CUDA device");
}
constexpr auto path = mtl::detail::dispatch_trace::path::row_softmax_cuda;
using value_types = std::tuple<float, double>;
} // namespace row_softmax_backend

#define ROW_SOFTMAX_TAG "[cuda]"
#include "../device/row_softmax_cases.hpp"
