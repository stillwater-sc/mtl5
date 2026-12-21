// y = W x for block-quantized W on CUDA (#1124), through MTL5's kernel
// (device_kernel_source.hpp, compiled by NVRTC), which decodes each weight
// inside the kernel: the shared cases in tests/unit/device/block_gemv_cases.hpp.
// Each test skips itself without a CUDA device, unless MTL5_REQUIRE_CUDA is set.
#define MTL5_DISPATCH_TRACE 1
#include <cstdlib>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/cuda.hpp>

namespace block_gemv_backend {
using rt = mtl::runtime::cuda;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_CUDA") != nullptr) FAIL("MTL5_REQUIRE_CUDA is set, but no CUDA device");
    SKIP("no CUDA device");
}
constexpr auto path = mtl::detail::dispatch_trace::path::block_gemv_cuda;
} // namespace block_gemv_backend

#define BLOCK_GEMV_TAG "[cuda]"
#include "../device/block_gemv_cases.hpp"
