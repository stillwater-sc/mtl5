// gather_rows(W, tokens, Y) for block-quantized W on CUDA (#1137): an
// embedding lookup through MTL5's kernel mtl5_block_gather
// (device_kernel_source.hpp, compiled by NVRTC): the shared cases in
// tests/unit/device/block_gather_cases.hpp. Each test skips itself without a
// CUDA device, unless MTL5_REQUIRE_CUDA is set.
#define MTL5_DISPATCH_TRACE 1
#include <cstdlib>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/cuda.hpp>

namespace block_gather_backend {
using rt = mtl::runtime::cuda;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_CUDA") != nullptr) FAIL("MTL5_REQUIRE_CUDA is set, but no CUDA device");
    SKIP("no CUDA device");
}
constexpr auto path = mtl::detail::dispatch_trace::path::block_gather_cuda;
} // namespace block_gather_backend

#define BLOCK_GATHER_TAG "[cuda]"
#include "../device/block_gather_cases.hpp"
