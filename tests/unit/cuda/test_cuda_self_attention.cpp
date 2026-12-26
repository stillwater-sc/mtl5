// The CUDA self_attention (#1148), through MTL5's kernel mtl5_self_attention
// compiled by NVRTC (device_kernel_source.hpp), the causal attention's body
// built for float K and V: the shared cases in
// tests/unit/device/self_attention_cases.hpp. Each test skips itself without a
// CUDA device, unless MTL5_REQUIRE_CUDA is set. test_cuda_row_reduce.cpp
// checks, with no device, that the kernel compiles.
#define MTL5_DISPATCH_TRACE 1
#include <cstdlib>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/cuda.hpp>

namespace self_attention_backend {
using rt = mtl::runtime::cuda;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_CUDA") != nullptr) FAIL("MTL5_REQUIRE_CUDA is set, but no CUDA device");
    SKIP("no CUDA device");
}
constexpr auto path = mtl::detail::dispatch_trace::path::self_attention_cuda;
} // namespace self_attention_backend

#define SELF_ATTENTION_TAG "[cuda]"
#include "../device/self_attention_cases.hpp"
