// The CUDA kv_append and causal_attention (#1137), through MTL5's kernels
// mtl5_kv_append and mtl5_attention compiled by NVRTC
// (device_kernel_source.hpp): the shared cases in
// tests/unit/device/attention_cases.hpp. Each test skips itself without a
// CUDA device, unless MTL5_REQUIRE_CUDA is set.
#define MTL5_DISPATCH_TRACE 1
#include <cstdlib>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/cuda.hpp>

namespace attention_backend {
using rt = mtl::runtime::cuda;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_CUDA") != nullptr) FAIL("MTL5_REQUIRE_CUDA is set, but no CUDA device");
    SKIP("no CUDA device");
}
constexpr auto kv_path        = mtl::detail::dispatch_trace::path::kv_append_cuda;
constexpr auto attention_path = mtl::detail::dispatch_trace::path::attention_cuda;
} // namespace attention_backend

#define ATTENTION_TAG "[cuda]"
#include "../device/attention_cases.hpp"
