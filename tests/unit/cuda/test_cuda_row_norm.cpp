// The CUDA layer and RMS norms (#1121), through MTL5's kernel compiled by NVRTC
// (cuda_rtc.hpp): the shared cases in tests/unit/device/row_norm_cases.hpp,
// in float and double. Each test skips itself without a CUDA device, unless
// MTL5_REQUIRE_CUDA is set. test_cuda_row_reduce.cpp checks, with no device,
// that the kernels compile.
#define MTL5_DISPATCH_TRACE 1
#include <cstdlib>
#include <tuple>
#include <type_traits>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/cuda.hpp>

namespace row_norm_backend {
using rt = mtl::runtime::cuda;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_CUDA") != nullptr) FAIL("MTL5_REQUIRE_CUDA is set, but no CUDA device");
    SKIP("no CUDA device");
}
constexpr auto path = mtl::detail::dispatch_trace::path::row_norm_cuda;
using value_types = std::tuple<float, double>;
} // namespace row_norm_backend

#define ROW_NORM_TAG "[cuda]"
#include "../device/row_norm_cases.hpp"

// A result's temporary is in the backend's own device memory, which
// allocates, whatever the result's space (#1121).
namespace {
using shared_row_major =
    mtl::mat::dense2D<float, mtl::mat::parameters<mtl::tag::row_major, mtl::detail::c_index,
                                                  mtl::mat::non_fixed::dimensions, mtl::tag::on_heap, std::size_t,
                                                  mtl::memory_space::shared<mtl::runtime::cuda>>>;
using temp = mtl::interface::cuda::detail::temporary_of_t<shared_row_major>;
static_assert(std::is_same_v<
              temp, mtl::mat::dense2D<float, mtl::mat::parameters<mtl::tag::row_major, mtl::detail::c_index,
                                                                  mtl::mat::non_fixed::dimensions, mtl::tag::on_heap,
                                                                  std::size_t, mtl::memory_space::device<mtl::runtime::cuda>>>>);
static_assert(mtl::AllocatingMemorySpace<mtl::memory_space::device<mtl::runtime::cuda>, float>);
} // namespace
