// The Vulkan layer and RMS norms (#1121), through src/vulkan/srownorm.comp: the
// shared cases in tests/unit/device/row_norm_cases.hpp. Each test skips
// itself without a Vulkan device, unless MTL5_REQUIRE_VULKAN is set.
#define MTL5_DISPATCH_TRACE 1
#include <cstdlib>
#include <tuple>
#include <type_traits>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/vulkan.hpp>

namespace row_norm_backend {
using rt = mtl::runtime::vulkan;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_VULKAN") != nullptr)
        FAIL("MTL5_REQUIRE_VULKAN is set, but Vulkan is not available: " << rt::init_error());
    SKIP("no Vulkan device: " << rt::init_error());
}
constexpr auto path = mtl::detail::dispatch_trace::path::row_norm_vulkan;
using value_types = std::tuple<float>;   // the shaders are float only
} // namespace row_norm_backend

#define ROW_NORM_TAG "[vulkan]"
#include "../device/row_norm_cases.hpp"

// A result's temporary is in the backend's own device memory, which
// allocates, whatever the result's space (#1121).
namespace {
using shared_row_major =
    mtl::mat::dense2D<float, mtl::mat::parameters<mtl::tag::row_major, mtl::detail::c_index,
                                                  mtl::mat::non_fixed::dimensions, mtl::tag::on_heap, std::size_t,
                                                  mtl::memory_space::shared<mtl::runtime::vulkan>>>;
using temp = mtl::interface::vulkan::detail::temporary_of_t<shared_row_major>;
static_assert(std::is_same_v<
              temp, mtl::mat::dense2D<float, mtl::mat::parameters<mtl::tag::row_major, mtl::detail::c_index,
                                                                  mtl::mat::non_fixed::dimensions, mtl::tag::on_heap,
                                                                  std::size_t, mtl::memory_space::device<mtl::runtime::vulkan>>>>);
static_assert(mtl::AllocatingMemorySpace<mtl::memory_space::device<mtl::runtime::vulkan>, float>);
} // namespace
