// Y = W X for block-quantized W on Vulkan (#1124), through sblockgemm.comp,
// which decodes tiles of W in shared memory: the shared cases in
// tests/unit/device/block_gemm_cases.hpp, and the split of a long product
// into submissions. Each test skips itself without a Vulkan device, unless
// MTL5_REQUIRE_VULKAN is set.
#define MTL5_DISPATCH_TRACE 1
#include <cstdlib>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/vulkan.hpp>

namespace block_gemm_backend {
using rt = mtl::runtime::vulkan;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_VULKAN") != nullptr)
        FAIL("MTL5_REQUIRE_VULKAN is set, but Vulkan is not available: " << rt::init_error());
    SKIP("no Vulkan device: " << rt::init_error());
}
constexpr auto path = mtl::detail::dispatch_trace::path::block_gemm_vulkan;
} // namespace block_gemm_backend

#define BLOCK_GEMM_TAG "[vulkan]"
#include "../device/block_gemm_cases.hpp"

TEST_CASE("block gemm on Vulkan: a product split into submissions gives the one-submission result",
          "[block_gemm][1124][vulkan]") {
    using namespace block_gemm_cases;
    block_gemm_backend::require_device();
    using S = mtl::ggml::q4_k;
    // A budget of 1 FLOP gives the smallest submissions: one row of tiles
    // and one step of 32 of the inner index each, which continue the sums
    // in Y, so the 70 x 768 times 768 x 40 product takes 3 x 24 of them.
    const std::size_t m = 70, k = 768, n = 40;
    const auto bytes = random_blocks<S>(m * 3, 21);
    const mat::block_matrix_view<S> V(m, k, bytes);
    const mat::block_matrix<S, dev> W(V);
    const auto hx = random_floats(k, n, 22);
    const auto X = on<dev>(hx);
    fmat<dev> one(m, n), split(m, n);
    mtl::mult(W, X, one);
    const std::size_t before = mtl5_vulkan_submissions();
    const double old = mtl5_vulkan_set_dispatch_budget(1.0);
    mtl::mult(W, X, split);
    mtl5_vulkan_set_dispatch_budget(old);
    CHECK(mtl5_vulkan_submissions() - before == 3 * 24);
    CHECK(mismatches(V, hx, back(split)) == 0);
    // The parts add in the order of the inner index, as one submission does.
    const auto a = back(one), b = back(split);
    bool same = true;
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) same = same && a(i, j) == b(i, j);
    CHECK(same);
}
