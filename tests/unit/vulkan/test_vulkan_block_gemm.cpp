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

TEMPLATE_LIST_TEST_CASE("block gemm on Vulkan: one column runs sblockgemv.comp, in every orientation (#1162)",
                        "[block_gemm][1162][vulkan]", block_gemm_cases::schemes) {
    // sblockgemv.comp decodes a unit of 32 weights across 32 invocations,
    // and beat sblockgemm.comp for one column in every scheme on the Adreno
    // 623. X's column and Y are contiguous in either orientation.
    using namespace block_gemm_cases;
    block_gemm_backend::require_device();
    using S = TestType;
    // 37 rows; an inner index of several units, and for the one-element
    // schemes one that ends in a short unit (45).
    const std::size_t blocks = S::block_size == 256 ? 3 : S::block_size == 1 ? 45 : 24;
    const std::size_t m = 37, k = blocks * S::block_size;
    const auto bytes = random_blocks<S>(m * blocks, 31);
    const mat::block_matrix_view<S> V(m, k, bytes);
    const mat::block_matrix<S, dev> W(V);
    const auto hx = random_floats(k, 1, 32);
    auto runs_gemv = [&](const auto& X, auto& Y) {
        const std::size_t g = mtl5_vulkan_sblockgemv_submissions();
        mtl::mult(W, X, Y);
        return mtl5_vulkan_sblockgemv_submissions() - g == 1 && mismatches(V, hx, back(Y)) == 0;
    };
    {
        const auto X = on<dev>(hx);
        fmat<dev> Y(m, 1);
        CHECK(runs_gemv(X, Y));
    }
    {
        const auto X = on<dev, tag::col_major>(hx);
        fmat<dev, tag::col_major> Y(m, 1);
        CHECK(runs_gemv(X, Y));
    }
    {
        const auto X = on<dev, tag::col_major>(hx);
        fmat<dev> Y(m, 1);
        CHECK(runs_gemv(X, Y));
    }
    {
        const auto X = on<dev>(hx);
        fmat<dev, tag::col_major> Y(m, 1);
        CHECK(runs_gemv(X, Y));
    }
    // Two columns stay on sblockgemm.comp.
    const auto hx2 = random_floats(k, 2, 33);
    const auto X2 = on<dev>(hx2);
    fmat<dev> Y2(m, 2);
    const std::size_t g = mtl5_vulkan_sblockgemv_submissions();
    mtl::mult(W, X2, Y2);
    CHECK(mtl5_vulkan_sblockgemv_submissions() == g);
    CHECK(mismatches(V, hx2, back(Y2)) == 0);
}

TEST_CASE("block gemm on Vulkan: one column with a long inner index stays on sblockgemm.comp (review of #1162)",
          "[block_gemm][1162][vulkan]") {
    // sblockgemv.comp sums a row in one workgroup and one dispatch: a Q4_K
    // row of 2^21 took 60 ms on the Adreno 623, so 2^25 would near the second
    // after which its driver loses the device. Past 2^21 the gemm, which
    // splits the inner index, runs.
    using namespace block_gemm_cases;
    block_gemm_backend::require_device();
    using S = mtl::ggml::q4_k;
    for (const std::size_t k : {std::size_t{1} << 21, (std::size_t{1} << 21) + S::block_size}) {
        INFO("k = " << k);
        const std::size_t blocks = k / S::block_size;
        const auto bytes = random_blocks<S>(blocks, 41);
        const mat::block_matrix_view<S> V(1, k, bytes);
        const mat::block_matrix<S, dev> W(V);
        const auto hx = random_floats(k, 1, 42);
        const auto X = on<dev>(hx);
        fmat<dev> Y(1, 1);
        const std::size_t g = mtl5_vulkan_sblockgemv_submissions();
        mtl::mult(W, X, Y);
        CHECK(mtl5_vulkan_sblockgemv_submissions() - g == (k <= (std::size_t{1} << 21) ? 1u : 0u));
        CHECK(mismatches(V, hx, back(Y)) == 0);
    }
}
