// The Vulkan batched and strided gemm (#1119), through sgemm.comp and
// saxpy2d.comp, every product recorded into as few submissions as the
// dispatch budget allows: the shared cases in
// tests/unit/device/mult_batched_cases.hpp, in float, and the cases that are
// Vulkan's own (a split inner index, infinities with alpha == 0). Each test
// skips itself without a Vulkan device, unless MTL5_REQUIRE_VULKAN is set.
#define MTL5_DISPATCH_TRACE 1
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <tuple>
#include <utility>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/vulkan.hpp>

namespace mult_batched_backend {
using rt = mtl::runtime::vulkan;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_VULKAN") != nullptr)
        FAIL("MTL5_REQUIRE_VULKAN is set, but Vulkan is not available: " << rt::init_error());
    SKIP("no Vulkan device: " << rt::init_error());
}
constexpr auto strided_path = mtl::detail::dispatch_trace::path::gemm_strided_batched_vulkan;
constexpr auto batched_path = mtl::detail::dispatch_trace::path::gemm_batched_vulkan;
using value_types = std::tuple<float>;   // the shaders are float only
} // namespace mult_batched_backend

#define MULT_BATCHED_TAG "[vulkan]"
#include "../device/mult_batched_cases.hpp"

namespace {
using mult_batched_cases::dev;
using mult_batched_cases::filled;
using DM = mult_batched_cases::mat_in<float, dev, mtl::tag::row_major>;
using HM = mult_batched_cases::mat_in<float, mtl::memory_space::host, mtl::tag::row_major>;

DM to_device(const HM& h) {
    DM d(h.num_rows(), h.num_cols());
    mtl::copy(h, d);
    return d;
}
HM to_host(const DM& d) {
    HM h(d.num_rows(), d.num_cols());
    mtl::copy(d, h);
    return h;
}
bool same(const HM& x, const HM& y) {
    for (std::size_t r = 0; r < x.num_rows(); ++r)
        for (std::size_t c = 0; c < x.num_cols(); ++c)
            if (!(x(r, c) == y(r, c))) return false;
    return true;
}
// Restores the dispatch budget on every path.
struct budget_scope {
    double old;
    explicit budget_scope(double flops) : old(mtl5_vulkan_set_dispatch_budget(flops)) {}
    ~budget_scope() { mtl5_vulkan_set_dispatch_budget(old); }
};
} // namespace

TEST_CASE("mult_strided_batched on Vulkan: a split inner index, on every path", "[vulkan][mult_batched][1119]") {
    mult_batched_backend::require_device();
    // Small integers keep every sum exact, so the split along k must give
    // the host's bits on each path: alpha 1 and beta 0 (into C), alpha 1 and
    // beta 1 (the UPDATE build), and a scaled product (scratch, then saxpy2d).
    const std::size_t batch = 3, m = 5, n = 6, k = 40;
    const HM hA = filled<float, mtl::tag::row_major>(batch * m, k, 1);
    const HM hB = filled<float, mtl::tag::row_major>(batch * k, n, 2);
    const HM hC = filled<float, mtl::tag::row_major>(batch * m, n, 3);
    const DM A = to_device(hA), B = to_device(hB);
    const budget_scope tiny(1.0);   // one step of k per submission
    for (const auto [alpha, beta] : {std::pair{1.0f, 0.0f}, std::pair{1.0f, 1.0f}, std::pair{0.5f, -2.0f}}) {
        DM C = to_device(hC);
        HM want = hC;
        const std::size_t before = mtl5_vulkan_sgemm_submissions();
        mtl::mult_strided_batched(alpha, A, B, beta, C, batch);
        mtl::mult_strided_batched(alpha, hA, hB, beta, want, batch);
        CHECK(mtl5_vulkan_sgemm_submissions() - before >= batch * k);
        CHECK(same(to_host(C), want));
    }
}

TEST_CASE("mult_strided_batched on Vulkan: alpha == 0 keeps C's infinities", "[vulkan][mult_batched][1119]") {
    mult_batched_backend::require_device();
    // C_i = beta * C_i reads neither A nor B, which hold infinities here: 0
    // times one would be NaN. 2 * inf in C stays inf. With beta == 0 a NaN in
    // C does not reach the result either. Batch 2 of (2 x 3)(3 x 2).
    const float inf = std::numeric_limits<float>::infinity();
    HM hA(4, 3), hB(6, 2), hC(4, 2);
    for (std::size_t r = 0; r < 4; ++r)
        for (std::size_t c = 0; c < 3; ++c) hA(r, c) = inf;
    for (std::size_t r = 0; r < 6; ++r)
        for (std::size_t c = 0; c < 2; ++c) hB(r, c) = -inf;
    for (std::size_t r = 0; r < 4; ++r)
        for (std::size_t c = 0; c < 2; ++c) hC(r, c) = float(r + c);
    hC(1, 1) = inf;
    hC(2, 0) = -inf;
    const DM A = to_device(hA), B = to_device(hB);
    DM C = to_device(hC);
    mtl::mult_strided_batched(0.0f, A, B, 2.0f, C, 2);
    const HM got = to_host(C);
    CHECK(got(1, 1) == inf);
    CHECK(got(2, 0) == -inf);
    CHECK(got(3, 1) == 8.0f);
    hC(0, 0) = std::numeric_limits<float>::quiet_NaN();
    DM Z = to_device(hC);
    mtl::mult_strided_batched(0.0f, A, B, 0.0f, Z, 2);
    const HM zeros = to_host(Z);
    bool all_zero = true;
    for (std::size_t r = 0; r < 4; ++r)
        for (std::size_t c = 0; c < 2; ++c) all_zero = all_zero && zeros(r, c) == 0.0f;
    CHECK(all_zero);
}

TEST_CASE("mult_strided_batched on Vulkan: a product taller than one dispatch", "[vulkan][mult_batched][1119]") {
    mult_batched_backend::require_device();
    // 600,000 rows need 75,000 workgroups of 8 rows down, past the 65,535
    // Vulkan guarantees, on the scaled path (scratch, then saxpy2d) and on
    // alpha == 0 (saxpy2d alone): each goes in blocks of rows, as sgemm does.
    const std::size_t m = 600000;
    HM hA(m, 1), hB(1, 1), hC(m, 1);
    for (std::size_t r = 0; r < m; ++r) {
        hA(r, 0) = float(r % 7);
        hC(r, 0) = float(r % 5);
    }
    hB(0, 0) = 3.0f;
    const DM A = to_device(hA), B = to_device(hB);
    for (const auto [alpha, beta] : {std::pair{2.0f, -1.0f}, std::pair{0.0f, 2.0f}}) {
        DM C = to_device(hC);
        HM want = hC;
        mtl::mult_strided_batched(alpha, A, B, beta, C, 1);
        mtl::mult_strided_batched(alpha, hA, hB, beta, want, 1);
        CHECK(same(to_host(C), want));
    }
}

TEST_CASE("mult_strided_batched on Vulkan: scalings alone keep to the dispatch budget", "[vulkan][mult_batched][1119]") {
    mult_batched_backend::require_device();
    // alpha == 0: C_i = beta * C_i through saxpy2d alone. Each dispatch counts
    // against the budget, so at 1 FLOP every product is its own submission,
    // as each part of a product is for sgemm.
    const std::size_t batch = 4, m = 3, n = 5;
    const HM hC = filled<float, mtl::tag::row_major>(batch * m, n, 3);
    DM A(batch * m, 2), B(batch * 2, n), C = to_device(hC);
    HM want = hC;
    const budget_scope tiny(1.0);
    const std::size_t before = mtl5_vulkan_submissions();
    mtl::mult_strided_batched(0.0f, A, B, 2.0f, C, batch);
    CHECK(mtl5_vulkan_submissions() - before >= batch);
    for (std::size_t r = 0; r < batch * m; ++r)
        for (std::size_t c = 0; c < n; ++c) want(r, c) = 2.0f * want(r, c);
    CHECK(same(to_host(C), want));
}

TEST_CASE("mult_strided_batched on Vulkan: a product wider than one dispatch", "[vulkan][mult_batched][1119]") {
    mult_batched_backend::require_device();
    // 1,200,000 columns need 75,000 workgroups of 16 columns across, past the
    // 65,535 Vulkan guarantees, on the scaled path and on alpha == 0.
    const std::size_t n = 1200000;
    HM hA(1, 1), hB(1, n), hC(1, n);
    hA(0, 0) = 3.0f;
    for (std::size_t c = 0; c < n; ++c) {
        hB(0, c) = float(c % 7);
        hC(0, c) = float(c % 5);
    }
    const DM A = to_device(hA), B = to_device(hB);
    for (const auto [alpha, beta] : {std::pair{2.0f, -1.0f}, std::pair{0.0f, 2.0f}}) {
        DM C = to_device(hC);
        HM want = hC;
        mtl::mult_strided_batched(alpha, A, B, beta, C, 1);
        mtl::mult_strided_batched(alpha, hA, hB, beta, want, 1);
        CHECK(same(to_host(C), want));
    }
}

TEST_CASE("mult_strided_batched on Vulkan: beta == 1 sums a split product before adding it", "[vulkan][mult_batched][1119]") {
    mult_batched_backend::require_device();
    // C + (3e38 - 3e38) is 3e38, as the host gives and an unsplit update
    // does. Added to C one part at a time, (C + 3e38) - 3e38, it overflows to
    // infinity. A split product goes through scratch, where its parts sum
    // first, so its bits do not depend on the dispatch budget.
    HM hA(1, 2), hB(2, 1), hC(1, 1);
    hA(0, 0) = 3e38f;
    hA(0, 1) = -3e38f;
    hB(0, 0) = 1.0f;
    hB(1, 0) = 1.0f;
    hC(0, 0) = 3e38f;
    const DM A = to_device(hA), B = to_device(hB);
    HM want = hC;
    mtl::mult_strided_batched(1.0f, hA, hB, 1.0f, want, 1);
    REQUIRE(want(0, 0) == 3e38f);
    for (const double budget : {1.0, 1e12}) {   // split along k, and not
        const budget_scope scope(budget);
        DM C = to_device(hC);
        mtl::mult_strided_batched(1.0f, A, B, 1.0f, C, 1);
        CHECK(to_host(C)(0, 0) == 3e38f);
    }
}
