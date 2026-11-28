// The GEMM at the largest register tile the sweeps use, MTL5_GEMM_MR_OVERRIDE=16
// (bench_blocking_ab's tile16 arm, #643), on every build (#427, review of #986).
//
// On a scalable SVE target this instantiates the scalable micro-kernel with 16
// tile rows, which it names, so the build compiles and the 16-row copy runs. On
// any other target it is batch's micro-kernel at mr = 16. The macro is defined
// ahead of every include, so this binary is one configuration.
#define MTL5_GEMM_MR_OVERRIDE 16

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include <mtl/detail/gemm_blocked.hpp>

TEMPLATE_TEST_CASE("gemm_blocked at a 16-row tile", "[simd][scalable][gemm][override]",
                   float, double) {
    using T = TestType;
    const auto bp = mtl::detail::gemm_blocking<T>();
    REQUIRE(bp.mr == 16);
#if MTL5_SIMD_SCALABLE
    // The 16-row tile is within what the scalable micro-kernel names.
    const std::size_t lanes = mtl::simd::scalable::lanes<T>();
    const bool shipped = lanes * sizeof(T) == 16 || lanes * sizeof(T) == 32 || lanes * sizeof(T) == 64;
    CHECK(mtl::detail::with_gemm_tile<T, T, T, false>(
              [](auto tile) { return decltype(tile)::vla_lanes; }) == (shipped ? lanes : 0));
#endif
    for (std::size_t m : {std::size_t(15), std::size_t(16), std::size_t(17), std::size_t(50)}) {
        const std::size_t n = 37, k = 29;
        std::vector<T> A(m * k), B(k * n), C(m * n, T(0));
        for (std::size_t i = 0; i < m * k; ++i) A[i] = T(static_cast<int>(i % 9) - 4) / T(4);
        for (std::size_t i = 0; i < k * n; ++i) B[i] = T(static_cast<int>(i % 7) - 3) / T(2);
        mtl::detail::gemm_blocked<T>(m, n, k, T(1), A.data(), std::ptrdiff_t(k), 1,
                                     B.data(), std::ptrdiff_t(n), 1, T(0), C.data(), n);
        bool ok = true;
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j) {
                long double ref = 0, scale = 0;
                for (std::size_t p = 0; p < k; ++p) {
                    const long double t = static_cast<long double>(A[i * k + p]) * B[p * n + j];
                    ref += t; scale += std::fabs(t);
                }
                // !(err <= tol), so a NaN result fails rather than passing.
                if (!(std::fabs(C[i * n + j] - ref) <= 64 * std::numeric_limits<T>::epsilon() * (scale + 1)))
                    ok = false;
            }
        INFO("m = " << m);
        CHECK(ok);
    }
}
