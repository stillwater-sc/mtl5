// The vector-length-agnostic kernels of a scalable SIMD target (#427).
//
// On SVE without -msve-vector-bits, reduce_dot, reduce_sum_squares and the
// row-major gemv forward to simd/scalable.hpp, which takes the lane count from
// the hardware at run time and ends each loop with a predicated partial
// vector; axpy, scal and the col-major gemv keep the batch path, which GCC
// vectorizes itself there. These tests run on every build -- they are the
// public kernels -- and check, on any backend:
//   - every length from 0 to 300, which covers four accumulators of 64 float
//     lanes (a 2048-bit vector) plus a partial one;
//   - integer lanes exactly, floating lanes against a long double reference.
// On a scalable build they also check two exact properties: axpy's element i
// is std::fma(alpha, x[i], y[i]), and the col-major gemv's y[i] is the
// ascending fma chain over j (batch's fma is std::fma there).
//
// Run them at several vector lengths under QEMU (`-cpu max,sve128=on`,
// `sve256=on`, `sve512=on`); CI's N2 runner covers 128 bits.
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#if defined(__linux__) && defined(__aarch64__) && defined(__has_include)
#  if __has_include(<sys/prctl.h>)
#    include <sys/prctl.h>   // PR_SVE_SET_VL: the per-thread vector length test
#    include <cstdlib>        // setenv
#  endif
#endif

#include <mtl/simd/algorithm.hpp>
#include <mtl/detail/gemv.hpp>
#include <mtl/detail/gemm_blocked.hpp>
#include <mtl/parallel/thread_pool.hpp>

using Catch::Approx;

namespace {

constexpr std::size_t kMaxN = 300;

template <typename T>
T value(std::size_t i, std::size_t salt) {
    if constexpr (std::is_floating_point_v<T>)
        return T(static_cast<int>((i * 7 + salt * 3) % 23) - 11) / T(7);
    else if constexpr (std::is_signed_v<T>)
        return T(static_cast<int>((i * 7 + salt * 3) % 23) - 11);
    else
        return T((i * 7 + salt * 3) % 23);
}

template <typename T>
void check_close(T got, long double ref, long double scale) {
    if constexpr (std::is_floating_point_v<T>) {
        const long double tol = 64 * static_cast<long double>(std::numeric_limits<T>::epsilon()) *
                                (scale > 1 ? scale : 1);
        CHECK(std::fabs(static_cast<long double>(got) - ref) <= tol);
    } else {
        CHECK(got == static_cast<T>(static_cast<std::int64_t>(ref)));
    }
}

} // namespace

TEST_CASE("report the scalable-kernel backend", "[simd][scalable][target]") {
#if MTL5_SIMD_SCALABLE
    WARN("scalable kernels: f32 lanes " << mtl::simd::scalable::lanes<float>()
         << ", f64 lanes " << mtl::simd::scalable::lanes<double>());
#else
    WARN("scalable kernels: off (fixed-length or scalar build)");
#endif
    SUCCEED();
}

#if defined(MTL5_HAS_HIGHWAY) && !defined(MTL5_SIMD_NO_SCALABLE_KERNELS)
TEST_CASE("a scalable Highway target gets the VLA kernels", "[simd][scalable]") {
    // batch<T> is scalar on a scalable target (test_batch pins size == 1);
    // these kernels are what keeps such a build vectorized.
    STATIC_REQUIRE(MTL5_SIMD_SCALABLE == (HWY_HAVE_SCALABLE ? 1 : 0));
}
#endif

TEMPLATE_TEST_CASE("reduce_dot and reduce_sum_squares over every length to 300",
                   "[simd][scalable][l1]", float, double, std::int32_t, std::uint32_t) {
    using T = TestType;
    std::vector<T> a(kMaxN), b(kMaxN);
    for (std::size_t i = 0; i < kMaxN; ++i) { a[i] = value<T>(i, 1); b[i] = value<T>(i, 2); }
    for (std::size_t n = 0; n <= kMaxN; ++n) {
        long double dot = 0, ss = 0, scale = 0;
        for (std::size_t i = 0; i < n; ++i) {
            dot += static_cast<long double>(a[i]) * static_cast<long double>(b[i]);
            ss += static_cast<long double>(a[i]) * static_cast<long double>(a[i]);
            scale += std::fabs(static_cast<long double>(a[i]) * static_cast<long double>(b[i]));
        }
        INFO("n = " << n);
        check_close(mtl::simd::reduce_dot<T>(a.data(), b.data(), n), dot, scale);
        check_close(mtl::simd::reduce_sum_squares<T>(a.data(), n), ss, ss);
    }
}

TEMPLATE_TEST_CASE("axpy and scal over every length to 300, and leave the rest alone",
                   "[simd][scalable][l1]", float, double, std::int32_t, std::uint32_t) {
    using T = TestType;
    const T alpha = value<T>(5, 3);
    std::vector<T> x(kMaxN + 8), y0(kMaxN + 8);
    for (std::size_t i = 0; i < kMaxN + 8; ++i) { x[i] = value<T>(i, 4); y0[i] = value<T>(i, 5); }
    for (std::size_t n = 0; n <= kMaxN; ++n) {
        INFO("n = " << n);
        std::vector<T> y = y0, z = x;
        mtl::simd::axpy<T>(alpha, x.data(), y.data(), n);
        mtl::simd::scal<T>(alpha, z.data(), n);
        bool ok = true;
        for (std::size_t i = 0; i < n; ++i) {
            if constexpr (std::is_floating_point_v<T>) {
#if MTL5_SIMD_SCALABLE
                ok = ok && y[i] == std::fma(alpha, x[i], y0[i]);   // fused
#else
                ok = ok && std::fabs(y[i] - (alpha * x[i] + y0[i])) <= 4 * std::numeric_limits<T>::epsilon();
#endif
                ok = ok && z[i] == alpha * x[i];
            } else {
                ok = ok && y[i] == T(alpha * x[i] + y0[i]) && z[i] == T(alpha * x[i]);
            }
        }
        for (std::size_t i = n; i < kMaxN + 8; ++i)   // the predicated tail writes nothing past n
            ok = ok && y[i] == y0[i] && z[i] == x[i];
        CHECK(ok);
    }
}

TEMPLATE_TEST_CASE("gemv row- and col-major over shapes around the lane counts",
                   "[simd][scalable][gemv]", float, double, std::int32_t, std::uint32_t) {
    using T = TestType;
    const std::size_t sizes[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 33, 63, 64, 65, 130};
    for (std::size_t m : sizes) {
        for (std::size_t n : sizes) {
            INFO("m = " << m << ", n = " << n);
            std::vector<T> R(m * n), C(m * n), x(n);
            for (std::size_t j = 0; j < n; ++j) x[j] = value<T>(j, 6);
            for (std::size_t i = 0; i < m; ++i)
                for (std::size_t j = 0; j < n; ++j) {
                    R[i * n + j] = value<T>(i * 31 + j, 7);
                    C[j * m + i] = R[i * n + j];
                }
            std::vector<T> yr(m + 4, T(99)), yc(m + 4, T(99));
            mtl::detail::gemv_rowmajor<T>(m, n, R.data(), n, x.data(), yr.data());
            mtl::detail::gemv_colmajor<T>(m, n, C.data(), m, x.data(), yc.data());
            for (std::size_t i = 0; i < m; ++i) {
                long double ref = 0, scale = 0;
                T chain = T(0);
                for (std::size_t j = 0; j < n; ++j) {
                    const long double p = static_cast<long double>(R[i * n + j]) * static_cast<long double>(x[j]);
                    ref += p; scale += std::fabs(p);
                    if constexpr (std::is_floating_point_v<T>) chain = std::fma(x[j], R[i * n + j], chain);
                }
                check_close(yr[i], ref, scale);
                check_close(yc[i], ref, scale);
#if MTL5_SIMD_SCALABLE
                if constexpr (std::is_floating_point_v<T>)
                    CHECK(yc[i] == chain);   // the documented chain
#else
                (void)chain;
#endif
            }
            for (std::size_t i = m; i < m + 4; ++i) {   // nothing written past m
                CHECK(yr[i] == T(99));
                CHECK(yc[i] == T(99));
            }
        }
    }
}

// The GEMM on a scalable target (#427): detail::gemm_blocked runs the vla_tile
// copy whose lane count the machine has, with the scalable micro-kernel. On
// every other build this is batch's GEMM, checked the same way.
TEST_CASE("gemm_blocked picks the tile for this machine's lane count", "[simd][scalable][gemm]") {
    using mtl::detail::with_gemm_tile;
    const std::size_t f32 = with_gemm_tile<float, float, float, false>(
        [](auto tile) { return decltype(tile)::vla_lanes; });
    const std::size_t f64 = with_gemm_tile<double, double, double, false>(
        [](auto tile) { return decltype(tile)::vla_lanes; });
#if MTL5_SIMD_SCALABLE
    const std::size_t l32 = mtl::simd::scalable::lanes<float>();
    const bool shipped32 = l32 == 4 || l32 == 8 || l32 == 16;
    CHECK(f32 == (shipped32 ? l32 : 0));
    const std::size_t l64 = mtl::simd::scalable::lanes<double>();
    const bool shipped64 = l64 == 2 || l64 == 4 || l64 == 8;
    CHECK(f64 == (shipped64 ? l64 : 0));
    // Mixed precision and other types keep batch's tile.
    CHECK(with_gemm_tile<double, float, float, false>(
              [](auto tile) { return decltype(tile)::vla_lanes; }) == 0);
#else
    CHECK(f32 == 0);
    CHECK(f64 == 0);
#endif
}

TEMPLATE_TEST_CASE("gemm_blocked over shapes around the tile edges", "[simd][scalable][gemm]",
                   float, double) {
    using T = TestType;
    const std::size_t sizes[] = {1, 2, 7, 8, 9, 15, 16, 17, 31, 33, 64, 65, 97};
    const T alphas[] = {T(1), T(-0.5)};
    const T betas[] = {T(0), T(1), T(0.25)};
    for (std::size_t m : sizes)
        for (std::size_t n : sizes)
            for (std::size_t k : {std::size_t(1), std::size_t(9), std::size_t(40), std::size_t(300)}) {
                if (m * n * k > 400000) continue;
                std::vector<T> A(m * k), B(k * n), C0(m * n);
                for (std::size_t i = 0; i < m * k; ++i) A[i] = value<T>(i, 8);
                for (std::size_t i = 0; i < k * n; ++i) B[i] = value<T>(i, 9);
                for (std::size_t i = 0; i < m * n; ++i) C0[i] = value<T>(i, 10);
                for (T alpha : alphas)
                    for (T beta : betas) {
                        INFO("m = " << m << ", n = " << n << ", k = " << k
                             << ", alpha = " << alpha << ", beta = " << beta);
                        std::vector<T> C = C0;
                        mtl::detail::gemm_blocked<T>(m, n, k, alpha, A.data(), std::ptrdiff_t(k), 1,
                                                     B.data(), std::ptrdiff_t(n), 1, beta, C.data(), n);
                        bool ok = true;
                        for (std::size_t i = 0; i < m && ok; ++i)
                            for (std::size_t j = 0; j < n && ok; ++j) {
                                long double ref = 0, scale = 0;
                                for (std::size_t p = 0; p < k; ++p) {
                                    const long double t = static_cast<long double>(A[i * k + p]) *
                                                          static_cast<long double>(B[p * n + j]);
                                    ref += t; scale += std::fabs(t);
                                }
                                ref = static_cast<long double>(alpha) * ref +
                                      static_cast<long double>(beta) * static_cast<long double>(C0[i * n + j]);
                                const long double tol = 64 * static_cast<long double>(std::numeric_limits<T>::epsilon()) *
                                    (scale + std::fabs(static_cast<long double>(C0[i * n + j])) + 1);
                                ok = std::fabs(static_cast<long double>(C[i * n + j]) - ref) <= tol;
                                if (!ok) FAIL_CHECK("C(" << i << ", " << j << ") = " << C[i * n + j] << ", expected " << double(ref));
                            }
                        CHECK(ok);
                    }
            }
}

#if MTL5_SIMD_SCALABLE && defined(PR_SVE_SET_VL) && defined(PR_SVE_GET_VL)
// Linux sets the SVE vector length per thread. The pool's workers keep the one
// they started with, so after the caller changes its own, the tile the caller
// picks no longer matches the workers' width. Each worker must then run batch's
// micro-kernel, which reads the packed panels at their compile-time NR, rather
// than the scalable one at its own width (CodeRabbit on #986). Runs where the
// hardware offers more than one length: QEMU's `-cpu max`, not a 128-bit-only N2.
// The pool is created on first use and sized from MTL5_NUM_THREADS; ask for
// workers before any test can create it (a value already set wins).
static const int kAskForPoolWorkers = (setenv("MTL5_NUM_THREADS", "4", 0), 0);

TEST_CASE("a pool worker at another SVE vector length still computes the GEMM",
          "[simd][scalable][gemm][threads]") {
    (void)kAskForPoolWorkers;
    if (mtl::parallel::pool().size() < 2) SKIP("the thread pool has one thread");
    using T = double;
    const std::size_t m = 192, n = 192, k = 192;
    std::vector<T> A(m * k), B(k * n);
    for (std::size_t i = 0; i < m * k; ++i) A[i] = value<T>(i, 11);
    for (std::size_t i = 0; i < k * n; ++i) B[i] = value<T>(i, 12);
    auto run = [&] {
        std::vector<T> C(m * n, T(0));
        mtl::detail::gemm_blocked<T>(m, n, k, T(1), A.data(), std::ptrdiff_t(k), 1,
                                     B.data(), std::ptrdiff_t(n), 1, T(0), C.data(), n, 4);
        return C;
    };
    const std::vector<T> before = run();   // also starts the pool at this width

    const int old_vl = prctl(PR_SVE_GET_VL) & PR_SVE_VL_LEN_MASK;
    const int new_vl = old_vl == 16 ? 32 : 16;
    if (prctl(PR_SVE_SET_VL, new_vl) < 0 ||
        (prctl(PR_SVE_GET_VL) & PR_SVE_VL_LEN_MASK) != new_vl) {
        SKIP("this machine offers one SVE vector length");
    }
    INFO("caller at " << new_vl << " bytes, pool workers at " << old_vl);
    const auto plan = mtl::detail::gemm_plan_for<T>(m, n, 4);
    REQUIRE(plan.ic_nt * plan.jc_nt > 1);   // the workers do run tiles
    const std::vector<T> after = run();
    prctl(PR_SVE_SET_VL, old_vl);

    bool ok = true;
    for (std::size_t i = 0; i < m && ok; ++i)
        for (std::size_t j = 0; j < n && ok; ++j) {
            long double ref = 0, scale = 0;
            for (std::size_t p = 0; p < k; ++p) {
                const long double t = static_cast<long double>(A[i * k + p]) * B[p * n + j];
                ref += t; scale += std::fabs(t);
            }
            const long double tol = 64 * std::numeric_limits<T>::epsilon() * (scale + 1);
            ok = std::fabs(after[i * n + j] - ref) <= tol && std::fabs(before[i * n + j] - ref) <= tol;
            if (!ok) FAIL_CHECK("C(" << i << ", " << j << ") = " << after[i * n + j] << ", expected " << double(ref));
        }
    CHECK(ok);
}

// A vector length no vla_tile copy is built for (384 bits: 12 float, 6 double
// lanes) takes batch's tile, the default in with_gemm_tile's switch (issue
// 1105). SVE allows any multiple of 128 bits, but no shipping core has 384, so
// this runs only where the length can be set: QEMU's `-cpu max`, not CI's
// 128-bit runners, which offer one length.
TEST_CASE("a vector length no tile is built for takes batch's tile", "[simd][scalable][gemm]") {
    const int old_vl = prctl(PR_SVE_GET_VL) & PR_SVE_VL_LEN_MASK;
    const int new_vl = 48;
    if (prctl(PR_SVE_SET_VL, new_vl) < 0 || (prctl(PR_SVE_GET_VL) & PR_SVE_VL_LEN_MASK) != new_vl) {
        prctl(PR_SVE_SET_VL, old_vl);
        SKIP("this machine does not offer a 384-bit SVE vector length");
    }
    using mtl::detail::with_gemm_tile;
    const std::size_t f32 = with_gemm_tile<float, float, float, false>(
        [](auto tile) { return decltype(tile)::vla_lanes; });
    const std::size_t f64 = with_gemm_tile<double, double, double, false>(
        [](auto tile) { return decltype(tile)::vla_lanes; });
    using T = double;
    const std::size_t m = 37, n = 41, k = 29;
    std::vector<T> A(m * k), B(k * n), C(m * n, T(0));
    for (std::size_t i = 0; i < m * k; ++i) A[i] = value<T>(i, 13);
    for (std::size_t i = 0; i < k * n; ++i) B[i] = value<T>(i, 14);
    mtl::detail::gemm_blocked<T>(m, n, k, T(1), A.data(), std::ptrdiff_t(k), 1,
                                 B.data(), std::ptrdiff_t(n), 1, T(0), C.data(), n, 1);
    prctl(PR_SVE_SET_VL, old_vl);
    CHECK(f32 == 0);
    CHECK(f64 == 0);
    bool ok = true;
    for (std::size_t i = 0; i < m && ok; ++i)
        for (std::size_t j = 0; j < n && ok; ++j) {
            long double ref = 0, scale = 0;
            for (std::size_t p = 0; p < k; ++p) {
                const long double t = static_cast<long double>(A[i * k + p]) * B[p * n + j];
                ref += t; scale += std::fabs(t);
            }
            ok = std::fabs(C[i * n + j] - ref) <= 64 * std::numeric_limits<T>::epsilon() * (scale + 1);
            if (!ok) FAIL_CHECK("C(" << i << ", " << j << ") = " << C[i * n + j] << ", expected " << double(ref));
        }
    CHECK(ok);
}
#endif
