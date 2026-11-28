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

#include <mtl/simd/algorithm.hpp>
#include <mtl/detail/gemv.hpp>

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
