// mult()'s path in a build without the native-fast GEMM (#944): BLAS when
// MTL5_HAS_BLAS is defined, else the generic kernel. The fast-path build's
// expectations are in test_mult_dispatch.cpp; this translation unit turns that
// path off even where the build turns it on (the Highway lanes).
#define MTL5_DISPATCH_TRACE
#undef MTL5_NATIVE_FAST_GEMM

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_template_test_macros.hpp>

#include <mtl/detail/dispatch_trace.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/operation/mult.hpp>
#include <mtl/vec/dense_vector.hpp>

#include <array>
#include <complex>
#include <cstddef>

namespace {
namespace dt = mtl::detail::dispatch_trace;
#ifdef MTL5_HAS_BLAS
constexpr bool blas = true;
#else
constexpr bool blas = false;
#endif
} // namespace

TEMPLATE_TEST_CASE("mult without the native-fast GEMM: BLAS or the generic kernel (#944)",
                   "[mult][dispatch][944]", float, double) {
    using T = TestType;
    mtl::mat::dense2D<T> A(6, 5), B(5, 4), C(6, 4);
    for (std::size_t i = 0; i < 6; ++i)
        for (std::size_t j = 0; j < 5; ++j) A(i, j) = T(i + j);
    for (std::size_t i = 0; i < 5; ++i)
        for (std::size_t j = 0; j < 4; ++j) B(i, j) = T(i) - T(j);
    dt::reset();
    mtl::mult(A, B, C);
    CHECK(dt::count(dt::path::gemm_blas) == (blas ? 1u : 0u));
    CHECK(dt::count(dt::path::gemm_generic) == (blas ? 0u : 1u));
    CHECK(dt::count(dt::path::gemm_blocked) == 0u);
    CHECK(C(5, 3) == T(5 * -3 + 6 * -2 + 7 * -1 + 8 * 0 + 9 * 1));   // sum_k (5 + k)(k - 3) = -25

    mtl::vec::dense_vector<T> x(5, T(1)), y(6);
    dt::reset();
    mtl::mult(A, x, y);
    CHECK(dt::count(dt::path::gemv_blas) == (blas ? 1u : 0u));
    CHECK(dt::count(dt::path::gemv_generic) == (blas ? 0u : 1u));
    CHECK(dt::count(dt::path::gemv_simd) == 0u);
}

namespace {
// Small integers, so every product and sum is exact and the gemv's result
// equals the generic gemm's whichever kernel runs.
template <typename O, typename T = double>
mtl::mat::dense2D<T, mtl::mat::parameters<O>> filled(std::size_t r, std::size_t c, int seed) {
    mtl::mat::dense2D<T, mtl::mat::parameters<O>> M(r, c);
    for (std::size_t i = 0; i < r; ++i)
        for (std::size_t j = 0; j < c; ++j) M(i, j) = T(int((i * 3 + j * 5 + std::size_t(seed)) % 7) - 3);
    return M;
}

// mult(A, B, C) through a gemv: one gemv hit (BLAS or generic) and no gemm
// one, with C equal to the reference loop's.
template <typename OA, typename OB, typename OC, typename TA = double, typename TB = double>
bool runs_gemv(std::size_t m, std::size_t k, std::size_t n) {
    const auto A = filled<OA, TA>(m, k, 1);
    const auto B = filled<OB, TB>(k, n, 2);
    mtl::mat::dense2D<double, mtl::mat::parameters<OC>> C(m, n), ref(m, n);
    mtl::detail::mult_generic(A, B, ref);
    dt::reset();
    mtl::mult(A, B, C);
    const bool gemv = dt::count(dt::path::gemv_blas) + dt::count(dt::path::gemv_generic) +
                          dt::count(dt::path::gemv_simd) == 1 &&
                      dt::count(dt::path::gemm_blas) + dt::count(dt::path::gemm_generic) +
                          dt::count(dt::path::gemm_blocked) == 0;
    bool same = true;
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j)
            if (C(i, j) != ref(i, j)) same = false;
    return gemv && same;
}
} // namespace

TEST_CASE("mult: a one-column or one-row dense2D product runs as a gemv (#1161)", "[mult][dispatch][1161]") {
    // The generic gemm updated one element of C at every k for a one-column
    // C, and ran 10 to 40 times slower than the gemv at 4096. C = A b and
    // C^T = B^T a^T now take the matrix-vector kernels, in every orientation.
    using R = mtl::tag::row_major;
    using C = mtl::tag::col_major;
    for (const auto [m, k, n] : {std::array<std::size_t, 3>{70, 45, 1}, {1, 45, 70}, {1, 1, 1}, {300, 1, 1}, {1, 300, 1}}) {
        INFO("m = " << m << ", k = " << k << ", n = " << n);
        CHECK(runs_gemv<R, R, R>(m, k, n));
        CHECK(runs_gemv<C, R, R>(m, k, n));
        CHECK(runs_gemv<R, C, R>(m, k, n));
        CHECK(runs_gemv<C, C, R>(m, k, n));
        CHECK(runs_gemv<R, R, C>(m, k, n));
        CHECK(runs_gemv<C, R, C>(m, k, n));
        CHECK(runs_gemv<R, C, C>(m, k, n));
        CHECK(runs_gemv<C, C, C>(m, k, n));
    }
    // Mixed element types take the generic gemv.
    CHECK(runs_gemv<R, R, R, float, double>(70, 45, 1));
    CHECK(runs_gemv<R, C, R, float, double>(1, 45, 70));
    // An empty inner dimension gives zeros.
    {
        const auto A = filled<R>(4, 0, 1);
        const auto B = filled<R>(0, 1, 2);
        mtl::mat::dense2D<double> Cz(4, 1);
        for (std::size_t i = 0; i < 4; ++i) Cz(i, 0) = 7.0;
        mtl::mult(A, B, Cz);
        for (std::size_t i = 0; i < 4; ++i) CHECK(Cz(i, 0) == 0.0);
    }
    // A C that is B still goes through a temporary: mult(A, b, b).
    {
        const auto A = filled<R>(5, 5, 1);
        auto b = filled<R>(5, 1, 2);
        const auto b0 = b;
        mtl::mat::dense2D<double> ref(5, 1);
        mtl::detail::mult_generic(A, b0, ref);
        mtl::mult(A, b, b);
        for (std::size_t i = 0; i < 5; ++i) CHECK(b(i, 0) == ref(i, 0));
    }
    // One row of a type other than the built-in arithmetic ones stays on
    // the gemm, whose terms are A(0, k) * B(k, c): the gemv would swap the
    // factors, which a product that does not commute would notice. One
    // column keeps the gemm's order, and takes the gemv.
    {
        using Z = std::complex<double>;
        mtl::mat::dense2D<Z> a(1, 3), B(3, 2), c(1, 2), A(2, 3), b(3, 1), y(2, 1);
        for (std::size_t k = 0; k < 3; ++k) {
            a(0, k) = Z(double(k), 1.0);
            b(k, 0) = Z(1.0, double(k));
            for (std::size_t j = 0; j < 2; ++j) {
                B(k, j) = Z(double(j), double(k));
                A(j, k) = Z(double(k + j), -1.0);
            }
        }
        dt::reset();
        mtl::mult(a, B, c);
        CHECK(dt::count(dt::path::gemm_generic) == 1u);
        CHECK(dt::count(dt::path::gemv_generic) == 0u);
        dt::reset();
        mtl::mult(A, b, y);
        CHECK(dt::count(dt::path::gemv_generic) == 1u);
        CHECK(dt::count(dt::path::gemm_generic) == 0u);
    }
    // Two columns and two rows stay on the gemm.
    {
        const auto A = filled<R>(6, 5, 1);
        const auto B = filled<R>(5, 2, 2);
        const auto W = filled<R>(2, 6, 3);
        mtl::mat::dense2D<double> C2(6, 2), R2(2, 5);
        dt::reset();
        mtl::mult(A, B, C2);
        mtl::mult(W, A, R2);
        CHECK(dt::count(dt::path::gemv_blas) + dt::count(dt::path::gemv_generic) == 0u);
    }
}
