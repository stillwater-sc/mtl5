#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <cstddef>
#include <utility>

#include <mtl/mat/compressed2D.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/mat/inserter.hpp>
#include <mtl/vec/dense_vector.hpp>
#include <mtl/operation/operators.hpp>
#include <mtl/operation/norms.hpp>
#include <mtl/operation/dot.hpp>
#include <mtl/itl/pc/identity.hpp>
#include <mtl/itl/pc/diagonal.hpp>
#include <mtl/itl/iteration/basic_iteration.hpp>
#include <mtl/itl/krylov/bicgstab_ell.hpp>

using namespace mtl;

static mat::compressed2D<double> make_tridiagonal(std::size_t n, double diag, double off) {
    mat::compressed2D<double> A(n, n);
    {
        mat::inserter<mat::compressed2D<double>> ins(A);
        for (std::size_t i = 0; i < n; ++i) {
            ins[i][i] << diag;
            if (i > 0)     ins[i][i-1] << off;
            if (i < n - 1) ins[i][i+1] << off;
        }
    }
    return A;
}

TEST_CASE("BiCGSTAB(2) converges on tridiagonal system", "[itl][bicgstab_ell]") {
    const std::size_t n = 20;
    auto A = make_tridiagonal(n, 4.0, -1.0);

    vec::dense_vector<double> b(n, 1.0);
    vec::dense_vector<double> x(n, 0.0);

    itl::pc::identity<mat::compressed2D<double>> pc(A);
    itl::basic_iteration<double> iter(b, 200, 1e-10);

    int err = itl::bicgstab_ell(A, x, b, pc, iter, 2);
    REQUIRE(err == 0);

    auto Ax = A * x;
    for (std::size_t i = 0; i < n; ++i)
        REQUIRE_THAT(Ax(i), Catch::Matchers::WithinAbs(b(i), 1e-8));
}

TEST_CASE("BiCGSTAB(4) converges in fewer iterations than BiCGSTAB(2)", "[itl][bicgstab_ell]") {
    const std::size_t n = 40;
    auto A = make_tridiagonal(n, 4.0, -1.0);
    vec::dense_vector<double> b(n, 1.0);

    // BiCGSTAB(2)
    vec::dense_vector<double> x1(n, 0.0);
    itl::pc::identity<mat::compressed2D<double>> pc1(A);
    itl::basic_iteration<double> iter1(b, 500, 1e-10);
    itl::bicgstab_ell(A, x1, b, pc1, iter1, 2);
    int iters_2 = iter1.iterations();

    // BiCGSTAB(4)
    vec::dense_vector<double> x2(n, 0.0);
    itl::pc::identity<mat::compressed2D<double>> pc2(A);
    itl::basic_iteration<double> iter2(b, 500, 1e-10);
    itl::bicgstab_ell(A, x2, b, pc2, iter2, 4);
    int iters_4 = iter2.iterations();

    // Higher ell should converge in same or fewer outer iterations
    REQUIRE(iters_4 <= iters_2);
}

TEST_CASE("BiCGSTAB(2) with diagonal PC", "[itl][bicgstab_ell]") {
    const std::size_t n = 20;
    auto A = make_tridiagonal(n, 4.0, -1.0);

    vec::dense_vector<double> b(n, 1.0);
    vec::dense_vector<double> x(n, 0.0);

    itl::pc::diagonal<mat::compressed2D<double>> pc(A);
    itl::basic_iteration<double> iter(b, 200, 1e-10);

    int err = itl::bicgstab_ell(A, x, b, pc, iter, 2);
    REQUIRE(err == 0);

    auto Ax = A * x;
    for (std::size_t i = 0; i < n; ++i)
        REQUIRE_THAT(Ax(i), Catch::Matchers::WithinAbs(b(i), 1e-8));
}

// ---------------------------------------------------------------------------
// Issue 1103: scaling and breakdowns.
// ---------------------------------------------------------------------------

namespace {

/// M = diag(d), applied by division: scaled by a power of two, exactly.
struct given_diagonal_1103 {
    vec::dense_vector<double> d;
    template <typename VecX, typename VecB>
    void solve(VecX& z, const VecB& v) const {
        for (std::size_t i = 0; i < d.size(); ++i) z(i) = v(i) / d(i);
    }
};

bool same_bits(const vec::dense_vector<double>& a, const vec::dense_vector<double>& b) {
    bool same = a.size() == b.size();
    for (std::size_t i = 0; same && i < a.size(); ++i) same = a(i) == b(i);
    return same;
}

} // namespace

TEST_CASE("bicgstab_ell: a preconditioner scaled beyond 2^+-300 (issue 1103)", "[itl][bicgstab_ell][1103]") {
    // sigma(j) = r_hat[j]^H r_hat[j] scales as (1/s)^(2j), and r_hat[ell]
    // itself as (1/s)^ell: at 2^+-300 with ell = 2 the method returned error 3
    // or 6 after one iteration. The operator is now applied as 2^-k A M^-1, an
    // exact power of two, so the iterates are those of s = 1, bit for bit.
    const std::size_t n = 50;
    mat::compressed2D<double> A(n, n);
    {
        mat::inserter<mat::compressed2D<double>> ins(A);
        for (std::size_t i = 0; i < n; ++i) {
            ins[i][i] << 4.0;
            if (i > 0)     ins[i][i - 1] << -1.2;
            if (i + 1 < n) ins[i][i + 1] << -0.8;
        }
    }
    vec::dense_vector<double> b(n, 1.0);
    for (const std::size_t ell : {std::size_t(2), std::size_t(4)}) {
        CAPTURE(ell);
        auto solve = [&](double s, vec::dense_vector<double>& x) {
            given_diagonal_1103 M{vec::dense_vector<double>(n, 4.0 * s)};
            itl::basic_iteration<double> iter(b, 500, 1e-10);
            const int code = itl::bicgstab_ell(A, x, b, M, iter, ell);
            return std::pair{code, iter.iterations()};
        };
        vec::dense_vector<double> x1(n, 0.0);
        const auto [c1, it1] = solve(1.0, x1);
        REQUIRE(c1 == 0);
        for (const double s : {0x1p300, 0x1p-300, 0x1p600, 0x1p-600, 0x1p900, 0x1p-900}) {
            CAPTURE(std::ilogb(s));
            vec::dense_vector<double> x(n, 0.0);
            const auto [c, it] = solve(s, x);
            REQUIRE(c == 0);
            CHECK(it == it1);
            CHECK(same_bits(x, x1));
        }
    }
}

TEST_CASE("bicgstab_ell: A scaled by 2^+-600 (issue 1103)", "[itl][bicgstab_ell][1103]") {
    // The sweep's case: ell = 2, an 8 x 8 tridiagonal CSR, the identity PC.
    // At 2^600 it returned error 6 with x = NaN, at 2^-600 a false breakdown
    // (error 3). x is now 2^-+600 times the unscaled solution, exactly.
    const std::size_t n = 8;
    const auto A1 = make_tridiagonal(n, 4.0, -1.0);
    vec::dense_vector<double> b(n, 1.0);
    vec::dense_vector<double> x1(n, 0.0);
    {
        itl::pc::identity<mat::compressed2D<double>> I(A1);
        itl::basic_iteration<double> iter(b, 100, 1e-10);
        REQUIRE(itl::bicgstab_ell(A1, x1, b, I, iter, 2) == 0);
    }
    for (const int e : {600, -600}) {
        CAPTURE(e);
        const auto As = make_tridiagonal(n, std::ldexp(4.0, e), std::ldexp(-1.0, e));
        itl::pc::identity<mat::compressed2D<double>> I(As);
        vec::dense_vector<double> x(n, 0.0);
        itl::basic_iteration<double> iter(b, 100, 1e-10);
        REQUIRE(itl::bicgstab_ell(As, x, b, I, iter, 2) == 0);
        vec::dense_vector<double> expected(n);
        for (std::size_t i = 0; i < n; ++i) expected(i) = std::ldexp(x1(i), -e);
        CHECK(same_bits(x, expected));
    }
}

TEST_CASE("bicgstab_ell: rho == 0 for an unconverged residual is a breakdown, code 2 (issue 1103)",
          "[itl][bicgstab_ell][1103]") {
    // A = [[-2, 1], [0, 2]], b = (0, -1), ell = 3: after the first step
    // rho_1 = r0~^T r_hat[1] is exactly 0. alpha then became 0, and the next
    // gamma 0, so the solver reported a breakdown of gamma (code 3) for what
    // was a breakdown of rho. bicgstab reports rho == 0 as code 2.
    mat::dense2D<double> A = {{-2.0, 1.0}, {0.0, 2.0}};
    vec::dense_vector<double> b(2);
    b(0) = 0.0; b(1) = -1.0;
    vec::dense_vector<double> x(2, 0.0);
    itl::pc::identity<mat::dense2D<double>> I(A);
    itl::basic_iteration<double> iter(b, 50, 1e-12);
    CHECK(itl::bicgstab_ell(A, x, b, I, iter, 3) == 2);
    CHECK(std::isfinite(x(0)));
    CHECK(std::isfinite(x(1)));
}

TEST_CASE("bicgstab_ell: a zero sigma takes no part in the minimization (issue 1103)",
          "[itl][bicgstab_ell][1103]") {
    // With ell = 3, one r_hat[j], j < ell, of this system is in the span of
    // the earlier ones after the projections: sigma(j) = 0. gamma'(j)
    // divided by it, and x was NaN (error 6). The direction is now left out.
    //
    // The zero is exact only where the dot products round to it, so it
    // depends on their summation order: a Debug build, an x86-64 Highway
    // build and an AArch64 NEON build reach it (main: error 6 in each), CI's
    // scalable SVE2 lane does not, and stops at a near-zero sigma with a
    // breakdown instead (error 3). No system was found whose solve is exact
    // in every order (the divisions are not dyadic). So the test asks what
    // holds on every platform -- no NaN, x finite -- and the solution where
    // the solve converges, as it does wherever the zero is exact.
    mat::dense2D<double> A = {{0.0, 2.0, -1.0}, {2.0, 0.0, 2.0}, {0.0, 0.0, -1.0}};
    vec::dense_vector<double> b(3);
    b(0) = -1.0; b(1) = -2.0; b(2) = 1.0;
    vec::dense_vector<double> x(3, 0.0);
    itl::pc::identity<mat::dense2D<double>> I(A);
    itl::basic_iteration<double> iter(b, 50, 1e-12);
    const int code = itl::bicgstab_ell(A, x, b, I, iter, 3);
    CAPTURE(code);
    CHECK(code != 6);
    CHECK(std::isfinite(x(0)));
    CHECK(std::isfinite(x(1)));
    CHECK(std::isfinite(x(2)));
    if (code == 0) {
        // x = (0, -1, -1).
        CHECK_THAT(x(0), Catch::Matchers::WithinAbs(0.0, 1e-10));
        CHECK_THAT(x(1), Catch::Matchers::WithinAbs(-1.0, 1e-10));
        CHECK_THAT(x(2), Catch::Matchers::WithinAbs(-1.0, 1e-10));
    } else {
        CHECK(code == 3);   // a breakdown at the near-zero sigma
    }
}

TEST_CASE("bicgstab_ell: the operator's scale never breaks a system the unscaled method solves (#1108 review)",
          "[itl][bicgstab_ell][1103]") {
    // A = [[2^-300, 2^300], [2^-300, 0]], b = e1. The first product shows a
    // growth of 2^-300, so the operator was scaled by 2^300, and a later
    // product overflowed: x = NaN (error 6), or with the exponents the other
    // way round a false breakdown (error 3). The unscaled method converges to
    // x = (0, 2^-+300). A scaled product that leaves the range now discards
    // its cycle, and the solve goes on unscaled from the cycle's start.
    for (const int sgn : {1, -1}) {
        for (const std::size_t ell : {std::size_t(2), std::size_t(3)}) {
            CAPTURE(sgn, ell);
            mat::dense2D<double> A(2, 2);
            A(0, 0) = std::ldexp(1.0, -300 * sgn);
            A(0, 1) = std::ldexp(1.0, 300 * sgn);
            A(1, 0) = std::ldexp(1.0, -300 * sgn);
            A(1, 1) = 0.0;
            vec::dense_vector<double> b(2), x(2, 0.0);
            b(0) = 1.0; b(1) = 0.0;
            itl::pc::identity<mat::dense2D<double>> I(A);
            itl::basic_iteration<double> iter(b, 50, 1e-12);
            REQUIRE(itl::bicgstab_ell(A, x, b, I, iter, ell) == 0);
            CHECK(x(0) == 0.0);
            CHECK(x(1) == std::ldexp(1.0, -300 * sgn));
        }
    }
}

TEST_CASE("bicgstab_ell: an overflow in the scaled MR part goes on unscaled (#1108 review)",
          "[itl][bicgstab_ell][1103]") {
    // A = [[2^-300, 2^300], [2^-299, 2^300]], b = e1. The first product sets
    // a scale of 2^299. The scaled products stay finite, but sigma = r^H r of
    // the next one overflowed, and ell = 1 reported a false breakdown (error
    // 3) where the unscaled method converges to x = (-2^300, 2^-299).
    const double B = std::ldexp(1.0, 300);
    mat::dense2D<double> A = {{1.0 / B, B}, {2.0 / B, B}};
    for (const std::size_t ell : {std::size_t(1), std::size_t(2), std::size_t(3)}) {
        CAPTURE(ell);
        vec::dense_vector<double> b(2), x(2, 0.0);
        b(0) = 1.0; b(1) = 0.0;
        itl::pc::identity<mat::dense2D<double>> I(A);
        itl::basic_iteration<double> iter(b, 50, 1e-12);
        REQUIRE(itl::bicgstab_ell(A, x, b, I, iter, ell) == 0);
        CHECK(x(0) == -B);
        CHECK(x(1) == std::ldexp(1.0, -299));
    }
}

TEST_CASE("bicgstab_ell: a step with rho = 0 still reaches the MR part (#1108 review)",
          "[itl][bicgstab_ell][1103]") {
    // With ell = 2, the second BiCG step of this system has rho = 0. Its beta
    // and alpha are 0 without a division by zero, and the MR part brings the
    // residual to 6.7e-7: converged at rtol 1e-6. A breakdown test on rho
    // itself returned error 2 at a residual of 1; the test is now at the
    // division by rho that follows.
    mat::dense2D<double> A = {{1.0, 0.0, 1.0}, {1.0, 1.0, 0.0}, {0.0, std::ldexp(1.0, -20), 1.0}};
    vec::dense_vector<double> b(3, 0.0), x(3, 0.0);
    b(0) = 1.0;
    itl::pc::identity<mat::dense2D<double>> I(A);
    itl::basic_iteration<double> iter(b, 50, 1e-6);
    REQUIRE(itl::bicgstab_ell(A, x, b, I, iter, 2) == 0);
    vec::dense_vector<double> r(b - A * x);
    CHECK(mtl::two_norm(r) < 1e-6);
}
