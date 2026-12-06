#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include <mtl/mat/dense2D.hpp>
#include <mtl/vec/dense_vector.hpp>
#include <mtl/operation/lu.hpp>
#include <mtl/operation/backward_error.hpp>
#include <mtl/operation/lu_iterative_refine.hpp>

using namespace mtl;
using Catch::Matchers::WithinAbs;

namespace {
    // A well-conditioned, diagonally dominant system with exact solution all-ones.
    // Integer entries -> float LU is already exact (residual 0). Used where the
    // test only needs a solvable system.
    template <typename T>
    void build(mat::dense2D<T>& A, vec::dense_vector<T>& b, std::size_t n) {
        A = mat::dense2D<T>(n, n);
        b = vec::dense_vector<T>(n, T(0));
        for (std::size_t i = 0; i < n; ++i) {
            T s(0);
            for (std::size_t j = 0; j < n; ++j) {
                T v = (i == j) ? T(4) : ((i + 1 == j || j + 1 == i) ? T(-1) : T(0));
                A(i, j) = v;
                s = s + v;
            }
            b[i] = s;              // row sum -> exact solution is all ones
        }
    }

    // A diagonally dominant system with NON-float-exact entries, so a float
    // factorization carries real rounding error (nonzero residual) that a
    // higher-precision residual can then refine away.
    template <typename T>
    void build_hard(mat::dense2D<T>& A, vec::dense_vector<T>& b, std::size_t n) {
        A = mat::dense2D<T>(n, n);
        b = vec::dense_vector<T>(n, T(1));         // arbitrary RHS
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
                A(i, j) = (i == j) ? T(double(n)) : T(1.0 / double(i + j + 2));  // Hilbert-ish off-diagonal
    }

    // plain (unrefined) working-precision LU residual ||b - A x||_inf, in double
    template <typename T>
    double plain_lu_residual(std::size_t n, bool hard = false) {
        mat::dense2D<T> A; vec::dense_vector<T> b;
        if (hard) build_hard(A, b, n); else build(A, b, n);
        mat::dense2D<T> LU(A);
        std::vector<typename mat::dense2D<T>::size_type> piv;
        lu_factor(LU, piv);
        vec::dense_vector<T> x(n, T(0));
        lu_solve(LU, piv, x, b);
        double r = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            double ax = 0.0;
            for (std::size_t j = 0; j < n; ++j) ax += double(A(i, j)) * double(x[j]);
            r = std::max(r, std::abs(double(b[i]) - ax));
        }
        return r;
    }
}

TEST_CASE("lu_iterative_refine same-precision solves exactly", "[operation][ir]") {
    mat::dense2D<double> A; vec::dense_vector<double> b;
    build(A, b, 8);
    vec::dense_vector<double> x;
    auto res = lu_iterative_refine<double>(A, b, x);
    REQUIRE(x.size() == 8);
    for (std::size_t i = 0; i < 8; ++i) REQUIRE_THAT(double(x[i]), WithinAbs(1.0, 1e-10));
    REQUIRE(res.rel_residual <= 1e-12);
}

TEST_CASE("lu_iterative_refine recovers accuracy with a higher-precision residual", "[operation][ir]") {
    // Working = float factorization, Residual = double residual, on a system
    // whose non-float-exact entries make the plain float solve inexact.
    mat::dense2D<double> A; vec::dense_vector<double> b;
    build_hard(A, b, 12);
    vec::dense_vector<double> x;
    lu_refine_options opt; opt.max_iter = 30; opt.rel_tol = 1e-13;
    auto res = lu_iterative_refine<float>(A, b, x, opt);

    const double plain = plain_lu_residual<float>(12, /*hard=*/true);
    REQUIRE(plain > 1e-8);                          // float alone leaves a real residual
    REQUIRE(res.rel_residual < plain);             // refinement improves on it...
    REQUIRE(res.rel_residual <= 1e-12);            // ...down to the double residual floor
}

TEST_CASE("lu_iterative_refine tolerance and convergence flag", "[operation][ir]") {
    mat::dense2D<double> A; vec::dense_vector<double> b;
    build(A, b, 6);
    vec::dense_vector<double> x;
    lu_refine_options opt; opt.rel_tol = 1e-8; opt.max_iter = 30;
    auto res = lu_iterative_refine<double>(A, b, x, opt);
    REQUIRE(res.converged);
    REQUIRE(res.rel_residual <= 1e-8);
}

TEST_CASE("lu_iterative_refine best-iterate never worse than the plain solve", "[operation][ir]") {
    mat::dense2D<double> A; vec::dense_vector<double> b;
    build(A, b, 10);
    vec::dense_vector<double> x;
    lu_refine_options opt; opt.max_iter = 20;   // no rel_tol: runs the budget, keeps best
    auto res = lu_iterative_refine<float>(A, b, x, opt);
    // Compare like-for-like: res.rel_residual is best_rn/||b||_inf, whereas
    // plain_lu_residual is the ABSOLUTE ||b - A x||_inf. build(10)'s boundary rows
    // give ||b||_inf = 3, so recover the absolute best residual before comparing;
    // the refined best-iterate must not be worse than the unrefined float solve.
    double bnorm = 0.0;
    for (std::size_t i = 0; i < 10; ++i) bnorm = std::max(bnorm, std::abs(double(b[i])));
    REQUIRE(res.rel_residual * bnorm <= plain_lu_residual<float>(10) + 1e-12);
}

TEST_CASE("normwise_backward_error is tiny for the exact solution", "[operation][ir][nbe]") {
    mat::dense2D<double> A; vec::dense_vector<double> b;
    build(A, b, 8);
    vec::dense_vector<double> xexact(8, 1.0);
    REQUIRE(normwise_backward_error(A, xexact, b) <= 1e-15);

    vec::dense_vector<double> xbad(8, 0.0);       // a wrong solution -> O(1) backward error
    REQUIRE(normwise_backward_error(A, xbad, b) > 1e-3);
}

TEST_CASE("lu_iterative_refine handles 1x1 and empty systems", "[operation][ir][edge]") {
    SECTION("1x1") {
        mat::dense2D<double> A; vec::dense_vector<double> b;
        build(A, b, 1);                              // A = [4], b = [4] -> x = [1]
        vec::dense_vector<double> x;
        auto res = lu_iterative_refine<double>(A, b, x);
        REQUIRE(x.size() == 1);
        REQUIRE_THAT(double(x[0]), WithinAbs(1.0, 1e-12));
        REQUIRE(res.rel_residual <= 1e-12);
    }
    SECTION("empty") {
        mat::dense2D<double> A(0, 0);
        vec::dense_vector<double> b(0), x;
        auto res = lu_iterative_refine<double>(A, b, x);
        REQUIRE(x.size() == 0);
        REQUIRE(res.rel_residual == 0.0);            // no equations -> nothing to refine
    }
    SECTION("non-square throws") {
        mat::dense2D<double> R(2, 3);
        vec::dense_vector<double> rhs(2, 1.0), x;
        REQUIRE_THROWS_AS(lu_iterative_refine<double>(R, rhs, x), std::invalid_argument);
    }
    SECTION("mismatched b size throws") {
        mat::dense2D<double> S(2, 2);
        vec::dense_vector<double> rhs(1, 1.0), x;    // b too short for A
        REQUIRE_THROWS_AS(lu_iterative_refine<double>(S, rhs, x), std::invalid_argument);
    }
}

TEST_CASE("normwise_backward_error rejects ill-formed inputs", "[operation][ir][nbe][edge]") {
    // 1x1 sanity: exact solution has a tiny backward error.
    mat::dense2D<double> A1(1, 1); A1(0, 0) = 2.0;
    vec::dense_vector<double> b1(1, 4.0), x1(1, 2.0);   // 2*2 == 4
    REQUIRE(normwise_backward_error(A1, x1, b1) <= 1e-15);

    // Non-square A must throw.
    mat::dense2D<double> R(2, 3);
    vec::dense_vector<double> v2(2, 1.0);
    REQUIRE_THROWS_AS(normwise_backward_error(R, v2, v2), std::invalid_argument);

    // Square A but mismatched x / b lengths must throw.
    mat::dense2D<double> S(2, 2);
    vec::dense_vector<double> good2(2, 1.0), short1(1, 1.0);
    REQUIRE_THROWS_AS(normwise_backward_error(S, short1, good2), std::invalid_argument);
    REQUIRE_THROWS_AS(normwise_backward_error(S, good2, short1), std::invalid_argument);
}

// -- issue 1064: NaN, overflow and underflow ---------------------------------------

TEST_CASE("normwise_backward_error returns NaN for a non-finite entry", "[operation][ir][nbe][1064]") {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    mat::dense2D<double> I(2, 2);
    I(0, 0) = 1.0; I(0, 1) = 0.0; I(1, 0) = 0.0; I(1, 1) = 1.0;
    vec::dense_vector<double> one(2, 1.0);

    SECTION("NaN in x") {
        vec::dense_vector<double> x(2, nan);
        CHECK(std::isnan(normwise_backward_error(I, x, one)));
    }
    SECTION("NaN in one entry of x") {
        vec::dense_vector<double> x(2, 1.0); x[1] = nan;
        CHECK(std::isnan(normwise_backward_error(I, x, one)));
    }
    SECTION("NaN in b") {
        vec::dense_vector<double> b(2, 1.0); b[0] = nan;
        CHECK(std::isnan(normwise_backward_error(I, one, b)));
    }
    SECTION("NaN in A") {
        mat::dense2D<double> A(I); A(1, 0) = nan;
        CHECK(std::isnan(normwise_backward_error(A, one, one)));
    }
    SECTION("infinity in A, x or b") {
        mat::dense2D<double> A(I); A(0, 1) = inf;
        CHECK(std::isnan(normwise_backward_error(A, one, one)));
        vec::dense_vector<double> v(2, 1.0); v[1] = -inf;
        CHECK(std::isnan(normwise_backward_error(I, v, one)));
        CHECK(std::isnan(normwise_backward_error(I, one, v)));
    }
}

TEST_CASE("normwise_backward_error scales data whose norms overflow or underflow", "[operation][ir][nbe][1064]") {
    SECTION("the denominator overflows") {
        // ||A||_inf = 2e308 overflows; the residual is (1e300, 0).
        mat::dense2D<double> A(2, 2);
        A(0, 0) = 1e308; A(0, 1) = -1e308; A(1, 0) = 0.0; A(1, 1) = 1.0;
        vec::dense_vector<double> x(2, 1.0), b(2, 1.0);
        b[0] = 1e300;
        // 1e300 / (2e308 + 1e300), with every term divided by 1e300.
        const double expected = 1.0 / (2e8 + 1.0);
        CHECK_THAT(normwise_backward_error(A, x, b), Catch::Matchers::WithinRel(expected, 1e-14));
    }
    SECTION("the product underflows") {
        // A x = 2^-1200 underflows to 0; r = -A x, and eta = |Ax| / (|A| |x|) = 1.
        mat::dense2D<double> A(1, 1); A(0, 0) = std::ldexp(1.0, -600);
        vec::dense_vector<double> x(1, std::ldexp(1.0, -600)), b(1, 0.0);
        CHECK(normwise_backward_error(A, x, b) == 1.0);
    }
    SECTION("b far larger than A x") {
        // b = 2^1000 against A x = 2^-1000: eta = 1 / (1 + 2^-2000) rounds to 1.
        // Exercises the extra shift of x that keeps the scaled b at or below 1.
        mat::dense2D<double> A(1, 1); A(0, 0) = std::ldexp(1.0, -500);
        vec::dense_vector<double> x(1, std::ldexp(1.0, -500)), b(1, std::ldexp(1.0, 1000));
        CHECK(normwise_backward_error(A, x, b) == 1.0);
    }
    SECTION("a zero A or x with a b far below the other factor") {
        // A x = 0, so r = b and eta = 1; scaling by the nonzero factor alone
        // would shift b to 0 and report 0.
        mat::dense2D<double> A(1, 1); A(0, 0) = std::ldexp(1.0, 1000);
        mat::dense2D<double> Z(1, 1); Z(0, 0) = 0.0;
        vec::dense_vector<double> zero(1, 0.0), big(1, std::ldexp(1.0, 1000)),
                                  tiny(1, std::ldexp(1.0, -1000));
        CHECK(normwise_backward_error(A, zero, tiny) == 1.0);
        CHECK(normwise_backward_error(Z, big, tiny) == 1.0);
        CHECK(normwise_backward_error(Z, big, zero) == 0.0);
    }
    SECTION("a subnormal residual survives the scaling") {
        // A x = 0 and r = b = (2^-1074, 0) against ||A|| ||x|| = 1: eta is
        // 2^-1074. Scaling the factors into [0.5, 1) put the denominator at
        // 1/4 and shifted b to 0.
        mat::dense2D<double> A(2, 2);
        A(0, 0) = std::ldexp(1.0, 1000); A(0, 1) = 0.0; A(1, 0) = 0.0; A(1, 1) = 0.0;
        vec::dense_vector<double> x(2, 0.0), b(2, 0.0);
        x[1] = std::ldexp(1.0, -1000);
        b[0] = std::ldexp(1.0, -1074);
        CHECK(normwise_backward_error(A, x, b) == std::ldexp(1.0, -1074));
    }
    SECTION("a subnormal eta is rounded once") {
        // r = 1.25 2^-974 against ||A|| ||x|| = 2.1875 2^100: eta is
        // 0.571 2^-1074, which rounds to 2^-1074. With the dominant term
        // scaled near 1, the residual rounded to 2^-1074 first and the
        // division then gave 0.
        mat::dense2D<double> A(2, 2);
        A(0, 0) = 1.75 * std::ldexp(1.0, 1000); A(0, 1) = 0.0;
        A(1, 0) = 0.0;                          A(1, 1) = std::ldexp(1.0, -74);
        vec::dense_vector<double> x(2, 0.0), b(2, 0.0);
        x[1] = 1.25 * std::ldexp(1.0, -900);
        CHECK(normwise_backward_error(A, x, b) == std::ldexp(1.0, -1074));
    }
    SECTION("scaling by a power of two leaves eta unchanged") {
        // A wrong solution of a well-scaled system (b is all ones), then the same
        // data with A scaled by 2^sa, x by 2^sx and b by 2^(sa+sx). Every entry
        // stays exact, but A x becomes subnormal for (-520, -520) and overflows
        // for (1000, 23). eta must equal the unscaled value, bit for bit.
        mat::dense2D<double> A; vec::dense_vector<double> b;
        build_hard(A, b, 6);
        vec::dense_vector<double> x(6, 0.0);
        for (std::size_t i = 0; i < 6; ++i) x[i] = 0.1 * double(i + 1);
        const double eta = normwise_backward_error(A, x, b);
        REQUIRE(eta > 1e-3);
        for (auto [sa, sx] : {std::pair{-520, -520}, std::pair{1000, 23}}) {
            mat::dense2D<double> As(6, 6);
            vec::dense_vector<double> xs(6, 0.0), bs(6, 0.0);
            for (std::size_t i = 0; i < 6; ++i) {
                for (std::size_t j = 0; j < 6; ++j) As(i, j) = std::ldexp(A(i, j), sa);
                xs[i] = std::ldexp(x[i], sx);
                bs[i] = std::ldexp(b[i], sa + sx);
            }
            INFO("A scaled by 2^" << sa << ", x by 2^" << sx);
            CHECK(normwise_backward_error(As, xs, bs) == eta);
        }
    }
}

TEST_CASE("lu_iterative_refine reports a NaN residual for a NaN in b", "[operation][ir][1064]") {
    mat::dense2D<double> A; vec::dense_vector<double> b;
    build(A, b, 4);
    b[2] = std::numeric_limits<double>::quiet_NaN();
    vec::dense_vector<double> x;
    lu_refine_options opt; opt.rel_tol = 1e-12;
    auto res = lu_iterative_refine<float>(A, b, x, opt);
    CHECK(std::isnan(res.rel_residual));
    CHECK_FALSE(res.converged);

    opt.max_iter = 0;                                // the fallback residual keeps it too
    res = lu_iterative_refine<float>(A, b, x, opt);
    CHECK(std::isnan(res.rel_residual));
}

TEST_CASE("lu_iterative_refine measures the returned iterate when every residual is NaN",
          "[operation][ir][1064]") {
    // In float, A(0,0) x0 = 2^200 overflows, so the residual is NaN and the
    // correction turns x into NaN. The exact double-precision initial solve
    // (2^100, 2^100) is the iterate returned, and its residual is 0.
    mat::dense2D<float> A(2, 2);
    A(0, 0) = std::ldexp(1.0f, 100); A(0, 1) = -std::ldexp(1.0f, 100);
    A(1, 0) = 0.0f;                  A(1, 1) = 1.0f;
    vec::dense_vector<float> b(2, 0.0f), x;
    b[1] = std::ldexp(1.0f, 100);
    lu_refine_options opt; opt.max_iter = 1;
    auto res = lu_iterative_refine<double>(A, b, x, opt);
    REQUIRE(x.size() == 2);
    CHECK(x[0] == std::ldexp(1.0f, 100));
    CHECK(x[1] == std::ldexp(1.0f, 100));
    CHECK(res.rel_residual == 0.0);
}
