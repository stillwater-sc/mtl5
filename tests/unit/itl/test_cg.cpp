#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <sstream>

#include <mtl/vec/dense_vector.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/operation/operators.hpp>
#include <mtl/operation/norms.hpp>
#include <mtl/operation/dot.hpp>
#include <mtl/itl/pc/identity.hpp>
#include <mtl/itl/pc/diagonal.hpp>
#include <mtl/itl/iteration/basic_iteration.hpp>
#include <mtl/itl/iteration/noisy_iteration.hpp>
#include <mtl/itl/krylov/cg.hpp>

using namespace mtl;

TEST_CASE("CG converges on 3x3 SPD system with identity PC", "[itl][cg]") {
    // A = {{4,1,0},{1,3,1},{0,1,2}} -- symmetric positive definite
    mat::dense2D<double> A(3, 3);
    A(0,0) = 4; A(0,1) = 1; A(0,2) = 0;
    A(1,0) = 1; A(1,1) = 3; A(1,2) = 1;
    A(2,0) = 0; A(2,1) = 1; A(2,2) = 2;

    // b = {1, 2, 3}
    vec::dense_vector<double> b = {1.0, 2.0, 3.0};

    // x = 0 (initial guess)
    vec::dense_vector<double> x(3, 0.0);

    itl::pc::identity<mat::dense2D<double>> pc(A);
    itl::basic_iteration<double> iter(b, 100, 1e-10);

    int err = itl::cg(A, x, b, pc, iter);

    REQUIRE(err == 0);
    REQUIRE(iter.iterations() <= 3); // CG converges in at most n steps for nxn

    // Verify A*x ~= b
    auto r = A * x;
    for (std::size_t i = 0; i < 3; ++i) {
        REQUIRE_THAT(r(i), Catch::Matchers::WithinAbs(b(i), 1e-8));
    }
}

TEST_CASE("CG converges with diagonal (Jacobi) PC on tridiagonal", "[itl][cg]") {
    // 1D Laplacian: tridiagonal with 2 on diagonal, -1 on off-diagonals
    const std::size_t n = 10;
    mat::dense2D<double> A(n, n);
    // Zero out the matrix first
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            A(i, j) = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        A(i, i) = 2.0;
        if (i > 0)     A(i, i-1) = -1.0;
        if (i < n - 1) A(i, i+1) = -1.0;
    }

    // b = 1
    vec::dense_vector<double> b(n, 1.0);
    vec::dense_vector<double> x(n, 0.0);

    itl::pc::diagonal<mat::dense2D<double>> pc(A);
    itl::basic_iteration<double> iter(b, 200, 1e-10);

    int err = itl::cg(A, x, b, pc, iter);

    REQUIRE(err == 0);

    // Verify A*x ~= b
    auto Ax = A * x;
    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE_THAT(Ax(i), Catch::Matchers::WithinAbs(b(i), 1e-8));
    }
}

TEST_CASE("basic_iteration reports max_iter exceeded", "[itl][iteration]") {
    vec::dense_vector<double> r0 = {1.0, 1.0};
    itl::basic_iteration<double> iter(r0, 2, 1e-15); // max 2 iterations, very tight tol

    // Drive with a non-converging residual
    int count = 0;
    double fake_resid = 1.0;
    while (!iter.finished(fake_resid)) {
        ++iter;
        fake_resid *= 0.5; // halve each time, but won't reach 1e-15 in 2 steps
        ++count;
    }

    REQUIRE(iter.error_code() == 1); // max_iter exceeded
    REQUIRE(count == 2);
}

TEST_CASE("noisy_iteration prints to ostream", "[itl][iteration]") {
    std::ostringstream oss;
    vec::dense_vector<double> r0 = {3.0, 4.0}; // norm = 5
    itl::noisy_iteration<double> iter(r0, 5, 1e-15, 0.0, oss);

    // Run a few iterations with fake residuals
    iter.finished(5.0); // initial check
    ++iter;
    iter.finished(2.5);
    ++iter;
    iter.finished(1.0);

    std::string output = oss.str();
    REQUIRE(!output.empty());
    // Should contain "iteration" and "resid"
    REQUIRE(output.find("iteration") != std::string::npos);
    REQUIRE(output.find("resid") != std::string::npos);
}

// Issue 949: a negative rho = r^T M^-1 r (an M that is not positive definite)
// stops CG with code 7, where it ran on before.
#include <mtl/mat/compressed2D.hpp>
#include <mtl/mat/inserter.hpp>
namespace {
struct given_diagonal_949 {
    vec::dense_vector<double> d;
    template <typename VecX, typename VecB>
    void solve(VecX& z, const VecB& v) const {
        for (std::size_t i = 0; i < d.size(); ++i) z(i) = v(i) / d(i);
    }
};
mat::compressed2D<double> laplacian_949(std::size_t n) {
    mat::compressed2D<double> A(n, n);
    {
        mat::inserter<mat::compressed2D<double>> ins(A);
        for (std::size_t i = 0; i < n; ++i) {
            ins[i][i] << 4.0;
            if (i > 0)     ins[i][i - 1] << -1.0;
            if (i + 1 < n) ins[i][i + 1] << -1.0;
        }
    }
    return A;
}
} // namespace

TEST_CASE("cg: a preconditioner that is not positive definite returns 7 (issue 949)", "[itl][cg][949]") {
    const std::size_t n = 50;
    const auto A = laplacian_949(n);

    SECTION("M = diag(4, -3, 4, -3, ...) with b = ones: rho < 0 at once") {
        vec::dense_vector<double> b(n, 1.0), x(n, 0.0), d(n);
        for (std::size_t i = 0; i < n; ++i) d(i) = (i % 2 == 0 ? 4.0 : -3.0);
        given_diagonal_949 M{d};
        itl::basic_iteration<double> iter(b, 500, 1e-10);
        REQUIRE(itl::cg(A, x, b, M, iter) == 7);
        CHECK(iter.iterations() == 1);   // counted, then refused before the step
        for (std::size_t i = 0; i < n; ++i) CHECK(x(i) == 0.0);
    }

    SECTION("found at a later step, x as the last valid step left it") {
        // b = e0: r reaches index k at step k; M is a tiny negative at index 4.
        vec::dense_vector<double> b(n, 0.0), d(n, 4.0), x(n, 0.0), y(n, 0.0);
        b(0) = 1.0;
        d(4) = -1e-6;
        given_diagonal_949 M{d};
        itl::basic_iteration<double> iter(b, 500, 1e-12);
        REQUIRE(itl::cg(A, x, b, M, iter) == 7);
        const int k = iter.iterations();
        REQUIRE(k >= 2);
        itl::basic_iteration<double> limit(b, k - 1, 1e-12);
        REQUIRE(itl::cg(A, y, b, M, limit) == 1);
        for (std::size_t i = 0; i < n; ++i) CHECK(x(i) == y(i));
    }

    SECTION("an SPD M, also at 2^+-600, is unaffected") {
        // 2^+-600 needs issue 955's rescaled step; the code-7 check is exercised
        // on the same path there.
        vec::dense_vector<double> b(n, 1.0);
        for (const double s : {1.0, 0x1p300, 0x1p-300, 0x1p600, 0x1p-600}) {
            vec::dense_vector<double> x(n, 0.0), d(n, 4.0 * s);
            given_diagonal_949 M{d};
            itl::basic_iteration<double> iter(b, 500, 1e-10);
            REQUIRE(itl::cg(A, x, b, M, iter) == 0);
        }
    }
}

// Review of #952: the tolerance n u ||r|| ||z|| must neither overflow while
// rho is finite, nor use a finer rounding unit than the accumulator's.
#include <cmath>
#include <tuple>
#include <utility>
#include <mtl/itl/krylov/spd_check.hpp>
namespace {
// M = [[0, 1], [1, 1/2]], indefinite: M^-1 = [[-1/2, 1], [1, 0]].
struct indefinite_2x2_949 {
    template <typename VecX, typename VecB>
    void solve(VecX& z, const VecB& v) const {
        const double v0 = v(0), v1 = v(1);
        z(0) = -0.5 * v0 + v1;
        z(1) = v0;
    }
};
} // namespace

TEST_CASE("cg: code 7 when ||r|| ||z|| overflows but rho does not (issue 949)", "[itl][cg][949]") {
    // A = I, b = 0, x0 = (-2^512, 0): r = (2^512, 0), z = (-2^511, 2^512),
    // rho = -2^1023 is finite; ||r|| ||z|| is not.
    mat::dense2D<double> A = {{1.0, 0.0}, {0.0, 1.0}};
    vec::dense_vector<double> b(2, 0.0), x(2, 0.0);
    x(0) = -0x1p512;
    const indefinite_2x2_949 M;
    itl::basic_iteration<double> iter(0x1p512, 50, 1e-10);
    REQUIRE(itl::cg(A, x, b, M, iter) == 7);
    CHECK(x(0) == -0x1p512);
    CHECK(x(1) == 0.0);
}

// An exact accumulator in the way Universal's quire is one: its limits are
// specialized and is_exact, and epsilon() returns the accumulator, which the
// value type does not convert from. CG and MINRES with a quire accumulator
// failed to compile in dot_rounding_unit (mp-iterative's cg_precision).
namespace {
struct exact_acc_like_quire {};
struct exact_acc_wide_eps {};
} // namespace
template <> struct std::numeric_limits<exact_acc_like_quire> {
    static constexpr bool is_specialized = true;
    static constexpr bool is_exact = true;
    static exact_acc_like_quire epsilon() { return {}; }
};
template <> struct std::numeric_limits<exact_acc_wide_eps> {
    static constexpr bool is_specialized = true;
    static constexpr bool is_exact = true;
    static double epsilon() { return 1e-3; }   // ignored: the sum is exact
};

TEST_CASE("not_positive_definite: an exact accumulator such as a quire", "[itl][949]") {
    namespace d = itl::detail;
    const double u = std::numeric_limits<double>::epsilon();
    CHECK(d::dot_rounding_unit<exact_acc_like_quire, double>() == u);
    CHECK(d::dot_rounding_unit<exact_acc_wide_eps, double>() == u);
    const auto norms = [] { return std::pair{std::sqrt(5.0), std::sqrt(3.0)}; };
    CHECK(d::not_positive_definite<exact_acc_like_quire>(-1.0, 5, norms));
    CHECK_FALSE(d::not_positive_definite<exact_acc_like_quire>(-1e-17, 5, norms));
}

TEST_CASE("not_positive_definite: the tolerance's rounding unit and range (issue 949)", "[itl][949]") {
    namespace d = itl::detail;
    // A dot product of 5 terms of order 1 that rounds to -2^-23: within a
    // float accumulator's rounding, far outside double's.
    const auto norms = [] { return std::pair{std::sqrt(5.0), std::sqrt(3.0)}; };
    CHECK(d::not_positive_definite(-0x1p-23, 5, norms));
    CHECK_FALSE(d::not_positive_definite<float>(-0x1p-23, 5, norms));
    CHECK(d::not_positive_definite<float>(-1.0, 5, norms));     // still found
    CHECK(d::dot_rounding_unit<float, double>() == double(std::numeric_limits<float>::epsilon()));
    CHECK(d::dot_rounding_unit<long double, double>() == std::numeric_limits<double>::epsilon());
    // Norms whose product overflows, around a finite negative d.
    CHECK(d::not_positive_definite(-0x1p1023, 2, [] { return std::pair{0x1p512, 0x1.2p512}; }));
    // Rounding-sized negatives, and positives and NaN, are not a failure.
    CHECK_FALSE(d::not_positive_definite(-1e-17, 5, norms));
    CHECK_FALSE(d::not_positive_definite(1.0, 5, norms));
    CHECK_FALSE(d::not_positive_definite(std::nan(""), 5, norms));
}

// Issue 955: an SPD preconditioner scaled by s leaves CG's iterates unchanged in
// exact arithmetic (alpha scales as s, p as 1/s), but p^T A p scales as 1/s^2
// and left double's range beyond 2^+-512: 0 at 2^600 (a false breakdown, 2),
// inf at 2^-600 (alpha = 0, the limit, 1).
TEST_CASE("cg: a preconditioner scaled beyond 2^+-512 (issue 955)", "[itl][cg][955]") {
    const std::size_t n = 50;
    const auto A = laplacian_949(n);
    vec::dense_vector<double> b(n, 1.0);
    auto solve = [&](double s, vec::dense_vector<double>& x) {
        vec::dense_vector<double> d(n, 4.0 * s);
        given_diagonal_949 M{d};
        itl::basic_iteration<double> iter(b, 500, 1e-10);
        const int code = itl::cg(A, x, b, M, iter);
        return std::pair{code, iter.iterations()};
    };
    vec::dense_vector<double> x1(n, 0.0);
    const auto [c1, it1] = solve(1.0, x1);
    REQUIRE(c1 == 0);
    REQUIRE(it1 == 17);
    for (const double s : {0x1p300, 0x1p-300, 0x1p600, 0x1p-600, 0x1p900, 0x1p-900}) {
        CAPTURE(std::ilogb(s));
        vec::dense_vector<double> x(n, 0.0);
        const auto [c, it] = solve(s, x);
        REQUIRE(c == 0);
        CHECK(it == it1);
        // A power of two scales without rounding, and the rescaled step undoes
        // it exactly: the iterates are those of s = 1, bit for bit.
        for (std::size_t i = 0; i < n; ++i) CHECK(x(i) == x1(i));
    }
}

TEST_CASE("cg: a true p^T A p = 0 is still a breakdown after the rescaling (issue 955)", "[itl][cg][955]") {
    // diag(1, -1) with b = (1, 1) and M = I: p = r = b, p^T A p = 1 - 1 = 0
    // exactly, at every scale of M.
    mat::dense2D<double> A = {{1.0, 0.0}, {0.0, -1.0}};
    for (const double s : {1.0, 0x1p600, 0x1p-600}) {
        vec::dense_vector<double> b(2, 1.0), x(2, 0.0), d(2, s);
        given_diagonal_949 M{d};
        itl::basic_iteration<double> iter(b, 50, 1e-10);
        CHECK(itl::cg(A, x, b, M, iter) == 2);
        CHECK(x(0) == 0.0);
        CHECK(x(1) == 0.0);
    }
}

TEST_CASE("cg: the rescaled step when p reaches the subnormal range (issue 955)", "[itl][cg][955]") {
    // M^-1 = 2^-1000 I: z starts at 2^-1000 and becomes subnormal as the
    // residual falls, and so does p. The rescaling's 2^-e is then 2^1040 and
    // more: as one factor it overflowed to inf (the step went NaN, code 6, in
    // the first form of the fix); scaled per value it is exact.
    struct times_pow2 {
        int k;
        void solve(vec::dense_vector<double>& z, const vec::dense_vector<double>& v) const {
            for (std::size_t i = 0; i < v.size(); ++i) z(i) = std::ldexp(v(i), -k);
        }
    };
    const std::size_t n = 50;
    const auto A = laplacian_949(n);
    vec::dense_vector<double> b(n, 1.0), x(n, 0.0), x1(n, 0.0);
    itl::basic_iteration<double> iter1(b, 500, 1e-10), iter(b, 500, 1e-10);
    REQUIRE(itl::cg(A, x1, b, times_pow2{0}, iter1) == 0);
    REQUIRE(itl::cg(A, x, b, times_pow2{1000}, iter) == 0);
    CHECK(iter.iterations() == iter1.iterations());
    double err = 0.0;
    for (std::size_t i = 0; i < n; ++i) err = std::max(err, std::abs(x(i) - x1(i)));
    CHECK(err < 1e-12);
}

TEST_CASE("cg: the rescaled coefficient when rho / p-hat^T A p-hat leaves the range (issue 958)", "[itl][cg][955][958]") {
    // #967 review, the same in cg: A = [2^-200], M^-1 = 2^900 gives
    // rho = 2^900 and p-hat^T A p-hat = 2^-200, whose quotient 2^1100 is inf,
    // while the coefficient 2^-900 rho / (p-hat^T A p-hat) = 2^200 is not. The
    // mirror case underflowed to 0. One step solves a 1x1 system exactly.
    for (const auto [a, m, want] : {std::tuple{0x1p-200, 0x1p-900, 0x1p200},
                                    std::tuple{0x1p200, 0x1p900, 0x1p-200}}) {
        CAPTURE(std::ilogb(a));
        mat::dense2D<double> A = {{a}};
        vec::dense_vector<double> b(1, 1.0), x(1, 0.0), d(1, m);
        given_diagonal_949 M{d};
        itl::basic_iteration<double> iter(b, 10, 1e-10);
        CHECK(itl::cg(A, x, b, M, iter) == 0);
        CHECK(x(0) == want);
    }
}
