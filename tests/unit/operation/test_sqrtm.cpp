// MTL5 -- Tests for the principal matrix square root sqrtm() (#650, phase 3)
//
// The residual ||X X - A|| / ||A||, that X's eigenvalues have positive real
// parts (the principal root), closed forms, and the errors.
#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>
#include <vector>
#include <mtl/mtl.hpp>
#include <mtl5_test/limits_of.hpp>

using namespace mtl;

namespace {

struct class_double {
    double v = 0.0;
    class_double() = default;
    constexpr class_double(double d) : v(d) {}
    friend class_double operator+(class_double a, class_double b) { return a.v + b.v; }
    friend class_double operator-(class_double a, class_double b) { return a.v - b.v; }
    friend class_double operator*(class_double a, class_double b) { return a.v * b.v; }
    friend class_double operator/(class_double a, class_double b) { return a.v / b.v; }
    friend class_double operator-(class_double a) { return -a.v; }
    class_double& operator+=(class_double o) { v += o.v; return *this; }
    class_double& operator-=(class_double o) { v -= o.v; return *this; }
    class_double& operator*=(class_double o) { v *= o.v; return *this; }
    class_double& operator/=(class_double o) { v /= o.v; return *this; }
    friend bool operator==(class_double a, class_double b) { return a.v == b.v; }
    friend auto operator<=>(class_double a, class_double b) { return a.v <=> b.v; }
    friend class_double sqrt(class_double a) { return std::sqrt(a.v); }
    friend class_double abs(class_double a) { return std::abs(a.v); }
};
} // namespace

template <> class std::numeric_limits<class_double> : public mtl5_test::limits_of<class_double, double> {};

namespace {

using LC = std::complex<long double>;
long double ld(float x) { return x; }
long double ld(double x) { return x; }
long double ld(long double x) { return x; }
long double ld(class_double x) { return x.v; }
template <typename R> LC lc(const R& x) { return {ld(x), 0.0L}; }
template <typename R> LC lc(const std::complex<R>& z) { return {ld(z.real()), ld(z.imag())}; }

template <typename T> struct real_of { using type = T; };
template <typename R> struct real_of<std::complex<R>> { using type = R; };
template <typename T> long double eps_of() { return ld(detail::machine_epsilon<typename real_of<T>::type>()); }

/// ||X X - A||_F / (||X||_F^2), in units of n eps: the residual of a computed
/// square root, relative to the size its rounding errors scale with (Higham
/// 2008, (6.13)).
template <typename T>
long double residual(const mat::dense2D<T>& A, const mat::dense2D<T>& X) {
    const std::size_t n = A.num_rows();
    long double nr = 0, nx = 0;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            LC s = 0;
            for (std::size_t k = 0; k < n; ++k) s += lc(X(i, k)) * lc(X(k, j));
            nr += std::norm(s - lc(A(i, j)));
            nx += std::norm(lc(X(i, j)));
        }
    if (nx == 0) return std::sqrt(nr);
    return std::sqrt(nr) / nx / ((n ? n : 1) * eps_of<T>());
}

/// The smallest real part among X's eigenvalues, from a complex Schur form
/// computed in double: positive for the principal root.
template <typename T>
double min_real_eigenvalue(const mat::dense2D<T>& X) {
    const std::size_t n = X.num_rows();
    mat::dense2D<std::complex<double>> Xc(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            const LC z = lc(X(i, j));
            Xc(i, j) = std::complex<double>(double(z.real()), double(z.imag()));
        }
    auto [Q, Tm] = schur<std::complex<double>>(Xc);
    double m = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; ++i) m = std::min(m, Tm(i, i).real());
    return m;
}

/// A matrix with the eigenvalues `lam` (real, or complex pairs as 2x2 blocks
/// [a b; -b a]) in a random orthogonal basis, plus a strictly upper part of
/// size `upper`, so that it is nonnormal.
template <typename T>
mat::dense2D<T> with_spectrum(std::size_t n, std::mt19937_64& g, double upper, bool pairs) {
    auto u = [&] { return double(g() >> 11) * 0x1.0p-53 - 0.5; };
    mat::dense2D<double> D(n, n), R0(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            D(i, j) = j > i ? upper * u() : 0.0;
            R0(i, j) = u();
        }
    for (std::size_t i = 0; i < n; ++i) D(i, i) = 0.5 + 2.0 * double(i) / double(n);
    if (pairs)
        for (std::size_t i = 0; i + 1 < n; i += 3) {
            D(i, i + 1) = 1.5; D(i + 1, i) = -1.5; D(i + 1, i + 1) = D(i, i);
        }
    vec::dense_vector<double> tau;
    hessenberg_factor(R0, tau);
    auto Q = hessenberg_extract_Q(R0, tau);
    mat::dense2D<T> A(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            double s = 0;
            for (std::size_t k = 0; k < n; ++k)
                for (std::size_t l = 0; l < n; ++l) s += Q(i, k) * D(k, l) * Q(j, l);
            A(i, j) = T(s);
        }
    return A;
}

} // namespace

TEST_CASE("sqrtm: residual and principal root, real matrices", "[operation][sqrtm]") {
    std::mt19937_64 g(41);
    for (bool pairs : {false, true})
        for (double upper : {0.0, 1.0, 10.0})
            for (std::size_t n : {1u, 2u, 3u, 5u, 8u, 13u}) {
                INFO("n = " << n << ", upper " << upper << (pairs ? ", complex pairs" : ""));
                auto A = with_spectrum<double>(n, g, upper, pairs);
                for (bool inhouse : {false, true}) {
                    auto X = inhouse ? sqrtm<double>(A) : sqrtm(A);
                    CHECK(residual(A, X) <= 10);
                    CHECK(min_real_eigenvalue(X) > 0.0);
                }
                auto Af = with_spectrum<float>(n, g, upper, pairs);
                CHECK(residual(Af, sqrtm(Af)) <= 10);
                auto Al = with_spectrum<long double>(n, g, upper, pairs);
                CHECK(residual(Al, sqrtm(Al)) <= 10);
                auto Au = with_spectrum<class_double>(n, g, upper, pairs);
                CHECK(residual(Au, sqrtm(Au)) <= 10);
            }
}

TEST_CASE("sqrtm: complex matrices", "[operation][sqrtm]") {
    using C = std::complex<double>;
    std::mt19937_64 g(43);
    auto u = [&] { return double(g() >> 11) * 0x1.0p-53 - 0.5; };
    for (std::size_t n : {1u, 2u, 4u, 7u, 12u}) {
        mat::dense2D<C> A(n, n);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) A(i, j) = C(u(), u()) + (i == j ? C(2.0, 0.5) : C(0.0));
        for (bool inhouse : {false, true}) {
            INFO("n = " << n << (inhouse ? ", in-house" : ""));
            auto X = inhouse ? sqrtm<C>(A) : sqrtm(A);
            CHECK(residual(A, X) <= 10);
            CHECK(min_real_eigenvalue(X) > 0.0);
        }
    }
    // A real matrix with negative eigenvalues, passed as complex: diag(-4, -9)
    // has the principal root diag(2i, 3i).
    mat::dense2D<C> N(2, 2);
    N(0, 0) = -4.0; N(0, 1) = 0.0; N(1, 0) = 0.0; N(1, 1) = -9.0;
    // Exactly on the negative real axis: the complex path rejects it as well.
    REQUIRE_THROWS_AS(sqrtm(N), std::domain_error);
    N(0, 0) = C(-4.0, 1e-300); N(1, 1) = C(-9.0, 1e-300);
    auto Xn = sqrtm(N);
    CHECK(std::abs(Xn(0, 0) - C(0.0, 2.0)) <= 1e-15);
    CHECK(std::abs(Xn(1, 1) - C(0.0, 3.0)) <= 1e-15);
}

TEST_CASE("sqrtm: closed forms", "[operation][sqrtm]") {
    // Upper triangular [4 1; 0 9]: [2 1/5; 0 3].
    mat::dense2D<double> A(2, 2);
    A(0, 0) = 4.0; A(0, 1) = 1.0; A(1, 0) = 0.0; A(1, 1) = 9.0;
    auto X = sqrtm(A);
    CHECK(std::abs(X(0, 0) - 2.0) <= 1e-15);
    CHECK(std::abs(X(0, 1) - 0.2) <= 1e-15);
    CHECK(std::abs(X(1, 0)) <= 1e-15);
    CHECK(std::abs(X(1, 1) - 3.0) <= 1e-15);

    // A rotation by theta (|theta| < pi): the principal root is the rotation
    // by theta / 2, real although the eigenvalues are complex.
    for (double theta : {0.3, 1.5, 3.0, -2.5}) {
        mat::dense2D<double> Rt(2, 2);
        Rt(0, 0) = std::cos(theta); Rt(0, 1) = -std::sin(theta);
        Rt(1, 0) = std::sin(theta); Rt(1, 1) = std::cos(theta);
        for (bool inhouse : {false, true}) {
            auto H = inhouse ? sqrtm<double>(Rt) : sqrtm(Rt);
            INFO("theta " << theta << (inhouse ? " in-house" : ""));
            CHECK(std::abs(H(0, 0) - std::cos(theta / 2)) <= 1e-15);
            CHECK(std::abs(H(0, 1) + std::sin(theta / 2)) <= 1e-15);
            CHECK(std::abs(H(1, 0) - std::sin(theta / 2)) <= 1e-15);
            CHECK(std::abs(H(1, 1) - std::cos(theta / 2)) <= 1e-15);
        }
    }

    // The identity and a positive diagonal.
    mat::dense2D<double> D(3, 3);
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j) D(i, j) = i == j ? double((i + 1) * (i + 1)) : 0.0;
    auto Xd = sqrtm(D);
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j) CHECK(std::abs(Xd(i, j) - (i == j ? double(i + 1) : 0.0)) <= 1e-15);

    // The block formula for a = 0 (pure imaginary pair) and a < 0: [a b; c a].
    for (double a : {0.0, -0.7, 0.4}) {
        mat::dense2D<double> B(2, 2);
        B(0, 0) = a; B(0, 1) = 2.0; B(1, 0) = -0.5; B(1, 1) = a;
        CHECK(residual(B, sqrtm(B)) <= 10);
        CHECK(min_real_eigenvalue(sqrtm(B)) > 0.0);
    }
}

TEST_CASE("sqrtm: errors and empty", "[operation][sqrtm]") {
    CHECK(sqrtm(mat::dense2D<double>(0, 0)).num_rows() == 0);
    REQUIRE_THROWS_AS(sqrtm(mat::dense2D<double>(2, 3)), std::invalid_argument);
    mat::dense2D<double> A(2, 2);
    A(0, 0) = 1.0; A(0, 1) = 0.0; A(1, 0) = 0.0; A(1, 1) = std::numeric_limits<double>::quiet_NaN();
    REQUIRE_THROWS_AS(sqrtm(A), std::invalid_argument);
    // A negative and a zero eigenvalue: no principal square root.
    A(1, 1) = -1.0;
    REQUIRE_THROWS_AS(sqrtm(A), std::domain_error);
    REQUIRE_THROWS_AS(sqrtm<double>(A), std::domain_error);
    A(1, 1) = 0.0;
    REQUIRE_THROWS_AS(sqrtm(A), std::domain_error);
    mat::dense2D<std::complex<double>> Z(1, 1);
    Z(0, 0) = 0.0;
    REQUIRE_THROWS_AS(sqrtm(Z), std::domain_error);
}

TEST_CASE("sqrtm: a block near the overflow threshold, and a small exact pivot", "[operation][sqrtm]") {
    using M = mat::dense2D<double>;
    // A 2x2 block near the overflow threshold: |z| + a would overflow, the
    // root 1e154 sqrt(1 + 0.1 i) as a real block does not.
    {
        M A(2, 2);
        A(0, 0) = 1e308; A(0, 1) = 1e307; A(1, 0) = -1e307; A(1, 1) = 1e308;
        const auto X = sqrtm(A);
        const auto r = std::sqrt(std::complex<double>(1.0, 0.1));
        CHECK(std::abs(X(0, 0) / (1e154 * r.real()) - 1.0) <= 1e-14);
        CHECK(std::abs(X(1, 1) / (1e154 * r.real()) - 1.0) <= 1e-14);
        CHECK(std::abs(X(0, 1) / (1e154 * r.imag()) - 1.0) <= 1e-14);
        CHECK(std::abs(X(1, 0) / (-1e154 * r.imag()) - 1.0) <= 1e-14);
    }
    // A small pivot that is exact: r_11 + r_22 = 2e-20, below eps times the
    // first block's root. Only the two blocks it couples set its threshold.
    {
        M A(3, 3);
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j) A(i, j) = 0.0;
        A(0, 0) = 1.0; A(1, 1) = 1e-40; A(2, 2) = 1e-40; A(1, 2) = 1.0;
        const auto X = sqrtm(A);
        CHECK(std::abs(X(1, 2) / 5e19 - 1.0) <= 1e-14);
        CHECK(std::abs((X(1, 1) * X(1, 2) + X(1, 2) * X(2, 2)) - 1.0) <= 1e-14);
    }
    // A small pivot from a nonnormal block, with well separated eigenvalues
    // 1 +- i and 1: the pivot is about 1e-11 against block entries of about
    // 5e11. The coupling is zero, and so is the root's.
    {
        M A(3, 3);
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j) A(i, j) = 0.0;
        A(0, 0) = 1.0; A(0, 1) = 1e12; A(1, 0) = -1e-12; A(1, 1) = 1.0; A(2, 2) = 1.0;
        const auto X = sqrtm(A);
        const auto r = std::sqrt(std::complex<double>(1.0, 1.0));
        CHECK(std::abs(X(0, 0) / r.real() - 1.0) <= 1e-12);
        CHECK(std::abs(X(2, 2) - 1.0) <= 1e-15);
        CHECK(X(0, 2) == 0.0);
        CHECK(X(1, 2) == 0.0);
    }
}

TEST_CASE("sqrtm: a 2x2 block near the overflow and underflow thresholds", "[operation][sqrtm]") {
    namespace si = detail::sqrtm_impl;
    // [s s; -s s] = s (1 +- i): the root is sqrt(s) times the root of [1 1; -1 1].
    const auto r = std::sqrt(std::complex<double>(1.0, 1.0));
    for (const double s : {1.5e308, std::numeric_limits<double>::max(), 1.0, 1e-300}) {
        double x[2][2];
        si::sqrt_block2(s, s, -s, x);
        const double q = std::sqrt(s);
        CHECK(std::abs(x[0][0] / (q * r.real()) - 1.0) <= 1e-15);
        CHECK(std::abs(x[1][1] / (q * r.real()) - 1.0) <= 1e-15);
        CHECK(std::abs(x[0][1] / (q * r.imag()) - 1.0) <= 1e-15);
        CHECK(std::abs(x[1][0] / (-q * r.imag()) - 1.0) <= 1e-15);
    }
    // [0 d; -d 0] for the smallest subnormal d = 2^-1074: eigenvalues +- i d,
    // root sqrt(d) (1 + i) / sqrt(2) = 2^-537.5 (1 + i).
    {
        const double d = std::numeric_limits<double>::denorm_min();
        double x[2][2];
        si::sqrt_block2(0.0, d, -d, x);
        const double e = std::ldexp(1.0, -537) / std::numbers::sqrt2;
        CHECK(std::abs(x[0][0] / e - 1.0) <= 1e-15);
        CHECK(std::abs(x[0][1] / e - 1.0) <= 1e-15);
        CHECK(std::abs(x[1][0] / -e - 1.0) <= 1e-15);
    }
    // Mixed scale, [0 1e308; -1e-308 0]: mu = 1, and the root is
    // [r 1e308/(2r); -1e-308/(2r) r] with r = 1/sqrt(2). Scaling b and c
    // with the block's largest entry would flush c to zero.
    {
        double x[2][2];
        si::sqrt_block2(0.0, 1e308, -1e-308, x);
        const double h = 1.0 / std::numbers::sqrt2;
        CHECK(std::abs(x[0][0] / h - 1.0) <= 1e-15);
        CHECK(std::abs(x[1][1] / h - 1.0) <= 1e-15);
        CHECK(std::abs(x[0][1] / (1e308 * h) - 1.0) <= 1e-15);
        CHECK(std::abs(x[1][0] / (-1e-308 * h) - 1.0) <= 1e-14);
    }
    // Mixed scale with a < 0, [-1e308 1; -1e-308 -1e308]: mu = 1e-154 is far
    // below |a|, alpha = mu / (2 sqrt|a|) = 5e-309, and the root is about
    // [5e-309 1e308; -1 5e-309].
    {
        double x[2][2];
        si::sqrt_block2(-1e308, 1.0, -1e-308, x);
        const double al = 1e-154 / (2.0 * 1e154);
        CHECK(std::abs(x[0][0] / al - 1.0) <= 1e-13);
        CHECK(std::abs(x[0][1] / (1.0 / (2.0 * al)) - 1.0) <= 1e-13);
        CHECK(std::abs(x[1][0] / (-1e-308 / (2.0 * al)) - 1.0) <= 1e-13);
    }
    // A complex 1x1 s (1 + i), whose modulus overflows.
    {
        mat::dense2D<std::complex<double>> Z(1, 1);
        Z(0, 0) = std::complex<double>(1.5e308, 1.5e308);
        const auto X = sqrtm(Z);
        const double q = std::sqrt(1.5e308);
        CHECK(std::abs(X(0, 0).real() / (q * r.real()) - 1.0) <= 1e-14);
        CHECK(std::abs(X(0, 0).imag() / (q * r.imag()) - 1.0) <= 1e-14);
    }
    // Through sqrtm, near the overflow threshold.
    {
        mat::dense2D<double> A(2, 2);
        A(0, 0) = 1.5e308; A(0, 1) = 1.5e308; A(1, 0) = -1.5e308; A(1, 1) = 1.5e308;
        const auto X = sqrtm(A);
        const double q = std::sqrt(1.5e308);
        CHECK(std::abs(X(0, 0) / (q * r.real()) - 1.0) <= 1e-14);
        CHECK(std::abs(X(0, 1) / (q * r.imag()) - 1.0) <= 1e-14);
    }
}

TEST_CASE("sqrtm: an eigenvalue beyond the overflow threshold", "[operation][sqrtm]") {
    // [s s/2; s/2 s] for s = 1.5e308 has the eigenvalue 1.5 s = 2.25e308: finite
    // entries, an infinite Schur diagonal. An error, not a hang or an infinity.
    const double s = 1.5e308;
    mat::dense2D<std::complex<double>> Z(2, 2);
    Z(0, 0) = s; Z(0, 1) = s / 2; Z(1, 0) = s / 2; Z(1, 1) = s;
    CHECK_THROWS_AS(sqrtm(Z), std::overflow_error);
    CHECK_THROWS_AS(logm(Z), std::overflow_error);
    mat::dense2D<double> A(2, 2);
    A(0, 0) = s; A(0, 1) = s / 2; A(1, 0) = s / 2; A(1, 1) = s;
    CHECK_THROWS_AS(sqrtm(A), std::overflow_error);
    CHECK_THROWS_AS(logm(A), std::overflow_error);
    // csqrt of an infinite part returns, with a non-finite root.
    const auto w = detail::csqrt(std::complex<double>(std::numeric_limits<double>::infinity(), 0.0));
    CHECK(!(w.real() - w.real() == 0.0));
}
