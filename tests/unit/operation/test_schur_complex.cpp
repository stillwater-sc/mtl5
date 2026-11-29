// MTL5 -- Tests for the complex Schur decomposition schur(A), A complex (#650)
//
// A Schur form is not unique, so the tests check its properties: the backward
// error ||A - Q T Q^H|| / ||A||, the unitarity of Q, that T is upper
// triangular, and its diagonal against known eigenvalues. With LAPACK the
// default calls take cgees/zgees and the Accumulator calls the in-house path,
// so both are checked.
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

/// A class-typed real with only the operations the in-house path may use:
/// + - * /, comparisons, and abs and sqrt by ADL, and its numeric_limits.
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
template <typename R>
LC ldc(const std::complex<R>& z) { return {ld(z.real()), ld(z.imag())}; }

template <typename R>
long double eps_of() { return ld(detail::machine_epsilon<R>()); }

struct quality {
    long double backward;   ///< ||A - Q T Q^H||_F / ||A||_F, in units of n eps
    long double unitary;    ///< ||Q^H Q - I||_F, in units of n eps
    bool triangular;        ///< every entry below T's diagonal is exactly zero
};

/// Measured in long double from the factors, normalized by max |a_ij| so that
/// matrices near overflow or underflow can be checked.
template <typename R>
quality check(const mat::dense2D<std::complex<R>>& A, const mat::dense2D<std::complex<R>>& Q,
              const mat::dense2D<std::complex<R>>& T) {
    const std::size_t n = A.num_rows();
    long double amax = 0;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            // The largest part, not the modulus: where long double is double
            // (MSVC, Apple ARM64) the modulus of (0.8 max, 0.8 max) overflows,
            // and dividing by infinity would hide any error (review of #990).
            amax = std::max({amax, std::abs(ldc(A(i, j)).real()), std::abs(ldc(A(i, j)).imag())});
    if (amax == 0) amax = 1;
    long double na = 0, nb = 0, no = 0;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            LC s = 0, o = 0;
            for (std::size_t k = 0; k < n; ++k) {
                LC tq = 0;
                for (std::size_t l = 0; l < n; ++l) tq += (ldc(T(k, l)) / amax) * std::conj(ldc(Q(j, l)));
                s += ldc(Q(i, k)) * tq;
                o += std::conj(ldc(Q(k, i))) * ldc(Q(k, j));
            }
            const LC a = ldc(A(i, j)) / amax;
            nb += std::norm(a - s);
            na += std::norm(a);
            no += std::norm(o - LC(i == j ? 1.0L : 0.0L));
        }
    bool tri = true;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < i; ++j)
            if (!(T(i, j) == std::complex<R>(R(0)))) tri = false;
    const long double un = (n ? n : 1) * eps_of<R>();
    return {na > 0 ? std::sqrt(nb / na) / un : std::sqrt(nb), std::sqrt(no) / un, tri};
}

enum family { dense_random, nonnormal, graded, jordan, cyclic, upper, diagonal, hermitian,
              skew_hermitian, real_entries };
constexpr family all_families[] = {dense_random, nonnormal, graded, jordan, cyclic,
                                   upper, diagonal, hermitian, skew_hermitian, real_entries};

/// Matrix families, n x n, with entries scaled by `scale`.
template <typename R>
mat::dense2D<std::complex<R>> make(family f, std::size_t n, std::mt19937_64& g, double scale = 1.0) {
    using C = std::complex<R>;
    auto u = [&] { return double(g() >> 11) * 0x1.0p-53 - 0.5; };
    std::vector<std::complex<double>> a(n * n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            const std::complex<double> v(u(), u());
            std::complex<double>& e = a[i * n + j];
            switch (f) {
            case dense_random: e = v; break;
            case nonnormal:    e = (j + 1 >= i) ? v * (1.0 + 10.0 * (j > i)) : 0.0; break;
            case graded:       e = v * std::pow(10.0, 0.5 * (double(i) - double(j))); break;
            case jordan:       e = (i == j) ? std::complex<double>(2.0, 1.0) : (j == i + 1 ? 1.0 : 0.0); break;
            case cyclic:       e = (i + 1 == j || (i + 1 == n && j == 0)) ? 1.0 : 0.0; break;
            case upper:        e = (j >= i) ? v : 0.0; break;
            case diagonal:     e = (i == j) ? std::complex<double>(0.25 * double(i % 3), -0.5 * double(i % 2)) : 0.0; break;
            case hermitian:    e = v; break;
            case skew_hermitian: e = v; break;
            case real_entries: e = v.real(); break;
            }
        }
    if (f == hermitian || f == skew_hermitian) {
        const double sg = f == hermitian ? 1.0 : -1.0;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < i; ++j) a[i * n + j] = sg * std::conj(a[j * n + i]);
            a[i * n + i] = f == hermitian ? a[i * n + i].real() : std::complex<double>(0.0, a[i * n + i].imag());
        }
    }
    mat::dense2D<C> A(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            A(i, j) = C(R(a[i * n + j].real() * scale), R(a[i * n + j].imag() * scale));
    return A;
}

template <typename R, typename F>
void check_families(F&& schur_fn, std::size_t nmax, long double bound, double scale = 1.0) {
    std::mt19937_64 g(11);
    for (family f : all_families)
        for (std::size_t n = 1; n <= nmax; ++n) {
            auto A = make<R>(f, n, g, scale);
            auto [Q, T] = schur_fn(A);
            auto q = check(A, Q, T);
            INFO("family " << int(f) << ", n = " << n << ", scale " << scale);
            CHECK(q.backward <= bound);
            CHECK(q.unitary <= bound);
            CHECK(q.triangular);
        }
}

template <typename R>
std::vector<LC> diagonal_of(const mat::dense2D<std::complex<R>>& T) {
    std::vector<LC> e;
    for (std::size_t k = 0; k < T.num_rows(); ++k) e.push_back(ldc(T(k, k)));
    return e;
}

/// The largest distance from an expected eigenvalue to the computed one it is
/// matched with. Each computed eigenvalue is used once, and each expected one
/// takes the nearest unused. No sort: a comparator with a tolerance is not a
/// strict weak ordering (review of #990). Infinity if the counts differ.
long double match_error(const std::vector<LC>& expect, const std::vector<LC>& got) {
    if (expect.size() != got.size()) return std::numeric_limits<long double>::infinity();
    std::vector<bool> used(got.size(), false);
    long double worst = 0;
    for (const LC& e : expect) {
        std::size_t best = got.size();
        long double dist = std::numeric_limits<long double>::infinity();
        for (std::size_t k = 0; k < got.size(); ++k)
            if (!used[k] && std::abs(got[k] - e) < dist) { dist = std::abs(got[k] - e); best = k; }
        if (best == got.size()) return std::numeric_limits<long double>::infinity();   // NaN in got
        used[best] = true;
        worst = std::max(worst, dist);
    }
    return worst;
}

} // namespace

TEST_CASE("complex schur: backward stable across matrix families", "[operation][schur][complex]") {
    auto def = [](const auto& A) { return schur(A); };
    check_families<double>(def, 16, 10);
    check_families<float>(def, 16, 10);
    check_families<long double>(def, 16, 10);
}

TEST_CASE("complex schur: the in-house path, through an Accumulator", "[operation][schur][complex]") {
    // A non-void Accumulator takes the in-house path even where LAPACK is
    // available, so with LAPACK this covers what the default call does not.
    auto inhouse_d = [](const auto& A) { return schur<std::complex<double>>(A); };
    auto inhouse_f = [](const auto& A) { return schur<std::complex<float>>(A); };
    check_families<double>(inhouse_d, 16, 10);
    check_families<float>(inhouse_f, 16, 10);
}

TEST_CASE("complex schur: entries near overflow and underflow", "[operation][schur][complex]") {
    auto inhouse = [](const auto& A) { return schur<std::complex<double>>(A); };
    auto def = [](const auto& A) { return schur(A); };
    for (double scale : {1e200, 1e-200, 1e300}) {
        check_families<double>(inhouse, 10, 10, scale);
        check_families<double>(def, 10, 10, scale);
    }
}

// std::complex<class_double>: the generic path, with only + - * /,
// comparisons, abs and sqrt of the real type. The Hessenberg reduction takes
// std::abs of a std::complex<R>, which libc++ implements with std::hypot, and
// std::hypot has no overload for a user-defined R. libstdc++'s generic
// std::abs uses abs and sqrt of R, so the case runs there.
#if defined(__GLIBCXX__)
TEST_CASE("complex schur: a class-typed real part", "[operation][schur][complex]") {
    auto def = [](const auto& A) { return schur(A); };
    check_families<class_double>(def, 12, 10);
}
#endif

TEST_CASE("complex schur: the diagonal holds the eigenvalues", "[operation][schur][complex]") {
    using C = std::complex<double>;
    std::mt19937_64 g(3);
    auto u = [&] { return double(g() >> 11) * 0x1.0p-53 - 0.5; };
    for (std::size_t n : {2u, 5u, 9u, 14u}) {
        // A = U (D + N) U^H: U unitary (a Hessenberg Q of a random matrix), D
        // diagonal with known, well-separated eigenvalues, N strictly upper.
        mat::dense2D<C> R0(n, n), M(n, n);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) R0(i, j) = C(u(), u());
        vec::dense_vector<C> tau;
        hessenberg_factor(R0, tau);
        auto U = hessenberg_extract_Q(R0, tau);
        std::vector<LC> expect;
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) {
                if (i == j) {
                    const C lam(double(i) - 0.5 * double(n), 0.75 * double(i % 3) - 0.6);
                    M(i, j) = lam;
                    expect.push_back(LC(lam.real(), lam.imag()));
                } else {
                    M(i, j) = j > i ? C(u(), u()) : C(0.0);
                }
            }
        mat::dense2D<C> A(n, n);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) {
                C s(0.0);
                for (std::size_t k = 0; k < n; ++k)
                    for (std::size_t l = 0; l < n; ++l) s += U(i, k) * M(k, l) * std::conj(U(j, l));
                A(i, j) = s;
            }
        for (bool inhouse : {false, true}) {
            auto [Q, T] = inhouse ? schur<C>(A) : schur(A);
            INFO("n = " << n << (inhouse ? ", in-house" : ""));
            CHECK(match_error(expect, diagonal_of(T)) <= 1e-12L);
        }
    }

    // The cyclic shift: eigenvalues exp(2 pi i k / n).
    for (std::size_t n : {3u, 8u}) {
        mat::dense2D<C> A(n, n);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) A(i, j) = (j == (i + 1) % n) ? C(1.0) : C(0.0);
        std::vector<LC> expect;
        for (std::size_t k = 0; k < n; ++k)
            expect.push_back(std::polar(1.0L, 2.0L * std::numbers::pi_v<long double> * k / n));
        CHECK(match_error(expect, diagonal_of(schur<C>(A).T)) <= 1e-13L);
    }
}

TEST_CASE("complex schur: agrees with the real Schur form of a real matrix", "[operation][schur][complex]") {
    // A real matrix as complex: the diagonal of the complex T holds the
    // eigenvalues the real T's blocks hold, complex pairs included.
    using C = std::complex<double>;
    std::mt19937_64 g(17);
    const std::size_t n = 10;
    mat::dense2D<double> A(n, n);
    mat::dense2D<C> Ac(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            A(i, j) = double(g() >> 11) * 0x1.0p-53 - 0.5;
            Ac(i, j) = A(i, j);
        }
    auto [Qr, Tr] = schur(A);
    auto real_eigs = diagonal_of(rsf2csf(Qr, Tr).T);
    for (bool inhouse : {false, true}) {
        CHECK(match_error(real_eigs, diagonal_of(inhouse ? schur<C>(Ac).T : schur(Ac).T)) <= 1e-12L);
    }
}

TEST_CASE("complex schur: 0x0, 1x1, 2x2 and zero matrices", "[operation][schur][complex]") {
    using C = std::complex<double>;
    for (bool inhouse : {false, true}) {
        auto sch = [&](const mat::dense2D<C>& A) { return inhouse ? schur<C>(A) : schur(A); };
        auto e = sch(mat::dense2D<C>(0, 0));
        CHECK(e.Q.num_rows() == 0);
        CHECK(e.T.num_rows() == 0);

        mat::dense2D<C> A1(1, 1);
        A1(0, 0) = C(2.0, -3.0);
        auto [Q1, T1] = sch(A1);
        CHECK(std::abs(std::abs(Q1(0, 0)) - 1.0) <= 1e-15);
        CHECK(std::abs(T1(0, 0) - C(2.0, -3.0)) <= 1e-15);

        // [0 1; -1 0] has eigenvalues +-i.
        mat::dense2D<C> A2(2, 2);
        A2(0, 0) = 0.0; A2(0, 1) = 1.0; A2(1, 0) = -1.0; A2(1, 1) = 0.0;
        auto [Q2, T2] = sch(A2);
        auto q = check(A2, Q2, T2);
        CHECK(q.backward <= 10);
        CHECK(q.triangular);
        CHECK(match_error({LC(0, -1), LC(0, 1)}, diagonal_of(T2)) <= 1e-15L);

        mat::dense2D<C> Z(4, 4);
        for (std::size_t i = 0; i < 4; ++i)
            for (std::size_t j = 0; j < 4; ++j) Z(i, j) = 0.0;
        auto [Qz, Tz] = sch(Z);
        auto qz = check(Z, Qz, Tz);
        CHECK(qz.unitary <= 10);
        for (std::size_t i = 0; i < 4; ++i)
            for (std::size_t j = 0; j < 4; ++j) CHECK(Tz(i, j) == C(0.0));
    }
}

TEST_CASE("complex schur: column-major input and errors", "[operation][schur][complex]") {
    using C = std::complex<double>;
    std::mt19937_64 g(23);
    const std::size_t n = 7;
    mat::dense2D<C, mat::parameters<tag::col_major>> A(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            A(i, j) = C(double(g() >> 11) * 0x1.0p-53 - 0.5, double(g() >> 11) * 0x1.0p-53 - 0.5);
    mat::dense2D<C> Arow(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) Arow(i, j) = A(i, j);
    for (bool inhouse : {false, true}) {
        auto [Q, T] = inhouse ? schur<C>(A) : schur(A);
        auto q = check(Arow, Q, T);
        CHECK(q.backward <= 10);
        CHECK(q.unitary <= 10);
        CHECK(q.triangular);
    }

    REQUIRE_THROWS_AS(schur(mat::dense2D<C>(2, 3)), std::invalid_argument);
    mat::dense2D<C> Bad(2, 2);
    Bad(0, 0) = 1.0; Bad(0, 1) = 0.0; Bad(1, 1) = 1.0;
    Bad(1, 0) = C(0.0, std::numeric_limits<double>::quiet_NaN());
    REQUIRE_THROWS_AS(schur(Bad), std::invalid_argument);
    REQUIRE_THROWS_AS(schur<C>(Bad), std::invalid_argument);
    Bad(1, 0) = C(std::numeric_limits<double>::infinity(), 0.0);
    REQUIRE_THROWS_AS(schur(Bad), std::invalid_argument);
}

TEST_CASE("complex schur: the helpers", "[operation][schur][complex]") {
    using C = std::complex<double>;
    // Smith's division does not overflow where |y|^2 would.
    const C x(1e300, 1e300), y(2e300, 1e300);
    const C q = detail::ladiv(x, y);
    CHECK(std::abs(q - C(0.6, 0.2)) <= 1e-15);
    // Parts near max: Smith's denominator c + d (d/c) would overflow without
    // the scaling by 1/4 (review of #990).
    const double M = std::numeric_limits<double>::max();
    CHECK(std::abs(detail::ladiv(C(0.1 * M, 0.0), C(0.8 * M, 0.8 * M)) - C(0.0625, -0.0625)) <= 1e-17);
    CHECK(std::abs(detail::ladiv(C(0.8 * M, -0.8 * M), C(0.9 * M, 0.9 * M)) - C(0.0, -8.0 / 9.0)) <= 1e-15);
    // A large numerator over a small divisor: a + b e would overflow unscaled.
    const C big = detail::ladiv(C(0.8 * M, 0.8 * M), C(2.0, 2.0));
    CHECK(std::abs(big.real() / (0.4 * M) - 1.0) <= 1e-15);
    CHECK(std::abs(big.imag()) / M <= 1e-15);
    // A quotient beyond the range still overflows.
    CHECK(std::isinf(detail::ladiv(C(0.8 * M, 0.8 * M), C(0.5, 0.0)).real()));
    // The principal square root, including the negative real axis.
    CHECK(std::abs(detail::csqrt(C(-4.0, 0.0)) - C(0.0, 2.0)) <= 1e-15);
    CHECK(std::abs(detail::csqrt(C(-4.0, -0.0)) - C(0.0, 2.0)) <= 1e-15);
    CHECK(std::abs(detail::csqrt(C(3.0, 4.0)) - C(2.0, 1.0)) <= 1e-15);
    CHECK(std::abs(detail::csqrt(C(-3.0, -4.0)) - C(1.0, -2.0)) <= 1e-15);
    // larfg2: G^H [alpha; x] = [beta; 0] with beta real.
    C alpha(0.3, -0.4), xx(0.5, 0.2);
    const C a0 = alpha, x0 = xx;
    const C tau = detail::larfg2(alpha, xx, 0.0);
    const C v = xx;
    // G^H = I - conj(tau) [1; v] [1; v]^H
    const C dot = a0 + std::conj(v) * x0;
    const C r0 = a0 - std::conj(tau) * dot;
    const C r1 = x0 - std::conj(tau) * v * dot;
    CHECK(std::abs(r1) <= 1e-15);
    CHECK(std::abs(r0 - alpha) <= 1e-15);
    CHECK(alpha.imag() == 0.0);
    CHECK(std::abs(std::abs(alpha.real()) - std::sqrt(0.25 + 0.29)) <= 1e-15);   // |[alpha; x]|
}

TEST_CASE("complex schur: shifts and phases that rounded to zero (review of #990)",
          "[operation][schur][complex]") {
    using C = std::complex<double>;
    const double d = std::numeric_limits<double>::denorm_min();
    auto finite = [](const mat::dense2D<C>& M) {
        for (std::size_t i = 0; i < M.num_rows(); ++i)
            for (std::size_t j = 0; j < M.num_cols(); ++j)
                if (!std::isfinite(M(i, j).real()) || !std::isfinite(M(i, j).imag())) return false;
        return true;
    };
    // Wilkinson's shift takes csqrt(i d): halving d + |i d| rounded to 0, and
    // the shift divided by it. Eigenvalues 1 +- sqrt(i d).
    mat::dense2D<C> A(2, 2);
    A(0, 0) = 1.0; A(0, 1) = C(0.0, d); A(1, 0) = 1.0; A(1, 1) = 1.0;
    // The late start at m = 1: 1 - t1 rounded to 0, and 0 / |0| was NaN.
    const double e = std::ldexp(1.0, -106);
    mat::dense2D<C> B(3, 3);
    const double b[3][3] = {{1, 1, 0}, {e, 1, e}, {0, 1, 1}};
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j) B(i, j) = b[i][j];

    for (const auto* M : {&A, &B}) {
        INFO("n = " << M->num_rows());
        // The in-house path: finite factors, backward stable.
        auto [Q, T] = schur<C>(*M);
        CHECK(finite(Q));
        CHECK(finite(T));
        auto q = check(*M, Q, T);
        CHECK(q.backward <= 10);
        CHECK(q.unitary <= 10);
        CHECK(q.triangular);
        // The default path. With LAPACK it is zgees, whose zlahqr has the same
        // two roundings; OpenBLAS's does not converge on one of these, and
        // schur then throws rather than returning NaN.
        try {
            auto [Qd, Td] = schur(*M);
            CHECK(finite(Qd));
            CHECK(finite(Td));
            CHECK(check(*M, Qd, Td).backward <= 10);
        } catch (const std::runtime_error&) {
#ifndef MTL5_HAS_LAPACK
            FAIL("the in-house path threw");
#endif
        }
    }
    // The square root of a subnormal is far from zero.
    const C r = detail::csqrt(C(0.0, d));
    CHECK(r.real() > 0.0);
    CHECK(std::abs(r * r - C(0.0, d)) <= 4 * d);
}

TEST_CASE("complex schur: entries whose modulus overflows (review of #990)", "[operation][schur][complex]") {
    // Each part is finite but |a| = 0.8 sqrt(2) max is not. LAPACK gees scales
    // by that modulus and lost the entry; the copy is scaled by a power of two
    // first, as the in-house path's is.
    using C = std::complex<double>;
    const double M = std::numeric_limits<double>::max();
    for (bool inhouse : {false, true}) {
        INFO((inhouse ? "in-house" : "default"));
        mat::dense2D<C> A1(1, 1);
        A1(0, 0) = C(0.8 * M, 0.8 * M);
        auto [Q1, T1] = inhouse ? schur<C>(A1) : schur(A1);
        CHECK(T1(0, 0) == C(0.8 * M, 0.8 * M));
        CHECK(std::abs(std::abs(Q1(0, 0)) - 1.0) <= 1e-15);

        // Diagonal entries whose modulus overflows, coupled by O(1) entries,
        // so that T (close to A) is representable.
        mat::dense2D<C> A(3, 3);
        const C dg[3] = {C(0.8 * M, 0.8 * M), C(0.5 * M, -0.7 * M), C(-0.6 * M, 0.6 * M)};
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j) A(i, j) = i == j ? dg[i] : C(1.0, -0.5);
        auto [Q, T] = inhouse ? schur<C>(A) : schur(A);
        auto q = check(A, Q, T);
        CHECK(q.backward <= 10);
        CHECK(q.unitary <= 10);
        CHECK(q.triangular);
    }
}
