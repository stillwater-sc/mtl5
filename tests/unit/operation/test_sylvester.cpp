// MTL5 -- Tests for the Sylvester solvers sylvester_triangular() and sylvester() (#650)
//
// Each test builds C from a known X0, solves, and checks the residual
// ||A X + sgn X B - C|| relative to (||A|| + ||B||) ||X|| + ||C||, which a
// backward stable solver keeps at a small multiple of eps. Where A and -sgn B
// are well separated the forward error against X0 is checked as well. With
// LAPACK the default float/double calls take trsyl and the Accumulator calls
// the in-house path, so both are checked.
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <complex>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <mtl/mtl.hpp>
#include <mtl5_test/limits_of.hpp>

using namespace mtl;

namespace {

/// A class-typed real with only the operations the solvers may use: + - * /,
/// comparisons, and abs and sqrt by ADL, and its numeric_limits (#838).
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

// Every MTL5 element type has numeric_limits (#838).
template <> class std::numeric_limits<class_double> : public mtl5_test::limits_of<class_double, double> {};

namespace {

/// A double with a narrow range, to model binary16 or a posit without their
/// libraries: results beyond 2^MaxExp become infinite (Saturate = false) or
/// saturate at 2^MaxExp (Saturate = true, as a posit does at maxpos), and
/// results below 2^MinExp flush to zero. Precision stays double's.
template <int MaxExp, int MinExp, bool Saturate>
struct ranged {
    static constexpr double pow2(int e) {
        double x = 1.0;
        for (; e > 0; --e) x *= 2.0;
        for (; e < 0; ++e) x *= 0.5;
        return x;
    }
    static constexpr double hi = pow2(MaxExp), lo = pow2(MinExp);
    static constexpr double clamp(double d) {
        const double a = d < 0 ? -d : d;
        if (a > hi) return Saturate ? (d < 0 ? -hi : hi) : (d < 0 ? -std::numeric_limits<double>::infinity()
                                                                   : std::numeric_limits<double>::infinity());
        if (a < lo) return 0.0;
        return d;
    }
    double v = 0.0;
    ranged() = default;
    constexpr ranged(double d) : v(clamp(d)) {}
    friend ranged operator+(ranged a, ranged b) { return a.v + b.v; }
    friend ranged operator-(ranged a, ranged b) { return a.v - b.v; }
    friend ranged operator*(ranged a, ranged b) { return a.v * b.v; }
    friend ranged operator/(ranged a, ranged b) { return a.v / b.v; }
    friend ranged operator-(ranged a) { return -a.v; }
    ranged& operator+=(ranged o) { return *this = *this + o; }
    ranged& operator-=(ranged o) { return *this = *this - o; }
    ranged& operator*=(ranged o) { return *this = *this * o; }
    ranged& operator/=(ranged o) { return *this = *this / o; }
    friend bool operator==(ranged a, ranged b) { return a.v == b.v; }
    friend auto operator<=>(ranged a, ranged b) { return a.v <=> b.v; }
    friend ranged sqrt(ranged a) { return std::sqrt(a.v); }
    friend ranged abs(ranged a) { return std::abs(a.v); }
};
using half_like  = ranged<16, -24, false>;   // binary16's range: max ~ 2^16, smallest subnormal 2^-24
using posit_like = ranged<40, -40, true>;    // saturates at maxpos = 2^40
} // namespace

template <int MaxExp, int MinExp, bool Saturate>
class std::numeric_limits<ranged<MaxExp, MinExp, Saturate>>
    : public mtl5_test::limits_of<ranged<MaxExp, MinExp, Saturate>, double> {
    using T = ranged<MaxExp, MinExp, Saturate>;

public:
    static constexpr bool has_infinity = !Saturate;
    static constexpr T max() noexcept { return T(T::hi); }
    static constexpr T lowest() noexcept { return T(-T::hi); }
    static constexpr T min() noexcept { return T(T::lo); }
    static constexpr T denorm_min() noexcept { return T(T::lo); }
    // binary16's epsilon for both: it sets only the thresholds here.
    static constexpr T epsilon() noexcept { return T(0x1p-10); }
};

namespace {
static_assert(Scalar<class_double>);   // a class type, with its own numeric_limits (#838)

long double ld(float x) { return x; }
long double ld(double x) { return x; }
long double ld(long double x) { return x; }
long double ld(class_double x) { return x.v; }
template <typename R>
std::complex<long double> ldc(const std::complex<R>& z) { return {ld(z.real()), ld(z.imag())}; }
template <typename T>
std::complex<long double> ldc(const T& x) { return {ld(x), 0.0L}; }

template <typename T>
long double eps_of() {
    return ld(detail::machine_epsilon<magnitude_t<T>>());
}

template <typename T>
mat::dense2D<T> random_matrix(std::size_t m, std::size_t n, std::mt19937_64& g) {
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    mat::dense2D<T> A(m, n);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            if constexpr (is_complex_v<T>) A(i, j) = T(u(g), u(g));
            else                           A(i, j) = T(u(g));
        }
    return A;
}

/// The real Schur factor T of a random matrix shifted by `shift` on the
/// diagonal, so that the spectra of A and -sgn B can be kept apart.
template <typename T>
mat::dense2D<T> quasi_triangular(std::size_t n, double shift, std::mt19937_64& g) {
    auto A = random_matrix<T>(n, n, g);
    for (std::size_t i = 0; i < n; ++i) A(i, i) = A(i, i) + T(shift);
    return schur(A).T;
}

/// m x n product A X + sgn X B, in the element type.
template <typename T>
mat::dense2D<T> apply(const mat::dense2D<T>& A, const mat::dense2D<T>& B, const mat::dense2D<T>& X,
                      sylvester_sign sign) {
    const std::size_t m = X.num_rows(), n = X.num_cols();
    mat::dense2D<T> C(m, n);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            T s(0);
            for (std::size_t k = 0; k < m; ++k) s += A(i, k) * X(k, j);
            T t(0);
            for (std::size_t k = 0; k < n; ++k) t += X(i, k) * B(k, j);
            C(i, j) = sign == sylvester_sign::plus ? s + t : s - t;
        }
    return C;
}

template <typename T>
long double fro(const mat::dense2D<T>& A) {
    long double s = 0;
    for (std::size_t i = 0; i < A.num_rows(); ++i)
        for (std::size_t j = 0; j < A.num_cols(); ++j) s += std::norm(ldc(A(i, j)));
    return std::sqrt(s);
}

/// ||A X + sgn X B - C||_F / ((||A||_F + ||B||_F) ||X||_F + ||C||_F), in eps,
/// formed in long double.
template <typename T>
long double residual(const mat::dense2D<T>& A, const mat::dense2D<T>& B, const mat::dense2D<T>& C,
                     const mat::dense2D<T>& X, sylvester_sign sign) {
    const std::size_t m = X.num_rows(), n = X.num_cols();
    const long double sg = sign == sylvester_sign::plus ? 1.0L : -1.0L;
    long double r = 0;
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            std::complex<long double> s = -ldc(C(i, j));
            for (std::size_t k = 0; k < m; ++k) s += ldc(A(i, k)) * ldc(X(k, j));
            for (std::size_t k = 0; k < n; ++k) s += sg * ldc(X(i, k)) * ldc(B(k, j));
            r += std::norm(s);
        }
    const long double d = (fro(A) + fro(B)) * fro(X) + fro(C);
    return d == 0 ? 0 : std::sqrt(r) / d / eps_of<T>();
}

template <typename T>
long double forward(const mat::dense2D<T>& X, const mat::dense2D<T>& X0) {
    long double r = 0;
    for (std::size_t i = 0; i < X.num_rows(); ++i)
        for (std::size_t j = 0; j < X.num_cols(); ++j) r += std::norm(ldc(X(i, j)) - ldc(X0(i, j)));
    return std::sqrt(r) / fro(X0);
}

/// Solve quasi-triangular systems of every size pairing up to 7 x 7, with and
/// without an Accumulator. A's eigenvalues sit near +3 and -sgn B's near -3,
/// so the problem is well conditioned and X0 is recovered.
template <typename T, typename Accumulator>
void check_triangular_family(std::uint64_t seed) {
    std::mt19937_64 g(seed);
    long double worst = 0;
    int blocks2 = 0;
    for (auto sign : {sylvester_sign::plus, sylvester_sign::minus})
        for (std::size_t m = 1; m <= 7; ++m)
            for (std::size_t n = 1; n <= 7; ++n) {
                auto A = quasi_triangular<T>(m, 3.0, g);
                auto B = quasi_triangular<T>(n, sign == sylvester_sign::plus ? 3.0 : -3.0, g);
                for (std::size_t k = 0; k + 1 < m; ++k) blocks2 += !(A(k + 1, k) == T(0));
                auto X0 = random_matrix<T>(m, n, g);
                auto C  = apply(A, B, X0, sign);
                auto [X, perturbed] = sylvester_triangular<Accumulator>(A, B, C, sign);
                INFO("m " << m << ", n " << n << ", sign " << int(sign));
                CHECK_FALSE(perturbed);
                const long double res = residual(A, B, C, X, sign);
                CHECK(res <= 10.0L * (m + n));
                CHECK(forward(X, X0) <= 1e3L * (m + n) * eps_of<T>());
                if (res > worst) worst = res;
            }
    CHECK(blocks2 > 10);   // the 2x2 block cases were exercised
    INFO("worst residual " << worst << " eps");
    CHECK(worst <= 20.0L);
}

} // namespace

TEST_CASE("sylvester_triangular: real quasi-triangular A and B", "[operation][sylvester]") {
    check_triangular_family<float, void>(1);
    check_triangular_family<double, void>(2);
    check_triangular_family<long double, void>(3);
    check_triangular_family<double, double>(4);           // in-house path with LAPACK
    check_triangular_family<float, double>(5);            // wider accumulator
    check_triangular_family<class_double, void>(6);          // a class type
}

TEST_CASE("sylvester_triangular: every 1x1/2x2 block pairing", "[operation][sylvester]") {
    // 1x1 blocks, and 2x2 blocks holding complex pairs: in LAPACK's standard
    // form (equal diagonal) and not (A2n, B2n, eigenvalues 2 +- i sqrt(7) and
    // -1 +- i sqrt(2)), which trsyl and the in-house path both accept.
    const mat::dense2D<double> A2{{1.0, 4.0}, {-1.0, 1.0}};
    const mat::dense2D<double> B2{{-2.0, 0.5}, {-3.0, -2.0}};
    const mat::dense2D<double> A2n{{1.0, 4.0}, {-2.0, 3.0}};
    const mat::dense2D<double> B2n{{0.0, 1.0}, {-3.0, -2.0}};
    const mat::dense2D<double> A1{{4.0}};
    const mat::dense2D<double> B1{{0.5}};
    std::mt19937_64 g(7);
    for (const auto* A : {&A1, &A2, &A2n})
        for (const auto* B : {&B1, &B2, &B2n}) {
            auto X0 = random_matrix<double>(A->num_rows(), B->num_rows(), g);
            auto C  = apply(*A, *B, X0, sylvester_sign::plus);
            for (bool inhouse : {false, true}) {
                auto [X, perturbed] = inhouse ? sylvester_triangular<double>(*A, *B, C)
                                              : sylvester_triangular(*A, *B, C);
                INFO(A->num_rows() << "x" << B->num_rows() << (inhouse ? " in-house" : ""));
                CHECK_FALSE(perturbed);
                CHECK(residual(*A, *B, C, X, sylvester_sign::plus) <= 10.0L);
                CHECK(forward(X, X0) <= 1e-14L);
            }
        }
}

TEST_CASE("sylvester_triangular: complex upper triangular A and B", "[operation][sylvester]") {
    using C = std::complex<double>;
    std::mt19937_64 g(8);
    for (auto sign : {sylvester_sign::plus, sylvester_sign::minus})
        for (std::size_t m : {1u, 4u, 9u})
            for (std::size_t n : {1u, 5u, 8u}) {
                // rsf2csf's triangular factors of shifted real matrices.
                auto Ar = random_matrix<double>(m, m, g);
                auto Br = random_matrix<double>(n, n, g);
                for (std::size_t i = 0; i < m; ++i) Ar(i, i) += 3.0;
                for (std::size_t i = 0; i < n; ++i) Br(i, i) += sign == sylvester_sign::plus ? 3.0 : -3.0;
                auto [QA, TA] = schur(Ar);
                auto [QB, TB] = schur(Br);
                auto A = rsf2csf(QA, TA).T;
                auto B = rsf2csf(QB, TB).T;
                auto X0 = random_matrix<C>(m, n, g);
                auto Cm = apply(A, B, X0, sign);
                for (bool inhouse : {false, true}) {
                    auto [X, perturbed] = inhouse ? sylvester_triangular<C>(A, B, Cm, sign)
                                                  : sylvester_triangular(A, B, Cm, sign);
                    INFO("m " << m << ", n " << n << (inhouse ? " in-house" : ""));
                    CHECK_FALSE(perturbed);
                    CHECK(residual(A, B, Cm, X, sign) <= 10.0L * (m + n));
                    CHECK(forward(X, X0) <= 1e-12L);
                }
            }
}

TEST_CASE("sylvester_triangular: singular and nearly singular equations", "[operation][sylvester]") {
    // A and -B share the eigenvalue 1: A X + X B = C has no unique solution.
    const mat::dense2D<double> A{{1.0, 2.0}, {0.0, 3.0}};
    const mat::dense2D<double> B{{-1.0, 1.0}, {0.0, 5.0}};
    const mat::dense2D<double> C{{1.0, 1.0}, {1.0, 1.0}};
    for (bool inhouse : {false, true}) {
        auto [X, perturbed] = inhouse ? sylvester_triangular<double>(A, B, C) : sylvester_triangular(A, B, C);
        INFO((inhouse ? "in-house" : "default"));
        CHECK(perturbed);
        for (std::size_t i = 0; i < 2; ++i)
            for (std::size_t j = 0; j < 2; ++j) CHECK(std::isfinite(X(i, j)));
    }
    // The same A with sylvester_sign::minus and B = A: A X - X A = C.
    for (bool inhouse : {false, true}) {
        auto r = inhouse ? sylvester_triangular<double>(A, A, C, sylvester_sign::minus)
                         : sylvester_triangular(A, A, C, sylvester_sign::minus);
        CHECK(r.perturbed);
    }
    // A 2x2 block of A (eigenvalues +-i) against one of -B (also +-i).
    const mat::dense2D<double> Ac{{0.0, 1.0}, {-1.0, 0.0}};
    auto r = sylvester_triangular<double>(Ac, Ac, C, sylvester_sign::minus);
    CHECK(r.perturbed);
    // Well apart: no flag.
    CHECK_FALSE(sylvester_triangular<double>(A, A, C).perturbed);
}

TEST_CASE("sylvester_triangular: shapes and errors", "[operation][sylvester]") {
    const mat::dense2D<double> A{{1.0, 2.0}, {0.0, 3.0}};
    auto empty = sylvester_triangular(A, mat::dense2D<double>(0, 0), mat::dense2D<double>(2, 0));
    CHECK(empty.X.num_rows() == 2);
    CHECK(empty.X.num_cols() == 0);
    auto empty2 = sylvester_triangular(mat::dense2D<double>(0, 0), A, mat::dense2D<double>(0, 2));
    CHECK(empty2.X.num_rows() == 0);

    // Column-major input.
    mat::dense2D<double, mat::parameters<tag::col_major>> Acm(2, 2), Ccm(2, 3);
    mat::dense2D<double> Bm{{2.0, 1.0, 0.0}, {0.0, 1.0, 1.0}, {0.0, -1.0, 1.0}};
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 2; ++j) Acm(i, j) = A(i, j);
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 3; ++j) Ccm(i, j) = double(i + 2 * j + 1);
    auto [X, perturbed] = sylvester_triangular(Acm, Bm, Ccm);
    CHECK_FALSE(perturbed);
    mat::dense2D<double> Ar(A), Cr(2, 3);
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 3; ++j) Cr(i, j) = Ccm(i, j);
    CHECK(residual(Ar, Bm, Cr, X, sylvester_sign::plus) <= 10.0L);

    const mat::dense2D<double> lower{{1.0, 0.0, 0.0}, {1.0, 1.0, 0.0}, {1.0, 1.0, 1.0}};
    const mat::dense2D<double> adjacent{{1.0, 1.0, 1.0}, {1.0, 1.0, 1.0}, {0.0, 1.0, 1.0}};
    const mat::dense2D<double> I3{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
    const mat::dense2D<double> C3(3, 3);
    REQUIRE_THROWS_AS(sylvester_triangular(lower, I3, C3), std::invalid_argument);
    REQUIRE_THROWS_AS(sylvester_triangular(I3, adjacent, C3), std::invalid_argument);
    REQUIRE_THROWS_AS(sylvester_triangular(I3, I3, mat::dense2D<double>(3, 2)), std::invalid_argument);
    REQUIRE_THROWS_AS(sylvester_triangular(mat::dense2D<double>(2, 3), I3, C3), std::invalid_argument);
    mat::dense2D<double> Cnan(3, 3), Ainf(I3);
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j) Cnan(i, j) = 1.0;
    Cnan(1, 2) = std::numeric_limits<double>::quiet_NaN();
    Ainf(0, 2) = std::numeric_limits<double>::infinity();
    REQUIRE_THROWS_AS(sylvester_triangular(I3, I3, Cnan), std::invalid_argument);
    REQUIRE_THROWS_AS(sylvester_triangular_scaled(I3, I3, Cnan), std::invalid_argument);
    REQUIRE_THROWS_AS(sylvester_triangular(Ainf, I3, C3), std::invalid_argument);
}

TEST_CASE("sylvester: general real A and B (Bartels-Stewart)", "[operation][sylvester]") {
    std::mt19937_64 g(9);
    for (auto sign : {sylvester_sign::plus, sylvester_sign::minus})
        for (std::size_t m : {1u, 3u, 8u})
            for (std::size_t n : {2u, 6u, 11u}) {
                auto A = random_matrix<double>(m, m, g);
                auto B = random_matrix<double>(n, n, g);
                for (std::size_t i = 0; i < m; ++i) A(i, i) += 3.0;
                for (std::size_t i = 0; i < n; ++i) B(i, i) += sign == sylvester_sign::plus ? 3.0 : -3.0;
                auto X0 = random_matrix<double>(m, n, g);
                auto C  = apply(A, B, X0, sign);
                for (bool inhouse : {false, true}) {
                    auto [X, perturbed] = inhouse ? sylvester<double>(A, B, C, sign) : sylvester(A, B, C, sign);
                    INFO("m " << m << ", n " << n << ", sign " << int(sign) << (inhouse ? " in-house" : ""));
                    CHECK_FALSE(perturbed);
                    CHECK(residual(A, B, C, X, sign) <= 10.0L * (m + n));
                    CHECK(forward(X, X0) <= 1e-12L);
                }
            }

    // Generic element types: float and a class type.
    for (std::size_t n : {3u, 7u}) {
        auto Af = random_matrix<float>(n, n, g);
        auto Bf = random_matrix<float>(n, n, g);
        for (std::size_t i = 0; i < n; ++i) { Af(i, i) += 3.0f; Bf(i, i) += 3.0f; }
        auto Xf = random_matrix<float>(n, n, g);
        auto Cf = apply(Af, Bf, Xf, sylvester_sign::plus);
        CHECK(residual(Af, Bf, Cf, sylvester(Af, Bf, Cf).X, sylvester_sign::plus) <= 10.0L * n);

        mat::dense2D<class_double> Au(n, n), Bu(n, n), Xu(n, n);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) {
                Au(i, j) = class_double(double(Af(i, j)));
                Bu(i, j) = class_double(double(Bf(i, j)));
                Xu(i, j) = class_double(double(Xf(i, j)));
            }
        auto Cu = apply(Au, Bu, Xu, sylvester_sign::plus);
        auto [X, perturbed] = sylvester(Au, Bu, Cu);
        CHECK_FALSE(perturbed);
        CHECK(residual(Au, Bu, Cu, X, sylvester_sign::plus) <= 10.0L * n);
        CHECK(forward(X, Xu) <= 1e-12L);
    }

    REQUIRE_THROWS_AS(sylvester(mat::dense2D<double>(2, 3), mat::dense2D<double>(2, 2),
                                mat::dense2D<double>(2, 2)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(sylvester(mat::dense2D<double>(2, 2), mat::dense2D<double>(2, 2),
                                mat::dense2D<double>(3, 2)),
                      std::invalid_argument);
    auto e = sylvester(mat::dense2D<double>(0, 0), mat::dense2D<double>(2, 2), mat::dense2D<double>(0, 2));
    CHECK(e.X.num_rows() == 0);
}

TEST_CASE("sylvester: general complex A and B (Bartels-Stewart)", "[operation][sylvester]") {
    // Complex A and B reduce to the complex Schur form, and the transforms
    // use Q^H (#650).
    using C = std::complex<double>;
    std::mt19937_64 g(19);
    for (auto sign : {sylvester_sign::plus, sylvester_sign::minus})
        for (std::size_t m : {1u, 4u, 9u})
            for (std::size_t n : {2u, 7u}) {
                auto A = random_matrix<C>(m, m, g);
                auto B = random_matrix<C>(n, n, g);
                for (std::size_t i = 0; i < m; ++i) A(i, i) += C(3.0, 1.0);
                for (std::size_t i = 0; i < n; ++i) B(i, i) += sign == sylvester_sign::plus ? C(3.0, -1.0) : C(-3.0, 1.0);
                auto X0 = random_matrix<C>(m, n, g);
                auto Cm = apply(A, B, X0, sign);
                for (bool inhouse : {false, true}) {
                    auto [X, perturbed] = inhouse ? sylvester<C>(A, B, Cm, sign) : sylvester(A, B, Cm, sign);
                    INFO("m " << m << ", n " << n << ", sign " << int(sign) << (inhouse ? " in-house" : ""));
                    CHECK_FALSE(perturbed);
                    CHECK(residual(A, B, Cm, X, sign) <= 10.0L * (m + n));
                    CHECK(forward(X, X0) <= 1e-12L);
                }
            }
}

TEST_CASE("sylvester: a back-transformed X that overflows (review of #990)", "[operation][sylvester]") {
    // A = [0 1/2; 1/2 0], B = [0], C = (0.6 max, 0): X = A^-1 C = (0, 1.2 max).
    // In the Schur basis both entries of Y are about 0.85 max, so
    // sylvester_triangular accepts Y; X itself is out of range.
    const double M = std::numeric_limits<double>::max();
    auto run = [&](auto one) {
        using T = decltype(one);
        mat::dense2D<T> A(2, 2), B(1, 1), C(2, 1);
        A(0, 0) = T(0.0); A(0, 1) = T(0.5); A(1, 0) = T(0.5); A(1, 1) = T(0.0);
        B(0, 0) = T(0.0);
        C(0, 0) = T(0.6 * M); C(1, 0) = T(0.0);
        REQUIRE_THROWS_AS(sylvester(A, B, C), std::overflow_error);
        REQUIRE_THROWS_AS(sylvester<T>(A, B, C), std::overflow_error);
    };
    run(double(1));
    run(std::complex<double>(1));

    // The converse: X = ((0.8 max, 0.8 max), 0) is representable, although the
    // modulus of its first entry is not, so it is returned, not rejected.
    using Cx = std::complex<double>;
    mat::dense2D<Cx> A(2, 2), B(1, 1), C(2, 1);
    A(0, 0) = 0.0; A(0, 1) = 0.25; A(1, 0) = 0.25; A(1, 1) = 0.0;
    B(0, 0) = 0.5;
    C(0, 0) = Cx(0.4 * M, 0.4 * M); C(1, 0) = Cx(0.2 * M, 0.2 * M);
    for (bool inhouse : {false, true}) {
        INFO((inhouse ? "in-house" : "default"));
        auto [X, perturbed] = inhouse ? sylvester<Cx>(A, B, C) : sylvester(A, B, C);
        CHECK_FALSE(perturbed);
        CHECK(std::abs(X(0, 0).real() / (0.8 * M) - 1.0) <= 1e-14);
        CHECK(std::abs(X(0, 0).imag() / (0.8 * M) - 1.0) <= 1e-14);
        CHECK(std::abs(X(1, 0).real()) / M <= 1e-14);
        CHECK(std::abs(X(1, 0).imag()) / M <= 1e-14);
    }

    // A coefficient whose modulus overflows: the singularity threshold is taken
    // part-wise, so it stays finite (review of #990). X = C / A = 0.0625 (1 - i).
    mat::dense2D<Cx> Ao(1, 1), Bo(1, 1), Co(1, 1);
    Ao(0, 0) = Cx(0.8 * M, 0.8 * M); Bo(0, 0) = 0.0; Co(0, 0) = 0.1 * M;
    for (bool inhouse : {false, true}) {
        INFO((inhouse ? "in-house" : "default"));
        auto [Xo, po] = inhouse ? sylvester<Cx>(Ao, Bo, Co) : sylvester(Ao, Bo, Co);
        CHECK_FALSE(po);
        CHECK(std::abs(Xo(0, 0) - Cx(0.0625, -0.0625)) <= 1e-16);
    }

    // A large right-hand side over a small coefficient: X = (0.8M, 0.8M) / (2, 2)
    // = (0.4M, 0), representable, through the block solver's division.
    mat::dense2D<Cx> As(1, 1), Bs(1, 1), Cs(1, 1);
    As(0, 0) = Cx(2.0, 2.0); Bs(0, 0) = 0.0; Cs(0, 0) = Cx(0.8 * M, 0.8 * M);
    for (bool inhouse : {false, true}) {
        INFO((inhouse ? "in-house" : "default"));
        auto [Xs, ps] = inhouse ? sylvester<Cx>(As, Bs, Cs) : sylvester(As, Bs, Cs);
        CHECK_FALSE(ps);
        CHECK(std::abs(Xs(0, 0).real() / (0.4 * M) - 1.0) <= 1e-15);
        CHECK(std::abs(Xs(0, 0).imag()) / M <= 1e-15);
    }

    // The same through sylvester_triangular, where LAPACK trsyl scales the
    // solve: X = C / A = (0.8 max, 0.8 max), whose scaled modulus exceeds
    // max * scale although each part fits.
    mat::dense2D<Cx> At(1, 1), Bt(1, 1), Ct(1, 1);
    At(0, 0) = 1e-20; Bt(0, 0) = 0.0;
    Ct(0, 0) = Cx(0.8 * M * 1e-20, 0.8 * M * 1e-20);
    for (bool inhouse : {false, true}) {
        INFO((inhouse ? "in-house" : "default"));
        auto [Xt, pt] = inhouse ? sylvester_triangular<Cx>(At, Bt, Ct) : sylvester_triangular(At, Bt, Ct);
        CHECK_FALSE(pt);
        CHECK(std::abs(Xt(0, 0).real() / (0.8 * M) - 1.0) <= 1e-14);
        CHECK(std::abs(Xt(0, 0).imag() / (0.8 * M) - 1.0) <= 1e-14);
    }
}

TEST_CASE("sylvester: a large finite C or Y whose X is representable (issue 991)", "[operation][sylvester]") {
    const double M = std::numeric_limits<double>::max();
    using Cx = std::complex<double>;
    auto close = [](double x, double ref) { return std::abs(x / ref - 1.0) <= 1e-14; };

    // A = [0 1; 1 0], B = [3], C = (0.8 M, 0.8 M): X = C / 4. Q_A is a 45 degree
    // rotation, so Q_A^T C has an entry of sqrt(2) 0.8 M, which overflowed and
    // was reported as "C has a NaN or infinite entry".
    auto repro = [&](auto one) {
        using T = decltype(one);
        mat::dense2D<T> A(2, 2), B(1, 1), C(2, 1);
        A(0, 0) = T(0.0); A(0, 1) = T(1.0); A(1, 0) = T(1.0); A(1, 1) = T(0.0);
        B(0, 0) = T(3.0);
        C(0, 0) = T(0.8 * M) * one; C(1, 0) = T(0.8 * M) * one;
        for (bool inhouse : {false, true}) {
            INFO((inhouse ? "in-house" : "default"));
            auto [X, perturbed] = inhouse ? sylvester<T>(A, B, C) : sylvester(A, B, C);
            CHECK_FALSE(perturbed);
            for (std::size_t i = 0; i < 2; ++i) {
                if constexpr (std::is_same_v<T, Cx>) {
                    CHECK(close(X(i, 0).real(), 0.2 * M));
                    CHECK(close(X(i, 0).imag(), 0.2 * M));
                } else {
                    CHECK(close(X(i, 0), 0.2 * M));
                }
            }
        }
    };
    SECTION("C overflows in the Schur basis: double") { repro(1.0); }
    SECTION("C overflows in the Schur basis: complex") { repro(Cx(1.0, 1.0)); }  // parts 0.8 M

    // A small C whose Y overflows: A = 1e-20 [0 1; 1 0], B = [2e-20],
    // X = (0.8 M, 0.8 M), C = 3e-20 X. Y = Q_A^T X has an entry of
    // sqrt(2) 0.8 M, which sylvester_triangular reports as a solution too large
    // to represent, although X is not.
    auto big_y = [&](auto one) {
        using T = decltype(one);
        mat::dense2D<T> A(2, 2), B(1, 1), C(2, 1);
        A(0, 0) = T(0.0); A(0, 1) = T(1e-20); A(1, 0) = T(1e-20); A(1, 1) = T(0.0);
        B(0, 0) = T(2e-20);
        C(0, 0) = T(3e-20 * 0.8 * M) * one; C(1, 0) = C(0, 0);
        for (bool inhouse : {false, true}) {
            INFO((inhouse ? "in-house" : "default"));
            auto [X, perturbed] = inhouse ? sylvester<T>(A, B, C) : sylvester(A, B, C);
            CHECK_FALSE(perturbed);
            for (std::size_t i = 0; i < 2; ++i) {
                if constexpr (std::is_same_v<T, Cx>) {
                    CHECK(close(X(i, 0).real(), 0.8 * M));
                    CHECK(close(X(i, 0).imag(), 0.8 * M));
                } else {
                    CHECK(close(X(i, 0), 0.8 * M));
                }
            }
        }
    };
    SECTION("Y overflows, X does not: double") { big_y(1.0); }
    SECTION("Y overflows, X does not: complex") { big_y(Cx(1.0, 1.0)); }

    // Y overflows, and the solve's own products T_A(k, j) Y(j) overflow too:
    // the Schur form of A has diagonal 2, 4 and superdiagonal 32, and
    // X = (-17 c / 4, -15 c / 4) fits (review of the fix for issue 991).
    SECTION("the triangular solve's products overflow") {
        const double c = std::ldexp(7.0, 1019);
        auto run = [&](auto one) {
            using T = decltype(one);
            mat::dense2D<T> A(2, 2), B(1, 1), C(2, 1);
            A(0, 0) = T(-13.0); A(0, 1) = T(15.0); A(1, 0) = T(-17.0); A(1, 1) = T(19.0);
            B(0, 0) = T(0.0);
            C(0, 0) = T(-c) * one; C(1, 0) = T(c) * one;
            for (bool inhouse : {false, true}) {
                INFO((inhouse ? "in-house" : "default"));
                auto [X, perturbed] = inhouse ? sylvester<T>(A, B, C) : sylvester(A, B, C);
                CHECK_FALSE(perturbed);
                const T x0[2] = {T(-17.0 * (c / 4)) * one, T(-15.0 * (c / 4)) * one};
                for (std::size_t i = 0; i < 2; ++i) {
                    if constexpr (std::is_same_v<T, Cx>) {
                        CHECK(close(X(i, 0).real(), x0[i].real()));
                        CHECK(close(X(i, 0).imag(), x0[i].imag()));
                    } else {
                        CHECK(close(X(i, 0), x0[i]));
                    }
                }
            }
        };
        run(1.0);
        run(Cx(1.0, 1.0));
    }

    // A coefficient at the largest finite value is valid input: its Schur form
    // is itself, and X = C / A = 0.5 (review of the fix for issue 991).
    SECTION("a Schur form at the largest finite value") {
        auto at_max = [&](auto one) {
            using T = decltype(one);
            mat::dense2D<T> A(1, 1), B(1, 1), C(1, 1);
            A(0, 0) = T(M); B(0, 0) = T(0.0); C(0, 0) = T(M / 2);
            for (bool inhouse : {false, true}) {
                INFO((inhouse ? "in-house" : "default"));
                auto [X, perturbed] = inhouse ? sylvester<T>(A, B, C) : sylvester(A, B, C);
                CHECK_FALSE(perturbed);
                CHECK(X(0, 0) == T(0.5));
            }
        };
        at_max(1.0);
        at_max(Cx(1.0));
    }

    // Y and X both fit, but a partial sum of X = Q_A Y overflows: A's
    // eigenvectors are far from the axes and the sum cancels at the last term.
    // A = 2^-64 S for a symmetric S, B = [5 2^-64], so C = (A + B) X stays small.
    SECTION("a partial sum of the back-transform overflows") {
        const double S[3][3] = {{1.6151707329497378, -0.85233437219153241, 1.1156085849981328},
                                {-0.85233437219153241, -0.70452892276268764, -0.68173761990305926},
                                {1.1156085849981328, -0.68173761990305926, -0.25546416494086999}};
        const double x0[3] = {0.98507798141877168 * M, -0.66654454833540544 * M, -0.82012775601717547 * M};
        mat::dense2D<double> A(3, 3), B(1, 1), C(3, 1);
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j) A(i, j) = std::ldexp(S[i][j], -64);
        B(0, 0) = std::ldexp(5.0, -64);
        for (std::size_t i = 0; i < 3; ++i) {
            double c = B(0, 0) * x0[i];
            for (std::size_t j = 0; j < 3; ++j) c += A(i, j) * x0[j];
            C(i, 0) = c;
        }
        for (bool inhouse : {false, true}) {
            INFO((inhouse ? "in-house" : "default"));
            auto [X, perturbed] = inhouse ? sylvester<double>(A, B, C) : sylvester(A, B, C);
            CHECK_FALSE(perturbed);
            for (std::size_t i = 0; i < 3; ++i) CHECK(std::abs(X(i, 0) / x0[i] - 1.0) <= 1e-13);
        }
    }
}

TEST_CASE("sylvester: each error names its cause (issue 991)", "[operation][sylvester]") {
    using Catch::Matchers::ContainsSubstring;
    const double M   = std::numeric_limits<double>::max();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    auto run = [&](auto one) {
        using T = decltype(one);
        mat::dense2D<T> A(2, 2), B(1, 1), C(2, 1);
        A(0, 0) = T(2.0); A(0, 1) = T(1.0); A(1, 0) = T(0.0); A(1, 1) = T(3.0);
        B(0, 0) = T(1.0);
        C(0, 0) = T(1.0); C(1, 0) = T(1.0);
        for (bool inhouse : {false, true}) {
            INFO((inhouse ? "in-house" : "default"));
            auto solve = [&](const auto& a, const auto& b, const auto& c) {
                return inhouse ? sylvester<T>(a, b, c) : sylvester(a, b, c);
            };
            {
                auto Cn = C; Cn(1, 0) = T(nan);
                CHECK_THROWS_WITH(solve(A, B, Cn), ContainsSubstring("mtl::sylvester: C has a NaN or infinite entry"));
                CHECK_THROWS_AS(solve(A, B, Cn), std::invalid_argument);
            }
            {
                auto An = A; An(0, 1) = T(inf);
                CHECK_THROWS_WITH(solve(An, B, C), ContainsSubstring("mtl::sylvester: A has a NaN or infinite entry"));
            }
            {
                auto Bn = B; Bn(0, 0) = T(-inf);
                CHECK_THROWS_WITH(solve(A, Bn, C), ContainsSubstring("mtl::sylvester: B has a NaN or infinite entry"));
            }
            {
                // Finite entries of 0.9 M, but the eigenvalue 1.8 M of
                // [0.9 M 0.9 M; 0.9 M 0.9 M] is beyond the range.
                mat::dense2D<T> Ah(2, 2);
                for (std::size_t i = 0; i < 2; ++i)
                    for (std::size_t j = 0; j < 2; ++j) Ah(i, j) = T(0.9 * M);
                CHECK_THROWS_WITH(solve(Ah, B, C), ContainsSubstring("mtl::sylvester: the Schur form of A"));
                CHECK_THROWS_AS(solve(Ah, B, C), std::overflow_error);
                mat::dense2D<T> Ct(1, 2);
                Ct(0, 0) = T(1.0); Ct(0, 1) = T(1.0);
                CHECK_THROWS_WITH(solve(B, Ah, Ct), ContainsSubstring("mtl::sylvester: the Schur form of B"));
            }
            {
                // X = A^-1 C = (0, 1.2 M) with A = [0 1/2; 1/2 0], B = [0]:
                // the solution itself is out of range.
                mat::dense2D<T> Ao(2, 2), Bo(1, 1), Co(2, 1);
                Ao(0, 0) = T(0.0); Ao(0, 1) = T(0.5); Ao(1, 0) = T(0.5); Ao(1, 1) = T(0.0);
                Bo(0, 0) = T(0.0);
                Co(0, 0) = T(0.6 * M); Co(1, 0) = T(0.0);
                CHECK_THROWS_WITH(solve(Ao, Bo, Co), ContainsSubstring("mtl::sylvester: the solution is too large"));
            }
        }
    };
    run(1.0);
    run(std::complex<double>(1.0));
}

TEST_CASE("sylvester: ordinary input takes no scaling step (issue 991)", "[operation][sylvester]") {
    // Bit for bit the Bartels-Stewart steps without any scaling.
    std::mt19937_64 g(991);
    auto check = [&](auto one) {
        using T = decltype(one);
        for (std::size_t m : {1u, 4u, 9u})
            for (std::size_t n : {2u, 7u}) {
                auto A = random_matrix<T>(m, m, g);
                auto B = random_matrix<T>(n, n, g);
                for (std::size_t i = 0; i < m; ++i) A(i, i) += T(3.0);
                for (std::size_t i = 0; i < n; ++i) B(i, i) += T(3.0);
                auto C = random_matrix<T>(m, n, g);
                for (std::size_t i = 0; i < m; ++i)
                    for (std::size_t j = 0; j < n; ++j) C(i, j) = C(i, j) * T(1e300);
                auto ct = [](const mat::dense2D<T>& Q) {
                    mat::dense2D<T> Qt(Q.num_cols(), Q.num_rows());
                    for (std::size_t i = 0; i < Q.num_rows(); ++i)
                        for (std::size_t j = 0; j < Q.num_cols(); ++j) {
                            if constexpr (std::is_same_v<T, std::complex<double>>) Qt(j, i) = std::conj(Q(i, j));
                            else Qt(j, i) = Q(i, j);
                        }
                    return Qt;
                };
                auto reference = [&]<typename Acc>() {
                    auto [QA, TA] = schur<Acc>(A);
                    auto [QB, TB] = schur<Acc>(B);
                    mat::dense2D<T> W(m, n), F(m, n), X(m, n);
                    mult<Acc>(ct(QA), C, W);
                    mult<Acc>(W, QB, F);
                    auto Y = sylvester_triangular<Acc>(TA, TB, F).X;
                    mult<Acc>(QA, Y, W);
                    mult<Acc>(W, ct(QB), X);
                    return X;
                };
                auto same = [&](const mat::dense2D<T>& X, const mat::dense2D<T>& R) {
                    std::size_t diff = 0;
                    for (std::size_t i = 0; i < m; ++i)
                        for (std::size_t j = 0; j < n; ++j) diff += !(X(i, j) == R(i, j));
                    return diff == 0;
                };
                INFO("m " << m << ", n " << n);
                CHECK(same(sylvester(A, B, C).X, reference.template operator()<void>()));
                CHECK(same(sylvester<T>(A, B, C).X, reference.template operator()<T>()));
            }
    };
    check(1.0);
    check(std::complex<double>(1.0));
}

TEST_CASE("sylvester_triangular_scaled: solutions beyond the range", "[operation][sylvester]") {
    // X = C / (a + b) with a + b = 1e-20 and C = 1e300 is 1e320, beyond
    // double's range: the scaled solve returns scale < 1 with
    // A X + X B = scale * C, and the unscaled one throws. Cases: 1x1 blocks,
    // a 2x2 block of A (eigenvalues 1e-20 +- 1e-20 i) against a 1x1 B, and a
    // 2x2 block against a 2x2 block.
    const mat::dense2D<double> A1{{1e-20}};
    const mat::dense2D<double> B1{{0.0}};
    const mat::dense2D<double> A2{{1e-20, 1e-20}, {-1e-20, 1e-20}};
    const mat::dense2D<double> B2{{0.0, 1e-20}, {-1e-20, 0.0}};
    struct problem { const mat::dense2D<double>* A; const mat::dense2D<double>* B; };
    for (auto [A, B] : {problem{&A1, &B1}, problem{&A2, &B1}, problem{&A2, &B2}}) {
        mat::dense2D<double> C(A->num_rows(), B->num_rows());
        for (std::size_t i = 0; i < C.num_rows(); ++i)
            for (std::size_t j = 0; j < C.num_cols(); ++j) C(i, j) = 1e300 * double(1 + i + 2 * j);
        for (bool inhouse : {false, true}) {
            INFO(A->num_rows() << "x" << B->num_rows() << (inhouse ? " in-house" : ""));
            auto [X, scale, perturbed] = inhouse ? sylvester_triangular_scaled<double>(*A, *B, C)
                                                 : sylvester_triangular_scaled(*A, *B, C);
            CHECK(scale < 1.0);
            CHECK(scale > 0.0);
            CHECK_FALSE(perturbed);
            mat::dense2D<double> Cs(C.num_rows(), C.num_cols());
            for (std::size_t i = 0; i < C.num_rows(); ++i)
                for (std::size_t j = 0; j < C.num_cols(); ++j) {
                    CHECK(std::isfinite(X(i, j)));
                    Cs(i, j) = C(i, j) * scale;
                }
            CHECK(residual(*A, *B, Cs, X, sylvester_sign::plus) <= 10.0L);
            if (inhouse) REQUIRE_THROWS_AS(sylvester_triangular<double>(*A, *B, C), std::overflow_error);
            else         REQUIRE_THROWS_AS(sylvester_triangular(*A, *B, C), std::overflow_error);
        }
    }
    // The general solver reports the same.
    const mat::dense2D<double> Ag{{1e-20, 0.0}, {0.0, 2e-20}};
    const mat::dense2D<double> Bg(2, 2);
    const mat::dense2D<double> Cg{{1e300, 1e300}, {1e300, 1e300}};
    REQUIRE_THROWS_AS(sylvester(Ag, Bg, Cg), std::overflow_error);

    // X = 1e300 is representable but above LAPACK's bignum (~1e292 / (m n)):
    // the scaled solve scales, and the unscaled one divides back and returns it.
    const mat::dense2D<double> C1{{1e280}};
    for (bool inhouse : {false, true}) {
        auto sc = inhouse ? sylvester_triangular_scaled<double>(A1, B1, C1)
                          : sylvester_triangular_scaled(A1, B1, C1);
        CHECK(sc.scale < 1.0);
        auto x = inhouse ? sylvester_triangular<double>(A1, B1, C1) : sylvester_triangular(A1, B1, C1);
        CHECK(std::abs(x.X(0, 0) - 1e280 / 1e-20) <= 4 * std::numeric_limits<double>::epsilon() * 1e300);
    }
    // Well within range: scale stays exactly 1.
    const mat::dense2D<double> C2{{1e200}};
    CHECK(sylvester_triangular_scaled<double>(A1, B1, C2).scale == 1.0);
    CHECK(sylvester_triangular_scaled(A1, B1, C2).scale == 1.0);
    CHECK(sylvester_triangular<double>(A1, B1, C2).X(0, 0) == 1e200 / 1e-20);
}

TEST_CASE("sylvester_triangular_scaled: a block right-hand side that overflows (issue 997)",
          "[operation][sylvester]") {
    // Each case has an exact X that fits, but a sum of products in a block's
    // right-hand side, such as -c - 32 (c / 4) = -9c, overflows before the
    // division. The scaled solve must return scale < 1 and X = scale * X0.
    const double c = std::ldexp(7.0, 1019);
    using Cx = std::complex<double>;
    struct problem {
        const char* name;
        mat::dense2D<double> A, B, C;
        std::vector<double> x0;   // the exact X, column-major
    };
    const std::vector<problem> problems = {
        // A upper triangular: rows of A times X.
        {"1x1 blocks of A", mat::dense2D<double>{{2.0, 32.0}, {0.0, 4.0}}, mat::dense2D<double>{{0.0}},
         mat::dense2D<double>{{-c}, {c}}, {-4.5 * c, c / 4}},
        // A 2x2 block (eigenvalues 2 +- i) above a 1x1 one, coupled by 32:
        // the block's right-hand side is (-8c, 0), solved by the 2x2 path.
        {"a 2x2 block of A", mat::dense2D<double>{{2.0, 1.0, 32.0}, {-1.0, 2.0, 0.0}, {0.0, 0.0, 4.0}},
         mat::dense2D<double>{{0.0}}, mat::dense2D<double>{{0.0}, {0.0}, {c}}, {-3.2 * c, -1.6 * c, c / 4}},
        // Inside a 2x2 block: complete pivoting takes 2^1000, the second pivot
        // is -2^951, y_1 is near -2^59, and the back substitution's product
        // 2^975 y_1 overflows, although X = (2^34 - 2^59, 2^34 + 2^9) fits
        // (local review of the fix).
        {"the back substitution inside a 2x2 block",
         mat::dense2D<double>{{std::ldexp(1.0, 975), std::ldexp(1.0, 1000)},
                              {-std::ldexp(1.0, 950), std::ldexp(1.0, 975)}},
         mat::dense2D<double>{{0.0}}, mat::dense2D<double>{{std::ldexp(1.0, 1010)}, {std::ldexp(1.0, 1010)}},
         {std::ldexp(1.0, 34) - std::ldexp(1.0, 59), std::ldexp(1.0, 34) + std::ldexp(1.0, 9)}},
        // B upper triangular: X times columns of B; the second column's
        // right-hand side is 0 - (c / 4) 32 = -8c.
        {"1x1 blocks of B", mat::dense2D<double>{{0.0}}, mat::dense2D<double>{{2.0, 32.0}, {0.0, 4.0}},
         mat::dense2D<double>{{c / 2, 0.0}}, {c / 4, -2.0 * c}},
    };
    auto check = [&](const problem& pb, auto one, bool inhouse) {
        using T = decltype(one);
        mat::dense2D<T> A(pb.A.num_rows(), pb.A.num_cols()), B(pb.B.num_rows(), pb.B.num_cols()),
            C(pb.C.num_rows(), pb.C.num_cols());
        for (std::size_t i = 0; i < A.num_rows(); ++i)
            for (std::size_t j = 0; j < A.num_cols(); ++j) A(i, j) = T(pb.A(i, j));
        for (std::size_t i = 0; i < B.num_rows(); ++i)
            for (std::size_t j = 0; j < B.num_cols(); ++j) B(i, j) = T(pb.B(i, j));
        for (std::size_t i = 0; i < C.num_rows(); ++i)
            for (std::size_t j = 0; j < C.num_cols(); ++j) C(i, j) = T(pb.C(i, j)) * one;
        INFO(pb.name << (inhouse ? ", in-house" : ", default") << (std::is_same_v<T, Cx> ? ", complex" : ""));
        auto s = inhouse ? sylvester_triangular_scaled<T>(A, B, C) : sylvester_triangular_scaled(A, B, C);
        CHECK_FALSE(s.perturbed);
        CHECK(s.scale < 1.0);
        CHECK(s.scale > 0.0);
        std::size_t k = 0;
        for (std::size_t j = 0; j < C.num_cols(); ++j)
            for (std::size_t i = 0; i < C.num_rows(); ++i, ++k) {
                const T expected = T(pb.x0[k] * s.scale) * one;
                const double tol = 1e-14 * std::abs(pb.x0[k] * s.scale);
                if constexpr (std::is_same_v<T, Cx>) {
                    CHECK(std::abs(s.X(i, j).real() - expected.real()) <= tol);
                    CHECK(std::abs(s.X(i, j).imag() - expected.imag()) <= tol);
                } else {
                    CHECK(std::abs(s.X(i, j) - expected) <= tol);
                }
            }
        // The unscaled solve returns the same X divided back, which fits.
        auto u = inhouse ? sylvester_triangular<T>(A, B, C) : sylvester_triangular(A, B, C);
        k = 0;
        for (std::size_t j = 0; j < C.num_cols(); ++j)
            for (std::size_t i = 0; i < C.num_rows(); ++i, ++k) {
                // Part by part: the modulus of X0 (1 + i) can overflow.
                const double tol = 1e-14 * std::abs(pb.x0[k]);
                if constexpr (std::is_same_v<T, Cx>) {
                    CHECK(std::abs(u.X(i, j).real() - pb.x0[k]) <= tol);
                    CHECK(std::abs(u.X(i, j).imag() - pb.x0[k]) <= tol);
                } else {
                    CHECK(std::abs(u.X(i, j) - pb.x0[k]) <= tol);
                }
            }
    };
    // A section per case, so that an exception in one does not hide the others.
    for (const auto& pb : problems)
        for (bool inhouse : {false, true}) {
            DYNAMIC_SECTION(pb.name << (inhouse ? ", in-house" : ", default")) { check(pb, 1.0, inhouse); }
            // Complex: C times 1 + i, so X is X0 (1 + i); the parts are those of X0.
            // The 2x2 blocks of A are real-Schur only, so they are skipped here.
            if (std::string(pb.name).find("2x2") == std::string::npos)
                DYNAMIC_SECTION(pb.name << (inhouse ? ", in-house" : ", default") << ", complex") {
                    check(pb, Cx(1.0, 1.0), inhouse);
                }
        }

    // Ordinary input: scale stays exactly 1 and X is the unscaled solve's, bit for bit.
    std::mt19937_64 g(997);
    for (std::size_t m : {1u, 5u, 9u})
        for (std::size_t n : {2u, 6u}) {
            auto A = quasi_triangular<double>(m, 3.0, g);
            auto B = quasi_triangular<double>(n, 3.0, g);
            const auto C0 = random_matrix<double>(m, n, g);
            for (bool inhouse : {false, true}) {
                INFO("m " << m << ", n " << n << (inhouse ? ", in-house" : ", default"));
                // In-house, X near 1e299 is still far below the bound's max / 32.
                // LAPACK trsyl scales there by its own threshold, about
                // 1e292 / (m n) (see "solutions beyond the range"), so the
                // default path is checked further from it.
                auto C = C0;
                const double big = inhouse ? 1e300 : 1e250;
                for (std::size_t i = 0; i < m; ++i)
                    for (std::size_t j = 0; j < n; ++j) C(i, j) = C(i, j) * big;
                auto s = inhouse ? sylvester_triangular_scaled<double>(A, B, C) : sylvester_triangular_scaled(A, B, C);
                auto u = inhouse ? sylvester_triangular<double>(A, B, C) : sylvester_triangular(A, B, C);
                CHECK(s.scale == 1.0);
                std::size_t diff = 0;
                for (std::size_t i = 0; i < m; ++i)
                    for (std::size_t j = 0; j < n; ++j) diff += !(s.X(i, j) == u.X(i, j));
                CHECK(diff == 0);
            }
        }
}

TEST_CASE("sylvester_triangular: saturation and a scale that underflows (issue 997)", "[operation][sylvester]") {
    SECTION("a saturating type takes the guarded solve") {
        // P = maxpos, A = [4 32; 0 4], B = [0], C = (0, P / 4): X = (-P / 2, P / 16).
        // Unscaled, 32 (P / 16) saturates to P, and X(0) came back as -P / 4.
        using T = posit_like;
        const double P = T::hi;
        const mat::dense2D<T> A{{T(4.0), T(32.0)}, {T(0.0), T(4.0)}};
        const mat::dense2D<T> B{{T(0.0)}};
        const mat::dense2D<T> C{{T(0.0)}, {T(P / 4)}};
        auto [X, perturbed] = sylvester_triangular(A, B, C);
        CHECK_FALSE(perturbed);
        CHECK(X(0, 0).v == -P / 2);
        CHECK(X(1, 0).v == P / 16);
        // Ordinary input in a saturating type: scale stays 1, X unscaled.
        const mat::dense2D<T> Co{{T(0.0)}, {T(4.0)}};
        CHECK(sylvester_triangular_scaled(A, B, Co).scale == T(1.0));
        auto Xo = sylvester_triangular(A, B, Co).X;
        CHECK(Xo(0, 0).v == -8.0);
        CHECK(Xo(1, 0).v == 1.0);
    }
    SECTION("a scale factor that would underflow is reported") {
        // In a binary16 range: a chain A(i, i + 1) = 32768 over pivots of 512
        // grows each unknown by 64, and each block's right-hand side asks for
        // more scaling. The product passes 2^-24, the smallest subnormal, so
        // it became 0 while X stayed nonzero, and (X, scale) no longer
        // represented the solution (local review). X(1) = -3.9e6 is beyond
        // the range, so the unscaled solve throws as well.
        using T = half_like;
        const std::size_t n = 6;
        mat::dense2D<T> A(n, n), B(1, 1), C(n, 1);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) A(i, j) = T(0.0);
            A(i, i) = T(i == 0 ? 32768.0 : (i + 2 < n ? 512.0 : 64.0));
            if (i + 2 < n) A(i, i + 1) = T(32768.0);
            C(i, 0) = T(0.0);
        }
        B(0, 0) = T(0.0);
        C(n - 2, 0) = T(960.0);
        REQUIRE_THROWS_AS(sylvester_triangular_scaled(A, B, C), std::overflow_error);
        REQUIRE_THROWS_AS(sylvester_triangular(A, B, C), std::overflow_error);
    }
    SECTION("a LAPACK scale that underflows is not returned") {
        // A = 800 x 800 upper bidiagonal, diagonal 1/2 and superdiagonal 4:
        // each unknown is 8 times the next, so X(0) ~ 8^800. Reference trsyl
        // multiplies its scale factors unchecked, and OpenBLAS dtrsyl returned
        // scale = 0 beside a finite, nonzero X (review of #998).
        const std::size_t n = 800;
        mat::dense2D<double> A(n, n), B(1, 1), C(n, 1);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) A(i, j) = 0.0;
            A(i, i) = 0.5;
            if (i + 1 < n) A(i, i + 1) = 4.0;
            C(i, 0) = 0.0;
        }
        B(0, 0) = 0.0;
        C(n - 1, 0) = 1.0;
        for (bool inhouse : {false, true}) {
            INFO((inhouse ? "in-house" : "default"));
            if (inhouse) {
                CHECK_THROWS_AS(sylvester_triangular_scaled<double>(A, B, C), std::overflow_error);
                CHECK_THROWS_AS(sylvester_triangular<double>(A, B, C), std::overflow_error);
            } else {
                CHECK_THROWS_AS(sylvester_triangular_scaled(A, B, C), std::overflow_error);
                CHECK_THROWS_AS(sylvester_triangular(A, B, C), std::overflow_error);
            }
        }
    }
}
