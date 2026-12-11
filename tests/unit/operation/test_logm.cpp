// MTL5 -- Tests for the principal matrix logarithm logm() (#650, phase 3)
//
// Round trips through expm, closed forms, matrices near the identity (where
// the Briggs helper and the recomputed diagonal matter), nonnormal and widely
// spread spectra, the errors, and the precision-dependent theta table.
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

/// A class-typed real with + - * /, comparisons, abs and sqrt only: logm keeps
/// the Pade values for the diagonal, since it has no log.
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

/// The same, with log, atan2 and atanh by ADL: logm recomputes the diagonal.
struct class_log_double {
    double v = 0.0;
    class_log_double() = default;
    constexpr class_log_double(double d) : v(d) {}
    friend class_log_double operator+(class_log_double a, class_log_double b) { return a.v + b.v; }
    friend class_log_double operator-(class_log_double a, class_log_double b) { return a.v - b.v; }
    friend class_log_double operator*(class_log_double a, class_log_double b) { return a.v * b.v; }
    friend class_log_double operator/(class_log_double a, class_log_double b) { return a.v / b.v; }
    friend class_log_double operator-(class_log_double a) { return -a.v; }
    class_log_double& operator+=(class_log_double o) { v += o.v; return *this; }
    class_log_double& operator-=(class_log_double o) { v -= o.v; return *this; }
    class_log_double& operator*=(class_log_double o) { v *= o.v; return *this; }
    class_log_double& operator/=(class_log_double o) { v /= o.v; return *this; }
    friend bool operator==(class_log_double a, class_log_double b) { return a.v == b.v; }
    friend auto operator<=>(class_log_double a, class_log_double b) { return a.v <=> b.v; }
    friend class_log_double sqrt(class_log_double a) { return std::sqrt(a.v); }
    friend class_log_double abs(class_log_double a) { return std::abs(a.v); }
    friend class_log_double log(class_log_double a) { return std::log(a.v); }
    friend class_log_double atan2(class_log_double a, class_log_double b) { return std::atan2(a.v, b.v); }
    friend class_log_double atanh(class_log_double a) { return std::atanh(a.v); }
};
} // namespace

template <> class std::numeric_limits<class_double> : public mtl5_test::limits_of<class_double, double> {};
template <> class std::numeric_limits<class_log_double> : public mtl5_test::limits_of<class_log_double, double> {};

namespace {

static_assert(!detail::logm_impl::exact_entries<class_double>);
static_assert(detail::logm_impl::exact_entries<class_log_double>);
static_assert(detail::logm_impl::exact_entries<double>);
static_assert(detail::logm_impl::exact_entries<std::complex<double>>);

using LC = std::complex<long double>;
long double ld(float x) { return x; }
long double ld(double x) { return x; }
long double ld(long double x) { return x; }
long double ld(class_double x) { return x.v; }
long double ld(class_log_double x) { return x.v; }
template <typename R> LC lc(const R& x) { return {ld(x), 0.0L}; }
template <typename R> LC lc(const std::complex<R>& z) { return {ld(z.real()), ld(z.imag())}; }

/// ||X - Y||_F / ||Y||_F in long double.
template <typename T, typename U>
long double rel_diff(const mat::dense2D<T>& X, const mat::dense2D<U>& Y) {
    long double nd = 0, ny = 0;
    for (std::size_t i = 0; i < X.num_rows(); ++i)
        for (std::size_t j = 0; j < X.num_cols(); ++j) {
            nd += std::norm(lc(X(i, j)) - lc(Y(i, j)));
            ny += std::norm(lc(Y(i, j)));
        }
    return ny > 0 ? std::sqrt(nd / ny) : std::sqrt(nd);
}

/// B = Q (D + N) Q^T with D's eigenvalues in a band of the strip
/// |Im| < pi, Q orthogonal, N strictly upper of size `upper`: logm(expm(B))
/// returns B.
template <typename T>
mat::dense2D<T> log_friendly(std::size_t n, std::mt19937_64& g, double upper, bool pairs) {
    auto u = [&] { return double(g() >> 11) * 0x1.0p-53 - 0.5; };
    mat::dense2D<double> D(n, n), R0(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            D(i, j) = j > i ? upper * u() : 0.0;
            R0(i, j) = u();
        }
    for (std::size_t i = 0; i < n; ++i) D(i, i) = -1.0 + 2.0 * double(i) / double(n);
    if (pairs)
        for (std::size_t i = 0; i + 1 < n; i += 3) {
            D(i, i + 1) = 2.0; D(i + 1, i) = -2.0; D(i + 1, i + 1) = D(i, i);
        }
    vec::dense_vector<double> tau;
    hessenberg_factor(R0, tau);
    auto Q = hessenberg_extract_Q(R0, tau);
    mat::dense2D<T> B(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            double s = 0;
            for (std::size_t k = 0; k < n; ++k)
                for (std::size_t l = 0; l < n; ++l) s += Q(i, k) * D(k, l) * Q(j, l);
            B(i, j) = T(s);
        }
    return B;
}

} // namespace

TEST_CASE("logm: the theta table follows the type's unit roundoff", "[operation][logm]") {
    namespace lm = detail::logm_impl;
    CHECK(lm::theta_table[lm::table_index<double>()].t == 53);
    CHECK(lm::theta_table[lm::table_index<float>()].t == 24);
    // theta_1 = (12 u)^(1/2) to leading order: c_3 = -1/12 exactly.
    const double t1 = lm::theta_table[lm::table_index<double>()].theta[0];
    CHECK(std::abs(t1 / std::sqrt(12.0 * 0x1p-53) - 1.0) <= 1e-6);
    // Increasing in m up to the cap of 0.9, and decreasing with u. The cap is
    // rounded down like every other theta: the double below 0.9, since the
    // double nearest 0.9 is above it.
    const double cap = std::nextafter(0.9, 0.0);
    for (const auto& row : lm::theta_table)
        for (std::size_t m = 1; m < 16; ++m) {
            CHECK(row.theta[m] >= row.theta[m - 1]);
            CHECK(row.theta[m] <= cap);
            if (row.theta[m] < cap) CHECK(row.theta[m] > row.theta[m - 1]);
        }
    constexpr std::size_t rows = sizeof(lm::theta_table) / sizeof(lm::theta_table[0]);
    for (std::size_t r = 1; r < rows; ++r) {
        CHECK(lm::theta_table[r].theta[6] <= lm::theta_table[r - 1].theta[6]);
        if (lm::theta_table[r - 1].theta[6] < cap)
            CHECK(lm::theta_table[r].theta[6] < lm::theta_table[r - 1].theta[6]);
    }
}

TEST_CASE("logm: round trips through expm, real matrices", "[operation][logm]") {
    std::mt19937_64 g(51);
    for (bool pairs : {false, true})
        for (double upper : {0.0, 1.0, 5.0})
            for (std::size_t n : {1u, 2u, 3u, 5u, 8u, 12u}) {
                INFO("n = " << n << ", upper " << upper << (pairs ? ", complex pairs" : ""));
                const auto B = log_friendly<double>(n, g, upper, pairs);
                const auto A = expm(B);
                for (bool inhouse : {false, true}) {
                    const auto L = inhouse ? logm<double>(A) : logm(A);
                    CHECK(rel_diff(L, B) <= 1e-12L * (1 + upper * upper));
                    CHECK(rel_diff(expm(L), A) <= 1e-13L * (1 + upper * upper));
                }
            }
}

TEST_CASE("logm: generic element types", "[operation][logm]") {
    std::mt19937_64 g(53);
    for (std::size_t n : {2u, 6u, 10u}) {
        INFO("n = " << n);
        const auto Bd = log_friendly<double>(n, g, 1.0, true);
        const auto Ad = expm(Bd);
        auto conv = [&](auto one) {
            using T = decltype(one);
            mat::dense2D<T> A(n, n);
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = 0; j < n; ++j) A(i, j) = T(Ad(i, j));
            return A;
        };
        CHECK(rel_diff(logm(conv(float(0))), Bd) <= 1e-5L);
        CHECK(rel_diff(logm(conv(0.0L)), Bd) <= 1e-12L);
        CHECK(rel_diff(logm(conv(class_double(0))), Bd) <= 1e-12L);
        CHECK(rel_diff(logm(conv(class_log_double(0))), Bd) <= 1e-12L);
    }
}

TEST_CASE("logm: complex matrices", "[operation][logm]") {
    using C = std::complex<double>;
    std::mt19937_64 g(57);
    auto u = [&] { return double(g() >> 11) * 0x1.0p-53 - 0.5; };
    for (std::size_t n : {1u, 2u, 4u, 7u, 11u}) {
        mat::dense2D<C> B(n, n);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) B(i, j) = C(u(), u());
        const auto A = expm(B);
        for (bool inhouse : {false, true}) {
            INFO("n = " << n << (inhouse ? ", in-house" : ""));
            const auto L = inhouse ? logm<C>(A) : logm(A);
            CHECK(rel_diff(L, B) <= 1e-12L);
        }
    }
    // A real matrix with negative eigenvalues, as complex, slightly off the
    // axis: log(-4 + 0i+) = log 4 + i pi.
    mat::dense2D<C> N(1, 1);
    N(0, 0) = C(-4.0, 1e-300);
    CHECK(std::abs(logm(N)(0, 0) - C(std::log(4.0), std::numbers::pi)) <= 1e-15);
}

TEST_CASE("logm: closed forms", "[operation][logm]") {
    // The identity: zero.
    mat::dense2D<double> I(4, 4);
    for (std::size_t i = 0; i < 4; ++i)
        for (std::size_t j = 0; j < 4; ++j) I(i, j) = i == j ? 1.0 : 0.0;
    const auto L0 = logm(I);
    for (std::size_t i = 0; i < 4; ++i)
        for (std::size_t j = 0; j < 4; ++j) CHECK(L0(i, j) == 0.0);

    // A rotation by theta (|theta| < pi): the generator [0 -theta; theta 0].
    for (double theta : {0.3, 1.5, 3.0, -2.5}) {
        mat::dense2D<double> Rt(2, 2);
        Rt(0, 0) = std::cos(theta); Rt(0, 1) = -std::sin(theta);
        Rt(1, 0) = std::sin(theta); Rt(1, 1) = std::cos(theta);
        for (bool inhouse : {false, true}) {
            const auto L = inhouse ? logm<double>(Rt) : logm(Rt);
            INFO("theta " << theta << (inhouse ? " in-house" : ""));
            CHECK(std::abs(L(0, 0)) <= 1e-15);
            CHECK(std::abs(L(0, 1) + theta) <= 4e-15);
            CHECK(std::abs(L(1, 0) - theta) <= 4e-15);
            CHECK(std::abs(L(1, 1)) <= 1e-15);
        }
    }

    // A Jordan block [a 1; 0 a]: [log a, 1/a; 0, log a].
    for (double a : {0.5, 3.0, 1e6}) {
        mat::dense2D<double> J(2, 2);
        J(0, 0) = a; J(0, 1) = 1.0; J(1, 0) = 0.0; J(1, 1) = a;
        const auto L = logm(J);
        INFO("a = " << a);
        CHECK(std::abs(L(0, 0) - std::log(a)) <= 1e-15 * std::max(1.0, std::abs(std::log(a))));
        CHECK(std::abs(L(0, 1) - 1.0 / a) <= 1e-15 / a);
        CHECK(std::abs(L(1, 0)) <= 1e-15);
    }

    // [l1 t; 0 l2] with close eigenvalues: t (log l2 - log l1) / (l2 - l1),
    // which the atanh form keeps accurate.
    const double l1 = 2.0, l2 = 2.0 + 1e-9;
    mat::dense2D<double> U(2, 2);
    U(0, 0) = l1; U(0, 1) = 1.0; U(1, 0) = 0.0; U(1, 1) = l2;
    const auto Lu = logm(U);
    const long double want = 2.0L * std::atanh((long double)(l2 - l1) / (long double)(l2 + l1)) /
                             (long double)(l2 - l1);
    CHECK(std::abs(Lu(0, 1) - want) <= 1e-15L * want);
}

TEST_CASE("logm: near the identity and with a wide spectrum", "[operation][logm]") {
    // Near the identity: a^(1/2^s) - 1 cancels unless the Briggs helper and
    // the recomputed diagonal are used. The reference is the series
    // log(I + E) = E - E^2/2 + E^3/3 - ..., with E = A - I, which is exact in
    // double for A this close to I (Sterbenz), and whose terms all shrink.
    std::mt19937_64 g(59);
    auto u = [&] { return double(g() >> 11) * 0x1.0p-53 - 0.5; };
    for (double size : {1e-4, 1e-8, 1e-12}) {
        const std::size_t n = 6;
        mat::dense2D<double> A(n, n);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
                A(i, j) = (i == j ? 1.0 : 0.0) + (j >= i ? size * u() : 0.0);   // triangular
        std::vector<long double> E(n * n), P(n * n), Ref(n * n, 0.0L), W(n * n);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) E[i * n + j] = P[i * n + j] = A(i, j) - (i == j ? 1.0 : 0.0);
        for (int k = 1; k <= 12; ++k) {
            const long double c = (k % 2 ? 1.0L : -1.0L) / k;
            for (std::size_t x = 0; x < n * n; ++x) Ref[x] += c * P[x];
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = 0; j < n; ++j) {
                    long double s = 0;
                    for (std::size_t l = 0; l < n; ++l) s += P[i * n + l] * E[l * n + j];
                    W[i * n + j] = s;
                }
            P = W;
        }
        mat::dense2D<long double> R(n, n);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) R(i, j) = Ref[i * n + j];
        INFO("size " << size);
        CHECK(rel_diff(logm(A), R) <= 1e-14L);
        CHECK(rel_diff(logm<double>(A), R) <= 1e-14L);
    }
    // Eigenvalues from 1e-6 to 1e6: many square roots.
    const std::size_t n = 7;
    mat::dense2D<double> W(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) W(i, j) = j > i ? u() : 0.0;
    for (std::size_t i = 0; i < n; ++i) W(i, i) = std::pow(10.0, -6.0 + 2.0 * double(i));
    const auto L = logm(W);
    for (std::size_t i = 0; i < n; ++i) CHECK(std::abs(L(i, i) - std::log(W(i, i))) <= 1e-14);
    CHECK(rel_diff(expm(L), W) <= 1e-12L);
}

TEST_CASE("logm: errors and empty", "[operation][logm]") {
    CHECK(logm(mat::dense2D<double>(0, 0)).num_rows() == 0);
    REQUIRE_THROWS_AS(logm(mat::dense2D<double>(2, 3)), std::invalid_argument);
    mat::dense2D<double> A(2, 2);
    A(0, 0) = 1.0; A(0, 1) = 0.0; A(1, 0) = 0.0; A(1, 1) = std::numeric_limits<double>::infinity();
    REQUIRE_THROWS_AS(logm(A), std::invalid_argument);
    A(1, 1) = -1.0;
    REQUIRE_THROWS_AS(logm(A), std::domain_error);
    REQUIRE_THROWS_AS(logm<double>(A), std::domain_error);
    A(1, 1) = 0.0;
    REQUIRE_THROWS_AS(logm(A), std::domain_error);
    mat::dense2D<std::complex<double>> Z(1, 1);
    Z(0, 0) = -2.0;
    REQUIRE_THROWS_AS(logm(Z), std::domain_error);
}

TEST_CASE("logm: entries near the overflow and underflow thresholds", "[operation][logm]") {
    using M = mat::dense2D<double>;
    // I + N, N nilpotent with superdiagonal 2^343, 2^341, 2^341: log(I + N) =
    // N - N^2/2 + N^3/3, whose (0,3) entry 2^1025/3 is finite although N^3's
    // is not. The power norms overflow, and must not pass the theta tests.
    {
        M T(4, 4);
        for (std::size_t i = 0; i < 4; ++i)
            for (std::size_t j = 0; j < 4; ++j) T(i, j) = i == j ? 1.0 : 0.0;
        T(0, 1) = std::ldexp(1.0, 343); T(1, 2) = std::ldexp(1.0, 341); T(2, 3) = std::ldexp(1.0, 341);
        const auto L = logm(T);
        CHECK(L(0, 1) == T(0, 1));
        CHECK(std::abs(L(0, 2) / -std::ldexp(1.0, 683) - 1.0) <= 1e-12);
        CHECK(std::abs(L(1, 3) / -std::ldexp(1.0, 681) - 1.0) <= 1e-12);
        CHECK(std::abs(L(0, 3) / std::ldexp(4.0 / 3.0, 1023) - 1.0) <= 1e-12);
        // Twice the (0,3) entry is out of range: an error, not an infinity.
        T(1, 2) = std::ldexp(1.0, 342);
        CHECK_THROWS_AS(logm(T), std::overflow_error);
    }
    // A rotation by a subnormal angle: log = log(b) I + (pi/2) J, where
    // theta / mu alone would overflow.
    {
        const double b = std::ldexp(1.0, -1024);
        M A(2, 2);
        A(0, 0) = 0.0; A(0, 1) = b; A(1, 0) = -b; A(1, 1) = 0.0;
        const auto L = logm(A);
        const double h = std::numbers::pi / 2;
        CHECK(std::abs(L(0, 1) - h) <= 1e-15 * h);
        CHECK(std::abs(L(1, 0) + h) <= 1e-15 * h);
        CHECK(std::abs(L(0, 0) + 1024 * std::numbers::ln2) <= 1e-12);
    }
    // Close eigenvalues near the overflow threshold: l1 + l2 overflows, and
    // the superdiagonal is log(l2) - log(l1) = log(1.125).
    {
        const double l1 = std::ldexp(1.0, 1023), l2 = 1.125 * l1;
        M A(2, 2);
        A(0, 0) = l1; A(0, 1) = l2 - l1; A(1, 0) = 0.0; A(1, 1) = l2;
        const auto L = logm(A);
        CHECK(std::abs(L(0, 1) - std::log(1.125)) <= 1e-15);
        CHECK(std::abs(L(1, 1) - std::log(l2)) <= 1e-12);
    }
}

TEST_CASE("logm: one square root near 1, without a log to recompute", "[operation][logm]") {
    // class_double has no log, so the diagonal keeps the Pade value of
    // T^(1/2) - I. With one root, sqrt(a) - 1 cancels to 0 for a = 1 + 2^-52.
    const double a = std::nextafter(1.0, 2.0);
    mat::dense2D<class_double> D(2, 2);
    D(0, 0) = a; D(0, 1) = 0.0; D(1, 0) = 0.0; D(1, 1) = 1.25;
    const auto L = logm(D);
    CHECK(std::abs(ld(L(0, 0)) / std::log1p(0x1.0p-52L) - 1.0L) <= 1e-10L);
    CHECK(std::abs(ld(L(1, 1)) - std::log(1.25L)) <= 1e-14L);
}

TEST_CASE("logm: a superdiagonal entry near the overflow threshold", "[operation][logm]") {
    // log([l1 t; 0 l2]) has (0,1) entry t (log l2 - log l1) / (l2 - l1) =
    // 2^1023 log 5 = 1.4466e308: finite, though t log 5 / ((l2 - l1) / 2) is not.
    mat::dense2D<double> A(2, 2);
    A(0, 0) = 0.25; A(0, 1) = std::ldexp(1.0, 1023); A(1, 0) = 0.0; A(1, 1) = 1.25;
    const auto L = logm(A);
    CHECK(std::abs(L(0, 1) / (std::ldexp(1.0, 1023) * std::log(5.0)) - 1.0) <= 1e-14);
    CHECK(std::abs(L(0, 0) - std::log(0.25)) <= 1e-15);
    CHECK(std::abs(L(1, 1) - std::log(1.25)) <= 1e-15);
}

TEST_CASE("logm: a modulus beyond the overflow threshold", "[operation][logm]") {
    const double s = 1.5e308;
    const double lm = std::log(s) + std::numbers::ln2 / 2;   // log |s (1 + i)|
    // A real 2x2 block s (1 +- i): its modulus overflows, its log does not.
    SECTION("real 2x2 block") {
        mat::dense2D<double> A(2, 2);
        A(0, 0) = s; A(0, 1) = s; A(1, 0) = -s; A(1, 1) = s;
        const auto L = logm(A);
        CHECK(std::abs(L(0, 0) - lm) <= 1e-13);
        CHECK(std::abs(L(1, 1) - lm) <= 1e-13);
        CHECK(std::abs(L(0, 1) - std::numbers::pi / 4) <= 1e-14);
        CHECK(std::abs(L(1, 0) + std::numbers::pi / 4) <= 1e-14);
    }
    // The complex number s (1 + i), through clog.
    SECTION("complex, through clog") {
        mat::dense2D<std::complex<double>> Z(1, 1);
        Z(0, 0) = std::complex<double>(s, s);
        const auto L = logm(Z);
        CHECK(std::abs(L(0, 0).real() - lm) <= 1e-13);
        CHECK(std::abs(L(0, 0).imag() - std::numbers::pi / 4) <= 1e-14);
    }
}

TEST_CASE("logm: a superdiagonal numerator beyond the overflow threshold", "[operation][logm]") {
    // Well separated eigenvalues 1 and 1e100 with t = 1e308: t log(1e100)
    // overflows, though the entry t log(1e100) / (1e100 - 1) = 2.3e210 does not.
    {
        mat::dense2D<double> A(2, 2);
        A(0, 0) = 1.0; A(0, 1) = 1e308; A(1, 0) = 0.0; A(1, 1) = 1e100;
        const auto L = logm(A);
        CHECK(std::abs(L(0, 1) / (1e208 * std::log(1e100)) - 1.0) <= 1e-14);
        CHECK(std::abs(L(1, 1) - std::log(1e100)) <= 1e-13);
    }
    // Eigenvalues 2 and 1024, t = 1e308: (t / 2) log 512 overflows, the entry
    // t log 512 / 1022 = 6.104e305 does not.
    {
        mat::dense2D<double> A(2, 2);
        A(0, 0) = 2.0; A(0, 1) = 1e308; A(1, 0) = 0.0; A(1, 1) = 1024.0;
        const auto L = logm(A);
        CHECK(std::abs(L(0, 1) / (1e308 / 1022.0 * std::log(512.0)) - 1.0) <= 1e-14);
    }
}

TEST_CASE("logm: a subnormal modulus, and a large entry without log", "[operation][logm]") {
    // log|d (1 + i)| = log d + log(2)/2 for the smallest subnormal d: the
    // modulus itself rounds to d.
    {
        const double d = std::numeric_limits<double>::denorm_min();
        mat::dense2D<std::complex<double>> Z(1, 1);
        Z(0, 0) = std::complex<double>(d, d);
        const auto L = logm(Z);
        CHECK(std::abs(L(0, 0).real() - (std::log(d) + std::numbers::ln2 / 2)) <= 1e-12);
        CHECK(std::abs(L(0, 0).imag() - std::numbers::pi / 4) <= 1e-15);
    }
    // class_double has no log, so the diagonal keeps the Pade value, built on
    // the Briggs helper's a^(1/2^s) - 1. For a = 1e308 the product of its
    // factors 1 + a^(1/2^j) overflows.
    {
        mat::dense2D<class_double> A(1, 1);
        A(0, 0) = 1e308;
        const auto L = logm(A);
        CHECK(std::abs(ld(L(0, 0)) / std::log(1e308L) - 1.0L) <= 1e-12L);
    }
}

TEST_CASE("logm: complex close eigenvalues across the branch cut", "[operation][logm]") {
    // l1 = -1 + 0.1i and l2 = -1 - 0.1i are close (|l2 - l1| = 0.2 is below
    // |l1 + l2| / 2 = 1), so the superdiagonal comes from atanh, and
    // log l2 - log l1 = -i (2 pi - 2 atan(0.1)) needs the unwinding number
    // u = -1. The values are from mpmath at 40 digits.
    using C = std::complex<double>;
    mat::dense2D<C> A(2, 2);
    A(0, 0) = C(-1.0, 0.1); A(0, 1) = C(1.0); A(1, 0) = C(0.0); A(1, 1) = C(-1.0, -0.1);
    for (bool inhouse : {false, true}) {
        INFO((inhouse ? "in-house" : "default"));
        const auto L = inhouse ? logm<C>(A) : logm(A);
        CHECK(std::abs(L(0, 0) - C(0.004975165426584042, 3.041924001098631)) <= 1e-14);
        CHECK(std::abs(L(1, 1) - C(0.004975165426584042, -3.041924001098631)) <= 1e-14);
        CHECK(std::abs(L(1, 0)) == 0.0);
        CHECK(std::abs(L(0, 1) - C(30.41924001098631)) <= 1e-13);
    }
}

// std::complex<class_log_double>: the close-eigenvalue superdiagonal from
// atanh, as for complex<double>, not log l2 - log l1, which loses about
// eps / |l2 - l1| (1e-7 here) to cancellation (issue 1105). Run where the
// standard library's generic complex<R> works for a class type (see
// test_schur_complex.cpp).
#if defined(__GLIBCXX__)
TEST_CASE("logm: complex close eigenvalues with a class-typed real part", "[operation][logm]") {
    using CL = std::complex<class_log_double>;
    const double e = 0x1.0p-30;
    const CL l1(class_log_double(2.0), class_log_double(0.5));
    const CL l2(class_log_double(2.0 + e), class_log_double(0.5 + e));
    // (log l2 - log l1) / (l2 - l1), from mpmath at 40 digits.
    const std::complex<double> expect(0.4705882351458794518, -0.1176470588686453842);
    const CL s = detail::logm_impl::superdiagonal_log(l1, l2, CL(class_log_double(1.0)));
    const std::complex<double> got(s.real().v, s.imag().v);
    CHECK(std::abs(got - expect) <= 1e-15);

    // The same through logm.
    mat::dense2D<CL> A(2, 2);
    A(0, 0) = l1; A(0, 1) = CL(class_log_double(1.0)); A(1, 0) = CL(class_log_double(0.0)); A(1, 1) = l2;
    const auto L = logm(A);
    const std::complex<double> l01(L(0, 1).real().v, L(0, 1).imag().v);
    CHECK(std::abs(l01 - expect) <= 1e-15);
}
#endif
