// MTL5 -- Tests for expm_multiply, the action e^{tA} B (#650, phase 4)
//
// Against expm(tA) B for dense, sparse and complex A, small and large norms,
// a large shift, the vector overload, and the theta table.
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <complex>
#include <random>
#include <stdexcept>
#include <mtl/mtl.hpp>
#include <mtl/mat/inserter.hpp>

using namespace mtl;

namespace {

using C = std::complex<double>;

template <typename T>
mat::dense2D<T> random(std::size_t m, std::size_t n, std::mt19937_64& g, double scale = 1.0) {
    auto u = [&] { return double(g() >> 11) * 0x1.0p-53 - 0.5; };
    mat::dense2D<T> A(m, n);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            if constexpr (std::is_same_v<T, C>) A(i, j) = C(scale * u(), scale * u());
            else A(i, j) = T(scale * u());
        }
    return A;
}

template <typename T>
mat::dense2D<T> scaled(const mat::dense2D<T>& A, T t) {
    mat::dense2D<T> R(A.num_rows(), A.num_cols());
    for (std::size_t i = 0; i < A.num_rows(); ++i)
        for (std::size_t j = 0; j < A.num_cols(); ++j) R(i, j) = t * A(i, j);
    return R;
}

template <typename T>
mat::dense2D<T> reference(const mat::dense2D<T>& A, const mat::dense2D<T>& B, T t) {
    mat::dense2D<T> F(B.num_rows(), B.num_cols());
    mult(expm(scaled(A, t)), B, F);
    return F;
}

template <typename T>
double rel(const mat::dense2D<T>& X, const mat::dense2D<T>& Y) {
    double nd = 0, ny = 0;
    for (std::size_t i = 0; i < X.num_rows(); ++i)
        for (std::size_t j = 0; j < X.num_cols(); ++j) {
            nd += std::norm(X(i, j) - Y(i, j));
            ny += std::norm(Y(i, j));
        }
    return ny > 0 ? std::sqrt(nd / ny) : std::sqrt(nd);
}

} // namespace

TEST_CASE("expm_multiply: the theta table", "[operation][expm_multiply]") {
    namespace em = detail::expm_multiply_impl;
    CHECK(em::theta_table[em::table_index<double>()].t == 53);
    CHECK(em::theta_table[em::table_index<float>()].t == 24);
    const auto& th = em::theta_table[em::table_index<double>()].theta;
    CHECK(std::abs(th[0] / (2 * 0x1p-53) - 1.0) <= 1e-12);           // theta_1 = 2u
    CHECK(std::abs(th[1] / std::sqrt(6 * 0x1p-53) - 1.0) <= 1e-6);   // theta_2 = (6u)^(1/2)
    for (std::size_t m = 1; m < 55; ++m) CHECK(th[m] > th[m - 1]);
}

TEST_CASE("expm_multiply: dense matrices against expm", "[operation][expm_multiply]") {
    std::mt19937_64 g(83);
    for (double scale : {0.0, 0.01, 1.0, 5.0})
        for (std::size_t n : {1u, 2u, 5u, 12u})
            for (std::size_t n0 : {1u, 3u}) {
                INFO("n = " << n << ", n0 = " << n0 << ", scale " << scale);
                const auto A = random<double>(n, n, g, scale);
                const auto B = random<double>(n, n0, g);
                for (double t : {1.0, -0.5, 2.0}) {
                    const auto F = expm_multiply(A, B, t);
                    CHECK(rel(F, reference(A, B, t)) <= 1e-13);
                }
            }
}

TEST_CASE("expm_multiply: large norms take the normest1 path", "[operation][expm_multiply]") {
    // A skew-symmetric A of norm ~200: e^A is orthogonal, so nothing
    // overflows, and ||A||_1 is past the (3.13) bound, so d_p comes from
    // normest1 on powers of A.
    std::mt19937_64 g(89);
    const std::size_t n = 10;
    const auto S = random<double>(n, n, g, 40.0);
    mat::dense2D<double> A(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) A(i, j) = S(i, j) - S(j, i);
    const auto B = random<double>(n, 1, g);
    CHECK(rel(expm_multiply(A, B), reference(A, B, 1.0)) <= 1e-11);

    // A large shift: A = A0 + 50 I. The shift by mu takes it out exactly.
    auto A0 = random<double>(n, n, g, 1.0);
    for (std::size_t i = 0; i < n; ++i) A0(i, i) += 50.0;
    CHECK(rel(expm_multiply(A0, B), reference(A0, B, 1.0)) <= 1e-13);
}

TEST_CASE("expm_multiply: a sparse matrix", "[operation][expm_multiply]") {
    // The 1-D Laplacian, tridiagonal: e^{tA} b, a heat-equation step.
    const std::size_t n = 40;
    mat::compressed2D<double> A(n, n);
    {
        mat::inserter<mat::compressed2D<double>> ins(A);
        for (std::size_t i = 0; i < n; ++i) {
            ins[i][i] << -2.0;
            if (i > 0) ins[i][i - 1] << 1.0;
            if (i + 1 < n) ins[i][i + 1] << 1.0;
        }
    }
    mat::dense2D<double> Ad(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) Ad(i, j) = A(i, j);
    std::mt19937_64 g(97);
    const auto B = random<double>(n, 2, g);
    for (double t : {0.1, 1.0, 10.0}) {
        INFO("t = " << t);
        CHECK(rel(expm_multiply(A, B, t), reference(Ad, B, t)) <= 1e-12);
    }
    // The vector overload.
    vec::dense_vector<double> b(n);
    for (std::size_t i = 0; i < n; ++i) b(i) = B(i, 0);
    const auto y = expm_multiply(A, b, 1.0);
    const auto R = reference(Ad, B, 1.0);
    double nd = 0, nr = 0;
    for (std::size_t i = 0; i < n; ++i) { nd += (y(i) - R(i, 0)) * (y(i) - R(i, 0)); nr += R(i, 0) * R(i, 0); }
    CHECK(std::sqrt(nd / nr) <= 1e-13);
}

TEST_CASE("expm_multiply: complex A and t", "[operation][expm_multiply]") {
    // A Hermitian H and t = -i: e^{-iH} b, a unitary step.
    std::mt19937_64 g(101);
    const std::size_t n = 8;
    const auto S = random<C>(n, n, g, 2.0);
    mat::dense2D<C> H(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) H(i, j) = S(i, j) + std::conj(S(j, i));
    const auto B = random<C>(n, 2, g);
    const C t(0.0, -1.0);
    CHECK(rel(expm_multiply(H, B, t), reference(H, B, t)) <= 1e-13);
    CHECK(rel(expm_multiply(H, B), reference(H, B, C(1.0))) <= 1e-13);
}

TEST_CASE("expm_multiply: float, empty and errors", "[operation][expm_multiply]") {
    std::mt19937_64 g(103);
    const auto A = random<float>(6, 6, g, 2.0f);
    const auto B = random<float>(6, 1, g);
    const auto F = expm_multiply(A, B);
    const auto R = reference(A, B, 1.0f);
    CHECK(rel(F, R) <= 1e-5);

    const auto E = expm_multiply(mat::dense2D<double>(0, 0), mat::dense2D<double>(0, 1));
    CHECK(E.num_rows() == 0);
    REQUIRE_THROWS_AS(expm_multiply(mat::dense2D<double>(2, 3), mat::dense2D<double>(2, 1)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(expm_multiply(mat::dense2D<double>(2, 2), mat::dense2D<double>(3, 1)),
                      std::invalid_argument);
    mat::dense2D<double> N(2, 2), b(2, 1);
    N(0, 0) = 1.0; N(0, 1) = std::nan(""); N(1, 0) = 0.0; N(1, 1) = 1.0;
    b(0, 0) = 1.0; b(1, 0) = 1.0;
    REQUIRE_THROWS_AS(expm_multiply(N, b), std::invalid_argument);
}

TEST_CASE("expm_multiply: a norm that would need too many steps", "[operation][expm_multiply]") {
    // A skew 2x2 of norm 1e300: e^{tA} is a rotation, but the Taylor steps
    // would number about 1e299. An error, not an overflowed step count.
    mat::dense2D<double> A(2, 2);
    A(0, 0) = 0.0; A(0, 1) = 1e300; A(1, 0) = -1e300; A(1, 1) = 0.0;
    vec::dense_vector<double> b(2);
    b(0) = 1.0; b(1) = 0.0;
    CHECK_THROWS_AS(expm_multiply(A, b), std::overflow_error);
    // The same rotation at norm 1e3 runs, and gives cos and sin.
    A(0, 1) = 1e3; A(1, 0) = -1e3;
    const auto y = expm_multiply(A, b);
    CHECK(std::abs(y(0) - std::cos(1e3)) <= 1e-9);
    CHECK(std::abs(y(1) + std::sin(1e3)) <= 1e-9);
}

TEST_CASE("expm_multiply: the step count is exact beyond 32 bits", "[operation][expm_multiply]") {
    // ceil_at_least_one used long, which is 32 bits on Windows: its doubling
    // bound 1L << 60 was undefined there, and every q > 1 gave 1 step.
    namespace em = detail::expm_multiply_impl;
    CHECK(em::ceil_at_least_one(0.5) == 1);
    CHECK(em::ceil_at_least_one(2.5) == 3);
    CHECK(em::ceil_at_least_one(1e6) == 1000000);
    CHECK(em::ceil_at_least_one(5e9) == std::int64_t(5000000000));
    CHECK(em::ceil_at_least_one(std::ldexp(1.0, 50)) == em::max_steps);
    CHECK(em::ceil_at_least_one(std::ldexp(1.0, 51)) == -1);
    CHECK(em::ceil_at_least_one(std::numeric_limits<double>::infinity()) == -1);
}

TEST_CASE("expm_multiply: the shift and the scaling act entry by entry", "[operation][expm_multiply]") {
    // [2^53 1; 0 2^53] with t = i: e^{tA} b = e^{i 2^53} (I + t N) b. Summing
    // 2^53 x + 1 y before subtracting mu x lost the 1.
    {
        using C = std::complex<double>;
        const double big = std::ldexp(1.0, 53);
        mat::dense2D<C> A(2, 2);
        A(0, 0) = big; A(0, 1) = 1.0; A(1, 0) = 0.0; A(1, 1) = big;
        vec::dense_vector<C> b(2);
        b(0) = 1.0; b(1) = 1.0;
        const auto y = expm_multiply(A, b, C(0.0, 1.0));
        const C r = y(0) / y(1);
        CHECK(std::abs(r - C(1.0, 1.0)) <= 1e-14);
        CHECK(std::abs(std::abs(y(1)) - 1.0) <= 1e-14);
    }
    // [0 1e308; 0 0] with t = 1e-308: (I + tA) b = [2, 2]; t applied after
    // the product overflowed 1e308 * 2.
    {
        mat::dense2D<double> A(2, 2);
        A(0, 0) = 0.0; A(0, 1) = 1e308; A(1, 0) = 0.0; A(1, 1) = 0.0;
        vec::dense_vector<double> b(2);
        b(0) = 0.0; b(1) = 2.0;
        const auto y = expm_multiply(A, b, 1e-308);
        CHECK(std::abs(y(0) - 2.0) <= 1e-14);
        CHECK(std::abs(y(1) - 2.0) <= 1e-14);
    }
    // 1e308 I with t = 1e-308: e b. The trace overflowed, and mu with it.
    {
        mat::dense2D<double> A(2, 2);
        A(0, 0) = 1e308; A(0, 1) = 0.0; A(1, 0) = 0.0; A(1, 1) = 1e308;
        vec::dense_vector<double> b(2);
        b(0) = 1.0; b(1) = 1.0;
        const auto y = expm_multiply(A, b, 1e-308);
        CHECK(std::abs(y(0) / std::exp(1.0) - 1.0) <= 1e-14);
        CHECK(std::abs(y(1) / std::exp(1.0) - 1.0) <= 1e-14);
    }
}

TEST_CASE("expm_multiply: a mean diagonal at the overflow threshold", "[operation][expm_multiply]") {
    // Eleven diagonal entries of the largest double: each max / 11 rounds up,
    // and their sum overflows, though the mean is max. With t = 1 / max the
    // result is e b.
    const double big = std::numeric_limits<double>::max();
    const std::size_t n = 11;
    mat::dense2D<double> A(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) A(i, j) = i == j ? big : 0.0;
    vec::dense_vector<double> b(n);
    for (std::size_t i = 0; i < n; ++i) b(i) = 1.0;
    const auto y = expm_multiply(A, b, 1.0 / big);
    for (std::size_t i = 0; i < n; ++i) CHECK(std::abs(y(i) / std::exp(1.0) - 1.0) <= 1e-14);
}

TEST_CASE("expm_multiply: a shifted diagonal beyond the overflow threshold", "[operation][expm_multiply]") {
    // diag(max, -max, -max) with t = 1 / max: mu = -max/3, so a_00 - mu =
    // 4 max / 3 overflows, though e^{tA} b = (e, 1/e, 1/e) for b all ones.
    const double big = std::numeric_limits<double>::max();
    mat::dense2D<double> A(3, 3);
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j) A(i, j) = 0.0;
    A(0, 0) = big; A(1, 1) = -big; A(2, 2) = -big;
    vec::dense_vector<double> b(3);
    for (std::size_t i = 0; i < 3; ++i) b(i) = 1.0;
    const auto y = expm_multiply(A, b, 1.0 / big);
    CHECK(std::abs(y(0) / std::exp(1.0) - 1.0) <= 1e-13);
    CHECK(std::abs(y(1) / std::exp(-1.0) - 1.0) <= 1e-13);
    CHECK(std::abs(y(2) / std::exp(-1.0) - 1.0) <= 1e-13);
}

TEST_CASE("expm_multiply: a complex mean diagonal at the overflow threshold (issue 1105)",
          "[operation][expm_multiply]") {
    // As the real case above, part by part: eleven diagonal entries of
    // (max, -max / 2), whose sum overflows in both parts though the mean does
    // not. The mean is formed relative to the largest part, each part clamped.
    // With t = 1 / max the result is e^{1 - i/2} b.
    const double big = std::numeric_limits<double>::max();
    const std::size_t n = 11;
    mat::dense2D<C> A(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) A(i, j) = i == j ? C(big, -big / 2) : C(0.0);
    vec::dense_vector<C> b(n);
    for (std::size_t i = 0; i < n; ++i) b(i) = C(1.0);
    const auto y = expm_multiply(A, b, C(1.0 / big));
    const C expect = std::exp(C(1.0, -0.5));
    for (std::size_t i = 0; i < n; ++i) CHECK(std::abs(y(i) / expect - 1.0) <= 1e-14);
}
