// MTL5 -- Tests for normest1, the Frechet derivatives of expm, logm and sqrtm,
// and their condition number estimates (#650, phase 4)
#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
#include <mtl/mtl.hpp>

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
double norm1(const mat::dense2D<T>& A) {
    double best = 0;
    for (std::size_t j = 0; j < A.num_cols(); ++j) {
        double s = 0;
        for (std::size_t i = 0; i < A.num_rows(); ++i) s += std::abs(A(i, j));
        best = std::max(best, s);
    }
    return best;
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

template <typename T>
mat::dense2D<T> axpy(const mat::dense2D<T>& A, double h, const mat::dense2D<T>& E) {
    mat::dense2D<T> R(A.num_rows(), A.num_cols());
    for (std::size_t i = 0; i < A.num_rows(); ++i)
        for (std::size_t j = 0; j < A.num_cols(); ++j) R(i, j) = A(i, j) + T(h) * E(i, j);
    return R;
}

/// A with eigenvalues in [1, 3], nonnormal: logm and sqrtm are well defined.
mat::dense2D<double> positive_spectrum(std::size_t n, std::mt19937_64& g) {
    auto A = random<double>(n, n, g, 0.6);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < i; ++j) A(i, j) = 0.1 * A(i, j);
    for (std::size_t i = 0; i < n; ++i) A(i, i) = 1.0 + 2.0 * double(i) / double(n);
    return A;
}

} // namespace

TEST_CASE("normest1: estimates of the 1-norm", "[operation][normest1]") {
    std::mt19937_64 g(61);
    int exact = 0, total = 0;
    for (std::size_t n : {1u, 2u, 3u, 5u, 10u, 30u, 60u}) {
        for (int rep = 0; rep < 5; ++rep) {
            const auto A = random<double>(n, n, g);
            const double est = normest1(A), nrm = norm1(A);
            INFO("n = " << n);
            CHECK(est <= nrm * (1 + 1e-14));   // a lower bound
            CHECK(est >= nrm / 3);
            ++total;
            if (est >= nrm * (1 - 1e-14)) ++exact;
            const auto Ac = random<C>(n, n, g);
            const double ec = normest1(Ac), nc = norm1(Ac);
            CHECK(ec <= nc * (1 + 1e-14));
            CHECK(ec >= nc / 3);
        }
    }
    // Random matrices have nearly equal column sums, the hard case for the
    // estimator; it was exact for 22 of these 35 (measured), so require half.
    CHECK(exact * 2 >= total);

    // A dominant column is found exactly.
    for (std::size_t n : {5u, 20u, 50u}) {
        auto A = random<double>(n, n, g);
        for (std::size_t i = 0; i < n; ++i) A(i, n / 2) = 10.0 * (i % 2 ? 1.0 : -1.0);
        CHECK(normest1(A) == norm1(A));
    }

    // The operator form: A^3 applied as three products.
    const std::size_t n = 12;
    const auto A = random<double>(n, n, g);
    mat::dense2D<double> At(n, n), A3(n, n), W(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) At(j, i) = A(i, j);
    mult(A, A, W);
    mult(W, A, A3);
    auto pow3 = [](const mat::dense2D<double>& M) {
        return [&M](const mat::dense2D<double>& X) {
            mat::dense2D<double> Y(X.num_rows(), X.num_cols()), Z(X.num_rows(), X.num_cols());
            mult(M, X, Y); mult(M, Y, Z); mult(M, Z, Y);
            return Y;
        };
    };
    const double est = normest1<double>(n, pow3(A), pow3(At));
    CHECK(est <= norm1(A3) * (1 + 1e-13));
    CHECK(est >= norm1(A3) / 3);

    CHECK(normest1(mat::dense2D<double>(0, 0)) == 0.0);
    mat::dense2D<double> Z(4, 4);
    for (std::size_t i = 0; i < 4; ++i)
        for (std::size_t j = 0; j < 4; ++j) Z(i, j) = 0.0;
    CHECK(normest1(Z) == 0.0);
    REQUIRE_THROWS_AS(normest1(mat::dense2D<double>(2, 3)), std::invalid_argument);
}

TEST_CASE("frechet: divided differences at a diagonal matrix", "[operation][frechet]") {
    // At A = diag(a), L_f(A, E)_ij = E_ij f[a_i, a_j], the divided difference
    // (f(a_i) - f(a_j)) / (a_i - a_j), and f'(a_i) on the diagonal.
    std::mt19937_64 g(67);
    const std::size_t n = 5;
    std::vector<double> a = {0.5, 1.25, 2.0, 3.5, 4.0};
    mat::dense2D<double> A(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) A(i, j) = i == j ? a[i] : 0.0;
    const auto E = random<double>(n, n, g);
    auto dd = [&](auto f, auto fp, std::size_t i, std::size_t j) {
        return i == j ? fp(a[i]) : (f(a[i]) - f(a[j])) / (a[i] - a[j]);
    };
    const auto Le = expm_frechet(A, E).L;
    const auto Ll = logm_frechet(A, E).L;
    const auto Ls = sqrtm_frechet(A, E).L;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            const double we = E(i, j) * dd([](double x) { return std::exp(x); }, [](double x) { return std::exp(x); }, i, j);
            const double wl = E(i, j) * dd([](double x) { return std::log(x); }, [](double x) { return 1 / x; }, i, j);
            const double ws = E(i, j) / (std::sqrt(a[i]) + std::sqrt(a[j]));
            CHECK(std::abs(Le(i, j) - we) <= 1e-13 * std::max(1.0, std::abs(we)) * 60);
            CHECK(std::abs(Ll(i, j) - wl) <= 1e-14 * 20);
            CHECK(std::abs(Ls(i, j) - ws) <= 1e-15 * 10);
        }
}

TEST_CASE("frechet: central differences at nonnormal matrices", "[operation][frechet]") {
    std::mt19937_64 g(71);
    for (std::size_t n : {2u, 4u, 7u}) {
        INFO("n = " << n);
        const auto A = positive_spectrum(n, g);
        const auto E = random<double>(n, n, g);
        const double h = 1e-5;
        auto central = [&](auto f) {
            const auto P = f(axpy(A, h, E)), M = f(axpy(A, -h, E));
            mat::dense2D<double> D(n, n);
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = 0; j < n; ++j) D(i, j) = (P(i, j) - M(i, j)) / (2 * h);
            return D;
        };
        const auto fe = expm_frechet(A, E);
        CHECK(rel(fe.F, expm(A)) <= 1e-15);
        CHECK(rel(fe.L, central([](const auto& X) { return expm(X); })) <= 1e-8);
        const auto fl = logm_frechet(A, E);
        CHECK(rel(fl.F, logm(A)) <= 1e-14);
        CHECK(rel(fl.L, central([](const auto& X) { return logm(X); })) <= 1e-8);
        const auto fs = sqrtm_frechet(A, E);
        CHECK(rel(fs.F, sqrtm(A)) <= 1e-15);
        CHECK(rel(fs.L, central([](const auto& X) { return sqrtm(X); })) <= 1e-8);

        // Complex.
        auto Ac = random<C>(n, n, g, 0.5);
        for (std::size_t i = 0; i < n; ++i) Ac(i, i) += C(2.0, 0.3);
        const auto Ec = random<C>(n, n, g);
        auto centralc = [&](auto f) {
            const auto P = f(axpy(Ac, h, Ec)), M = f(axpy(Ac, -h, Ec));
            mat::dense2D<C> D(n, n);
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = 0; j < n; ++j) D(i, j) = (P(i, j) - M(i, j)) / C(2 * h);
            return D;
        };
        CHECK(rel(expm_frechet(Ac, Ec).L, centralc([](const auto& X) { return expm(X); })) <= 1e-8);
        CHECK(rel(logm_frechet(Ac, Ec).L, centralc([](const auto& X) { return logm(X); })) <= 1e-8);
        CHECK(rel(sqrtm_frechet(Ac, Ec).L, centralc([](const auto& X) { return sqrtm(X); })) <= 1e-8);
    }
}

TEST_CASE("frechet: linear in E, exactly under powers of two", "[operation][frechet]") {
    // E is balanced against A by a power of two, so E and 2^k E give the same
    // block matrix, and L scales exactly.
    std::mt19937_64 g(73);
    const auto A = positive_spectrum(5, g);
    const auto E = random<double>(5, 5, g);
    mat::dense2D<double> E8(5, 5), Z(5, 5);
    for (std::size_t i = 0; i < 5; ++i)
        for (std::size_t j = 0; j < 5; ++j) { E8(i, j) = 8.0 * E(i, j); Z(i, j) = 0.0; }
    const auto L1 = expm_frechet(A, E).L, L8 = expm_frechet(A, E8).L;
    const auto M1 = logm_frechet(A, E).L, M8 = logm_frechet(A, E8).L;
    for (std::size_t i = 0; i < 5; ++i)
        for (std::size_t j = 0; j < 5; ++j) {
            CHECK(L8(i, j) == 8.0 * L1(i, j));
            CHECK(M8(i, j) == 8.0 * M1(i, j));
        }
    // E = 0: L = 0.
    const auto L0 = expm_frechet(A, Z).L;
    for (std::size_t i = 0; i < 5; ++i)
        for (std::size_t j = 0; j < 5; ++j) CHECK(L0(i, j) == 0.0);
    // The commuting direction: L_exp(A, A) = A e^A.
    const auto LA = expm_frechet(A, A).L;
    mat::dense2D<double> AeA(5, 5);
    mult(A, expm(A), AeA);
    CHECK(rel(LA, AeA) <= 1e-13);
}

TEST_CASE("frechet: condition number estimates against the exact Kronecker norm", "[operation][frechet]") {
    std::mt19937_64 g(79);
    const std::size_t n = 4;
    const auto A = positive_spectrum(n, g);
    // ||K(A)||_1 exactly: the largest 1-norm of L_f(A, e_i e_j^T).
    auto exact = [&](auto deriv, const mat::dense2D<double>& FA) {
        double best = 0;
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) {
                mat::dense2D<double> E(n, n);
                for (std::size_t a = 0; a < n; ++a)
                    for (std::size_t b = 0; b < n; ++b) E(a, b) = (a == i && b == j) ? 1.0 : 0.0;
                const auto L = deriv(E);
                double s = 0;
                for (std::size_t a = 0; a < n; ++a)
                    for (std::size_t b = 0; b < n; ++b) s += std::abs(L(a, b));
                best = std::max(best, s);
            }
        return best * norm1(A) / norm1(FA);
    };
    const double ce = expm_cond(A), we = exact([&](const auto& E) { return expm_frechet(A, E).L; }, expm(A));
    const double cl = logm_cond(A), wl = exact([&](const auto& E) { return logm_frechet(A, E).L; }, logm(A));
    const double cs = sqrtm_cond(A), ws = exact([&](const auto& E) { return sqrtm_frechet(A, E).L; }, sqrtm(A));
    INFO("expm " << ce << " / " << we << ", logm " << cl << " / " << wl << ", sqrtm " << cs << " / " << ws);
    CHECK(ce <= we * (1 + 1e-10));
    CHECK(ce >= we / 3);
    CHECK(cl <= wl * (1 + 1e-10));
    CHECK(cl >= wl / 3);
    CHECK(cs <= ws * (1 + 1e-10));
    CHECK(cs >= ws / 3);

    // A scalar: cond(exp, a) = |a|, cond(log, a) = 1 / |log a|, cond(sqrt, a) = 1/2.
    mat::dense2D<double> S(1, 1);
    S(0, 0) = 3.0;
    CHECK(std::abs(expm_cond(S) - 3.0) <= 1e-14);
    CHECK(std::abs(logm_cond(S) - 1.0 / std::log(3.0)) <= 1e-14);
    CHECK(std::abs(sqrtm_cond(S) - 0.5) <= 1e-15);
}

TEST_CASE("frechet: errors", "[operation][frechet]") {
    mat::dense2D<double> A(2, 2), E(3, 3);
    A(0, 0) = 1.0; A(0, 1) = 0.0; A(1, 0) = 0.0; A(1, 1) = -1.0;
    REQUIRE_THROWS_AS(expm_frechet(A, E), std::invalid_argument);
    mat::dense2D<double> E2(2, 2);
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 2; ++j) E2(i, j) = 1.0;
    REQUIRE_THROWS_AS(logm_frechet(A, E2), std::domain_error);
    REQUIRE_THROWS_AS(sqrtm_frechet(A, E2), std::domain_error);
    REQUIRE_THROWS_AS(logm_cond(A), std::domain_error);
}

TEST_CASE("normest1: a product that overflows", "[operation][normest1]") {
    // (A^3 for a skew A of norm 1e300) overflows, and the next product meets
    // infinity times zero. The estimate is infinity, not the 0 that skipping
    // the NaN column sums gave.
    mat::dense2D<double> A(2, 2);
    A(0, 0) = 0.0; A(0, 1) = 1e300; A(1, 0) = -1e300; A(1, 1) = 0.0;
    auto cube = [&](bool adj) {
        return [&, adj](const mat::dense2D<double>& X) {
            mat::dense2D<double> Y = X;
            for (int i = 0; i < 3; ++i) {
                mat::dense2D<double> Z(2, X.num_cols());
                for (std::size_t r = 0; r < 2; ++r)
                    for (std::size_t c = 0; c < X.num_cols(); ++c)
                        Z(r, c) = (adj ? A(0, r) : A(r, 0)) * Y(0, c) + (adj ? A(1, r) : A(r, 1)) * Y(1, c);
                Y = Z;
            }
            return Y;
        };
    };
    const double e = normest1<double>(2, cube(false), cube(true));
    CHECK(e == std::numeric_limits<double>::infinity());
}

TEST_CASE("frechet: balancing, a zero f(A), and a perturbed Sylvester solve", "[operation][frechet]") {
    // A = [709], E = [1]: L = e^709 is finite, but balancing E up by 2^9 made
    // the block's derivative entry 512 e^709.
    {
        mat::dense2D<double> A(1, 1), E(1, 1);
        A(0, 0) = 709.0; E(0, 0) = 1.0;
        const auto r = expm_frechet(A, E);
        CHECK(std::abs(r.L(0, 0) / std::exp(709.0) - 1.0) <= 1e-13);
        CHECK(std::abs(r.F(0, 0) / std::exp(709.0) - 1.0) <= 1e-13);
    }
    // logm at I: log(I) = 0 and L = E, so the relative condition number is
    // infinite, not 0.
    {
        mat::dense2D<double> I(1, 1);
        I(0, 0) = 1.0;
        CHECK(logm_cond(I) == std::numeric_limits<double>::infinity());
        mat::dense2D<double> Z(0, 0);
        CHECK(logm_cond(Z) == 0.0);
    }
    // A nearly nilpotent A: sqrtm succeeds, and sylvester perturbs a pivot of
    // X L + L X = E. The derivative is not returned as if it solved it.
    {
        mat::dense2D<double> A(2, 2), E(2, 2);
        A(0, 0) = 1e-17; A(0, 1) = 1.0; A(1, 0) = 0.0; A(1, 1) = 1e-17;
        E(0, 0) = 1.0; E(0, 1) = 0.0; E(1, 0) = 0.0; E(1, 1) = 1.0;
        CHECK_THROWS_AS(sqrtm_frechet(A, E), std::runtime_error);
    }
}

TEST_CASE("normest1: a sparse matrix is not copied densely", "[operation][normest1]") {
    // The 1-D Laplacian of size 20000 as a compressed2D: ||A||_1 = 4. The
    // dense adjoint the matrix overload formed would take 3.2 GB.
    const std::size_t n = 20000;
    mat::compressed2D<double> A(n, n);
    {
        mat::inserter<mat::compressed2D<double>> ins(A, 3);
        for (std::size_t i = 0; i < n; ++i) {
            ins[i][i] << 2.0;
            if (i > 0) ins[i][i - 1] << -1.0;
            if (i + 1 < n) ins[i][i + 1] << -1.0;
        }
    }
    CHECK(std::abs(normest1(A) - 4.0) <= 1e-14);
}

TEST_CASE("expm_cond: a norm product beyond the overflow threshold", "[operation][frechet]") {
    // The condition number of exp at the scalar a is |a|: at a = 709,
    // ||L|| ||A|| = 709 e^709 overflows, though ||L|| / ||exp(A)|| does not.
    mat::dense2D<double> A(1, 1);
    A(0, 0) = 709.0;
    CHECK(std::abs(expm_cond(A) / 709.0 - 1.0) <= 1e-12);
}

TEST_CASE("frechet: condition number estimates for complex A against the exact Kronecker norm (issue 1105)",
          "[operation][frechet]") {
    // A complex A takes the adjoint operator A^H in normest1's second argument,
    // which the real tests do not tell from A^T.
    std::mt19937_64 g(83);
    const std::size_t n = 4;
    auto A = random<C>(n, n, g, 0.6);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < i; ++j) A(i, j) = 0.1 * A(i, j);
    for (std::size_t i = 0; i < n; ++i) A(i, i) = C(1.0 + 2.0 * double(i) / double(n), 0.3 * double(i));
    auto exact = [&](auto deriv, const mat::dense2D<C>& FA) {
        double best = 0;
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) {
                mat::dense2D<C> E(n, n);
                for (std::size_t a = 0; a < n; ++a)
                    for (std::size_t b = 0; b < n; ++b) E(a, b) = C((a == i && b == j) ? 1.0 : 0.0);
                const auto L = deriv(E);
                double s = 0;
                for (std::size_t a = 0; a < n; ++a)
                    for (std::size_t b = 0; b < n; ++b) s += std::abs(L(a, b));
                best = std::max(best, s);
            }
        return best * norm1(A) / norm1(FA);
    };
    const double ce = expm_cond(A), we = exact([&](const auto& E) { return expm_frechet(A, E).L; }, expm(A));
    const double cl = logm_cond(A), wl = exact([&](const auto& E) { return logm_frechet(A, E).L; }, logm(A));
    const double cs = sqrtm_cond(A), ws = exact([&](const auto& E) { return sqrtm_frechet(A, E).L; }, sqrtm(A));
    INFO("expm " << ce << " / " << we << ", logm " << cl << " / " << wl << ", sqrtm " << cs << " / " << ws);
    CHECK(ce <= we * (1 + 1e-10));
    CHECK(ce >= we / 3);
    CHECK(cl <= wl * (1 + 1e-10));
    CHECK(cl >= wl / 3);
    CHECK(cs <= ws * (1 + 1e-10));
    CHECK(cs >= ws / 3);
}

TEST_CASE("sqrtm_cond: a perturbed Sylvester solve throws (issue 1105)", "[operation][frechet]") {
    // X L + L X = E with X = sqrtm(A) nearly singular: a perturbed pivot means
    // the derivative is not determined, and sqrtm_cond says so.
    mat::dense2D<double> A(2, 2);
    A(0, 0) = 1e-17; A(0, 1) = 1.0; A(1, 0) = 0.0; A(1, 1) = 1e-17;
    CHECK_THROWS_AS(sqrtm_cond(A), std::runtime_error);
}

TEST_CASE("sqrtm_cond: one Schur form gives the derivatives at A and A^H (issue 1105)", "[operation][frechet]") {
    // sqrtm_cond solves X L + L X = E from one Schur form of X = sqrtm(A), and
    // takes the derivative at A^H as L(A, E^H)^H. Both must agree with
    // sqrtm_frechet, which factors X (or sqrtm(A^H)) on every call. The real A
    // has a complex pair, so its Schur form is quasi-triangular.
    std::mt19937_64 g(97);
    const std::size_t n = 5;
    auto check = [&](const auto& A) {
        using T = typename std::decay_t<decltype(A)>::value_type;
        const auto X = sqrtm(A);
        const detail::frechet_impl::sqrtm_derivative<void, T> L(X);
        mat::dense2D<T> Ah(n, n);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) {
                if constexpr (std::is_same_v<T, C>) Ah(i, j) = std::conj(A(j, i));
                else Ah(i, j) = A(j, i);
            }
        for (int k = 0; k < 3; ++k) {
            const auto E = random<T>(n, n, g);
            CHECK(rel(L.at_a(E), sqrtm_frechet(A, E).L) <= 1e-12);
            CHECK(rel(L.at_ah(E), sqrtm_frechet(Ah, E).L) <= 1e-12);
        }
        // An E whose basis change overflows goes to sylvester(), which scales
        // it: the triangular solve would see an infinite right-hand side.
        mat::dense2D<T> Eb(n, n);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) Eb(i, j) = T(0.9 * std::numeric_limits<double>::max());
        const auto Lb = L.at_a(Eb);
        const auto Rb = sqrtm_frechet(A, Eb).L;
        bool finite = true;
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) finite = finite && std::isfinite(std::abs(Lb(i, j)));
        CHECK(finite);
        // rel squares the entries, which would overflow here: compare copies
        // scaled down by the same power of two (exact).
        auto down = [&](const mat::dense2D<T>& M) {
            mat::dense2D<T> D(n, n);
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = 0; j < n; ++j) D(i, j) = M(i, j) * T(0x1.0p-600);
            return D;
        };
        CHECK(rel(down(Lb), down(Rb)) <= 1e-12);
    };

    auto Ar = positive_spectrum(n, g);
    Ar(0, 1) = 0.8;
    Ar(1, 0) = -0.8;   // eigenvalues 1 +- 0.8i (with the 1.4 beside them)
    const auto [Q, T] = schur(sqrtm(Ar));
    bool quasi = false;
    for (std::size_t i = 0; i + 1 < n; ++i) quasi = quasi || T(i + 1, i) != 0.0;
    REQUIRE(quasi);
    check(Ar);

    auto Ac = random<C>(n, n, g, 0.6);
    for (std::size_t i = 0; i < n; ++i) Ac(i, i) = C(1.0 + 2.0 * double(i) / double(n), 0.3 * double(i));
    check(Ac);
}

TEST_CASE("normest1: the number of columns t (issue 1105)", "[operation][normest1]") {
    std::mt19937_64 g(89);
    const std::size_t n = 6;
    const auto A = random<double>(n, n, g);
    const double nrm = norm1(A);
    REQUIRE_THROWS_AS(normest1(A, 0), std::invalid_argument);
    // t = 1: one column, so the check for parallel columns is skipped.
    const double e1 = normest1(A, 1);
    CHECK(e1 <= nrm * (1 + 1e-14));
    CHECK(e1 >= nrm / 3);
    // t >= n is clamped to n: with n columns the estimate is exact.
    CHECK(normest1(A, n) == normest1(A, n + 5));
    CHECK(std::abs(normest1(A, n + 5) - nrm) <= nrm * 1e-14);
}
