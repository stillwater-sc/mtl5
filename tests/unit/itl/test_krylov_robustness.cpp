// Krylov solvers: the iteration-control and robustness findings of issue 924
// (QA sweep #913).
//
//   - bicg and qmr build the shadow sequence with A^H, and converge on complex
//     non-Hermitian systems; tfqmr compiles and converges for complex; every
//     solver has a complex test;
//   - the dot-product solvers are scale-safe in float: b = 1e-30 and 1e30;
//   - a power-of-two scale changes nothing, bit for bit, when it takes effect;
//   - x may alias b;
//   - a NaN or Inf in b stops at once with error 6 (basic_iteration::non_finite);
//   - gmres leaves x finite on a singular inconsistent system, and reports it;
//   - bicgstab_ell rejects ell = 0; cg and bicg report rho == 0;
//   - minres records a zero M-norm residual instead of a stale state;
//   - empty systems; basic_iteration's first(), operator++(int), converged_now.
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <mtl/mat/compressed2D.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/mat/inserter.hpp>
#include <mtl/vec/dense_vector.hpp>
#include <mtl/itl/itl.hpp>

using namespace mtl;

namespace {

// Every solver, called the same way. `hpd` marks the ones that need a
// Hermitian positive definite (cg) or Hermitian (minres) operator.
template <typename Mat, typename Vec, typename PC, typename Iter>
struct solver {
    std::string name;
    bool hpd;
    std::function<int(const Mat&, Vec&, const Vec&, const PC&, Iter&)> run;
};

template <typename Mat, typename Vec, typename PC, typename Iter>
std::vector<solver<Mat, Vec, PC, Iter>> all_solvers() {
    using S = solver<Mat, Vec, PC, Iter>;
    return {
        S{"cg", true, [](const Mat& A, Vec& x, const Vec& b, const PC& M, Iter& it) { return itl::cg(A, x, b, M, it); }},
        S{"minres", true, [](const Mat& A, Vec& x, const Vec& b, const PC& M, Iter& it) { return itl::minres(A, x, b, M, it); }},
        S{"bicg", false, [](const Mat& A, Vec& x, const Vec& b, const PC& M, Iter& it) { return itl::bicg(A, x, b, M, it); }},
        S{"bicgstab", false, [](const Mat& A, Vec& x, const Vec& b, const PC& M, Iter& it) { return itl::bicgstab(A, x, b, M, it); }},
        S{"cgs", false, [](const Mat& A, Vec& x, const Vec& b, const PC& M, Iter& it) { return itl::cgs(A, x, b, M, it); }},
        S{"qmr", false, [](const Mat& A, Vec& x, const Vec& b, const PC& M, Iter& it) { return itl::qmr(A, x, b, M, it); }},
        S{"tfqmr", false, [](const Mat& A, Vec& x, const Vec& b, const PC& M, Iter& it) { return itl::tfqmr(A, x, b, M, it); }},
        S{"bicgstab_ell(1)", false, [](const Mat& A, Vec& x, const Vec& b, const PC& M, Iter& it) { return itl::bicgstab_ell(A, x, b, M, it, 1); }},
        S{"bicgstab_ell(2)", false, [](const Mat& A, Vec& x, const Vec& b, const PC& M, Iter& it) { return itl::bicgstab_ell(A, x, b, M, it, 2); }},
        S{"bicgstab_ell(3)", false, [](const Mat& A, Vec& x, const Vec& b, const PC& M, Iter& it) { return itl::bicgstab_ell(A, x, b, M, it, 3); }},
        S{"gmres", false, [](const Mat& A, Vec& x, const Vec& b, const PC& M, Iter& it) { return itl::gmres(A, x, b, M, it, 30); }},
        S{"idr_s", false, [](const Mat& A, Vec& x, const Vec& b, const PC& M, Iter& it) { return itl::idr_s(A, x, b, M, it, 2); }},
    };
}

// ||b - A x|| / ||b||, in double (or its complex), for a dense A.
template <typename Mat, typename Vec>
double dense_relres(const Mat& A, const Vec& x, const Vec& b) {
    using T = typename Vec::value_type;
    using W = std::conditional_t<is_complex_v<T>, std::complex<double>, double>;
    double r2 = 0, b2 = 0;
    for (std::size_t i = 0; i < b.size(); ++i) {
        W ax(0);
        for (std::size_t j = 0; j < x.size(); ++j) ax += W(A(i, j)) * W(x(j));
        r2 += std::norm(W(b(i)) - ax);
        b2 += std::norm(W(b(i)));
    }
    return std::sqrt(r2 / b2);
}

using C = std::complex<double>;

// A complex non-Hermitian matrix with a dominant diagonal (test_gmres's).
mat::dense2D<C> complex_nonhermitian(std::size_t n) {
    mat::dense2D<C> A(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            A(i, j) = (i == j) ? C(4.0 + double(i), 1.0)
                               : C(double((i + 2 * j) % 3) - 1.0, double((2 * i + j) % 5) / 4.0 - 0.5);
    return A;
}

// B^H B + n I: Hermitian positive definite.
mat::dense2D<C> complex_hpd(std::size_t n) {
    const auto B = complex_nonhermitian(n);
    mat::dense2D<C> A(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            C s(i == j ? double(n) : 0.0);
            for (std::size_t k = 0; k < n; ++k) s += std::conj(B(k, i)) * B(k, j);
            A(i, j) = s;
        }
    return A;
}

vec::dense_vector<C> complex_rhs(std::size_t n) {
    vec::dense_vector<C> b(n);
    for (std::size_t i = 0; i < n; ++i) b(i) = C(1.0 + double(i), -double(i % 2));
    return b;
}

// tridiag(-1, 4, -1), n x n, in T: symmetric positive definite.
template <typename T>
mat::compressed2D<T> tridiag(std::size_t n) {
    mat::compressed2D<T> A(n, n);
    {
        // The inserter finalizes A when it goes out of scope, before the return.
        mat::inserter<mat::compressed2D<T>> ins(A);
        for (std::size_t i = 0; i < n; ++i) {
            if (i > 0) ins[i][i - 1] << T(-1);
            ins[i][i] << T(4);
            if (i + 1 < n) ins[i][i + 1] << T(-1);
        }
    }
    return A;
}

template <typename T>
double sparse_relres(const mat::compressed2D<T>& A, const vec::dense_vector<T>& x,
                     const vec::dense_vector<T>& b) {
    const auto& rp = A.ref_major(); const auto& ci = A.ref_minor(); const auto& d = A.ref_data();
    // In long double, so the squares of b = 1e30 do not overflow.
    long double r2 = 0, b2 = 0;
    for (std::size_t i = 0; i < b.size(); ++i) {
        long double ax = 0;
        for (std::size_t k = rp[i]; k < rp[i + 1]; ++k) ax += (long double)d[k] * (long double)x(ci[k]);
        const long double ri = (long double)b(i) - ax;
        r2 += ri * ri;
        b2 += (long double)b(i) * (long double)b(i);
    }
    return double(std::sqrt(r2 / b2));
}

// Swaps the two entries: r^T M^-1 r = 2 r0 r1, which is 0 for r = (1, 0).
struct swap_pc {
    template <typename X, typename B>
    void solve(X& x, const B& b) const { x(0) = b(1); x(1) = b(0); }
    template <typename X, typename B>
    void adjoint_solve(X& x, const B& b) const { solve(x, b); }
};

// M^-1 = 0.
struct zero_pc {
    template <typename X, typename B>
    void solve(X& x, const B&) const { for (std::size_t i = 0; i < x.size(); ++i) x(i) = 0; }
    template <typename X, typename B>
    void adjoint_solve(X& x, const B& b) const { solve(x, b); }
};

// A complex matrix-free operator: A * x, and trans(A) the plain transpose,
// found by ADL. bicg and qmr form A^H x = conj(A^T conj(x)) from it.
struct complex_op {
    const mat::dense2D<std::complex<double>>& A;
    std::size_t num_rows() const { return A.num_rows(); }
    std::size_t num_cols() const { return A.num_cols(); }
    vec::dense_vector<std::complex<double>> operator*(const vec::dense_vector<std::complex<double>>& x) const {
        vec::dense_vector<std::complex<double>> y(A.num_rows(), std::complex<double>(0));
        for (std::size_t i = 0; i < A.num_rows(); ++i)
            for (std::size_t j = 0; j < A.num_cols(); ++j) y(i) += A(i, j) * x(j);
        return y;
    }
};
struct complex_op_t {
    const mat::dense2D<std::complex<double>>& A;
    vec::dense_vector<std::complex<double>> operator*(const vec::dense_vector<std::complex<double>>& x) const {
        vec::dense_vector<std::complex<double>> y(A.num_cols(), std::complex<double>(0));
        for (std::size_t i = 0; i < A.num_rows(); ++i)
            for (std::size_t j = 0; j < A.num_cols(); ++j) y(j) += A(i, j) * x(i);
        return y;
    }
};
inline complex_op_t trans(const complex_op& op) { return complex_op_t{op.A}; }

} // namespace

TEST_CASE("bicg and qmr with a complex matrix-free operator (issue 924)", "[itl][krylov][complex][924]") {
    using M = mat::dense2D<C>;
    using V = vec::dense_vector<C>;
    const std::size_t n = 12;
    const M A = complex_nonhermitian(n);
    const complex_op op{A};
    const V b = complex_rhs(n);
    const itl::pc::identity<M> I(A);
    {
        V x(n, C(0));
        itl::basic_iteration<double> iter(b, 200, 1e-12);
        CHECK(itl::bicg(op, x, b, I, iter) == 0);
        CHECK(dense_relres(A, x, b) < 1e-10);
    }
    {
        V x(n, C(0));
        itl::basic_iteration<double> iter(b, 200, 1e-12);
        CHECK(itl::qmr(op, x, b, I, iter) == 0);
        CHECK(dense_relres(A, x, b) < 1e-10);
    }
}

TEST_CASE("Krylov solvers converge on complex systems (issue 924)", "[itl][krylov][complex][924]") {
    // bicg and qmr used A^T for the shadow sequence while the dots conjugate:
    // on a 3x3 non-Hermitian complex system they stopped at max_iter with a
    // residual of about 2, while cgs and gmres converged in 3 iterations.
    // tfqmr did not compile for a complex value type.
    using M  = mat::dense2D<C>;
    using V  = vec::dense_vector<C>;
    using It = itl::basic_iteration<double>;
    for (const std::size_t n : {3u, 6u, 12u}) {
        const M A  = complex_nonhermitian(n);
        const M H  = complex_hpd(n);
        const V b  = complex_rhs(n);
        SECTION("identity PC, n = " + std::to_string(n)) {
            const itl::pc::identity<M> I(A);
            for (const auto& s : all_solvers<M, V, itl::pc::identity<M>, It>()) {
                INFO(s.name << ", n = " << n);
                const M& Op = s.hpd ? H : A;
                V x(n, C(0));
                It iter(b, 200, 1e-12);
                CHECK(s.run(Op, x, b, I, iter) == 0);
                CHECK(dense_relres(Op, x, b) < 1e-10);
            }
        }
        SECTION("diagonal PC (adjoint_solve conjugates), n = " + std::to_string(n)) {
            for (const auto& s : all_solvers<M, V, itl::pc::diagonal<M>, It>()) {
                INFO(s.name << ", n = " << n);
                const M& Op = s.hpd ? H : A;
                const itl::pc::diagonal<M> D(Op);
                V x(n, C(0));
                It iter(b, 200, 1e-12);
                CHECK(s.run(Op, x, b, D, iter) == 0);
                CHECK(dense_relres(Op, x, b) < 1e-10);
            }
        }
    }
}

TEST_CASE("BiCG and QMR on a complex system take at most n iterations (issue 924)",
          "[itl][krylov][complex][924]") {
    // In exact arithmetic both terminate in n steps; with A^T they did not
    // converge at all.
    using M = mat::dense2D<C>;
    using V = vec::dense_vector<C>;
    const std::size_t n = 3;
    const M A = complex_nonhermitian(n);
    const V b = complex_rhs(n);
    const itl::pc::identity<M> I(A);
    {
        V x(n, C(0));
        itl::basic_iteration<double> iter(b, 200, 1e-10);
        CHECK(itl::bicg(A, x, b, I, iter) == 0);
        CHECK(iter.iterations() <= 2 * int(n));
    }
    {
        V x(n, C(0));
        itl::basic_iteration<double> iter(b, 200, 1e-10);
        CHECK(itl::qmr(A, x, b, I, iter) == 0);
        CHECK(iter.iterations() <= 2 * int(n));
    }
}

TEST_CASE("BiCGSTAB(1) on a complex system tracks BiCGSTAB (issue 924)",
          "[itl][krylov][complex][bicgstab_ell][924]") {
    // The MR part took r_0^H r_j where it needs r_j^H r_0: the conjugate of
    // the minimizing coefficient. It still converged, slowly: 47 iterations at
    // n = 40 where BiCGSTAB, which BiCGSTAB(1) is mathematically, takes 21.
    using M = mat::dense2D<C>;
    using V = vec::dense_vector<C>;
    for (const std::size_t n : {12u, 40u}) {
        INFO("n = " << n);
        M A(n, n);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
                A(i, j) = (i == j) ? C(1.0 + 0.1 * double(i), 2.0)
                                   : C(double((i + 2 * j) % 3) - 1.0, double((2 * i + j) % 5) / 4.0 - 0.5);
        const V b = complex_rhs(n);
        const itl::pc::identity<M> I(A);
        V x(n, C(0)), y(n, C(0));
        itl::basic_iteration<double> it_ell(b, 2000, 1e-10), it_ref(b, 2000, 1e-10);
        REQUIRE(itl::bicgstab_ell(A, x, b, I, it_ell, 1) == 0);
        REQUIRE(itl::bicgstab(A, y, b, I, it_ref) == 0);
        // The counts depend on rounding (contraction differs by platform: 2
        // apart on macOS ARM64 at n = 40), so the margin is a quarter of the
        // reference, at least 3. The wrong coefficient took 19 at n = 12 and
        // 47 at n = 40, against bounds of 16 and 26.
        const int margin = std::max(3, it_ref.iterations() / 4);
        CHECK(std::abs(it_ell.iterations() - it_ref.iterations()) <= margin);
    }
}

TEST_CASE("Krylov solvers are scale-safe in float (issue 924)", "[itl][krylov][scaling][924]") {
    // b = 1e-30 ones in float: dot(p, A p) underflowed to 0, so cg and
    // bicgstab reported a breakdown with x = 0. b = 1e20 or 1e30: the dots
    // overflowed and x was NaN after the full max_iter.
    using M  = mat::compressed2D<float>;
    using V  = vec::dense_vector<float>;
    using It = itl::basic_iteration<float>;
    const std::size_t n = 4;
    const M A = tridiag<float>(n);
    const itl::pc::identity<M> I(A);
    for (const float scale : {1e-30f, 1e-20f, 1.0f, 1e20f, 1e30f}) {
        V b(n);
        for (std::size_t i = 0; i < n; ++i) b(i) = scale * float(1 + i);
        for (const auto& s : all_solvers<M, V, itl::pc::identity<M>, It>()) {
            INFO(s.name << ", b = " << scale << " * (1, 2, 3, 4)");
            V x(n, 0.0f);
            It iter(b, 100, 1e-5f);
            CHECK(s.run(A, x, b, I, iter) == 0);
            CHECK(sparse_relres(A, x, b) < 1e-4);
        }
    }
}

TEST_CASE("The power-of-two scaling is exact (issue 924)", "[itl][krylov][scaling][924]") {
    // b 2^-600 in double is outside the band, so it is scaled near 1. Scaling
    // by a power of two rounds nothing, so the solve gives x 2^-600 bit for
    // bit, in the same number of iterations. Without the scaling the dots,
    // near 2^-1200, underflowed.
    using M  = mat::compressed2D<double>;
    using V  = vec::dense_vector<double>;
    using It = itl::basic_iteration<double>;
    const std::size_t n = 16;
    M A(n, n);
    {
        mat::inserter<M> ins(A);
        for (std::size_t i = 0; i < n; ++i) {
            if (i > 0) ins[i][i - 1] << -1.3;
            ins[i][i] << 4.0;
            if (i + 1 < n) ins[i][i + 1] << -0.7;
        }
    }
    const itl::pc::identity<M> I(A);
    V b(n), bt(n);
    for (std::size_t i = 0; i < n; ++i) {
        b(i)  = 1.0 + double(i % 5) / 7.0;
        bt(i) = std::ldexp(b(i), -600);
    }
    for (const auto& s : all_solvers<M, V, itl::pc::identity<M>, It>()) {
        // A is not symmetric (cg, minres). idr_s takes b's copy without the
        // scaling: it scales its own dots by their largest entry (#874), which
        // is not a power of two, so it promises no bit-identity across scales
        // (it differed under BLIS).
        if (s.hpd || s.name == "idr_s") continue;
        INFO(s.name);
        V x(n, 0.0), xt(n, 0.0);
        It iter(b, 200, 1e-10), itert(bt, 200, 1e-10);
        const int err  = s.run(A, x, b, I, iter);
        const int errt = s.run(A, xt, bt, I, itert);
        CHECK(err == 0);
        CHECK(errt == err);
        CHECK(itert.iterations() == iter.iterations());
        bool same = true;
        for (std::size_t i = 0; i < n; ++i)
            same = same && (xt(i) == std::ldexp(x(i), -600));
        CHECK(same);
    }
}

TEST_CASE("Scaling a huge b gives x0 back exactly (issue 924)", "[itl][krylov][scaling][924]") {
    // b = 1e30 in float is scaled down by about 2^-100. x0's entry 1e-37 would
    // underflow to 0 at that scale and not come back when x is scaled up on
    // exit; the scale stops where it stays normal. With max_iter = 0 no solver
    // makes a step, so x must be x0, bit for bit.
    using M  = mat::compressed2D<float>;
    using V  = vec::dense_vector<float>;
    using It = itl::basic_iteration<float>;
    const std::size_t n = 4;
    const M A = tridiag<float>(n);
    const itl::pc::identity<M> I(A);
    V b(n), x0(n, 0.0f);
    for (std::size_t i = 0; i < n; ++i) b(i) = 1e30f * float(1 + i);
    x0(0) = 1e-37f;
    x0(2) = -3.0f;
    for (const auto& s : all_solvers<M, V, itl::pc::identity<M>, It>()) {
        INFO(s.name);
        V x = x0;
        It iter(b, 0, 1e-5f);
        (void)s.run(A, x, b, I, iter);
        bool same = true;
        for (std::size_t i = 0; i < n; ++i) same = same && (x(i) == x0(i));
        CHECK(same);
    }
}

TEST_CASE("Scaling a tiny b respects both bounds on x (issue 924)", "[itl][krylov][scaling][924]") {
    // b = (2^-100, 0) wants a scale of 2^100. x0 = (2^127, 2^-149): 2^127
    // allows at most 2^-1 before it overflows, and the subnormal 2^-149 allows
    // no scaling down. The range is empty, so nothing is scaled. Clamping to
    // one bound and then the other picked 2^23, and x(0) became inf (#927
    // review). With max_iter = 0, x must be x0, bit for bit.
    using M  = mat::compressed2D<float>;
    using V  = vec::dense_vector<float>;
    using It = itl::basic_iteration<float>;
    M A(2, 2);
    {
        mat::inserter<M> ins(A);
        ins[0][0] << 1.0f;
        ins[1][1] << 1.0f;
    }
    const itl::pc::identity<M> I(A);
    V b(2, 0.0f), x0(2);
    b(0)  = std::ldexp(1.0f, -100);
    x0(0) = std::ldexp(1.0f, 127);
    x0(1) = std::numeric_limits<float>::denorm_min();
    for (const auto& s : all_solvers<M, V, itl::pc::identity<M>, It>()) {
        INFO(s.name);
        V x = x0;
        It iter(b, 0, 1e-5f);
        (void)s.run(A, x, b, I, iter);
        CHECK(x(0) == x0(0));
        CHECK(x(1) == x0(1));
    }
}

TEST_CASE("Scaling bounds x by its parts, not its modulus (issue 924)", "[itl][krylov][scaling][complex][924]") {
    // complex<float> x0(0) = max + max i: its modulus overflows to inf,
    // which gave no overflow bound, so b = (2^-100, 0) scaled x by 2^100 and
    // both parts became inf (#927 review). The parts bound the scale at
    // 2^-1, the opposite direction, so nothing is scaled. With max_iter = 0,
    // x must be x0, bit for bit.
    using CF = std::complex<float>;
    using M  = mat::compressed2D<CF>;
    using V  = vec::dense_vector<CF>;
    using It = itl::basic_iteration<float>;
    M A(2, 2);
    {
        mat::inserter<M> ins(A);
        ins[0][0] << CF(1.0f);
        ins[1][1] << CF(1.0f);
    }
    const itl::pc::identity<M> I(A);
    const float big = std::numeric_limits<float>::max();   // 2^127 (2 - 2^-23)
    V b(2, CF(0.0f)), x0(2, CF(0.0f));
    b(0)  = CF(std::ldexp(1.0f, -100));
    x0(0) = CF(big, big);
    x0(1) = CF(0.0f, 3.0f);
    for (const auto& s : all_solvers<M, V, itl::pc::identity<M>, It>()) {
        INFO(s.name);
        V x = x0;
        It iter(1.0f, 0, 1e-5f);
        (void)s.run(A, x, b, I, iter);
        CHECK(x(0) == x0(0));
        CHECK(x(1) == x0(1));
    }
}

TEST_CASE("x may alias b (issue 924)", "[itl][krylov][alias][924]") {
    // The solvers re-read b in their true-residual checks after writing x:
    // cg(A, x, x, M, iter) on a 4x4 SPD system returned error 1 and x ~ 6e12.
    using M  = mat::compressed2D<double>;
    using V  = vec::dense_vector<double>;
    using It = itl::basic_iteration<double>;
    const std::size_t n = 4;
    const M A = tridiag<double>(n);
    const itl::pc::identity<M> I(A);
    V b(n);
    for (std::size_t i = 0; i < n; ++i) b(i) = 1.0 + double(i);
    for (const auto& s : all_solvers<M, V, itl::pc::identity<M>, It>()) {
        INFO(s.name);
        V x = b;   // the right-hand side, and the starting guess
        It iter(b, 100, 1e-12);
        CHECK(s.run(A, x, x, I, iter) == 0);
        CHECK(sparse_relres(A, x, b) < 1e-10);
    }
}

TEST_CASE("A NaN or Inf in b stops at once (issue 924)", "[itl][krylov][nonfinite][924]") {
    // converged() is false for NaN, so only max_iter stopped the solver: cg
    // with a NaN in b ran all 100000 iterations and returned error 1.
    using M  = mat::compressed2D<double>;
    using V  = vec::dense_vector<double>;
    using It = itl::basic_iteration<double>;
    const std::size_t n = 4;
    const M A = tridiag<double>(n);
    const itl::pc::identity<M> I(A);
    for (const double bad : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
        V b(n, 1.0);
        b(1) = bad;
        for (const auto& s : all_solvers<M, V, itl::pc::identity<M>, It>()) {
            INFO(s.name << ", b(1) = " << bad);
            V x(n, 0.0);
            It iter(4.0, 100000, 1e-10);
            CHECK(s.run(A, x, b, I, iter) == It::non_finite);
            CHECK(iter.iterations() <= 1);
        }
    }
}

TEST_CASE("gmres on a singular system leaves x finite (issue 924)", "[itl][krylov][gmres][924]") {
    // A = [[1,1],[1,1]] is singular. With b = (1,0) the system is inconsistent:
    // the lucky-breakdown path divided by H(1,1) = 0 and wrote NaN into x.
    using M = mat::dense2D<double>;
    using V = vec::dense_vector<double>;
    M A(2, 2);
    A(0, 0) = A(0, 1) = A(1, 0) = A(1, 1) = 1.0;
    const itl::pc::identity<M> I(A);
    SECTION("inconsistent: a breakdown, x finite and the least-squares solution") {
        V b(2), x(2, 0.0);
        b(0) = 1.0; b(1) = 0.0;
        itl::basic_iteration<double> iter(b, 100, 1e-10);
        CHECK(itl::gmres(A, x, b, I, iter, 30) == 2);
        CHECK(std::isfinite(x(0)));
        CHECK(std::isfinite(x(1)));
        // The least-squares residual is (1,-1)/2: x(0) + x(1) = 1/2.
        CHECK(std::abs(x(0) + x(1) - 0.5) < 1e-14);
        CHECK(iter.iterations() < 100);
    }
    SECTION("consistent: converges") {
        V b(2, 1.0), x(2, 0.0);
        itl::basic_iteration<double> iter(b, 100, 1e-10);
        CHECK(itl::gmres(A, x, b, I, iter, 30) == 0);
        CHECK(std::abs(x(0) + x(1) - 1.0) < 1e-14);
    }
}

TEST_CASE("bicgstab_ell rejects ell = 0 (issue 924)", "[itl][krylov][bicgstab_ell][924]") {
    // gamma has size 1 at ell = 0, and gamma(1) was read: error 3 and x = 0,
    // silently.
    using M = mat::compressed2D<double>;
    using V = vec::dense_vector<double>;
    const M A = tridiag<double>(4);
    const itl::pc::identity<M> I(A);
    V b(4, 1.0), x(4, 0.0);
    itl::basic_iteration<double> iter(b, 100, 1e-10);
    CHECK_THROWS_AS(itl::bicgstab_ell(A, x, b, I, iter, 0), std::invalid_argument);
}

TEST_CASE("cg and bicg report rho == 0 for an unconverged r (issue 924)", "[itl][krylov][breakdown][924]") {
    // With an indefinite M, rho = r^T M^-1 r can be 0 for r != 0: alpha was 0,
    // the next beta 0 / 0, and x became NaN.
    using M = mat::dense2D<double>;
    using V = vec::dense_vector<double>;
    M A(2, 2);
    A(0, 0) = A(1, 1) = 1.0;
    A(0, 1) = A(1, 0) = 0.0;
    V b(2);
    b(0) = 1.0; b(1) = 0.0;
    const swap_pc P;
    {
        V x(2, 0.0);
        itl::basic_iteration<double> iter(b, 100, 1e-10);
        CHECK(itl::cg(A, x, b, P, iter) == 2);
        CHECK(x(0) == 0.0);
        CHECK(x(1) == 0.0);
    }
    {
        V x(2, 0.0);
        itl::basic_iteration<double> iter(b, 100, 1e-10);
        CHECK(itl::bicg(A, x, b, P, iter) == 2);
        CHECK(std::isfinite(x(0)));
        CHECK(std::isfinite(x(1)));
    }
}

TEST_CASE("minres records a zero M-norm residual (issue 924)", "[itl][krylov][minres][924]") {
    // beta == 0 returned without telling the iteration object, which kept the
    // error and residual of an earlier solve.
    using M = mat::compressed2D<double>;
    using V = vec::dense_vector<double>;
    const M A = tridiag<double>(4);
    V b(4, 1.0);
    SECTION("an exact x0: converged, error 0") {
        // b = 0 and x0 = 0: r0 = 0. The object carries an earlier failure.
        const itl::pc::identity<M> I(A);
        V x(4, 0.0), zero_b(4, 0.0);
        itl::basic_iteration<double> reused(1.0, 100, 1e-12);
        reused.fail(3, "an earlier solve");
        CHECK(itl::minres(A, x, zero_b, I, reused) == 0);
        CHECK(reused.is_finished());
        CHECK(reused.resid() == 0.0);
    }
    SECTION("M^-1 maps r0 to 0, r0 within atol: converged") {
        const zero_pc Z;
        V x(4, 0.0);
        itl::basic_iteration<double> iter(b, 100, 1e-12, 10.0);   // ||b|| = 2 <= atol
        CHECK(itl::minres(A, x, b, Z, iter) == 0);
        CHECK(iter.is_finished());
        CHECK(iter.resid() == 2.0);
    }
    SECTION("M^-1 maps r0 to 0: a breakdown") {
        const zero_pc Z;
        V x(4, 0.0);
        itl::basic_iteration<double> iter(b, 100, 1e-12);
        CHECK(itl::minres(A, x, b, Z, iter) == 2);
        CHECK(iter.is_finished());
    }
}

TEST_CASE("Every solver handles an empty system (issue 924)", "[itl][krylov][empty][924]") {
    using M  = mat::compressed2D<double>;
    using V  = vec::dense_vector<double>;
    using It = itl::basic_iteration<double>;
    const M A(0, 0);
    const itl::pc::identity<M> I(A);
    for (const auto& s : all_solvers<M, V, itl::pc::identity<M>, It>()) {
        INFO(s.name);
        V x(0), b(0);
        It iter(b, 100, 1e-10);
        CHECK(s.run(A, x, b, I, iter) == 0);
        CHECK(iter.iterations() == 0);
    }
}

TEST_CASE("basic_iteration: first, post-increment, converged_now, non-finite (issue 924)",
          "[itl][iteration][924]") {
    itl::basic_iteration<double> it(1.0, 3, 1e-2);
    CHECK(it.first());          // i = 0
    const auto old = it++;
    CHECK(old.iterations() == 0);
    CHECK(it.iterations() == 1);
    CHECK(it.first());          // i = 1
    ++it;
    CHECK_FALSE(it.first());    // i = 2

    // converged_now: only the convergence test, not the iteration limit.
    ++it; ++it;                 // i = 4 > max_iter
    CHECK_FALSE(it.converged_now(0.5));
    CHECK_FALSE(it.is_finished());
    CHECK(it.finished(0.5));    // the limit, in finished()
    CHECK(it.error_code() == 1);
    CHECK(it.converged_now(1e-3));
    CHECK(it.error_code() == 0);

    // A NaN or Inf residual finishes with non_finite, before the other tests.
    itl::basic_iteration<double> nan_it(1.0, 100, 1e-2);
    CHECK(nan_it.finished(std::numeric_limits<double>::quiet_NaN()));
    CHECK(nan_it.error_code() == itl::basic_iteration<double>::non_finite);
    nan_it.reset(1.0);
    CHECK(nan_it.finished(std::numeric_limits<double>::infinity()));
    CHECK(int(nan_it) == 6);
    nan_it.reset(1.0);
    CHECK_FALSE(nan_it.finished(std::numeric_limits<double>::max()));

    // cyclic_iteration reports it too.
    std::ostringstream out;
    itl::cyclic_iteration<double> cyc(1.0, 100, 1e-2, 10, 0.0, out);
    CHECK(cyc.finished(std::numeric_limits<double>::quiet_NaN()));
    CHECK(cyc.error_code() == 6);
    CHECK(out.str().find("iteration 0") != std::string::npos);
}

// ---------------------------------------------------------------------------
// Issue 1103: the preconditioner-scale tests that cg, bicg, bicgstab and
// minres had (issues 955, 958, 971), for the other solvers and for complex
// systems.
// ---------------------------------------------------------------------------

namespace {

/// M = diag(d) for a real or complex system, applied by division: scaled by
/// a power of two, exactly.
template <typename Real>
struct given_diagonal_1103 {
    vec::dense_vector<Real> d;
    template <typename VecX, typename VecB>
    void solve(VecX& z, const VecB& v) const {
        for (std::size_t i = 0; i < d.size(); ++i) z(i) = v(i) / d(i);
    }
    template <typename VecX, typename VecB>
    void adjoint_solve(VecX& z, const VecB& v) const { solve(z, v); }
};

template <typename T>
double max_rel_diff(const vec::dense_vector<T>& x, const vec::dense_vector<T>& ref) {
    // A NaN difference is infinitely far: std::max would keep the previous m
    // and let an all-NaN x pass as equal (issue 1103).
    double m = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double d = double(std::abs(x(i) - ref(i)) / std::abs(ref(i)));
        if (!(d <= std::numeric_limits<double>::max())) return std::numeric_limits<double>::infinity();
        m = std::max(m, d);
    }
    return m;
}

const double extreme_scales_1103[] = {0x1p300, 0x1p-300, 0x1p600, 0x1p-600, 0x1p900, 0x1p-900};

} // namespace

TEST_CASE("cgs, qmr, tfqmr, gmres and idr_s with a preconditioner scaled to 2^+-900 (issue 1103)",
          "[itl][krylov][scaling][1103]") {
    // Each converges in the iterations of s = 1. cgs and tfqmr keep its bits.
    // qmr, gmres and idr_s take a norm's scaled form beyond 2^+-512, which
    // rounds otherwise: within 1e-13 of s = 1 (8e-16 measured).
    using M = mat::compressed2D<double>;
    using V = vec::dense_vector<double>;
    using P = given_diagonal_1103<double>;
    using It = itl::basic_iteration<double>;
    const std::size_t n = 50;
    M A(n, n);
    {
        mat::inserter<M> ins(A);
        for (std::size_t i = 0; i < n; ++i) {
            ins[i][i] << 4.0;
            if (i > 0)     ins[i][i - 1] << -1.2;
            if (i + 1 < n) ins[i][i + 1] << -0.8;
        }
    }
    const V b(n, 1.0);
    struct case_t { const char* name; bool exact; std::function<int(V&, const P&, It&)> run; };
    const case_t cases[] = {
        {"cgs",   true,  [&](V& x, const P& P_, It& it) { return itl::cgs(A, x, b, P_, it); }},
        {"tfqmr", true,  [&](V& x, const P& P_, It& it) { return itl::tfqmr(A, x, b, P_, it); }},
        {"qmr",   false, [&](V& x, const P& P_, It& it) { return itl::qmr(A, x, b, P_, it); }},
        {"gmres", false, [&](V& x, const P& P_, It& it) { return itl::gmres(A, x, b, P_, it, 20); }},
        {"idr_s", false, [&](V& x, const P& P_, It& it) { return itl::idr_s(A, x, b, P_, it, 4); }},
    };
    for (const auto& c : cases) {
        CAPTURE(c.name);
        V x1(n, 0.0);
        It it1(b, 500, 1e-10);
        REQUIRE(c.run(x1, P{V(n, 4.0)}, it1) == 0);
        for (const double s : extreme_scales_1103) {
            CAPTURE(std::ilogb(s));
            V x(n, 0.0);
            It it(b, 500, 1e-10);
            REQUIRE(c.run(x, P{V(n, 4.0 * s)}, it) == 0);
            CHECK(it.iterations() == it1.iterations());
            if (c.exact) CHECK(max_rel_diff(x, x1) == 0.0);
            else         CHECK(max_rel_diff(x, x1) < 1e-13);
        }
    }
}

TEST_CASE("cg, bicgstab and minres on complex systems with a preconditioner scaled to 2^+-900 (issue 1103)",
          "[itl][krylov][scaling][complex][1103]") {
    // The rescaled branches (cg's p-hat^H A p-hat, bicgstab's t-hat^H t-hat,
    // minres's rescaled solve) scale a complex value part by part. Only bicg
    // reached them with a complex system. Each converges in the iterations of
    // s = 1, within 1e-13 of its x. cg and bicgstab keep the bits of s = 1
    // with MTL5's own kernels, but CI's BLIS lane differed in the last bits at
    // 2^+-600 and beyond, so bit equality is pinned for the real systems
    // (test_cg.cpp, test_bicgstab.cpp), not here. minres's M-norm takes its
    // scaled form at 2^+-600, which rounds otherwise.
    using M = mat::compressed2D<C>;
    using V = vec::dense_vector<C>;
    using P = given_diagonal_1103<double>;
    const std::size_t n = 24;
    M H(n, n), G(n, n);
    {
        mat::inserter<M> h(H), g(G);
        for (std::size_t i = 0; i < n; ++i) {
            h[i][i] << C(4.0, 0.0);
            g[i][i] << C(4.0, 0.5);
            if (i + 1 < n) {
                h[i][i + 1] << C(-1.0, 0.5);
                h[i + 1][i] << C(-1.0, -0.5);
                g[i][i + 1] << C(-1.2, 0.3);
                g[i + 1][i] << C(-0.8, -0.1);
            }
        }
    }
    V b(n);
    for (std::size_t i = 0; i < n; ++i) b(i) = C(1.0, double(i % 3) - 1.0);
    using It = itl::basic_iteration<double>;
    struct case_t { const char* name; std::function<int(V&, const P&, It&)> run; };
    const case_t cases[] = {
        {"cg",       [&](V& x, const P& P_, It& it) { return itl::cg(H, x, b, P_, it); }},
        {"bicgstab", [&](V& x, const P& P_, It& it) { return itl::bicgstab(G, x, b, P_, it); }},
        {"minres",   [&](V& x, const P& P_, It& it) { return itl::minres(H, x, b, P_, it); }},
    };
    for (const auto& c : cases) {
        CAPTURE(c.name);
        V x1(n, C(0.0));
        It it1(b, 500, 1e-10);
        REQUIRE(c.run(x1, P{vec::dense_vector<double>(n, 4.0)}, it1) == 0);
        for (const double s : extreme_scales_1103) {
            CAPTURE(std::ilogb(s));
            V x(n, C(0.0));
            It it(b, 500, 1e-10);
            REQUIRE(c.run(x, P{vec::dense_vector<double>(n, 4.0 * s)}, it) == 0);
            CHECK(it.iterations() == it1.iterations());
            CHECK(max_rel_diff(x, x1) < 1e-13);
        }
    }
}

TEST_CASE("basic_iteration<float> from a double vector (issue 1103)", "[itl][iteration][1103]") {
    // The vector constructor brace-initialized the float norm from the
    // vector's double norm: a narrowing error under clang, a warning under
    // gcc. reset(const V&) converted; the constructor does now too.
    const vec::dense_vector<double> r0(4, 0.5);   // ||r0|| = 1
    itl::basic_iteration<float> it(r0, 10, 1e-3f);
    CHECK(it.resid() == 1.0f);
    CHECK(it.finished(1e-4f));
    CHECK(it.error_code() == 0);
}
