#pragma once
// MTL5 -- normest1: a block estimate of the matrix 1-norm (#650, phase 4)
//
// normest1 estimates ||A||_1 = max_j sum_i |a_ij| from products A X and A^H Y
// with n x t blocks, without forming A: Higham & Tisseur (2000), Algorithm 2.4,
// the algorithm of MATLAB's normest1 and SciPy's onenormest. It is a lower
// bound, in practice within a factor 3 of the norm and often equal to it;
// each iteration costs one product with A and one with A^H, and at most itmax
// (5) iterations run.
//
// It is what makes an estimate of a condition number affordable when A is an
// operator, such as the Kronecker form of a Frechet derivative (n^2 x n^2,
// applied by one function evaluation per column), or a matrix power A^p
// applied as p products.
//
// The overload on a matrix applies it with mult(). The operator overload takes
// the size n and two callables, apply(X) -> A X and apply_adjoint(Y) -> A^H Y,
// on dense2D<T> blocks of n x t.
//
// The random starting columns and the resampling of parallel columns use a
// fixed seed, so the estimate is reproducible. Generic in the element type:
// abs (and, for complex T, the modulus by detail::cmod) of the real type.
#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>
#include <mtl/concepts/matrix.hpp>
#include <mtl/concepts/scalar.hpp>
#include <mtl/concepts/magnitude.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/operation/mult.hpp>
#include <mtl/operation/norms.hpp>
#include <mtl/detail/complex_qr.hpp>

namespace mtl {

namespace detail::normest1_impl {

template <typename T> struct real_of { using type = T; };
template <typename R> struct real_of<std::complex<R>> { using type = R; };

template <typename T>
typename real_of<T>::type mag(const T& x) {
    if constexpr (is_complex_v<T>) return cmod(x);
    else { using std::abs; return abs(x); }
}

/// sign(y): y / |y|, and 1 for y = 0.
template <typename T>
T sign_of(const T& y) {
    using R = typename real_of<T>::type;
    if constexpr (is_complex_v<T>) {
        const R a = cmod(y);
        return a > R(0) ? T(y.real() / a, y.imag() / a) : T(R(1));
    } else {
        return y < T(0) ? T(-1) : T(1);
    }
}

template <typename T>
typename real_of<T>::type column_one_norm(const mat::dense2D<T>& Y, std::size_t j) {
    using R = typename real_of<T>::type;
    R s(0);
    for (std::size_t i = 0; i < Y.num_rows(); ++i) s = s + mag(Y(i, j));
    return s;
}

/// Whether columns a of S and b of S2 are parallel: for real +-1 vectors,
/// equal up to sign, which |s_a . s_b| = n tests. Used on +-1 columns only
/// (the start block, and S for a real T), so for a complex T the real parts
/// are the columns.
template <typename T>
bool parallel(const mat::dense2D<T>& S, std::size_t a, const mat::dense2D<T>& S2, std::size_t b) {
    using R = typename real_of<T>::type;
    R dot(0);
    for (std::size_t i = 0; i < S.num_rows(); ++i) {
        if constexpr (is_complex_v<T>) dot = dot + S(i, a).real() * S2(i, b).real();
        else dot = dot + S(i, a) * S2(i, b);
    }
    using std::abs;
    return abs(dot) == R(double(S.num_rows()));
}

} // namespace detail::normest1_impl

/// An estimate (a lower bound) of ||A||_1 for the n x n operator A, from
/// apply(X) = A X and apply_adjoint(Y) = A^H Y on n x t blocks (dense2D<T>).
/// `t` is the block width (default 2, as MATLAB), `itmax` the iteration limit.
/// When a product A X has an entry that is not finite, the norm is beyond the
/// representable range, and the result is infinity (the largest finite value
/// for a type without one).
template <typename T, typename Apply, typename ApplyAdjoint>
typename detail::normest1_impl::real_of<T>::type
normest1(std::size_t n, Apply&& apply, ApplyAdjoint&& apply_adjoint, std::size_t t = 2, int itmax = 5) {
    namespace ne = detail::normest1_impl;
    using R = typename ne::real_of<T>::type;
    if (n == 0) return R(0);
    if (t == 0) throw std::invalid_argument("mtl::normest1: t must be at least 1");
    t = std::min(t, n);

    std::mt19937_64 gen(0x6e6f726d65737431ULL);   // "normest1": reproducible
    auto pm1 = [&gen]() { return (gen() & 1u) ? T(1) : T(-1); };

    // X: the first column all ones, the others random +-1, all scaled by 1/n.
    mat::dense2D<T> X(n, t);
    for (std::size_t i = 0; i < n; ++i) X(i, 0) = T(1);
    for (std::size_t j = 1; j < t; ++j) {
        for (int tries = 0; tries < 100; ++tries) {
            for (std::size_t i = 0; i < n; ++i) X(i, j) = pm1();
            bool par = false;
            for (std::size_t k = 0; k < j && !par; ++k) par = ne::parallel(X, j, X, k);
            if (!par) break;
        }
    }
    const T scale = T(R(1) / R(double(n)));
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < t; ++j) X(i, j) = X(i, j) * scale;

    std::vector<bool> used(n, false);   // the unit vectors e_i already applied
    std::vector<std::size_t> ind(n);
    R est_old(0), est(0);
    std::size_t ind_best = 0;
    mat::dense2D<T> S(n, t), S_old(n, t);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < t; ++j) S_old(i, j) = T(0);

    for (int k = 1; ; ++k) {
        const mat::dense2D<T> Y = apply(X);
        est = R(0);
        std::size_t best_col = 0;
        for (std::size_t j = 0; j < t; ++j) {
            const R c = ne::column_one_norm(Y, j);
            // A product that overflowed: infinity, or NaN where infinity met
            // zero. Either would be skipped by the comparison below, so
            // report the norm as beyond the representable range.
            if (!(c <= std::numeric_limits<R>::max())) {
                if constexpr (std::numeric_limits<R>::has_infinity) return std::numeric_limits<R>::infinity();
                else return std::numeric_limits<R>::max();
            }
            if (c > est) { est = c; best_col = j; }
        }
        if (k >= 2 && !(est > est_old)) { est = est_old; break; }
        if (k >= 2) ind_best = ind[best_col];
        est_old = est;
        if (k > itmax) break;

        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < t; ++j) S(i, j) = ne::sign_of(Y(i, j));
        if constexpr (!is_complex_v<T>) {
            // Every column of S parallel to one of S_old: converged.
            bool all_par = k >= 2;
            for (std::size_t j = 0; j < t && all_par; ++j) {
                bool p = false;
                for (std::size_t l = 0; l < t && !p; ++l) p = ne::parallel(S, j, S_old, l);
                all_par = p;
            }
            if (all_par) break;
            // Resample a column parallel to an earlier one or to S_old.
            for (std::size_t j = 0; j < t; ++j)
                for (int tries = 0; tries < 100; ++tries) {
                    bool p = false;
                    for (std::size_t l = 0; l < j && !p; ++l) p = ne::parallel(S, j, S, l);
                    for (std::size_t l = 0; l < t && !p && k >= 2; ++l) p = ne::parallel(S, j, S_old, l);
                    if (!p) break;
                    for (std::size_t i = 0; i < n; ++i) S(i, j) = pm1();
                }
        }
        S_old = S;

        const mat::dense2D<T> Z = apply_adjoint(S);
        std::vector<R> h(n, R(0));
        R hmax(0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < t; ++j) h[i] = std::max(h[i], ne::mag(Z(i, j)));
            hmax = std::max(hmax, h[i]);
        }
        if (k >= 2 && hmax == h[ind_best]) break;
        for (std::size_t i = 0; i < n; ++i) ind[i] = i;
        std::stable_sort(ind.begin(), ind.end(), [&h](std::size_t a, std::size_t b) { return h[a] > h[b]; });
        if (t > 1) {
            bool all_used = true;
            for (std::size_t j = 0; j < t; ++j) all_used = all_used && used[ind[j]];
            if (all_used) break;
            // Move the unused indices to the front, keeping their order.
            std::stable_partition(ind.begin(), ind.end(), [&used](std::size_t i) { return !used[i]; });
        }
        for (std::size_t j = 0; j < t; ++j) {
            for (std::size_t i = 0; i < n; ++i) X(i, j) = T(0);
            X(ind[j], j) = T(1);
            used[ind[j]] = true;
        }
    }
    return est;
}

/// An estimate (a lower bound) of ||A||_1 for a square matrix, from products
/// with A and A^H; see the operator overload. For a dense A whose 1-norm is
/// cheap to form exactly, form it: this is for operators.
template <FieldMatrix M>
auto normest1(const M& A, std::size_t t = 2, int itmax = 5) {
    using T = typename M::value_type;
    const std::size_t n = A.num_rows();
    if (A.num_cols() != n) throw std::invalid_argument("mtl::normest1: matrix must be square");
    auto apply = [&A, n](const mat::dense2D<T>& X) {
        mat::dense2D<T> Y(n, X.num_cols());
        mult(A, X, Y);
        return Y;
    };
    // A^H X from A's stored entries: O(nnz) per column and no copy of A, so
    // a compressed2D stays sparse.
    auto apply_adj = [&A, n](const mat::dense2D<T>& X) {
        const std::size_t k = X.num_cols();
        mat::dense2D<T> Y(n, k);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < k; ++j) Y(i, j) = T(0);
        detail::for_each_entry(A, [&](auto r, auto c, const auto& a_rc) {
            T a = T(a_rc);
            if constexpr (is_complex_v<T>) a = T(a.real(), -a.imag());
            for (std::size_t j = 0; j < k; ++j)
                Y(std::size_t(c), j) = Y(std::size_t(c), j) + a * X(std::size_t(r), j);
        });
        return Y;
    };
    return normest1<T>(n, apply, apply_adj, t, itmax);
}

} // namespace mtl
