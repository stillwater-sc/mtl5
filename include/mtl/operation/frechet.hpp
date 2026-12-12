#pragma once
// MTL5 -- Frechet derivatives and condition numbers of expm, logm and sqrtm
// (#650, phase 4)
//
// The Frechet derivative of a matrix function f at A is the linear map L_f(A, .)
// with f(A + E) = f(A) + L_f(A, E) + o(||E||). It measures how f(A) responds
// to a perturbation of A, and its norm is the condition number of f at A:
//
//     cond_rel(f, A) = ||L_f(A)|| ||A|| / ||f(A)||,  ||L_f(A)|| = max_E ||L_f(A, E)|| / ||E||.
//
// expm_frechet, logm_frechet and sqrtm_frechet return f(A) and L_f(A, E).
//  * expm and logm: through the block identity (Mathias 1996; Higham 2008,
//    Sec. 3.2)
//        f([A E; 0 A]) = [f(A)  L_f(A, E); 0  f(A)],
//    evaluated with MTL5's own expm and logm on the 2n x 2n matrix, so the
//    derivative inherits their precision-dependent degree selection. E is
//    first scaled by a power of two to the size of A, which keeps the block
//    matrix from being scaled for E's sake, and L is scaled back; L is linear
//    in E, and the scaling is exact. Al-Mohy & Higham (2009) compute L(A, E)
//    for expm with fewer operations, by differentiating the Pade and squaring
//    steps; the block form costs about eight evaluations of f at size n.
//  * sqrtm: X = sqrtm(A), and L solves the Sylvester equation X L + L X = E
//    (Higham 2008, Sec. 6.1), by sylvester().
//
// expm_cond, logm_cond and sqrtm_cond estimate the relative condition number
// in the 1-norm, as Higham (2008, Sec. 3.4) does: ||L_f(A)||_1 is
// estimated by normest1 on the Kronecker form K(A) (n^2 x n^2, K vec(E) =
// vec(L_f(A, E))), applied one Frechet derivative per column. For these f,
// f(conj z) = conj f(z), so K(A)^H is the Kronecker form at A^H, and the
// adjoint products are derivatives at A^H. ||K(A)||_1 is within a factor n of
// the 1-norm of the operator L_f(A) (Higham 2008, Sec. 3.4), and normest1 is
// a lower bound, usually exact.
//
// Generic in the element type, as expm, logm, sqrtm and sylvester are.
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <mtl/concepts/matrix.hpp>
#include <mtl/concepts/scalar.hpp>
#include <mtl/concepts/magnitude.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/math/pow2_scaling.hpp>
#include <mtl/operation/expm.hpp>
#include <mtl/operation/logm.hpp>
#include <mtl/operation/sqrtm.hpp>
#include <mtl/operation/sylvester.hpp>
#include <mtl/operation/normest1.hpp>
#include <mtl/operation/schur.hpp>
#include <mtl/operation/mult.hpp>

namespace mtl {

/// f(A) and its Frechet derivative L_f(A, E), as returned by expm_frechet,
/// logm_frechet and sqrtm_frechet. Use as `auto [F, L] = mtl::expm_frechet(A, E);`.
template <typename T>
struct frechet_result {
    mat::dense2D<T> F;  ///< f(A)
    mat::dense2D<T> L;  ///< L_f(A, E)
};

namespace detail::frechet_impl {

template <typename T> struct real_of { using type = T; };
template <typename R> struct real_of<std::complex<R>> { using type = R; };

template <typename M>
typename real_of<typename M::value_type>::type one_norm(const M& A) {
    using T = typename M::value_type;
    using R = typename real_of<T>::type;
    R best(0);
    for (std::size_t j = 0; j < A.num_cols(); ++j) {
        R s(0);
        for (std::size_t i = 0; i < A.num_rows(); ++i) s = s + normest1_impl::mag(T(A(i, j)));
        if (best < s) best = s;
    }
    return best;
}

/// The exponent k of the power of two 2^k that brings ||E||_1 to ||A||_1, or
/// 0 when either is zero.
template <typename R>
int balance_exponent(const R& na, const R& ne) {
    if (!(na > R(0)) || !(ne > R(0))) return 0;
    return math::pow2_scaling<R>::exponent(na) - math::pow2_scaling<R>::exponent(ne);
}

template <typename T>
T scale_pow2(const T& x, int k) {
    using R = typename real_of<T>::type;
    if constexpr (is_complex_v<T>)
        return T(math::pow2_scaling<R>::scale(x.real(), k), math::pow2_scaling<R>::scale(x.imag(), k));
    else
        return math::pow2_scaling<R>::scale(x, k);
}

template <typename MA, typename ME>
void check_pair(const MA& A, const ME& E, const char* who) {
    const std::size_t n = A.num_rows();
    if (A.num_cols() != n || E.num_rows() != n || E.num_cols() != n)
        throw std::invalid_argument(std::string(who) + ": A and E must be square and of the same size");
}

template <typename T>
bool all_finite(const mat::dense2D<T>& X) {
    for (std::size_t i = 0; i < X.num_rows(); ++i)
        for (std::size_t j = 0; j < X.num_cols(); ++j)
            if (!(X(i, j) - X(i, j) == T(0))) return false;
    return true;
}

/// f([A 2^k E; 0 A]): f(A), and L_f(A, E) scaled back by 2^-k.
template <typename F, typename MA, typename ME>
auto block_frechet_at(F& f, const MA& A, const ME& E, int k) {
    using T = typename MA::value_type;
    const std::size_t n = A.num_rows();
    mat::dense2D<T> W(2 * n, 2 * n);
    for (std::size_t i = 0; i < 2 * n; ++i)
        for (std::size_t j = 0; j < 2 * n; ++j) W(i, j) = T(0);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            W(i, j) = A(i, j);
            W(n + i, n + j) = A(i, j);
            W(i, n + j) = scale_pow2(T(E(i, j)), k);
        }
    const auto FW = f(W);
    frechet_result<T> r{mat::dense2D<T>(n, n), mat::dense2D<T>(n, n)};
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            r.F(i, j) = FW(i, j);
            r.L(i, j) = scale_pow2(T(FW(i, n + j)), -k);
        }
    return r;
}

/// f(A) and L_f(A, E) from f([A cE; 0 A]) with c = 2^k balancing E against A.
/// Scaling E up (k > 0) keeps the derivative's block from being swamped by
/// f(A)'s rounding, but it can push that block past the overflow threshold
/// (A = [709], E = [1]: 512 e^709). Then the unscaled E is used instead.
template <typename F, typename MA, typename ME>
auto block_frechet(F&& f, const MA& A, const ME& E) {
    using T = typename MA::value_type;
    using R = typename real_of<T>::type;
    const int k = balance_exponent<R>(one_norm(A), one_norm(E));
    if (k > 0) {
        try {
            auto r = block_frechet_at(f, A, E, k);
            if (all_finite(r.L)) return r;
        } catch (const std::overflow_error&) {
        }
        return block_frechet_at(f, A, E, 0);
    }
    return block_frechet_at(f, A, E, k);
}

template <typename T>
mat::dense2D<T> adjoint_of(const mat::dense2D<T>& A) {
    return sqrtm_impl::adjoint(A);
}

/// The 1-norm relative condition number estimate of Higham (2008, Sec. 3.4),
/// from `deriv_a(E)` -> L_f(A, E), `deriv_ah(E)` -> L_f(A^H, E), and f(A).
template <typename T, typename DerivA, typename DerivAh>
typename real_of<T>::type cond_estimate_pair(const mat::dense2D<T>& A, const mat::dense2D<T>& FA,
                                             DerivA&& deriv_a, DerivAh&& deriv_ah) {
    using R = typename real_of<T>::type;
    const std::size_t n = A.num_rows();
    if (n == 0) return R(0);
    // A column of X (length n^2) is vec(E), column-major.
    auto make_apply = [n](auto& deriv) {
        return [n, &deriv](const mat::dense2D<T>& X) {
            mat::dense2D<T> Y(n * n, X.num_cols());
            mat::dense2D<T> E(n, n);
            for (std::size_t c = 0; c < X.num_cols(); ++c) {
                for (std::size_t j = 0; j < n; ++j)
                    for (std::size_t i = 0; i < n; ++i) E(i, j) = X(j * n + i, c);
                const auto L = deriv(E);
                for (std::size_t j = 0; j < n; ++j)
                    for (std::size_t i = 0; i < n; ++i) Y(j * n + i, c) = L(i, j);
            }
            return Y;
        };
    };
    const R nk = normest1<T>(n * n, make_apply(deriv_a), make_apply(deriv_ah));
    const R nf = one_norm(FA);
    // f(A) = 0 with a nonzero derivative (logm at I): the relative condition
    // number is infinite, not 0.
    if (!(nf > R(0))) {
        if (!(nk > R(0))) return R(0);
        if constexpr (std::numeric_limits<R>::has_infinity) return std::numeric_limits<R>::infinity();
        else return std::numeric_limits<R>::max();
    }
    // nk / nf first: nk and nf can both be near the overflow threshold
    // (exp at [709]), where nk ||A|| would overflow.
    return (nk / nf) * one_norm(A);
}

/// cond_estimate_pair from `deriv(X, E)` -> L_f(X, E), called with X = A and X = A^H.
template <typename T, typename Deriv>
typename real_of<T>::type cond_estimate(const mat::dense2D<T>& A, const mat::dense2D<T>& FA, Deriv&& deriv) {
    const mat::dense2D<T> Ah = adjoint_of(A);
    return cond_estimate_pair(
        A, FA, [&](const mat::dense2D<T>& E) { return deriv(A, E); },
        [&](const mat::dense2D<T>& E) { return deriv(Ah, E); });
}

/// L_sqrt(A, E) and L_sqrt(A^H, E) from one Schur form of X = sqrtm(A), for
/// sqrtm_cond, which needs one per column of the Kronecker form. L solves
/// X L + L X = E; with X = Q T Q^H that is T Y + Y T = Q^H E Q, L = Q Y Q^H.
/// sqrtm(A^H) = X^H, and X^H L + L X^H = E is the adjoint of X L' + L' X = E^H,
/// so the derivative at A^H is (L_sqrt(A, E^H))^H: the same Schur form serves.
/// sylvester() is not reused because it computes the Schur forms of both of
/// its coefficients on every call. A column whose triangular solve overflows
/// is solved again by sylvester(), which scales its right-hand side.
template <typename Accumulator, typename T>
class sqrtm_derivative {
public:
    explicit sqrtm_derivative(const mat::dense2D<T>& X) : X_(X) {
        if (X.num_rows() == 0) return;
        auto [Q, Tm] = schur<Accumulator>(X);
        Q_ = std::move(Q);
        T_ = std::move(Tm);
        Qh_ = adjoint_of(Q_);
        schur_ok_ = all_finite(Q_) && all_finite(T_);
    }

    /// L_sqrt(A, E).
    mat::dense2D<T> at_a(const mat::dense2D<T>& E) const { return solve(E); }

    /// L_sqrt(A^H, E) = L_sqrt(A, E^H)^H.
    mat::dense2D<T> at_ah(const mat::dense2D<T>& E) const { return adjoint_of(solve(adjoint_of(E))); }

private:
    static void require_determined(bool perturbed) {
        if (perturbed)
            throw std::runtime_error("mtl::sqrtm_cond: the Sylvester equation X L + L X = E is singular "
                                     "to working precision, so the derivative is not determined");
    }

    mat::dense2D<T> solve(const mat::dense2D<T>& E) const {
        const std::size_t n = X_.num_rows();
        if (schur_ok_) {
            mat::dense2D<T> W(n, n), F(n, n);
            mult<Accumulator>(Qh_, E, W);
            mult<Accumulator>(W, Q_, F);
            // A basis change can overflow a large finite E; sylvester() scales it.
            if (all_finite(F)) try {
                auto y = sylvester_triangular<Accumulator>(T_, T_, F);
                require_determined(y.perturbed);
                mat::dense2D<T> L(n, n);
                mult<Accumulator>(Q_, y.X, W);
                mult<Accumulator>(W, Qh_, L);
                if (all_finite(L)) return L;
            } catch (const std::overflow_error&) {
            }
        }
        auto s = sylvester<Accumulator>(X_, X_, E);
        require_determined(s.perturbed);
        return std::move(s.X);
    }

    const mat::dense2D<T>& X_;
    mat::dense2D<T> Q_, T_, Qh_;
    bool schur_ok_ = false;
};

} // namespace detail::frechet_impl

/// exp(A) and the Frechet derivative L_exp(A, E), by expm on [A E; 0 A].
template <typename Accumulator = void, FieldMatrix MA, FieldMatrix ME>
auto expm_frechet(const MA& A, const ME& E) {
    detail::frechet_impl::check_pair(A, E, "mtl::expm_frechet");
    return detail::frechet_impl::block_frechet([](const auto& W) { return expm<Accumulator>(W); }, A, E);
}

/// log(A) and the Frechet derivative L_log(A, E), by logm on [A E; 0 A]. Throws
/// as logm() does.
template <typename Accumulator = void, FieldMatrix MA, FieldMatrix ME>
auto logm_frechet(const MA& A, const ME& E) {
    detail::frechet_impl::check_pair(A, E, "mtl::logm_frechet");
    detail::require_square_finite(A, "mtl::logm_frechet");
    return detail::frechet_impl::block_frechet([](const auto& W) { return logm<Accumulator>(W); }, A, E);
}

/// sqrt(A) and the Frechet derivative L_sqrt(A, E): X = sqrtm(A), and L
/// solves X L + L X = E. Throws as sqrtm() and sylvester() do, and
/// std::runtime_error when sylvester() had to perturb a pivot to solve it:
/// the derivative is then not determined to working precision.
template <typename Accumulator = void, FieldMatrix MA, FieldMatrix ME>
auto sqrtm_frechet(const MA& A, const ME& E) {
    using T = typename MA::value_type;
    detail::frechet_impl::check_pair(A, E, "mtl::sqrtm_frechet");
    const std::size_t n = A.num_rows();
    auto X = sqrtm<Accumulator>(A);
    mat::dense2D<T> Ed(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) Ed(i, j) = E(i, j);
    auto s = sylvester<Accumulator>(X, X, Ed);
    if (s.perturbed)
        throw std::runtime_error("mtl::sqrtm_frechet: the Sylvester equation X L + L X = E is singular "
                                 "to working precision, so the derivative is not determined");
    return frechet_result<T>{std::move(X), std::move(s.X)};
}

/// An estimate of the relative condition number of exp at A in the 1-norm,
/// ||L_exp(A)|| ||A|| / ||exp(A)|| (Higham 2008, Sec. 3.4, with normest1).
template <typename Accumulator = void, FieldMatrix M>
auto expm_cond(const M& A) {
    using T = typename M::value_type;
    detail::require_square_finite(A, "mtl::expm_cond");
    mat::dense2D<T> Ad(A.num_rows(), A.num_rows());
    for (std::size_t i = 0; i < A.num_rows(); ++i)
        for (std::size_t j = 0; j < A.num_rows(); ++j) Ad(i, j) = A(i, j);
    const auto F = expm<Accumulator>(Ad);
    return detail::frechet_impl::cond_estimate(Ad, F, [](const mat::dense2D<T>& X, const mat::dense2D<T>& E) {
        return expm_frechet<Accumulator>(X, E).L;
    });
}

/// An estimate of the relative condition number of log at A in the 1-norm.
/// Throws as logm() does.
template <typename Accumulator = void, FieldMatrix M>
auto logm_cond(const M& A) {
    using T = typename M::value_type;
    detail::require_square_finite(A, "mtl::logm_cond");
    mat::dense2D<T> Ad(A.num_rows(), A.num_rows());
    for (std::size_t i = 0; i < A.num_rows(); ++i)
        for (std::size_t j = 0; j < A.num_rows(); ++j) Ad(i, j) = A(i, j);
    const auto F = logm<Accumulator>(Ad);
    return detail::frechet_impl::cond_estimate(Ad, F, [](const mat::dense2D<T>& X, const mat::dense2D<T>& E) {
        return logm_frechet<Accumulator>(X, E).L;
    });
}

/// An estimate of the relative condition number of the principal square root
/// at A in the 1-norm. Throws as sqrtm() does, and std::runtime_error when the
/// Sylvester equation of a derivative is singular to working precision.
template <typename Accumulator = void, FieldMatrix M>
auto sqrtm_cond(const M& A) {
    using T = typename M::value_type;
    detail::require_square_finite(A, "mtl::sqrtm_cond");
    mat::dense2D<T> Ad(A.num_rows(), A.num_rows());
    for (std::size_t i = 0; i < A.num_rows(); ++i)
        for (std::size_t j = 0; j < A.num_rows(); ++j) Ad(i, j) = A(i, j);
    const auto F = sqrtm<Accumulator>(Ad);
    // One square root and one Schur form of it, for every column and both
    // directions (issue 1105): sqrtm_frechet per column took three Schur forms.
    const detail::frechet_impl::sqrtm_derivative<Accumulator, T> L(F);
    return detail::frechet_impl::cond_estimate_pair(
        Ad, F, [&](const mat::dense2D<T>& E) { return L.at_a(E); },
        [&](const mat::dense2D<T>& E) { return L.at_ah(E); });
}

} // namespace mtl
