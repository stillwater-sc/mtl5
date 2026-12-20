#pragma once
// MTL5 -- the principal matrix square root sqrtm(A) (#650, phase 3)
//
// Not to be confused with mtl::sqrt(A) (operation/sqrt.hpp), which takes the
// scalar square root of each element. sqrtm is the function of the matrix:
// the X with X X = A whose eigenvalues all have positive real part. It exists
// and is unique when A has no eigenvalue on the closed negative real axis
// (Higham 2008, Theorem 1.29), and sqrtm throws std::domain_error otherwise.
//
// Method: the Schur method.
//  * Real A: Higham (1987), in real arithmetic. A = Q T Q^T with T upper
//    quasi-triangular (schur). R = sqrt(T) has the same block structure:
//    - a 1x1 block t gives sqrt(t), and t <= 0 has no principal root;
//    - a 2x2 block [a b; c a] with b c < 0, eigenvalues a +- i mu, gives
//      alpha I + (T_jj - a I) / (2 alpha), where alpha + i beta = sqrt(a + i mu)
//      (Higham 1987); alpha > 0, so R_jj's eigenvalues are principal;
//    - an off-diagonal block solves R_ii X + X R_jj = T_ij - sum_k R_ik R_kj,
//      a Sylvester equation of at most 2x2 unknowns. Its coefficient matrices
//      have eigenvalues of positive real part, so it is nonsingular.
//    A real matrix with complex eigenvalues therefore gets a real square root.
//  * Complex A: Bjorck & Hammarling (1983). A = Q T Q^H with T upper
//    triangular, r_ii = sqrt(t_ii) principal, and
//    r_ij = (t_ij - sum_{k=i+1}^{j-1} r_ik r_kj) / (r_ii + r_jj).
//  X = Q R Q^H.
//
// Generic in the element type, as schur() is: + - * /, comparisons, and abs
// and sqrt of the real type by ADL. The complex square roots and divisions are
// computed from real and imaginary parts (detail/complex_qr.hpp).
#include <mtl/detail/exceptions.hpp>
#include <complex>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
#include <mtl/concepts/matrix.hpp>
#include <mtl/concepts/scalar.hpp>
#include <mtl/concepts/magnitude.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/operation/mult.hpp>
#include <mtl/operation/schur.hpp>
#include <mtl/operation/sylvester.hpp>
#include <mtl/detail/complex_qr.hpp>
#include <mtl/detail/matrix_checks.hpp>
#include <mtl/detail/unit_roundoff.hpp>

namespace mtl {

namespace detail::sqrtm_impl {

/// The principal square root of a real 2x2 block [a b; c a] with b c < 0
/// (Higham 1987): alpha I + (T - a I) / (2 alpha), alpha the real part
/// of sqrt(a + i mu), mu = sqrt(-b c). Formed in real arithmetic: alpha =
/// sqrt((|z| + a) / 2) for a >= 0, and mu / (2 sqrt((|z| - a) / 2)) for a < 0,
/// which avoids the cancellation in |z| + a.
///
/// alpha depends only on a and mu, so only those two are scaled: by a power
/// of 4 that brings the larger into [1, 4), with alpha scaled back by the
/// matching power of 2. Both steps are exact. So |z| cannot overflow, and
/// alpha cannot underflow to zero for a subnormal block. b and c are never
/// scaled. A block of mixed scale, such as [0 1e308; -1e-308 0], keeps its
/// small entry, and the off-diagonal entries of the root are b / (2 alpha)
/// and c / (2 alpha) from the given b and c. mu = sqrt|b| sqrt|c| does not
/// overflow where b c would. Where it rounds past the largest finite value,
/// the quarter (sqrt|b| / 2)(sqrt|c| / 2) is used, with a / 4.
template <typename R>
void sqrt_block2(const R& a0, const R& b, const R& c, R (&r)[2][2]) {
    using std::abs;
    using std::sqrt;
    const R half(0.5), two(2), four(4), quarter(0.25), one(1);
    const R sb = sqrt(abs(b)), sc = sqrt(abs(c));
    R a = a0, mu = sb * sc, root_scale(1);
    if (!(mu <= std::numeric_limits<R>::max())) {
        a = a * quarter;
        mu = (sb * half) * (sc * half);
        root_scale = two;
    }
    R m = abs(a);
    if (m < mu) m = mu;
    // m > 0, since b c < 0. The caps only bound the loops for a type with an
    // exponent range far beyond binary256's.
    for (int i = 0; i < 1 << 20 && !(m < four); ++i) {
        a = a * quarter; mu = mu * quarter; m = m * quarter;
        root_scale = root_scale * two;
    }
    for (int i = 0; i < 1 << 20 && m < one; ++i) {
        a = a * four; mu = mu * four; m = m * four;
        root_scale = root_scale * half;
    }
    const R z = lapy2(a, mu);
    R alpha;
    if (!(a < R(0))) {
        // mu matters here only next to a, so a mu that the scaling flushed is
        // negligible.
        alpha = sqrt(z * half + a * half) * root_scale;
    } else {
        // alpha = mu / (2 beta), where mu may be far below |a|: a scaled mu
        // can underflow to zero, so the quotient takes the unscaled factors
        // of mu and the unscaled beta, which is at least sqrt|a| > 0.
        const R beta = sqrt(z * half - a * half) * root_scale;
        alpha = (sb / (two * beta)) * sc;
    }
    r[0][0] = alpha;
    r[1][1] = alpha;
    r[0][1] = b / (two * alpha);
    r[1][0] = c / (two * alpha);
}

/// Throws std::overflow_error unless every entry of X is finite. `what` names
/// X in the message: the result, or the Schur factor, whose eigenvalues can
/// exceed the largest finite value although A's entries do not.
template <typename T>
void require_finite_result(const mat::dense2D<T>& X, const char* who, const char* what = "the result") {
    for (std::size_t i = 0; i < X.num_rows(); ++i)
        for (std::size_t j = 0; j < X.num_cols(); ++j)
            if (!(X(i, j) - X(i, j) == T(0)))
                ::mtl::detail::throw_or_abort(std::overflow_error(std::string(who) + ": " + what + " is too large to represent"));
}

[[noreturn]] inline void no_principal_root(const char* who) {
    ::mtl::detail::throw_or_abort(std::domain_error(std::string(who) +
                            ": the matrix has an eigenvalue on the closed negative real axis, "
                            "so it has no principal square root"));
}

/// R with R R = T for T upper quasi-triangular (real) or upper triangular
/// (complex), the principal root. Throws std::domain_error when a diagonal
/// block has an eigenvalue on the closed negative real axis.
template <typename T>
mat::dense2D<T> sqrt_quasi_triangular(const mat::dense2D<T>& Tm, const char* who) {
    using size_type = std::size_t;
    const size_type n = Tm.num_rows();
    mat::dense2D<T> Rm(n, n);
    for (size_type i = 0; i < n; ++i)
        for (size_type j = 0; j < n; ++j) Rm(i, j) = T(0);
    if (n == 0) return Rm;

    if constexpr (is_complex_v<T>) {
        using R = typename T::value_type;
        for (size_type i = 0; i < n; ++i) {
            const T t = Tm(i, i);
            if (t.imag() == R(0) && !(t.real() > R(0))) no_principal_root(who);
            Rm(i, i) = csqrt(t);
        }
        // Column by column, each from the diagonal up (Bjorck & Hammarling).
        for (size_type j = 1; j < n; ++j)
            for (size_type i = j; i-- > 0; ) {
                T s = Tm(i, j);
                for (size_type k = i + 1; k < j; ++k) s = s - Rm(i, k) * Rm(k, j);
                const T d = Rm(i, i) + Rm(j, j);   // real parts > 0: nonzero
                Rm(i, j) = ladiv(s, d);
            }
        return Rm;
    } else {
        using R = T;
        const auto blocks = quasi_triangular_blocks(Tm, who, "the Schur factor");
        const size_type nb = blocks.size() - 1;
        for (size_type kb = 0; kb < nb; ++kb) {
            const size_type k = blocks[kb], p = blocks[kb + 1] - k;
            if (p == 1) {
                using std::sqrt;
                if (!(Tm(k, k) > R(0))) no_principal_root(who);
                Rm(k, k) = sqrt(Tm(k, k));
            } else {
                // schur() leaves a 2x2 block only for a complex pair, in
                // standard form: equal diagonal, off-diagonals of opposite sign.
                R r[2][2];
                sqrt_block2(Tm(k, k), Tm(k, k + 1), Tm(k + 1, k), r);
                for (size_type a = 0; a < 2; ++a)
                    for (size_type b = 0; b < 2; ++b) Rm(k + a, k + b) = r[a][b];
            }
        }
        // The block solves need no singularity threshold relative to R. Each
        // operator R_ii (.) + (.) R_jj has eigenvalues that are sums of
        // principal roots, with positive real parts, so it is nonsingular, and
        // a small pivot can be exact: a nonnormal block gives one even with
        // well separated eigenvalues. (An eps-relative threshold, as dlasy2
        // uses, perturbed such pivots.) Only a pivot below the underflow
        // threshold, where the quotient would not be representable, is
        // reported.
        const R eps = machine_epsilon<R>();
        const auto lim = make_sylvester_limits<R>(2, 2, eps);
        const R smin = lim.have_floor ? lim.smlnum : R(0);

        for (size_type jb = 1; jb < nb; ++jb) {
            const size_type j = blocks[jb], q = blocks[jb + 1] - j;
            for (size_type ib = jb; ib-- > 0; ) {
                const size_type i = blocks[ib], p = blocks[ib + 1] - i;
                R a[2][2] = {}, b[2][2] = {}, rhs[2][2] = {};
                for (size_type x = 0; x < p; ++x)
                    for (size_type y = 0; y < p; ++y) a[x][y] = Rm(i + x, i + y);
                for (size_type x = 0; x < q; ++x)
                    for (size_type y = 0; y < q; ++y) b[x][y] = Rm(j + x, j + y);
                // rhs = T_ij - sum over the blocks strictly between i and j.
                for (size_type x = 0; x < p; ++x)
                    for (size_type y = 0; y < q; ++y) {
                        R s = Tm(i + x, j + y);
                        for (size_type k = i + p; k < j; ++k) s = s - Rm(i + x, k) * Rm(k, j + y);
                        rhs[x][y] = s;
                    }
                R scaloc(1);
                if (solve_sylvester_block(a, int(p), b, int(q), R(1), rhs, smin, lim, false, scaloc))
                    ::mtl::detail::throw_or_abort(std::runtime_error(std::string(who) +
                                             ": a pivot of the triangular recurrence underflowed"));
                for (size_type x = 0; x < p; ++x)
                    for (size_type y = 0; y < q; ++y) Rm(i + x, j + y) = rhs[x][y];
            }
        }
        return Rm;
    }
}

/// Q^H: the transpose, conjugated for a complex type.
template <typename T>
mat::dense2D<T> adjoint(const mat::dense2D<T>& Q) {
    mat::dense2D<T> Qh(Q.num_cols(), Q.num_rows());
    for (std::size_t i = 0; i < Q.num_rows(); ++i)
        for (std::size_t j = 0; j < Q.num_cols(); ++j) {
            if constexpr (is_complex_v<T>) Qh(j, i) = T(Q(i, j).real(), -Q(i, j).imag());
            else Qh(j, i) = Q(i, j);
        }
    return Qh;
}

} // namespace detail::sqrtm_impl

/// The principal square root of a square matrix: the X with X X = A whose
/// eigenvalues have positive real parts, as a dense2D of A's element type. A
/// real A gives a real X, also when A has complex eigenvalues.
///
/// Throws std::invalid_argument if A is not square or has a NaN or infinite
/// entry, std::domain_error if A has an eigenvalue on the closed negative real
/// axis (then no principal square root exists, for a real and a complex A
/// alike), std::overflow_error if the root is too large to represent, and
/// std::runtime_error if the Schur decomposition does not converge or a pivot
/// of the triangular recurrence underflows.
///
/// `Accumulator` (leading, default void) is forwarded to schur() and to the
/// two products that form Q R Q^H; void keeps their LAPACK/BLAS dispatch. The
/// triangular recurrence keeps plain arithmetic.
template <typename Accumulator = void, FieldMatrix M>
auto sqrtm(const M& A) {
    using T = typename M::value_type;
    const std::size_t n = A.num_rows();
    detail::require_square_finite(A, "mtl::sqrtm");
    if (n == 0) return mat::dense2D<T>(0, 0);

    auto [Q, Tm] = schur<Accumulator>(A);
    detail::sqrtm_impl::require_finite_result(Tm, "mtl::sqrtm", "the Schur form");
    const auto Rm = detail::sqrtm_impl::sqrt_quasi_triangular(Tm, "mtl::sqrtm");
    mat::dense2D<T> W(n, n), X(n, n);
    mult<Accumulator>(Q, Rm, W);
    mult<Accumulator>(W, detail::sqrtm_impl::adjoint(Q), X);
    detail::sqrtm_impl::require_finite_result(X, "mtl::sqrtm");
    return X;
}

} // namespace mtl
