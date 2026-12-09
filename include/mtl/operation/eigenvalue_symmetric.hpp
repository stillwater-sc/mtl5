#pragma once
// MTL5 -- Symmetric eigenvalue solver via implicit QR on tridiagonal form
// Tridiagonalize via Householder, then apply Wilkinson-shifted QR iterations.
// Optional LAPACK dispatch when MTL5_HAS_LAPACK is defined and types qualify.
#include <cmath>
#include <complex>
#include <algorithm>
#include <cassert>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <mtl/concepts/matrix.hpp>
#include <mtl/concepts/scalar.hpp>
#include <mtl/concepts/magnitude.hpp>
#include <mtl/math/pow2_scaling.hpp>
#include <mtl/vec/dense_vector.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/operation/hessenberg.hpp>
#include <mtl/functor/scalar/real.hpp>
#include <mtl/functor/scalar/conj.hpp>
#include <mtl/math/identity.hpp>
#include <mtl/detail/matrix_checks.hpp>
#include <mtl/detail/unit_roundoff.hpp>
#include <mtl/interface/dispatch_traits.hpp>
#ifdef MTL5_HAS_LAPACK
#include <mtl/interface/lapack.hpp>
#endif
#include <mtl/interface/device_dispatch.hpp>

namespace mtl {

namespace detail {

/// Deflation test of the implicit tridiagonal QR: is the subdiagonal entry e,
/// between diagonal entries d0 and d1, negligible? This is LAPACK dsteqr's test,
/// |e| <= tol * sqrt(|d0|) * sqrt(|d1|), i.e. e^2 <= tol^2 * |d0 * d1| with the
/// product split so it cannot overflow or underflow.
///
/// The earlier test, |e| <= tol * (|d0| + |d1|), scaled with the LARGER of the
/// two diagonal entries, so an entry coupling a small eigenvalue to a large one
/// was dropped while still big enough to perturb the small eigenvalue (#565).
/// The geometric mean scales with the small one. An exactly zero diagonal entry
/// only deflates once e is exactly zero, which the cubically convergent
/// Wilkinson-shifted iteration reaches in a few steps (as in dsteqr).
template <typename Real>
bool tridiagonal_negligible(const Real& e, const Real& d0, const Real& d1, const Real& tol) {
    using std::abs;
    using std::sqrt;
    return abs(e) <= tol * sqrt(abs(d0)) * sqrt(abs(d1));
}

/// Default tolerance of the symmetric eigensolvers: the machine epsilon of the
/// eigenvalue type. A custom scalar without a std::numeric_limits specialization
/// gets epsilon() == Real{}, i.e. zero, and a zero tolerance only deflates
/// subdiagonal entries that are exactly zero -- the iteration can then run out
/// of max_iter (which throws, #853). For such a type machine_epsilon measures
/// the epsilon instead (detail/unit_roundoff.hpp).
template <typename Real>
Real default_eigen_tolerance() {
    return machine_epsilon<Real>();
}

/// What eigen_symmetric returns: the eigenvalues, ascending, and the
/// eigenvectors as the columns of an n x n matrix.
template <typename Real, typename Value>
struct eigen_symmetric_result {
    vec::dense_vector<Real>  eigenvalues;
    mat::dense2D<Value>      eigenvectors;
};

} // namespace detail

/// Generic (LAPACK-free) symmetric/Hermitian eigenvalue solver: tridiagonalize,
/// then run implicit QR with Wilkinson shifts on the tridiagonal form. Returns
/// the eigenvalues as a dense_vector sorted in ascending order. The eigenvalues
/// of a Hermitian matrix are real, so the result element type is the magnitude
/// type magnitude_t<value_type> (== value_type for a real matrix).
///
/// For a complex Hermitian A the reduction yields a Hermitian tridiagonal whose
/// subdiagonal carries an arbitrary phase. Replacing each subdiagonal entry by
/// its modulus is a diagonal unitary similarity D^H T D, which leaves the
/// spectrum unchanged -- so eigenVALUES need no phase bookkeeping. (Eigenvectors
/// do: see eigen_symmetric, which accumulates D.)
///
/// This is the C++ reference path. `eigenvalue_symmetric` dispatches to LAPACK
/// when available and otherwise calls this; benchmarks and tests can call this
/// directly to exercise the generic algorithm regardless of MTL5_HAS_LAPACK.
///
/// `Accumulator` (leading, default void) is forwarded to the Householder
/// tridiagonalization (#536). The implicit QR iteration that follows works on
/// 2-term and 3-term expressions, not sums, and keeps plain arithmetic.
template <typename Accumulator = void, FieldMatrix M>
auto eigenvalue_symmetric_generic(const M& A,
                                  magnitude_t<typename M::value_type> tol =
                                      detail::default_eigen_tolerance<magnitude_t<typename M::value_type>>(),
                                  typename M::size_type max_iter = 0) {

    using value_type = typename M::value_type;
    using size_type  = typename M::size_type;
    using real_t     = magnitude_t<value_type>;
    using std::abs;
    using std::sqrt;
    const size_type n = A.num_rows();
    detail::require_square_finite(A, "mtl::eigenvalue_symmetric");

    // No eigenvalues for a 0x0 matrix. Return before the e(n-1) sentinel write
    // below, which would otherwise underflow the unsigned index to n == 0.
    if (n == 0) return vec::dense_vector<real_t>(0);

    if (max_iter == 0) max_iter = 30 * n;
    // A non-positive tol would deflate only exact zeros; use the default, as svd does.
    if (!(tol > math::zero<real_t>())) tol = detail::default_eigen_tolerance<real_t>();

    // Copy diagonal and subdiagonal from tridiagonalized matrix
    mat::dense2D<value_type> T(n, n);
    for (size_type i = 0; i < n; ++i)
        for (size_type j = 0; j < n; ++j)
            T(i, j) = A(i, j);

    vec::dense_vector<value_type> tau;
    tridiagonalize<Accumulator>(T, tau);

    // Extract the real diagonal (d) and real subdiagonal (e) of the tridiagonal.
    // The diagonal of a Hermitian tridiagonal is real; real() is the identity
    // for a real value_type, so this stays bit-exact there. The subdiagonal of a
    // complex Hermitian tridiagonal has a phase -- take its modulus (the D^H T D
    // similarity above). For a real value_type abs(...) would drop the sign and
    // change the arithmetic, so the real branch keeps the signed entry verbatim.
    vec::dense_vector<real_t> d(n), e(n);
    for (size_type i = 0; i < n; ++i)
        d(i) = functor::scalar::real<value_type>::apply(T(i, i));
    for (size_type i = 0; i + 1 < n; ++i) {
        if constexpr (is_complex_v<value_type>)
            e(i) = abs(T(i + 1, i));
        else
            e(i) = T(i + 1, i);
    }
    e(n - 1) = math::zero<real_t>();

    // Implicit QR iteration (symmetric tridiagonal QR with Wilkinson shift)
    bool converged = false;
    for (size_type iter = 0; iter < max_iter; ++iter) {
        // Find the largest unreduced subdiagonal element
        size_type p = 0; // start of active block
        size_type q = 0; // number of converged trailing eigenvalues

        // Find trailing block of zeros (converged eigenvalues)
        for (size_type i = n; i > 1; --i) {
            if (!detail::tridiagonal_negligible(e(i - 2), d(i - 2), d(i - 1), tol)) break;
            e(i - 2) = math::zero<real_t>();
            q++;
        }
        if (q >= n - 1) { converged = true; break; } // all converged

        size_type end = n - q; // active block is d[p..end-1]

        // Find start of active block
        for (size_type i = end - 1; i > 0; --i) {
            if (detail::tridiagonal_negligible(e(i - 1), d(i - 1), d(i), tol)) {
                e(i - 1) = math::zero<real_t>();
                p = i;
                break;
            }
        }

        if (end - p < 2) continue;

        // Wilkinson shift: eigenvalue of trailing 2x2 block closest to d[end-1].
        // The tridiagonal is real by construction, so all iteration scalars are
        // real_t (== value_type for a real matrix, so the arithmetic is unchanged).
        real_t a = d(end - 2);
        real_t b = e(end - 2);
        real_t c = d(end - 1);
        real_t delta = (a - c) / real_t(2);
        real_t sign_delta = (delta >= math::zero<real_t>()) ? real_t(1) : real_t(-1);
        // b * (b / ...), not b * b / ...: b * b overflows once |b| passes
        // sqrt(max), though the quotient does not (#671).
        real_t mu = c - b * (b / (delta + sign_delta * math::scaled_hypot(delta, b)));

        // Implicit QR step with Givens rotations (Golub-Van Loan Algorithm 8.3.2)
        real_t x = d(p) - mu;
        real_t z = e(p);

        for (size_type k = p; k + 1 < end; ++k) {
            // Compute Givens rotation to zero z, scaled by an exact power of
            // two so r does not overflow or underflow (#671)
            const auto g = math::givens_rotation(x, z);
            real_t r = g.r;
            real_t cs = g.c;
            real_t sn = g.s;

            if (k > p) e(k - 1) = r;

            real_t d0 = d(k);
            real_t d1 = d(k + 1);
            real_t ek = e(k);

            d(k)     = cs * cs * d0 + real_t(2) * cs * sn * ek + sn * sn * d1;
            d(k + 1) = sn * sn * d0 - real_t(2) * cs * sn * ek + cs * cs * d1;
            e(k)     = cs * sn * (d1 - d0) + (cs * cs - sn * sn) * ek;

            if (k + 2 < end) {
                x = e(k);
                z = sn * e(k + 1);
                e(k + 1) *= cs;
            }
        }
    }

    // max_iter sweeps without deflating the whole tridiagonal: say so, as
    // eigenvalue(), schur() and the LAPACK path do, instead of returning the
    // unconverged diagonal (#853). The last sweep may have finished the job
    // ([[0,1],[1,0]] deflates in one), so test once more first.
    if (!converged) {
        converged = true;
        for (size_type i = 0; i + 1 < n; ++i)
            if (!detail::tridiagonal_negligible(e(i), d(i), d(i + 1), tol)) { converged = false; break; }
    }
    if (!converged)
        throw std::runtime_error("mtl::eigenvalue_symmetric: the QR iteration did not converge in "
                                 + std::to_string(max_iter) + " iterations");

    // Sort eigenvalues
    std::vector<real_t> eigs(n);
    for (size_type i = 0; i < n; ++i)
        eigs[i] = d(i);
    std::sort(eigs.begin(), eigs.end());

    vec::dense_vector<real_t> result(n);
    for (size_type i = 0; i < n; ++i)
        result(i) = eigs[i];
    return result;
}

/// Compute eigenvalues of a symmetric/Hermitian matrix via implicit QR on
/// tridiagonal form. Returns eigenvalues (real: magnitude_t<value_type>) sorted
/// in ascending order. When MTL5_HAS_LAPACK is defined and the type qualifies,
/// dispatches to LAPACK syev (real float/double) or heev == cheev/zheev (complex
/// Hermitian); otherwise uses the in-house eigenvalue_symmetric_generic. The
/// LAPACK Hermitian path is what test_lapack_dispatch cross-checks the native
/// complex reduction against.
///
/// `Accumulator` (leading, default void) is forwarded to the generic path's
/// tridiagonalization (#536). A non-void accumulator always takes the generic
/// path, since syev/heev form their sums their own way.
template <typename Accumulator = void, FieldMatrix M>
auto eigenvalue_symmetric(const M& A,
                          magnitude_t<typename M::value_type> tol =
                              detail::default_eigen_tolerance<magnitude_t<typename M::value_type>>(),
                          typename M::size_type max_iter = 0) {
#ifdef MTL5_HAS_DEVICE_BACKEND
    // An accelerator's shared memory: on its device (#1087), which makes the
    // same checks there.
    if constexpr (interface::device::eigen_dispatches_v<Accumulator, M>) {
        return interface::device::syevd(A, nullptr, "mtl::eigenvalue_symmetric");
    }
#endif
    // On every path (#853): a non-square A was only asserted, and a NaN made
    // LAPACK report non-convergence and the in-house loop return NaN.
    detail::require_square_finite(A, "mtl::eigenvalue_symmetric");
#ifdef MTL5_HAS_LAPACK
    // No orientation guard: the branch builds an explicit column-major copy
    // through the (i,j) accessor below, so it is correct for a row-major OR a
    // column-major M. (dense2D defaults to row-major; gating on !is_row_major_v
    // would leave the default matrix type on the generic path -- see #417.)
    if constexpr (interface::BlasDenseMatrix<M> &&
                  interface::accumulator_allows_blas_v<Accumulator>) {
        using value_type = typename M::value_type;
        using size_type  = typename M::size_type;
        const size_type n = A.num_rows();
        // syev rejects lda = 0 (reference LAPACK prints "parameter number 5
        // had an illegal value" and exits), so an empty A never reaches it.
        if (n == 0) return vec::dense_vector<value_type>(0);
        // LAPACK syev: eigenvalues only ('N'), lower triangle ('L')
        // Work on a column-major copy
        std::vector<value_type> A_copy(n * n);
        for (size_type i = 0; i < n; ++i)
            for (size_type j = 0; j < n; ++j)
                A_copy[j * n + i] = A(i, j);

        std::vector<value_type> W(n);
        // Workspace query
        value_type work_opt;
        const int qinfo = interface::lapack::syev('N', 'L', static_cast<int>(n),
            A_copy.data(), static_cast<int>(n), W.data(), &work_opt, -1);
        if (qinfo != 0)
            throw std::runtime_error("mtl::eigenvalue_symmetric: LAPACK syev workspace query failed (info = "
                                     + std::to_string(qinfo) + ")");
        int lwork = static_cast<int>(work_opt);
        if (lwork < 1) lwork = 1;
        std::vector<value_type> work(static_cast<size_type>(lwork));
        const int info = interface::lapack::syev('N', 'L', static_cast<int>(n),
            A_copy.data(), static_cast<int>(n), W.data(), work.data(), lwork);
        // info < 0: a bad argument; info > 0: the QL/QR iteration did not
        // converge, which is what a NaN or Inf in A usually gives (info = 2
        // for a 3x3, with reference LAPACK and OpenBLAS). Either way W holds
        // no eigenvalues. Not every non-finite A fails: syev copies a 1x1 A
        // to W without iterating, so [Inf] returns {Inf} with info = 0.
        if (info != 0)
            throw std::runtime_error("mtl::eigenvalue_symmetric: LAPACK syev failed (info = "
                                     + std::to_string(info) + ")");

        // LAPACK returns eigenvalues in ascending order
        vec::dense_vector<value_type> result(n);
        for (size_type i = 0; i < n; ++i)
            result(i) = W[i];
        return result;
    } else if constexpr (interface::BlasHermitianMatrix<M> &&
                         interface::accumulator_allows_blas_v<Accumulator>) {
        using value_type = typename M::value_type;         // std::complex<T>
        using size_type  = typename M::size_type;
        using real_t     = magnitude_t<value_type>;
        const size_type n = A.num_rows();
        if (n == 0) return vec::dense_vector<real_t>(0);
        // LAPACK zheev/cheev: eigenvalues only ('N'), lower triangle ('L').
        // Work on a column-major copy; a Hermitian A is its own conjugate
        // transpose, so 'L' reads a consistent triangle regardless of the copy's
        // orientation. Eigenvalues W are REAL; heev also needs a real rwork array
        // of length max(1, 3n-2) alongside the complex work.
        std::vector<value_type> A_copy(n * n);
        for (size_type i = 0; i < n; ++i)
            for (size_type j = 0; j < n; ++j)
                A_copy[j * n + i] = A(i, j);

        std::vector<real_t> W(n);
        std::vector<real_t> rwork(std::max<size_type>(size_type(1), 3 * n - 2));
        // Workspace query: the optimal lwork comes back in the real part of work_opt.
        value_type work_opt;
        const int qinfo = interface::lapack::heev('N', 'L', static_cast<int>(n),
            A_copy.data(), static_cast<int>(n), W.data(), &work_opt, -1, rwork.data());
        if (qinfo != 0)
            throw std::runtime_error("mtl::eigenvalue_symmetric: LAPACK heev workspace query failed (info = "
                                     + std::to_string(qinfo) + ")");
        int lwork = static_cast<int>(work_opt.real());
        if (lwork < 1) lwork = 1;
        std::vector<value_type> work(static_cast<size_type>(lwork));
        const int info = interface::lapack::heev('N', 'L', static_cast<int>(n),
            A_copy.data(), static_cast<int>(n), W.data(), work.data(), lwork, rwork.data());
        // As for syev: a bad argument, or no convergence (usually what a NaN
        // or Inf in A gives; a 1x1 A is copied without iterating).
        if (info != 0)
            throw std::runtime_error("mtl::eigenvalue_symmetric: LAPACK heev failed (info = "
                                     + std::to_string(info) + ")");

        // LAPACK returns eigenvalues in ascending order (real for Hermitian).
        vec::dense_vector<real_t> result(n);
        for (size_type i = 0; i < n; ++i)
            result(i) = W[i];
        return result;
    }
#endif

    return eigenvalue_symmetric_generic<Accumulator>(A, tol, max_iter);
}

/// Compute eigenvalues and eigenvectors of a symmetric or Hermitian matrix.
/// Returns {eigenvalues, eigenvectors} where:
///   eigenvalues:  dense_vector of size n, sorted ascending. The eigenvalues of
///                 a Hermitian matrix are real, so the element type is the
///                 magnitude type magnitude_t<value_type> (== value_type real).
///   eigenvectors: dense2D of size n x n, column k = eigenvector for eigenvalues(k)
///
/// so that A = Q * diag(eigenvalues) * Q^H (Q^T for a real matrix).
///
/// For complex Hermitian A the reduction is the UNITARY similarity A -> H*A*H^H
/// (H^H = H^-1), and the Hermitian tridiagonal's phased subdiagonal is made real
/// by a diagonal unitary D so the real symmetric QR can run. D preserves the
/// eigenVALUES but rotates each eigenVECTOR by a per-row phase, so it must be
/// folded into Q -- skip it and eigenvalues still look right while A*v != lambda*v.
/// For a real value_type conj() is the identity, D is the identity, real_t is
/// value_type, and the arithmetic is bit-identical to the earlier H*A*H code.
///
/// `Accumulator` (leading, default void) is forwarded to every Householder
/// call in the tridiagonalization, including the right-multiplications that
/// accumulate Q (#536).
template <typename Accumulator = void, FieldMatrix M>
auto eigen_symmetric(const M& A,
                     magnitude_t<typename M::value_type> tol =
                         detail::default_eigen_tolerance<magnitude_t<typename M::value_type>>(),
                     typename M::size_type max_iter = 0) {
    using value_type = typename M::value_type;
    using size_type  = typename M::size_type;
    using real_t     = magnitude_t<value_type>;
    using conj_t     = functor::scalar::conj<value_type>;
    using std::abs;
    using std::sqrt;
    const size_type n = A.num_rows();
    using EigenResult = detail::eigen_symmetric_result<real_t, value_type>;
#ifdef MTL5_HAS_DEVICE_BACKEND
    if constexpr (interface::device::eigen_dispatches_v<Accumulator, M>) {   // shared memory (#1087)
        mat::dense2D<value_type> Q;
        auto w = interface::device::syevd(A, &Q, "mtl::eigen_symmetric");
        return EigenResult{std::move(w), std::move(Q)};
    }
#endif
    detail::require_square_finite(A, "mtl::eigen_symmetric");

    if (n == 0) return EigenResult{vec::dense_vector<real_t>(0), mat::dense2D<value_type>(0, 0)};

    if (max_iter == 0) max_iter = 30 * n;
    // A non-positive tol would deflate only exact zeros; use the default, as svd does.
    if (!(tol > math::zero<real_t>())) tol = detail::default_eigen_tolerance<real_t>();

    // Copy A into T for tridiagonalization
    mat::dense2D<value_type> T(n, n);
    for (size_type i = 0; i < n; ++i)
        for (size_type j = 0; j < n; ++j)
            T(i, j) = A(i, j);

    // Initialize Q = I (will accumulate all transforms)
    mat::dense2D<value_type> Q(n, n);
    for (size_type i = 0; i < n; ++i)
        for (size_type j = 0; j < n; ++j)
            Q(i, j) = (i == j) ? math::one<value_type>() : math::zero<value_type>();

    // === Phase 1: Tridiagonalize via Householder, accumulating into Q ===
    if (n >= 3) {
        size_type k = n - 2;
        for (size_type j = 0; j < k; ++j) {
            // Extract column T(j+1:n-1, j)
            size_type len = n - j - 1;
            vec::dense_vector<value_type> col(len);
            for (size_type i = 0; i < len; ++i)
                col(i) = T(j + 1 + i, j);

            auto [v, beta, pivot] = householder_reflector<Accumulator>(col);

            // T -> H*T*H^H: left factor H (I - beta*v*v^H), right factor H^H
            // (conj(beta)); conj is the identity for a real value_type. Column
            // j of H*T is pivot*e_1 below the diagonal: the subdiagonal entry
            // is the reflector's beta, as LAPACK's xSYTD2 stores it, rather
            // than recomputed by applying H to column j, which rounds again
            // (a 0 in fixed point, #678). The right factor never touches
            // column j.
            apply_householder_left<Accumulator>(T, v, beta, j + 1, j + 1);
            T(j + 1, j) = pivot;
            for (size_type i = j + 2; i < n; ++i)
                T(i, j) = math::zero<value_type>();
            apply_householder_right<Accumulator>(T, v, conj_t::apply(beta), 0, j + 1);

            // Accumulate Q = H_0^H * H_1^H * ... so that A = Q*T*Q^H. Building it
            // by right-multiplication in forward order gives Q *= H_j^H, i.e.
            // conj(beta) again -- the qr_extract_Q / lq_extract_Q adjoint pattern.
            apply_householder_right<Accumulator>(Q, v, conj_t::apply(beta), 0, j + 1);
        }
    }

    // Extract the real diagonal (d) and real subdiagonal (e) of the tridiagonal.
    // For a complex Hermitian T the subdiagonal T(i+1,i) carries a phase; scaling
    // it to its modulus is the diagonal unitary similarity D^H*T*D. D is folded
    // into Q column by column (Q(:,m) *= d_m) so the eigenvectors come out with
    // the right phase; without it A*v != lambda*v even though the eigenvalues are
    // correct. For a real value_type D is the identity, real() and abs-avoidance
    // keep the signed subdiagonal, and this is bit-identical to the old code.
    vec::dense_vector<real_t> d(n), e(n);
    for (size_type i = 0; i < n; ++i)
        d(i) = functor::scalar::real<value_type>::apply(T(i, i));
    if constexpr (is_complex_v<value_type>) {
        value_type phase = math::one<value_type>();   // d_0 = 1, Q(:,0) unchanged
        for (size_type m = 1; m < n; ++m) {
            const value_type sub = T(m, m - 1);        // e_{m-1}
            const real_t     mag = abs(sub);
            e(m - 1) = mag;
            if (mag > real_t(0))
                phase = phase * (sub / value_type(mag)); // d_m = d_{m-1}*e/|e|
            for (size_type i = 0; i < n; ++i)
                Q(i, m) = Q(i, m) * phase;
        }
    } else {
        for (size_type i = 0; i + 1 < n; ++i)
            e(i) = T(i + 1, i);
    }
    e(n - 1) = math::zero<real_t>();

    // === Phase 2: Implicit QR iteration, accumulating Givens rotations into Q ===
    bool converged = false;
    for (size_type iter = 0; iter < max_iter; ++iter) {
        size_type p = 0;
        size_type q = 0;

        // Find trailing block of zeros (converged eigenvalues)
        for (size_type i = n; i > 1; --i) {
            if (!detail::tridiagonal_negligible(e(i - 2), d(i - 2), d(i - 1), tol)) break;
            e(i - 2) = math::zero<real_t>();
            q++;
        }
        if (q >= n - 1) { converged = true; break; }

        size_type end = n - q;

        // Find start of active block
        for (size_type i = end - 1; i > 0; --i) {
            if (detail::tridiagonal_negligible(e(i - 1), d(i - 1), d(i), tol)) {
                e(i - 1) = math::zero<real_t>();
                p = i;
                break;
            }
        }

        if (end - p < 2) continue;

        // Wilkinson shift. The tridiagonal is real, so every iteration scalar is
        // real_t (== value_type for a real matrix, so the arithmetic is unchanged).
        real_t a = d(end - 2);
        real_t b = e(end - 2);
        real_t c = d(end - 1);
        real_t delta = (a - c) / real_t(2);
        real_t sign_delta = (delta >= math::zero<real_t>()) ? real_t(1) : real_t(-1);
        // b * (b / ...), not b * b / ...: b * b overflows once |b| passes
        // sqrt(max), though the quotient does not (#671).
        real_t mu = c - b * (b / (delta + sign_delta * math::scaled_hypot(delta, b)));

        // Implicit QR step with Givens rotations
        real_t x = d(p) - mu;
        real_t z = e(p);

        for (size_type k = p; k + 1 < end; ++k) {
            const auto g = math::givens_rotation(x, z);   // scaled (#671)
            real_t r = g.r;
            real_t cs = g.c;
            real_t sn = g.s;

            if (k > p) e(k - 1) = r;

            real_t d0 = d(k);
            real_t d1 = d(k + 1);
            real_t ek = e(k);

            d(k)     = cs * cs * d0 + real_t(2) * cs * sn * ek + sn * sn * d1;
            d(k + 1) = sn * sn * d0 - real_t(2) * cs * sn * ek + cs * cs * d1;
            e(k)     = cs * sn * (d1 - d0) + (cs * cs - sn * sn) * ek;

            if (k + 2 < end) {
                x = e(k);
                z = sn * e(k + 1);
                e(k + 1) *= cs;
            }

            // Accumulate the (real) Givens rotation into Q: Q = Q * G(k,k+1).
            // cs/sn are real_t; Q may be complex (it already carries the unitary
            // reduction and the phase D), and real*complex is well-formed.
            for (size_type i = 0; i < n; ++i) {
                value_type qik  = Q(i, k);
                value_type qik1 = Q(i, k + 1);
                Q(i, k)     = cs * qik + sn * qik1;
                Q(i, k + 1) = -sn * qik + cs * qik1;
            }
        }
    }

    // max_iter sweeps without deflating the whole tridiagonal: say so, as
    // eigenvalue(), schur() and the LAPACK path do, instead of returning the
    // unconverged diagonal (#853). The last sweep may have finished the job
    // ([[0,1],[1,0]] deflates in one), so test once more first.
    if (!converged) {
        converged = true;
        for (size_type i = 0; i + 1 < n; ++i)
            if (!detail::tridiagonal_negligible(e(i), d(i), d(i + 1), tol)) { converged = false; break; }
    }
    if (!converged)
        throw std::runtime_error("mtl::eigen_symmetric: the QR iteration did not converge in "
                                 + std::to_string(max_iter) + " iterations");

    // === Phase 3: Sort eigenvalues and reorder eigenvectors to match ===
    std::vector<std::pair<real_t, size_type>> eig_idx(n);
    for (size_type i = 0; i < n; ++i)
        eig_idx[i] = {d(i), i};
    std::sort(eig_idx.begin(), eig_idx.end());

    vec::dense_vector<real_t> eigenvalues(n);
    mat::dense2D<value_type> eigenvectors(n, n);
    for (size_type k = 0; k < n; ++k) {
        eigenvalues(k) = eig_idx[k].first;
        size_type orig = eig_idx[k].second;
        for (size_type i = 0; i < n; ++i)
            eigenvectors(i, k) = Q(i, orig);
    }

    return EigenResult{eigenvalues, eigenvectors};
}

#ifdef MTL5_HAS_DEVICE_BACKEND
/// eigenvalue_symmetric and eigen_symmetric for a matrix in device memory
/// (#1087). It is not a FieldMatrix, which needs host element access, so the
/// overloads above do not take it; these hand it to its backend. tol and
/// max_iter are the generic iteration's, unused there, as on the LAPACK path.
template <typename Accumulator = void, typename M>
    requires (interface::device::eigen_dispatches_v<Accumulator, M> && !FieldMatrix<M>)
auto eigenvalue_symmetric(const M& A, typename M::value_type tol = typename M::value_type(0),
                          typename M::size_type max_iter = 0) {
    static_cast<void>(tol);
    static_cast<void>(max_iter);
    return interface::device::syevd(A, nullptr, "mtl::eigenvalue_symmetric");
}

template <typename Accumulator = void, typename M>
    requires (interface::device::eigen_dispatches_v<Accumulator, M> && !FieldMatrix<M>)
auto eigen_symmetric(const M& A, typename M::value_type tol = typename M::value_type(0),
                     typename M::size_type max_iter = 0) {
    static_cast<void>(tol);
    static_cast<void>(max_iter);
    using value_type = typename M::value_type;
    mat::dense2D<value_type> Q;
    auto w = interface::device::syevd(A, &Q, "mtl::eigen_symmetric");
    return detail::eigen_symmetric_result<value_type, value_type>{std::move(w), std::move(Q)};
}
#endif

} // namespace mtl
