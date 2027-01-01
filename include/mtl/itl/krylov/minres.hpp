#pragma once
// MTL5 -- MINRES (Minimum Residual) solver for symmetric indefinite systems
// Lanczos-based 3-term recurrence with Givens rotations.
// Guarantees monotonically decreasing residual norm for symmetric A.
// Reference: Paige & Saunders (1975), Saad Algorithm 6.13.
#include <mtl/concepts/vector.hpp>   // FieldVector (#503)
#include <mtl/detail/nan.hpp>
#include <cmath>
#include <limits>
#include <mtl/vec/dense_vector.hpp>
#include <mtl/operation/dot.hpp>
#include <mtl/operation/norms.hpp>
#include <mtl/operation/mult.hpp>
#include <mtl/itl/krylov/apply_operator.hpp>
#include <mtl/itl/krylov/scaled_rhs.hpp>
#include <mtl/itl/krylov/spd_check.hpp>
#include <mtl/itl/krylov/pow2_rescale.hpp>
#include <utility>
#include <mtl/math/identity.hpp>
#include <mtl/math/pow2_scaling.hpp>

namespace mtl::itl {

/// MINRES method for symmetric (possibly indefinite) systems.
/// Solves A*x = b with preconditioner M and iteration controller iter.
/// A must be symmetric and M symmetric positive definite (Hermitian for a
/// complex system): the Lanczos process runs in the M^{-1} inner product.
/// An M found not to be -- a v^H M^{-1} v negative beyond rounding, at the
/// initial residual or at a Lanczos step -- stops the solve with error code 7
/// (basic_iteration::not_positive_definite), with x as the last valid step
/// left it (#949). Formerly its absolute value was taken, and the solve ran on
/// a Lanczos process that is not defined, to a generic breakdown (2) much later.
///
/// Accumulator (optional): accumulation type for the dot products and the
/// matrix-vector products (see math/accumulator_traits.hpp, #158).
/// Defaults to void, matching dot()/mult()'s own default -- unspecified
/// behavior is unchanged.
/// A is a Matrix or any LinearOperator (A * x). With a matrix-free A the
/// Accumulator reaches only the dot products (apply_operator.hpp, #278).
template <typename Accumulator = void,
          typename LinearOp, typename VecX, typename VecB,
          typename PC, typename Iter>
    requires FieldVector<VecX>
int minres(const LinearOp& A, VecX& x, const VecB& b, const PC& M, Iter& iter) {
    using value_type = typename VecX::value_type;
    using size_type  = typename VecX::size_type;
    using std::sqrt;
    using std::abs;

    const size_type n = x.size();
    const auto zero = math::zero<value_type>();

    // b's own copy, so x may alias b (issue 924). minres scales its own dot
    // products (#671), so the copy is not scaled.
    detail::scaled_rhs<VecX, VecB> rhs(x, b, false);
    const auto& bs = rhs.b();

    // Preconditioned Lanczos in the M^{-1} inner product (Paige & Saunders;
    // Greenbaum, Iterative Methods, Sec. 8.2). With M SPD this is MINRES on
    // M^{-1/2} A M^{-1/2}, which is symmetric. The former loop ran Lanczos on
    // A M^{-1} in the plain inner product, which is symmetric only for M = cI:
    // a diagonal PC with a varying diagonal did not converge (issue 866).
    //
    //   v: the Lanczos vectors in A's range, scaled so that v^T M^{-1} v = 1;
    //   z = M^{-1} v, the direction the solution is built from;
    //   beta = sqrt(v^T M^{-1} v), alpha = z^T A z.
    // One preconditioner solve and one product with A per step.
    vec::dense_vector<value_type> v_old(n), v(n), v_new(n);
    vec::dense_vector<value_type> z(n), z_new(n);
    vec::dense_vector<value_type> d(n), d_old(n), d_older(n);
    vec::dense_vector<value_type> w(n);

    // ||v||_{M^{-1}} = sqrt(v^T z), z = M^{-1} v; real and positive for an SPD
    // (HPD) M, which MINRES requires.
    //
    // The plain v^T z first: one dot product. It is used when it lies well
    // inside the range, |v^T z| in [min / eps, max]: an overflow anywhere in
    // the sum gives inf, and a term lost to underflow is then below eps of the
    // result. Otherwise (issue 963) it is formed as sqrt(a) sqrt(c) sqrt(|(v/a)^T (z/c)|)
    // with a = ||v||_2 (two_norm scales) and c = max |z_i|, so v^T z cannot
    // overflow or underflow for an operator of 2^+-600 (#671), nor when z's
    // entries are finite but its 2-norm is not (z = 2^1023 ones with n = 16).
    // The scaled form costs four passes and 2n divisions; on every step it made
    // MINRES with a diagonal M about 45% slower per iteration (#869, issue 963).
    // `tmp` holds v/a and `zs` z/c, in the scaled form only.
    // A v^T z negative beyond rounding sets `indefinite_m` (#949); within
    // rounding its absolute value is taken, so an SPD M is unaffected. A
    // non-negative plain v^T z needs no such test.
    vec::dense_vector<value_type> zs(n);
    bool indefinite_m = false;
    bool m_norm_plain = false;   // the last m_norm took the plain form
    auto m_norm = [&](const vec::dense_vector<value_type>& vv, const vec::dense_vector<value_type>& zz,
                      vec::dense_vector<value_type>& tmp) -> value_type {
        using mag_t = magnitude_t<value_type>;
        m_norm_plain = false;
        {
            // Only a non-negative real part takes the plain form. A negative
            // one goes to the scaled form, whose code-7 test (#949) uses the
            // norms of v/a and z/c: the norms of v and z themselves can
            // overflow where v^T z does not (16 entries of v = 2^-8 and
            // z = -2^1023: v^T z = -2^1019, ||z|| = inf), and an infinite
            // tolerance would pass a preconditioner that is not positive
            // definite (#968 review).
            const value_type vz = mtl::dot<Accumulator, value_type>(vv, zz);
            const mag_t avz = abs(vz);
            mag_t re;
            if constexpr (is_complex_v<value_type>) re = vz.real(); else re = vz;
            if (re >= mag_t(0)
                && avz >= std::numeric_limits<mag_t>::min() / std::numeric_limits<mag_t>::epsilon()
                && avz <= std::numeric_limits<mag_t>::max()) {
                m_norm_plain = true;
                return value_type(sqrt(avz));
            }
        }
        const auto a = mtl::two_norm(vv);
        if (a == decltype(a)(0)) return zero;
        const auto c = mtl::infinity_norm(zz);
        if (c == decltype(c)(0)) return zero;
        for (size_type i = 0; i < n; ++i) {
            tmp(i) = vv(i) / a;
            zs(i)  = zz(i) / c;
        }
        const value_type vz = mtl::dot<Accumulator, value_type>(tmp, zs);
        if (detail::not_positive_definite<Accumulator>(
                vz, std::size_t(n), [&] { return std::pair{mtl::two_norm(tmp), mtl::two_norm(zs)}; }))
            indefinite_m = true;
        return value_type(sqrt(a) * sqrt(c) * sqrt(abs(vz)));
    };

    // Whether the solve z = M^-1 v left the range (issue 971): a non-finite
    // z, or a nonzero v whose z is zero or subnormal throughout. Asked only
    // when the M-norm could not take its plain form, so never on the normal path.
    auto solve_left_range = [&](const vec::dense_vector<value_type>& vv,
                                const vec::dense_vector<value_type>& zz) -> bool {
        using mag_t = magnitude_t<value_type>;
        const mag_t zmax = mtl::infinity_norm(zz);
        if (!mtl::detail::is_finite_magnitude(zmax)) return true;
        return zmax < std::numeric_limits<mag_t>::min() && mtl::infinity_norm(vv) > mag_t(0);
    };

    // Initial residual: r = b - A*x
    apply_operator<Accumulator>(A, x, w);
    for (size_type i = 0; i < n; ++i)
        v(i) = bs(i) - w(i);
    const auto r0_norm = mtl::two_norm(v);
    M.solve(z, v);
    value_type beta = m_norm(v, z, w);
    if (indefinite_m) {
        iter.fail(detail::not_positive_definite_code,
                  "minres: the preconditioner is not positive definite (r0^T M^-1 r0 < 0)");
        return iter;
    }

    // ||r0||_{M^-1} = 0: r0 = 0, or an M^-1 that maps r0 to 0. The iteration
    // object records the residual, rather than keeping the state of an
    // earlier solve (issue 924). An r0 that meets the tolerance (atol) has
    // converged; any other is a breakdown, since the Lanczos process cannot
    // start.
    if (beta == zero) {
        if (!iter.finished(r0_norm))
            iter.fail(2, "minres breakdown: ||r0||_M == 0 for an unconverged r0");
        return iter;
    }

    for (size_type i = 0; i < n; ++i) {
        v(i) /= beta;
        z(i) /= beta;
        v_old(i) = zero;
        d(i) = zero;
        d_old(i) = zero;
        d_older(i) = zero;
    }

    // Givens rotation state: G_{j-2} and G_{j-1}
    value_type cs_old = value_type(1);   // c_{j-2}
    value_type sn_old = zero;            // s_{j-2}
    value_type cs     = value_type(1);   // c_{j-1}
    value_type sn     = zero;            // s_{j-1}

    // Transformed RHS: |eta| is the residual in the M^{-1} norm. Scaled by
    // ||r0||_2 / ||r0||_{M^{-1}}, it estimates the 2-norm the iteration object
    // tests (exactly so for M = I); when the estimate meets the tolerance the
    // true residual decides, and the recurrence goes on if it has not.
    value_type eta = beta;
    auto scale = r0_norm / abs(beta);
    auto true_residual = [&]() {
        apply_operator<Accumulator>(A, x, w);
        for (size_type i = 0; i < n; ++i)
            w(i) = bs(i) - w(i);
        return mtl::two_norm(w);
    };

    for (;;) {
        if (iter.finished(abs(eta) * scale)) {
            // Converged by the estimate, or at the limit: the true residual
            // decides (finished() is true again at the limit).
            const auto r_true = true_residual();
            if (iter.finished(r_true)) return iter;
            // The estimate met the tolerance and the true residual did not.
            // The estimate is calibrated to the true residual here, so it
            // lies above the tolerance again and decreases from there, as
            // gmres opens each cycle on the true residual (d4ff482). It
            // stayed below with M != cI, and every later step paid a
            // product with A for the true residual (issue 1103).
            if (abs(eta) != decltype(abs(eta))(0)) scale = r_true / abs(eta);
        }
        ++iter;

        // Lanczos step: w = A z, alpha = z^T A z
        apply_operator<Accumulator>(A, z, w);
        value_type alpha = mtl::dot<Accumulator, value_type>(z, w);

        // v_new = w - alpha*v - beta*v_old; beta_new = ||v_new||_{M^{-1}}
        for (size_type i = 0; i < n; ++i)
            v_new(i) = w(i) - alpha * v(i) - beta * v_old(i);
        M.solve(z_new, v_new);
        value_type beta_hat = m_norm(v_new, z_new, w);   // w is free until the next step
        // The new Lanczos vector is formed before it is normalized, so for M
        // scaled by s it scales as s^(-1/2), and its solve z_new = M^-1 v_new
        // as s^(-3/2): beyond about 2^+-700 z_new underflowed to 0 (a false
        // breakdown, code 2) or overflowed (code 6), while every other
        // quantity of the step was in range (issue 971). So when the M-norm
        // could not take its plain form and the solve left the range, the
        // solve is redone on v-hat = 2^-e v_new, with 2^e <= max |v_new_i|
        // (pow2_rescale.hpp): z-hat = M^-1 v-hat is then of M^-1's own scale.
        // beta-hat = ||v-hat||_{M^-1} = 2^-e beta_new exactly, so the
        // recurrences take beta_new = 2^e beta-hat, and v and z are
        // v-hat / beta-hat and z-hat / beta-hat, the same vectors. Where the
        // solve was in range nothing changes, bit for bit: e is 0.
        int ev = 0;
        if (!m_norm_plain && solve_left_range(v_new, z_new)) {
            ev = detail::max_abs_exponent(v_new);
            detail::scale_by_pow2(v_new, -ev, v_new);
            M.solve(z_new, v_new);
            indefinite_m = false;   // the first m_norm read the out-of-range z_new
            beta_hat = m_norm(v_new, z_new, w);
        }
        const value_type beta_new = detail::by_pow2(beta_hat, ev);
        if (indefinite_m) {
            iter.fail(detail::not_positive_definite_code,
                      "minres: the preconditioner is not positive definite (v^T M^-1 v < 0)");
            return iter;
        }

        // Apply previous Givens rotations to column [beta, alpha, beta_new]
        // of the tridiagonal matrix.

        // Step 1: Apply G_{j-2} to (0, beta) -> (epsilon, delta_bar)
        value_type epsilon   = sn_old * beta;
        value_type delta_bar = cs_old * beta;

        // Step 2: Apply G_{j-1} to (delta_bar, alpha) -> (delta, gamma_bar)
        value_type delta     = cs * delta_bar + sn * alpha;
        value_type gamma_bar = -sn * delta_bar + cs * alpha;

        // Step 3: Compute new Givens rotation G_j to zero beta_new, scaled by
        // an exact power of two so gamma does not overflow or underflow (#671)
        const auto g_new = math::givens_rotation(gamma_bar, beta_new);
        value_type gamma = g_new.r;

        if (gamma == zero) {
            iter.fail(2, "minres breakdown: gamma == 0");
            return iter;
        }

        value_type cs_new = g_new.c;
        value_type sn_new = g_new.s;

        // Update direction vectors
        // d_new = (z - delta*d_old - epsilon*d_older) / gamma, z = M^{-1} v.
        // The shift d_older <- d_old <- d exchanges storage instead of
        // copying two vectors (issue 1103); d then holds the old d_older,
        // which the loop overwrites.
        using std::swap;
        swap(d_older, d_old);
        swap(d_old, d);
        for (size_type i = 0; i < n; ++i)
            d(i) = (z(i) - delta * d_old(i) - epsilon * d_older(i)) / gamma;

        // Update solution
        value_type tau = cs_new * eta;
        for (size_type i = 0; i < n; ++i)
            x(i) += tau * d(i);

        // Update residual tracking
        eta = -sn_new * eta;

        // Shift Lanczos vectors: v_old <- v, (v, z) <- (v_new, z_new) / beta_new,
        // formed as (v-hat, z-hat) / beta-hat (the same, see above). v_old
        // takes v's storage, and v is overwritten below (issue 1103).
        swap(v_old, v);
        if (beta_hat != zero) {
            for (size_type i = 0; i < n; ++i) {
                v(i) = v_new(i) / beta_hat;
                z(i) = z_new(i) / beta_hat;
            }
        } else {
            for (size_type i = 0; i < n; ++i) {
                v(i) = zero;
                z(i) = zero;
            }
        }

        // Shift Givens state
        cs_old = cs;
        sn_old = sn;
        cs = cs_new;
        sn = sn_new;
        beta = beta_new;
    }
}

} // namespace mtl::itl
