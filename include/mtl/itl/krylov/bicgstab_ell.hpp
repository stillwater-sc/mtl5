#pragma once
// MTL5 -- BiCGSTAB(ell) solver: BiCGSTAB with higher-order stabilization
// Ported from MTL4 (Jan Bos / Peter Gottschling). Uses single right PC.
#include <mtl/concepts/vector.hpp>   // FieldVector (#503)
#include <cstddef>
#include <vector>
#include <mtl/vec/dense_vector.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/operation/dot.hpp>
#include <mtl/operation/norms.hpp>
#include <mtl/operation/mult.hpp>
#include <mtl/itl/krylov/apply_operator.hpp>
#include <mtl/itl/krylov/scaled_rhs.hpp>
#include <mtl/itl/krylov/pow2_rescale.hpp>
#include <mtl/concepts/magnitude.hpp>
#include <cstdlib>
#include <limits>
#include <mtl/detail/exceptions.hpp>
#include <stdexcept>
#include <mtl/math/identity.hpp>

namespace mtl::itl {

/// BiCGSTAB(ell) method for non-symmetric systems.
/// ell >= 1 controls the degree of the stabilization polynomial.
/// Higher ell may improve convergence on stiff or highly non-normal problems.
///
/// Accumulator (optional): accumulation type for the dot products and the
/// matrix-vector products (see math/accumulator_traits.hpp, #158).
/// Defaults to void, matching dot()/mult()'s own default -- unspecified
/// behavior is unchanged. two_norm() calls are NOT routed through
/// Accumulator, matching the convention set by cg/bicgstab/gmres/idr_s/bicg.
/// A is a Matrix or any LinearOperator (A * x). With a matrix-free A the
/// Accumulator reaches only the dot products (apply_operator.hpp, #278).
template <typename Accumulator = void,
          typename LinearOp, typename VecX, typename VecB,
          typename PC, typename Iter>
    requires FieldVector<VecX>
int bicgstab_ell(const LinearOp& A, VecX& x, const VecB& b, const PC& M,
                 Iter& iter, std::size_t ell) {
    using value_type = typename VecX::value_type;
    using size_type  = typename VecX::size_type;
    const size_type n = x.size();
    const auto zero = math::zero<value_type>();
    const auto one  = math::one<value_type>();

    // ell = 0 has no BiCG part and no polynomial: the MR part read gamma(1) of
    // a vector of size 1 and returned error 3 with x = 0 (issue 924). gmres and
    // idr_s reject the equivalent.
    if (ell < 1)
        ::mtl::detail::throw_or_abort(std::invalid_argument("bicgstab_ell: ell must be at least 1"));

    // b's own copy, scaled near 1 when ||b|| is extreme (scaled_rhs.hpp, issue 924).
    detail::scaled_rhs<VecX, VecB> rhs(x, b, true);
    const auto& bs = rhs.b();

    // Workspace: r_hat[0..ell] and u_hat[0..ell]
    std::vector<vec::dense_vector<value_type>> r_hat(ell + 1, vec::dense_vector<value_type>(n));
    std::vector<vec::dense_vector<value_type>> u_hat(ell + 1, vec::dense_vector<value_type>(n));

    vec::dense_vector<value_type> x0(n), r0_tilde(n), y(n);
    vec::dense_vector<value_type> x_cycle(n);   // internal x at a scaled cycle's start
    value_type rho_0 = one, alpha = zero, omega = one;

    // MR part workspace
    mat::dense2D<value_type> tau(ell + 1, ell + 1);
    vec::dense_vector<value_type> sigma(ell + 1);
    vec::dense_vector<value_type> gamma(ell + 1);
    vec::dense_vector<value_type> gamma_a(ell + 1);
    vec::dense_vector<value_type> gamma_aa(ell + 1);

    // The operator K = A M^{-1}, applied as 2^-ks K (issue 1103). r_hat[j]
    // and u_hat[j] scale as K^j, and sigma(j) = r_hat[j]^H r_hat[j] as
    // K^(2j): with M or A scaled by 2^+-300 and ell = 2 that left double's
    // range (error 3 or 6 after one iteration), and at 2^+-600 r_hat[2]
    // itself did. So the first product sets ks to its growth exponent,
    // e = log2(max |K u| / max |u|), when K^(2 ell) at that scale would come
    // within a square root of the range. That is K's scale as one vector
    // shows it, and it is what a K scaled as a whole (an A or M off by a
    // power of two) needs. It is not ||K||: where K's growth itself varies
    // by more than about 2^(256 / ell) over the space, some power may still
    // leave the range, as it did before; no single scale keeps every power
    // of such a K in range. Every quantity of the method then
    // scales by a power of two of 2^-ks: exactly, without rounding, so the
    // iterates are those of the unscaled K, bit for bit, wherever those were
    // in range. Internal x tracks z' with (2^-ks K) z' = b, so z = 2^-ks z'.
    // A K whose powers stay in range keeps ks = 0, the original path.
    //
    // The scale must not break a system the unscaled method solves. For
    // A = [[2^-300, 2^300], [2^-300, 0]], b = e1, the first product shows a
    // growth of 2^-300, and with ks = -300 a later product overflowed (NaN,
    // or a false breakdown when the growth is the other way round), where
    // the unscaled method converges (#1108 review). The scale also squares
    // in the MR part: for A = [[2^-300, 2^300], [2^-299, 2^300]], ell = 1,
    // the scaled products were finite but sigma = r^H r overflowed, and the
    // solve reported a false breakdown. So while a scale is in use, a cycle
    // that leaves the range -- a product with a non-finite entry or a
    // nonzero operand mapped below the smallest normal number, a breakdown
    // (rho, gamma or omega = 0), or a non-finite x or residual at its end,
    // which is where an overflow in the MR scalars shows -- is discarded:
    // the solve goes back to the x the cycle started from and restarts
    // from it on the unscaled K, for good. A breakdown there is the
    // unscaled method's own. A first cycle discarded this way takes the
    // unscaled method's path from the caller's x. The discarded cycle still
    // counts as an iteration, as work done: the iteration types cannot
    // take one back, so that path needs one iteration more than the
    // unscaled method's (#1108 review). The checks cost a copy of x and two
    // norms per cycle, and a norm per product, only while a scale is in use.
    using mag_t = magnitude_t<value_type>;
    int ks = 0;
    bool ks_known = false;
    bool left_range = false;   // a scaled cycle left the range: discard it, go on unscaled
    auto finite = [](const vec::dense_vector<value_type>& v) {
        return mtl::infinity_norm(v) <= std::numeric_limits<mag_t>::max();   // false for inf, NaN
    };
    auto product_left_range = [&](const vec::dense_vector<value_type>& src,
                                  const vec::dense_vector<value_type>& dst) {
        const mag_t d = mtl::infinity_norm(dst);
        if (!(d <= std::numeric_limits<mag_t>::max())) return true;   // inf or NaN
        return d < std::numeric_limits<mag_t>::min() && mtl::infinity_norm(src) > mag_t(0);
    };
    auto apply_K = [&](const vec::dense_vector<value_type>& src, vec::dense_vector<value_type>& dst) {
        M.solve(y, src);
        apply_operator<Accumulator>(A, y, dst);
        if (!ks_known) {
            ks_known = true;
            const int e = detail::max_abs_exponent(dst) - detail::max_abs_exponent(src);
            const auto limit = static_cast<std::size_t>(std::numeric_limits<mag_t>::max_exponent / 2);
            if (static_cast<std::size_t>(std::abs(e)) * 2 * ell > limit) ks = e;
        }
        if (ks != 0) {
            detail::scale_by_pow2(dst, -ks, dst);
            if (product_left_range(src, dst)) left_range = true;
        }
    };

    // Helper lambda: convert internal x to real solution
    // The algorithm solves (A * M^{-1}) * z = b; internal x tracks z
    // (z' = 2^ks z when the operator is rescaled, above).
    // Real solution = M^{-1} * z + x0.
    auto finalize = [&]() {
        if (ks != 0) detail::scale_by_pow2(x, -ks, x);
        M.solve(y, x);
        for (size_type i = 0; i < n; ++i)
            x(i) = y(i) + x0(i);
    };

    // (Re)start from the real x, given r_hat[0] = b - A x: shift the problem
    // (x0 = x, internal x = 0), the fixed shadow residual
    // r0_tilde = r_hat[0] / ||r_hat[0]||, u_hat[0] = 0, fresh scalars.
    auto start = [&](value_type norm_r0) {
        for (size_type i = 0; i < n; ++i) {
            x0(i) = x(i);
            x(i) = zero;
            r0_tilde(i) = r_hat[0](i) / norm_r0;
            u_hat[0](i) = zero;
        }
        rho_0 = one;
        alpha = zero;
        omega = one;
    };

    // r_hat[0] = b - A x0, without the product when x0 = 0.
    if (mtl::two_norm(x) != zero) {
        apply_operator<Accumulator>(A, x, y);
        for (size_type i = 0; i < n; ++i)
            r_hat[0](i) = bs(i) - y(i);
    } else {
        for (size_type i = 0; i < n; ++i)
            r_hat[0](i) = bs(i);
    }
    value_type norm_r0 = mtl::two_norm(r_hat[0]);
    // An exact x0: the controller still records it (a reused one kept the
    // error and residual of its last solve).
    if (norm_r0 == zero) {
        iter.finished(rhs.norm(r_hat[0]));
        return iter;
    }

    // The loop tests r_hat[0], the residual it updates by recurrence, which
    // drifts from b - A x by rounding. On a strongly nonnormal
    // convection-diffusion system without a PC, BiCGSTAB(2) reported 7e-11 at
    // a true residual of 7e-3 (issue 873). So when it has converged (or
    // reached the limit) the true residual decides, and if that has not
    // converged it restarts from the current x, as tfqmr does (#752). The
    // check costs one product with A and one PC solve per claim of
    // convergence. The returned iter reflects the true residual.
    bool r_is_true = true;   // no step since r_hat[0] was computed from x
    for (;;) {
        start(norm_r0);
        bool converged_early = false;
        while (!converged_early && !iter.finished(rhs.norm(r_hat[0]))) {
            ++iter;
            r_is_true = false;
            rho_0 = -omega * rho_0;
            if (ks != 0 || !ks_known) {
                for (size_type k = 0; k < n; ++k)
                    x_cycle(k) = x(k);
            }

            // BiCG part
            for (std::size_t j = 0; j < ell; ++j) {
                // rho_0 = 0 when the last rho_1 was 0: that step's alpha
                // became 0, and this beta was 0 / 0, so x was NaN and the
                // error 6 (issue 1103). A breakdown, as in bicgstab. The test
                // is at the division, not at rho_1 = 0: the MR part can still
                // use a step whose rho_1 is 0, and converge (#1108 review).
                if (rho_0 == zero) {
                    if (ks != 0) { left_range = true; break; }
                    iter.fail(2, "bicgstab_ell breakdown: rho == 0");
                    finalize();
                    return iter;
                }
                value_type rho_1 = mtl::dot<Accumulator, value_type>(r0_tilde, r_hat[j]);
                value_type beta = alpha * rho_1 / rho_0;
                rho_0 = rho_1;

                for (std::size_t i = 0; i <= j; ++i) {
                    for (size_type k = 0; k < n; ++k)
                        u_hat[i](k) = r_hat[i](k) - beta * u_hat[i](k);
                }

                // u_hat[j+1] = A * M^{-1} * u_hat[j]
                apply_K(u_hat[j], u_hat[j + 1]);
                if (left_range) break;

                value_type gamma_val = mtl::dot<Accumulator, value_type>(r0_tilde, u_hat[j + 1]);
                if (gamma_val == zero) {
                    if (ks != 0) { left_range = true; break; }
                    // With rho_0 = rho_1 = 0 too, alpha is 0 / 0: the
                    // breakdown is rho's, code 2 as in bicgstab (issue 1103).
                    if (rho_0 == zero)
                        iter.fail(2, "bicgstab_ell breakdown: rho == 0");
                    else
                        iter.fail(3, "bicgstab_ell breakdown: gamma == 0");
                    finalize();
                    return iter;
                }
                alpha = rho_0 / gamma_val;

                for (std::size_t i = 0; i <= j; ++i) {
                    for (size_type k = 0; k < n; ++k)
                        r_hat[i](k) -= alpha * u_hat[i + 1](k);
                }

                for (size_type k = 0; k < n; ++k)
                    x(k) += alpha * u_hat[0](k);

                // Early convergence check. r_hat[0] is now the residual of x, so
                // the update above comes first; MTL4 checked r_hat[j] before it,
                // returning x without its last step (x = 0 for A = 2I) and, for
                // j > 0, judging a vector that is not the residual (issue 866).
                // Only convergence: the iteration limit is tested once per
                // cycle. The true residual then decides, below.
                if (iter.converged_now(rhs.norm(r_hat[0]))) {
                    converged_early = true;
                    break;
                }

                // r_hat[j+1] = A * M^{-1} * r_hat[j]
                apply_K(r_hat[j], r_hat[j + 1]);
                if (left_range) break;
            }
            if (converged_early || left_range) break;

            // Modified Gram-Schmidt (MR part). The dots conjugate their first
            // argument, so the projection of r_j on r_i is r_i^H r_j / sigma_i
            // and gamma'_j = r_j^H r_0 / sigma_j. The arguments were the other
            // way round, which is the same for a real system and the conjugate
            // coefficient for a complex one (issue 924).
            //
            // sigma(j) = 0 when r_hat[j] is zero after the projections, a
            // direction already in the span of the earlier ones. It takes no
            // part in the minimization: tau(j, .) and gamma'(j) are 0. tau
            // kept the last cycle's value there, and gamma'(j) divided by the
            // zero (issue 1103). A zero sigma(ell) gives omega = 0, the
            // breakdown below.
            for (std::size_t j = 1; j <= ell; ++j) {
                for (std::size_t i = 1; i < j; ++i) {
                    if (sigma(i) == zero) {
                        tau(i, j) = zero;
                        continue;
                    }
                    tau(i, j) = mtl::dot<Accumulator, value_type>(r_hat[i], r_hat[j]) / sigma(i);
                    for (size_type k = 0; k < n; ++k)
                        r_hat[j](k) -= tau(i, j) * r_hat[i](k);
                }
                sigma(j) = mtl::dot<Accumulator, value_type>(r_hat[j], r_hat[j]);
                gamma_a(j) = sigma(j) == zero
                    ? zero
                    : mtl::dot<Accumulator, value_type>(r_hat[j], r_hat[0]) / sigma(j);
            }

            gamma(ell) = gamma_a(ell);
            omega = gamma(ell);

            if (omega == zero) {
                if (ks != 0) { left_range = true; break; }
                iter.fail(3, "bicgstab_ell breakdown: omega == 0");
                finalize();
                return iter;
            }

            // Back-solve for gamma
            for (std::size_t jj = 1; jj < ell; ++jj) {
                std::size_t j = ell - jj;
                value_type sum = zero;
                for (std::size_t i = j + 1; i <= ell; ++i)
                    sum += tau(j, i) * gamma(i);
                gamma(j) = gamma_a(j) - sum;
            }

            // Compute gamma_aa (double-prime)
            // gamma_aa(j) = gamma(j+1) + sum_{k=j+1}^{ell-1} tau(j,k) * gamma(k+1)
            for (std::size_t j = 1; j < ell; ++j) {
                value_type sum = zero;
                for (std::size_t k = j + 1; k < ell; ++k)
                    sum += tau(j, k) * gamma(k + 1);
                gamma_aa(j) = gamma(j + 1) + sum;
            }

            // Update x, r_hat[0], u_hat[0]
            for (size_type k = 0; k < n; ++k)
                x(k) += gamma(1) * r_hat[0](k);
            for (size_type k = 0; k < n; ++k)
                r_hat[0](k) -= gamma_a(ell) * r_hat[ell](k);
            for (size_type k = 0; k < n; ++k)
                u_hat[0](k) -= gamma(ell) * u_hat[ell](k);

            for (std::size_t j = 1; j < ell; ++j) {
                for (size_type k = 0; k < n; ++k)
                    u_hat[0](k) -= gamma(j) * u_hat[j](k);
                for (size_type k = 0; k < n; ++k)
                    x(k) += gamma_aa(j) * r_hat[j](k);
                for (size_type k = 0; k < n; ++k)
                    r_hat[0](k) -= gamma_a(j) * r_hat[j](k);
            }

            if (ks != 0 && !(finite(x) && finite(r_hat[0]))) {
                left_range = true;
                break;
            }
        }

        if (left_range) {
            // A scaled cycle left the range: it is discarded. x goes back
            // to the cycle's start, is converted with the scale it was
            // built with, and the solve restarts from it on the unscaled K
            // (above).
            for (size_type k = 0; k < n; ++k)
                x(k) = x_cycle(k);
            finalize();
            ks = 0;
            left_range = false;
        } else {
            // Convert to the real solution and undo the shift.
            finalize();
        }
        // Converged by the recurrence, or at the limit: the true residual
        // decides (finished() is true again at the limit).
        if (r_is_true) return iter;
        apply_operator<Accumulator>(A, x, y);
        for (size_type i = 0; i < n; ++i)
            r_hat[0](i) = bs(i) - y(i);
        r_is_true = true;
        if (iter.finished(rhs.norm(r_hat[0]))) return iter;
        norm_r0 = mtl::two_norm(r_hat[0]);
        if (norm_r0 == zero) return iter;
    }
}

} // namespace mtl::itl
