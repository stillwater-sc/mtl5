#pragma once
// MTL5 -- normwise backward error of an approximate linear-system solution.
//
// For an approximate solution x of A x = b, the normwise backward error is the
// size of the smallest (normwise) perturbation to the data for which x is the
// exact solution:
//
//     eta(x) = ||b - A x||_inf / ( ||A||_inf ||x||_inf + ||b||_inf )
//
// (Higham, "Accuracy and Stability of Numerical Algorithms", 2nd ed., Thm 7.1).
// This is the natural quality/termination metric for iterative refinement: a
// solution is backward-stable once eta(x) is at the level of the working unit
// roundoff. Universal-free -- generic over any arithmetic type; all norms are
// accumulated in double so the yardstick is precision-independent.
//
// A NaN or infinite entry in A, x or b (after the conversion to double) gives
// NaN, never 0, which would read as an exact solution. Data whose norms would
// overflow or underflow in double is scaled by powers of two first (issue 1064).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

#include <mtl/mat/dense2D.hpp>
#include <mtl/vec/dense_vector.hpp>

namespace mtl {

namespace detail {

/// m = max(m, v), except that a NaN v makes m NaN and keeps it there. A plain
/// std::max(m, v) returns m for a NaN v, which hid NaN residuals (issue 1064).
inline void max_keep_nan(double& m, double v) {
    if (std::isnan(m)) return;
    if (std::isnan(v) || v > m) m = v;
}

/// The binary exponent e with |v| = f * 2^e, 0.5 <= f < 1, for a finite nonzero v.
inline int binary_exponent(double v) {
    int e = 0;
    (void)std::frexp(v, &e);
    return e;
}

} // namespace detail

/// Normwise backward error eta(x) = ||b - A x||_inf / (||A||_inf ||x||_inf + ||b||_inf).
/// A must be square and match the length of x and b. Returns NaN when an entry
/// of A, x or b is NaN or infinite.
template <typename T, typename PA, typename PV>
double normwise_backward_error(const mat::dense2D<T, PA>& A,
                               const vec::dense_vector<T, PV>& x,
                               const vec::dense_vector<T, PV>& b) {
    const std::size_t n = A.num_rows();
    // Enforce the documented contract (mirrors lu_iterative_refine): A(i,j) is
    // indexed for i,j < n and x[j]/b[i] for j,i < n, so a non-square A or a short
    // x/b would read out of bounds.
    if (A.num_cols() != n)
        throw std::invalid_argument("normwise_backward_error: matrix must be square");
    if (static_cast<std::size_t>(x.size()) != n)
        throw std::invalid_argument("normwise_backward_error: x size does not match A");
    if (static_cast<std::size_t>(b.size()) != n)
        throw std::invalid_argument("normwise_backward_error: b size does not match A");

    // The largest magnitudes, and whether every entry is finite. max_keep_nan
    // turns a NaN entry into a NaN maximum; an infinity is caught by isfinite.
    double amax = 0.0, xmax = 0.0, bmax = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j)
            detail::max_keep_nan(amax, std::abs(static_cast<double>(A(i, j))));
        detail::max_keep_nan(xmax, std::abs(static_cast<double>(x[i])));
        detail::max_keep_nan(bmax, std::abs(static_cast<double>(b[i])));
    }
    if (!std::isfinite(amax) || !std::isfinite(xmax) || !std::isfinite(bmax))
        return std::numeric_limits<double>::quiet_NaN();
    // A zero A or x makes A x exactly zero, so r = b and eta = ||b|| / ||b||.
    // Settled here because the scaling below takes no exponent from a zero
    // factor and could shift a small b to 0.
    if (amax == 0.0 || xmax == 0.0)
        return bmax > 0.0 ? 1.0 : 0.0;

    // Scale A by 2^sa, x by 2^sx and b by 2^(sa+sx): the residual and the
    // denominator both scale by 2^(sa+sx), so the ratio is unchanged. The
    // exponents put the largest entries of A and x in [1, 2), and b's below 2,
    // so the scaled norms are at most 4n, and the larger of ||A|| ||x|| and
    // ||b|| is at least 1. A residual small enough to underflow is then below
    // eta's own resolution: with the dominant term at 1/4 instead, a
    // residual of 2^-1074 rounded to 0. Each entry is scaled by its own ldexp:
    // a combined factor could itself round to 0 or overflow. Powers of two
    // scale exactly, so when every magnitude sits well inside double's range
    // nothing is scaled, and nothing need be.
    const int ea = detail::binary_exponent(amax) - 1;   // amax / 2^ea in [1, 2)
    const int ex = detail::binary_exponent(xmax) - 1;
    const int eb = bmax > 0.0 ? detail::binary_exponent(bmax) - 1 : 0;
    constexpr int safe = 400;   // |e| <= 400: products and sums stay normal and finite
    int sa = 0, sx = 0;
    if (std::abs(ea) > safe || std::abs(ex) > safe || std::abs(eb) > safe) {
        // b dominates A x by 2^d: shrink x further so the scaled b stays below 2.
        const int d = bmax > 0.0 ? std::max(0, eb - ea - ex) : 0;
        sa = -ea;
        sx = -ex - d;
    }
    const int sb = sa + sx;
    auto scaled = [](double v, int s) { return s == 0 ? v : std::ldexp(v, s); };

    double rnorm = 0.0;   // ||b - A x||_inf
    double anorm = 0.0;   // ||A||_inf   (max abs row sum)
    double xnorm = 0.0;   // ||x||_inf
    double bnorm = 0.0;   // ||b||_inf
    for (std::size_t i = 0; i < n; ++i) {
        double ax = 0.0, rowsum = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            const double aij = scaled(static_cast<double>(A(i, j)), sa);
            ax     += aij * scaled(static_cast<double>(x[j]), sx);
            rowsum += std::abs(aij);
        }
        const double bi = scaled(static_cast<double>(b[i]), sb);
        rnorm = std::max(rnorm, std::abs(bi - ax));
        anorm = std::max(anorm, rowsum);
        xnorm = std::max(xnorm, std::abs(scaled(static_cast<double>(x[i]), sx)));
        bnorm = std::max(bnorm, std::abs(bi));
    }
    const double denom = anorm * xnorm + bnorm;
    return denom > 0.0 ? rnorm / denom : rnorm;
}

} // namespace mtl
