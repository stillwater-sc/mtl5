#pragma once
// MTL5 -- layer norm and RMS norm over each row of a matrix (#1121)
//
//   row_layer_norm(X, gamma, beta, Y, eps):
//       Y(i, j) = (X(i, j) - mean_i) / sqrt(var_i + eps) * gamma[j] + beta[j]
//   row_rms_norm(X, gamma, Y, eps):
//       Y(i, j) = X(i, j) / sqrt(mean_j X(i, j)^2 + eps) * gamma[j]
//
// mean_i and var_i are row i's mean and its population variance (divided by
// the row's length n, as a transformer's normalization does). The variance
// is the mean of (X(i, j) - mean_i)^2, a second pass over the row, which
// does not cancel as the mean of squares minus the squared mean does. Y may
// be X, for the norm in place. gamma and beta have one element a column.
// eps >= 0 is the caller's: it has X's value type, so it is exact in
// whatever number type X holds. A constant row under the layer norm, and a
// row of zeros under the RMS norm, normalize to beta (0), whatever eps.
//
// The sums are taken in blocks of detail::softmax_block terms, each summed
// on its own (see row_softmax.hpp), on the host and on each GPU thread. A row
// whose sums overflow or underflow, though its norm does not, is summed again
// scaled by a power of two (see row_norm_host).
//
// Operands that are all in one device backend's memory run on its GPU (#1017),
// through interface/device_dispatch.hpp, as row_softmax does: dense2D<float>
// matrices and dense_vector<float> gamma and beta in CUDA, HIP, Metal or
// Vulkan memory, and on CUDA and HIP also double. Every other operand
// computes here, on the host, in X's value type. The elements are an ordered
// Field: a complex matrix has no layer norm here.
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include <mtl/concepts/matrix.hpp>
#include <mtl/concepts/vector.hpp>
#include <mtl/detail/exceptions.hpp>
#include <mtl/detail/same_object.hpp>
#include <mtl/math/identity.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/operation/norms.hpp>
#include <mtl/operation/row_reduce.hpp>
#include <mtl/operation/row_softmax.hpp>
#include <mtl/interface/device_dispatch.hpp>

namespace mtl {

namespace detail {

template <typename MX, typename VG, typename VB, typename MY>
void check_row_norm(const MX& X, const VG& gamma, const VB* beta, const MY& Y, const char* who) {
    // Checked in every build: a device kernel takes its sizes from these.
    const auto n = static_cast<std::size_t>(X.num_cols());
    if (static_cast<std::size_t>(Y.num_rows()) != static_cast<std::size_t>(X.num_rows()) ||
        static_cast<std::size_t>(Y.num_cols()) != n)
        throw_or_abort(std::invalid_argument(std::string(who) + ": the result's shape is not the matrix's"));
    if (static_cast<std::size_t>(gamma.size()) != n)
        throw_or_abort(std::invalid_argument(std::string(who) + ": gamma's size is not the matrix's column count"));
    if (beta != nullptr && static_cast<std::size_t>(beta->size()) != n)
        throw_or_abort(std::invalid_argument(std::string(who) + ": beta's size is not the matrix's column count"));
}

/// The sum over j in [0, n) of f(j), in blocks of softmax_block terms. The
/// next block's start is computed only below n, so a narrow size type, such
/// as a 16-bit one, cannot wrap.
template <typename T, typename SC, typename F>
T blocked_sum(SC n, F f) {
    T s = math::zero<T>();
    for (SC j0 = 0; j0 < n;) {
        const bool last = static_cast<std::size_t>(n - j0) <= softmax_block;
        const SC   j1   = last ? n : static_cast<SC>(j0 + SC(softmax_block));
        T part = math::zero<T>();
        for (SC j = j0; j < j1; ++j) part += f(j);
        s += part;
        if (last) break;
        j0 = j1;
    }
    return s;
}

/// The sums over j in [0, n) of f(j).first and f(j).second, each in blocks
/// of softmax_block terms, as blocked_sum.
template <typename T, typename SC, typename F>
void blocked_sum2(SC n, F f, T& first, T& second) {
    first  = math::zero<T>();
    second = math::zero<T>();
    for (SC j0 = 0; j0 < n;) {
        const bool last = static_cast<std::size_t>(n - j0) <= softmax_block;
        const SC   j1   = last ? n : static_cast<SC>(j0 + SC(softmax_block));
        T part1 = math::zero<T>(), part2 = math::zero<T>();
        for (SC j = j0; j < j1; ++j) {
            const auto [a, b] = f(j);
            part1 += a;
            part2 += b;
        }
        first += part1;
        second += part2;
        if (last) break;
        j0 = j1;
    }
}

// layer: layer norm with beta, else RMS norm (beta is null). Y may be X:
// each element of a row is read for the sums, then read and written in place.
//
// The layer norm's deviations are taken from the row's first element, shift,
// and then from their mean: d = (x - shift) - mean(x - shift). A constant
// row's deviations are then exactly 0, where a mean that rounds off the
// row's value would make them all one rounding error (#1121). The deviation
// pass also sums d, s1, which corrects the deviations (by s1/n, kept apart
// from the mean) and the sum of squares for what the rounded mean lost (the corrected two-pass algorithm): one 1 among
// 2^25 float zeros keeps its mean, 2^-25, though 1 - n*1 rounds.
//
// A row's sums can leave the range of T when its norm does not: the sum, or
// the sum of squares, or q/n + eps, overflows, or the squares underflow (as
// two_norm's can, #690). Then the row is summed again, scaled by a power of
// two near its largest magnitude, which is exact: the norm is the same
// function of the scaled row, with eps scaled by the square. The scale is
// held where it and eps scaled stay finite: where eps scaled would overflow,
// eps outweighs the squares that underflowed, and the unscaled sums stand.
// An ordinary row is never rescanned, and its result is the formula's. A type
// without frexp and ldexp (see rescalable_sum_squares_v) keeps the unscaled
// sums. Where the denominator is 0 (no deviations, and eps 0) the row is beta.
template <typename MX, typename VG, typename VB, typename MY>
void row_norm_host(const MX& X, const VG& gamma, const VB* beta, MY& Y, typename MX::value_type eps) {
    using T  = typename MX::value_type;
    using R  = typename MY::value_type;
    using SR = decltype(X.num_rows());
    using SC = decltype(X.num_cols());
    const auto m = X.num_rows();
    const auto n = X.num_cols();
    constexpr std::size_t bx = index_base_of<MX>();
    constexpr std::size_t by = index_base_of<MY>();
    auto x = [&](SR i, SC j) -> T { return static_cast<T>(X(i + SR(bx), j + SC(bx))); };
    const T count = static_cast<T>(static_cast<std::size_t>(n));
    for (SR i = 0; i < m; ++i) {
        T sc    = math::one<T>();   // the row's scale: 1, or 2^-e after a rescan
        T eps_s = eps;
        T shift = math::zero<T>(), mean = math::zero<T>(), corr = math::zero<T>(), q = math::zero<T>();
        auto moments = [&] {
            shift = beta != nullptr ? x(i, SC(0)) * sc : math::zero<T>();
            corr  = math::zero<T>();
            mean  = beta != nullptr ? blocked_sum<T>(n, [&](SC j) { return x(i, j) * sc - shift; }) / count
                                    : math::zero<T>();
            if (beta == nullptr) {
                q = blocked_sum<T>(n, [&](SC j) {
                    const T d = x(i, j) * sc;
                    return d * d;
                });
                return;
            }
            // The corrected two-pass algorithm: s1, the sum of the deviations,
            // is what the rounded mean of x - shift lost; it corrects the sum
            // of squares, and each deviation by corr, kept apart from mean,
            // whose rounding would lose it again.
            T s1;
            blocked_sum2<T>(n, [&](SC j) {
                const T d = (x(i, j) * sc - shift) - mean;
                return std::pair<T, T>(d * d, d);
            }, q, s1);
            corr = s1 / count;
            q -= s1 * (s1 / count);
            if (q < math::zero<T>()) q = math::zero<T>();
        };
        moments();
        if constexpr (rescalable_sum_squares_v<T>) {
            using std::abs;
            const T big  = std::numeric_limits<T>::max();
            const T tiny = std::numeric_limits<T>::min() / std::numeric_limits<T>::epsilon();
            if (!(abs(mean) <= big) || !(q <= big) || !(q / count + eps <= big) || q < tiny) {
                T amax = math::zero<T>();
                for (SC j = 0; j < n; ++j) max_propagating_nan(amax, T(abs(x(i, j))));
                // A NaN or an infinity in the row, or a row of zeros, keeps
                // the unscaled sums.
                if (amax <= big && amax > math::zero<T>()) {
                    using std::frexp;
                    using std::ldexp;
                    constexpr int emax = std::numeric_limits<T>::max_exponent - 2;
                    int e = 0;
                    frexp(amax, &e);   // amax = f 2^e, f in [0.5, 1)
                    e = e > emax ? emax : (e < -emax ? -emax : e);
                    const T scaled_eps = ldexp(eps, -2 * e);
                    if (scaled_eps <= big) {
                        sc    = ldexp(math::one<T>(), -e);
                        eps_s = scaled_eps;
                        moments();
                    }
                }
            }
        }
        using std::sqrt;
        const T r   = sqrt(q / count + eps_s);
        const T inv = r == math::zero<T>() ? math::zero<T>() : math::one<T>() / r;
        for (SC j = 0; j < n; ++j) {
            T v = (((x(i, j) * sc - shift) - mean) - corr) * inv * static_cast<T>(gamma[j]);
            if (beta != nullptr) v += static_cast<T>((*beta)[j]);
            Y(i + SR(by), j + SC(by)) = static_cast<R>(v);
        }
    }
}

template <typename MX, typename VG, typename VB, typename MY>
void row_norm(const MX& X, const VG& gamma, const VB* beta, MY& Y, typename MX::value_type eps, const char* who) {
    check_row_norm(X, gamma, beta, Y, who);
    if (X.num_rows() == 0 || X.num_cols() == 0) return;
#ifdef MTL5_HAS_DEVICE_BACKEND
    if constexpr (interface::device::row_norm_dispatches_v<MX, VG, VB, MY>) {
        interface::device::row_norm(X, gamma, beta, Y, eps);
        return;
    } else
#endif
    {
        if constexpr (FieldMatrix<MX> && FieldMatrix<MY>) {
            // Y itself is X in place (see row_norm_host). Any other Y over X's,
            // gamma's or beta's storage goes through a temporary, as mult's
            // results do (#840).
            const bool overlaps = (!same_object(X, Y) && storage_overlaps(Y, X)) || storage_overlaps(Y, gamma) ||
                                  (beta != nullptr && storage_overlaps(Y, *beta));
            if (overlaps) {
                mat::dense2D<typename MY::value_type> t(X.num_rows(), X.num_cols());
                row_norm_host(X, gamma, beta, t, eps);
                constexpr std::size_t by = index_base_of<MY>();
                using SR = decltype(Y.num_rows());
                using SC = decltype(Y.num_cols());
                for (SR i = 0; i < Y.num_rows(); ++i)
                    for (SC j = 0; j < Y.num_cols(); ++j) Y(i + SR(by), j + SC(by)) = t(i, j);
                return;
            }
            row_norm_host(X, gamma, beta, Y, eps);
        }
    }
}

} // namespace detail

/// Y = the layer norm of each row of X, scaled by gamma and shifted by beta.
/// Y may be X.
template <typename MX, typename VG, typename VB, typename MY>
    requires ((FieldMatrix<MX> && FieldMatrix<MY> && std::totally_ordered<typename MX::value_type> && Vector<VG> &&
               Vector<VB>)
#ifdef MTL5_HAS_DEVICE_BACKEND
              || interface::device::row_norm_dispatches_v<MX, VG, VB, MY>
#endif
              )
void row_layer_norm(const MX& X, const VG& gamma, const VB& beta, MY& Y, typename MX::value_type eps) {
    detail::row_norm(X, gamma, &beta, Y, eps, "mtl::row_layer_norm");
}

/// Y = the RMS norm of each row of X, scaled by gamma. Y may be X.
template <typename MX, typename VG, typename MY>
    requires ((FieldMatrix<MX> && FieldMatrix<MY> && std::totally_ordered<typename MX::value_type> && Vector<VG>)
#ifdef MTL5_HAS_DEVICE_BACKEND
              || interface::device::row_norm_dispatches_v<MX, VG, VG, MY>
#endif
              )
void row_rms_norm(const MX& X, const VG& gamma, MY& Y, typename MX::value_type eps) {
    detail::row_norm(X, gamma, static_cast<const VG*>(nullptr), Y, eps, "mtl::row_rms_norm");
}

} // namespace mtl
