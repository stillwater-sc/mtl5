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
// eps, which keeps a constant row finite, is the caller's: it has X's value
// type, so it is exact in whatever number type X holds.
//
// The sums are taken in blocks of detail::softmax_block terms, each summed
// on its own (see row_softmax.hpp), on the host and on each GPU thread. A row
// whose sums overflow, though its norm does not, is summed again scaled by a
// power of two (see row_norm_host).
//
// Operands that are all in one device backend's memory run on its GPU (#1017),
// through interface/device_dispatch.hpp, as row_softmax does: dense2D<float>
// matrices and dense_vector<float> gamma and beta in CUDA, HIP, Metal or
// Vulkan memory, and on CUDA and HIP also double. Every other operand
// computes here, on the host, in X's value type. The elements are a Field.
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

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

// layer: layer norm with beta, else RMS norm (beta is null). Y may be X:
// each element of a row is read for the sums, then read and written in place.
//
// A row's sum, or its sum of squares, can overflow when its mean and its
// variance do not (#1121, as two_norm's can, #690). Then the row is summed
// again, scaled by a power of two near its largest magnitude, which is exact:
// the norm is the same function of the scaled row, with eps scaled by the
// square. An ordinary row is never rescanned: its scale is 1, and its result
// is the unscaled formula's. A type without frexp and ldexp (see
// rescalable_sum_squares_v) keeps the unscaled sums.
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
        T    sc     = math::one<T>();   // the row's scale: 1, or 2^-e after an overflow
        T    eps_s  = eps;
        bool scaled = false;
        auto moments = [&](T& mean, T& q) {
            mean = math::zero<T>();
            if (beta != nullptr) mean = blocked_sum<T>(n, [&](SC j) { return x(i, j) * sc; }) / count;
            q = blocked_sum<T>(n, [&](SC j) {
                const T d = x(i, j) * sc - mean;
                return d * d;
            });
        };
        T mean, q;
        moments(mean, q);
        if constexpr (rescalable_sum_squares_v<T>) {
            using std::abs;
            const T big = std::numeric_limits<T>::max();
            if (!(abs(mean) <= big) || !(q <= big)) {
                T amax = math::zero<T>();
                for (SC j = 0; j < n; ++j) max_propagating_nan(amax, T(abs(x(i, j))));
                // A NaN or an infinity in the row keeps the unscaled sums.
                if (amax <= big && amax > math::zero<T>()) {
                    using std::frexp;
                    using std::ldexp;
                    int e = 0;
                    frexp(amax, &e);   // amax = f 2^e, f in [0.5, 1)
                    sc     = ldexp(math::one<T>(), -e);
                    eps_s  = ldexp(eps, -2 * e);
                    scaled = true;
                    moments(mean, q);
                }
            }
        }
        using std::sqrt;
        const T r = sqrt(q / count + eps_s);
        // Scaled, a zero r is a constant row whose scaled eps underflowed:
        // its deviations are all 0, and so is its norm.
        const T inv = scaled && !(r > math::zero<T>()) ? math::zero<T>() : math::one<T>() / r;
        for (SC j = 0; j < n; ++j) {
            T v = (x(i, j) * sc - mean) * inv * static_cast<T>(gamma[j]);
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
    requires ((FieldMatrix<MX> && FieldMatrix<MY> && Vector<VG> && Vector<VB>)
#ifdef MTL5_HAS_DEVICE_BACKEND
              || interface::device::row_norm_dispatches_v<MX, VG, VB, MY>
#endif
              )
void row_layer_norm(const MX& X, const VG& gamma, const VB& beta, MY& Y, typename MX::value_type eps) {
    detail::row_norm(X, gamma, &beta, Y, eps, "mtl::row_layer_norm");
}

/// Y = the RMS norm of each row of X, scaled by gamma. Y may be X.
template <typename MX, typename VG, typename MY>
    requires ((FieldMatrix<MX> && FieldMatrix<MY> && Vector<VG>)
#ifdef MTL5_HAS_DEVICE_BACKEND
              || interface::device::row_norm_dispatches_v<MX, VG, VG, MY>
#endif
              )
void row_rms_norm(const MX& X, const VG& gamma, MY& Y, typename MX::value_type eps) {
    detail::row_norm(X, gamma, static_cast<const VG*>(nullptr), Y, eps, "mtl::row_rms_norm");
}

} // namespace mtl
