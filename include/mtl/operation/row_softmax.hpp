#pragma once
// MTL5 -- the softmax of each row of a matrix (#1120)
//
// Y(i, j) = exp(X(i, j) - m_i) / sum_k exp(X(i, k) - m_i), with m_i the
// maximum of row i: subtracting it keeps every exponential at most 1, so the
// sum cannot overflow. Y may be X itself, for the softmax in place.
//
// row_softmax(X, Y, causal{offset}) masks the columns past each row's
// position, as a decoder's attention does: row i keeps the columns
// j <= i + offset, which a softmax spreads over, and the rest of the row is
// 0. With offset 0 a square X is the usual lower-triangular mask; a block of
// queries that follows `offset` earlier positions passes their count. Every
// row keeps its first column, so no row is empty.
//
// Special values follow from the formula, on the host and the devices alike:
// a NaN in a row's kept columns makes the whole row NaN (the maximum keeps a
// NaN, as row_max does), a -inf has probability 0, and a row whose kept
// columns are all -inf, or that has a +inf, is NaN (inf - inf).
//
// Operands that are all in one device backend's memory run on its GPU (#1017),
// through interface/device_dispatch.hpp, as row_max does: two dense2D<float>
// in CUDA, HIP, Metal or Vulkan memory, and on CUDA and HIP also double.
// Every other operand computes here, on the host, in X's value type. The
// operands' elements are a Field, so integer matrices do not compile: their
// probabilities would truncate to 0.
#include <cstddef>
#include <stdexcept>
#include <string>

#include <mtl/concepts/matrix.hpp>
#include <mtl/detail/exceptions.hpp>
#include <mtl/detail/same_object.hpp>
#include <mtl/math/identity.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/operation/norms.hpp>
#include <mtl/operation/row_reduce.hpp>
#include <mtl/interface/device_dispatch.hpp>

namespace mtl {

/// The causal mask of row_softmax: row i keeps the columns j <= i + offset.
struct causal {
    std::size_t offset = 0;
};

namespace detail {

/// The columns row i keeps: all n, or the first i + offset + 1 of them under
/// a causal mask, without overflowing for a large offset.
constexpr std::size_t softmax_kept(std::size_t i, std::size_t n, bool masked, std::size_t offset) noexcept {
    if (!masked || offset >= n || i >= n - 1 - offset) return n;
    return i + offset + 1;
}

template <typename MX, typename MY>
void check_row_softmax(const MX& X, const MY& Y, const char* who) {
    // Checked in every build: a device kernel takes its sizes from these.
    if (static_cast<std::size_t>(Y.num_rows()) != static_cast<std::size_t>(X.num_rows()) ||
        static_cast<std::size_t>(Y.num_cols()) != static_cast<std::size_t>(X.num_cols()))
        throw_or_abort(std::invalid_argument(std::string(who) + ": the result's shape is not the matrix's"));
}

// Y may be X itself: each element of a row is read for the maximum, read for
// its exponential, which is written in its place, and then scaled where it is.
// The row's sum is taken in blocks of softmax_block exponentials, each summed
// on its own: a float row of more than 2^24 ones would otherwise stop
// growing at 2^24, and blocks also shorten the rounding's chain of additions.
inline constexpr std::size_t softmax_block = 1024;

template <typename MX, typename MY>
void row_softmax_host(const MX& X, MY& Y, bool masked, std::size_t offset) {
    using T  = typename MX::value_type;
    using R  = typename MY::value_type;
    using SR = decltype(X.num_rows());
    using SC = decltype(X.num_cols());
    const auto m = X.num_rows();
    const auto n = X.num_cols();
    constexpr std::size_t bx = index_base_of<MX>();
    constexpr std::size_t by = index_base_of<MY>();
    // x(i, j) and y(i, j) count from zero, whatever the operands' index base.
    auto x = [&](SR i, SC j) -> T { return static_cast<T>(X(i + SR(bx), j + SC(bx))); };
    auto y = [&](SR i, SC j) -> decltype(auto) { return Y(i + SR(by), j + SC(by)); };
    for (SR i = 0; i < m; ++i) {
        const auto k = static_cast<SC>(softmax_kept(static_cast<std::size_t>(i), static_cast<std::size_t>(n),
                                                    masked, offset));
        T mx = x(i, 0);
        for (SC j = 1; j < k; ++j) max_propagating_nan(mx, x(i, j));
        T s = math::zero<T>();
        // The next block's start is computed only below k, so a narrow size
        // type, such as a 16-bit one, cannot wrap (#1121).
        for (SC j0 = 0; j0 < k;) {
            const bool last = static_cast<std::size_t>(k - j0) <= softmax_block;
            const SC   j1   = last ? k : static_cast<SC>(j0 + SC(softmax_block));
            T part = math::zero<T>();
            for (SC j = j0; j < j1; ++j) {
                using std::exp;
                const T e = exp(x(i, j) - mx);
                part += e;
                y(i, j) = static_cast<R>(e);
            }
            s += part;
            if (last) break;
            j0 = j1;
        }
        for (SC j = 0; j < k; ++j) y(i, j) = static_cast<R>(static_cast<T>(y(i, j)) / s);
        for (SC j = k; j < n; ++j) y(i, j) = math::zero<R>();
    }
}

template <typename MX, typename MY>
void row_softmax(const MX& X, MY& Y, bool masked, std::size_t offset, const char* who) {
    check_row_softmax(X, Y, who);
#ifdef MTL5_HAS_DEVICE_BACKEND
    if constexpr (interface::device::row_softmax_dispatches_v<MX, MY>) {
        interface::device::row_softmax(X, Y, masked, offset);
        return;
    } else
#endif
    {
        if constexpr (FieldMatrix<MX> && FieldMatrix<MY>) {
            if (X.num_rows() == 0 || X.num_cols() == 0) return;
            // Y itself is X in place (see row_softmax_host). Any other Y over
            // X's storage, such as a view of it, goes through a temporary, as
            // mult's results do (#840).
            if (!same_object(X, Y) && storage_overlaps(Y, X)) {
                mat::dense2D<typename MY::value_type> t(X.num_rows(), X.num_cols());
                row_softmax_host(X, t, masked, offset);
                constexpr std::size_t by = index_base_of<MY>();
                using SR = decltype(Y.num_rows());
                using SC = decltype(Y.num_cols());
                for (SR i = 0; i < Y.num_rows(); ++i)
                    for (SC j = 0; j < Y.num_cols(); ++j) Y(i + SR(by), j + SC(by)) = t(i, j);
                return;
            }
            row_softmax_host(X, Y, masked, offset);
        }
    }
}

} // namespace detail

/// Y(i, j) = the softmax of row i of X at column j. Y may be X.
template <typename MX, typename MY>
    requires ((FieldMatrix<MX> && FieldMatrix<MY>)
#ifdef MTL5_HAS_DEVICE_BACKEND
              || interface::device::row_softmax_dispatches_v<MX, MY>
#endif
              )
void row_softmax(const MX& X, MY& Y) {
    detail::row_softmax(X, Y, false, 0, "mtl::row_softmax");
}

/// The softmax of each row of X over its columns j <= i + mask.offset; the
/// columns past them are 0 in Y. Y may be X.
template <typename MX, typename MY>
    requires ((FieldMatrix<MX> && FieldMatrix<MY>)
#ifdef MTL5_HAS_DEVICE_BACKEND
              || interface::device::row_softmax_dispatches_v<MX, MY>
#endif
              )
void row_softmax(const MX& X, MY& Y, causal mask) {
    detail::row_softmax(X, Y, true, mask.offset, "mtl::row_softmax");
}

} // namespace mtl
