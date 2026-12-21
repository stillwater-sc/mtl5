#pragma once
// MTL5 -- reductions over each row of a matrix (#1123)
//
// r[i] = max_j A(i, j), sum_j A(i, j) or sum_j A(i, j)^2: the row maximum,
// the row sum and the row sum of squares, into a vector of A's row count.
// Softmax (#1120) and the layer and RMS norms (#1121) are built on them.
//
// Operands that are all in one device backend's memory run on its GPU (#1017),
// through interface/device_dispatch.hpp, as mult does: a dense2D<float> and a
// dense_vector<float> in CUDA, HIP, Metal or Vulkan memory, and on CUDA and
// HIP also double. Every other operand computes here, on the host.
//
// row_max propagates a NaN, as max and infinity_norm do (#690): a row with a
// NaN has NaN for its maximum, wherever the NaN is. A matrix with rows but no
// columns has no row maximum: row_max throws std::invalid_argument, as max of
// an empty collection does; its row sums are zero.
//
// ACCUMULATOR (#585): row_sum<Accumulator> and row_sum_squares<Accumulator>
// accumulate each row through math::accumulator_traits and round it once, as
// sum<Accumulator> does. The device kernels accumulate in the element type,
// under the default accumulator only: a non-void accumulator computes here.
#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include <mtl/concepts/matrix.hpp>
#include <mtl/concepts/vector.hpp>
#include <mtl/detail/exceptions.hpp>
#include <mtl/detail/row_reduction.hpp>
#include <mtl/detail/same_object.hpp>
#include <mtl/math/accumulator_traits.hpp>
#include <mtl/math/identity.hpp>
#include <mtl/operation/norms.hpp>
#include <mtl/vec/dense_vector.hpp>
#include <mtl/interface/device_dispatch.hpp>

namespace mtl {

namespace detail {

template <typename M, typename V>
void check_row_reduce(const M& A, const V& r, row_reduction kind, const char* who) {
    // Checked in every build: a device kernel takes its sizes from these.
    if (static_cast<std::size_t>(r.size()) != static_cast<std::size_t>(A.num_rows()))
        throw_or_abort(std::invalid_argument(std::string(who) + ": the result's size is not the matrix's row count"));
    if (kind == row_reduction::max && A.num_rows() != 0 && A.num_cols() == 0)
        throw_or_abort(std::invalid_argument(std::string(who) + ": a row with no columns has no maximum"));
}

// The reduction is a template argument, so a sum never instantiates the
// maximum's ordering: row_sum of a complex matrix compiles.
/// The first index of M's element access: 1 for a matrix with f_index, else 0.
/// A view with no index type of its own, such as trans(A), passes its indices
/// through to the matrix it wraps, so it has that matrix's base. r stays
/// zero-based.
template <typename M>
constexpr std::size_t index_base_of() {
    if constexpr (requires { M::index_type::base; })
        return M::index_type::base;
    else if constexpr (requires(const M& x) { x.base(); })
        return index_base_of<std::remove_cvref_t<decltype(std::declval<const M&>().base())>>();
    else
        return 0;
}

template <typename Accumulator, row_reduction Kind, typename M, typename V>
void row_reduce_host(const M& A, V& r) {
    using T = typename M::value_type;
    using R = typename V::value_type;
    using SR = decltype(A.num_rows());
    using SC = decltype(A.num_cols());
    const auto m = A.num_rows();
    const auto n = A.num_cols();
    constexpr std::size_t b = index_base_of<M>();
    // a(i, j) is element (i, j) counted from zero, whatever A's index base.
    auto a = [&](SR i, SC j) -> T { return static_cast<T>(A(i + SR(b), j + SC(b))); };
    for (SR i = 0; i < m; ++i) {
        if constexpr (Kind == row_reduction::max) {
            T best = a(i, 0);
            for (SC j = 1; j < n; ++j) max_propagating_nan(best, a(i, j));
            r[i] = static_cast<R>(best);
        } else if constexpr (!std::is_void_v<Accumulator>) {
            using AT = math::accumulator_traits<Accumulator, T>;
            Accumulator acc;
            AT::clear(acc);
            for (SC j = 0; j < n; ++j) {
                const T x = a(i, j);
                if constexpr (Kind == row_reduction::sum)
                    AT::add_product(acc, x, math::one<T>());
                else
                    AT::add_product(acc, x, x);
            }
            r[i] = static_cast<R>(AT::template value<T>(acc));
        } else {
            T acc = math::zero<T>();
            for (SC j = 0; j < n; ++j) {
                const T x = a(i, j);
                if constexpr (Kind == row_reduction::sum)
                    acc += x;
                else
                    acc += x * x;
            }
            r[i] = static_cast<R>(acc);
        }
    }
}

template <typename Accumulator, row_reduction Kind, typename M, typename V>
void row_reduce(const M& A, V& r, const char* who) {
    check_row_reduce(A, r, Kind, who);
#ifdef MTL5_HAS_DEVICE_BACKEND
    if constexpr (interface::device::row_reduce_dispatches_v<Accumulator, M, V>) {
        interface::device::row_reduce(A, r, Kind);
        return;
    } else
#endif
    {
        if constexpr (Matrix<M> && Vector<V>) {
            if (A.num_rows() == 0) return;
            // r is written while A is read: an r over A's own storage goes through
            // a temporary, as mult's results do (#840). The temporary owns its
            // elements, so r may be a view, such as a strided one, that cannot
            // be constructed from a size.
            if (storage_overlaps(r, A)) {
                vec::dense_vector<typename V::value_type> t(r.size());
                row_reduce_host<Accumulator, Kind>(A, t);
                for (decltype(r.size()) i = 0; i < r.size(); ++i) r[i] = t[i];
                return;
            }
            row_reduce_host<Accumulator, Kind>(A, r);
        }
    }
}

} // namespace detail

/// r[i] = max_j A(i, j); a NaN in row i makes r[i] NaN.
template <typename M, typename V>
    requires ((Matrix<M> && Vector<V>)
#ifdef MTL5_HAS_DEVICE_BACKEND
              || interface::device::row_reduce_dispatches_v<void, M, V>
#endif
              )
void row_max(const M& A, V& r) {
    detail::row_reduce<void, row_reduction::max>(A, r, "mtl::row_max");
}

/// r[i] = sum_j A(i, j).
template <typename Accumulator = void, typename M, typename V>
    requires ((Matrix<M> && Vector<V>)
#ifdef MTL5_HAS_DEVICE_BACKEND
              || interface::device::row_reduce_dispatches_v<Accumulator, M, V>
#endif
              )
void row_sum(const M& A, V& r) {
    detail::row_reduce<Accumulator, row_reduction::sum>(A, r, "mtl::row_sum");
}

/// r[i] = sum_j A(i, j)^2, the squared two-norm of row i.
template <typename Accumulator = void, typename M, typename V>
    requires ((Matrix<M> && Vector<V>)
#ifdef MTL5_HAS_DEVICE_BACKEND
              || interface::device::row_reduce_dispatches_v<Accumulator, M, V>
#endif
              )
void row_sum_squares(const M& A, V& r) {
    detail::row_reduce<Accumulator, row_reduction::sum_squares>(A, r, "mtl::row_sum_squares");
}

} // namespace mtl
