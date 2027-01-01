#pragma once
// MTL5 -- per-element work hint for the element-wise sweeps (issue 424).
//
// A dense element-wise sweep (detail::parallel_ewise_2d) sizes its grain from
// an estimate of what one operator()(r, c) of the expression costs, so that a
// chunk holds about the same amount of work whatever the expression. Almost
// every expression template costs 1 work unit per element. A lazy product
// (mat::expr::mat_mat_times_expr) does not: each element is an inner product
// of length K, so it specializes elem_work to say so.
//
// The hint is a runtime value, not a compile-time constant: K is a runtime
// dimension.
//
// The primary template passes the hint through the expression tree: an
// expression with operands (first()/second(), or operand()) costs as much per
// element as its most expensive operand, and a leaf costs 1. So every
// ordinary expression, and every container, stays at 1, while a lazy product
// inside a sum or a scaling (A * B + 0.0 * A, 2.0 * (A * B)) still reports K.

#include <algorithm>
#include <cstddef>
#include <type_traits>

namespace mtl::traits {

template <typename T>
struct elem_work;

/// The estimated cost, in work units, of one element access of e (at least 1).
template <typename T>
inline std::size_t elem_work_v(const T& e) {
    return elem_work<std::remove_cvref_t<T>>::value(e);
}

/// Primary: the largest hint among the operands, or 1 for a leaf.
template <typename T>
struct elem_work {
    static std::size_t value(const T& e) {
        if constexpr (requires { e.first(); e.second(); }) {
            return std::max(elem_work_v(e.first()), elem_work_v(e.second()));
        } else if constexpr (requires { e.operand(); }) {
            return elem_work_v(e.operand());
        } else {
            (void)e;
            return 1;
        }
    }
};

} // namespace mtl::traits
