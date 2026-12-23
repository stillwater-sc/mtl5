#pragma once
// MTL5 -- Operator overloads for matrix types (expression template returns)
#include <type_traits>
#include <cassert>
#include <algorithm>
#include <cstddef>
#include <mtl/detail/index.hpp>   // index_base_of
#include <mtl/detail/thread_pool.hpp>
#include <mtl/detail/wrapping_arithmetic.hpp>
#include <mtl/interface/dispatch_traits.hpp>   // interface::row_grain
#include <mtl/concepts/matrix.hpp>
#include <mtl/concepts/vector.hpp>
#include <mtl/concepts/collection.hpp>
#include <mtl/concepts/scalar.hpp>
#include <mtl/traits/is_expression.hpp>
#include <mtl/detail/expr_storage.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/mat/compressed2D.hpp>
#include <mtl/mat/view/transposed_view.hpp>
#include <mtl/vec/dense_vector.hpp>
#include <mtl/math/identity.hpp>
#include <mtl/functor/scalar/plus.hpp>
#include <mtl/functor/scalar/minus.hpp>
#include <mtl/functor/scalar/times.hpp>
#include <mtl/functor/scalar/divide.hpp>
#include <mtl/mat/expr/mat_mat_op_expr.hpp>
#include <mtl/mat/expr/mat_scal_op_expr.hpp>
#include <mtl/mat/expr/mat_negate_expr.hpp>
#include <mtl/mat/expr/mat_mat_times_expr.hpp>
#include <mtl/operation/spgemm.hpp>
#include <mtl/operation/mult.hpp>

namespace mtl::mat {

// -- Binary arithmetic (lazy) -------------------------------------------
// Forwarding references: lvalue operands stored by const ref, rvalue by value.

template <typename M1, typename M2>
    requires (Matrix<std::remove_cvref_t<M1>> && Matrix<std::remove_cvref_t<M2>>)
auto operator+(M1&& a, M2&& b) {
    using S1 = detail::expr_store_t<M1>;
    using S2 = detail::expr_store_t<M2>;
    return expr::mat_mat_op_expr<S1, S2, functor::scalar::plus>(
        std::forward<M1>(a), std::forward<M2>(b));
}

template <typename M1, typename M2>
    requires (Matrix<std::remove_cvref_t<M1>> && Matrix<std::remove_cvref_t<M2>>)
auto operator-(M1&& a, M2&& b) {
    using S1 = detail::expr_store_t<M1>;
    using S2 = detail::expr_store_t<M2>;
    return expr::mat_mat_op_expr<S1, S2, functor::scalar::minus>(
        std::forward<M1>(a), std::forward<M2>(b));
}

// -- Unary negation (lazy) ----------------------------------------------

template <typename M>
    requires Matrix<std::remove_cvref_t<M>>
auto operator-(M&& m) {
    using SM = detail::expr_store_t<M>;
    return expr::mat_negate_expr<SM>(std::forward<M>(m));
}

// -- Scalar-matrix multiply (lazy) --------------------------------------
// A scalar operand is any Scalar that is not a Collection (#538): posits, LNS,
// std::complex and the other custom number types, not just is_arithmetic.
// !Collection<S> must come FIRST. Checking Scalar<dense2D<T>> needs `a * b`,
// which considers these very operators with S = dense2D<T> and re-enters the
// check ("satisfaction depends on itself"). Conjunctions short-circuit left to
// right, so a container is rejected before Scalar<S> is ever evaluated.

template <typename S, typename M>
    requires ((!Collection<S> && Scalar<S>) && Matrix<std::remove_cvref_t<M>>)
auto operator*(const S& alpha, M&& m) {
    using SM = detail::expr_store_t<M>;
    return expr::mat_scal_op_expr<S, SM, functor::scalar::times>(
        alpha, std::forward<M>(m));
}

template <typename M, typename S>
    requires (Matrix<std::remove_cvref_t<M>> && (!Collection<S> && Scalar<S>))
auto operator*(M&& m, const S& alpha) {
    using SM = detail::expr_store_t<M>;
    return expr::mat_scal_op_expr<S, SM, functor::scalar::times>(
        alpha, std::forward<M>(m));
}

template <typename M, typename S>
    requires (Matrix<std::remove_cvref_t<M>> && (!Collection<S> && Scalar<S>))
auto operator/(M&& m, const S& alpha) {
    using SM = detail::expr_store_t<M>;
    return expr::mat_rscal_op_expr<SM, S, functor::scalar::divide>(
        std::forward<M>(m), alpha);
}

// -- Matrix-vector multiply (stays eager) -------------------------------
// No expression template: immediately evaluates to dense_vector.

template <Matrix M, Vector V>
    requires (!Matrix<V>)
auto operator*(const M& A, const V& x) {
    assert(A.num_cols() == x.size());
    using result_t = std::common_type_t<typename M::value_type, typename V::value_type>;
    using SZ = typename M::size_type;
    // A(r + b, c + b) is element (r, c) counted from zero, whatever A's index
    // base: a one-based A was read from to_internal(0) (issue 1133).
    constexpr auto b = static_cast<SZ>(::mtl::detail::index_base_of<M>());
    vec::dense_vector<result_t> y(A.num_rows());
    for (SZ r = 0; r < A.num_rows(); ++r) {
        auto acc = math::zero<result_t>();
        for (SZ c = 0; c < A.num_cols(); ++c) {
            acc = detail::generic_fma<result_t>(acc, A(r + b, c + b), x(c));
        }
        y(r) = acc;
    }
    return y;
}

// -- Matrix-matrix multiply (eager) -------------------------------------
// Stays eager to avoid aliasing issues (e.g., auto C = A*B; then modify A)
// and O(n^3)-per-element lazy recomputation. For lazy matmul, use
// mat_mat_times_expr directly.
//
// It is mtl::mult into a fresh C (#824): BLAS or the native-fast GEMM for
// dense float and double, the CSR kernel for compressed2D * row-major dense
// (#550), and mult's generic kernel for everything else. It used to be its
// own unblocked triple loop, reading B down its columns through operator()
// and a compressed2D operand by binary search per element. C is a new matrix,
// so it never aliases A or B.

template <Matrix M1, Matrix M2>
auto operator*(const M1& A, const M2& B) {
    assert(A.num_cols() == B.num_rows());
    using result_t = std::common_type_t<typename M1::value_type, typename M2::value_type>;
    dense2D<result_t> C(A.num_rows(), B.num_cols());
    ::mtl::mult(A, B, C);
    return C;
}

// -- Sparse * sparse: compressed2D * compressed2D -> compressed2D -------
//
// More specialized than the generic matrix-matrix operator* above, so partial
// ordering picks it for two CSR operands -- the same mechanism by which the
// compressed2D * dense_vector overload below wins over operator*(M, V).
//
// This CHANGES the result type of an existing expression: `A * B` for two
// compressed2D used to yield dense2D. Verified before the change that no call
// site in the repository multiplied two sparse matrices, so nothing relied on
// the dense result. Keeping it dense would in any case be the surprising
// choice: the generic path materialises an n x n intermediate and reaches
// every element through compressed2D::operator()(r, c), a binary search (#402).
template <typename V1, typename P1, typename V2, typename P2>
auto operator*(const compressed2D<V1, P1>& A, const compressed2D<V2, P2>& B) {
    return mtl::spgemm(A, B);
}

// -- Sparse (CSR) matvec: compressed2D * dense_vector (stays eager) -----

template <typename V, typename P, typename VV, typename VP>
auto operator*(const compressed2D<V, P>& A,
               const vec::dense_vector<VV, VP>& x) {
    assert(A.num_cols() == x.size());
    using result_t = std::common_type_t<V, VV>;
    using size_type = typename compressed2D<V, P>::size_type;
    vec::dense_vector<result_t> y(A.num_rows(), math::zero<result_t>());
    const auto& starts  = A.ref_major();
    const auto& indices = A.ref_minor();
    const auto& data    = A.ref_data();
    // Parallelize over output rows: each y(r) is an independent sparse dot, so
    // the result is bit-identical across thread counts. Grain targets one
    // chunk's worth of nonzeros (avg nnz/row). Serial by default
    // (MTL5_NUM_THREADS=1).
    //
    // `row_grain` rather than a literal 65536 (#446): that budget is a
    // wall-clock quantity counted in operations, so it only fits a type whose
    // multiply-add is one instruction. A class-typed value type gets the smaller
    // budget and therefore enough chunks to fill the pool. Unchanged for
    // float/double -- row_grain<double>(avg) IS 65536/avg.
    const std::size_t nrows = A.num_rows();
    const std::size_t nnz   = data.size();
    const std::size_t avg   = nrows ? std::max<std::size_t>(std::size_t{1}, nnz / nrows) : std::size_t{1};
    const std::size_t grain = interface::row_grain<result_t>(avg);
    ::mtl::parallel::pool().parallel_for(nrows, grain,
        [&](std::size_t rb, std::size_t re) {
            for (std::size_t r = rb; r < re; ++r) {
                auto acc = math::zero<result_t>();
                for (size_type k = starts[r]; k < starts[r + 1]; ++k)
                    acc = detail::generic_fma<result_t>(acc, data[k], x(indices[k]));
                y(r) = acc;
            }
        });
    return y;
}

// -- Transposed sparse matvec (stays eager) -----------------------------

template <typename V, typename P, typename VV, typename VP>
auto operator*(const view::transposed_view<compressed2D<V, P>>& At,
               const vec::dense_vector<VV, VP>& x) {
    const auto& A = At.base();
    assert(A.num_rows() == x.size());
    using result_t = std::common_type_t<V, VV>;
    using size_type = typename compressed2D<V, P>::size_type;
    vec::dense_vector<result_t> y(A.num_cols(), math::zero<result_t>());
    const auto& starts  = A.ref_major();
    const auto& indices = A.ref_minor();
    const auto& data    = A.ref_data();
    for (size_type r = 0; r < A.num_rows(); ++r) {
        for (size_type k = starts[r]; k < starts[r + 1]; ++k) {
            y(indices[k]) = detail::generic_fma<result_t>(y(indices[k]), data[k], x(r));
        }
    }
    return y;
}

} // namespace mtl::mat
