#pragma once
// MTL5 -- Batched and strided gemm (#1119): C_i = alpha op(A_i) op(B_i) +
// beta C_i for i = 0 .. batch-1, in one call.
//
// Attention computes one Q K^T and one softmax(.) V per head; at d_head = 64
// a call per head is mostly launch overhead on a GPU. These compute every
// head in one call.
//
// Two forms:
//   - mult_strided_batched(alpha, A, B, beta, C, batch[, op_a, op_b]): each
//     operand holds its batch stacked along its rows, the layout of a
//     [batch, rows, cols] tensor. A is (batch * ra) x ca and A_i is its rows
//     i * ra .. (i + 1) * ra - 1; likewise B and C.
//   - mult_batched(alpha, A, B, beta, C[, op_a, op_b]): A, B and C are
//     ranges (a std::vector, a std::span, ...) of batch matrices each, of one
//     shape per range.
// op_a and op_b are gemm_op::none or gemm_op::trans, applied to each A_i and
// B_i. They are arguments rather than trans() views because a device matrix
// has no host element access, which trans() needs; they map straight onto the
// libraries' transpose flags. Each form also has an alpha = 1, beta = 0
// overload without the flags.
//
// Conventions, as BLAS has them: beta == 0 does not read C (a NaN in C does
// not propagate) and alpha == 0 (or an empty inner dimension) does not read A
// or B. Every input is read as it was before the call, even where a result
// shares its storage: such an input is copied first. Two results that share
// storage are refused (std::invalid_argument) where their storage can be seen
// (a type that exposes none is seen only as the same object), as are
// mismatched shapes and, for the strided form, a row count that batch does
// not divide. A result must be writable: a const matrix or a read-only view
// does not compile. A range of device matrices must yield them as lvalues
// (a vector or span of them does): the call keeps their handles.
//
// Where: operands all in one GPU backend's memory run there in one library
// call -- cuBLAS's and rocBLAS's strided-batched and batched gemm, and MPS's
// batched matrix multiplication on Metal (row-major operands; others stay on
// the host side of shared memory). Otherwise each product goes through mult,
// so a dense host operand takes mult's BLAS or native kernels. Vulkan is not
// dispatched yet.
#include <cstddef>
#include <iterator>
#include <ranges>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <mtl/concepts/matrix.hpp>
#include <mtl/concepts/scalar.hpp>
#include <mtl/detail/exceptions.hpp>
#include <mtl/detail/gemm_op.hpp>
#include <mtl/detail/same_object.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/memory/memory_space.hpp>
#include <mtl/operation/mult.hpp>
#include <mtl/operation/row_reduce.hpp>
#include <mtl/operation/trans.hpp>
#include <mtl/interface/device_dispatch.hpp>

namespace mtl {

namespace detail {

// Rows r0 .. r0 + rows - 1 of a host matrix, as a matrix of its own: the
// per-product operand of the strided form where the block is not one
// contiguous run of elements.
template <typename M>
class row_block {
  public:
    using value_type      = typename M::value_type;
    using size_type       = std::size_t;
    using const_reference = value_type;   // elements are returned by value or reference, as M's are
    using reference       = const_reference;
    row_block(M& X, std::size_t r0, std::size_t rows) : x_(&X), r0_(r0), rows_(rows) {}
    size_type num_rows() const { return rows_; }
    size_type num_cols() const { return static_cast<size_type>(x_->num_cols()); }
    size_type size() const { return num_rows() * num_cols(); }
    decltype(auto) operator()(std::size_t r, std::size_t c) const {
        constexpr std::size_t b = index_base_of<std::remove_const_t<M>>();
        using SR = decltype(x_->num_rows());
        using SC = decltype(x_->num_cols());
        return (*x_)(SR(r0_ + r + b), SC(c + b));
    }

  private:
    M* x_;
    std::size_t r0_, rows_;
};

template <typename M>
struct is_dense2D : std::false_type {};
template <typename V, typename P>
struct is_dense2D<mat::dense2D<V, P>> : std::true_type {};

// Whether a block of X's rows is one run of elements that a dense2D view can
// name: a zero-based, row-major dense2D whose elements the host can address.
// Only dense2D: its rows are packed with no padding, which an adapter
// with data() need not be. The address is first_element_address(X): data()
// on the host, the host address of a shared space's buffer otherwise (#1017).
template <typename M>
constexpr bool contiguous_row_blocks_v = [] {
    if constexpr (is_dense2D<M>::value && contiguous_storage<M>)
        return std::is_same_v<typename M::orientation, tag::row_major> && index_base_of<M>() == 0 &&
               host_accessible_v<typename M::memory_space>;
    else
        return false;
}();

// The block i of X's rows, rows rows tall: a dense2D view where it is
// contiguous, else a row_block.
template <typename M>
auto rows_of(const M& X, std::size_t i, std::size_t rows) {
    if constexpr (contiguous_row_blocks_v<M>)
        return mat::const_view(rows, static_cast<std::size_t>(X.num_cols()),
                               first_element_address(X) + i * rows * static_cast<std::size_t>(X.num_cols()));
    else
        return row_block<const M>(X, i * rows, rows);
}
template <typename M>
auto rows_of_mut(M& X, std::size_t i, std::size_t rows) {
    if constexpr (contiguous_row_blocks_v<M>)
        return mat::dense2D<typename M::value_type>(
            rows, static_cast<std::size_t>(X.num_cols()),
            const_cast<typename M::value_type*>(first_element_address(X)) + i * rows * static_cast<std::size_t>(X.num_cols()));
    else
        return row_block<M>(X, i * rows, rows);
}

// The shape of op(X) for an X of rows x cols.
struct gemm_shape {
    std::size_t rows, cols;
};
inline gemm_shape op_shape(std::size_t rows, std::size_t cols, gemm_op op) {
    return op == gemm_op::trans ? gemm_shape{cols, rows} : gemm_shape{rows, cols};
}

[[noreturn]] inline void batched_refuse(const char* who, const char* why) {
    throw_or_abort(std::invalid_argument(std::string(who) + ": " + why));
}

// m x k times k x n into m x n: the shapes of one product, checked.
inline void check_product(gemm_shape a, gemm_shape b, std::size_t c_rows, std::size_t c_cols, const char* who) {
    if (a.cols != b.rows || a.rows != c_rows || b.cols != c_cols)
        batched_refuse(who, "the operands' dimensions do not agree");
}

// C = alpha op(A) op(B) + beta C for one product on the host, through mult.
// The caller has checked the shapes and copied any input C overlaps.
template <typename S, typename MA, typename MB, typename MC>
void gemm_one(const S& alpha_in, const MA& A, gemm_op op_a, const MB& B, gemm_op op_b, const S& beta_in, MC&& C) {
    using CM = std::remove_cvref_t<MC>;
    using T  = typename CM::value_type;
    const T alpha = static_cast<T>(alpha_in), beta = static_cast<T>(beta_in);
    const T zero  = T(0);
    const std::size_t m = static_cast<std::size_t>(C.num_rows()), n = static_cast<std::size_t>(C.num_cols());
    const std::size_t k = op_shape(static_cast<std::size_t>(A.num_rows()), static_cast<std::size_t>(A.num_cols()), op_a).cols;
    if (m == 0 || n == 0) return;
    mat::dense2D<T> P(m, n);
    const bool form = !(alpha == zero) && k != 0;
    if (form) {
        if (op_a == gemm_op::trans && op_b == gemm_op::trans) mult(trans(A), trans(B), P);
        else if (op_a == gemm_op::trans)                      mult(trans(A), B, P);
        else if (op_b == gemm_op::trans)                      mult(A, trans(B), P);
        else                                                  mult(A, B, P);
    }
    constexpr std::size_t bc = index_base_of<CM>();
    using SR = decltype(C.num_rows());
    using SC = decltype(C.num_cols());
    for (std::size_t r = 0; r < m; ++r)
        for (std::size_t c = 0; c < n; ++c) {
            T v = form ? alpha * P(r, c) : zero;
            if (!(beta == zero)) v = v + beta * static_cast<T>(C(SR(r + bc), SC(c + bc)));
            C(SR(r + bc), SC(c + bc)) = v;
        }
}

// Whether the result may share storage with x: yes when it does, and when
// either's storage cannot be seen.
template <typename MC, typename M>
bool may_overlap(const MC& C, const M& X) {
    if constexpr (!contiguous_storage<MC> || !contiguous_storage<M>) return true;
    else return storage_overlaps(C, X);
}

template <typename M>
mat::dense2D<typename M::value_type> host_copy(const M& X) {
    constexpr std::size_t b = index_base_of<M>();
    using SR = decltype(X.num_rows());
    using SC = decltype(X.num_cols());
    mat::dense2D<typename M::value_type> Y(static_cast<std::size_t>(X.num_rows()), static_cast<std::size_t>(X.num_cols()));
    for (std::size_t r = 0; r < static_cast<std::size_t>(X.num_rows()); ++r)
        for (std::size_t c = 0; c < static_cast<std::size_t>(X.num_cols()); ++c) Y(r, c) = X(SR(r + b), SC(c + b));
    return Y;
}

template <typename S, typename MA, typename MB, typename MC>
void strided_host(const S& alpha, const MA& A, const MB& B, const S& beta, MC& C, std::size_t batch, gemm_op op_a,
                  gemm_op op_b) {
    // An input C may share storage with is copied first, once: every product
    // reads its inputs as they were before the call. The products then run on
    // the copies with no second check, since a C whose storage cannot be seen
    // answers "may overlap" every time.
    const std::size_t ra = static_cast<std::size_t>(A.num_rows()) / batch;
    const std::size_t rb = static_cast<std::size_t>(B.num_rows()) / batch;
    const std::size_t rc = static_cast<std::size_t>(C.num_rows()) / batch;
    auto run = [&](const auto& a, const auto& b) {
        for (std::size_t i = 0; i < batch; ++i)
            gemm_one(alpha, rows_of(a, i, ra), op_a, rows_of(b, i, rb), op_b, beta, rows_of_mut(C, i, rc));
    };
    auto with_b = [&](const auto& a) {
        if (may_overlap(C, B)) run(a, host_copy(B));
        else run(a, B);
    };
    // alpha == 0 or an empty inner dimension reads neither input, so neither
    // is copied.
    using T = typename MC::value_type;
    const std::size_t k = op_a == gemm_op::trans ? ra : static_cast<std::size_t>(A.num_cols());
    if (static_cast<T>(alpha) == T(0) || k == 0) run(A, B);
    else if (may_overlap(C, A)) with_b(host_copy(A));
    else with_b(A);
}

template <typename M>
using range_matrix_t = std::remove_cvref_t<std::ranges::range_value_t<M>>;

// C is taken as it is, not as const: a view whose callable is not const
// (a transform_view, say) cannot be iterated as const.
template <typename RA, typename RB, typename RC>
std::size_t check_batched(const RA& A, const RB& B, RC& C, gemm_op op_a, gemm_op op_b, const char* who) {
    const auto batch = static_cast<std::size_t>(std::ranges::size(C));
    if (static_cast<std::size_t>(std::ranges::size(A)) != batch || static_cast<std::size_t>(std::ranges::size(B)) != batch)
        batched_refuse(who, "A, B and C hold different numbers of matrices");
    if (batch == 0) return 0;
    const auto& a0 = *std::ranges::begin(A);
    const auto& b0 = *std::ranges::begin(B);
    const auto& c0 = *std::ranges::begin(C);
    const auto same = [](const auto& x, const auto& y) {
        return static_cast<std::size_t>(x.num_rows()) == static_cast<std::size_t>(y.num_rows()) &&
               static_cast<std::size_t>(x.num_cols()) == static_cast<std::size_t>(y.num_cols());
    };
    for (const auto& x : A) if (!same(x, a0)) batched_refuse(who, "the matrices of A differ in shape");
    for (const auto& x : B) if (!same(x, b0)) batched_refuse(who, "the matrices of B differ in shape");
    for (const auto& x : C) if (!same(x, c0)) batched_refuse(who, "the matrices of C differ in shape");
    check_product(op_shape(static_cast<std::size_t>(a0.num_rows()), static_cast<std::size_t>(a0.num_cols()), op_a),
                  op_shape(static_cast<std::size_t>(b0.num_rows()), static_cast<std::size_t>(b0.num_cols()), op_b),
                  static_cast<std::size_t>(c0.num_rows()), static_cast<std::size_t>(c0.num_cols()), who);
    // Two results over one storage would be written twice: refused, where
    // the storage can be seen (storage_overlaps, as mult checks its result,
    // #840). A result type that exposes no storage is seen only as the same
    // object: refusing every such pair would refuse distinct results too.
    // Checked pairwise, so a batch of b costs b^2 / 2 address comparisons.
    if (static_cast<std::size_t>(c0.num_rows()) != 0 && static_cast<std::size_t>(c0.num_cols()) != 0)
        for (auto i = std::ranges::begin(C); i != std::ranges::end(C); ++i)
            for (auto j = std::next(i); j != std::ranges::end(C); ++j)
                if (storage_overlaps(*i, *j)) batched_refuse(who, "two of the results share storage");
    return batch;
}

template <typename S, typename RA, typename RB, typename RC>
void batched_host(const S& alpha, const RA& A, const RB& B, const S& beta, RC& C, gemm_op op_a, gemm_op op_b) {
    // An input any result may share storage with is copied first, unless
    // alpha == 0 or an empty inner dimension reads no input.
    using T = typename range_matrix_t<RC>::value_type;
    const auto& a0 = *std::ranges::begin(A);
    const std::size_t k = static_cast<std::size_t>(op_a == gemm_op::trans ? a0.num_rows() : a0.num_cols());
    const bool reads = !(static_cast<T>(alpha) == T(0)) && k != 0;
    bool overlap = false;
    for (const auto& c : C) {
        if (!reads) break;
        for (const auto& a : A) overlap = overlap || may_overlap(c, a);
        for (const auto& b : B) overlap = overlap || may_overlap(c, b);
        if (overlap) break;
    }
    if (overlap) {
        std::vector<mat::dense2D<typename range_matrix_t<RA>::value_type>> a;
        std::vector<mat::dense2D<typename range_matrix_t<RB>::value_type>> b;
        for (const auto& x : A) a.push_back(host_copy(x));
        for (const auto& x : B) b.push_back(host_copy(x));
        auto ia = a.begin();
        auto ib = b.begin();
        for (auto&& c : C) gemm_one(alpha, *ia++, op_a, *ib++, op_b, beta, c);
        return;
    }
    auto ia = std::ranges::begin(A);
    auto ib = std::ranges::begin(B);
    for (auto&& c : C) gemm_one(alpha, *ia++, op_a, *ib++, op_b, beta, c);
}

template <typename M>
concept HostFieldMatrix = FieldMatrix<M>;

/// A result the call may write: not const, and not a read-only view.
template <typename M>
concept WritableResult = !std::is_const_v<M> && !requires { requires M::read_only; };

// Whether every range yields its matrices as lvalues: a device call keeps
// only their handles, which must outlive it, so a range that returns device
// matrices by value is refused (#1119).
template <typename RA, typename RB, typename RC>
inline constexpr bool lvalue_elements_v = std::is_lvalue_reference_v<std::ranges::range_reference_t<const RA>> &&
                                          std::is_lvalue_reference_v<std::ranges::range_reference_t<const RB>> &&
                                          std::is_lvalue_reference_v<std::ranges::range_reference_t<RC>>;

// Whether a range of results yields matrices the call may write: not const,
// tested on the range's reference before the element type is stripped of
// it, and not read-only views.
template <typename RC>
inline constexpr bool writable_elements_v =
    WritableResult<std::remove_reference_t<std::ranges::range_reference_t<RC>>>;

} // namespace detail

#ifdef MTL5_HAS_DEVICE_BACKEND
#define MTL5_STRIDED_DEVICE(MA, MB, MC) || interface::device::gemm_strided_batched_dispatches_v<MA, MB, MC>
#define MTL5_BATCHED_DEVICE(RA, RB, RC)                                                                                \
    || (detail::lvalue_elements_v<RA, RB, RC> &&                                                                     \
        interface::device::gemm_batched_dispatches_v<detail::range_matrix_t<RA>, detail::range_matrix_t<RB>,         \
                                                     detail::range_matrix_t<RC>>)
#else
#define MTL5_STRIDED_DEVICE(MA, MB, MC)
#define MTL5_BATCHED_DEVICE(RA, RB, RC)
#endif

/// C_i = alpha op(A_i) op(B_i) + beta C_i for i = 0 .. batch-1, with each
/// operand's batch stacked along its rows.
/// alpha and beta are taken by value, so an element of C passed as either is
/// read once, before any product is written.
template <Scalar S, typename MA, typename MB, typename MC>
    requires (detail::WritableResult<MC> &&
              ((detail::HostFieldMatrix<MA> && detail::HostFieldMatrix<MB> && detail::HostFieldMatrix<MC>)
               MTL5_STRIDED_DEVICE(MA, MB, MC)))
void mult_strided_batched(S alpha, const MA& A, const MB& B, S beta, MC& C, std::size_t batch,
                          gemm_op op_a = gemm_op::none, gemm_op op_b = gemm_op::none) {
    const char* who = "mtl::mult_strided_batched";
    const auto ar = static_cast<std::size_t>(A.num_rows()), br = static_cast<std::size_t>(B.num_rows());
    const auto cr = static_cast<std::size_t>(C.num_rows());
    if (batch == 0) {
        if (ar != 0 || br != 0 || cr != 0) detail::batched_refuse(who, "a batch of 0 with matrices that have rows");
        return;
    }
    if (ar % batch != 0 || br % batch != 0 || cr % batch != 0)
        detail::batched_refuse(who, "batch does not divide an operand's row count");
    detail::check_product(detail::op_shape(ar / batch, static_cast<std::size_t>(A.num_cols()), op_a),
                          detail::op_shape(br / batch, static_cast<std::size_t>(B.num_cols()), op_b), cr / batch,
                          static_cast<std::size_t>(C.num_cols()), who);
    if (cr == 0 || C.num_cols() == 0) return;
#ifdef MTL5_HAS_DEVICE_BACKEND
    if constexpr (interface::device::gemm_strided_batched_dispatches_v<MA, MB, MC>) {
        interface::device::gemm_strided_batched(static_cast<typename MC::value_type>(alpha), A, B,
                                                static_cast<typename MC::value_type>(beta), C, batch, op_a, op_b);
        return;
    } else
#endif
    {
        detail::strided_host(alpha, A, B, beta, C, batch, op_a, op_b);
    }
}

/// C_i = A_i B_i for i = 0 .. batch-1, stacked along the rows.
template <typename MA, typename MB, typename MC>
    requires (detail::WritableResult<MC> &&
              ((detail::HostFieldMatrix<MA> && detail::HostFieldMatrix<MB> && detail::HostFieldMatrix<MC>)
               MTL5_STRIDED_DEVICE(MA, MB, MC)))
void mult_strided_batched(const MA& A, const MB& B, MC& C, std::size_t batch) {
    using T = typename MC::value_type;
    mult_strided_batched(T(1), A, B, T(0), C, batch);
}

/// C_i = alpha op(A_i) op(B_i) + beta C_i for every matrix of the ranges A,
/// B and C.
template <Scalar S, std::ranges::forward_range RA, std::ranges::forward_range RB, std::ranges::forward_range RC>
    requires (std::ranges::sized_range<const RA> && std::ranges::sized_range<const RB> &&
              std::ranges::forward_range<const RA> && std::ranges::forward_range<const RB> && std::ranges::sized_range<RC> && detail::writable_elements_v<RC> &&
              ((detail::HostFieldMatrix<detail::range_matrix_t<RA>> && detail::HostFieldMatrix<detail::range_matrix_t<RB>> &&
                detail::HostFieldMatrix<detail::range_matrix_t<RC>>)
               MTL5_BATCHED_DEVICE(RA, RB, RC)))
void mult_batched(S alpha, const RA& A, const RB& B, S beta, RC&& C, gemm_op op_a = gemm_op::none,
                  gemm_op op_b = gemm_op::none) {
    const std::size_t batch = detail::check_batched(A, B, C, op_a, op_b, "mtl::mult_batched");
    if (batch == 0) return;
    const auto& c0 = *std::ranges::begin(C);
    if (c0.num_rows() == 0 || c0.num_cols() == 0) return;
#ifdef MTL5_HAS_DEVICE_BACKEND
    using MA = detail::range_matrix_t<RA>;
    using MB = detail::range_matrix_t<RB>;
    using MC = detail::range_matrix_t<RC>;
    if constexpr (detail::lvalue_elements_v<RA, RB, RC> && interface::device::gemm_batched_dispatches_v<MA, MB, MC>) {
        using T = typename MC::value_type;
        interface::device::gemm_batched(static_cast<T>(alpha), A, B, static_cast<T>(beta), C, op_a, op_b);
        return;
    } else
#endif
    {
        detail::batched_host(alpha, A, B, beta, C, op_a, op_b);
    }
}

/// C_i = A_i B_i for every matrix of the ranges A, B and C.
template <std::ranges::forward_range RA, std::ranges::forward_range RB, std::ranges::forward_range RC>
    requires (std::ranges::sized_range<const RA> && std::ranges::sized_range<const RB> &&
              std::ranges::forward_range<const RA> && std::ranges::forward_range<const RB> && std::ranges::sized_range<RC> && detail::writable_elements_v<RC> &&
              ((detail::HostFieldMatrix<detail::range_matrix_t<RA>> && detail::HostFieldMatrix<detail::range_matrix_t<RB>> &&
                detail::HostFieldMatrix<detail::range_matrix_t<RC>>)
               MTL5_BATCHED_DEVICE(RA, RB, RC)))
void mult_batched(const RA& A, const RB& B, RC&& C) {
    using T = typename detail::range_matrix_t<RC>::value_type;
    mult_batched(T(1), A, B, T(0), std::forward<RC>(C));
}

#undef MTL5_STRIDED_DEVICE
#undef MTL5_BATCHED_DEVICE

} // namespace mtl
