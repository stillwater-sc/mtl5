#pragma once
// MTL5 -- the Metal backend: Apple GPUs through Metal and MPS (#1021)
//
// Enabled by -DMTL5_WITH_METAL=ON on Apple platforms, which builds the
// MTL5::metal library (src/mtl5_metal.mm, the only Objective-C++ in MTL5) and
// defines MTL5_HAS_METAL for code that links it. Without it this header
// declares nothing.
//
// runtime::metal names its memory by a buffer and a byte offset, not a
// pointer (the handle_type contract of #1017):
//   - memory_space::device<runtime::metal>: a private-storage MTLBuffer, which
//     only the GPU touches;
//   - memory_space::shared<runtime::metal>: a shared-storage MTLBuffer. Apple
//     silicon has one physical memory, so the host addresses it through the
//     buffer's contents pointer.
// Pinned memory is not offered: shared storage is already host memory the GPU
// reads in place.
//
// Operations (phase 1, synchronous):
//   - mult(A, B, C) for dense2D<float> operands all in Metal memory, any mix
//     of orientations, through MPSMatrixMultiplication;
//   - mult(A, x, y) for a dense2D<float> and dense_vector<float>s all in Metal
//     memory, through MPSMatrixVectorMultiplication;
//   - lu_factor and lu_solve, through MPSMatrixDecompositionLU and
//     MPSMatrixSolveLU, and cholesky_factor and cholesky_solve, through
//     MPSMatrixDecompositionCholesky and MPSMatrixSolveCholesky, for a
//     dense2D<float> (and dense_vector<float>s) in Metal memory (part 2).
//     cholesky_factor factors blocks on the GPU, and with LAPACK linked runs
//     on the host below cholesky_gpu_min_order (#1036).
//   - row_max, row_sum and row_sum_squares(A, r) for a dense2D<float> and a
//     dense_vector<float> in Metal memory, through MTL5's own MSL kernel,
//     compiled at first use (#1123).
//   - row_softmax(X, Y) for dense2D<float>s in Metal memory, through MTL5's
//     own MSL kernel (#1120).
//   - row_layer_norm and row_rms_norm for dense2D<float>s and
//     dense_vector<float>s in Metal memory, through MTL5's own MSL kernel
//     (#1121).
//   - epilogue, bias_add, gelu, silu and residual_add for dense2D<float>s and
//     a dense_vector<float> bias in Metal memory, through MTL5's own MSL
//     kernel (#1122).
//
// A factorization runs out of place, from a device copy of A into A. When MPS
// reports a failure, or the factor has a pivot the host routine would reject
// (zero or NaN for LU, not positive for Cholesky), the host routine factors
// that copy instead, so the return code and the contents of A are the host's.
// The pivots are the host's convention, which is also LAPACK's and MPS's: row
// i was interchanged with row pivot[i].
//
// Apple GPUs have no FP64, so supports<double> is false and double operands
// never reach MPS. A double container in shared Metal memory takes the host
// path, as host-accessible memory does; one in device memory cannot be
// touched by the host, so an operation on it does not compile. Copy it to the
// host (to_host) or convert it to float first.
#if defined(MTL5_HAS_METAL)

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <iterator>
#include <limits>
#include <ranges>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <mtl/detail/device_block_schemes.hpp>
#include <mtl/detail/dispatch_trace.hpp>
#include <mtl/detail/pivot_test.hpp>
#include <mtl/detail/row_reduction.hpp>
#include <mtl/detail/activation.hpp>
#include <mtl/detail/gemm_op.hpp>
#include <mtl/detail/same_object.hpp>
#include <mtl/interface/device_fallback.hpp>
#include <mtl/mat/block_matrix.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/memory/copy.hpp>
#include <mtl/memory/memory_space.hpp>
#include <mtl/memory/runtime.hpp>
#include <mtl/tag/orientation.hpp>
#include <mtl/vec/dense_vector.hpp>

#include <mtl/interface/metal_runtime.hpp>


namespace mtl::interface::metal {

namespace detail {

/// Metal memory the GPU can read: device or shared storage. pinned<metal> is
/// host memory named by a pointer, so an operand there stays on the host path.
template <typename S>
inline constexpr bool metal_space_v =
    std::is_same_v<::mtl::detail::runtime_of_space_t<S>, runtime::metal> && static_cast<bool>(S::device_accessible);

template <typename M>
struct is_metal_dense2D_float : std::false_type {};
template <typename P>
struct is_metal_dense2D_float<mat::dense2D<float, P>>
    : std::bool_constant<metal_space_v<::mtl::detail::memory_space_of_t<P>>> {};

template <typename V>
struct is_metal_dense_vector_float : std::false_type {};
template <typename P>
struct is_metal_dense_vector_float<vec::dense_vector<float, P>>
    : std::bool_constant<metal_space_v<::mtl::detail::memory_space_of_t<P>>> {};

/// A matrix as MPS sees it: row-major storage of stored_rows x stored_cols.
/// A column-major r x c matrix is stored as its c x r transpose.
struct mps_operand {
    const void* object;
    std::size_t offset;
    std::size_t stored_rows, stored_cols;
    bool        col_major;
};

template <typename M>
mps_operand operand(const M& A) {
    const auto h = A.data();
    const auto r = static_cast<std::size_t>(A.num_rows());
    const auto c = static_cast<std::size_t>(A.num_cols());
    constexpr bool cm = std::is_same_v<typename M::orientation, tag::col_major>;
    return {h.object, h.offset, cm ? c : r, cm ? r : c, cm};
}

template <typename M1, typename M2>
bool shares_storage(const M1& a, const M2& b) {
    // Each range in its own elements: binary16 caches are 2 bytes (#1137).
    const std::size_t a_bytes = static_cast<std::size_t>(a.size()) * sizeof(typename M1::value_type);
    const std::size_t b_bytes = static_cast<std::size_t>(b.size()) * sizeof(typename M2::value_type);
    const auto ha = a.data();
    const auto hb = b.data();
    return ha.object != nullptr && ha.object == hb.object
        && ha.offset < hb.offset + b_bytes && hb.offset < ha.offset + a_bytes;
}


/// The type of a temporary for result M: M's element type, orientation, index
/// base and size type, in metal's own device memory, which allocates. M's own
/// space may describe a caller's storage only (#1121), as in vulkan.hpp.
template <typename M>
struct temporary_of;
template <typename V, typename P>
struct temporary_of<mat::dense2D<V, P>> {
    using type = mat::dense2D<V, mat::parameters<typename P::orientation, typename P::index_type,
                                                 mat::non_fixed::dimensions, tag::on_heap, typename P::size_type,
                                                 memory_space::device<runtime::metal>>>;
};
template <typename M>
using temporary_of_t = typename temporary_of<M>::type;

} // namespace detail

/// Whether mult<Accumulator>(A, B, C) runs on Metal: dense2D<float> operands
/// all in Metal memory, under the default accumulator.
template <typename Accumulator, typename MA, typename MB, typename MC>
inline constexpr bool gemm_dispatches_v =
    std::is_void_v<Accumulator> && detail::is_metal_dense2D_float<MA>::value
    && detail::is_metal_dense2D_float<MB>::value && detail::is_metal_dense2D_float<MC>::value;

/// Whether mult<Accumulator>(A, x, y) runs on Metal.
template <typename Accumulator, typename M, typename VIn, typename VOut>
inline constexpr bool gemv_dispatches_v =
    std::is_void_v<Accumulator> && detail::is_metal_dense2D_float<M>::value
    && detail::is_metal_dense_vector_float<VIn>::value && detail::is_metal_dense_vector_float<VOut>::value;

/// C = A * B on the GPU. A C that shares storage with A or B is computed
/// through a temporary, as the host kernels do (MPS reads and writes in no
/// order it promises).
template <typename MA, typename MB, typename MC>
void gemm(const MA& A, const MB& B, MC& C) {
    // Checked in every build: the library takes its sizes and leading
    // dimensions from these, and a mismatch would reach past an allocation.
    if (B.num_rows() != A.num_cols() || A.num_rows() != C.num_rows() || B.num_cols() != C.num_cols())
        throw std::invalid_argument("mult: the operands' dimensions do not agree");
    if (detail::shares_storage(C, A) || detail::shares_storage(C, B)) {
        detail::temporary_of_t<MC> t(C.num_rows(), C.num_cols());
        gemm(A, B, t);
        ::mtl::copy(t, C);
        return;
    }
    const auto m = static_cast<std::size_t>(C.num_rows());
    const auto n = static_cast<std::size_t>(C.num_cols());
    const auto k = static_cast<std::size_t>(A.num_cols());
    if (m == 0 || n == 0) return;
    const auto hc = C.data();
    if (k == 0) {   // an empty inner dimension: C = 0
        runtime::metal::check(mtl5_metal_fill_zero(hc.object, hc.offset, m * n * sizeof(float)));
        return;
    }
    const auto a = detail::operand(A);
    const auto b = detail::operand(B);
    constexpr bool c_col_major = std::is_same_v<typename MC::orientation, tag::col_major>;
    int rc = 0;
    if constexpr (!c_col_major) {
        // C (m x n, row-major) = op(A) * op(B): a column-major operand is its
        // stored transpose, so it is used transposed.
        rc = mtl5_metal_sgemm(a.col_major, b.col_major, m, n, k,
                              a.object, a.offset, a.stored_rows, a.stored_cols,
                              b.object, b.offset, b.stored_rows, b.stored_cols,
                              hc.object, hc.offset);
    } else {
        // A column-major C is stored as C^T (n x m, row-major) = B^T * A^T: a
        // row-major operand is now the one used transposed.
        rc = mtl5_metal_sgemm(!b.col_major, !a.col_major, n, m, k,
                              b.object, b.offset, b.stored_rows, b.stored_cols,
                              a.object, a.offset, a.stored_rows, a.stored_cols,
                              hc.object, hc.offset);
    }
    runtime::metal::check(rc);
}

/// y = A * x on the GPU. A y that shares storage with A or x goes through a
/// temporary.
template <typename M, typename VIn, typename VOut>
void gemv(const M& A, const VIn& x, VOut& y) {
    if (x.size() != A.num_cols() || y.size() != A.num_rows())
        throw std::invalid_argument("mult: the operands' dimensions do not agree");
    if (detail::shares_storage(y, A) || detail::shares_storage(y, x)) {
        VOut t(y.size());
        gemv(A, x, t);
        ::mtl::copy(t, y);
        return;
    }
    const auto m = static_cast<std::size_t>(A.num_rows());
    const auto n = static_cast<std::size_t>(A.num_cols());
    if (m == 0) return;
    const auto hy = y.data();
    if (n == 0) {   // an empty inner dimension: y = 0
        runtime::metal::check(mtl5_metal_fill_zero(hy.object, hy.offset, m * sizeof(float)));
        return;
    }
    const auto a = detail::operand(A);
    const auto hx = x.data();
    runtime::metal::check(mtl5_metal_sgemv(a.col_major, m, n, a.object, a.offset, a.stored_rows, a.stored_cols,
                                           hx.object, hx.offset, hy.object, hy.offset));
}

/// Whether row_max, row_sum and row_sum_squares<Accumulator>(A, r) run on
/// Metal (#1123): a dense2D<float> and a dense_vector<float> in Metal memory,
/// under the default accumulator.
template <typename Accumulator, typename M, typename V>
inline constexpr bool row_reduce_dispatches_v = std::is_void_v<Accumulator> && detail::is_metal_dense2D_float<M>::value
                                                && detail::is_metal_dense_vector_float<V>::value;

/// r[i] = the reduction of row i of A, on the GPU, through MTL5's MSL kernel
/// srowreduce (src/mtl5_metal.mm). The caller (mtl::row_max and the row sums)
/// has checked r's size, and that a maximum's rows have columns. An r that
/// shares storage with A goes through a temporary.
template <typename M, typename V>
void row_reduce(const M& A, V& r, row_reduction kind) {
    if (detail::shares_storage(r, A)) {
        V t(r.size());
        row_reduce(A, t, kind);
        ::mtl::copy(t, r);
        return;
    }
    const auto m = static_cast<std::size_t>(A.num_rows());
    const auto n = static_cast<std::size_t>(A.num_cols());
    if (m == 0) return;
    const auto a  = detail::operand(A);
    const auto hr = r.data();
    runtime::metal::check(mtl5_metal_srow_reduce(static_cast<int>(kind), m, n, a.col_major, a.object, a.offset,
                                                 a.stored_rows, a.stored_cols, hr.object, hr.offset));
}

namespace detail {
template <typename W>
struct is_metal_block_matrix : std::false_type {};
template <typename S, typename Space>
struct is_metal_block_matrix<mat::block_matrix<S, Space>>
    : std::bool_constant<metal_space_v<Space> && ::mtl::detail::device_block_scheme_v<S> >= 0> {};
} // namespace detail

/// Whether mult(W, x, y) for a block_matrix W runs on Metal (#1124): W in
/// Metal memory in a scheme the kernel sblockgemv decodes, x and y
/// dense_vector<float> in Metal memory, y writable.
template <typename W, typename VX, typename VY>
inline constexpr bool block_gemv_dispatches_v = [] {
    if constexpr (detail::is_metal_block_matrix<W>::value && detail::is_metal_dense_vector_float<VX>::value &&
                  detail::is_metal_dense_vector_float<VY>::value)
        return !VY::read_only;
    else
        return false;
}();

/// y = W x on the GPU, through MTL5's MSL kernel sblockgemv
/// (src/mtl5_metal.mm), which decodes each weight inside the product. The
/// caller (mtl::mult) has checked the sizes. A y over x's storage goes
/// through a temporary.
template <typename W, typename VX, typename VY>
void block_gemv(const W& A, const VX& x, VY& y) {
    if (detail::shares_storage(y, x)) {
        detail::temporary_of_t<VY> t(y.size());
        block_gemv(A, x, t);
        ::mtl::copy(t, y);
        return;
    }
    const auto hw = A.bytes().data();
    const auto hx = x.data();
    const auto hy = y.data();
    runtime::metal::check(mtl5_metal_sblock_gemv(::mtl::detail::device_block_scheme_v<typename W::scheme_type>,
                                                 A.num_rows(), A.num_cols(), A.blocks_per_row() * W::block_bytes,
                                                 hw.object, hw.offset, hx.object, hx.offset, hy.object, hy.offset));
}

/// Whether mult(W, X, Y) for a block_matrix W runs on Metal (#1124): W in
/// Metal memory in a scheme the kernel sblockgemm decodes, X and Y
/// dense2D<float> in Metal memory of either orientation, Y writable.
template <typename W, typename MX, typename MY>
inline constexpr bool block_gemm_dispatches_v = [] {
    if constexpr (detail::is_metal_block_matrix<W>::value && detail::is_metal_dense2D_float<MX>::value &&
                  detail::is_metal_dense2D_float<MY>::value)
        return !MY::read_only;
    else
        return false;
}();

/// Y = W X on the GPU, through MTL5's MSL kernel sblockgemm
/// (src/mtl5_metal.mm), which decodes tiles of W in threadgroup memory. The
/// caller (mtl::mult) has checked the sizes. A Y over X's storage goes
/// through a temporary.
template <typename W, typename MX, typename MY>
void block_gemm(const W& A, const MX& X, MY& Y) {
    if (detail::shares_storage(Y, X)) {
        detail::temporary_of_t<MY> t(Y.num_rows(), Y.num_cols());
        block_gemm(A, X, t);
        ::mtl::copy(t, Y);
        return;
    }
    const auto hw = A.bytes().data();
    const auto x  = detail::operand(X);
    const auto hy = Y.data();   // a result is contiguous
    constexpr bool y_col_major = std::is_same_v<typename MY::orientation, tag::col_major>;
    runtime::metal::check(mtl5_metal_sblock_gemm(::mtl::detail::device_block_scheme_v<typename W::scheme_type>,
                                                 A.num_rows(), static_cast<std::size_t>(X.num_cols()), A.num_cols(),
                                                 A.blocks_per_row() * W::block_bytes, hw.object, hw.offset,
                                                 x.col_major, x.object, x.offset, y_col_major ? 1 : 0, hy.object,
                                                 hy.offset));
}

/// Whether gather_rows(W, tokens, Y) runs on Metal (#1137): W a block_matrix
/// in Metal memory in a scheme the kernels decode, Y a writable
/// dense2D<float> there, of either orientation.
template <typename W, typename MY>
inline constexpr bool block_gather_dispatches_v = [] {
    if constexpr (detail::is_metal_block_matrix<W>::value && detail::is_metal_dense2D_float<MY>::value)
        return !MY::read_only;
    else
        return false;
}();

/// Y(i, :) = row tokens[i] of W, decoded, on the GPU (#1137): an embedding
/// lookup, through MTL5's MSL kernel sblockgather (src/mtl5_metal.mm), which
/// decodes each weight as sblockgemm does. The caller (mtl::gather_rows) has
/// checked the sizes and that every token is a row of W.
template <typename W, typename MY>
void block_gather(const W& A, std::span<const std::uint32_t> tokens, MY& Y) {
    const auto hw = A.bytes().data();
    const auto hy = Y.data();   // a result is contiguous, as gemm's C is
    constexpr bool y_col_major = std::is_same_v<typename MY::orientation, tag::col_major>;
    runtime::metal::check(mtl5_metal_sblock_gather(::mtl::detail::device_block_scheme_v<typename W::scheme_type>,
                                                   A.num_rows(), A.num_cols(), A.blocks_per_row() * W::block_bytes,
                                                   hw.object, hw.offset, tokens.data(), tokens.size(), y_col_major ? 1 : 0,
                                                   hy.object, hy.offset));
}

/// Whether row_softmax(X, Y) runs on Metal (#1120): two dense2D<float> in
/// Metal memory.
template <typename MX, typename MY>
inline constexpr bool row_softmax_dispatches_v =
    detail::is_metal_dense2D_float<MX>::value && detail::is_metal_dense2D_float<MY>::value;

/// Y = the softmax of each row of X, on the GPU, through MTL5's MSL kernel
/// srowsoftmax (src/mtl5_metal.mm); under a causal mask (masked), over row
/// i's columns j <= i + offset. The caller (mtl::row_softmax) has checked
/// the shapes. Y may be X; any other Y that shares storage with X goes
/// through a temporary.
template <typename MX, typename MY>
void row_softmax(const MX& X, MY& Y, bool masked, std::size_t offset) {
    if (!::mtl::detail::same_object(X, Y) && detail::shares_storage(Y, X)) {
        detail::temporary_of_t<MY> t(Y.num_rows(), Y.num_cols());
        row_softmax(X, t, masked, offset);
        ::mtl::copy(t, Y);
        return;
    }
    const auto m = static_cast<std::size_t>(X.num_rows());
    const auto n = static_cast<std::size_t>(X.num_cols());
    if (m == 0 || n == 0) return;
    const auto x  = detail::operand(X);
    const auto hy = Y.data();   // a result is contiguous, as gemm's C is
    constexpr bool y_col_major = std::is_same_v<typename MY::orientation, tag::col_major>;
    runtime::metal::check(mtl5_metal_srow_softmax(m, n, masked ? 1 : 0, offset, x.col_major, x.object, x.offset,
                                                  x.stored_cols, y_col_major ? 1 : 0, hy.object, hy.offset,
                                                  y_col_major ? m : n));
}

/// Whether row_layer_norm(X, gamma, beta, Y) and, with VB = VG,
/// row_rms_norm(X, gamma, Y) run on Metal (#1121): dense2D<float> X and Y,
/// and dense_vector<float> gamma and beta, in Metal memory.
template <typename MX, typename VG, typename VB, typename MY>
inline constexpr bool row_norm_dispatches_v =
    detail::is_metal_dense2D_float<MX>::value && detail::is_metal_dense2D_float<MY>::value
    && detail::is_metal_dense_vector_float<VG>::value && detail::is_metal_dense_vector_float<VB>::value;

/// Y = the layer norm (beta not null) or the RMS norm (beta null) of each
/// row of X, on the GPU, through MTL5's MSL kernel srownorm
/// (src/mtl5_metal.mm). The caller (mtl::row_layer_norm and
/// mtl::row_rms_norm) has checked the sizes. Y may be X; any other Y that
/// shares storage with X, gamma or beta goes through a temporary.
template <typename MX, typename VG, typename VB, typename MY>
void row_norm(const MX& X, const VG& gamma, const VB* beta, MY& Y, float eps) {
    if ((!::mtl::detail::same_object(X, Y) && detail::shares_storage(Y, X)) || detail::shares_storage(Y, gamma) ||
        (beta != nullptr && detail::shares_storage(Y, *beta))) {
        detail::temporary_of_t<MY> t(Y.num_rows(), Y.num_cols());
        row_norm(X, gamma, beta, t, eps);
        ::mtl::copy(t, Y);
        return;
    }
    const auto m = static_cast<std::size_t>(X.num_rows());
    const auto n = static_cast<std::size_t>(X.num_cols());
    if (m == 0 || n == 0) return;
    const auto x  = detail::operand(X);
    const auto hg = gamma.data();
    const auto hb = beta != nullptr ? beta->data() : hg;
    const auto hy = Y.data();   // a result is contiguous, as gemm's C is
    constexpr bool y_col_major = std::is_same_v<typename MY::orientation, tag::col_major>;
    runtime::metal::check(mtl5_metal_srow_norm(beta != nullptr ? 1 : 0, m, n, eps, x.col_major, x.object, x.offset,
                                               x.stored_cols, hg.object, hg.offset, hb.object, hb.offset,
                                               y_col_major ? 1 : 0, hy.object, hy.offset, y_col_major ? m : n));
}

namespace detail {
template <typename V>
constexpr bool epilogue_bias_v() {
    if constexpr (std::is_void_v<V>) return true;
    else return is_metal_dense_vector_float<V>::value;
}
template <typename R>
constexpr bool epilogue_residual_v() {
    if constexpr (std::is_void_v<R>) return true;
    else return is_metal_dense2D_float<R>::value;
}
template <typename V, typename P>
struct temporary_of<vec::dense_vector<V, P>> {
    using type = vec::dense_vector<V, vec::parameters<typename P::orientation, vec::non_fixed::dimension,
                                                      tag::on_heap, typename P::size_type,
                                                      memory_space::device<runtime::metal>>>;
};
} // namespace detail

/// Whether epilogue(C, b, act, R) and its parts run on Metal (#1122): a
/// dense2D<float> C, and b (when VB is not void) a dense_vector<float> and R
/// (when MR is not void) a dense2D<float>, in Metal memory.
template <typename MC, typename VB, typename MR>
inline constexpr bool epilogue_dispatches_v =
    detail::is_metal_dense2D_float<MC>::value && detail::epilogue_bias_v<VB>() && detail::epilogue_residual_v<MR>();

/// C = act(C + b) + R on the GPU, through MTL5's MSL kernel sepilogue
/// (src/mtl5_metal.mm); b and R may be null. The caller (mtl::epilogue and
/// its parts) has checked the sizes. A b or an R over C's storage, C itself
/// included, is copied first: the kernel assumes its buffers do not alias.
template <typename MC, typename VB, typename MR>
void epilogue(MC& C, const VB* b, ::mtl::activation act, const MR* R,
              ::mtl::residual_op rop = ::mtl::residual_op::add, const ::mtl::row_temperature* temp = nullptr) {
    if constexpr (!std::is_void_v<MR>)
        if (R != nullptr && detail::shares_storage(C, *R)) {
            detail::temporary_of_t<MR> t(R->num_rows(), R->num_cols());
            ::mtl::copy(*R, t);
            epilogue(C, b, act, static_cast<const decltype(t)*>(&t), rop, temp);
            return;
        }
    if constexpr (!std::is_void_v<VB>)
        if (b != nullptr && detail::shares_storage(C, *b)) {
            detail::temporary_of_t<VB> t(b->size());
            ::mtl::copy(*b, t);
            epilogue(C, static_cast<const decltype(t)*>(&t), act, R, rop, temp);
            return;
        }
    const auto m = static_cast<std::size_t>(C.num_rows());
    const auto n = static_cast<std::size_t>(C.num_cols());
    if (m == 0 || n == 0) return;
    const auto hc = C.data();   // a result is contiguous, as gemm's C is
    constexpr bool c_col_major = std::is_same_v<typename MC::orientation, tag::col_major>;
    const void* bo = nullptr;
    std::size_t boff = 0;
    if constexpr (!std::is_void_v<VB>)
        if (b != nullptr) {
            const auto hb = b->data();
            bo   = hb.object;
            boff = hb.offset;
        }
    int r_col_major = 0;
    const void* ro = nullptr;
    std::size_t roff = 0, r_cols = 0;
    if constexpr (!std::is_void_v<MR>)
        if (R != nullptr) {
            const auto r = detail::operand(*R);
            r_col_major = r.col_major;
            ro          = r.object;
            roff        = r.offset;
            r_cols      = r.stored_cols;
        }
    runtime::metal::check(mtl5_metal_sepilogue(m, n, static_cast<int>(act), c_col_major ? 1 : 0, hc.object, hc.offset,
                                               c_col_major ? m : n, bo, boff, r_col_major, ro, roff, r_cols,
                                               rop == ::mtl::residual_op::mul ? 1 : 0, temp != nullptr ? 1 : 0,
                                               temp != nullptr ? temp->pos0 : 0, temp != nullptr ? temp->floor_len : 1,
                                               temp != nullptr ? static_cast<float>(temp->scale) : 0.0f));
}

/// Whether rope(X, ...) runs on Metal (#1137): a dense2D<float> X, and the
/// frequency factors (when VF is not void) a dense_vector<float>, in Metal
/// memory.
template <typename MX, typename VF>
inline constexpr bool rope_dispatches_v = detail::is_metal_dense2D_float<MX>::value && detail::epilogue_bias_v<VF>();

/// Rotary position embedding over the rows of X on the GPU, through MTL5's
/// MSL kernel srope (src/mtl5_metal.mm); f may be null. The caller (mtl::rope)
/// has checked the sizes. Factors over X's storage are copied first.
template <typename MX, typename VF>
void rope(MX& X, const VF* f, const ::mtl::rope_params& p) {
    if constexpr (!std::is_void_v<VF>)
        if (f != nullptr && detail::shares_storage(X, *f)) {
            detail::temporary_of_t<VF> t(f->size());
            ::mtl::copy(*f, t);
            ::mtl::interface::metal::rope(X, static_cast<const decltype(t)*>(&t), p);   // qualified: ADL finds mtl::detail::rope
            return;
        }
    const auto m = static_cast<std::size_t>(X.num_rows());
    const auto n = static_cast<std::size_t>(X.num_cols());
    if (m == 0 || n == 0) return;
    const auto hx = X.data();   // a result is contiguous, as gemm's C is
    constexpr bool x_col_major = std::is_same_v<typename MX::orientation, tag::col_major>;
    const void* fo = nullptr;
    std::size_t foff = 0;
    if constexpr (!std::is_void_v<VF>)
        if (f != nullptr) {
            const auto hf = f->data();
            fo   = hf.object;
            foff = hf.offset;
        }
    const auto& s = p.scaling;
    runtime::metal::check(mtl5_metal_srope(m, n, x_col_major ? 1 : 0, hx.object, hx.offset, x_col_major ? m : n, fo,
                                           foff, p.head_dim, p.pos0, static_cast<float>(p.theta_scale),
                                           p.mode == ::mtl::rope_mode::neox ? 1 : 0, static_cast<float>(s.freq_scale),
                                           static_cast<float>(s.ext_factor), static_cast<float>(s.attn_factor),
                                           static_cast<float>(s.corr_low), static_cast<float>(s.corr_high)));
}

namespace detail {
/// A binary16 KV cache in Metal memory: a row-major dense2D<std::uint16_t>.
template <typename M>
struct is_metal_half_cache : std::false_type {};
template <typename P>
struct is_metal_half_cache<mat::dense2D<std::uint16_t, P>>
    : std::bool_constant<metal_space_v<::mtl::detail::memory_space_of_t<P>> && std::is_same_v<typename P::orientation, tag::row_major>> {};
} // namespace detail

/// Whether kv_append runs on Metal (#1137): K and V dense2D<float>, the caches
/// row-major dense2D<std::uint16_t>, all in Metal memory.
template <typename MK, typename MV, typename MKc, typename MVc>
inline constexpr bool kv_append_dispatches_v = detail::is_metal_dense2D_float<MK>::value && detail::is_metal_dense2D_float<MV>::value
                                               && detail::is_metal_half_cache<MKc>::value && detail::is_metal_half_cache<MVc>::value;

/// Whether causal_attention runs on Metal (#1137): Q and O dense2D<float>, the
/// caches row-major dense2D<std::uint16_t>, all in Metal memory.
template <typename MQ, typename MKc, typename MVc, typename MO>
inline constexpr bool attention_dispatches_v = detail::is_metal_dense2D_float<MQ>::value && detail::is_metal_dense2D_float<MO>::value
                                               && detail::is_metal_half_cache<MKc>::value && detail::is_metal_half_cache<MVc>::value;

/// Whether self_attention runs on Metal (#1148): Q, K, V and O dense2D<float>
/// in Metal memory, in any orientation.
template <typename MQ, typename MK, typename MV, typename MO>
inline constexpr bool self_attention_dispatches_v = detail::is_metal_dense2D_float<MQ>::value && detail::is_metal_dense2D_float<MK>::value
                                                    && detail::is_metal_dense2D_float<MV>::value && detail::is_metal_dense2D_float<MO>::value;

/// Rows pos0 .. of the caches = K and V, rounded to binary16, through MTL5's
/// kernel. The caller (mtl::kv_append) has checked the sizes, and that K has
/// rows and columns. K or V over a cache's storage is copied first.
template <typename MK, typename MV, typename MKc, typename MVc>
void kv_append(const MK& K, const MV& V, MKc& Kc, MVc& Vc, std::size_t pos0) {
    if (detail::shares_storage(Kc, Vc))
        throw std::invalid_argument("mtl::kv_append on Metal: the K and V caches overlap");
    if (detail::shares_storage(Kc, K) || detail::shares_storage(Kc, V) || detail::shares_storage(Vc, K)
        || detail::shares_storage(Vc, V)) {
        detail::temporary_of_t<MK> k(K.num_rows(), K.num_cols());
        detail::temporary_of_t<MV> v(V.num_rows(), V.num_cols());
        ::mtl::copy(K, k);
        ::mtl::copy(V, v);
        ::mtl::interface::metal::kv_append(k, v, Kc, Vc, pos0);   // qualified: ADL finds mtl::kv_append
        return;
    }
    const auto hk = K.data(), hv = V.data();
    const auto hkc = Kc.data(), hvc = Vc.data();
    runtime::metal::check(mtl5_metal_skv_append(static_cast<std::size_t>(K.num_rows()), static_cast<std::size_t>(K.num_cols()),
                                               std::is_same_v<typename MK::orientation, tag::col_major> ? 1 : 0,
                                               hk.object, hk.offset,
                                               std::is_same_v<typename MV::orientation, tag::col_major> ? 1 : 0,
                                               hv.object, hv.offset, hkc.object, hkc.offset, hvc.object, hvc.offset,
                                               pos0));
}

/// Whether pixel_shuffle(X, grid_w, s, Y) runs on Metal (#1148): X and Y
/// dense2D<float> in Metal memory.
template <typename MX, typename MY>
inline constexpr bool pixel_shuffle_dispatches_v = detail::is_metal_dense2D_float<MX>::value
                                                   && detail::is_metal_dense2D_float<MY>::value;

/// Y = the s x s patch merge of the grid of patch rows X, through MTL5's
/// kernel spixelshuffle (src/mtl5_metal.mm). The caller (mtl::pixel_shuffle)
/// has checked the shapes, and that X has rows and columns. A Y that shares
/// storage with X is written to a temporary first.
template <typename MX, typename MY>
void pixel_shuffle(const MX& X, std::size_t grid_w, std::size_t s, MY& Y) {
    if (detail::shares_storage(Y, X)) {
        detail::temporary_of_t<MY> t(Y.num_rows(), Y.num_cols());
        ::mtl::interface::metal::pixel_shuffle(X, grid_w, s, t);   // qualified: ADL finds mtl::pixel_shuffle
        ::mtl::copy(t, Y);
        return;
    }
    const auto hx = X.data();
    const auto hy = Y.data();
    runtime::metal::check(mtl5_metal_spixel_shuffle(static_cast<std::size_t>(X.num_rows()),
                                                   static_cast<std::size_t>(X.num_cols()),
                                                   std::is_same_v<typename MX::orientation, tag::col_major> ? 1 : 0,
                                                   hx.object, hx.offset,
                                                   std::is_same_v<typename MY::orientation, tag::col_major> ? 1 : 0,
                                                   hy.object, hy.offset, grid_w, s));
}

/// Whether add_rows(X, T, Y) runs on Metal for a dense table (#1148): X, T and
/// Y dense2D<float> in Metal memory.
template <typename MX, typename MT, typename MY>
inline constexpr bool add_rows_dispatches_v = detail::is_metal_dense2D_float<MX>::value &&
                                              detail::is_metal_dense2D_float<MT>::value &&
                                              detail::is_metal_dense2D_float<MY>::value;

namespace detail {
/// Whether a result Y must go through a temporary because it shares storage
/// with operand A, other than by being A (#1148).
template <typename MY, typename A>
bool overlaps_other(const MY& Y, const A& a) {
    return static_cast<const void*>(&Y) != static_cast<const void*>(&a) && shares_storage(Y, a);
}
} // namespace detail

/// Y(i, :) = X(i, :) + T(i, :), through MTL5's kernel saddrows
/// (src/mtl5_metal.mm). The caller (mtl::add_rows) has checked the shapes,
/// and that X has rows and columns. Y may be X or T, which runs the in-place
/// kernel on the one buffer; a Y that is both, or any other Y that shares
/// storage with them, is written to a temporary first.
template <typename MX, typename MT, typename MY>
void add_rows(const MX& X, const MT& T, MY& Y) {
    const bool both = static_cast<const void*>(&Y) == static_cast<const void*>(&X) &&
                      static_cast<const void*>(&Y) == static_cast<const void*>(&T);
    if (both || detail::overlaps_other(Y, X) || detail::overlaps_other(Y, T)) {
        detail::temporary_of_t<MY> t(Y.num_rows(), Y.num_cols());
        ::mtl::interface::metal::add_rows(X, T, t);   // qualified: ADL finds mtl::add_rows
        ::mtl::copy(t, Y);
        return;
    }
    const auto hx = X.data();
    const auto ht = T.data();
    const auto hy = Y.data();
    runtime::metal::check(mtl5_metal_sadd_rows(
        static_cast<std::size_t>(X.num_rows()), static_cast<std::size_t>(X.num_cols()),
        std::is_same_v<typename MX::orientation, tag::col_major> ? 1 : 0, hx.object, hx.offset,
        static_cast<std::size_t>(T.num_rows()), std::is_same_v<typename MT::orientation, tag::col_major> ? 1 : 0,
        ht.object, ht.offset, std::is_same_v<typename MY::orientation, tag::col_major> ? 1 : 0, hy.object,
        hy.offset));
}

/// Whether add_rows(X, T, Y) runs on Metal for a block-quantized table
/// (#1148): T a block_matrix in Metal memory in a scheme the kernels decode,
/// X and Y dense2D<float> there.
template <typename MX, typename W, typename MY>
inline constexpr bool block_add_rows_dispatches_v = detail::is_metal_block_matrix<W>::value &&
                                                    detail::is_metal_dense2D_float<MX>::value &&
                                                    detail::is_metal_dense2D_float<MY>::value;

/// Y(i, :) = X(i, :) + row i of T, decoded, through MTL5's kernel
/// sblockaddrows, which decodes each weight as sblockgather does. The caller
/// (mtl::add_rows) has checked the shapes. Y may be X; any other Y that
/// shares storage with X or with the table's bytes is written to a
/// temporary first.
template <typename MX, typename W, typename MY>
void block_add_rows(const MX& X, const W& T, MY& Y) {
    // The table's bytes too: a row decoded after Y's writes would read them.
    if (detail::overlaps_other(Y, X) || detail::shares_storage(Y, T.bytes())) {
        detail::temporary_of_t<MY> t(Y.num_rows(), Y.num_cols());
        ::mtl::interface::metal::block_add_rows(X, T, t);
        ::mtl::copy(t, Y);
        return;
    }
    const auto hw = T.bytes().data();
    const auto hx = X.data();
    const auto hy = Y.data();
    runtime::metal::check(mtl5_metal_sblock_add_rows(
        ::mtl::detail::device_block_scheme_v<typename W::scheme_type>, static_cast<std::size_t>(X.num_rows()),
        static_cast<std::size_t>(X.num_cols()), T.blocks_per_row() * W::block_bytes, hw.object, hw.offset,
        std::is_same_v<typename MX::orientation, tag::col_major> ? 1 : 0, hx.object, hx.offset,
        std::is_same_v<typename MY::orientation, tag::col_major> ? 1 : 0, hy.object, hy.offset));
}

/// Causal grouped-query attention over the binary16 caches, through MTL5's
/// kernel: one workgroup a (row, head). The caller (mtl::causal_attention)
/// has checked the sizes, and that Q has rows and columns. An O over Q's or a
/// cache's storage is computed into a temporary first.
template <typename MQ, typename MKc, typename MVc, typename MO>
void attention(const MQ& Q, const MKc& Kc, const MVc& Vc, std::size_t head_dim, std::size_t pos0, double scale,
               MO& O) {
    if (head_dim > 256)
        throw std::invalid_argument("mtl::causal_attention on Metal: head_dim " + std::to_string(head_dim) +
                                    " exceeds the kernel's 256");
    if (detail::shares_storage(O, Q) || detail::shares_storage(O, Kc) || detail::shares_storage(O, Vc)) {
        detail::temporary_of_t<MO> t(O.num_rows(), O.num_cols());
        ::mtl::interface::metal::attention(Q, Kc, Vc, head_dim, pos0, scale, t);
        ::mtl::copy(t, O);
        return;
    }
    const auto hq = Q.data(), ho = O.data();
    const auto hkc = Kc.data(), hvc = Vc.data();
    const auto qc = static_cast<std::size_t>(Q.num_cols());
    runtime::metal::check(mtl5_metal_sattention(static_cast<std::size_t>(Q.num_rows()), qc / head_dim,
                                               static_cast<std::size_t>(Kc.num_cols()) / head_dim, head_dim, pos0,
                                               static_cast<std::size_t>(Kc.num_rows()),
                                               std::is_same_v<typename MQ::orientation, tag::col_major> ? 1 : 0,
                                               hq.object, hq.offset, hkc.object, hkc.offset, hvc.object, hvc.offset,
                                               std::is_same_v<typename MO::orientation, tag::col_major> ? 1 : 0,
                                               ho.object, ho.offset, static_cast<float>(scale)));
}

/// Bidirectional attention of Q's rows over every row of K and V, through
/// MTL5's kernel, the causal one's built for float K and V: one workgroup a
/// (row, head). The caller (mtl::self_attention) has checked the sizes, and
/// that Q has rows and columns. An O over Q's, K's or V's storage is computed
/// into a temporary first.
template <typename MQ, typename MK, typename MV, typename MO>
void self_attention(const MQ& Q, const MK& K, const MV& V, std::size_t head_dim, double scale, MO& O) {
    if (head_dim > 256)
        throw std::invalid_argument("mtl::self_attention on Metal: head_dim " + std::to_string(head_dim) +
                                    " exceeds the kernel's 256");
    if (detail::shares_storage(O, Q) || detail::shares_storage(O, K) || detail::shares_storage(O, V)) {
        detail::temporary_of_t<MO> t(O.num_rows(), O.num_cols());
        ::mtl::interface::metal::self_attention(Q, K, V, head_dim, scale, t);   // qualified: ADL finds mtl::self_attention
        ::mtl::copy(t, O);
        return;
    }
    const auto hq = Q.data(), hk = K.data(), hv = V.data(), ho = O.data();
    const auto qc = static_cast<std::size_t>(Q.num_cols()), kc = static_cast<std::size_t>(K.num_cols());
    runtime::metal::check(mtl5_metal_sself_attention(
        static_cast<std::size_t>(Q.num_rows()), static_cast<std::size_t>(K.num_rows()), qc / head_dim, kc / head_dim,
        head_dim, std::is_same_v<typename MQ::orientation, tag::col_major> ? 1 : 0, hq.object, hq.offset,
        std::is_same_v<typename MK::orientation, tag::col_major> ? 1 : 0, hk.object, hk.offset,
        std::is_same_v<typename MV::orientation, tag::col_major> ? 1 : 0, hv.object, hv.offset,
        std::is_same_v<typename MO::orientation, tag::col_major> ? 1 : 0, ho.object, ho.offset, static_cast<float>(scale)));
}

namespace detail {
// Matrix i of a stack along X's rows (each r x c, batch of them) as the
// row-major block MPS reads. A row-major X_i is a block of its own; a
// column-major one is stored as X_i^T, a c x r block i * r columns on in
// rows of batch * r floats, so MPS sees it transposed (transposed = true).
template <typename M>
mtl5_metal_block stacked_block(const M& X, std::size_t i, std::size_t r, std::size_t c, std::size_t batch) {
    const auto h = X.data();
    if constexpr (std::is_same_v<typename M::orientation, tag::col_major>)
        return {h.object, h.offset + i * r * sizeof(float), c, r, batch * r};
    else
        return {h.object, h.offset + i * r * c * sizeof(float), r, c, c};
}
template <typename M>
inline constexpr bool stored_transposed_v = std::is_same_v<typename M::orientation, tag::col_major>;

// Runs C_i = alpha op(A_i) op(B_i) + beta C_i over blocks already laid out,
// m x n x k per product, with C's blocks as stored (C_i or, col-major,
// C_i^T). With alpha == 0 or k == 0 neither A nor B is read: C_i = beta C_i,
// as a product of zero blocks.
template <typename MA, typename MB, typename MC>
void run_many(float alpha, float beta, std::size_t m, std::size_t n, std::size_t k, bool ta, bool tb,
              std::vector<mtl5_metal_block>& a, std::vector<mtl5_metal_block>& b, std::vector<mtl5_metal_block>& c) {
    constexpr bool c_tr = stored_transposed_v<MC>;
    const std::size_t count = c.size();
    if (k == 0 || alpha == 0.0f) {
        if (beta == 1.0f) return;
        if (beta == 0.0f) {
            for (const auto& x : c)
                if (x.stride == x.cols)   // one run of rows * cols floats
                    runtime::metal::check(mtl5_metal_fill_zero(const_cast<void*>(x.object), x.offset,
                                                               x.rows * x.cols * sizeof(float)));
                else
                    for (std::size_t r = 0; r < x.rows; ++r)
                        runtime::metal::check(mtl5_metal_fill_zero(const_cast<void*>(x.object),
                                                                   x.offset + r * x.stride * sizeof(float),
                                                                   x.cols * sizeof(float)));
            return;
        }
        const std::size_t rows = c_tr ? n : m, cols = c_tr ? m : n, z = std::max(rows, cols);
        temporary_of_t<MC> Z(z, 1);
        const auto hz = Z.data();
        runtime::metal::check(mtl5_metal_fill_zero(hz.object, hz.offset, z * sizeof(float)));
        std::vector<mtl5_metal_block> za(count, {hz.object, hz.offset, rows, 1, 1});
        std::vector<mtl5_metal_block> zb(count, {hz.object, hz.offset, 1, cols, cols});
        runtime::metal::check(mtl5_metal_sgemm_many(count, 0, 0, rows, cols, 1, 0.0f, beta, za.data(), zb.data(), c.data()));
        return;
    }
    // op(A_i) is MPS's left operand as stored, transposed when the product
    // wants A_i^T xor the block is stored as A_i^T; likewise B.
    const bool la = ta != stored_transposed_v<MA>, lb = tb != stored_transposed_v<MB>;
    int rc = 0;
    if constexpr (!c_tr) {
        rc = mtl5_metal_sgemm_many(count, la, lb, m, n, k, alpha, beta, a.data(), b.data(), c.data());
    } else {
        // C_i stored as C_i^T = op(B_i)^T op(A_i)^T.
        rc = mtl5_metal_sgemm_many(count, !lb, !la, n, m, k, alpha, beta, b.data(), a.data(), c.data());
    }
    runtime::metal::check(rc);
}
} // namespace detail

/// Whether mult_strided_batched(alpha, A, B, beta, C, batch, ...) runs on
/// Metal (#1119): three dense2D<float> in Metal memory, C writable.
template <typename MA, typename MB, typename MC>
inline constexpr bool gemm_strided_batched_dispatches_v = [] {
    if constexpr (detail::is_metal_dense2D_float<MA>::value && detail::is_metal_dense2D_float<MB>::value &&
                  detail::is_metal_dense2D_float<MC>::value)
        return !MC::read_only;
    else
        return false;
}();

/// Whether mult_batched(alpha, A, B, beta, C, ...) runs on Metal (#1119),
/// for ranges of these matrix types.
template <typename MA, typename MB, typename MC>
inline constexpr bool gemm_batched_dispatches_v = gemm_strided_batched_dispatches_v<MA, MB, MC>;

/// C_i = alpha op(A_i) op(B_i) + beta C_i on the GPU: one MPS
/// multiplication per product, all of them in one command buffer. The caller
/// (mtl::mult_strided_batched) has checked the shapes, and that C has rows
/// and columns. An A or B over C's storage is copied first.
template <typename MA, typename MB, typename MC>
void gemm_strided_batched(float alpha, const MA& A, const MB& B, float beta, MC& C, std::size_t batch,
                          ::mtl::gemm_op op_a, ::mtl::gemm_op op_b) {
    // alpha == 0 or an empty inner dimension reads neither input: none is
    // copied.
    const std::size_t inner = op_a == ::mtl::gemm_op::trans ? static_cast<std::size_t>(A.num_rows()) / batch
                                                            : static_cast<std::size_t>(A.num_cols());
    const bool reads = alpha != 0.0f && inner != 0;
    if (reads && detail::shares_storage(C, A)) {
        detail::temporary_of_t<MA> t(A.num_rows(), A.num_cols());
        ::mtl::copy(A, t);
        gemm_strided_batched(alpha, t, B, beta, C, batch, op_a, op_b);
        return;
    }
    if (reads && detail::shares_storage(C, B)) {
        detail::temporary_of_t<MB> t(B.num_rows(), B.num_cols());
        ::mtl::copy(B, t);
        gemm_strided_batched(alpha, A, t, beta, C, batch, op_a, op_b);
        return;
    }
    const bool ta = op_a == ::mtl::gemm_op::trans, tb = op_b == ::mtl::gemm_op::trans;
    const std::size_t ar = static_cast<std::size_t>(A.num_rows()) / batch, ac = static_cast<std::size_t>(A.num_cols());
    const std::size_t br = static_cast<std::size_t>(B.num_rows()) / batch, bc = static_cast<std::size_t>(B.num_cols());
    const std::size_t m = static_cast<std::size_t>(C.num_rows()) / batch, n = static_cast<std::size_t>(C.num_cols());
    const std::size_t k = ta ? ar : ac;
    std::vector<mtl5_metal_block> a, b, c;
    for (std::size_t i = 0; i < batch; ++i) {
        a.push_back(detail::stacked_block(A, i, ar, ac, batch));
        b.push_back(detail::stacked_block(B, i, br, bc, batch));
        c.push_back(detail::stacked_block(C, i, m, n, batch));
    }
    detail::run_many<MA, MB, MC>(alpha, beta, m, n, k, ta, tb, a, b, c);
}

/// C_i = alpha op(A_i) op(B_i) + beta C_i on the GPU for ranges of
/// matrices, in one command buffer. The caller (mtl::mult_batched) has
/// checked the shapes, that no two results share storage, and that C's
/// matrices have rows and columns. When a result shares storage with an
/// input, every input is copied first.
template <typename RA, typename RB, typename RC>
void gemm_batched(float alpha, const RA& A, const RB& B, float beta, RC& C, ::mtl::gemm_op op_a,
                  ::mtl::gemm_op op_b) {
    using MA = std::remove_cvref_t<std::ranges::range_value_t<RA>>;
    using MB = std::remove_cvref_t<std::ranges::range_value_t<RB>>;
    using MC = std::remove_cvref_t<std::ranges::range_value_t<RC>>;
    // Two results over one storage would be written twice. The caller sees
    // only the same object; here the handles show any overlap.
    for (auto i = std::ranges::begin(C); i != std::ranges::end(C); ++i)
        for (auto j = std::next(i); j != std::ranges::end(C); ++j)
            if (detail::shares_storage(*i, *j))
                throw std::invalid_argument("mtl::mult_batched: two of the results share storage");
    // alpha == 0 or an empty inner dimension reads no input: none is copied.
    const auto& first = *std::ranges::begin(A);
    const bool reads = alpha != 0.0f &&
        (op_a == ::mtl::gemm_op::trans ? first.num_rows() : first.num_cols()) != 0;
    bool overlap = false;
    for (const auto& c : C) {
        if (!reads) break;
        for (const auto& x : A) overlap = overlap || detail::shares_storage(c, x);
        for (const auto& x : B) overlap = overlap || detail::shares_storage(c, x);
        if (overlap) break;
    }
    if (overlap) {
        std::vector<detail::temporary_of_t<MA>> ta;
        std::vector<detail::temporary_of_t<MB>> tb;
        for (const auto& x : A) { ta.emplace_back(x.num_rows(), x.num_cols()); ::mtl::copy(x, ta.back()); }
        for (const auto& x : B) { tb.emplace_back(x.num_rows(), x.num_cols()); ::mtl::copy(x, tb.back()); }
        gemm_batched(alpha, ta, tb, beta, C, op_a, op_b);
        return;
    }
    const bool ta = op_a == ::mtl::gemm_op::trans, tb = op_b == ::mtl::gemm_op::trans;
    const auto& a0 = *std::ranges::begin(A);
    const auto& c0 = *std::ranges::begin(C);
    const std::size_t m = static_cast<std::size_t>(c0.num_rows()), n = static_cast<std::size_t>(c0.num_cols());
    const std::size_t k = ta ? static_cast<std::size_t>(a0.num_rows()) : static_cast<std::size_t>(a0.num_cols());
    std::vector<mtl5_metal_block> a, b, c;
    for (const auto& x : A)
        a.push_back(detail::stacked_block(x, 0, static_cast<std::size_t>(x.num_rows()), static_cast<std::size_t>(x.num_cols()), 1));
    for (const auto& x : B)
        b.push_back(detail::stacked_block(x, 0, static_cast<std::size_t>(x.num_rows()), static_cast<std::size_t>(x.num_cols()), 1));
    for (const auto& x : C)
        c.push_back(detail::stacked_block(x, 0, m, n, 1));
    detail::run_many<MA, MB, MC>(alpha, beta, m, n, k, ta, tb, a, b, c);
}

/// Whether lu_factor<Accumulator>(A, pivot) and cholesky_factor<Accumulator>(A)
/// run on Metal: a dense2D<float> in Metal memory, under the default
/// accumulator.
template <typename Accumulator, typename M>
inline constexpr bool factor_dispatches_v = std::is_void_v<Accumulator> && detail::is_metal_dense2D_float<M>::value;

/// Whether lu_solve<Accumulator>(F, pivot, x, b) and
/// cholesky_solve<Accumulator>(F, x, b) run on Metal.
template <typename Accumulator, typename M, typename VX, typename VB>
inline constexpr bool solve_dispatches_v =
    factor_dispatches_v<Accumulator, M> && detail::is_metal_dense_vector_float<VX>::value
    && detail::is_metal_dense_vector_float<VB>::value;

namespace detail {

template <typename M>
inline constexpr int col_major_v = std::is_same_v<typename M::orientation, tag::col_major> ? 1 : 0;

} // namespace detail

/// lu_factor on the GPU: P*A = L*U, with L (unit diagonal) below the diagonal
/// of A and U on and above it. host_factor(H, pivot) is the host lu_factor,
/// for the fallback described at the top of this header. A column-major A is
/// transposed into row-major scratch for MPS, and its factor back.
template <typename M, typename Size, typename HostFactor>
int getrf(M& A, std::vector<Size>& pivot, HostFactor&& host_factor) {
    const auto n = static_cast<std::size_t>(A.num_rows());
    if (A.num_cols() != A.num_rows()) throw std::invalid_argument("lu_factor: the matrix is not square");
    if (n > std::numeric_limits<std::uint32_t>::max())
        throw std::length_error("lu_factor: MPS numbers pivots with 32 bits");
    pivot.resize(n);
    if (n == 0) return 0;
    std::vector<std::uint32_t> piv(n);
    bool on_host = false;
    const int info = ::mtl::interface::detail::factor_or_fall_back(
        A,
        [&](const M& src, float* diag, int& status) {
            const auto hs = src.data();
            const auto hf = A.data();
            runtime::metal::check(mtl5_metal_sgetrf(detail::col_major_v<M>, n, hs.object, hs.offset,
                                                    hf.object, hf.offset, piv.data(), diag, &status));
        },
        [](float d) { return ::mtl::detail::pivot_unusable(d); },
        [&](auto& H) {
            on_host = true;   // the host routine fills pivot itself
            return host_factor(H, pivot);
        });
    if (!on_host)
        for (std::size_t i = 0; i < n; ++i) pivot[i] = static_cast<Size>(piv[i]);
    return info;
}

/// lu_solve on the GPU: x = A^-1 b from the factor F and pivots of getrf (or
/// of the host lu_factor, whose factor and pivots are the same form).
template <typename M, typename Size, typename VX, typename VB>
void getrs(const M& F, const std::vector<Size>& pivot, VX& x, const VB& b) {
    if (detail::shares_storage(x, b) || detail::shares_storage(x, F)) {
        VX t(x.size());
        getrs(F, pivot, t, b);
        ::mtl::copy(t, x);
        return;
    }
    const auto n = static_cast<std::size_t>(F.num_rows());
    if (F.num_cols() != F.num_rows()) throw std::invalid_argument("lu_solve: the factor is not square");
    if (pivot.size() != n || x.size() != n || b.size() != n)
        throw std::invalid_argument("lu_solve: the factor, pivots and vectors differ in size");
    if (n == 0) return;
    std::vector<std::uint32_t> piv(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (static_cast<std::size_t>(pivot[i]) >= n) throw std::invalid_argument("lu_solve: a pivot is out of range");
        piv[i] = static_cast<std::uint32_t>(pivot[i]);
    }
    const auto hf = F.data();
    const auto hb = b.data();
    const auto hx = x.data();
    runtime::metal::check(mtl5_metal_sgetrs(detail::col_major_v<M>, n, hf.object, hf.offset, piv.data(),
                                            hb.object, hb.offset, hx.object, hx.offset));
}

/// The smallest order at which cholesky_factor on Metal memory runs on the GPU
/// when LAPACK is linked; below it the host factors a copy (#1036). Measured on
/// an Apple M2 against Accelerate's spotrf: Accelerate wins up to n = 5120
/// (487 against 401 GFLOP/s), the GPU's blocked factorization from 6144 on (484
/// against 377). Without LAPACK the GPU factors at every order. A program, or a
/// test, may set it to suit its machine; it is read once per call.
inline std::size_t cholesky_gpu_min_order = 6144;

/// cholesky_factor for Metal memory: A = L*L^T, with L in the lower triangle
/// of A. host_factor(H) is the host cholesky_factor.
///
/// On the GPU, mtl5_metal_spotrf factors blocks: MPS's own Cholesky on each
/// diagonal block, and MPS's matrix multiply for the trailing update. MPS's
/// Cholesky on the whole matrix ran at 5.9 GFLOP/s at n = 2048 on an M2, the
/// blocked form at 124. With LAPACK linked, a matrix of order below
/// cholesky_gpu_min_order is factored on the host instead: the host copies A,
/// factors it with spotrf, and writes it back. MTL5's generic Cholesky is
/// slower than the blocked GPU form, so without LAPACK the GPU always factors.
///
/// A column-major A needs no transpose: MPS sees its row-major transpose, whose
/// upper factor U = L^T lies where L does in A.
///
/// The strictly upper triangle of A is left as it was, as by the host and the
/// other backends (#1104): the GPU's trailing update overwrites it, and
/// mtl5_metal_spotrf copies it back from the device copy of A it factors from.
template <typename M, typename HostFactor>
int potrf(M& A, HostFactor&& host_factor) {
    const auto n = static_cast<std::size_t>(A.num_rows());
    if (A.num_cols() != A.num_rows()) throw std::invalid_argument("cholesky_factor: the matrix is not square");
    if (n == 0) return 0;
#if defined(MTL5_HAS_LAPACK)
    if (n < cholesky_gpu_min_order) {
        MTL5_DISPATCH_HIT(potrf_metal_host);
        auto H = ::mtl::to_host(A);
        const int info = host_factor(H);
        ::mtl::copy(H, A);
        return info;
    }
#endif
    return ::mtl::interface::detail::factor_or_fall_back(
        A,
        [&](const M& src, float* diag, int& status) {
            const auto hs = src.data();
            const auto hf = A.data();
            runtime::metal::check(mtl5_metal_spotrf(detail::col_major_v<M>, n, hs.object, hs.offset,
                                                    hf.object, hf.offset, diag, &status));
        },
        [](float d) { return !(d > 0.0f); },   // the host's test: a NaN fails it too
        [&](auto& H) { return host_factor(H); });
}

/// cholesky_solve on the GPU: x = A^-1 b from the factor of potrf (or of the
/// host cholesky_factor).
template <typename M, typename VX, typename VB>
void potrs(const M& F, VX& x, const VB& b) {
    if (detail::shares_storage(x, b) || detail::shares_storage(x, F)) {
        VX t(x.size());
        potrs(F, t, b);
        ::mtl::copy(t, x);
        return;
    }
    const auto n = static_cast<std::size_t>(F.num_rows());
    if (F.num_cols() != F.num_rows()) throw std::invalid_argument("cholesky_solve: the factor is not square");
    if (x.size() != n || b.size() != n)
        throw std::invalid_argument("cholesky_solve: the factor and vectors differ in size");
    if (n == 0) return;
    const auto hf = F.data();
    const auto hb = b.data();
    const auto hx = x.data();
    runtime::metal::check(mtl5_metal_spotrs(detail::col_major_v<M>, n, hf.object, hf.offset,
                                            hb.object, hb.offset, hx.object, hx.offset));
}

} // namespace mtl::interface::metal

#endif // MTL5_HAS_METAL
