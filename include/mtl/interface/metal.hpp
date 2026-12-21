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

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <mtl/detail/dispatch_trace.hpp>
#include <mtl/detail/pivot_test.hpp>
#include <mtl/detail/row_reduction.hpp>
#include <mtl/detail/activation.hpp>
#include <mtl/detail/same_object.hpp>
#include <mtl/interface/device_fallback.hpp>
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
    const std::size_t a_bytes = static_cast<std::size_t>(a.size()) * sizeof(float);
    const std::size_t b_bytes = static_cast<std::size_t>(b.size()) * sizeof(float);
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
void epilogue(MC& C, const VB* b, ::mtl::activation act, const MR* R) {
    if constexpr (!std::is_void_v<MR>)
        if (R != nullptr && detail::shares_storage(C, *R)) {
            detail::temporary_of_t<MR> t(R->num_rows(), R->num_cols());
            ::mtl::copy(*R, t);
            epilogue(C, b, act, static_cast<const decltype(t)*>(&t));
            return;
        }
    if constexpr (!std::is_void_v<VB>)
        if (b != nullptr && detail::shares_storage(C, *b)) {
            detail::temporary_of_t<VB> t(b->size());
            ::mtl::copy(*b, t);
            epilogue(C, static_cast<const decltype(t)*>(&t), act, R);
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
                                               c_col_major ? m : n, bo, boff, r_col_major, ro, roff, r_cols));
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
