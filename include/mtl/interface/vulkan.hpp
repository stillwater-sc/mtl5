#pragma once
// MTL5 -- the Vulkan backend: GPUs through Vulkan compute (#1022)
//
// Enabled by -DMTL5_WITH_VULKAN=ON, which builds the MTL5::vulkan library
// (src/mtl5_vulkan.cpp and the shaders in src/vulkan/) and defines
// MTL5_HAS_VULKAN for code that links it. Without it this header declares
// nothing.
//
// Vulkan was chosen for Qualcomm Adreno GPUs, which have no vendor BLAS, and
// it runs on any Vulkan 1.0 device with a compute queue. There is no library
// to call, so the kernels are MTL5's own shaders. The decision and the target
// devices are in docs/architecture/vulkan-backend.md.
//
// runtime::vulkan names its memory by a buffer and a byte offset, not a
// pointer (the handle_type contract of #1017), as runtime::metal does:
//   - memory_space::device<runtime::vulkan>: a VkBuffer the host side of MTL5
//     does not address (device-local memory where the device has it);
//   - memory_space::shared<runtime::vulkan>: a VkBuffer in host-visible,
//     coherent memory, mapped for the host. On an integrated GPU, such as an
//     Adreno, this is the GPU's own memory, so nothing is copied.
// Pinned memory is not offered: shared memory is already host memory the GPU
// reads in place.
//
// Operations (part 1, synchronous):
//   - mult(A, B, C) for dense2D<float> operands all in Vulkan memory, any mix
//     of orientations, through src/vulkan/sgemm.comp, or sgemm_staged.comp
//     when neither B's columns nor A's rows are adjacent in memory;
//   - mult(A, x, y) for a dense2D<float> and dense_vector<float>s all in
//     Vulkan memory, through src/vulkan/sgemv.comp.
//   - row_max, row_sum and row_sum_squares(A, r) for a dense2D<float> and a
//     dense_vector<float> in Vulkan memory, through src/vulkan/srowreduce.comp
//     (#1123).
//   - row_softmax(X, Y) for dense2D<float>s in Vulkan memory, through
//     src/vulkan/srowsoftmax.comp (#1120).
//   - row_layer_norm and row_rms_norm for dense2D<float>s and
//     dense_vector<float>s in Vulkan memory, through src/vulkan/srownorm.comp
//     (#1121).
//   - epilogue, bias_add, gelu, silu and residual_add for dense2D<float>s and
//     a dense_vector<float> bias in Vulkan memory, through
//     src/vulkan/sepilogue.comp (#1122).
//   - lu_factor and cholesky_factor for a dense2D<float> in Vulkan memory,
//     blocked: the host factors each narrow panel, and the GPU, through
//     MTL5's shaders, interchanges the rows, solves the panel's block row or
//     column and updates the trailing matrix with sgemm (see
//     mtl5_vulkan_sgetrf and mtl5_vulkan_spotrf). With LAPACK linked, the
//     host factors orders below lu_gpu_min_order and cholesky_gpu_min_order,
//     which by default is every order;
//   - lu_solve and cholesky_solve with the factor and both vectors in Vulkan
//     memory, at least one of them in device memory: the host solves copies
//     of them, with MTL5's own routines, and the solution is copied back. A
//     triangular solve of one vector is a sequence of dependent steps, which
//     a GPU runs no faster than the copy costs. With all three in shared
//     memory the host solves in place, as for host memory.
//
// A factorization works on A in place, with a device copy of A kept for the
// fallback: when a pivot is zero or NaN (LU), or a diagonal entry not
// positive (Cholesky), the host routine factors that copy instead, so the
// return code and the contents of A are the host's (device_fallback.hpp). So
// it does when A's range is larger than the shaders can bind
// (maxStorageBufferRange), before the GPU has changed A. A binding covers the
// matrix's range, not its whole buffer (#1104). The pivots are the
// host's convention, which is also LAPACK's: row i was interchanged with row
// pivot[i].
//
// The shaders compute in float, so supports<double> is false and double
// operands never reach them. A double container in shared Vulkan memory takes
// the host path; one in device memory cannot be touched by the host, so an
// operation on it does not compile. Copy it to the host (to_host) or convert
// it to float first.
#if defined(MTL5_HAS_VULKAN)

#include <cstddef>
#include <cstdint>
#include <span>
#include <iterator>
#include <limits>
#include <ranges>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <mtl/detail/device_block_schemes.hpp>
#include <mtl/detail/dispatch_trace.hpp>
#include <mtl/detail/gemm_op.hpp>
#include <mtl/detail/pivot_test.hpp>
#include <mtl/detail/row_reduction.hpp>
#include <mtl/detail/activation.hpp>
#include <mtl/detail/same_object.hpp>
#include <mtl/interface/device_fallback.hpp>
#include <mtl/mat/block_matrix.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/memory/copy.hpp>
#include <mtl/memory/memory_space.hpp>
#include <mtl/memory/runtime.hpp>
#include <mtl/tag/orientation.hpp>
#include <mtl/vec/dense_vector.hpp>

#include <mtl/interface/vulkan_runtime.hpp>

namespace mtl::interface::vulkan {

namespace detail {

/// Vulkan memory a shader can read: device or shared memory, named by a
/// runtime::vulkan buffer. pinned<vulkan> is host memory named by a pointer,
/// and so is any other space that names its storage by a pointer, so an
/// operand there stays on the host path.
template <typename S>
inline constexpr bool vulkan_space_v =
    std::is_same_v<::mtl::detail::runtime_of_space_t<S>, runtime::vulkan> && static_cast<bool>(S::device_accessible)
    && std::is_same_v<::mtl::detail::space_handle_t<S, float>, runtime::vulkan::buffer<float>>;

template <typename M>
struct is_vulkan_dense2D_float : std::false_type {};
template <typename P>
struct is_vulkan_dense2D_float<mat::dense2D<float, P>>
    : std::bool_constant<vulkan_space_v<::mtl::detail::memory_space_of_t<P>>> {};

template <typename V>
struct is_vulkan_dense_vector_float : std::false_type {};
template <typename P>
struct is_vulkan_dense_vector_float<vec::dense_vector<float, P>>
    : std::bool_constant<vulkan_space_v<::mtl::detail::memory_space_of_t<P>>> {};

/// A matrix as the shaders' C interface sees it: row-major storage of
/// stored_rows x stored_cols. A column-major r x c matrix is stored as its
/// c x r transpose.
struct operand_view {
    const void* object;
    std::size_t offset;
    std::size_t stored_rows, stored_cols;
    bool        col_major;
};

template <typename M>
operand_view operand(const M& A) {
    const auto h = A.data();
    const auto r = static_cast<std::size_t>(A.num_rows());
    const auto c = static_cast<std::size_t>(A.num_cols());
    constexpr bool cm = std::is_same_v<typename M::orientation, tag::col_major>;
    return {h.object, h.offset, cm ? c : r, cm ? r : c, cm};
}

/// The type of a temporary for a result M: M's value type, orientation, index
/// base and size type, in Vulkan device memory, which always allocates, with
/// heap storage and run-time dimensions. A result may be borrowed from a space
/// that does not allocate (caller-owned buffers); mtl::copy moves the
/// temporary back by buffer handle. It is built from the parameter bundle's
/// aliases, so a bundle derived from mat::parameters or vec::parameters, which
/// dispatch admits, works too.
template <typename M>
struct temporary_of;
template <typename V, typename P>
struct temporary_of<mat::dense2D<V, P>> {
    using type = mat::dense2D<V, mat::parameters<typename P::orientation, typename P::index_type,
                                                 mat::non_fixed::dimensions, tag::on_heap, typename P::size_type,
                                                 memory_space::device<runtime::vulkan>>>;
};
template <typename V, typename P>
struct temporary_of<vec::dense_vector<V, P>> {
    using type = vec::dense_vector<V, vec::parameters<typename P::orientation, vec::non_fixed::dimension,
                                                      tag::on_heap, typename P::size_type,
                                                      memory_space::device<runtime::vulkan>>>;
};
template <typename M>
using temporary_of_t = typename temporary_of<M>::type;

template <typename M1, typename M2>
bool shares_storage(const M1& a, const M2& b) {
    // Each range in its own elements: binary16 caches are 2 bytes (#1137).
    const std::size_t a_bytes = static_cast<std::size_t>(a.size()) * sizeof(typename M1::value_type);
    const std::size_t b_bytes = static_cast<std::size_t>(b.size()) * sizeof(typename M2::value_type);
    const auto ha = a.data();
    const auto hb = b.data();
    // An empty range overlaps nothing, wherever its handle points.
    return a_bytes != 0 && b_bytes != 0 && ha.object != nullptr && ha.object == hb.object
        && ha.offset < hb.offset + b_bytes && hb.offset < ha.offset + a_bytes;
}

} // namespace detail

/// Whether mult<Accumulator>(A, B, C) runs on Vulkan: dense2D<float> operands
/// all in Vulkan memory, under the default accumulator.
template <typename Accumulator, typename MA, typename MB, typename MC>
inline constexpr bool gemm_dispatches_v =
    std::is_void_v<Accumulator> && detail::is_vulkan_dense2D_float<MA>::value
    && detail::is_vulkan_dense2D_float<MB>::value && detail::is_vulkan_dense2D_float<MC>::value;

/// Whether mult<Accumulator>(A, x, y) runs on Vulkan.
template <typename Accumulator, typename M, typename VIn, typename VOut>
inline constexpr bool gemv_dispatches_v =
    std::is_void_v<Accumulator> && detail::is_vulkan_dense2D_float<M>::value
    && detail::is_vulkan_dense_vector_float<VIn>::value && detail::is_vulkan_dense_vector_float<VOut>::value;

/// C = A * B on the GPU. A C that shares storage with A or B is computed
/// through a temporary, as the host kernels do: the shader writes C while
/// other workgroups still read A and B.
template <typename MA, typename MB, typename MC>
void gemm(const MA& A, const MB& B, MC& C) {
    // Checked in every build: the shader takes its sizes and strides from
    // these, and a mismatch would read past an allocation.
    if (B.num_rows() != A.num_cols() || A.num_rows() != C.num_rows() || B.num_cols() != C.num_cols())
        throw std::invalid_argument("mult: the operands' dimensions do not agree");
    if (detail::shares_storage(C, A) || detail::shares_storage(C, B)) {
        // Through a temporary in Vulkan device memory, which allocates even
        // when C is borrowed from a space that does not.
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
        runtime::vulkan::check(mtl5_vulkan_fill_zero(hc.object, hc.offset, m * n * sizeof(float)));
        return;
    }
    const auto a = detail::operand(A);
    const auto b = detail::operand(B);
    constexpr bool c_col_major = std::is_same_v<typename MC::orientation, tag::col_major>;
    int rc = 0;
    if constexpr (!c_col_major) {
        // C (m x n, row-major) = op(A) * op(B): a column-major operand is its
        // stored transpose, so it is used transposed.
        rc = mtl5_vulkan_sgemm(a.col_major, b.col_major, m, n, k,
                               a.object, a.offset, a.stored_rows, a.stored_cols,
                               b.object, b.offset, b.stored_rows, b.stored_cols,
                               hc.object, hc.offset);
    } else {
        // A column-major C is stored as C^T (n x m, row-major) = B^T * A^T: a
        // row-major operand is now the one used transposed.
        rc = mtl5_vulkan_sgemm(!b.col_major, !a.col_major, n, m, k,
                               b.object, b.offset, b.stored_rows, b.stored_cols,
                               a.object, a.offset, a.stored_rows, a.stored_cols,
                               hc.object, hc.offset);
    }
    runtime::vulkan::check(rc);
}

namespace detail {
template <typename W>
struct is_vulkan_block_matrix : std::false_type {};
template <typename S, typename Space>
struct is_vulkan_block_matrix<mat::block_matrix<S, Space>>
    : std::bool_constant<vulkan_space_v<Space> && ::mtl::detail::device_block_scheme_v<S> >= 0> {};
} // namespace detail

/// Whether mult(W, x, y) for a block_matrix W runs on Vulkan (#1124): W in
/// Vulkan memory in a scheme sblockgemv.comp decodes, x and y
/// dense_vector<float> in Vulkan memory, y writable.
template <typename W, typename VX, typename VY>
inline constexpr bool block_gemv_dispatches_v = [] {
    if constexpr (detail::is_vulkan_block_matrix<W>::value && detail::is_vulkan_dense_vector_float<VX>::value &&
                  detail::is_vulkan_dense_vector_float<VY>::value)
        return !VY::read_only;
    else
        return false;
}();

/// y = W x on the GPU, through sblockgemv.comp, which decodes each weight
/// inside the product. The caller (mtl::mult) has checked the sizes. A y
/// over x's storage goes through a temporary.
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
    runtime::vulkan::check(mtl5_vulkan_sblock_gemv(::mtl::detail::device_block_scheme_v<typename W::scheme_type>,
                                                   A.num_rows(), A.num_cols(), A.blocks_per_row() * W::block_bytes,
                                                   hw.object, hw.offset, hx.object, hx.offset, hy.object,
                                                   hy.offset));
}

/// Whether mult(W, X, Y) for a block_matrix W runs on Vulkan (#1124): W in
/// Vulkan memory in a scheme sblockgemm.comp decodes, X and Y dense2D<float>
/// in Vulkan memory of either orientation, Y writable.
template <typename W, typename MX, typename MY>
inline constexpr bool block_gemm_dispatches_v = [] {
    if constexpr (detail::is_vulkan_block_matrix<W>::value && detail::is_vulkan_dense2D_float<MX>::value &&
                  detail::is_vulkan_dense2D_float<MY>::value)
        return !MY::read_only;
    else
        return false;
}();

/// Y = W X on the GPU, through sblockgemm.comp, which decodes tiles of W in
/// shared memory. The caller (mtl::mult) has checked the sizes. A Y over X's
/// storage goes through a temporary.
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
    const auto hy = Y.data();   // a result is contiguous, as gemm's C is
    constexpr bool y_col_major = std::is_same_v<typename MY::orientation, tag::col_major>;
    runtime::vulkan::check(mtl5_vulkan_sblock_gemm(::mtl::detail::device_block_scheme_v<typename W::scheme_type>,
                                                   A.num_rows(), static_cast<std::size_t>(X.num_cols()),
                                                   A.num_cols(), A.blocks_per_row() * W::block_bytes, hw.object,
                                                   hw.offset, x.col_major, x.object, x.offset, y_col_major ? 1 : 0,
                                                   hy.object, hy.offset));
}

/// Whether gather_rows(W, tokens, Y) runs on Vulkan (#1137): W a block_matrix
/// in Vulkan memory in a scheme the shaders decode, Y a writable
/// dense2D<float> there, of either orientation.
template <typename W, typename MY>
inline constexpr bool block_gather_dispatches_v = [] {
    if constexpr (detail::is_vulkan_block_matrix<W>::value && detail::is_vulkan_dense2D_float<MY>::value)
        return !MY::read_only;
    else
        return false;
}();

/// Y(i, :) = row tokens[i] of W, decoded, on the GPU (#1137): an embedding
/// lookup, through src/vulkan/sblockgather.comp, which decodes each weight as
/// sblockgemm.comp does. The caller (mtl::gather_rows) has checked the sizes
/// and that every token is a row of W.
template <typename W, typename MY>
void block_gather(const W& A, std::span<const std::uint32_t> tokens, MY& Y) {
    const auto hw = A.bytes().data();
    const auto hy = Y.data();   // a result is contiguous, as gemm's C is
    constexpr bool y_col_major = std::is_same_v<typename MY::orientation, tag::col_major>;
    runtime::vulkan::check(mtl5_vulkan_sblock_gather(::mtl::detail::device_block_scheme_v<typename W::scheme_type>,
                                                     A.num_rows(), A.num_cols(), A.blocks_per_row() * W::block_bytes,
                                                     hw.object, hw.offset, tokens.data(), tokens.size(), y_col_major ? 1 : 0,
                                                     hy.object, hy.offset));
}

namespace detail {
// Matrix i of a stack along X's rows (each r x c, batch of them) as the
// product uses it, transposed when t: a block of a row-major X starts i * r *
// c floats on, in rows of c; of a column-major one i * r floats on, in
// columns of batch * r.
template <typename M>
mtl5_vulkan_block stacked_block(const M& X, std::size_t i, std::size_t r, std::size_t c, std::size_t batch,
                                bool t) {
    const auto h = X.data();
    mtl5_vulkan_block x{};
    if constexpr (std::is_same_v<typename M::orientation, tag::col_major>)
        x = {h.object, h.offset + i * r * sizeof(float), 1, batch * r};
    else
        x = {h.object, h.offset + i * r * c * sizeof(float), c, 1};
    if (t) std::swap(x.rs, x.cs);
    return x;
}
} // namespace detail

/// Whether mult_strided_batched(alpha, A, B, beta, C, batch, ...) runs on
/// Vulkan (#1119): three dense2D<float> in Vulkan memory, C writable.
template <typename MA, typename MB, typename MC>
inline constexpr bool gemm_strided_batched_dispatches_v = [] {
    if constexpr (detail::is_vulkan_dense2D_float<MA>::value && detail::is_vulkan_dense2D_float<MB>::value &&
                  detail::is_vulkan_dense2D_float<MC>::value)
        return !MC::read_only;
    else
        return false;
}();

/// Whether mult_batched(alpha, A, B, beta, C, ...) runs on Vulkan (#1119),
/// for ranges of these matrix types.
template <typename MA, typename MB, typename MC>
inline constexpr bool gemm_batched_dispatches_v = gemm_strided_batched_dispatches_v<MA, MB, MC>;

/// C_i = alpha op(A_i) op(B_i) + beta C_i on the GPU, through sgemm.comp,
/// in as few submissions as the dispatch budget allows (see
/// mtl5_vulkan_sgemm_many). The caller (mtl::mult_strided_batched) has
/// checked the shapes, and that C has rows and columns. An A or B over C's
/// storage is copied first.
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
    std::vector<mtl5_vulkan_block> a, b, c;
    for (std::size_t i = 0; i < batch; ++i) {
        // Not read with alpha == 0 or k == 0, when A or B may hold no storage.
        a.push_back(reads ? detail::stacked_block(A, i, ar, ac, batch, ta) : mtl5_vulkan_block{});
        b.push_back(reads ? detail::stacked_block(B, i, br, bc, batch, tb) : mtl5_vulkan_block{});
        c.push_back(detail::stacked_block(C, i, m, n, batch, false));
    }
    runtime::vulkan::check(mtl5_vulkan_sgemm_many(batch, m, n, k, alpha, beta, a.data(), b.data(), c.data()));
}

/// C_i = alpha op(A_i) op(B_i) + beta C_i on the GPU for ranges of
/// matrices (see gemm_strided_batched). The caller (mtl::mult_batched) has
/// checked the shapes, that no two results share storage, and that C's
/// matrices have rows and columns. When a result shares storage with an
/// input, every input is copied first.
template <typename RA, typename RB, typename RC>
void gemm_batched(float alpha, const RA& A, const RB& B, float beta, RC& C, ::mtl::gemm_op op_a,
                  ::mtl::gemm_op op_b) {
    using MA = std::remove_cvref_t<std::ranges::range_value_t<RA>>;
    using MB = std::remove_cvref_t<std::ranges::range_value_t<RB>>;
    // Two results over one storage would be written twice. The caller sees
    // only the same object; here the handles show any overlap.
    for (auto i = std::ranges::begin(C); i != std::ranges::end(C); ++i)
        for (auto j = std::next(i); j != std::ranges::end(C); ++j)
            if (detail::shares_storage(*i, *j))
                throw std::invalid_argument("mtl::mult_batched: two of the results share storage");
    // alpha == 0 or an empty inner dimension reads no input: none is copied.
    const bool ta = op_a == ::mtl::gemm_op::trans, tb = op_b == ::mtl::gemm_op::trans;
    const auto& a0 = *std::ranges::begin(A);
    const std::size_t k = ta ? static_cast<std::size_t>(a0.num_rows()) : static_cast<std::size_t>(a0.num_cols());
    const bool reads = alpha != 0.0f && k != 0;
    bool overlap = false;
    for (const auto& c : C) {
        if (!reads) break;
        for (const auto& x : A) overlap = overlap || detail::shares_storage(c, x);
        for (const auto& x : B) overlap = overlap || detail::shares_storage(c, x);
        if (overlap) break;
    }
    if (overlap) {
        std::vector<detail::temporary_of_t<MA>> tA;
        std::vector<detail::temporary_of_t<MB>> tB;
        for (const auto& x : A) { tA.emplace_back(x.num_rows(), x.num_cols()); ::mtl::copy(x, tA.back()); }
        for (const auto& x : B) { tB.emplace_back(x.num_rows(), x.num_cols()); ::mtl::copy(x, tB.back()); }
        gemm_batched(alpha, tA, tB, beta, C, op_a, op_b);
        return;
    }
    const auto& c0 = *std::ranges::begin(C);
    const std::size_t m = static_cast<std::size_t>(c0.num_rows()), n = static_cast<std::size_t>(c0.num_cols());
    const auto rows = [](const auto& x) { return static_cast<std::size_t>(x.num_rows()); };
    const auto cols = [](const auto& x) { return static_cast<std::size_t>(x.num_cols()); };
    std::vector<mtl5_vulkan_block> a, b, c;
    for (const auto& x : A) a.push_back(reads ? detail::stacked_block(x, 0, rows(x), cols(x), 1, ta) : mtl5_vulkan_block{});
    for (const auto& x : B) b.push_back(reads ? detail::stacked_block(x, 0, rows(x), cols(x), 1, tb) : mtl5_vulkan_block{});
    for (const auto& x : C) c.push_back(detail::stacked_block(x, 0, m, n, 1, false));
    runtime::vulkan::check(mtl5_vulkan_sgemm_many(c.size(), m, n, k, alpha, beta, a.data(), b.data(), c.data()));
}

/// y = A * x on the GPU. A y that shares storage with A or x goes through a
/// temporary.
template <typename M, typename VIn, typename VOut>
void gemv(const M& A, const VIn& x, VOut& y) {
    if (x.size() != A.num_cols() || y.size() != A.num_rows())
        throw std::invalid_argument("mult: the operands' dimensions do not agree");
    if (detail::shares_storage(y, A) || detail::shares_storage(y, x)) {
        detail::temporary_of_t<VOut> t(y.size());   // see gemm
        gemv(A, x, t);
        ::mtl::copy(t, y);
        return;
    }
    const auto m = static_cast<std::size_t>(A.num_rows());
    const auto n = static_cast<std::size_t>(A.num_cols());
    if (m == 0) return;
    const auto hy = y.data();
    if (n == 0) {   // an empty inner dimension: y = 0
        runtime::vulkan::check(mtl5_vulkan_fill_zero(hy.object, hy.offset, m * sizeof(float)));
        return;
    }
    const auto a = detail::operand(A);
    const auto hx = x.data();
    runtime::vulkan::check(mtl5_vulkan_sgemv(a.col_major, m, n, a.object, a.offset, a.stored_rows, a.stored_cols,
                                             hx.object, hx.offset, hy.object, hy.offset));
}

/// Whether row_max, row_sum and row_sum_squares<Accumulator>(A, r) run on
/// Vulkan (#1123): a dense2D<float> and a dense_vector<float> in Vulkan
/// memory, under the default accumulator.
template <typename Accumulator, typename M, typename V>
inline constexpr bool row_reduce_dispatches_v = std::is_void_v<Accumulator> && detail::is_vulkan_dense2D_float<M>::value
                                                && detail::is_vulkan_dense_vector_float<V>::value;

/// r[i] = the reduction of row i of A, on the GPU, through
/// src/vulkan/srowreduce.comp. The caller (mtl::row_max and the row sums)
/// has checked r's size, and that a maximum's rows have columns. An r that
/// shares storage with A goes through a temporary.
template <typename M, typename V>
void row_reduce(const M& A, V& r, row_reduction kind) {
    if (detail::shares_storage(r, A)) {
        detail::temporary_of_t<V> t(r.size());   // see gemm
        row_reduce(A, t, kind);
        ::mtl::copy(t, r);
        return;
    }
    const auto m = static_cast<std::size_t>(A.num_rows());
    const auto n = static_cast<std::size_t>(A.num_cols());
    if (m == 0) return;
    const auto a  = detail::operand(A);
    const auto hr = r.data();
    runtime::vulkan::check(mtl5_vulkan_srow_reduce(static_cast<int>(kind), m, n, a.col_major, a.object, a.offset,
                                                   a.stored_rows, a.stored_cols, hr.object, hr.offset));
}

/// Whether row_softmax(X, Y) runs on Vulkan (#1120): two dense2D<float> in
/// Vulkan memory.
template <typename MX, typename MY>
inline constexpr bool row_softmax_dispatches_v =
    detail::is_vulkan_dense2D_float<MX>::value && detail::is_vulkan_dense2D_float<MY>::value;

/// Y = the softmax of each row of X, on the GPU, through
/// src/vulkan/srowsoftmax.comp; under a causal mask (masked), over row i's
/// columns j <= i + offset. The caller (mtl::row_softmax) has checked the
/// shapes. Y may be X; any other Y that shares storage with X goes through a
/// temporary.
template <typename MX, typename MY>
void row_softmax(const MX& X, MY& Y, bool masked, std::size_t offset) {
    if (!::mtl::detail::same_object(X, Y) && detail::shares_storage(Y, X)) {
        detail::temporary_of_t<MY> t(Y.num_rows(), Y.num_cols());   // see gemm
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
    runtime::vulkan::check(mtl5_vulkan_srow_softmax(m, n, masked ? 1 : 0, offset, x.col_major, x.object, x.offset,
                                                    x.stored_rows, x.stored_cols, y_col_major ? 1 : 0, hy.object,
                                                    hy.offset, y_col_major ? n : m, y_col_major ? m : n));
}

/// Whether row_layer_norm(X, gamma, beta, Y) and, with VB = VG,
/// row_rms_norm(X, gamma, Y) run on Vulkan (#1121): dense2D<float> X and Y,
/// and dense_vector<float> gamma and beta, in Vulkan memory.
template <typename MX, typename VG, typename VB, typename MY>
inline constexpr bool row_norm_dispatches_v =
    detail::is_vulkan_dense2D_float<MX>::value && detail::is_vulkan_dense2D_float<MY>::value
    && detail::is_vulkan_dense_vector_float<VG>::value && detail::is_vulkan_dense_vector_float<VB>::value;

/// Y = the layer norm (beta not null) or the RMS norm (beta null) of each
/// row of X, on the GPU, through src/vulkan/srownorm.comp. The caller
/// (mtl::row_layer_norm and mtl::row_rms_norm) has checked the sizes. Y may
/// be X; any other Y that shares storage with X, gamma or beta goes through
/// a temporary.
template <typename MX, typename VG, typename VB, typename MY>
void row_norm(const MX& X, const VG& gamma, const VB* beta, MY& Y, float eps) {
    if ((!::mtl::detail::same_object(X, Y) && detail::shares_storage(Y, X)) || detail::shares_storage(Y, gamma) ||
        (beta != nullptr && detail::shares_storage(Y, *beta))) {
        detail::temporary_of_t<MY> t(Y.num_rows(), Y.num_cols());   // see gemm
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
    runtime::vulkan::check(mtl5_vulkan_srow_norm(beta != nullptr ? 1 : 0, m, n, eps, x.col_major, x.object, x.offset,
                                                 x.stored_rows, x.stored_cols, hg.object, hg.offset, hb.object,
                                                 hb.offset, y_col_major ? 1 : 0, hy.object, hy.offset,
                                                 y_col_major ? n : m, y_col_major ? m : n));
}

namespace detail {
template <typename V>
constexpr bool epilogue_bias_v() {
    if constexpr (std::is_void_v<V>) return true;
    else return is_vulkan_dense_vector_float<V>::value;
}
template <typename R>
constexpr bool epilogue_residual_v() {
    if constexpr (std::is_void_v<R>) return true;
    else return is_vulkan_dense2D_float<R>::value;
}
} // namespace detail

/// Whether epilogue(C, b, act, R) and its parts run on Vulkan (#1122): a
/// dense2D<float> C, and b (when VB is not void) a dense_vector<float> and R
/// (when MR is not void) a dense2D<float>, in Vulkan memory.
template <typename MC, typename VB, typename MR>
inline constexpr bool epilogue_dispatches_v =
    detail::is_vulkan_dense2D_float<MC>::value && detail::epilogue_bias_v<VB>() && detail::epilogue_residual_v<MR>();

/// C = act(C + b) + R on the GPU, through src/vulkan/sepilogue.comp; b and R
/// may be null. The caller (mtl::epilogue and its parts) has checked the
/// sizes. A b or an R over C's storage, C itself included, is copied first:
/// the shader assumes its bindings do not alias.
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
    std::size_t roff = 0, r_rows = 0, r_cols = 0;
    if constexpr (!std::is_void_v<MR>)
        if (R != nullptr) {
            const auto r = detail::operand(*R);
            r_col_major = r.col_major;
            ro          = r.object;
            roff        = r.offset;
            r_rows      = r.stored_rows;
            r_cols      = r.stored_cols;
        }
    runtime::vulkan::check(mtl5_vulkan_sepilogue(m, n, static_cast<int>(act), c_col_major ? 1 : 0, hc.object,
                                                 hc.offset, c_col_major ? n : m, c_col_major ? m : n, bo, boff,
                                                 r_col_major, ro, roff, r_rows, r_cols,
                                                 rop == ::mtl::residual_op::mul ? 1 : 0, temp != nullptr ? 1 : 0,
                                                 temp != nullptr ? temp->pos0 : 0,
                                                 temp != nullptr ? temp->floor_len : 1,
                                                 temp != nullptr ? static_cast<float>(temp->scale) : 0.0f));
}

/// Whether rope(X, ...) runs on Vulkan (#1137): a dense2D<float> X, and the
/// frequency factors (when VF is not void) a dense_vector<float>, in Vulkan
/// memory.
template <typename MX, typename VF>
inline constexpr bool rope_dispatches_v = detail::is_vulkan_dense2D_float<MX>::value && detail::epilogue_bias_v<VF>();

/// Rotary position embedding over the rows of X on the GPU, through
/// src/vulkan/srope.comp; f may be null. The caller (mtl::rope)
/// has checked the sizes. Factors over X's storage are copied first.
template <typename MX, typename VF>
void rope(MX& X, const VF* f, const ::mtl::rope_params& p) {
    if constexpr (!std::is_void_v<VF>)
        if (f != nullptr && detail::shares_storage(X, *f)) {
            detail::temporary_of_t<VF> t(f->size());
            ::mtl::copy(*f, t);
            ::mtl::interface::vulkan::rope(X, static_cast<const decltype(t)*>(&t), p);   // qualified: ADL finds mtl::detail::rope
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
    runtime::vulkan::check(mtl5_vulkan_srope(m, n, x_col_major ? 1 : 0, hx.object, hx.offset, x_col_major ? m : n, fo,
                                           foff, p.head_dim, p.pos0, static_cast<float>(p.theta_scale),
                                           p.mode == ::mtl::rope_mode::neox ? 1 : 0, static_cast<float>(s.freq_scale),
                                           static_cast<float>(s.ext_factor), static_cast<float>(s.attn_factor),
                                           static_cast<float>(s.corr_low), static_cast<float>(s.corr_high)));
}

namespace detail {
/// A binary16 KV cache in Vulkan memory: a row-major dense2D<std::uint16_t>.
template <typename M>
struct is_vulkan_half_cache : std::false_type {};
template <typename P>
struct is_vulkan_half_cache<mat::dense2D<std::uint16_t, P>>
    : std::bool_constant<vulkan_space_v<::mtl::detail::memory_space_of_t<P>> && std::is_same_v<typename P::orientation, tag::row_major>> {};
} // namespace detail

/// Whether kv_append runs on Vulkan (#1137): K and V dense2D<float>, the caches
/// row-major dense2D<std::uint16_t>, all in Vulkan memory.
template <typename MK, typename MV, typename MKc, typename MVc>
inline constexpr bool kv_append_dispatches_v = detail::is_vulkan_dense2D_float<MK>::value && detail::is_vulkan_dense2D_float<MV>::value
                                               && detail::is_vulkan_half_cache<MKc>::value && detail::is_vulkan_half_cache<MVc>::value;

/// Whether causal_attention runs on Vulkan (#1137): Q and O dense2D<float>, the
/// caches row-major dense2D<std::uint16_t>, all in Vulkan memory.
template <typename MQ, typename MKc, typename MVc, typename MO>
inline constexpr bool attention_dispatches_v = detail::is_vulkan_dense2D_float<MQ>::value && detail::is_vulkan_dense2D_float<MO>::value
                                               && detail::is_vulkan_half_cache<MKc>::value && detail::is_vulkan_half_cache<MVc>::value;

/// Whether self_attention runs on Vulkan (#1148): Q, K, V and O dense2D<float>
/// in Vulkan memory, in any orientation.
template <typename MQ, typename MK, typename MV, typename MO>
inline constexpr bool self_attention_dispatches_v = detail::is_vulkan_dense2D_float<MQ>::value && detail::is_vulkan_dense2D_float<MK>::value
                                                    && detail::is_vulkan_dense2D_float<MV>::value && detail::is_vulkan_dense2D_float<MO>::value;

/// Rows pos0 .. of the caches = K and V, rounded to binary16, through MTL5's
/// kernel. The caller (mtl::kv_append) has checked the sizes, and that K has
/// rows and columns. K or V over a cache's storage is copied first.
template <typename MK, typename MV, typename MKc, typename MVc>
void kv_append(const MK& K, const MV& V, MKc& Kc, MVc& Vc, std::size_t pos0) {
    if (detail::shares_storage(Kc, Vc))
        throw std::invalid_argument("mtl::kv_append on Vulkan: the K and V caches overlap");
    if (detail::shares_storage(Kc, K) || detail::shares_storage(Kc, V) || detail::shares_storage(Vc, K)
        || detail::shares_storage(Vc, V)) {
        detail::temporary_of_t<MK> k(K.num_rows(), K.num_cols());
        detail::temporary_of_t<MV> v(V.num_rows(), V.num_cols());
        ::mtl::copy(K, k);
        ::mtl::copy(V, v);
        ::mtl::interface::vulkan::kv_append(k, v, Kc, Vc, pos0);   // qualified: ADL finds mtl::kv_append
        return;
    }
    const auto hk = K.data(), hv = V.data();
    const auto hkc = Kc.data(), hvc = Vc.data();
    runtime::vulkan::check(mtl5_vulkan_skv_append(static_cast<std::size_t>(K.num_rows()), static_cast<std::size_t>(K.num_cols()),
                                               std::is_same_v<typename MK::orientation, tag::col_major> ? 1 : 0,
                                               hk.object, hk.offset,
                                               std::is_same_v<typename MV::orientation, tag::col_major> ? 1 : 0,
                                               hv.object, hv.offset, hkc.object, hkc.offset, hvc.object, hvc.offset,
                                               pos0));
}

/// Whether pixel_shuffle(X, grid_w, s, Y) runs on Vulkan (#1148): X and Y
/// dense2D<float> in Vulkan memory.
template <typename MX, typename MY>
inline constexpr bool pixel_shuffle_dispatches_v = detail::is_vulkan_dense2D_float<MX>::value
                                                   && detail::is_vulkan_dense2D_float<MY>::value;

/// Y = the s x s patch merge of the grid of patch rows X, through MTL5's
/// shader spixelshuffle.comp. The caller (mtl::pixel_shuffle) has checked the
/// shapes, and that X has rows and columns. A Y that shares storage with X is
/// written to a temporary first.
template <typename MX, typename MY>
void pixel_shuffle(const MX& X, std::size_t grid_w, std::size_t s, MY& Y) {
    if (detail::shares_storage(Y, X)) {
        detail::temporary_of_t<MY> t(Y.num_rows(), Y.num_cols());
        ::mtl::interface::vulkan::pixel_shuffle(X, grid_w, s, t);   // qualified: ADL finds mtl::pixel_shuffle
        ::mtl::copy(t, Y);
        return;
    }
    const auto hx = X.data();
    const auto hy = Y.data();
    runtime::vulkan::check(mtl5_vulkan_spixel_shuffle(static_cast<std::size_t>(X.num_rows()),
                                                     static_cast<std::size_t>(X.num_cols()),
                                                     std::is_same_v<typename MX::orientation, tag::col_major> ? 1 : 0,
                                                     hx.object, hx.offset,
                                                     std::is_same_v<typename MY::orientation, tag::col_major> ? 1 : 0,
                                                     hy.object, hy.offset, grid_w, s));
}

/// Whether add_rows(X, T, Y) runs on Vulkan for a dense table (#1148): X, T
/// and Y dense2D<float> in Vulkan memory.
template <typename MX, typename MT, typename MY>
inline constexpr bool add_rows_dispatches_v = detail::is_vulkan_dense2D_float<MX>::value &&
                                              detail::is_vulkan_dense2D_float<MT>::value &&
                                              detail::is_vulkan_dense2D_float<MY>::value;

namespace detail {
/// Whether a result Y must go through a temporary because it shares storage
/// with operand A, other than by being A (#1148).
template <typename MY, typename A>
bool overlaps_other(const MY& Y, const A& a) {
    return static_cast<const void*>(&Y) != static_cast<const void*>(&a) && shares_storage(Y, a);
}
} // namespace detail

/// Y(i, :) = X(i, :) + T(i, :), through MTL5's shader saddrows.comp. The
/// caller (mtl::add_rows) has checked the shapes, and that X has rows and
/// columns. Y may be X or T, which runs the in-place shader on the one
/// buffer; a Y that is both, or any other Y that shares storage with them,
/// is written to a temporary first.
template <typename MX, typename MT, typename MY>
void add_rows(const MX& X, const MT& T, MY& Y) {
    const bool both = static_cast<const void*>(&Y) == static_cast<const void*>(&X) &&
                      static_cast<const void*>(&Y) == static_cast<const void*>(&T);
    if (both || detail::overlaps_other(Y, X) || detail::overlaps_other(Y, T)) {
        detail::temporary_of_t<MY> t(Y.num_rows(), Y.num_cols());
        ::mtl::interface::vulkan::add_rows(X, T, t);   // qualified: ADL finds mtl::add_rows
        ::mtl::copy(t, Y);
        return;
    }
    const auto hx = X.data();
    const auto ht = T.data();
    const auto hy = Y.data();
    runtime::vulkan::check(mtl5_vulkan_sadd_rows(
        static_cast<std::size_t>(X.num_rows()), static_cast<std::size_t>(X.num_cols()),
        std::is_same_v<typename MX::orientation, tag::col_major> ? 1 : 0, hx.object, hx.offset,
        static_cast<std::size_t>(T.num_rows()), std::is_same_v<typename MT::orientation, tag::col_major> ? 1 : 0,
        ht.object, ht.offset, std::is_same_v<typename MY::orientation, tag::col_major> ? 1 : 0, hy.object,
        hy.offset));
}

/// Whether add_rows(X, T, Y) runs on Vulkan for a block-quantized table
/// (#1148): T a block_matrix in Vulkan memory in a scheme the shaders decode,
/// X and Y dense2D<float> there.
template <typename MX, typename W, typename MY>
inline constexpr bool block_add_rows_dispatches_v = detail::is_vulkan_block_matrix<W>::value &&
                                                    detail::is_vulkan_dense2D_float<MX>::value &&
                                                    detail::is_vulkan_dense2D_float<MY>::value;

/// Y(i, :) = X(i, :) + row i of T, decoded, through sblockgather.comp built
/// with ADD_ROWS, which decodes each weight as the row gather does. The
/// caller (mtl::add_rows) has checked the shapes. Y may be X; any other Y
/// that shares storage with X or with the table's bytes is written to a
/// temporary first.
template <typename MX, typename W, typename MY>
void block_add_rows(const MX& X, const W& T, MY& Y) {
    // The table's bytes too: a row decoded after Y's writes would read them.
    if (detail::overlaps_other(Y, X) || detail::shares_storage(Y, T.bytes())) {
        detail::temporary_of_t<MY> t(Y.num_rows(), Y.num_cols());
        ::mtl::interface::vulkan::block_add_rows(X, T, t);
        ::mtl::copy(t, Y);
        return;
    }
    const auto hw = T.bytes().data();
    const auto hx = X.data();
    const auto hy = Y.data();
    runtime::vulkan::check(mtl5_vulkan_sblock_add_rows(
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
        throw std::invalid_argument("mtl::causal_attention on Vulkan: head_dim " + std::to_string(head_dim) +
                                    " exceeds the kernel's 256");
    if (detail::shares_storage(O, Q) || detail::shares_storage(O, Kc) || detail::shares_storage(O, Vc)) {
        detail::temporary_of_t<MO> t(O.num_rows(), O.num_cols());
        ::mtl::interface::vulkan::attention(Q, Kc, Vc, head_dim, pos0, scale, t);
        ::mtl::copy(t, O);
        return;
    }
    const auto hq = Q.data(), ho = O.data();
    const auto hkc = Kc.data(), hvc = Vc.data();
    const auto qc = static_cast<std::size_t>(Q.num_cols());
    runtime::vulkan::check(mtl5_vulkan_sattention(static_cast<std::size_t>(Q.num_rows()), qc / head_dim,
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
        throw std::invalid_argument("mtl::self_attention on Vulkan: head_dim " + std::to_string(head_dim) +
                                    " exceeds the kernel's 256");
    if (detail::shares_storage(O, Q) || detail::shares_storage(O, K) || detail::shares_storage(O, V)) {
        detail::temporary_of_t<MO> t(O.num_rows(), O.num_cols());
        ::mtl::interface::vulkan::self_attention(Q, K, V, head_dim, scale, t);   // qualified: ADL finds mtl::self_attention
        ::mtl::copy(t, O);
        return;
    }
    const auto hq = Q.data(), hk = K.data(), hv = V.data(), ho = O.data();
    const auto qc = static_cast<std::size_t>(Q.num_cols()), kc = static_cast<std::size_t>(K.num_cols());
    runtime::vulkan::check(mtl5_vulkan_sself_attention(
        static_cast<std::size_t>(Q.num_rows()), static_cast<std::size_t>(K.num_rows()), qc / head_dim, kc / head_dim,
        head_dim, std::is_same_v<typename MQ::orientation, tag::col_major> ? 1 : 0, hq.object, hq.offset,
        std::is_same_v<typename MK::orientation, tag::col_major> ? 1 : 0, hk.object, hk.offset,
        std::is_same_v<typename MV::orientation, tag::col_major> ? 1 : 0, hv.object, hv.offset,
        std::is_same_v<typename MO::orientation, tag::col_major> ? 1 : 0, ho.object, ho.offset, static_cast<float>(scale)));
}

/// Whether lu_factor<Accumulator>(A, pivot) and cholesky_factor<Accumulator>(A)
/// run on Vulkan: a dense2D<float> in Vulkan memory, under the default
/// accumulator.
template <typename Accumulator, typename M>
inline constexpr bool factor_dispatches_v = std::is_void_v<Accumulator> && detail::is_vulkan_dense2D_float<M>::value;

namespace detail {

/// Whether a container's elements are out of the host's reach: device memory.
template <typename T>
struct in_device_memory : std::false_type {};
template <typename V, typename P>
struct in_device_memory<mat::dense2D<V, P>>
    : std::bool_constant<!::mtl::detail::memory_space_of_t<P>::host_accessible> {};
template <typename V, typename P>
struct in_device_memory<vec::dense_vector<V, P>>
    : std::bool_constant<!::mtl::detail::memory_space_of_t<P>::host_accessible> {};

template <typename M>
inline constexpr int col_major_v = std::is_same_v<typename M::orientation, tag::col_major> ? 1 : 0;

} // namespace detail

/// Whether lu_solve<Accumulator>(F, pivot, x, b) and
/// cholesky_solve<Accumulator>(F, x, b) are handed to this backend: all three
/// in Vulkan memory, at least one of them in device memory. In shared memory
/// alone the host solves in place, through the host routines.
template <typename Accumulator, typename M, typename VX, typename VB>
inline constexpr bool solve_dispatches_v =
    factor_dispatches_v<Accumulator, M> && detail::is_vulkan_dense_vector_float<VX>::value
    && detail::is_vulkan_dense_vector_float<VB>::value
    && (detail::in_device_memory<M>::value || detail::in_device_memory<VX>::value
        || detail::in_device_memory<VB>::value);

/// The smallest orders at which lu_factor and cholesky_factor on Vulkan memory
/// run on the GPU when LAPACK is linked; below them the host factors a copy
/// with LAPACK. On the Adreno 623 the GPU did not catch up with OpenBLAS on
/// the board's four Cortex-A78C cores at any order its 128 MiB buffers allow
/// (LU 31 against 41 GFLOP/s at n = 4096, Cholesky 21 against 51; see
/// docs/architecture/vulkan-backend.md), so by default the host always
/// factors when LAPACK is linked. A program on a GPU that wins sets them to
/// the order where it does; a test sets them to 0. Without LAPACK the GPU
/// factors at every order: MTL5's generic factorizations are slower (LU 4.3
/// GFLOP/s at n = 2048 on the board, against the GPU's 17). Each is read once
/// per call.
inline std::size_t lu_gpu_min_order       = std::numeric_limits<std::size_t>::max();
inline std::size_t cholesky_gpu_min_order = std::numeric_limits<std::size_t>::max();

namespace detail {

/// The type of a host copy of a container C: C's value type, orientation,
/// index base and size type, in host memory, with heap storage and run-time
/// dimensions. Built from the parameter bundle's aliases, as temporary_of is,
/// so a bundle derived from mat::parameters or vec::parameters, which
/// dispatch admits, works too; to_host rebinds only the library's own.
template <typename C>
struct host_of;
template <typename V, typename P>
struct host_of<mat::dense2D<V, P>> {
    using type = mat::dense2D<V, mat::parameters<typename P::orientation, typename P::index_type,
                                                 mat::non_fixed::dimensions, tag::on_heap, typename P::size_type,
                                                 memory_space::host>>;
};
template <typename V, typename P>
struct host_of<vec::dense_vector<V, P>> {
    using type = vec::dense_vector<V, vec::parameters<typename P::orientation, vec::non_fixed::dimension,
                                                      tag::on_heap, typename P::size_type, memory_space::host>>;
};
template <typename C>
using host_of_t = typename host_of<C>::type;

template <typename V, typename P>
host_of_t<mat::dense2D<V, P>> on_host(const mat::dense2D<V, P>& A) {
    host_of_t<mat::dense2D<V, P>> H(A.num_rows(), A.num_cols());
    ::mtl::copy(A, H);
    return H;
}
template <typename V, typename P>
host_of_t<vec::dense_vector<V, P>> on_host(const vec::dense_vector<V, P>& x) {
    host_of_t<vec::dense_vector<V, P>> h(x.size());
    ::mtl::copy(x, h);
    return h;
}

/// The host routine on a host copy of A, written back to A.
template <typename M, typename HostFactor, typename... Args>
int factor_on_host(M& A, HostFactor&& host_factor, Args&... args) {
    auto H = on_host(A);
    const int info = host_factor(H, args...);
    ::mtl::copy(H, A);
    return info;
}

} // namespace detail

/// lu_factor for Vulkan memory: P*A = L*U, with L (unit diagonal) below the
/// diagonal of A and U on and above it. host_factor(H, pivot) is the host
/// lu_factor, for the fallback described at the top of this header.
template <typename M, typename Size, typename HostFactor>
int getrf(M& A, std::vector<Size>& pivot, HostFactor&& host_factor) {
    const auto n = static_cast<std::size_t>(A.num_rows());
    if (A.num_cols() != A.num_rows()) throw std::invalid_argument("lu_factor: the matrix is not square");
    pivot.resize(n);
    if (n == 0) return 0;
#if defined(MTL5_HAS_LAPACK)
    if (n < lu_gpu_min_order) {
        MTL5_DISPATCH_HIT(getrf_vulkan_host);
        return detail::factor_on_host(A, host_factor, pivot);
    }
#endif
    std::vector<std::uint32_t> piv(n);
    bool on_host = false;
    // The input is kept in Vulkan device memory, which always allocates: A
    // may be borrowed from a space that does not.
    const int info = ::mtl::interface::detail::factor_or_fall_back<detail::temporary_of_t<M>>(
        A,
        [&](const auto&, float* diag, int& status) {
            const auto h = A.data();
            runtime::vulkan::check(
                mtl5_vulkan_sgetrf(detail::col_major_v<M>, n, h.object, h.offset, piv.data(), diag, &status));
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

/// cholesky_factor for Vulkan memory: A = L*L^T, with L in the lower triangle
/// of A; the upper triangle is left as it was. host_factor(H) is the host
/// cholesky_factor.
template <typename M, typename HostFactor>
int potrf(M& A, HostFactor&& host_factor) {
    const auto n = static_cast<std::size_t>(A.num_rows());
    if (A.num_cols() != A.num_rows()) throw std::invalid_argument("cholesky_factor: the matrix is not square");
    if (n == 0) return 0;
#if defined(MTL5_HAS_LAPACK)
    if (n < cholesky_gpu_min_order) {
        MTL5_DISPATCH_HIT(potrf_vulkan_host);
        return detail::factor_on_host(A, host_factor);
    }
#endif
    return ::mtl::interface::detail::factor_or_fall_back<detail::temporary_of_t<M>>(
        A,
        [&](const auto& src, float* diag, int& status) {
            // src is the input, from which the upper triangle is restored.
            const auto h = A.data();
            const auto u = src.data();
            runtime::vulkan::check(mtl5_vulkan_spotrf(detail::col_major_v<M>, n, h.object, h.offset, u.object,
                                                      u.offset, diag, &status));
        },
        [](float d) { return !(d > 0.0f); },   // the host's test: a NaN fails it too
        [&](auto& H) { return host_factor(H); });
}

/// lu_solve with an operand in Vulkan device memory: host_solve(H, pivot, x,
/// b), the host lu_solve, on host copies of F and b, and x copied back.
template <typename M, typename Size, typename VX, typename VB, typename HostSolve>
void getrs(const M& F, const std::vector<Size>& pivot, VX& x, const VB& b, HostSolve&& host_solve) {
    const auto n = static_cast<std::size_t>(F.num_rows());
    if (F.num_cols() != F.num_rows()) throw std::invalid_argument("lu_solve: the factor is not square");
    if (pivot.size() != n || x.size() != n || b.size() != n)
        throw std::invalid_argument("lu_solve: the factor, pivots and vectors differ in size");
    if (n == 0) return;
    for (std::size_t i = 0; i < n; ++i)
        if (static_cast<std::size_t>(pivot[i]) >= n) throw std::invalid_argument("lu_solve: a pivot is out of range");
    const auto H  = detail::on_host(F);
    const auto hb = detail::on_host(b);
    detail::host_of_t<VX> hx(n);   // x's orientation, which copy needs; b's may differ
    host_solve(H, pivot, hx, hb);
    ::mtl::copy(hx, x);
}

/// cholesky_solve with an operand in Vulkan device memory, on the host as
/// getrs is.
template <typename M, typename VX, typename VB, typename HostSolve>
void potrs(const M& F, VX& x, const VB& b, HostSolve&& host_solve) {
    const auto n = static_cast<std::size_t>(F.num_rows());
    if (F.num_cols() != F.num_rows()) throw std::invalid_argument("cholesky_solve: the factor is not square");
    if (x.size() != n || b.size() != n)
        throw std::invalid_argument("cholesky_solve: the factor and vectors differ in size");
    if (n == 0) return;
    const auto H  = detail::on_host(F);
    const auto hb = detail::on_host(b);
    detail::host_of_t<VX> hx(n);
    host_solve(H, hx, hb);
    ::mtl::copy(hx, x);
}

} // namespace mtl::interface::vulkan

#endif // MTL5_HAS_VULKAN
