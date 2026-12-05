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
// Factorizations do not run on Vulkan yet: lu_factor and cholesky_factor on
// shared Vulkan memory take the host path, as host-accessible memory does, and
// on device memory they do not compile.
//
// The shaders compute in float, so supports<double> is false and double
// operands never reach them. A double container in shared Vulkan memory takes
// the host path; one in device memory cannot be touched by the host, so an
// operation on it does not compile. Copy it to the host (to_host) or convert
// it to float first.
#if defined(MTL5_HAS_VULKAN)

#include <cstddef>
#include <stdexcept>
#include <type_traits>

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
    const std::size_t a_bytes = static_cast<std::size_t>(a.size()) * sizeof(float);
    const std::size_t b_bytes = static_cast<std::size_t>(b.size()) * sizeof(float);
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

} // namespace mtl::interface::vulkan

#endif // MTL5_HAS_VULKAN
