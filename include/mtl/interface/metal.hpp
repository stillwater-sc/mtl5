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
//     memory, through MPSMatrixVectorMultiplication.
//
// Apple GPUs have no FP64, so supports<double> is false and double operands
// never reach MPS. A double container in shared Metal memory takes the host
// path, as host-accessible memory does; one in device memory cannot be
// touched by the host, so an operation on it does not compile. Copy it to the
// host (to_host) or convert it to float first.
#if defined(MTL5_HAS_METAL)

#include <cstddef>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <mtl/mat/dense2D.hpp>
#include <mtl/memory/copy.hpp>
#include <mtl/memory/memory_space.hpp>
#include <mtl/memory/runtime.hpp>
#include <mtl/tag/orientation.hpp>
#include <mtl/vec/dense_vector.hpp>

extern "C" {
const char* mtl5_metal_last_error();
int         mtl5_metal_available();
const char* mtl5_metal_device_name();
void*       mtl5_metal_alloc(std::size_t bytes, int shared);
void        mtl5_metal_free(void* buf);
void*       mtl5_metal_contents(const void* buf);
int         mtl5_metal_copy_to_buffer(void* dst, std::size_t dst_off, const void* src, std::size_t bytes);
int         mtl5_metal_copy_from_buffer(void* dst, const void* src, std::size_t src_off, std::size_t bytes);
int         mtl5_metal_copy_buffer(void* dst, std::size_t dst_off, const void* src, std::size_t src_off,
                                   std::size_t bytes);
int         mtl5_metal_fill_zero(void* buf, std::size_t off, std::size_t bytes);
int         mtl5_metal_sgemm(int trans_a, int trans_b, std::size_t m, std::size_t n, std::size_t k,
                             const void* a, std::size_t a_off, std::size_t a_rows, std::size_t a_cols,
                             const void* b, std::size_t b_off, std::size_t b_rows, std::size_t b_cols,
                             void* c, std::size_t c_off);
int         mtl5_metal_sgemv(int trans_a, std::size_t m, std::size_t n,
                             const void* a, std::size_t a_off, std::size_t a_rows, std::size_t a_cols,
                             const void* x, std::size_t x_off, void* y, std::size_t y_off);
}

namespace mtl::runtime {

/// Metal: Apple GPUs (#1021). See the top of this header.
struct metal {
    static constexpr const char* name = "metal";

    /// Only float: Apple GPUs have no FP64.
    template <typename T> static constexpr bool supports = std::is_same_v<T, float>;

    /// An MTLBuffer (opaque, owned by the allocation that made it) and a byte
    /// offset into it. A value-initialized handle names no storage.
    template <typename T>
    struct buffer {
        void*       object = nullptr;
        std::size_t offset = 0;   // in bytes
        friend bool operator==(const buffer&, const buffer&) = default;
    };
    template <typename T> using device_handle = buffer<T>;
    template <typename T> using shared_handle = buffer<T>;

    /// Whether Metal can run here: a device that MPS supports.
    static bool available() { return mtl5_metal_available() != 0; }
    static const char* device_name() { return mtl5_metal_device_name(); }

    template <typename T>
    static buffer<T> offset(buffer<T> h, std::size_t i) { return {h.object, h.offset + i * sizeof(T)}; }

    /// The host address of a shared buffer's element; nullptr for private
    /// storage, which the host cannot address.
    template <typename T>
    static T* address(buffer<T> h) {
        auto* base = static_cast<unsigned char*>(mtl5_metal_contents(h.object));
        return base == nullptr ? nullptr : reinterpret_cast<T*>(base + h.offset);
    }

    template <typename T>
    static bool overlaps(buffer<T> a, buffer<T> b, std::size_t bytes) {
        return a.object == b.object && a.offset < b.offset + bytes && b.offset < a.offset + bytes;
    }

    template <typename T> [[nodiscard]] static buffer<T> allocate_device(std::size_t n) { return allocate<T>(n, 0); }
    template <typename T> static void deallocate_device(buffer<T> h, std::size_t) noexcept { mtl5_metal_free(h.object); }
    template <typename T> [[nodiscard]] static buffer<T> allocate_shared(std::size_t n) { return allocate<T>(n, 1); }
    template <typename T> static void deallocate_shared(buffer<T> h, std::size_t) noexcept { mtl5_metal_free(h.object); }

    /// Host to host: DeviceRuntime requires it; mtl::copy uses memmove there.
    static void copy_bytes(void* dst, const void* src, std::size_t bytes) { std::memmove(dst, src, bytes); }
    template <typename T>
    static void copy_bytes(buffer<T> dst, const void* src, std::size_t bytes) {
        check(mtl5_metal_copy_to_buffer(dst.object, dst.offset, src, bytes));
    }
    template <typename T>
    static void copy_bytes(void* dst, buffer<T> src, std::size_t bytes) {
        check(mtl5_metal_copy_from_buffer(dst, src.object, src.offset, bytes));
    }
    template <typename T>
    static void copy_bytes(buffer<T> dst, buffer<T> src, std::size_t bytes) {
        check(mtl5_metal_copy_buffer(dst.object, dst.offset, src.object, src.offset, bytes));
    }

    /// Throws std::runtime_error with the Metal layer's message for a nonzero code.
    static void check(int rc) {
        if (rc != 0) throw std::runtime_error(std::string("runtime::metal: ") + mtl5_metal_last_error());
    }

private:
    template <typename T>
    static buffer<T> allocate(std::size_t n, int shared) {
        if (n == 0) return {};
        if (n > static_cast<std::size_t>(-1) / sizeof(T)) throw std::bad_alloc();
        void* b = mtl5_metal_alloc(n * sizeof(T), shared);
        if (b == nullptr) throw std::bad_alloc();
        return {b, 0};
    }
};

} // namespace mtl::runtime

namespace mtl::interface::metal {

namespace detail {

template <typename M>
struct is_metal_dense2D_float : std::false_type {};
template <typename P>
struct is_metal_dense2D_float<mat::dense2D<float, P>>
    : std::bool_constant<std::is_same_v<
          ::mtl::detail::runtime_of_space_t<::mtl::detail::memory_space_of_t<P>>, runtime::metal>> {};

template <typename V>
struct is_metal_dense_vector_float : std::false_type {};
template <typename P>
struct is_metal_dense_vector_float<vec::dense_vector<float, P>>
    : std::bool_constant<std::is_same_v<
          ::mtl::detail::runtime_of_space_t<::mtl::detail::memory_space_of_t<P>>, runtime::metal>> {};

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
    if (detail::shares_storage(C, A) || detail::shares_storage(C, B)) {
        MC t(C.num_rows(), C.num_cols());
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

} // namespace mtl::interface::metal

#endif // MTL5_HAS_METAL
