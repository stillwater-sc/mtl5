#pragma once
// MTL5 -- the HIP backend: AMD GPUs through rocBLAS and rocSOLVER (#1019)
//
// Enabled by -DMTL5_WITH_HIP=ON, which finds ROCm's hip, rocblas and
// rocsolver packages and defines MTL5_HAS_HIP for code that links MTL5::hip.
// The backend is header-only C++ over the C APIs of the HIP runtime,
// rocBLAS and rocSOLVER: the host compiler builds it, and no hipcc is
// involved. Without it this header declares nothing.
//
// runtime::hip (hip_runtime.hpp) names its memory by pointers:
//   - memory_space::device<runtime::hip>: hipMalloc;
//   - memory_space::shared<runtime::hip>: hipMallocManaged;
//   - memory_space::pinned<runtime::hip>: hipHostMalloc. Pinned memory is
//     host memory, so an operand there stays on the host path.
//
// Operations (phase 1, synchronous), for float and double operands all in
// HIP device or shared memory, of one value type, in any mix of
// orientations:
//   - mult(A, B, C) through rocblas_<t>gemm, and mult(A, x, y) through
//     rocblas_<t>gemv;
//   - lu_factor and lu_solve through rocsolver_<t>getrf and <t>getrs;
//   - cholesky_factor and cholesky_solve through rocsolver_<t>potrf and
//     <t>potrs;
//   - row_max, row_sum and row_sum_squares, through MTL5's own kernel,
//     compiled by hipRTC at first use (hip_rtc.hpp, #1123).
//
// rocBLAS and rocSOLVER read column-major storage, as cuBLAS and cuSOLVER do,
// and the backend maps orientations as the CUDA backend does (cuda.hpp): a
// row-major matrix is its stored transpose, a row-major C is computed as
// C^T = B^T A^T, a row-major LU is transposed into column-major scratch
// (rocblas_<t>geam) and back, and a row-major Cholesky is the upper factor of
// its stored transpose. A factorization falls back to the host routine as
// described in device_fallback.hpp, so its return code and factor are the
// host's.
#if defined(MTL5_HAS_HIP)

#include <limits>
#include <cstddef>
#include <cstdint>
#include <span>
#include <functional>
#include <iterator>
#include <ranges>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <mtl/interface/hip_runtime.hpp>   // defines the HIP platform before the HIP headers

#include <hip/hip_runtime_api.h>
#include <rocblas/rocblas.h>
#include <rocsolver/rocsolver.h>

#include <mtl/detail/pivot_test.hpp>
#include <mtl/detail/row_reduction.hpp>
#include <mtl/detail/activation.hpp>
#include <mtl/detail/device_block_schemes.hpp>
#include <mtl/detail/gemm_op.hpp>
#include <mtl/detail/same_object.hpp>
#include <mtl/interface/hip_rtc.hpp>
#include <mtl/interface/device_fallback.hpp>
#include <mtl/interface/device_row_split.hpp>
#include <mtl/mat/block_matrix.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/memory/copy.hpp>
#include <mtl/memory/memory_space.hpp>
#include <mtl/memory/runtime.hpp>
#include <mtl/tag/orientation.hpp>
#include <mtl/vec/dense_vector.hpp>

namespace mtl::interface::hip {

namespace detail {

/// HIP memory the GPU can read: device or shared. pinned<hip> is host
/// memory, which stays on the host path.
template <typename S>
inline constexpr bool hip_space_v =
    std::is_same_v<::mtl::detail::runtime_of_space_t<S>, runtime::hip> && static_cast<bool>(S::device_accessible);

template <typename T>
inline constexpr bool blas_type_v = std::is_same_v<T, float> || std::is_same_v<T, double>;

template <typename M>
struct is_hip_dense2D : std::false_type {};
template <typename T, typename P>
struct is_hip_dense2D<mat::dense2D<T, P>>
    : std::bool_constant<blas_type_v<T> && hip_space_v<::mtl::detail::memory_space_of_t<P>>> {};

template <typename V>
struct is_hip_dense_vector : std::false_type {};
template <typename T, typename P>
struct is_hip_dense_vector<vec::dense_vector<T, P>>
    : std::bool_constant<blas_type_v<T> && hip_space_v<::mtl::detail::memory_space_of_t<P>>> {};

template <typename A, typename B>
inline constexpr bool same_value_v = std::is_same_v<typename A::value_type, typename B::value_type>;

template <typename M>
inline constexpr bool row_major_v = std::is_same_v<typename M::orientation, tag::row_major>;

/// Throws for a failed call. rocblas_status_perf_degraded is not a failure:
/// the call completed, on a slower kernel (for one, when rocBLAS could not get
/// its preferred workspace).
inline void check_lib(rocblas_status s, const char* what) {
    if (s != rocblas_status_success && s != rocblas_status_perf_degraded)
        throw std::runtime_error(std::string("runtime::hip: ") + what + ": " + rocblas_status_to_string(s));
}

/// Wait for the device and surface an error from the work before it. Inside
/// a stream's scope (#1136) the work stays enqueued: only an error already
/// reported is surfaced, and stream::wait() reports the work's own.
inline void finish(const char* what) {
    if (runtime::hip::current_stream() != nullptr) {
        runtime::hip::check(hipPeekAtLastError(), what);
        return;
    }
    runtime::hip::check(hipDeviceSynchronize(), what);
}

/// rocBLAS handles per thread and per device, created on first use; rocSOLVER
/// takes the same handle. A handle belongs to the device that was current
/// when it was created, and must not be shared between threads that use it
/// at once, so each thread keeps one for each device it has used.
struct library_handles {
    struct entry {
        int            device = 0;
        rocblas_handle handle = nullptr;
    };
    std::vector<entry> entries;
    library_handles() = default;
    library_handles(const library_handles&) = delete;
    library_handles& operator=(const library_handles&) = delete;
    ~library_handles() {
        int current = 0;
        const bool restore = hipGetDevice(&current) == hipSuccess;
        for (auto& e : entries) {
            (void)hipSetDevice(e.device);   // a handle is destroyed on its device
            if (e.handle != nullptr) (void)rocblas_destroy_handle(e.handle);
        }
        if (restore) (void)hipSetDevice(current);
        (void)hipGetLastError();
    }
};

/// Destroys a stream's handle (#1136), from its destructor.
inline void release_stream_libraries(runtime::hip::stream_state& st) noexcept {
    if (st.blas != nullptr) (void)rocblas_destroy_handle(static_cast<rocblas_handle>(st.blas));
    st.blas = nullptr;
}

/// The calling thread's handle for the current device, on the null stream;
/// inside a stream's scope (#1136), the stream's own, on it. A handle never
/// changes streams: rocBLAS requires the old stream to be idle first, as one
/// moved while work is pending would share its workspace with the next.
inline rocblas_handle handle() {
    if (runtime::hip::stream_state* st = runtime::hip::enqueue_target()) {
        if (st->blas == nullptr) {
            rocblas_handle r = nullptr;
            check_lib(rocblas_create_handle(&r), "rocblas_create_handle");
            st->blas              = r;
            st->release_libraries = &release_stream_libraries;
            check_lib(rocblas_set_stream(r, st->handle), "rocblas_set_stream");
        }
        return static_cast<rocblas_handle>(st->blas);
    }
    thread_local library_handles h;
    int d = 0;
    runtime::hip::check(hipGetDevice(&d), "hipGetDevice");
    rocblas_handle found = nullptr;
    for (auto& e : h.entries)
        if (e.device == d && e.handle != nullptr) {
            found = e.handle;
            break;
        }
    if (found == nullptr) {
        // The entry first, so a handle once created is always owned by the cache.
        if (h.entries.empty() || h.entries.back().device != d || h.entries.back().handle != nullptr)
            h.entries.push_back({d, nullptr});
        check_lib(rocblas_create_handle(&h.entries.back().handle), "rocblas_create_handle");
        found = h.entries.back().handle;
    }
    return found;
}

/// Runs kernel name on a grid of blocks of row_reduce_threads threads: the
/// launch function of device_row_split.hpp.
inline void launch_rows(const char* name, unsigned grid, void** args) {
    runtime::hip::check(hipModuleLaunchKernel(kernel(name), grid, 1, 1, interface::detail::row_reduce_threads, 1, 1, 0,
                                              runtime::hip::current_stream(), args, nullptr),
                        name);
}

/// Device scratch of n elements, freed on scope exit.
template <typename T>
struct scratch {
    T* p = nullptr;
    explicit scratch(std::size_t n) {
        if (n != 0) runtime::hip::check(hipMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)), "scratch");
    }
    scratch(const scratch&) = delete;
    scratch& operator=(const scratch&) = delete;
    ~scratch() {
        runtime::hip::release(p);
    }
};

/// A dimension as the libraries take it: a rocblas_int.
inline rocblas_int to_int(std::size_t n, const char* what) {
    if (n > static_cast<std::size_t>(std::numeric_limits<rocblas_int>::max()))
        throw std::length_error(std::string(what) + ": rocBLAS and rocSOLVER take dimensions as rocblas_int");
    return static_cast<rocblas_int>(n);
}

// The libraries' entry points by value type. rocSOLVER takes the factor of a
// solve as non-const; it does not write it.
inline rocblas_status gemm(rocblas_handle h, rocblas_operation ta, rocblas_operation tb, rocblas_int m, rocblas_int n,
                           rocblas_int k, const float* al, const float* A, rocblas_int lda, const float* B,
                           rocblas_int ldb, const float* be, float* C, rocblas_int ldc) {
    return rocblas_sgemm(h, ta, tb, m, n, k, al, A, lda, B, ldb, be, C, ldc);
}
inline rocblas_status gemm(rocblas_handle h, rocblas_operation ta, rocblas_operation tb, rocblas_int m, rocblas_int n,
                           rocblas_int k, const double* al, const double* A, rocblas_int lda, const double* B,
                           rocblas_int ldb, const double* be, double* C, rocblas_int ldc) {
    return rocblas_dgemm(h, ta, tb, m, n, k, al, A, lda, B, ldb, be, C, ldc);
}
inline rocblas_status gemm_strided_batched(rocblas_handle h, rocblas_operation ta, rocblas_operation tb, rocblas_int m, rocblas_int n,
                                           rocblas_int k, const float* al, const float* A, rocblas_int lda, rocblas_stride sa,
                                           const float* B, rocblas_int ldb, rocblas_stride sb, const float* be, float* C, rocblas_int ldc,
                                           rocblas_stride sc, rocblas_int batch) {
    return rocblas_sgemm_strided_batched(h, ta, tb, m, n, k, al, A, lda, sa, B, ldb, sb, be, C, ldc, sc, batch);
}
inline rocblas_status gemm_strided_batched(rocblas_handle h, rocblas_operation ta, rocblas_operation tb, rocblas_int m, rocblas_int n,
                                           rocblas_int k, const double* al, const double* A, rocblas_int lda, rocblas_stride sa,
                                           const double* B, rocblas_int ldb, rocblas_stride sb, const double* be, double* C,
                                           rocblas_int ldc, rocblas_stride sc, rocblas_int batch) {
    return rocblas_dgemm_strided_batched(h, ta, tb, m, n, k, al, A, lda, sa, B, ldb, sb, be, C, ldc, sc, batch);
}
inline rocblas_status gemm_batched(rocblas_handle h, rocblas_operation ta, rocblas_operation tb, rocblas_int m, rocblas_int n, rocblas_int k,
                                   const float* al, const float* const* A, rocblas_int lda, const float* const* B, rocblas_int ldb,
                                   const float* be, float* const* C, rocblas_int ldc, rocblas_int batch) {
    return rocblas_sgemm_batched(h, ta, tb, m, n, k, al, A, lda, B, ldb, be, C, ldc, batch);
}
inline rocblas_status gemm_batched(rocblas_handle h, rocblas_operation ta, rocblas_operation tb, rocblas_int m, rocblas_int n, rocblas_int k,
                                   const double* al, const double* const* A, rocblas_int lda, const double* const* B, rocblas_int ldb,
                                   const double* be, double* const* C, rocblas_int ldc, rocblas_int batch) {
    return rocblas_dgemm_batched(h, ta, tb, m, n, k, al, A, lda, B, ldb, be, C, ldc, batch);
}
inline rocblas_status scal(rocblas_handle h, rocblas_int n, const float* al, float* x) { return rocblas_sscal(h, n, al, x, 1); }
inline rocblas_status scal(rocblas_handle h, rocblas_int n, const double* al, double* x) { return rocblas_dscal(h, n, al, x, 1); }
inline rocblas_status gemv(rocblas_handle h, rocblas_operation t, rocblas_int m, rocblas_int n, const float* al,
                           const float* A, rocblas_int lda, const float* x, const float* be, float* y) {
    return rocblas_sgemv(h, t, m, n, al, A, lda, x, 1, be, y, 1);
}
inline rocblas_status gemv(rocblas_handle h, rocblas_operation t, rocblas_int m, rocblas_int n, const double* al,
                           const double* A, rocblas_int lda, const double* x, const double* be, double* y) {
    return rocblas_dgemv(h, t, m, n, al, A, lda, x, 1, be, y, 1);
}
/// C (n x n, column-major) = A^T, for a column-major n x n A.
inline rocblas_status transpose(rocblas_handle h, rocblas_int n, const float* A, float* C) {
    const float one = 1.0f, zero = 0.0f;
    return rocblas_sgeam(h, rocblas_operation_transpose, rocblas_operation_none, n, n, &one, A, n, &zero, A, n, C, n);
}
inline rocblas_status transpose(rocblas_handle h, rocblas_int n, const double* A, double* C) {
    const double one = 1.0, zero = 0.0;
    return rocblas_dgeam(h, rocblas_operation_transpose, rocblas_operation_none, n, n, &one, A, n, &zero, A, n, C, n);
}
inline rocblas_status getrf(rocblas_handle h, rocblas_int n, float* A, rocblas_int* ipiv, rocblas_int* info) {
    return rocsolver_sgetrf(h, n, n, A, n, ipiv, info);
}
inline rocblas_status getrf(rocblas_handle h, rocblas_int n, double* A, rocblas_int* ipiv, rocblas_int* info) {
    return rocsolver_dgetrf(h, n, n, A, n, ipiv, info);
}
inline rocblas_status getrs(rocblas_handle h, rocblas_int n, const float* A, const rocblas_int* ipiv, float* B) {
    return rocsolver_sgetrs(h, rocblas_operation_none, n, 1, const_cast<float*>(A), n, ipiv, B, n);
}
inline rocblas_status getrs(rocblas_handle h, rocblas_int n, const double* A, const rocblas_int* ipiv, double* B) {
    return rocsolver_dgetrs(h, rocblas_operation_none, n, 1, const_cast<double*>(A), n, ipiv, B, n);
}
inline rocblas_status potrf(rocblas_handle h, rocblas_fill u, rocblas_int n, float* A, rocblas_int* info) {
    return rocsolver_spotrf(h, u, n, A, n, info);
}
inline rocblas_status potrf(rocblas_handle h, rocblas_fill u, rocblas_int n, double* A, rocblas_int* info) {
    return rocsolver_dpotrf(h, u, n, A, n, info);
}
inline rocblas_status potrs(rocblas_handle h, rocblas_fill u, rocblas_int n, const float* A, float* B) {
    return rocsolver_spotrs(h, u, n, 1, const_cast<float*>(A), n, B, n);
}
inline rocblas_status potrs(rocblas_handle h, rocblas_fill u, rocblas_int n, const double* A, double* B) {
    return rocsolver_dpotrs(h, u, n, 1, const_cast<double*>(A), n, B, n);
}

/// Whether two containers' elements share bytes. HIP's unified virtual
/// addressing makes every pointer unique across the host and the devices, so
/// pointers of different kinds compare meaningfully.
template <typename X, typename Y>
bool shares_storage(const X& a, const Y& b) {
    const auto* pa = reinterpret_cast<const unsigned char*>(a.data());
    const auto* pb = reinterpret_cast<const unsigned char*>(b.data());
    const std::size_t na = static_cast<std::size_t>(a.size()) * sizeof(typename X::value_type);
    const std::size_t nb = static_cast<std::size_t>(b.size()) * sizeof(typename Y::value_type);
    if (pa == nullptr || pb == nullptr || na == 0 || nb == 0) return false;
    const std::less<const unsigned char*> before;
    return before(pa, pb + nb) && before(pb, pa + na);
}

/// Copies bytes of pageable host memory, such as a local vector's, to the
/// device, and has read them when it returns: on the null stream as
/// hipMemcpy does, or inside a stream's scope (#1136) on the stream, which
/// is then waited for, since an asynchronous copy from pageable memory may
/// read it after the call.
inline void upload(void* dst, const void* src, std::size_t bytes, const char* what) {
    const hipStream_t s = runtime::hip::current_stream();
    runtime::hip::check(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, s), what);
    if (s != nullptr) runtime::hip::check(hipStreamSynchronize(s), what);
}

template <typename T>
void read_back(T* dst, const T* src, std::size_t n, const char* what) {
    runtime::hip::check(hipMemcpy(dst, src, n * sizeof(T), hipMemcpyDefault), what);
}

/// The n diagonal entries of the n x n matrix at a, in either orientation.
template <typename T>
void read_diagonal(T* diag, const T* a, std::size_t n, const char* what) {
    runtime::hip::check(hipMemcpy2D(diag, sizeof(T), a, (n + 1) * sizeof(T), sizeof(T), n, hipMemcpyDefault), what);
}


/// The type of a temporary for result M: M's element type, orientation, index
/// base and size type, in hip's own device memory, which allocates. M's own
/// space may describe a caller's storage only (#1121), as in vulkan.hpp.
template <typename M>
struct temporary_of;
template <typename V, typename P>
struct temporary_of<mat::dense2D<V, P>> {
    using type = mat::dense2D<V, mat::parameters<typename P::orientation, typename P::index_type,
                                                 mat::non_fixed::dimensions, tag::on_heap, typename P::size_type,
                                                 memory_space::device<runtime::hip>>>;
};
template <typename V, typename P>
struct temporary_of<vec::dense_vector<V, P>> {
    using type = vec::dense_vector<V, vec::parameters<typename P::orientation, vec::non_fixed::dimension,
                                                      tag::on_heap, typename P::size_type,
                                                      memory_space::device<runtime::hip>>>;
};
template <typename M>
using temporary_of_t = typename temporary_of<M>::type;

} // namespace detail

/// Whether mult<Accumulator>(A, B, C) runs on HIP: dense2D<float> or
/// dense2D<double> operands of one value type, all in HIP memory, under the
/// default accumulator.
template <typename Accumulator, typename MA, typename MB, typename MC>
inline constexpr bool gemm_dispatches_v = [] {
    if constexpr (std::is_void_v<Accumulator> && detail::is_hip_dense2D<MA>::value
                  && detail::is_hip_dense2D<MB>::value && detail::is_hip_dense2D<MC>::value)
        return detail::same_value_v<MA, MB> && detail::same_value_v<MA, MC>;
    else
        return false;
}();

/// Whether mult<Accumulator>(A, x, y) runs on HIP.
template <typename Accumulator, typename M, typename VIn, typename VOut>
inline constexpr bool gemv_dispatches_v = [] {
    if constexpr (std::is_void_v<Accumulator> && detail::is_hip_dense2D<M>::value
                  && detail::is_hip_dense_vector<VIn>::value && detail::is_hip_dense_vector<VOut>::value)
        return detail::same_value_v<M, VIn> && detail::same_value_v<M, VOut>;
    else
        return false;
}();

/// Whether lu_factor<Accumulator>(A, pivot) and cholesky_factor<Accumulator>(A)
/// run on HIP.
template <typename Accumulator, typename M>
inline constexpr bool factor_dispatches_v = std::is_void_v<Accumulator> && detail::is_hip_dense2D<M>::value;

/// Whether lu_solve<Accumulator>(F, pivot, x, b) and
/// cholesky_solve<Accumulator>(F, x, b) run on HIP.
template <typename Accumulator, typename M, typename VX, typename VB>
inline constexpr bool solve_dispatches_v = [] {
    if constexpr (factor_dispatches_v<Accumulator, M> && detail::is_hip_dense_vector<VX>::value
                  && detail::is_hip_dense_vector<VB>::value)
        return detail::same_value_v<M, VX> && detail::same_value_v<M, VB>;
    else
        return false;
}();

/// C = A * B on the GPU. A C that shares storage with A or B is computed
/// through a temporary, as the host kernels do.
template <typename MA, typename MB, typename MC>
void gemm(const MA& A, const MB& B, MC& C) {
    // Checked in every build: the library takes its sizes and leading
    // dimensions from these, and a mismatch would reach past an allocation.
    if (B.num_rows() != A.num_cols() || A.num_rows() != C.num_rows() || B.num_cols() != C.num_cols())
        throw std::invalid_argument("mult: the operands' dimensions do not agree");
    using T = typename MC::value_type;
    if (detail::shares_storage(C, A) || detail::shares_storage(C, B)) {
        detail::temporary_of_t<MC> t(C.num_rows(), C.num_cols());
        gemm(A, B, t);
        ::mtl::copy(t, C);
        return;
    }
    const auto ms = static_cast<std::size_t>(C.num_rows());
    const auto ns = static_cast<std::size_t>(C.num_cols());
    const auto ks = static_cast<std::size_t>(A.num_cols());
    if (ms == 0 || ns == 0) return;
    if (ks == 0) {   // an empty inner dimension: C = 0
        runtime::hip::zero_bytes(C.data(), ms * ns * sizeof(T), "mult");
        detail::finish("mult");
        return;
    }
    const auto m = detail::to_int(ms, "mult"), n = detail::to_int(ns, "mult"), k = detail::to_int(ks, "mult");
    const T one = T(1), zero = T(0);
    constexpr bool a_row = detail::row_major_v<MA>, b_row = detail::row_major_v<MB>;
    constexpr rocblas_operation N = rocblas_operation_none, Tr = rocblas_operation_transpose;
    if constexpr (!detail::row_major_v<MC>) {
        // C (m x n) = op(A) op(B): a row-major operand is its stored
        // transpose, so it is used transposed.
        detail::check_lib(detail::gemm(detail::handle(), a_row ? Tr : N, b_row ? Tr : N, m, n, k, &one, A.data(),
                                       a_row ? k : m, B.data(), b_row ? n : k, &zero, C.data(), m),
                          "rocblas gemm");
    } else {
        // A row-major C is stored as C^T (n x m) = B^T A^T: a column-major
        // operand is now the one used transposed.
        detail::check_lib(detail::gemm(detail::handle(), b_row ? N : Tr, a_row ? N : Tr, n, m, k, &one, B.data(),
                                       b_row ? n : k, A.data(), a_row ? k : m, &zero, C.data(), n),
                          "rocblas gemm");
    }
    detail::finish("mult");
}

namespace detail {
// One operand of a batched gemm as the column-major library sees it: op(X_i)
// = op(buffer_i), with buffer_i's leading dimension and the step from
// buffer_i to buffer_i+1. X holds its batch stacked along its rows, each X_i
// r x c; t says whether the product uses X_i transposed.
struct batch_operand {
    rocblas_operation op;
    std::size_t       ld, stride;
};
template <typename M>
batch_operand strided_operand(std::size_t r, std::size_t c, std::size_t batch, bool t) {
    constexpr rocblas_operation N = rocblas_operation_none, Tr = rocblas_operation_transpose;
    if constexpr (row_major_v<M>)   // X_i is contiguous; read column-major it is X_i^T
        return {t ? N : Tr, c, r * c};
    else                            // X_i starts r rows on, in columns of batch * r
        return {t ? Tr : N, batch * r, r};
}
inline rocblas_operation flip(rocblas_operation op) { return op == rocblas_operation_none ? rocblas_operation_transpose : rocblas_operation_none; }

// Device memory for the batched call's pointer arrays, freed on every path.
struct device_array {
    void* p = nullptr;
    explicit device_array(std::size_t bytes) { runtime::hip::check(hipMalloc(&p, bytes), "mult_batched"); }
    ~device_array() { runtime::hip::release(p); }
    device_array(const device_array&)            = delete;
    device_array& operator=(const device_array&) = delete;
};
} // namespace detail

/// Whether mult_strided_batched(alpha, A, B, beta, C, batch, ...) runs on
/// CUDA (#1119): three dense2D of one value type in HIP memory, C writable.
template <typename MA, typename MB, typename MC>
inline constexpr bool gemm_strided_batched_dispatches_v = [] {
    if constexpr (detail::is_hip_dense2D<MA>::value && detail::is_hip_dense2D<MB>::value &&
                  detail::is_hip_dense2D<MC>::value)
        return detail::same_value_v<MA, MB> && detail::same_value_v<MA, MC> && !MC::read_only;
    else
        return false;
}();

/// Whether mult_batched(alpha, A, B, beta, C, ...) runs on HIP (#1119),
/// for ranges of these matrix types.
template <typename MA, typename MB, typename MC>
inline constexpr bool gemm_batched_dispatches_v = gemm_strided_batched_dispatches_v<MA, MB, MC>;

/// C_i = alpha op(A_i) op(B_i) + beta C_i on the GPU, every i in one
/// rocblas_?gemmStridedBatched. The caller (mtl::mult_strided_batched) has
/// checked the shapes, and that C has rows and columns. An A or B over C's
/// storage is copied first.
template <typename T, typename MA, typename MB, typename MC>
void gemm_strided_batched(T alpha, const MA& A, const MB& B, T beta, MC& C, std::size_t batch, ::mtl::gemm_op op_a,
                          ::mtl::gemm_op op_b) {
    // alpha == 0 or an empty inner dimension reads neither input: none is
    // copied.
    const std::size_t inner = op_a == ::mtl::gemm_op::trans ? static_cast<std::size_t>(A.num_rows()) / batch
                                                            : static_cast<std::size_t>(A.num_cols());
    const bool reads = alpha != T(0) && inner != 0;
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
    const char* what = "mult_strided_batched";
    const bool ta = op_a == ::mtl::gemm_op::trans, tb = op_b == ::mtl::gemm_op::trans;
    const std::size_t ar = static_cast<std::size_t>(A.num_rows()) / batch, ac = static_cast<std::size_t>(A.num_cols());
    const std::size_t br = static_cast<std::size_t>(B.num_rows()) / batch, bc = static_cast<std::size_t>(B.num_cols());
    const std::size_t ms = static_cast<std::size_t>(C.num_rows()) / batch, ns = static_cast<std::size_t>(C.num_cols());
    const std::size_t ks = ta ? ar : ac;
    if (ks == 0 || alpha == T(0)) {   // nothing to read from A or B: C = beta C
        if (beta == T(0)) {
            runtime::hip::zero_bytes(C.data(), batch * ms * ns * sizeof(T), what);
            detail::finish(what);
        } else if (beta != T(1)) {
            const int len = detail::to_int(batch * ms * ns, what);
            detail::check_lib(detail::scal(detail::handle(), len, &beta, C.data()), "rocblas scal");
            detail::finish(what);
        }
        return;
    }
    const rocblas_int m = detail::to_int(ms, what), n = detail::to_int(ns, what), k = detail::to_int(ks, what);
    const int count = detail::to_int(batch, what);
    const auto a = detail::strided_operand<MA>(ar, ac, batch, ta);
    const auto b = detail::strided_operand<MB>(br, bc, batch, tb);
    const auto ll = [](std::size_t v) { return static_cast<rocblas_stride>(v); };
    if constexpr (!detail::row_major_v<MC>) {
        // C_i (m x n) starts m rows on, in columns of batch * m.
        detail::check_lib(detail::gemm_strided_batched(detail::handle(), a.op, b.op, m, n, k, &alpha, A.data(),
                                                        detail::to_int(a.ld, what), ll(a.stride), B.data(),
                                                        detail::to_int(b.ld, what), ll(b.stride), &beta, C.data(),
                                                        detail::to_int(batch * ms, what), ll(ms), count),
                           "rocblas gemm strided batched");
    } else {
        // A row-major C_i is stored as C_i^T (n x m) = op(B_i)^T op(A_i)^T.
        detail::check_lib(detail::gemm_strided_batched(detail::handle(), detail::flip(b.op), detail::flip(a.op), n, m,
                                                        k, &alpha, B.data(), detail::to_int(b.ld, what), ll(b.stride),
                                                        A.data(), detail::to_int(a.ld, what), ll(a.stride), &beta,
                                                        C.data(), n, ll(ms * ns), count),
                           "rocblas gemm strided batched");
    }
    detail::finish(what);
}

/// C_i = alpha op(A_i) op(B_i) + beta C_i on the GPU for ranges of matrices,
/// every i in one rocblas_?gemmBatched. The caller (mtl::mult_batched) has
/// checked the shapes, that no two results share storage, and that C's
/// matrices have rows and columns. When a result shares storage with an
/// input, every input is copied first.
template <typename T, typename RA, typename RB, typename RC>
void gemm_batched(T alpha, const RA& A, const RB& B, T beta, RC& C, ::mtl::gemm_op op_a, ::mtl::gemm_op op_b) {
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
    const bool reads = alpha != T(0) &&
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
    const char* what = "mult_batched";
    const auto batch = static_cast<std::size_t>(std::ranges::size(C));
    const auto& a0 = *std::ranges::begin(A);
    const auto& b0 = *std::ranges::begin(B);
    const auto& c0 = *std::ranges::begin(C);
    const bool ta = op_a == ::mtl::gemm_op::trans, tb = op_b == ::mtl::gemm_op::trans;
    const std::size_t ar = static_cast<std::size_t>(a0.num_rows()), ac = static_cast<std::size_t>(a0.num_cols());
    const std::size_t br = static_cast<std::size_t>(b0.num_rows()), bc = static_cast<std::size_t>(b0.num_cols());
    const std::size_t ms = static_cast<std::size_t>(c0.num_rows()), ns = static_cast<std::size_t>(c0.num_cols());
    const std::size_t ks = ta ? ar : ac;
    if (ks == 0 || alpha == T(0)) {   // C_i = beta C_i, one matrix at a time
        for (auto&& c : C) {
            if (beta == T(0)) runtime::hip::zero_bytes(c.data(), ms * ns * sizeof(T), what);
            else if (beta != T(1))
                detail::check_lib(detail::scal(detail::handle(), detail::to_int(ms * ns, what), &beta, c.data()),
                                   "rocblas scal");
        }
        detail::finish(what);
        return;
    }
    const rocblas_int m = detail::to_int(ms, what), n = detail::to_int(ns, what), k = detail::to_int(ks, what);
    const int count = detail::to_int(batch, what);
    // Each matrix stands alone: a batch of one, stacked along its rows.
    const auto a = detail::strided_operand<MA>(ar, ac, 1, ta);
    const auto b = detail::strided_operand<MB>(br, bc, 1, tb);
    std::vector<const T*> pa, pb;
    std::vector<T*>       pc;
    for (const auto& x : A) pa.push_back(x.data());
    for (const auto& x : B) pb.push_back(x.data());
    for (auto&& x : C) pc.push_back(x.data());
    detail::device_array da(batch * sizeof(T*)), db(batch * sizeof(T*)), dc(batch * sizeof(T*));
    detail::upload(da.p, pa.data(), batch * sizeof(T*), what);
    detail::upload(db.p, pb.data(), batch * sizeof(T*), what);
    detail::upload(dc.p, pc.data(), batch * sizeof(T*), what);
    const auto* const* A_ = static_cast<const T* const*>(da.p);
    const auto* const* B_ = static_cast<const T* const*>(db.p);
    auto* const*       C_ = static_cast<T* const*>(dc.p);
    if constexpr (!detail::row_major_v<MC>) {
        detail::check_lib(detail::gemm_batched(detail::handle(), a.op, b.op, m, n, k, &alpha, A_,
                                                detail::to_int(a.ld, what), B_, detail::to_int(b.ld, what), &beta, C_,
                                                m, count),
                           "rocblas gemm batched");
    } else {
        detail::check_lib(detail::gemm_batched(detail::handle(), detail::flip(b.op), detail::flip(a.op), n, m, k,
                                                &alpha, B_, detail::to_int(b.ld, what), A_,
                                                detail::to_int(a.ld, what), &beta, C_, n, count),
                           "rocblas gemm batched");
    }
    detail::finish(what);
}

/// y = A * x on the GPU. A y that shares storage with A or x goes through a
/// temporary.
template <typename M, typename VIn, typename VOut>
void gemv(const M& A, const VIn& x, VOut& y) {
    if (x.size() != A.num_cols() || y.size() != A.num_rows())
        throw std::invalid_argument("mult: the operands' dimensions do not agree");
    using T = typename VOut::value_type;
    if (detail::shares_storage(y, A) || detail::shares_storage(y, x)) {
        VOut t(y.size());
        gemv(A, x, t);
        ::mtl::copy(t, y);
        return;
    }
    const auto ms = static_cast<std::size_t>(A.num_rows());
    const auto ns = static_cast<std::size_t>(A.num_cols());
    if (ms == 0) return;
    if (ns == 0) {   // an empty inner dimension: y = 0
        runtime::hip::zero_bytes(y.data(), ms * sizeof(T), "mult");
        detail::finish("mult");
        return;
    }
    const auto m = detail::to_int(ms, "mult"), n = detail::to_int(ns, "mult");
    const T one = T(1), zero = T(0);
    if constexpr (detail::row_major_v<M>)   // stored as A^T (n x m): use it transposed
        detail::check_lib(detail::gemv(detail::handle(), rocblas_operation_transpose, n, m, &one, A.data(), n,
                                       x.data(), &zero, y.data()),
                          "rocblas gemv");
    else
        detail::check_lib(detail::gemv(detail::handle(), rocblas_operation_none, m, n, &one, A.data(), m, x.data(),
                                       &zero, y.data()),
                          "rocblas gemv");
    detail::finish("mult");
}

/// A row longer than the row block (default 16 * 1024) is split across
/// blocks of threads in the row reductions, softmax and norms, when the
/// matrix has fewer than 64 rows (#1174, device_row_split.hpp). For tests:
/// set_row_block takes a multiple of 64 in [64, 65536] and returns the
/// previous block, or 0 for another value; row_split_runs counts the
/// operations that ran split.
inline std::size_t set_row_block(std::size_t block) {
    return interface::detail::row_split_set_block<runtime::hip>(block);
}
inline std::size_t row_split_runs() { return interface::detail::row_split_state<runtime::hip>::runs.load(); }

/// Whether row_max, row_sum and row_sum_squares<Accumulator>(A, r) run on
/// HIP (#1123): a dense2D and a dense_vector of one value type, float or
/// double, in HIP memory the GPU reads, under the default accumulator.
template <typename Accumulator, typename M, typename V>
inline constexpr bool row_reduce_dispatches_v = [] {
    if constexpr (std::is_void_v<Accumulator> && detail::is_hip_dense2D<M>::value
                  && detail::is_hip_dense_vector<V>::value)
        return detail::same_value_v<M, V>;
    else
        return false;
}();

/// r[i] = the reduction of row i of A, on the GPU, through MTL5's kernel
/// (device_kernel_source.hpp), compiled by hipRTC at first use. The caller
/// (mtl::row_max and the row sums) has checked r's size, and that a
/// maximum's rows have columns. An r that shares storage with A goes through
/// a temporary.
template <typename M, typename V>
void row_reduce(const M& A, V& r, row_reduction kind) {
    using T = typename V::value_type;
    if (detail::shares_storage(r, A)) {
        V t(r.size());
        row_reduce(A, t, kind);
        ::mtl::copy(t, r);
        return;
    }
    unsigned long long m = static_cast<std::size_t>(A.num_rows());
    unsigned long long n = static_cast<std::size_t>(A.num_cols());
    if (m == 0) return;
    if (n == 0) {   // no columns: the sums are zero (row_max refused this)
        runtime::hip::zero_bytes(r.data(), m * sizeof(T), "row reduction");
        detail::finish("row reduction");
        return;
    }
    // One block per row: HIP needs the grid's work items, blocks times
    // threads, below 2^32.
    if (m * interface::detail::row_reduce_threads >= (1ull << 32))
        throw std::length_error("row reduction: more rows than one HIP launch can reduce (2^25 - 1 at most)");
    // A row-major A has its rows adjacent; a column-major one, its columns.
    unsigned long long rs = detail::row_major_v<M> ? n : 1, cs = detail::row_major_v<M> ? 1 : m;
    const T* a = A.data();
    T*       out = r.data();
    unsigned op = static_cast<unsigned>(kind);
    using split = interface::detail::row_split_state<runtime::hip>;
    if (const std::size_t block = interface::detail::row_split_block<runtime::hip>(m, n); block != 0) {   // #1174
        detail::scratch<T> s(interface::detail::row_reduce_split_scratch(m, interface::detail::row_split_blocks(n, block)));
        interface::detail::row_reduce_split(detail::launch_rows,
                                            std::is_same_v<T, float> ? "mtl5_srow_reduce_split" : "mtl5_drow_reduce_split",
                                            a, out, s.p, m, n, rs, cs, op, block);
        detail::finish("row reduction");
        split::runs.fetch_add(1);
        return;
    }
    void* args[] = {&a, &out, &m, &n, &rs, &cs, &op};
    const hipFunction_t f = detail::kernel(std::is_same_v<T, float> ? "mtl5_srow_reduce" : "mtl5_drow_reduce");
    runtime::hip::check(hipModuleLaunchKernel(f, static_cast<unsigned>(m), 1, 1, interface::detail::row_reduce_threads,
                                              1, 1, 0, runtime::hip::current_stream(), args, nullptr),
                        "row reduction");
    detail::finish("row reduction");
}

namespace detail {
template <typename W>
struct is_hip_block_matrix : std::false_type {};
template <typename S, typename Space>
struct is_hip_block_matrix<mat::block_matrix<S, Space>>
    : std::bool_constant<hip_space_v<Space> && ::mtl::detail::device_block_scheme_v<S> >= 0> {};
template <typename V>
inline constexpr bool is_hip_float_vector_v = [] {
    if constexpr (is_hip_dense_vector<V>::value) return std::is_same_v<typename V::value_type, float>;
    else return false;
}();
} // namespace detail

/// Whether mult(W, x, y) for a block_matrix W runs on HIP (#1124): W in HIP
/// memory in a scheme the kernel decodes, x and y float dense_vectors in
/// HIP memory, y writable.
template <typename W, typename VX, typename VY>
inline constexpr bool block_gemv_dispatches_v = [] {
    if constexpr (detail::is_hip_block_matrix<W>::value && detail::is_hip_float_vector_v<VX> &&
                  detail::is_hip_float_vector_v<VY>)
        return !VY::read_only;
    else
        return false;
}();

/// y = W x on the GPU, through MTL5's kernel (device_kernel_source.hpp),
/// which decodes each weight inside the product. The caller (mtl::mult) has
/// checked the sizes. A y over x's storage goes through a temporary.
template <typename W, typename VX, typename VY>
void block_gemv(const W& A, const VX& x, VY& y) {
    if (detail::shares_storage(y, x)) {
        detail::temporary_of_t<VY> t(y.size());
        block_gemv(A, x, t);
        ::mtl::copy(t, y);
        return;
    }
    unsigned long long rows = A.num_rows(), cols = A.num_cols();
    if (rows == 0) return;
    if (cols == 0) {   // no columns: y = 0
        runtime::hip::zero_bytes(y.data(), rows * sizeof(float), "block gemv");
        detail::finish("block gemv");
        return;
    }
    // One block per row: HIP needs the grid's work items, blocks times
    // threads, below 2^32.
    if (rows * interface::detail::row_reduce_threads >= (1ull << 32))
        throw std::length_error("block gemv: more rows than one HIP launch can take (2^25 - 1 at most)");
    unsigned scheme = static_cast<unsigned>(::mtl::detail::device_block_scheme_v<typename W::scheme_type>);
    unsigned long long row_bytes = A.blocks_per_row() * W::block_bytes;
    const unsigned char* w = A.bytes().data();
    const float* px = x.data();
    float* py = y.data();
    void* args[] = {&scheme, &w, &px, &py, &rows, &cols, &row_bytes};
    runtime::hip::check(hipModuleLaunchKernel(detail::kernel("mtl5_block_gemv"), static_cast<unsigned>(rows), 1, 1,
                                              interface::detail::row_reduce_threads, 1, 1, 0, runtime::hip::current_stream(), args, nullptr),
                        "block gemv");
    detail::finish("block gemv");
}

namespace detail {
template <typename M>
inline constexpr bool is_hip_float_dense2D_v = [] {
    if constexpr (is_hip_dense2D<M>::value) return std::is_same_v<typename M::value_type, float>;
    else return false;
}();
} // namespace detail

/// Whether mult(W, X, Y) for a block_matrix W runs on HIP (#1124): W in
/// HIP memory in a scheme the kernel decodes, X and Y dense2D<float> in
/// HIP memory of either orientation, Y writable.
template <typename W, typename MX, typename MY>
inline constexpr bool block_gemm_dispatches_v = [] {
    if constexpr (detail::is_hip_block_matrix<W>::value && detail::is_hip_float_dense2D_v<MX> &&
                  detail::is_hip_float_dense2D_v<MY>)
        return !MY::read_only;
    else
        return false;
}();

/// Y = W X on the GPU, through MTL5's kernel mtl5_block_gemm
/// (device_kernel_source.hpp, compiled by hipRTC), which decodes tiles of W in shared memory.
/// The caller (mtl::mult) has checked the sizes. A Y over X's storage goes
/// through a temporary.
template <typename W, typename MX, typename MY>
void block_gemm(const W& A, const MX& X, MY& Y) {
    if (detail::shares_storage(Y, X)) {
        detail::temporary_of_t<MY> t(Y.num_rows(), Y.num_cols());
        block_gemm(A, X, t);
        ::mtl::copy(t, Y);
        return;
    }
    unsigned long long m = A.num_rows(), k = A.num_cols(), n = static_cast<std::size_t>(X.num_cols());
    if (m == 0 || n == 0) return;
    unsigned scheme = static_cast<unsigned>(::mtl::detail::device_block_scheme_v<typename W::scheme_type>);
    unsigned long long row_bytes = A.blocks_per_row() * W::block_bytes;
    unsigned long long x_rs = detail::row_major_v<MX> ? n : 1, x_cs = detail::row_major_v<MX> ? 1 : k;
    unsigned long long y_rs = detail::row_major_v<MY> ? n : 1, y_cs = detail::row_major_v<MY> ? 1 : m;
    const unsigned long long gx = (n + 31) / 32;
    if (gx > static_cast<unsigned long long>(INT_MAX))
        throw std::length_error("block gemm: more columns than a HIP grid has blocks");
    // HIP needs a grid's work items, blocks times threads, below 2^32 in
    // each dimension, and 65535 blocks down at most is kept as on CUDA:
    // taller products go in blocks of rows.
    if (gx * 256 >= (1ull << 32))
        throw std::length_error("block gemm: more columns than one HIP launch can take");
    constexpr unsigned long long most_rows = 65535ull * 32;
    const float* px = X.data();
    for (unsigned long long i0 = 0; i0 < m; i0 += most_rows) {
        unsigned long long mb = std::min(most_rows, m - i0);
        const unsigned char* w = A.bytes().data() + i0 * row_bytes;
        float* py = Y.data() + i0 * y_rs;
        void* args[] = {&scheme, &w, &px, &py, &mb, &n, &k, &row_bytes, &x_rs, &x_cs, &y_rs, &y_cs};
        runtime::hip::check(hipModuleLaunchKernel(detail::kernel("mtl5_block_gemm"), static_cast<unsigned>(gx),
                                                  static_cast<unsigned>((mb + 31) / 32), 1, 256, 1, 1, 0,
                                                  runtime::hip::current_stream(), args, nullptr),
                            "block gemm");
    }
    detail::finish("block gemm");
}

/// Whether gather_rows(W, tokens, Y) runs on HIP (#1137): W a block_matrix in
/// HIP memory in a scheme the kernels decode, Y a writable dense2D<float>
/// there, of either orientation.
template <typename W, typename MY>
inline constexpr bool block_gather_dispatches_v = [] {
    if constexpr (detail::is_hip_block_matrix<W>::value && detail::is_hip_float_dense2D_v<MY>)
        return !MY::read_only;
    else
        return false;
}();

/// Y(i, :) = row tokens[i] of W, decoded, on the GPU (#1137): an embedding
/// lookup, through MTL5's kernel mtl5_block_gather (device_kernel_source.hpp),
/// which decodes each weight as the block gemm does. The token ids are
/// copied to the device first. The caller (mtl::gather_rows) has checked the
/// sizes and that every token is a row of W.
template <typename W, typename MY>
void block_gather(const W& A, std::span<const std::uint32_t> tokens, MY& Y) {
    unsigned long long count = tokens.size(), cols = A.num_cols();
    if (count == 0 || cols == 0) return;
    // One block per row: HIP needs the grid's work items, blocks times
    // threads, below 2^32.
    if (count * interface::detail::row_reduce_threads >= (1ull << 32))
        throw std::length_error("block gather: more rows than one HIP launch can take (2^25 - 1 at most)");
    detail::scratch<unsigned> dt(tokens.size());
    detail::upload(dt.p, tokens.data(), tokens.size() * sizeof(unsigned), "block gather");
    unsigned scheme = static_cast<unsigned>(::mtl::detail::device_block_scheme_v<typename W::scheme_type>);
    unsigned long long row_bytes = A.blocks_per_row() * W::block_bytes;
    unsigned long long y_rs = detail::row_major_v<MY> ? cols : 1, y_cs = detail::row_major_v<MY> ? 1 : count;
    const unsigned char* w = A.bytes().data();
    const unsigned* t = dt.p;
    float* py = Y.data();
    void* args[] = {&scheme, &w, &t, &py, &count, &cols, &row_bytes, &y_rs, &y_cs};
    runtime::hip::check(hipModuleLaunchKernel(detail::kernel("mtl5_block_gather"), static_cast<unsigned>(count), 1, 1,
                                              interface::detail::row_reduce_threads, 1, 1, 0, runtime::hip::current_stream(), args, nullptr),
                        "block gather");
    detail::finish("block gather");
}

/// Whether row_softmax(X, Y) runs on HIP (#1120): two dense2D of one value
/// type, float or double, in HIP memory the GPU reads.
template <typename MX, typename MY>
inline constexpr bool row_softmax_dispatches_v = [] {
    if constexpr (detail::is_hip_dense2D<MX>::value && detail::is_hip_dense2D<MY>::value)
        return detail::same_value_v<MX, MY>;
    else
        return false;
}();

/// Y = the softmax of each row of X, on the GPU, through MTL5's kernel
/// (device_kernel_source.hpp), compiled by hipRTC at first use; under a
/// causal mask (masked), over row i's columns j <= i + offset. The caller
/// (mtl::row_softmax) has checked the shapes. Y may be X; any other Y that
/// shares storage with X goes through a temporary.
template <typename MX, typename MY>
void row_softmax(const MX& X, MY& Y, bool masked, std::size_t offset) {
    using T = typename MY::value_type;
    if (!::mtl::detail::same_object(X, Y) && detail::shares_storage(Y, X)) {
        detail::temporary_of_t<MY> t(Y.num_rows(), Y.num_cols());
        row_softmax(X, t, masked, offset);
        ::mtl::copy(t, Y);
        return;
    }
    unsigned long long m = static_cast<std::size_t>(X.num_rows());
    unsigned long long n = static_cast<std::size_t>(X.num_cols());
    if (m == 0 || n == 0) return;
    // One block per row, as in row_reduce.
    if (m * interface::detail::row_reduce_threads >= (1ull << 32))
        throw std::length_error("row softmax: more rows than one HIP launch can take (2^25 - 1 at most)");
    unsigned long long xrs = detail::row_major_v<MX> ? n : 1, xcs = detail::row_major_v<MX> ? 1 : m;
    unsigned long long yrs = detail::row_major_v<MY> ? n : 1, ycs = detail::row_major_v<MY> ? 1 : m;
    const T* x = X.data();
    T*       y = Y.data();
    unsigned           mask = masked ? 1u : 0u;
    unsigned long long off  = offset;
    using split = interface::detail::row_split_state<runtime::hip>;
    if (const std::size_t block = interface::detail::row_split_block<runtime::hip>(m, n); block != 0) {   // #1174
        detail::scratch<T> s(interface::detail::row_softmax_split_scratch(m, interface::detail::row_split_blocks(n, block)));
        interface::detail::row_softmax_split(detail::launch_rows,
                                             std::is_same_v<T, float> ? "mtl5_srow_softmax_split" : "mtl5_drow_softmax_split",
                                             x, y, s.p, m, n, xrs, xcs, yrs, ycs, mask, off, block);
        detail::finish("row softmax");
        split::runs.fetch_add(1);
        return;
    }
    void* args[] = {&x, &y, &m, &n, &xrs, &xcs, &yrs, &ycs, &mask, &off};
    const hipFunction_t f = detail::kernel(std::is_same_v<T, float> ? "mtl5_srow_softmax" : "mtl5_drow_softmax");
    runtime::hip::check(hipModuleLaunchKernel(f, static_cast<unsigned>(m), 1, 1, interface::detail::row_reduce_threads,
                                              1, 1, 0, runtime::hip::current_stream(), args, nullptr),
                        "row softmax");
    detail::finish("row softmax");
}

/// Whether row_layer_norm(X, gamma, beta, Y) and, with VB = VG,
/// row_rms_norm(X, gamma, Y) run on HIP (#1121): two dense2D and two
/// dense_vector of one value type, float or double, in HIP memory the GPU
/// reads.
template <typename MX, typename VG, typename VB, typename MY>
inline constexpr bool row_norm_dispatches_v = [] {
    if constexpr (detail::is_hip_dense2D<MX>::value && detail::is_hip_dense2D<MY>::value
                  && detail::is_hip_dense_vector<VG>::value && detail::is_hip_dense_vector<VB>::value)
        return detail::same_value_v<MX, MY> && detail::same_value_v<MX, VG> && detail::same_value_v<MX, VB>;
    else
        return false;
}();

/// Y = the layer norm (beta not null) or the RMS norm (beta null) of each
/// row of X, on the GPU, through MTL5's kernel (device_kernel_source.hpp),
/// compiled by hipRTC at first use. The caller (mtl::row_layer_norm and
/// mtl::row_rms_norm) has checked the sizes, and that X has rows and
/// columns. Y may be X; any other Y that shares storage with X, gamma or
/// beta goes through a temporary.
template <typename MX, typename VG, typename VB, typename MY>
void row_norm(const MX& X, const VG& gamma, const VB* beta, MY& Y, typename MX::value_type eps) {
    using T = typename MY::value_type;
    if ((!::mtl::detail::same_object(X, Y) && detail::shares_storage(Y, X)) || detail::shares_storage(Y, gamma) ||
        (beta != nullptr && detail::shares_storage(Y, *beta))) {
        detail::temporary_of_t<MY> t(Y.num_rows(), Y.num_cols());
        row_norm(X, gamma, beta, t, eps);
        ::mtl::copy(t, Y);
        return;
    }
    unsigned long long m = static_cast<std::size_t>(X.num_rows());
    unsigned long long n = static_cast<std::size_t>(X.num_cols());
    if (m == 0 || n == 0) return;
    if (m * interface::detail::row_reduce_threads >= (1ull << 32))
        throw std::length_error("row norm: more rows than one HIP launch can take (2^25 - 1 at most)");
    unsigned long long xrs = detail::row_major_v<MX> ? n : 1, xcs = detail::row_major_v<MX> ? 1 : m;
    unsigned long long yrs = detail::row_major_v<MY> ? n : 1, ycs = detail::row_major_v<MY> ? 1 : m;
    const T* x = X.data();
    const T* g = gamma.data();
    const T* b = beta != nullptr ? beta->data() : g;   // RMS norm: not read
    T*       y = Y.data();
    unsigned op = beta != nullptr ? 0u : 1u;
    T        e  = eps;
    using split = interface::detail::row_split_state<runtime::hip>;
    if (const std::size_t block = interface::detail::row_split_block<runtime::hip>(m, n); block != 0) {   // #1174
        detail::scratch<T> s(interface::detail::row_norm_split_scratch(m, interface::detail::row_split_blocks(n, block)));
        interface::detail::row_norm_split(detail::launch_rows,
                                          std::is_same_v<T, float> ? "mtl5_srow_norm_split" : "mtl5_drow_norm_split",
                                          x, g, b, y, s.p, m, n, xrs, xcs, yrs, ycs, op, e, block);
        detail::finish("row norm");
        split::runs.fetch_add(1);
        return;
    }
    void* args[] = {&x, &g, &b, &y, &m, &n, &xrs, &xcs, &yrs, &ycs, &op, &e};
    const hipFunction_t f = detail::kernel(std::is_same_v<T, float> ? "mtl5_srow_norm" : "mtl5_drow_norm");
    runtime::hip::check(hipModuleLaunchKernel(f, static_cast<unsigned>(m), 1, 1, interface::detail::row_reduce_threads,
                                              1, 1, 0, runtime::hip::current_stream(), args, nullptr),
                        "row norm");
    detail::finish("row norm");
}

namespace detail {
template <typename V, typename M>
constexpr bool epilogue_operand_v() {
    if constexpr (std::is_void_v<V>) return true;
    else if constexpr (is_hip_dense_vector<V>::value) return same_value_v<V, M>;
    else return false;
}
template <typename R, typename M>
constexpr bool epilogue_residual_v() {
    if constexpr (std::is_void_v<R>) return true;
    else if constexpr (is_hip_dense2D<R>::value) return same_value_v<R, M>;
    else return false;
}
} // namespace detail

/// Whether epilogue(C, b, act, R) and its parts run on HIP (#1122): C a
/// dense2D of float or double in HIP memory the GPU reads, b (when VB is
/// not void) a dense_vector and R (when MR is not void) a dense2D of the same
/// value type, there too.
template <typename MC, typename VB, typename MR>
inline constexpr bool epilogue_dispatches_v = [] {
    if constexpr (detail::is_hip_dense2D<MC>::value)
        return detail::epilogue_operand_v<VB, MC>() && detail::epilogue_residual_v<MR, MC>();
    else
        return false;
}();

/// C = act(C + b) + R on the GPU, through MTL5's kernel (device_kernel_source.hpp),
/// compiled by hipRTC at first use; b and R may be null. The caller
/// (mtl::epilogue and its parts) has checked the sizes, and that C has rows
/// and columns. A b or an R over C's storage, C itself included, is copied
/// first.
template <typename MC, typename VB, typename MR>
void epilogue(MC& C, const VB* b, ::mtl::activation act, const MR* R,
              ::mtl::residual_op rop = ::mtl::residual_op::add, const ::mtl::row_temperature* temp = nullptr) {
    using T = typename MC::value_type;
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
    unsigned long long m = static_cast<std::size_t>(C.num_rows());
    unsigned long long n = static_cast<std::size_t>(C.num_cols());
    if (m == 0 || n == 0) return;
    unsigned long long crs = detail::row_major_v<MC> ? n : 1, ccs = detail::row_major_v<MC> ? 1 : m;
    unsigned long long rrs = 0, rcs = 0;
    T*       c = C.data();
    const T* bp = c;   // not read when has_b is 0
    const T* rp = c;   // not read when has_r is 0
    unsigned has_b = 0, has_r = 0;
    if constexpr (!std::is_void_v<VB>)
        if (b != nullptr) {
            bp    = b->data();
            has_b = 1;
        }
    if constexpr (!std::is_void_v<MR>)
        if (R != nullptr) {
            rp    = R->data();
            rrs   = detail::row_major_v<MR> ? n : 1;
            rcs   = detail::row_major_v<MR> ? 1 : m;
            has_r = static_cast<unsigned>(rop);
        }
    unsigned c_col_major = detail::row_major_v<MC> ? 0u : 1u;
    unsigned a = static_cast<unsigned>(act);
    unsigned           has_t   = temp != nullptr ? 1u : 0u;
    unsigned long long t_pos0  = temp != nullptr ? temp->pos0 : 0;
    unsigned long long t_len   = temp != nullptr ? temp->floor_len : 1;
    T                  t_scale = temp != nullptr ? static_cast<T>(temp->scale) : T(0);
    void* args[] = {&c,           &bp, &rp,    &m,     &n,      &crs,   &ccs,  &rrs,
                    &rcs,         &c_col_major, &a,    &has_b, &has_r, &has_t, &t_pos0, &t_len, &t_scale};
    const unsigned long long blocks64 = (m * n + interface::detail::row_reduce_threads - 1) / interface::detail::row_reduce_threads;
    const unsigned blocks = static_cast<unsigned>(blocks64 < (1ull << 20) ? blocks64 : (1ull << 20));
    const hipFunction_t f = detail::kernel(std::is_same_v<T, float> ? "mtl5_sepilogue" : "mtl5_depilogue");
    runtime::hip::check(hipModuleLaunchKernel(f, blocks, 1, 1, interface::detail::row_reduce_threads, 1, 1, 0, runtime::hip::current_stream(),
                                              args, nullptr),
                        "epilogue");
    detail::finish("epilogue");
}

/// Whether rope(X, ...) runs on HIP (#1137): X a dense2D of float or double
/// in HIP memory the GPU reads, and the frequency factors (when VF is not
/// void) a dense_vector of the same value type, there too.
template <typename MX, typename VF>
inline constexpr bool rope_dispatches_v = [] {
    if constexpr (detail::is_hip_dense2D<MX>::value)
        return detail::epilogue_operand_v<VF, MX>();
    else
        return false;
}();

/// Rotary position embedding over the rows of X on the GPU, through MTL5's
/// kernel (device_kernel_source.hpp); f may be null. The caller (mtl::rope)
/// has checked the sizes, and that X has rows and columns. Factors over X's
/// storage are copied first.
template <typename MX, typename VF>
void rope(MX& X, const VF* f, const ::mtl::rope_params& p) {
    using T = typename MX::value_type;
    if constexpr (!std::is_void_v<VF>)
        if (f != nullptr && detail::shares_storage(X, *f)) {
            detail::temporary_of_t<VF> t(f->size());
            ::mtl::copy(*f, t);
            ::mtl::interface::hip::rope(X, static_cast<const decltype(t)*>(&t), p);   // qualified: ADL finds mtl::detail::rope
            return;
        }
    unsigned long long m = static_cast<std::size_t>(X.num_rows());
    unsigned long long n = static_cast<std::size_t>(X.num_cols());
    if (m == 0 || n == 0) return;
    unsigned long long xrs = detail::row_major_v<MX> ? n : 1, xcs = detail::row_major_v<MX> ? 1 : m;
    T*       x  = X.data();
    const T* fp = x;   // not read when has_f is 0
    unsigned has_f = 0;
    if constexpr (!std::is_void_v<VF>)
        if (f != nullptr) {
            fp    = f->data();
            has_f = 1;
        }
    unsigned long long hd = p.head_dim, pos0 = p.pos0;
    T        ts = static_cast<T>(p.theta_scale);
    unsigned neox = p.mode == ::mtl::rope_mode::neox ? 1u : 0u;
    T fs = static_cast<T>(p.scaling.freq_scale), ef = static_cast<T>(p.scaling.ext_factor);
    T af = static_cast<T>(p.scaling.attn_factor), cl = static_cast<T>(p.scaling.corr_low);
    T ch = static_cast<T>(p.scaling.corr_high);
    void* args[] = {&x, &fp, &m, &n, &xrs, &xcs, &hd, &pos0, &ts, &has_f, &neox, &fs, &ef, &af, &cl, &ch};
    const unsigned long long pairs = m * (n / 2);
    const unsigned long long blocks64 = (pairs + interface::detail::row_reduce_threads - 1) / interface::detail::row_reduce_threads;
    const unsigned blocks = static_cast<unsigned>(blocks64 < (1ull << 20) ? blocks64 : (1ull << 20));
    const hipFunction_t kf = detail::kernel(std::is_same_v<T, float> ? "mtl5_srope" : "mtl5_drope");
    runtime::hip::check(hipModuleLaunchKernel(kf, blocks, 1, 1, interface::detail::row_reduce_threads, 1, 1, 0, runtime::hip::current_stream(),
                                              args, nullptr),
                        "rope");
    detail::finish("rope");
}

/// Whether pixel_shuffle(X, grid_w, s, Y) runs on HIP (#1148): X and Y dense2D
/// of one value type, float or double, in HIP memory the GPU reads.
template <typename MX, typename MY>
inline constexpr bool pixel_shuffle_dispatches_v = [] {
    if constexpr (detail::is_hip_dense2D<MX>::value && detail::is_hip_dense2D<MY>::value)
        return detail::same_value_v<MX, MY>;
    else
        return false;
}();

/// Y = the s x s patch merge of the grid of patch rows X, on the GPU, through
/// MTL5's kernel (device_kernel_source.hpp). The caller (mtl::pixel_shuffle)
/// has checked the shapes, and that X has rows and columns. A Y that shares
/// storage with X is written to a temporary first.
template <typename MX, typename MY>
void pixel_shuffle(const MX& X, std::size_t grid_w, std::size_t s, MY& Y) {
    using T = typename MY::value_type;
    if (detail::shares_storage(Y, X)) {
        detail::temporary_of_t<MY> t(Y.num_rows(), Y.num_cols());
        ::mtl::interface::hip::pixel_shuffle(X, grid_w, s, t);   // qualified: ADL finds mtl::pixel_shuffle
        ::mtl::copy(t, Y);
        return;
    }
    unsigned long long m = static_cast<std::size_t>(X.num_rows());
    unsigned long long n = static_cast<std::size_t>(X.num_cols());
    unsigned long long ym = static_cast<std::size_t>(Y.num_rows()), yn = static_cast<std::size_t>(Y.num_cols());
    if (ym == 0 || yn == 0) return;
    unsigned long long xrs = detail::row_major_v<MX> ? n : 1, xcs = detail::row_major_v<MX> ? 1 : m;
    unsigned long long yrs = detail::row_major_v<MY> ? yn : 1, ycs = detail::row_major_v<MY> ? 1 : ym;
    unsigned long long gw = grid_w, ss = s;
    unsigned           y_col_major = detail::row_major_v<MY> ? 0u : 1u;
    const T* x = X.data();
    T*       y = Y.data();
    void* args[] = {&x, &y, &m, &n, &xrs, &xcs, &yrs, &ycs, &gw, &ss, &y_col_major};
    const unsigned long long total = ym * yn;
    const unsigned long long blocks64 = (total + interface::detail::row_reduce_threads - 1) / interface::detail::row_reduce_threads;
    const unsigned blocks = static_cast<unsigned>(blocks64 < (1ull << 20) ? blocks64 : (1ull << 20));
    const hipFunction_t kf = detail::kernel(std::is_same_v<T, float> ? "mtl5_spixel_shuffle" : "mtl5_dpixel_shuffle");
    runtime::hip::check(hipModuleLaunchKernel(kf, blocks, 1, 1, interface::detail::row_reduce_threads, 1, 1, 0, runtime::hip::current_stream(),
                                              args, nullptr),
                        "pixel shuffle");
    detail::finish("pixel shuffle");
}

/// Whether add_rows(X, T, Y) runs on HIP for a dense table (#1148): X, T and
/// Y dense2D of one value type, float or double, in HIP memory the GPU
/// reads.
template <typename MX, typename MT, typename MY>
inline constexpr bool add_rows_dispatches_v = [] {
    if constexpr (detail::is_hip_dense2D<MX>::value && detail::is_hip_dense2D<MT>::value &&
                  detail::is_hip_dense2D<MY>::value)
        return detail::same_value_v<MX, MT> && detail::same_value_v<MX, MY>;
    else
        return false;
}();

namespace detail {
/// Whether a result Y must go through a temporary because it shares storage
/// with operand A, other than by being A (#1148).
template <typename MY, typename A>
bool overlaps_other(const MY& Y, const A& a) {
    return static_cast<const void*>(&Y) != static_cast<const void*>(&a) && shares_storage(Y, a);
}
} // namespace detail

/// Y(i, :) = X(i, :) + T(i, :) on the GPU, through MTL5's kernel
/// (device_kernel_source.hpp). The caller (mtl::add_rows) has checked the
/// shapes, and that X has rows and columns. Y may be X or T; any other Y
/// that shares storage with them is written to a temporary first.
template <typename MX, typename MT, typename MY>
void add_rows(const MX& X, const MT& T, MY& Y) {
    using V = typename MY::value_type;
    if (detail::overlaps_other(Y, X) || detail::overlaps_other(Y, T)) {
        detail::temporary_of_t<MY> t(Y.num_rows(), Y.num_cols());
        ::mtl::interface::hip::add_rows(X, T, t);   // qualified: ADL finds mtl::add_rows
        ::mtl::copy(t, Y);
        return;
    }
    unsigned long long m = static_cast<std::size_t>(X.num_rows()), n = static_cast<std::size_t>(X.num_cols());
    if (m == 0 || n == 0) return;
    const unsigned long long tm = static_cast<std::size_t>(T.num_rows());
    unsigned long long xrs = detail::row_major_v<MX> ? n : 1, xcs = detail::row_major_v<MX> ? 1 : m;
    unsigned long long trs = detail::row_major_v<MT> ? n : 1, tcs = detail::row_major_v<MT> ? 1 : tm;
    unsigned long long yrs = detail::row_major_v<MY> ? n : 1, ycs = detail::row_major_v<MY> ? 1 : m;
    unsigned           y_col_major = detail::row_major_v<MY> ? 0u : 1u;
    const V* x = X.data();
    const V* t = T.data();
    V*       y = Y.data();
    void* args[] = {&x, &t, &y, &m, &n, &xrs, &xcs, &trs, &tcs, &yrs, &ycs, &y_col_major};
    const unsigned long long total = m * n;
    const unsigned long long blocks64 = (total + interface::detail::row_reduce_threads - 1) / interface::detail::row_reduce_threads;
    const unsigned blocks = static_cast<unsigned>(blocks64 < (1ull << 20) ? blocks64 : (1ull << 20));
    runtime::hip::check(hipModuleLaunchKernel(detail::kernel(std::is_same_v<V, float> ? "mtl5_sadd_rows" : "mtl5_dadd_rows"),
                                              blocks, 1, 1, interface::detail::row_reduce_threads, 1, 1, 0, runtime::hip::current_stream(),
                                              args, nullptr),
                        "add rows");
    detail::finish("add rows");
}

/// Whether add_rows(X, T, Y) runs on HIP for a block-quantized table (#1148):
/// T a block_matrix in HIP memory in a scheme the kernels decode, X and Y
/// dense2D<float> there, of either orientation.
template <typename MX, typename W, typename MY>
inline constexpr bool block_add_rows_dispatches_v =
    detail::is_hip_block_matrix<W>::value && detail::is_hip_float_dense2D_v<MX> && detail::is_hip_float_dense2D_v<MY>;

/// Y(i, :) = X(i, :) + row i of T, decoded, on the GPU, through MTL5's kernel
/// mtl5_block_add_rows (device_kernel_source.hpp), which decodes each weight
/// as mtl5_block_gather does. The caller (mtl::add_rows) has checked the
/// shapes. Y may be X; any other Y that shares storage with X or with the
/// table's bytes is written to a temporary first.
template <typename MX, typename W, typename MY>
void block_add_rows(const MX& X, const W& T, MY& Y) {
    // The table's bytes too: a row decoded after Y's writes would read them.
    if (detail::overlaps_other(Y, X) || detail::shares_storage(Y, T.bytes())) {
        detail::temporary_of_t<MY> t(Y.num_rows(), Y.num_cols());
        ::mtl::interface::hip::block_add_rows(X, T, t);
        ::mtl::copy(t, Y);
        return;
    }
    unsigned long long m = static_cast<std::size_t>(X.num_rows()), cols = static_cast<std::size_t>(X.num_cols());
    if (m == 0 || cols == 0) return;
    unsigned scheme = static_cast<unsigned>(::mtl::detail::device_block_scheme_v<typename W::scheme_type>);
    unsigned long long row_bytes = T.blocks_per_row() * W::block_bytes;
    unsigned long long x_rs = detail::row_major_v<MX> ? cols : 1, x_cs = detail::row_major_v<MX> ? 1 : m;
    unsigned long long y_rs = detail::row_major_v<MY> ? cols : 1, y_cs = detail::row_major_v<MY> ? 1 : m;
    const unsigned char* w = T.bytes().data();
    const float* px = X.data();
    float*       py = Y.data();
    void* args[] = {&scheme, &w, &px, &py, &m, &cols, &row_bytes, &x_rs, &x_cs, &y_rs, &y_cs};
    const unsigned blocks = static_cast<unsigned>(m < 65536ull ? m : 65536ull);
    runtime::hip::check(hipModuleLaunchKernel(detail::kernel("mtl5_block_add_rows"), blocks, 1, 1,
                                              interface::detail::row_reduce_threads, 1, 1, 0, runtime::hip::current_stream(), args, nullptr),
                        "block add rows");
    detail::finish("block add rows");
}

namespace detail {
template <typename M>
inline constexpr bool hip_float_dense2D_v = [] {
    if constexpr (is_hip_dense2D<M>::value)
        return std::is_same_v<typename M::value_type, float>;
    else
        return false;
}();

/// A binary16 KV cache in HIP memory: a row-major dense2D<std::uint16_t>.
template <typename M>
struct is_hip_half_cache : std::false_type {};
template <typename P>
struct is_hip_half_cache<mat::dense2D<std::uint16_t, P>>
    : std::bool_constant<hip_space_v<::mtl::detail::memory_space_of_t<P>> && std::is_same_v<typename P::orientation, tag::row_major>> {};
} // namespace detail

/// Whether kv_append runs on HIP (#1137): K and V dense2D<float>, the caches
/// row-major dense2D<std::uint16_t>, all in HIP memory.
template <typename MK, typename MV, typename MKc, typename MVc>
inline constexpr bool kv_append_dispatches_v = detail::hip_float_dense2D_v<MK> && detail::hip_float_dense2D_v<MV>
                                               && detail::is_hip_half_cache<MKc>::value && detail::is_hip_half_cache<MVc>::value;

/// Whether causal_attention runs on HIP (#1137): Q and O dense2D<float>, the
/// caches row-major dense2D<std::uint16_t>, all in HIP memory.
template <typename MQ, typename MKc, typename MVc, typename MO>
inline constexpr bool attention_dispatches_v = detail::hip_float_dense2D_v<MQ> && detail::hip_float_dense2D_v<MO>
                                               && detail::is_hip_half_cache<MKc>::value && detail::is_hip_half_cache<MVc>::value;

/// Whether self_attention runs on HIP (#1148): Q, K, V and O dense2D<float>
/// in HIP memory, in any orientation.
template <typename MQ, typename MK, typename MV, typename MO>
inline constexpr bool self_attention_dispatches_v = detail::hip_float_dense2D_v<MQ> && detail::hip_float_dense2D_v<MK>
                                                    && detail::hip_float_dense2D_v<MV> && detail::hip_float_dense2D_v<MO>;

/// Rows pos0 .. of the caches = K and V, rounded to binary16, through MTL5's
/// kernel (device_kernel_source.hpp). The caller (mtl::kv_append) has checked
/// the sizes, and that K has rows and columns. K or V over a cache's storage
/// is copied first.
template <typename MK, typename MV, typename MKc, typename MVc>
void kv_append(const MK& K, const MV& V, MKc& Kc, MVc& Vc, std::size_t pos0) {
    if (detail::shares_storage(Kc, Vc))
        throw std::invalid_argument("mtl::kv_append on HIP: the K and V caches overlap");
    if (detail::shares_storage(Kc, K) || detail::shares_storage(Kc, V) || detail::shares_storage(Vc, K)
        || detail::shares_storage(Vc, V)) {
        detail::temporary_of_t<MK> k(K.num_rows(), K.num_cols());
        detail::temporary_of_t<MV> v(V.num_rows(), V.num_cols());
        ::mtl::copy(K, k);
        ::mtl::copy(V, v);
        ::mtl::interface::hip::kv_append(k, v, Kc, Vc, pos0);   // qualified: ADL finds mtl::kv_append
        return;
    }
    unsigned long long m = static_cast<std::size_t>(K.num_rows()), c = static_cast<std::size_t>(K.num_cols());
    unsigned long long k_rs = detail::row_major_v<MK> ? c : 1, k_cs = detail::row_major_v<MK> ? 1 : m;
    unsigned long long v_rs = detail::row_major_v<MV> ? c : 1, v_cs = detail::row_major_v<MV> ? 1 : m;
    unsigned long long p0 = pos0;
    const float* kp = K.data();
    const float* vp = V.data();
    auto* kcp = reinterpret_cast<unsigned short*>(Kc.data());
    auto* vcp = reinterpret_cast<unsigned short*>(Vc.data());
    void* args[] = {&kp, &vp, &kcp, &vcp, &m, &c, &k_rs, &k_cs, &v_rs, &v_cs, &p0};
    const unsigned long long blocks64 = (m * c + interface::detail::row_reduce_threads - 1) / interface::detail::row_reduce_threads;
    const unsigned blocks = static_cast<unsigned>(blocks64 < (1ull << 20) ? blocks64 : (1ull << 20));
    const hipFunction_t kf = detail::kernel("mtl5_kv_append");
    runtime::hip::check(hipModuleLaunchKernel(kf, blocks, 1, 1, interface::detail::row_reduce_threads, 1, 1, 0, runtime::hip::current_stream(),
                                              args, nullptr),
                        "kv_append");
    detail::finish("kv_append");
}

/// Causal grouped-query attention over the binary16 caches, through MTL5's
/// kernel: one block a (row, head). The caller (mtl::causal_attention) has
/// checked the sizes, and that Q has rows and columns. An O over Q's or a
/// cache's storage is computed into a temporary first.
template <typename MQ, typename MKc, typename MVc, typename MO>
void attention(const MQ& Q, const MKc& Kc, const MVc& Vc, std::size_t head_dim, std::size_t pos0, double scale,
               MO& O) {
    if (head_dim > 256)
        throw std::invalid_argument("mtl::causal_attention on HIP: head_dim " + std::to_string(head_dim) +
                                    " exceeds the kernel's 256");
    if (detail::shares_storage(O, Q) || detail::shares_storage(O, Kc) || detail::shares_storage(O, Vc)) {
        detail::temporary_of_t<MO> t(O.num_rows(), O.num_cols());
        ::mtl::interface::hip::attention(Q, Kc, Vc, head_dim, pos0, scale, t);
        ::mtl::copy(t, O);
        return;
    }
    unsigned long long m = static_cast<std::size_t>(Q.num_rows()), qc = static_cast<std::size_t>(Q.num_cols());
    unsigned long long hd = head_dim, n_heads = qc / head_dim, n_kv = static_cast<std::size_t>(Kc.num_cols()) / head_dim;
    unsigned long long p0 = pos0;
    unsigned long long q_rs = detail::row_major_v<MQ> ? qc : 1, q_cs = detail::row_major_v<MQ> ? 1 : m;
    unsigned long long o_rs = detail::row_major_v<MO> ? qc : 1, o_cs = detail::row_major_v<MO> ? 1 : m;
    const float* qp = Q.data();
    float*       op = O.data();
    const auto* kcp = reinterpret_cast<const unsigned short*>(Kc.data());
    const auto* vcp = reinterpret_cast<const unsigned short*>(Vc.data());
    float sc = static_cast<float>(scale);
    void* args[] = {&qp, &kcp, &vcp, &op, &m, &n_heads, &n_kv, &hd, &p0, &q_rs, &q_cs, &o_rs, &o_cs, &sc};
    const unsigned long long work = m * n_heads;
    const unsigned blocks = static_cast<unsigned>(work < (1ull << 20) ? work : (1ull << 20));
    const hipFunction_t kf = detail::kernel("mtl5_attention");
    runtime::hip::check(hipModuleLaunchKernel(kf, blocks, 1, 1, interface::detail::row_reduce_threads, 1, 1, 0, runtime::hip::current_stream(),
                                              args, nullptr),
                        "attention");
    detail::finish("attention");
}

/// Bidirectional attention of Q's rows over every row of K and V, through
/// MTL5's kernel, the causal one's built for float K and V: one block a
/// (row, head). The caller (mtl::self_attention) has checked the sizes, and
/// that Q has rows and columns. An O over Q's, K's or V's storage is computed
/// into a temporary first.
template <typename MQ, typename MK, typename MV, typename MO>
void self_attention(const MQ& Q, const MK& K, const MV& V, std::size_t head_dim, double scale, MO& O) {
    if (head_dim > 256)
        throw std::invalid_argument("mtl::self_attention on HIP: head_dim " + std::to_string(head_dim) +
                                    " exceeds the kernel's 256");
    if (detail::shares_storage(O, Q) || detail::shares_storage(O, K) || detail::shares_storage(O, V)) {
        detail::temporary_of_t<MO> t(O.num_rows(), O.num_cols());
        ::mtl::interface::hip::self_attention(Q, K, V, head_dim, scale, t);   // qualified: ADL finds mtl::self_attention
        ::mtl::copy(t, O);
        return;
    }
    unsigned long long m = static_cast<std::size_t>(Q.num_rows()), qc = static_cast<std::size_t>(Q.num_cols());
    unsigned long long n = static_cast<std::size_t>(K.num_rows()), kc = static_cast<std::size_t>(K.num_cols());
    unsigned long long hd = head_dim, n_heads = qc / head_dim, n_kv = kc / head_dim;
    unsigned long long q_rs = detail::row_major_v<MQ> ? qc : 1, q_cs = detail::row_major_v<MQ> ? 1 : m;
    unsigned long long k_rs = detail::row_major_v<MK> ? kc : 1, k_cs = detail::row_major_v<MK> ? 1 : n;
    unsigned long long v_rs = detail::row_major_v<MV> ? kc : 1, v_cs = detail::row_major_v<MV> ? 1 : n;
    unsigned long long o_rs = detail::row_major_v<MO> ? qc : 1, o_cs = detail::row_major_v<MO> ? 1 : m;
    const float* qp = Q.data();
    const float* kp = K.data();
    const float* vp = V.data();
    float*       op = O.data();
    float sc = static_cast<float>(scale);
    void* args[] = {&qp, &kp, &vp, &op, &m, &n, &n_heads, &n_kv, &hd, &q_rs, &q_cs, &k_rs, &k_cs, &v_rs, &v_cs,
                    &o_rs, &o_cs, &sc};
    const unsigned long long work = m * n_heads;
    const unsigned blocks = static_cast<unsigned>(work < (1ull << 20) ? work : (1ull << 20));
    const hipFunction_t kf = detail::kernel("mtl5_self_attention");
    runtime::hip::check(hipModuleLaunchKernel(kf, blocks, 1, 1, interface::detail::row_reduce_threads, 1, 1, 0, runtime::hip::current_stream(),
                                              args, nullptr),
                        "self_attention");
    detail::finish("self_attention");
}


/// lu_factor on the GPU: P*A = L*U, with L (unit diagonal) below the diagonal
/// of A and U on and above it. host_factor(H, pivot) is the host lu_factor,
/// for the fallback of device_fallback.hpp.
template <typename M, typename Size, typename HostFactor>
int getrf(M& A, std::vector<Size>& pivot, HostFactor&& host_factor) {
    using T = typename M::value_type;
    const auto ns = static_cast<std::size_t>(A.num_rows());
    if (A.num_cols() != A.num_rows()) throw std::invalid_argument("lu_factor: the matrix is not square");
    const auto n = detail::to_int(ns, "lu_factor");
    pivot.resize(ns);
    if (ns == 0) return 0;
    std::vector<rocblas_int> ipiv(ns);
    bool on_host = false;
    const int info = ::mtl::interface::detail::factor_or_fall_back(
        A,
        [&](const M&, T* diag, int& status) {
            // A still equals its saved copy here, so it is factored in place.
            T* a = A.data();
            detail::scratch<T> col(detail::row_major_v<M> ? ns * ns : 0);
            T* f = a;
            if constexpr (detail::row_major_v<M>) {   // to column-major scratch
                detail::check_lib(detail::transpose(detail::handle(), n, a, col.p), "rocblas geam");
                f = col.p;
            }
            detail::scratch<rocblas_int> dpiv(ns), dinfo(1);
            detail::check_lib(detail::getrf(detail::handle(), n, f, dpiv.p, dinfo.p), "rocsolver getrf");
            if constexpr (detail::row_major_v<M>)   // and back
                detail::check_lib(detail::transpose(detail::handle(), n, f, a), "rocblas geam");
            detail::finish("lu_factor");
            detail::read_back(ipiv.data(), dpiv.p, ns, "lu_factor");
            rocblas_int code = 0;
            detail::read_back(&code, dinfo.p, 1, "lu_factor");
            status = static_cast<int>(code);   // > 0: the first exact zero pivot
            detail::read_diagonal(diag, a, ns, "lu_factor");
        },
        [](T d) { return ::mtl::detail::pivot_unusable(d); },
        [&](auto& H) {
            on_host = true;   // the host routine fills pivot itself
            return host_factor(H, pivot);
        });
    if (!on_host)
        for (std::size_t i = 0; i < ns; ++i) pivot[i] = static_cast<Size>(ipiv[i] - 1);   // 1-based
    return info;
}

/// lu_solve on the GPU: x = A^-1 b from the factor F and pivots of getrf (or
/// of the host lu_factor, whose factor and pivots are the same form). A
/// row-major factor is transposed into column-major scratch for the solve.
template <typename M, typename Size, typename VX, typename VB>
void getrs(const M& F, const std::vector<Size>& pivot, VX& x, const VB& b) {
    using T = typename M::value_type;
    // rocSOLVER solves in place in x, after b is copied there: x may be b
    // itself, but not part of it, nor part of the factor.
    if (detail::shares_storage(x, F) || (detail::shares_storage(x, b) && x.data() != b.data())) {
        VX t(x.size());
        getrs(F, pivot, t, b);
        ::mtl::copy(t, x);
        return;
    }
    const auto ns = static_cast<std::size_t>(F.num_rows());
    if (F.num_cols() != F.num_rows()) throw std::invalid_argument("lu_solve: the factor is not square");
    if (pivot.size() != ns || x.size() != ns || b.size() != ns)
        throw std::invalid_argument("lu_solve: the factor, pivots and vectors differ in size");
    const auto n = detail::to_int(ns, "lu_solve");
    if (ns == 0) return;
    std::vector<rocblas_int> ipiv(ns);
    for (std::size_t i = 0; i < ns; ++i) {
        if (static_cast<std::size_t>(pivot[i]) >= ns) throw std::invalid_argument("lu_solve: a pivot is out of range");
        ipiv[i] = static_cast<rocblas_int>(pivot[i]) + 1;   // 1-based
    }
    detail::scratch<rocblas_int> dpiv(ns);
    runtime::hip::check(hipMemcpy(dpiv.p, ipiv.data(), ns * sizeof(rocblas_int), hipMemcpyDefault), "lu_solve");
    if (x.data() != b.data())
        runtime::hip::check(hipMemcpy(x.data(), b.data(), ns * sizeof(T), hipMemcpyDefault), "lu_solve");
    detail::scratch<T> col(detail::row_major_v<M> ? ns * ns : 0);
    const T* f = F.data();
    if constexpr (detail::row_major_v<M>) {
        detail::check_lib(detail::transpose(detail::handle(), n, F.data(), col.p), "rocblas geam");
        f = col.p;
    }
    detail::check_lib(detail::getrs(detail::handle(), n, f, dpiv.p, x.data()), "rocsolver getrs");
    detail::finish("lu_solve");
}

/// cholesky_factor on the GPU: A = L*L^T, with L in the lower triangle of A.
/// host_factor(H) is the host cholesky_factor, for the fallback. A row-major
/// A needs no transpose: rocSOLVER sees its column-major transpose, whose
/// upper factor U = L^T lies where L does in A. The other triangle is left as
/// it was, as the host routine leaves it.
template <typename M, typename HostFactor>
int potrf(M& A, HostFactor&& host_factor) {
    using T = typename M::value_type;
    const auto ns = static_cast<std::size_t>(A.num_rows());
    if (A.num_cols() != A.num_rows()) throw std::invalid_argument("cholesky_factor: the matrix is not square");
    const auto n = detail::to_int(ns, "cholesky_factor");
    if (ns == 0) return 0;
    constexpr rocblas_fill uplo = detail::row_major_v<M> ? rocblas_fill_upper : rocblas_fill_lower;
    return ::mtl::interface::detail::factor_or_fall_back(
        A,
        [&](const M&, T* diag, int& status) {
            T* a = A.data();   // equal to its saved copy: factored in place
            detail::scratch<rocblas_int> dinfo(1);
            detail::check_lib(detail::potrf(detail::handle(), uplo, n, a, dinfo.p), "rocsolver potrf");
            detail::finish("cholesky_factor");
            rocblas_int code = 0;
            detail::read_back(&code, dinfo.p, 1, "cholesky_factor");
            status = static_cast<int>(code);   // > 0: the leading minor that is not positive definite
            detail::read_diagonal(diag, a, ns, "cholesky_factor");
        },
        [](T d) { return !(d > T(0)); },   // the host's test: a NaN fails it too
        [&](auto& H) { return host_factor(H); });
}

/// cholesky_solve on the GPU: x = A^-1 b from the factor of potrf (or of the
/// host cholesky_factor).
template <typename M, typename VX, typename VB>
void potrs(const M& F, VX& x, const VB& b) {
    using T = typename M::value_type;
    if (detail::shares_storage(x, F) || (detail::shares_storage(x, b) && x.data() != b.data())) {
        VX t(x.size());
        potrs(F, t, b);
        ::mtl::copy(t, x);
        return;
    }
    const auto ns = static_cast<std::size_t>(F.num_rows());
    if (F.num_cols() != F.num_rows()) throw std::invalid_argument("cholesky_solve: the factor is not square");
    if (x.size() != ns || b.size() != ns)
        throw std::invalid_argument("cholesky_solve: the factor and vectors differ in size");
    const auto n = detail::to_int(ns, "cholesky_solve");
    if (ns == 0) return;
    constexpr rocblas_fill uplo = detail::row_major_v<M> ? rocblas_fill_upper : rocblas_fill_lower;
    if (x.data() != b.data())
        runtime::hip::check(hipMemcpy(x.data(), b.data(), ns * sizeof(T), hipMemcpyDefault), "cholesky_solve");
    detail::check_lib(detail::potrs(detail::handle(), uplo, n, F.data(), x.data()), "rocsolver potrs");
    detail::finish("cholesky_solve");
}

} // namespace mtl::interface::hip

#endif // MTL5_HAS_HIP
