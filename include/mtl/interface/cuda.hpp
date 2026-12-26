#pragma once
// MTL5 -- the CUDA backend: NVIDIA GPUs through cuBLAS and cuSOLVER (#1018)
//
// Enabled by -DMTL5_WITH_CUDA=ON, which finds the CUDA toolkit and defines
// MTL5_HAS_CUDA for code that links MTL5::cuda. The backend is header-only
// C++ over the C APIs of the CUDA runtime, cuBLAS and cuSOLVER: the host
// compiler builds it, and no nvcc is involved. Without it this header
// declares nothing.
//
// runtime::cuda (cuda_runtime.hpp) names its memory by pointers:
//   - memory_space::device<runtime::cuda>: cudaMalloc;
//   - memory_space::shared<runtime::cuda>: cudaMallocManaged;
//   - memory_space::pinned<runtime::cuda>: cudaMallocHost. Pinned memory is
//     host memory, so an operand there stays on the host path.
//
// Operations (phase 1, synchronous), for float and double operands all in
// CUDA device or shared memory, of one value type, in any mix of
// orientations:
//   - mult(A, B, C) through cublas<t>gemm, and mult(A, x, y) through
//     cublas<t>gemv;
//   - lu_factor and lu_solve through cusolverDn<t>getrf and <t>getrs;
//   - cholesky_factor and cholesky_solve through cusolverDn<t>potrf and
//     <t>potrs;
//   - eigenvalue_symmetric and eigen_symmetric through cusolverDn<t>syevd,
//     and the three forms of svd through cusolverDn<t>gesvd (#1087). Their
//     results are host containers, as their signatures fix.
//   - row_max, row_sum and row_sum_squares for a dense2D and a dense_vector
//     of float or double in CUDA memory, through MTL5's own kernel, compiled
//     by NVRTC at first use (cuda_rtc.hpp, #1123).
//
// cuBLAS and cuSOLVER read column-major storage, so a row-major matrix is its
// stored transpose: products pass the transpose flags that give the right
// result, a row-major C is computed as C^T = B^T A^T, a row-major LU is
// transposed into column-major scratch (cublas<t>geam) and back, and a
// row-major Cholesky is the upper factor of its stored transpose, which needs
// no transpose. A factorization falls back to the host routine as described
// in device_fallback.hpp, so its return code and factor are the host's.
//
// The eigensolver reads A's lower triangle, as the host's syev path does: a
// row-major A is the upper triangle of its stored transpose. gesvd takes only
// m >= n, so a wide matrix is transposed into scratch and its SVD read with U
// and V exchanged. An A with a NaN or infinite entry throws, as on the host
// (#853): cublas<t>asum finds it on the GPU, and only a non-finite sum, which
// a large finite matrix can also give, is checked entry by entry on the host.
#if defined(MTL5_HAS_CUDA)

#include <algorithm>
#include <climits>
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

#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <cusolverDn.h>

#include <mtl/detail/pivot_test.hpp>
#include <mtl/detail/row_reduction.hpp>
#include <mtl/detail/activation.hpp>
#include <mtl/detail/device_block_schemes.hpp>
#include <mtl/detail/gemm_op.hpp>
#include <mtl/detail/same_object.hpp>
#include <mtl/interface/cuda_rtc.hpp>
#include <mtl/interface/cuda_runtime.hpp>
#include <mtl/interface/device_fallback.hpp>
#include <mtl/interface/device_row_split.hpp>
#include <mtl/mat/block_matrix.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/memory/copy.hpp>
#include <mtl/memory/memory_space.hpp>
#include <mtl/memory/runtime.hpp>
#include <mtl/tag/orientation.hpp>
#include <mtl/vec/dense_vector.hpp>

namespace mtl::interface::cuda {

namespace detail {

/// CUDA memory the GPU can read: device or shared. pinned<cuda> is host
/// memory, which stays on the host path.
template <typename S>
inline constexpr bool cuda_space_v =
    std::is_same_v<::mtl::detail::runtime_of_space_t<S>, runtime::cuda> && static_cast<bool>(S::device_accessible);

template <typename T>
inline constexpr bool blas_type_v = std::is_same_v<T, float> || std::is_same_v<T, double>;

template <typename M>
struct is_cuda_dense2D : std::false_type {};
template <typename T, typename P>
struct is_cuda_dense2D<mat::dense2D<T, P>>
    : std::bool_constant<blas_type_v<T> && cuda_space_v<::mtl::detail::memory_space_of_t<P>>> {};

template <typename V>
struct is_cuda_dense_vector : std::false_type {};
template <typename T, typename P>
struct is_cuda_dense_vector<vec::dense_vector<T, P>>
    : std::bool_constant<blas_type_v<T> && cuda_space_v<::mtl::detail::memory_space_of_t<P>>> {};

template <typename A, typename B>
inline constexpr bool same_value_v = std::is_same_v<typename A::value_type, typename B::value_type>;

template <typename M>
inline constexpr bool row_major_v = std::is_same_v<typename M::orientation, tag::row_major>;

inline void check_blas(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("runtime::cuda: ") + what + ": cuBLAS status " + std::to_string(int(s)));
}
inline void check_solver(cusolverStatus_t s, const char* what) {
    if (s != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error(std::string("runtime::cuda: ") + what + ": cuSOLVER status " + std::to_string(int(s)));
}

/// Wait for the device and surface an error from the work before it. Inside
/// a stream's scope (#1136) the work stays enqueued: only an error already
/// reported is surfaced, and stream::wait() reports the work's own.
inline void finish(const char* what) {
    if (runtime::cuda::current_stream() != nullptr) {
        runtime::cuda::check(cudaPeekAtLastError(), what);
        return;
    }
    runtime::cuda::check(cudaDeviceSynchronize(), what);
}

/// cuBLAS and cuSOLVER handles per thread and per device, created on first
/// use. A handle belongs to the device that was current when it was created,
/// and must not be shared between threads that use it at once, so each
/// thread keeps one pair for each device it has used.
struct library_handles {
    struct pair {
        int                device = 0;
        cublasHandle_t     blas   = nullptr;
        cusolverDnHandle_t solver = nullptr;
    };
    std::vector<pair> pairs;
    library_handles() = default;
    library_handles(const library_handles&) = delete;
    library_handles& operator=(const library_handles&) = delete;
    ~library_handles() {
        int current = 0;
        const bool restore = cudaGetDevice(&current) == cudaSuccess;
        for (auto& p : pairs) {
            (void)cudaSetDevice(p.device);   // a handle is destroyed on its device
            if (p.solver != nullptr) (void)cusolverDnDestroy(p.solver);
            if (p.blas != nullptr) (void)cublasDestroy(p.blas);
        }
        if (restore) (void)cudaSetDevice(current);
        (void)cudaGetLastError();
    }
    /// The calling thread's pair for the current device.
    pair& current() {
        int d = 0;
        runtime::cuda::check(cudaGetDevice(&d), "cudaGetDevice");
        for (auto& p : pairs)
            if (p.device == d) return p;
        pairs.push_back(pair{d, nullptr, nullptr});
        return pairs.back();
    }
};
inline library_handles& handles() {
    thread_local library_handles h;
    return h;
}
/// Destroys a stream's handles (#1136), from its destructor.
inline void release_stream_libraries(runtime::cuda::stream_state& st) noexcept {
    if (st.solver != nullptr) (void)cusolverDnDestroy(static_cast<cusolverDnHandle_t>(st.solver));
    if (st.blas != nullptr) (void)cublasDestroy(static_cast<cublasHandle_t>(st.blas));
    st.solver = st.blas = nullptr;
}

/// The calling thread's handles for the current device, on the default
/// stream; inside a stream's scope (#1136), the stream's own, on it. A
/// handle never changes streams: one moved while work is pending on its
/// stream would share its workspace with the next.
inline cublasHandle_t blas() {
    if (runtime::cuda::stream_state* st = runtime::cuda::enqueue_target()) {
        if (st->blas == nullptr) {
            cublasHandle_t h = nullptr;
            check_blas(cublasCreate(&h), "cublasCreate");
            st->blas              = h;
            st->release_libraries = &release_stream_libraries;
            check_blas(cublasSetStream(h, st->handle), "cublasSetStream");
        }
        return static_cast<cublasHandle_t>(st->blas);
    }
    auto& p = handles().current();
    if (p.blas == nullptr) check_blas(cublasCreate(&p.blas), "cublasCreate");
    return p.blas;
}
inline cusolverDnHandle_t solver() {
    if (runtime::cuda::stream_state* st = runtime::cuda::enqueue_target()) {
        if (st->solver == nullptr) {
            cusolverDnHandle_t h = nullptr;
            check_solver(cusolverDnCreate(&h), "cusolverDnCreate");
            st->solver            = h;
            st->release_libraries = &release_stream_libraries;
            check_solver(cusolverDnSetStream(h, st->handle), "cusolverDnSetStream");
        }
        return static_cast<cusolverDnHandle_t>(st->solver);
    }
    auto& p = handles().current();
    if (p.solver == nullptr) check_solver(cusolverDnCreate(&p.solver), "cusolverDnCreate");
    return p.solver;
}

/// Runs kernel name on a grid of blocks of row_reduce_threads threads: the
/// launch function of device_row_split.hpp.
inline void launch_rows(const char* name, unsigned grid, void** args) {
    launch(name, grid, interface::detail::row_reduce_threads, args);
}

/// Device scratch of n elements, freed on scope exit: inside a stream's
/// scope, once the stream's work is done.
template <typename T>
struct scratch {
    T* p = nullptr;
    explicit scratch(std::size_t n) {
        if (n != 0) runtime::cuda::check(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)), "scratch");
    }
    scratch(const scratch&) = delete;
    scratch& operator=(const scratch&) = delete;
    ~scratch() { runtime::cuda::release(p); }
};

/// A dimension as the libraries take it: an int.
inline int to_int(std::size_t n, const char* what) {
    if (n > static_cast<std::size_t>(INT_MAX))
        throw std::length_error(std::string(what) + ": cuBLAS and cuSOLVER take dimensions as int");
    return static_cast<int>(n);
}

// The libraries' entry points by value type.
inline cublasStatus_t gemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                           const float* al, const float* A, int lda, const float* B, int ldb, const float* be,
                           float* C, int ldc) {
    return cublasSgemm(h, ta, tb, m, n, k, al, A, lda, B, ldb, be, C, ldc);
}
inline cublasStatus_t gemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                           const double* al, const double* A, int lda, const double* B, int ldb, const double* be,
                           double* C, int ldc) {
    return cublasDgemm(h, ta, tb, m, n, k, al, A, lda, B, ldb, be, C, ldc);
}
inline cublasStatus_t gemm_strided_batched(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n,
                                           int k, const float* al, const float* A, int lda, long long sa,
                                           const float* B, int ldb, long long sb, const float* be, float* C, int ldc,
                                           long long sc, int batch) {
    return cublasSgemmStridedBatched(h, ta, tb, m, n, k, al, A, lda, sa, B, ldb, sb, be, C, ldc, sc, batch);
}
inline cublasStatus_t gemm_strided_batched(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n,
                                           int k, const double* al, const double* A, int lda, long long sa,
                                           const double* B, int ldb, long long sb, const double* be, double* C,
                                           int ldc, long long sc, int batch) {
    return cublasDgemmStridedBatched(h, ta, tb, m, n, k, al, A, lda, sa, B, ldb, sb, be, C, ldc, sc, batch);
}
inline cublasStatus_t gemm_batched(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                                   const float* al, const float* const* A, int lda, const float* const* B, int ldb,
                                   const float* be, float* const* C, int ldc, int batch) {
    return cublasSgemmBatched(h, ta, tb, m, n, k, al, A, lda, B, ldb, be, C, ldc, batch);
}
inline cublasStatus_t gemm_batched(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                                   const double* al, const double* const* A, int lda, const double* const* B, int ldb,
                                   const double* be, double* const* C, int ldc, int batch) {
    return cublasDgemmBatched(h, ta, tb, m, n, k, al, A, lda, B, ldb, be, C, ldc, batch);
}
inline cublasStatus_t scal(cublasHandle_t h, int n, const float* al, float* x) { return cublasSscal(h, n, al, x, 1); }
inline cublasStatus_t scal(cublasHandle_t h, int n, const double* al, double* x) { return cublasDscal(h, n, al, x, 1); }
inline cublasStatus_t gemv(cublasHandle_t h, cublasOperation_t t, int m, int n, const float* al, const float* A,
                           int lda, const float* x, const float* be, float* y) {
    return cublasSgemv(h, t, m, n, al, A, lda, x, 1, be, y, 1);
}
inline cublasStatus_t gemv(cublasHandle_t h, cublasOperation_t t, int m, int n, const double* al, const double* A,
                           int lda, const double* x, const double* be, double* y) {
    return cublasDgemv(h, t, m, n, al, A, lda, x, 1, be, y, 1);
}
/// C (n x n, column-major) = A^T, for a column-major n x n A.
inline cublasStatus_t transpose(cublasHandle_t h, int n, const float* A, float* C) {
    const float one = 1.0f, zero = 0.0f;
    return cublasSgeam(h, CUBLAS_OP_T, CUBLAS_OP_N, n, n, &one, A, n, &zero, A, n, C, n);
}
inline cublasStatus_t transpose(cublasHandle_t h, int n, const double* A, double* C) {
    const double one = 1.0, zero = 0.0;
    return cublasDgeam(h, CUBLAS_OP_T, CUBLAS_OP_N, n, n, &one, A, n, &zero, A, n, C, n);
}
inline cusolverStatus_t getrf_size(cusolverDnHandle_t h, int n, float* A, int* lwork) {
    return cusolverDnSgetrf_bufferSize(h, n, n, A, n, lwork);
}
inline cusolverStatus_t getrf_size(cusolverDnHandle_t h, int n, double* A, int* lwork) {
    return cusolverDnDgetrf_bufferSize(h, n, n, A, n, lwork);
}
inline cusolverStatus_t getrf(cusolverDnHandle_t h, int n, float* A, float* work, int* ipiv, int* info) {
    return cusolverDnSgetrf(h, n, n, A, n, work, ipiv, info);
}
inline cusolverStatus_t getrf(cusolverDnHandle_t h, int n, double* A, double* work, int* ipiv, int* info) {
    return cusolverDnDgetrf(h, n, n, A, n, work, ipiv, info);
}
inline cusolverStatus_t getrs(cusolverDnHandle_t h, int n, const float* A, const int* ipiv, float* B, int* info) {
    return cusolverDnSgetrs(h, CUBLAS_OP_N, n, 1, A, n, ipiv, B, n, info);
}
inline cusolverStatus_t getrs(cusolverDnHandle_t h, int n, const double* A, const int* ipiv, double* B, int* info) {
    return cusolverDnDgetrs(h, CUBLAS_OP_N, n, 1, A, n, ipiv, B, n, info);
}
inline cusolverStatus_t potrf_size(cusolverDnHandle_t h, cublasFillMode_t u, int n, float* A, int* lwork) {
    return cusolverDnSpotrf_bufferSize(h, u, n, A, n, lwork);
}
inline cusolverStatus_t potrf_size(cusolverDnHandle_t h, cublasFillMode_t u, int n, double* A, int* lwork) {
    return cusolverDnDpotrf_bufferSize(h, u, n, A, n, lwork);
}
inline cusolverStatus_t potrf(cusolverDnHandle_t h, cublasFillMode_t u, int n, float* A, float* work, int lwork,
                              int* info) {
    return cusolverDnSpotrf(h, u, n, A, n, work, lwork, info);
}
inline cusolverStatus_t potrf(cusolverDnHandle_t h, cublasFillMode_t u, int n, double* A, double* work, int lwork,
                              int* info) {
    return cusolverDnDpotrf(h, u, n, A, n, work, lwork, info);
}
inline cusolverStatus_t potrs(cusolverDnHandle_t h, cublasFillMode_t u, int n, const float* A, float* B, int* info) {
    return cusolverDnSpotrs(h, u, n, 1, A, n, B, n, info);
}
inline cusolverStatus_t potrs(cusolverDnHandle_t h, cublasFillMode_t u, int n, const double* A, double* B,
                              int* info) {
    return cusolverDnDpotrs(h, u, n, 1, A, n, B, n, info);
}

inline cublasStatus_t asum(cublasHandle_t h, int n, const float* x, float* r) { return cublasSasum(h, n, x, 1, r); }
inline cublasStatus_t asum(cublasHandle_t h, int n, const double* x, double* r) {
    return cublasDasum(h, n, x, 1, r);
}
/// C (rows x cols, column-major) = op(A), for a column-major A of leading
/// dimension lda. B is C itself, unread since beta is 0.
inline cublasStatus_t copy_op(cublasHandle_t h, cublasOperation_t t, int rows, int cols, const float* A, int lda,
                              float* C) {
    const float one = 1.0f, zero = 0.0f;
    return cublasSgeam(h, t, CUBLAS_OP_N, rows, cols, &one, A, lda, &zero, C, rows, C, rows);
}
inline cublasStatus_t copy_op(cublasHandle_t h, cublasOperation_t t, int rows, int cols, const double* A, int lda,
                              double* C) {
    const double one = 1.0, zero = 0.0;
    return cublasDgeam(h, t, CUBLAS_OP_N, rows, cols, &one, A, lda, &zero, C, rows, C, rows);
}
inline cusolverStatus_t syevd_size(cusolverDnHandle_t h, cusolverEigMode_t z, cublasFillMode_t u, int n,
                                   const float* A, const float* W, int* lwork) {
    return cusolverDnSsyevd_bufferSize(h, z, u, n, A, n, W, lwork);
}
inline cusolverStatus_t syevd_size(cusolverDnHandle_t h, cusolverEigMode_t z, cublasFillMode_t u, int n,
                                   const double* A, const double* W, int* lwork) {
    return cusolverDnDsyevd_bufferSize(h, z, u, n, A, n, W, lwork);
}
inline cusolverStatus_t syevd(cusolverDnHandle_t h, cusolverEigMode_t z, cublasFillMode_t u, int n, float* A,
                              float* W, float* work, int lwork, int* info) {
    return cusolverDnSsyevd(h, z, u, n, A, n, W, work, lwork, info);
}
inline cusolverStatus_t syevd(cusolverDnHandle_t h, cusolverEigMode_t z, cublasFillMode_t u, int n, double* A,
                              double* W, double* work, int lwork, int* info) {
    return cusolverDnDsyevd(h, z, u, n, A, n, W, work, lwork, info);
}
inline cusolverStatus_t gesvd_size(cusolverDnHandle_t h, int m, int n, const float*, int* lwork) {
    return cusolverDnSgesvd_bufferSize(h, m, n, lwork);
}
inline cusolverStatus_t gesvd_size(cusolverDnHandle_t h, int m, int n, const double*, int* lwork) {
    return cusolverDnDgesvd_bufferSize(h, m, n, lwork);
}
inline cusolverStatus_t gesvd(cusolverDnHandle_t h, signed char ju, signed char jv, int m, int n, float* A, float* S,
                              float* U, float* VT, float* work, int lwork, int* info) {
    return cusolverDnSgesvd(h, ju, jv, m, n, A, m, S, U, m, VT, n, work, lwork, nullptr, info);
}
inline cusolverStatus_t gesvd(cusolverDnHandle_t h, signed char ju, signed char jv, int m, int n, double* A, double* S,
                              double* U, double* VT, double* work, int lwork, int* info) {
    return cusolverDnDgesvd(h, ju, jv, m, n, A, m, S, U, m, VT, n, work, lwork, nullptr, info);
}

/// Whether two containers' elements share bytes. CUDA's unified virtual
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
/// device, and has read them when it returns: on the default stream as
/// cudaMemcpy does, or inside a stream's scope (#1136) on the stream, which
/// is then waited for, since an asynchronous copy from pageable memory may
/// read it after the call.
inline void upload(void* dst, const void* src, std::size_t bytes, const char* what) {
    const cudaStream_t s = runtime::cuda::current_stream();
    runtime::cuda::check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s), what);
    if (s != nullptr) runtime::cuda::check(cudaStreamSynchronize(s), what);
}

template <typename T>
void read_back(T* dst, const T* src, std::size_t n, const char* what) {
    runtime::cuda::check(cudaMemcpy(dst, src, n * sizeof(T), cudaMemcpyDefault), what);
}

/// The n diagonal entries of the n x n matrix at a, in either orientation.
template <typename T>
void read_diagonal(T* diag, const T* a, std::size_t n, const char* what) {
    runtime::cuda::check(cudaMemcpy2D(diag, sizeof(T), a, (n + 1) * sizeof(T), sizeof(T), n, cudaMemcpyDefault), what);
}

/// Throws std::invalid_argument, as detail::require_finite does on the host,
/// if A has a NaN or infinite entry. The sum of |a| over A is taken on the
/// GPU, in pieces that fit cuBLAS's int length; a NaN or an infinity makes it
/// non-finite. So can a large finite A, so then the host reads A and decides.
template <typename M>
void require_finite(const M& A, const char* who) {
    using T            = typename M::value_type;
    const std::size_t size = static_cast<std::size_t>(A.num_rows()) * static_cast<std::size_t>(A.num_cols());
    const T* a = A.data();
    T total = T(0);
    for (std::size_t at = 0; at < size;) {
        const std::size_t len = std::min<std::size_t>(size - at, static_cast<std::size_t>(INT_MAX));
        T part = T(0);
        check_blas(asum(blas(), static_cast<int>(len), a + at, &part), "cublas asum");
        total += part;
        at += len;
    }
    if (total - total == T(0)) return;
    std::vector<T> h(size);
    read_back(h.data(), a, size, who);
    for (const T& x : h)
        if (!(x - x == T(0))) throw std::invalid_argument(std::string(who) + ": matrix has a NaN or infinite entry");
}


/// The type of a temporary for result M: M's element type, orientation, index
/// base and size type, in cuda's own device memory, which allocates. M's own
/// space may describe a caller's storage only (#1121), as in vulkan.hpp.
template <typename M>
struct temporary_of;
template <typename V, typename P>
struct temporary_of<mat::dense2D<V, P>> {
    using type = mat::dense2D<V, mat::parameters<typename P::orientation, typename P::index_type,
                                                 mat::non_fixed::dimensions, tag::on_heap, typename P::size_type,
                                                 memory_space::device<runtime::cuda>>>;
};
template <typename V, typename P>
struct temporary_of<vec::dense_vector<V, P>> {
    using type = vec::dense_vector<V, vec::parameters<typename P::orientation, vec::non_fixed::dimension,
                                                      tag::on_heap, typename P::size_type,
                                                      memory_space::device<runtime::cuda>>>;
};
template <typename M>
using temporary_of_t = typename temporary_of<M>::type;

} // namespace detail

/// Whether mult<Accumulator>(A, B, C) runs on CUDA: dense2D<float> or
/// dense2D<double> operands of one value type, all in CUDA memory, under the
/// default accumulator.
template <typename Accumulator, typename MA, typename MB, typename MC>
inline constexpr bool gemm_dispatches_v = [] {
    if constexpr (std::is_void_v<Accumulator> && detail::is_cuda_dense2D<MA>::value
                  && detail::is_cuda_dense2D<MB>::value && detail::is_cuda_dense2D<MC>::value)
        return detail::same_value_v<MA, MB> && detail::same_value_v<MA, MC>;
    else
        return false;
}();

/// Whether mult<Accumulator>(A, x, y) runs on CUDA.
template <typename Accumulator, typename M, typename VIn, typename VOut>
inline constexpr bool gemv_dispatches_v = [] {
    if constexpr (std::is_void_v<Accumulator> && detail::is_cuda_dense2D<M>::value
                  && detail::is_cuda_dense_vector<VIn>::value && detail::is_cuda_dense_vector<VOut>::value)
        return detail::same_value_v<M, VIn> && detail::same_value_v<M, VOut>;
    else
        return false;
}();

/// Whether lu_factor<Accumulator>(A, pivot) and cholesky_factor<Accumulator>(A)
/// run on CUDA.
template <typename Accumulator, typename M>
inline constexpr bool factor_dispatches_v = std::is_void_v<Accumulator> && detail::is_cuda_dense2D<M>::value;

/// Whether lu_solve<Accumulator>(F, pivot, x, b) and
/// cholesky_solve<Accumulator>(F, x, b) run on CUDA.
template <typename Accumulator, typename M, typename VX, typename VB>
inline constexpr bool solve_dispatches_v = [] {
    if constexpr (factor_dispatches_v<Accumulator, M> && detail::is_cuda_dense_vector<VX>::value
                  && detail::is_cuda_dense_vector<VB>::value)
        return detail::same_value_v<M, VX> && detail::same_value_v<M, VB>;
    else
        return false;
}();

/// Whether eigenvalue_symmetric<Accumulator>(A), eigen_symmetric<Accumulator>(A)
/// and svd<Accumulator>(A, ...) run on CUDA (#1087).
template <typename Accumulator, typename M>
inline constexpr bool eigen_dispatches_v = factor_dispatches_v<Accumulator, M>;
template <typename Accumulator, typename M>
inline constexpr bool svd_dispatches_v = factor_dispatches_v<Accumulator, M>;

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
        runtime::cuda::zero_bytes(C.data(), ms * ns * sizeof(T), "mult");
        detail::finish("mult");
        return;
    }
    const int m = detail::to_int(ms, "mult"), n = detail::to_int(ns, "mult"), k = detail::to_int(ks, "mult");
    const T one = T(1), zero = T(0);
    constexpr bool a_row = detail::row_major_v<MA>, b_row = detail::row_major_v<MB>;
    if constexpr (!detail::row_major_v<MC>) {
        // C (m x n) = op(A) op(B): a row-major operand is its stored
        // transpose, so it is used transposed.
        detail::check_blas(detail::gemm(detail::blas(), a_row ? CUBLAS_OP_T : CUBLAS_OP_N,
                                        b_row ? CUBLAS_OP_T : CUBLAS_OP_N, m, n, k, &one, A.data(), a_row ? k : m,
                                        B.data(), b_row ? n : k, &zero, C.data(), m),
                           "cublas gemm");
    } else {
        // A row-major C is stored as C^T (n x m) = B^T A^T: a column-major
        // operand is now the one used transposed.
        detail::check_blas(detail::gemm(detail::blas(), b_row ? CUBLAS_OP_N : CUBLAS_OP_T,
                                        a_row ? CUBLAS_OP_N : CUBLAS_OP_T, n, m, k, &one, B.data(), b_row ? n : k,
                                        A.data(), a_row ? k : m, &zero, C.data(), n),
                           "cublas gemm");
    }
    detail::finish("mult");
}

namespace detail {
// One operand of a batched gemm as the column-major library sees it: op(X_i)
// = op(buffer_i), with buffer_i's leading dimension and the step from
// buffer_i to buffer_i+1. X holds its batch stacked along its rows, each X_i
// r x c; t says whether the product uses X_i transposed.
struct batch_operand {
    cublasOperation_t op;
    std::size_t       ld, stride;
};
template <typename M>
batch_operand strided_operand(std::size_t r, std::size_t c, std::size_t batch, bool t) {
    constexpr cublasOperation_t N = CUBLAS_OP_N, Tr = CUBLAS_OP_T;
    if constexpr (row_major_v<M>)   // X_i is contiguous; read column-major it is X_i^T
        return {t ? N : Tr, c, r * c};
    else                            // X_i starts r rows on, in columns of batch * r
        return {t ? Tr : N, batch * r, r};
}
inline cublasOperation_t flip(cublasOperation_t op) { return op == CUBLAS_OP_N ? CUBLAS_OP_T : CUBLAS_OP_N; }

// Device memory for the batched call's pointer arrays, freed on every path.
struct device_array {
    void* p = nullptr;
    explicit device_array(std::size_t bytes) { runtime::cuda::check(cudaMalloc(&p, bytes), "mult_batched"); }
    ~device_array() { runtime::cuda::release(p); }
    device_array(const device_array&)            = delete;
    device_array& operator=(const device_array&) = delete;
};
} // namespace detail

/// Whether mult_strided_batched(alpha, A, B, beta, C, batch, ...) runs on
/// CUDA (#1119): three dense2D of one value type in CUDA memory, C writable.
template <typename MA, typename MB, typename MC>
inline constexpr bool gemm_strided_batched_dispatches_v = [] {
    if constexpr (detail::is_cuda_dense2D<MA>::value && detail::is_cuda_dense2D<MB>::value &&
                  detail::is_cuda_dense2D<MC>::value)
        return detail::same_value_v<MA, MB> && detail::same_value_v<MA, MC> && !MC::read_only;
    else
        return false;
}();

/// Whether mult_batched(alpha, A, B, beta, C, ...) runs on CUDA (#1119),
/// for ranges of these matrix types.
template <typename MA, typename MB, typename MC>
inline constexpr bool gemm_batched_dispatches_v = gemm_strided_batched_dispatches_v<MA, MB, MC>;

/// C_i = alpha op(A_i) op(B_i) + beta C_i on the GPU, every i in one
/// cublas?gemmStridedBatched. The caller (mtl::mult_strided_batched) has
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
            runtime::cuda::zero_bytes(C.data(), batch * ms * ns * sizeof(T), what);
            detail::finish(what);
        } else if (beta != T(1)) {
            const int len = detail::to_int(batch * ms * ns, what);
            detail::check_blas(detail::scal(detail::blas(), len, &beta, C.data()), "cublas scal");
            detail::finish(what);
        }
        return;
    }
    const int m = detail::to_int(ms, what), n = detail::to_int(ns, what), k = detail::to_int(ks, what);
    const int count = detail::to_int(batch, what);
    const auto a = detail::strided_operand<MA>(ar, ac, batch, ta);
    const auto b = detail::strided_operand<MB>(br, bc, batch, tb);
    const auto ll = [](std::size_t v) { return static_cast<long long>(v); };
    if constexpr (!detail::row_major_v<MC>) {
        // C_i (m x n) starts m rows on, in columns of batch * m.
        detail::check_blas(detail::gemm_strided_batched(detail::blas(), a.op, b.op, m, n, k, &alpha, A.data(),
                                                        detail::to_int(a.ld, what), ll(a.stride), B.data(),
                                                        detail::to_int(b.ld, what), ll(b.stride), &beta, C.data(),
                                                        detail::to_int(batch * ms, what), ll(ms), count),
                           "cublas gemm strided batched");
    } else {
        // A row-major C_i is stored as C_i^T (n x m) = op(B_i)^T op(A_i)^T.
        detail::check_blas(detail::gemm_strided_batched(detail::blas(), detail::flip(b.op), detail::flip(a.op), n, m,
                                                        k, &alpha, B.data(), detail::to_int(b.ld, what), ll(b.stride),
                                                        A.data(), detail::to_int(a.ld, what), ll(a.stride), &beta,
                                                        C.data(), n, ll(ms * ns), count),
                           "cublas gemm strided batched");
    }
    detail::finish(what);
}

/// C_i = alpha op(A_i) op(B_i) + beta C_i on the GPU for ranges of matrices,
/// every i in one cublas?gemmBatched. The caller (mtl::mult_batched) has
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
            if (beta == T(0)) runtime::cuda::zero_bytes(c.data(), ms * ns * sizeof(T), what);
            else if (beta != T(1))
                detail::check_blas(detail::scal(detail::blas(), detail::to_int(ms * ns, what), &beta, c.data()),
                                   "cublas scal");
        }
        detail::finish(what);
        return;
    }
    const int m = detail::to_int(ms, what), n = detail::to_int(ns, what), k = detail::to_int(ks, what);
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
        detail::check_blas(detail::gemm_batched(detail::blas(), a.op, b.op, m, n, k, &alpha, A_,
                                                detail::to_int(a.ld, what), B_, detail::to_int(b.ld, what), &beta, C_,
                                                m, count),
                           "cublas gemm batched");
    } else {
        detail::check_blas(detail::gemm_batched(detail::blas(), detail::flip(b.op), detail::flip(a.op), n, m, k,
                                                &alpha, B_, detail::to_int(b.ld, what), A_,
                                                detail::to_int(a.ld, what), &beta, C_, n, count),
                           "cublas gemm batched");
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
        runtime::cuda::zero_bytes(y.data(), ms * sizeof(T), "mult");
        detail::finish("mult");
        return;
    }
    const int m = detail::to_int(ms, "mult"), n = detail::to_int(ns, "mult");
    const T one = T(1), zero = T(0);
    if constexpr (detail::row_major_v<M>)   // stored as A^T (n x m): use it transposed
        detail::check_blas(detail::gemv(detail::blas(), CUBLAS_OP_T, n, m, &one, A.data(), n, x.data(), &zero, y.data()),
                           "cublas gemv");
    else
        detail::check_blas(detail::gemv(detail::blas(), CUBLAS_OP_N, m, n, &one, A.data(), m, x.data(), &zero, y.data()),
                           "cublas gemv");
    detail::finish("mult");
}

/// A row longer than the row block (default 16 * 1024) is split across
/// blocks of threads in the row reductions, softmax and norms, when the
/// matrix has fewer than 64 rows (#1174, device_row_split.hpp). For tests:
/// set_row_block takes a multiple of 64 in [64, 65536] and returns the
/// previous block, or 0 for another value; row_split_runs counts the
/// operations that ran split.
inline std::size_t set_row_block(std::size_t block) {
    return interface::detail::row_split_set_block<runtime::cuda>(block);
}
inline std::size_t row_split_runs() { return interface::detail::row_split_state<runtime::cuda>::runs.load(); }

/// Whether row_max, row_sum and row_sum_squares<Accumulator>(A, r) run on
/// CUDA (#1123): a dense2D and a dense_vector of one value type, float or
/// double, in CUDA memory the GPU reads, under the default accumulator.
template <typename Accumulator, typename M, typename V>
inline constexpr bool row_reduce_dispatches_v = [] {
    if constexpr (std::is_void_v<Accumulator> && detail::is_cuda_dense2D<M>::value
                  && detail::is_cuda_dense_vector<V>::value)
        return detail::same_value_v<M, V>;
    else
        return false;
}();

/// r[i] = the reduction of row i of A, on the GPU, through MTL5's kernel
/// (device_kernel_source.hpp), compiled by NVRTC at first use. The caller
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
        runtime::cuda::zero_bytes(r.data(), m * sizeof(T), "row reduction");
        detail::finish("row reduction");
        return;
    }
    if (m > static_cast<unsigned long long>(INT_MAX))
        throw std::length_error("row reduction: more rows than a CUDA grid has blocks");
    // A row-major A has its rows adjacent; a column-major one, its columns.
    unsigned long long rs = detail::row_major_v<M> ? n : 1, cs = detail::row_major_v<M> ? 1 : m;
    const T* a = A.data();
    T*       out = r.data();
    unsigned op = static_cast<unsigned>(kind);
    using split = interface::detail::row_split_state<runtime::cuda>;
    if (const std::size_t block = interface::detail::row_split_block<runtime::cuda>(m, n); block != 0) {   // #1174
        detail::scratch<T> s(interface::detail::row_reduce_split_scratch(m, interface::detail::row_split_blocks(n, block)));
        interface::detail::row_reduce_split(detail::launch_rows,
                                            std::is_same_v<T, float> ? "mtl5_srow_reduce_split" : "mtl5_drow_reduce_split",
                                            a, out, s.p, m, n, rs, cs, op, block);
        detail::finish("row reduction");
        split::runs.fetch_add(1);
        return;
    }
    void* args[] = {&a, &out, &m, &n, &rs, &cs, &op};
    detail::launch(std::is_same_v<T, float> ? "mtl5_srow_reduce" : "mtl5_drow_reduce", static_cast<unsigned>(m),
                   interface::detail::row_reduce_threads, args);
    detail::finish("row reduction");
}

namespace detail {
template <typename W>
struct is_cuda_block_matrix : std::false_type {};
template <typename S, typename Space>
struct is_cuda_block_matrix<mat::block_matrix<S, Space>>
    : std::bool_constant<cuda_space_v<Space> && ::mtl::detail::device_block_scheme_v<S> >= 0> {};
template <typename V>
inline constexpr bool is_cuda_float_vector_v = [] {
    if constexpr (is_cuda_dense_vector<V>::value) return std::is_same_v<typename V::value_type, float>;
    else return false;
}();
} // namespace detail

/// Whether mult(W, x, y) for a block_matrix W runs on CUDA (#1124): W in CUDA
/// memory in a scheme the kernel decodes, x and y float dense_vectors in
/// CUDA memory, y writable.
template <typename W, typename VX, typename VY>
inline constexpr bool block_gemv_dispatches_v = [] {
    if constexpr (detail::is_cuda_block_matrix<W>::value && detail::is_cuda_float_vector_v<VX> &&
                  detail::is_cuda_float_vector_v<VY>)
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
        runtime::cuda::zero_bytes(y.data(), rows * sizeof(float), "block gemv");
        detail::finish("block gemv");
        return;
    }
    if (rows > static_cast<unsigned long long>(INT_MAX))
        throw std::length_error("block gemv: more rows than a CUDA grid has blocks");
    unsigned scheme = static_cast<unsigned>(::mtl::detail::device_block_scheme_v<typename W::scheme_type>);
    unsigned long long row_bytes = A.blocks_per_row() * W::block_bytes;
    const unsigned char* w = A.bytes().data();
    const float* px = x.data();
    float* py = y.data();
    void* args[] = {&scheme, &w, &px, &py, &rows, &cols, &row_bytes};
    detail::launch("mtl5_block_gemv", static_cast<unsigned>(rows), interface::detail::row_reduce_threads, args);
    detail::finish("block gemv");
}

namespace detail {
template <typename M>
inline constexpr bool is_cuda_float_dense2D_v = [] {
    if constexpr (is_cuda_dense2D<M>::value) return std::is_same_v<typename M::value_type, float>;
    else return false;
}();
} // namespace detail

/// Whether mult(W, X, Y) for a block_matrix W runs on CUDA (#1124): W in
/// CUDA memory in a scheme the kernel decodes, X and Y dense2D<float> in
/// CUDA memory of either orientation, Y writable.
template <typename W, typename MX, typename MY>
inline constexpr bool block_gemm_dispatches_v = [] {
    if constexpr (detail::is_cuda_block_matrix<W>::value && detail::is_cuda_float_dense2D_v<MX> &&
                  detail::is_cuda_float_dense2D_v<MY>)
        return !MY::read_only;
    else
        return false;
}();

/// Y = W X on the GPU, through MTL5's kernel mtl5_block_gemm
/// (device_kernel_source.hpp), which decodes tiles of W in shared memory.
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
        throw std::length_error("block gemm: more columns than a CUDA grid has blocks");
    // A grid has at most 65535 blocks down: taller products go in blocks of rows.
    constexpr unsigned long long most_rows = 65535ull * 32;
    const float* px = X.data();
    for (unsigned long long i0 = 0; i0 < m; i0 += most_rows) {
        unsigned long long mb = std::min(most_rows, m - i0);
        const unsigned char* w = A.bytes().data() + i0 * row_bytes;
        float* py = Y.data() + i0 * y_rs;
        void* args[] = {&scheme, &w, &px, &py, &mb, &n, &k, &row_bytes, &x_rs, &x_cs, &y_rs, &y_cs};
        detail::launch("mtl5_block_gemm", static_cast<unsigned>(gx), static_cast<unsigned>((mb + 31) / 32), 256u,
                       args);
    }
    detail::finish("block gemm");
}

/// Whether gather_rows(W, tokens, Y) runs on CUDA (#1137): W a block_matrix in
/// CUDA memory in a scheme the kernels decode, Y a writable dense2D<float>
/// there, of either orientation.
template <typename W, typename MY>
inline constexpr bool block_gather_dispatches_v = [] {
    if constexpr (detail::is_cuda_block_matrix<W>::value && detail::is_cuda_float_dense2D_v<MY>)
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
    if (count > static_cast<unsigned long long>(INT_MAX))
        throw std::length_error("block gather: more rows than a CUDA grid has blocks");
    detail::scratch<unsigned> dt(tokens.size());
    detail::upload(dt.p, tokens.data(), tokens.size() * sizeof(unsigned), "block gather");
    unsigned scheme = static_cast<unsigned>(::mtl::detail::device_block_scheme_v<typename W::scheme_type>);
    unsigned long long row_bytes = A.blocks_per_row() * W::block_bytes;
    unsigned long long y_rs = detail::row_major_v<MY> ? cols : 1, y_cs = detail::row_major_v<MY> ? 1 : count;
    const unsigned char* w = A.bytes().data();
    const unsigned* t = dt.p;
    float* py = Y.data();
    void* args[] = {&scheme, &w, &t, &py, &count, &cols, &row_bytes, &y_rs, &y_cs};
    detail::launch("mtl5_block_gather", static_cast<unsigned>(count), interface::detail::row_reduce_threads, args);
    detail::finish("block gather");
}

/// Whether row_softmax(X, Y) runs on CUDA (#1120): two dense2D of one value
/// type, float or double, in CUDA memory the GPU reads.
template <typename MX, typename MY>
inline constexpr bool row_softmax_dispatches_v = [] {
    if constexpr (detail::is_cuda_dense2D<MX>::value && detail::is_cuda_dense2D<MY>::value)
        return detail::same_value_v<MX, MY>;
    else
        return false;
}();

/// Y = the softmax of each row of X, on the GPU, through MTL5's kernel
/// (device_kernel_source.hpp); under a causal mask (masked), over row i's
/// columns j <= i + offset. The caller (mtl::row_softmax) has checked the
/// shapes. Y may be X; any other Y that shares storage with X goes through a
/// temporary.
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
    if (m > static_cast<unsigned long long>(INT_MAX))
        throw std::length_error("row softmax: more rows than a CUDA grid has blocks");
    // A row-major matrix has its rows adjacent; a column-major one, its columns.
    unsigned long long xrs = detail::row_major_v<MX> ? n : 1, xcs = detail::row_major_v<MX> ? 1 : m;
    unsigned long long yrs = detail::row_major_v<MY> ? n : 1, ycs = detail::row_major_v<MY> ? 1 : m;
    const T* x = X.data();
    T*       y = Y.data();
    unsigned           mask = masked ? 1u : 0u;
    unsigned long long off  = offset;
    using split = interface::detail::row_split_state<runtime::cuda>;
    if (const std::size_t block = interface::detail::row_split_block<runtime::cuda>(m, n); block != 0) {   // #1174
        detail::scratch<T> s(interface::detail::row_softmax_split_scratch(m, interface::detail::row_split_blocks(n, block)));
        interface::detail::row_softmax_split(detail::launch_rows,
                                             std::is_same_v<T, float> ? "mtl5_srow_softmax_split" : "mtl5_drow_softmax_split",
                                             x, y, s.p, m, n, xrs, xcs, yrs, ycs, mask, off, block);
        detail::finish("row softmax");
        split::runs.fetch_add(1);
        return;
    }
    void* args[] = {&x, &y, &m, &n, &xrs, &xcs, &yrs, &ycs, &mask, &off};
    detail::launch(std::is_same_v<T, float> ? "mtl5_srow_softmax" : "mtl5_drow_softmax", static_cast<unsigned>(m),
                   interface::detail::row_reduce_threads, args);
    detail::finish("row softmax");
}

/// Whether row_layer_norm(X, gamma, beta, Y) and, with VB = VG,
/// row_rms_norm(X, gamma, Y) run on CUDA (#1121): two dense2D and two
/// dense_vector of one value type, float or double, in CUDA memory the GPU
/// reads.
template <typename MX, typename VG, typename VB, typename MY>
inline constexpr bool row_norm_dispatches_v = [] {
    if constexpr (detail::is_cuda_dense2D<MX>::value && detail::is_cuda_dense2D<MY>::value
                  && detail::is_cuda_dense_vector<VG>::value && detail::is_cuda_dense_vector<VB>::value)
        return detail::same_value_v<MX, MY> && detail::same_value_v<MX, VG> && detail::same_value_v<MX, VB>;
    else
        return false;
}();

/// Y = the layer norm (beta not null) or the RMS norm (beta null) of each
/// row of X, on the GPU, through MTL5's kernel (device_kernel_source.hpp),
/// compiled by NVRTC at first use. The caller (mtl::row_layer_norm and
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
    if (m > static_cast<unsigned long long>(INT_MAX))
        throw std::length_error("row norm: more rows than a CUDA grid has blocks");
    unsigned long long xrs = detail::row_major_v<MX> ? n : 1, xcs = detail::row_major_v<MX> ? 1 : m;
    unsigned long long yrs = detail::row_major_v<MY> ? n : 1, ycs = detail::row_major_v<MY> ? 1 : m;
    const T* x = X.data();
    const T* g = gamma.data();
    const T* b = beta != nullptr ? beta->data() : g;   // RMS norm: not read
    T*       y = Y.data();
    unsigned op = beta != nullptr ? 0u : 1u;
    T        e  = eps;
    using split = interface::detail::row_split_state<runtime::cuda>;
    if (const std::size_t block = interface::detail::row_split_block<runtime::cuda>(m, n); block != 0) {   // #1174
        detail::scratch<T> s(interface::detail::row_norm_split_scratch(m, interface::detail::row_split_blocks(n, block)));
        interface::detail::row_norm_split(detail::launch_rows,
                                          std::is_same_v<T, float> ? "mtl5_srow_norm_split" : "mtl5_drow_norm_split",
                                          x, g, b, y, s.p, m, n, xrs, xcs, yrs, ycs, op, e, block);
        detail::finish("row norm");
        split::runs.fetch_add(1);
        return;
    }
    void* args[] = {&x, &g, &b, &y, &m, &n, &xrs, &xcs, &yrs, &ycs, &op, &e};
    detail::launch(std::is_same_v<T, float> ? "mtl5_srow_norm" : "mtl5_drow_norm", static_cast<unsigned>(m),
                   interface::detail::row_reduce_threads, args);
    detail::finish("row norm");
}

namespace detail {
template <typename V, typename M>
constexpr bool epilogue_operand_v() {
    if constexpr (std::is_void_v<V>) return true;
    else if constexpr (is_cuda_dense_vector<V>::value) return same_value_v<V, M>;
    else return false;
}
template <typename R, typename M>
constexpr bool epilogue_residual_v() {
    if constexpr (std::is_void_v<R>) return true;
    else if constexpr (is_cuda_dense2D<R>::value) return same_value_v<R, M>;
    else return false;
}
} // namespace detail

/// Whether epilogue(C, b, act, R) and its parts run on CUDA (#1122): C a
/// dense2D of float or double in CUDA memory the GPU reads, b (when VB is
/// not void) a dense_vector and R (when MR is not void) a dense2D of the same
/// value type, there too.
template <typename MC, typename VB, typename MR>
inline constexpr bool epilogue_dispatches_v = [] {
    if constexpr (detail::is_cuda_dense2D<MC>::value)
        return detail::epilogue_operand_v<VB, MC>() && detail::epilogue_residual_v<MR, MC>();
    else
        return false;
}();

/// C = act(C + b) + R on the GPU, through MTL5's kernel (device_kernel_source.hpp),
/// compiled by NVRTC at first use; b and R may be null. The caller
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
    detail::launch(std::is_same_v<T, float> ? "mtl5_sepilogue" : "mtl5_depilogue", blocks,
                   interface::detail::row_reduce_threads, args);
    detail::finish("epilogue");
}

/// Whether rope(X, ...) runs on CUDA (#1137): X a dense2D of float or double
/// in CUDA memory the GPU reads, and the frequency factors (when VF is not
/// void) a dense_vector of the same value type, there too.
template <typename MX, typename VF>
inline constexpr bool rope_dispatches_v = [] {
    if constexpr (detail::is_cuda_dense2D<MX>::value)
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
            ::mtl::interface::cuda::rope(X, static_cast<const decltype(t)*>(&t), p);   // qualified: ADL finds mtl::detail::rope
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
    detail::launch(std::is_same_v<T, float> ? "mtl5_srope" : "mtl5_drope", blocks, interface::detail::row_reduce_threads,
                   args);
    detail::finish("rope");
}

/// Whether pixel_shuffle(X, grid_w, s, Y) runs on CUDA (#1148): X and Y dense2D
/// of one value type, float or double, in CUDA memory the GPU reads.
template <typename MX, typename MY>
inline constexpr bool pixel_shuffle_dispatches_v = [] {
    if constexpr (detail::is_cuda_dense2D<MX>::value && detail::is_cuda_dense2D<MY>::value)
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
        ::mtl::interface::cuda::pixel_shuffle(X, grid_w, s, t);   // qualified: ADL finds mtl::pixel_shuffle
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
    detail::launch(std::is_same_v<T, float> ? "mtl5_spixel_shuffle" : "mtl5_dpixel_shuffle", blocks,
                   interface::detail::row_reduce_threads, args);
    detail::finish("pixel shuffle");
}

/// Whether add_rows(X, T, Y) runs on CUDA for a dense table (#1148): X, T and
/// Y dense2D of one value type, float or double, in CUDA memory the GPU
/// reads.
template <typename MX, typename MT, typename MY>
inline constexpr bool add_rows_dispatches_v = [] {
    if constexpr (detail::is_cuda_dense2D<MX>::value && detail::is_cuda_dense2D<MT>::value &&
                  detail::is_cuda_dense2D<MY>::value)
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
        ::mtl::interface::cuda::add_rows(X, T, t);   // qualified: ADL finds mtl::add_rows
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
    detail::launch(std::is_same_v<V, float> ? "mtl5_sadd_rows" : "mtl5_dadd_rows", blocks,
                   interface::detail::row_reduce_threads, args);
    detail::finish("add rows");
}

/// Whether add_rows(X, T, Y) runs on CUDA for a block-quantized table (#1148):
/// T a block_matrix in CUDA memory in a scheme the kernels decode, X and Y
/// dense2D<float> there, of either orientation.
template <typename MX, typename W, typename MY>
inline constexpr bool block_add_rows_dispatches_v =
    detail::is_cuda_block_matrix<W>::value && detail::is_cuda_float_dense2D_v<MX> && detail::is_cuda_float_dense2D_v<MY>;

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
        ::mtl::interface::cuda::block_add_rows(X, T, t);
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
    detail::launch("mtl5_block_add_rows", blocks, interface::detail::row_reduce_threads, args);
    detail::finish("block add rows");
}

namespace detail {
template <typename M>
inline constexpr bool cuda_float_dense2D_v = [] {
    if constexpr (is_cuda_dense2D<M>::value)
        return std::is_same_v<typename M::value_type, float>;
    else
        return false;
}();

/// A binary16 KV cache in CUDA memory: a row-major dense2D<std::uint16_t>.
template <typename M>
struct is_cuda_half_cache : std::false_type {};
template <typename P>
struct is_cuda_half_cache<mat::dense2D<std::uint16_t, P>>
    : std::bool_constant<cuda_space_v<::mtl::detail::memory_space_of_t<P>> && std::is_same_v<typename P::orientation, tag::row_major>> {};
} // namespace detail

/// Whether kv_append runs on CUDA (#1137): K and V dense2D<float>, the caches
/// row-major dense2D<std::uint16_t>, all in CUDA memory.
template <typename MK, typename MV, typename MKc, typename MVc>
inline constexpr bool kv_append_dispatches_v = detail::cuda_float_dense2D_v<MK> && detail::cuda_float_dense2D_v<MV>
                                               && detail::is_cuda_half_cache<MKc>::value && detail::is_cuda_half_cache<MVc>::value;

/// Whether causal_attention runs on CUDA (#1137): Q and O dense2D<float>, the
/// caches row-major dense2D<std::uint16_t>, all in CUDA memory.
template <typename MQ, typename MKc, typename MVc, typename MO>
inline constexpr bool attention_dispatches_v = detail::cuda_float_dense2D_v<MQ> && detail::cuda_float_dense2D_v<MO>
                                               && detail::is_cuda_half_cache<MKc>::value && detail::is_cuda_half_cache<MVc>::value;

/// Whether self_attention runs on CUDA (#1148): Q, K, V and O dense2D<float>
/// in CUDA memory, in any orientation.
template <typename MQ, typename MK, typename MV, typename MO>
inline constexpr bool self_attention_dispatches_v = detail::cuda_float_dense2D_v<MQ> && detail::cuda_float_dense2D_v<MK>
                                                    && detail::cuda_float_dense2D_v<MV> && detail::cuda_float_dense2D_v<MO>;

/// Rows pos0 .. of the caches = K and V, rounded to binary16, through MTL5's
/// kernel (device_kernel_source.hpp). The caller (mtl::kv_append) has checked
/// the sizes, and that K has rows and columns. K or V over a cache's storage
/// is copied first.
template <typename MK, typename MV, typename MKc, typename MVc>
void kv_append(const MK& K, const MV& V, MKc& Kc, MVc& Vc, std::size_t pos0) {
    if (detail::shares_storage(Kc, Vc))
        throw std::invalid_argument("mtl::kv_append on CUDA: the K and V caches overlap");
    if (detail::shares_storage(Kc, K) || detail::shares_storage(Kc, V) || detail::shares_storage(Vc, K)
        || detail::shares_storage(Vc, V)) {
        detail::temporary_of_t<MK> k(K.num_rows(), K.num_cols());
        detail::temporary_of_t<MV> v(V.num_rows(), V.num_cols());
        ::mtl::copy(K, k);
        ::mtl::copy(V, v);
        ::mtl::interface::cuda::kv_append(k, v, Kc, Vc, pos0);   // qualified: ADL finds mtl::kv_append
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
    detail::launch("mtl5_kv_append", blocks, interface::detail::row_reduce_threads, args);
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
        throw std::invalid_argument("mtl::causal_attention on CUDA: head_dim " + std::to_string(head_dim) +
                                    " exceeds the kernel's 256");
    if (detail::shares_storage(O, Q) || detail::shares_storage(O, Kc) || detail::shares_storage(O, Vc)) {
        detail::temporary_of_t<MO> t(O.num_rows(), O.num_cols());
        ::mtl::interface::cuda::attention(Q, Kc, Vc, head_dim, pos0, scale, t);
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
    detail::launch("mtl5_attention", blocks, interface::detail::row_reduce_threads, args);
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
        throw std::invalid_argument("mtl::self_attention on CUDA: head_dim " + std::to_string(head_dim) +
                                    " exceeds the kernel's 256");
    if (detail::shares_storage(O, Q) || detail::shares_storage(O, K) || detail::shares_storage(O, V)) {
        detail::temporary_of_t<MO> t(O.num_rows(), O.num_cols());
        ::mtl::interface::cuda::self_attention(Q, K, V, head_dim, scale, t);   // qualified: ADL finds mtl::self_attention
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
    detail::launch("mtl5_self_attention", blocks, interface::detail::row_reduce_threads, args);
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
    const int n = detail::to_int(ns, "lu_factor");
    pivot.resize(ns);
    if (ns == 0) return 0;
    std::vector<int> ipiv(ns);
    bool on_host = false;
    const int info = ::mtl::interface::detail::factor_or_fall_back(
        A,
        [&](const M&, T* diag, int& status) {
            // A still equals its saved copy here, so it is factored in place.
            T* a = A.data();
            detail::scratch<T> col(detail::row_major_v<M> ? ns * ns : 0);
            T* f = a;
            if constexpr (detail::row_major_v<M>) {   // to column-major scratch
                detail::check_blas(detail::transpose(detail::blas(), n, a, col.p), "cublas geam");
                f = col.p;
            }
            int lwork = 0;
            detail::check_solver(detail::getrf_size(detail::solver(), n, f, &lwork), "cusolverDn getrf_bufferSize");
            detail::scratch<T> work(static_cast<std::size_t>(lwork));
            detail::scratch<int> dpiv(ns), dinfo(1);
            detail::check_solver(detail::getrf(detail::solver(), n, f, work.p, dpiv.p, dinfo.p), "cusolverDn getrf");
            if constexpr (detail::row_major_v<M>)   // and back
                detail::check_blas(detail::transpose(detail::blas(), n, f, a), "cublas geam");
            detail::finish("lu_factor");
            detail::read_back(ipiv.data(), dpiv.p, ns, "lu_factor");
            detail::read_back(&status, dinfo.p, 1, "lu_factor");
            if (status < 0) throw std::logic_error("lu_factor: cuSOLVER rejected an argument");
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
    // cuSOLVER solves in place in x, after b is copied there: x may be b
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
    const int n = detail::to_int(ns, "lu_solve");
    if (ns == 0) return;
    std::vector<int> ipiv(ns);
    for (std::size_t i = 0; i < ns; ++i) {
        if (static_cast<std::size_t>(pivot[i]) >= ns) throw std::invalid_argument("lu_solve: a pivot is out of range");
        ipiv[i] = static_cast<int>(pivot[i]) + 1;   // 1-based
    }
    detail::scratch<int> dpiv(ns), dinfo(1);
    runtime::cuda::check(cudaMemcpy(dpiv.p, ipiv.data(), ns * sizeof(int), cudaMemcpyDefault), "lu_solve");
    if (x.data() != b.data())
        runtime::cuda::check(cudaMemcpy(x.data(), b.data(), ns * sizeof(T), cudaMemcpyDefault), "lu_solve");
    detail::scratch<T> col(detail::row_major_v<M> ? ns * ns : 0);
    const T* f = F.data();
    if constexpr (detail::row_major_v<M>) {
        detail::check_blas(detail::transpose(detail::blas(), n, F.data(), col.p), "cublas geam");
        f = col.p;
    }
    detail::check_solver(detail::getrs(detail::solver(), n, f, dpiv.p, x.data(), dinfo.p), "cusolverDn getrs");
    detail::finish("lu_solve");
    int info = 0;
    detail::read_back(&info, dinfo.p, 1, "lu_solve");
    if (info != 0) throw std::logic_error("lu_solve: cuSOLVER rejected an argument");
}

/// cholesky_factor on the GPU: A = L*L^T, with L in the lower triangle of A.
/// host_factor(H) is the host cholesky_factor, for the fallback. A row-major
/// A needs no transpose: cuSOLVER sees its column-major transpose, whose
/// upper factor U = L^T lies where L does in A. The other triangle is left as
/// it was, as the host routine leaves it.
template <typename M, typename HostFactor>
int potrf(M& A, HostFactor&& host_factor) {
    using T = typename M::value_type;
    const auto ns = static_cast<std::size_t>(A.num_rows());
    if (A.num_cols() != A.num_rows()) throw std::invalid_argument("cholesky_factor: the matrix is not square");
    const int n = detail::to_int(ns, "cholesky_factor");
    if (ns == 0) return 0;
    constexpr cublasFillMode_t uplo = detail::row_major_v<M> ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER;
    return ::mtl::interface::detail::factor_or_fall_back(
        A,
        [&](const M&, T* diag, int& status) {
            T* a = A.data();   // equal to its saved copy: factored in place
            int lwork = 0;
            detail::check_solver(detail::potrf_size(detail::solver(), uplo, n, a, &lwork),
                                 "cusolverDn potrf_bufferSize");
            detail::scratch<T> work(static_cast<std::size_t>(lwork));
            detail::scratch<int> dinfo(1);
            detail::check_solver(detail::potrf(detail::solver(), uplo, n, a, work.p, lwork, dinfo.p), "cusolverDn potrf");
            detail::finish("cholesky_factor");
            detail::read_back(&status, dinfo.p, 1, "cholesky_factor");
            if (status < 0) throw std::logic_error("cholesky_factor: cuSOLVER rejected an argument");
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
    const int n = detail::to_int(ns, "cholesky_solve");
    if (ns == 0) return;
    constexpr cublasFillMode_t uplo = detail::row_major_v<M> ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER;
    if (x.data() != b.data())
        runtime::cuda::check(cudaMemcpy(x.data(), b.data(), ns * sizeof(T), cudaMemcpyDefault), "cholesky_solve");
    detail::scratch<int> dinfo(1);
    detail::check_solver(detail::potrs(detail::solver(), uplo, n, F.data(), x.data(), dinfo.p), "cusolverDn potrs");
    detail::finish("cholesky_solve");
    int info = 0;
    detail::read_back(&info, dinfo.p, 1, "cholesky_solve");
    if (info != 0) throw std::logic_error("cholesky_solve: cuSOLVER rejected an argument");
}

/// The eigenvalues of the symmetric matrix in A's lower triangle, ascending,
/// through cusolverDn<t>syevd; with Q, also its eigenvectors, column k for
/// eigenvalue k. who names the caller in errors. A is not changed: syevd
/// works on a device copy.
template <typename M>
vec::dense_vector<typename M::value_type> syevd(const M& A, mat::dense2D<typename M::value_type>* Q,
                                                const char* who) {
    using T = typename M::value_type;
    if (A.num_rows() != A.num_cols()) throw std::invalid_argument(std::string(who) + ": matrix must be square");
    const auto ns = static_cast<std::size_t>(A.num_rows());
    detail::require_finite(A, who);
    vec::dense_vector<T> w(ns);
    if (Q != nullptr) Q->change_dim(ns, ns);
    if (ns == 0) return w;
    const int n = detail::to_int(ns, who);
    // The lower triangle of A: of a row-major A's stored transpose, the upper.
    constexpr cublasFillMode_t uplo = detail::row_major_v<M> ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER;
    const cusolverEigMode_t    jobz = Q != nullptr ? CUSOLVER_EIG_MODE_VECTOR : CUSOLVER_EIG_MODE_NOVECTOR;
    detail::scratch<T> a(ns * ns), dw(ns);
    detail::scratch<int> dinfo(1);
    runtime::cuda::check(cudaMemcpy(a.p, A.data(), ns * ns * sizeof(T), cudaMemcpyDefault), who);
    int lwork = 0;
    detail::check_solver(detail::syevd_size(detail::solver(), jobz, uplo, n, a.p, dw.p, &lwork),
                         "cusolverDn syevd_bufferSize");
    detail::scratch<T> work(static_cast<std::size_t>(lwork));
    detail::check_solver(detail::syevd(detail::solver(), jobz, uplo, n, a.p, dw.p, work.p, lwork, dinfo.p),
                         "cusolverDn syevd");
    detail::finish(who);
    int info = 0;
    detail::read_back(&info, dinfo.p, 1, who);
    if (info < 0) throw std::logic_error(std::string(who) + ": cuSOLVER rejected an argument");
    if (info > 0)   // the iteration did not converge: no eigenvalues
        throw std::runtime_error(std::string(who) + ": cuSOLVER syevd failed (info = " + std::to_string(info) + ")");
    detail::read_back(w.data(), dw.p, ns, who);
    if (Q != nullptr) {
        std::vector<T> q(ns * ns);
        detail::read_back(q.data(), a.p, ns * ns, who);
        for (std::size_t i = 0; i < ns; ++i)
            for (std::size_t j = 0; j < ns; ++j) (*Q)(i, j) = q[j * ns + i];
    }
    return w;
}

/// The SVD of A through cusolverDn<t>gesvd: its singular values, the left
/// singular vectors that want_u asks for, and the right ones, n x n, or
/// n x min(m, n) when thin_v. gesvd takes only a tall matrix, so the matrix it
/// factors, Y, is A or A^T, whichever is tall: for Y = A^T = U' S V'^T, A's U
/// is V' and its V is U'. An empty A gives empty parts.
template <typename M>
svd_parts<typename M::value_type> gesvd(const M& A, svd_u want_u, bool thin_v) {
    using T = typename M::value_type;
    const char* who = "mtl::svd";
    svd_parts<T> r;
    const auto ms = static_cast<std::size_t>(A.num_rows()), ns = static_cast<std::size_t>(A.num_cols());
    if (ms == 0 || ns == 0) return r;
    detail::require_finite(A, who);
    // The stored matrix, read column-major, is X = A (m x n), or A^T (n x m)
    // for a row-major A. Y is X, or X^T when X is wide: p x q with p >= q.
    constexpr bool row = detail::row_major_v<M>;
    const std::size_t xr = row ? ns : ms, xc = row ? ms : ns;
    const bool transpose = xr < xc;
    const std::size_t p = transpose ? xc : xr, q = transpose ? xr : xc;
    const bool y_is_a = row == transpose;
    const int pi = detail::to_int(p, who), qi = detail::to_int(q, who);
    detail::scratch<T> y(p * q);
    if (transpose)
        detail::check_blas(detail::copy_op(detail::blas(), CUBLAS_OP_T, pi, qi, A.data(), qi, y.p), "cublas geam");
    else
        runtime::cuda::check(cudaMemcpy(y.p, A.data(), p * q * sizeof(T), cudaMemcpyDefault), who);
    // Which of Y's vectors are needed: Uy is p x p ('A') or p x q ('S'), VTy
    // is q x q.
    signed char jobu = 'N', jobvt = 'N';
    if (y_is_a) {
        jobu  = want_u == svd_u::full ? 'A' : want_u == svd_u::thin ? 'S' : 'N';
        jobvt = 'A';
    } else {
        jobu  = thin_v ? 'S' : 'A';
        jobvt = want_u == svd_u::none ? 'N' : 'A';
    }
    const std::size_t uy_cols = jobu == 'A' ? p : jobu == 'S' ? q : 0;
    const std::size_t vt_size = jobvt == 'A' ? q * q : 0;
    // A buffer the call does not write is still passed: one element.
    detail::scratch<T> s(q), uy(uy_cols != 0 ? p * uy_cols : 1), vt(vt_size != 0 ? vt_size : 1);
    detail::scratch<int> dinfo(1);
    int lwork = 0;
    detail::check_solver(detail::gesvd_size(detail::solver(), pi, qi, y.p, &lwork), "cusolverDn gesvd_bufferSize");
    detail::scratch<T> work(static_cast<std::size_t>(lwork));
    detail::check_solver(detail::gesvd(detail::solver(), jobu, jobvt, pi, qi, y.p, s.p, uy.p, vt.p, work.p, lwork,
                                       dinfo.p),
                         "cusolverDn gesvd");
    detail::finish(who);
    int info = 0;
    detail::read_back(&info, dinfo.p, 1, who);
    if (info < 0) throw std::logic_error(std::string(who) + ": cuSOLVER rejected an argument");
    if (info > 0)   // the bidiagonal QR did not converge: no decomposition
        throw std::runtime_error(std::string(who) + ": cuSOLVER gesvd failed (info = " + std::to_string(info) + ")");
    r.s.resize(q);
    detail::read_back(r.s.data(), s.p, q, who);
    std::vector<T> hu(uy_cols * p), hvt(vt_size);
    if (uy_cols != 0) detail::read_back(hu.data(), uy.p, hu.size(), who);
    if (vt_size != 0) detail::read_back(hvt.data(), vt.p, vt_size, who);
    // V' (q x q) from VTy: V'(i, j) = VTy(j, i), column-major.
    auto v_of_vt = [&] {
        std::vector<T> v(q * q);
        for (std::size_t i = 0; i < q; ++i)
            for (std::size_t j = 0; j < q; ++j) v[j * q + i] = hvt[i * q + j];
        return v;
    };
    if (y_is_a) {   // A = Uy S VTy: U = Uy, V = VTy^T
        r.u      = std::move(hu);
        r.u_cols = uy_cols;
        r.v      = v_of_vt();
        r.v_cols = q;
    } else {        // A = VTy^T S Uy^T: U = VTy^T, V = Uy
        if (want_u != svd_u::none) {
            r.u      = v_of_vt();
            r.u_cols = q;
        }
        r.v      = std::move(hu);
        r.v_cols = uy_cols;
    }
    return r;
}

} // namespace mtl::interface::cuda

#endif // MTL5_HAS_CUDA
