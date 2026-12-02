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
//     <t>potrs.
//
// cuBLAS and cuSOLVER read column-major storage, so a row-major matrix is its
// stored transpose: products pass the transpose flags that give the right
// result, a row-major C is computed as C^T = B^T A^T, a row-major LU is
// transposed into column-major scratch (cublas<t>geam) and back, and a
// row-major Cholesky is the upper factor of its stored transpose, which needs
// no transpose. A factorization falls back to the host routine as described
// in device_fallback.hpp, so its return code and factor are the host's.
#if defined(MTL5_HAS_CUDA)

#include <climits>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <cusolverDn.h>

#include <mtl/detail/pivot_test.hpp>
#include <mtl/interface/cuda_runtime.hpp>
#include <mtl/interface/device_fallback.hpp>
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

/// Wait for the device and surface an error from the work before it.
inline void finish(const char* what) { runtime::cuda::check(cudaDeviceSynchronize(), what); }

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
inline cublasHandle_t blas() {
    auto& p = handles().current();
    if (p.blas == nullptr) check_blas(cublasCreate(&p.blas), "cublasCreate");
    return p.blas;
}
inline cusolverDnHandle_t solver() {
    auto& p = handles().current();
    if (p.solver == nullptr) check_solver(cusolverDnCreate(&p.solver), "cusolverDnCreate");
    return p.solver;
}

/// Device scratch of n elements, freed on scope exit.
template <typename T>
struct scratch {
    T* p = nullptr;
    explicit scratch(std::size_t n) {
        if (n != 0) runtime::cuda::check(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)), "scratch");
    }
    scratch(const scratch&) = delete;
    scratch& operator=(const scratch&) = delete;
    ~scratch() {
        if (p != nullptr) (void)cudaFree(p);
    }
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

template <typename T>
void read_back(T* dst, const T* src, std::size_t n, const char* what) {
    runtime::cuda::check(cudaMemcpy(dst, src, n * sizeof(T), cudaMemcpyDefault), what);
}

/// The n diagonal entries of the n x n matrix at a, in either orientation.
template <typename T>
void read_diagonal(T* diag, const T* a, std::size_t n, const char* what) {
    runtime::cuda::check(cudaMemcpy2D(diag, sizeof(T), a, (n + 1) * sizeof(T), sizeof(T), n, cudaMemcpyDefault), what);
}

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
        MC t(C.num_rows(), C.num_cols());
        gemm(A, B, t);
        ::mtl::copy(t, C);
        return;
    }
    const auto ms = static_cast<std::size_t>(C.num_rows());
    const auto ns = static_cast<std::size_t>(C.num_cols());
    const auto ks = static_cast<std::size_t>(A.num_cols());
    if (ms == 0 || ns == 0) return;
    if (ks == 0) {   // an empty inner dimension: C = 0
        runtime::cuda::check(cudaMemset(C.data(), 0, ms * ns * sizeof(T)), "mult");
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
        runtime::cuda::check(cudaMemset(y.data(), 0, ms * sizeof(T)), "mult");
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

} // namespace mtl::interface::cuda

#endif // MTL5_HAS_CUDA
