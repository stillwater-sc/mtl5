#pragma once
// MTL5 -- a test hook that records which kernel mult() dispatched to (#944),
// and, for the accelerator backends, which backend a factorization or solve
// was handed to. A hit records that choice, not that a device kernel ran: an
// empty matrix returns before any library call, and a failed factorization
// is finished by the host routine (interface/device_fallback.hpp).
//
// A lost fast path (BLAS, the blocked GEMM, the SIMD GEMV) is the most common
// silent slowdown: the result is still right, only slower. A test that defines
// MTL5_DISPATCH_TRACE before its first MTL5 include can read which path each
// mult() took. In every other build MTL5_DISPATCH_HIT compiles to nothing.
//
// The macro must be defined the same way in every translation unit of one
// program (the functions that call MTL5_DISPATCH_HIT are inline), so it is for
// a test executable of its own, never for a library or an application.

#ifdef MTL5_DISPATCH_TRACE

#include <atomic>
#include <cstddef>

namespace mtl::detail::dispatch_trace {

/// The kernels mult() can choose, for a matrix-matrix and a matrix-vector
/// product.
enum class path : std::size_t {
    gemm_blas,      ///< interface::blas::gemm (MTL5_HAS_BLAS)
    gemm_blocked,   ///< detail::gemm_blocked (MTL5_NATIVE_FAST_GEMM)
    gemm_generic,   ///< detail::mult_generic_par, the portable loop
    gemv_blas,      ///< interface::blas::gemv (MTL5_HAS_BLAS)
    gemv_simd,      ///< detail::gemv_rowmajor / gemv_colmajor (MTL5_NATIVE_FAST_GEMM)
    gemv_generic,   ///< detail::mult_generic_par, the portable loop
    gemm_metal,     ///< interface::metal::gemm, MPS (MTL5_HAS_METAL, #1021)
    gemv_metal,     ///< interface::metal::gemv, MPS (MTL5_HAS_METAL, #1021)
    getrf_metal,    ///< interface::metal::getrf, lu_factor on MPS (#1021)
    getrs_metal,    ///< interface::metal::getrs, lu_solve on MPS (#1021)
    potrf_metal,    ///< interface::metal::potrf, cholesky_factor on MPS (#1021)
    potrf_metal_host, ///< interface::metal::potrf handing the factorization to host LAPACK (#1036)
    potrs_metal,    ///< interface::metal::potrs, cholesky_solve on MPS (#1021)
    gemm_cuda,      ///< interface::cuda::gemm, cuBLAS (MTL5_HAS_CUDA, #1018)
    gemv_cuda,      ///< interface::cuda::gemv, cuBLAS (#1018)
    getrf_cuda,     ///< interface::cuda::getrf, lu_factor on cuSOLVER (#1018)
    getrs_cuda,     ///< interface::cuda::getrs, lu_solve on cuSOLVER (#1018)
    potrf_cuda,     ///< interface::cuda::potrf, cholesky_factor on cuSOLVER (#1018)
    potrs_cuda,     ///< interface::cuda::potrs, cholesky_solve on cuSOLVER (#1018)
    syevd_cuda,     ///< interface::cuda::syevd, eigenvalue_symmetric and eigen_symmetric on cuSOLVER (#1087)
    gesvd_cuda,     ///< interface::cuda::gesvd, svd on cuSOLVER (#1087)
    gemm_hip,       ///< interface::hip::gemm, rocBLAS (MTL5_HAS_HIP, #1019)
    gemv_hip,       ///< interface::hip::gemv, rocBLAS (#1019)
    getrf_hip,      ///< interface::hip::getrf, lu_factor on rocSOLVER (#1019)
    getrs_hip,      ///< interface::hip::getrs, lu_solve on rocSOLVER (#1019)
    potrf_hip,      ///< interface::hip::potrf, cholesky_factor on rocSOLVER (#1019)
    potrs_hip,      ///< interface::hip::potrs, cholesky_solve on rocSOLVER (#1019)
    gemm_vulkan,    ///< interface::vulkan::gemm, MTL5's sgemm shader (MTL5_HAS_VULKAN, #1022)
    gemv_vulkan,    ///< interface::vulkan::gemv, MTL5's sgemv shader (#1022)
    getrf_vulkan,   ///< interface::vulkan::getrf, lu_factor blocked on the GPU (#1022)
    getrf_vulkan_host, ///< interface::vulkan::getrf handing the factorization to host LAPACK (#1022)
    getrs_vulkan,   ///< interface::vulkan::getrs, lu_solve for device memory, on the host (#1022)
    potrf_vulkan,   ///< interface::vulkan::potrf, cholesky_factor blocked on the GPU (#1022)
    potrf_vulkan_host, ///< interface::vulkan::potrf handing the factorization to host LAPACK (#1022)
    potrs_vulkan,   ///< interface::vulkan::potrs, cholesky_solve for device memory, on the host (#1022)
    row_reduce_metal,  ///< interface::metal::row_reduce, MTL5's MSL kernel (#1123)
    row_reduce_cuda,   ///< interface::cuda::row_reduce, MTL5's kernel through NVRTC (#1123)
    row_reduce_hip,    ///< interface::hip::row_reduce, MTL5's kernel through hipRTC (#1123)
    row_reduce_vulkan, ///< interface::vulkan::row_reduce, MTL5's srowreduce shader (#1123)
    row_softmax_metal,  ///< interface::metal::row_softmax, MTL5's MSL kernel (#1120)
    row_softmax_cuda,   ///< interface::cuda::row_softmax, MTL5's kernel through NVRTC (#1120)
    row_softmax_hip,    ///< interface::hip::row_softmax, MTL5's kernel through hipRTC (#1120)
    row_softmax_vulkan, ///< interface::vulkan::row_softmax, MTL5's srowsoftmax shader (#1120)
    row_norm_metal,     ///< interface::metal::row_norm, MTL5's MSL kernel (#1121)
    row_norm_cuda,      ///< interface::cuda::row_norm, MTL5's kernel through NVRTC (#1121)
    row_norm_hip,       ///< interface::hip::row_norm, MTL5's kernel through hipRTC (#1121)
    row_norm_vulkan,    ///< interface::vulkan::row_norm, MTL5's srownorm shader (#1121)
    epilogue_metal,     ///< interface::metal::epilogue, MTL5's MSL kernel (#1122)
    epilogue_cuda,      ///< interface::cuda::epilogue, MTL5's kernel through NVRTC (#1122)
    epilogue_hip,       ///< interface::hip::epilogue, MTL5's kernel through hipRTC (#1122)
    epilogue_vulkan,    ///< interface::vulkan::epilogue, MTL5's sepilogue shader (#1122)
    gemm_strided_batched_metal,   ///< interface::metal::gemm_strided_batched, MPS batched (#1119)
    gemm_strided_batched_cuda,    ///< interface::cuda::gemm_strided_batched, cublas?gemmStridedBatched (#1119)
    gemm_strided_batched_hip,     ///< interface::hip::gemm_strided_batched, rocblas_?gemm_strided_batched (#1119)
    gemm_batched_metal,           ///< interface::metal::gemm_batched, MPS, one command buffer (#1119)
    gemm_batched_cuda,            ///< interface::cuda::gemm_batched, cublas?gemmBatched (#1119)
    gemm_batched_hip,             ///< interface::hip::gemm_batched, rocblas_?gemm_batched (#1119)
    gemm_strided_batched_vulkan,  ///< interface::vulkan::gemm_strided_batched, MTL5's sgemm shader (#1119)
    gemm_batched_vulkan,          ///< interface::vulkan::gemm_batched, MTL5's sgemm shader (#1119)
    block_gemv_metal,             ///< interface::metal::block_gemv, MTL5's quantized gemv kernel (#1124)
    block_gemv_cuda,              ///< interface::cuda::block_gemv, MTL5's quantized gemv kernel, NVRTC (#1124)
    block_gemv_hip,               ///< interface::hip::block_gemv, MTL5's quantized gemv kernel, hipRTC (#1124)
    block_gemv_vulkan,            ///< interface::vulkan::block_gemv, MTL5's quantized gemv shader (#1124)
    block_gemm_metal,             ///< interface::metal::block_gemm, MTL5's quantized gemm kernel (#1124)
    block_gemm_cuda,              ///< interface::cuda::block_gemm, MTL5's quantized gemm kernel, NVRTC (#1124)
    block_gemm_hip,               ///< interface::hip::block_gemm, MTL5's quantized gemm kernel, hipRTC (#1124)
    block_gemm_vulkan,            ///< interface::vulkan::block_gemm, MTL5's quantized gemm shader (#1124)
    block_gather_metal,           ///< interface::metal::block_gather, MTL5's row gather kernel (#1137)
    block_gather_cuda,            ///< interface::cuda::block_gather, MTL5's row gather kernel, NVRTC (#1137)
    block_gather_hip,             ///< interface::hip::block_gather, MTL5's row gather kernel, hipRTC (#1137)
    block_gather_vulkan,          ///< interface::vulkan::block_gather, MTL5's row gather shader (#1137)
    rope_metal,                   ///< interface::metal::rope, MTL5's RoPE kernel (#1137)
    rope_cuda,                    ///< interface::cuda::rope, MTL5's RoPE kernel, NVRTC (#1137)
    rope_hip,                     ///< interface::hip::rope, MTL5's RoPE kernel, hipRTC (#1137)
    rope_vulkan,                  ///< interface::vulkan::rope, MTL5's RoPE shader (#1137)
    kv_append_metal,              ///< interface::metal::kv_append, MTL5's binary16 KV append (#1137)
    kv_append_cuda,               ///< interface::cuda::kv_append, MTL5's kernel, NVRTC (#1137)
    kv_append_hip,                ///< interface::hip::kv_append, MTL5's kernel, hipRTC (#1137)
    kv_append_vulkan,             ///< interface::vulkan::kv_append, MTL5's shader (#1137)
    attention_metal,              ///< interface::metal::attention, MTL5's causal attention kernel (#1137)
    attention_cuda,               ///< interface::cuda::attention, MTL5's kernel, NVRTC (#1137)
    attention_hip,                ///< interface::hip::attention, MTL5's kernel, hipRTC (#1137)
    attention_vulkan,             ///< interface::vulkan::attention, MTL5's shader (#1137)
    pixel_shuffle_metal,          ///< interface::metal::pixel_shuffle, MTL5's patch merge kernel (#1148)
    pixel_shuffle_cuda,           ///< interface::cuda::pixel_shuffle, MTL5's kernel, NVRTC (#1148)
    pixel_shuffle_hip,            ///< interface::hip::pixel_shuffle, MTL5's kernel, hipRTC (#1148)
    pixel_shuffle_vulkan,         ///< interface::vulkan::pixel_shuffle, MTL5's shader (#1148)
    add_rows_metal,               ///< interface::metal::add_rows, MTL5's row add kernel (#1148)
    add_rows_cuda,                ///< interface::cuda::add_rows, MTL5's kernel, NVRTC (#1148)
    add_rows_hip,                 ///< interface::hip::add_rows, MTL5's kernel, hipRTC (#1148)
    add_rows_vulkan,              ///< interface::vulkan::add_rows, MTL5's shader (#1148)
    block_add_rows_metal,         ///< interface::metal::block_add_rows, a block table decoded in the kernel (#1148)
    block_add_rows_cuda,          ///< interface::cuda::block_add_rows, MTL5's kernel, NVRTC (#1148)
    block_add_rows_hip,           ///< interface::hip::block_add_rows, MTL5's kernel, hipRTC (#1148)
    block_add_rows_vulkan,        ///< interface::vulkan::block_add_rows, MTL5's shader (#1148)
    self_attention_metal,         ///< interface::metal::self_attention, the attention kernel over float K and V (#1148)
    self_attention_cuda,          ///< interface::cuda::self_attention, MTL5's kernel, NVRTC (#1148)
    self_attention_hip,           ///< interface::hip::self_attention, MTL5's kernel, hipRTC (#1148)
    self_attention_vulkan,        ///< interface::vulkan::self_attention, MTL5's shader (#1148)
    count_
};

inline std::atomic<unsigned long> hits[static_cast<std::size_t>(path::count_)]{};

inline void hit(path p) noexcept { hits[static_cast<std::size_t>(p)].fetch_add(1, std::memory_order_relaxed); }
inline unsigned long count(path p) noexcept { return hits[static_cast<std::size_t>(p)].load(std::memory_order_relaxed); }
inline void reset() noexcept {
    for (auto& h : hits) h.store(0, std::memory_order_relaxed);
}

} // namespace mtl::detail::dispatch_trace

#define MTL5_DISPATCH_HIT(p) ::mtl::detail::dispatch_trace::hit(::mtl::detail::dispatch_trace::path::p)

#else

#define MTL5_DISPATCH_HIT(p) ((void)0)

#endif
