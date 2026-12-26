#pragma once
// MTL5 -- dispatch to the accelerator backends, by the operands' runtime (#1017)
//
// The operations (mult, lu_factor, lu_solve, cholesky_factor, cholesky_solve,
// and on CUDA eigenvalue_symmetric, eigen_symmetric and svd) name no backend: they ask this layer whether their operands live where a
// linked backend computes, and hand them over. Each backend's header defines
// its own predicates (metal.hpp, cuda.hpp, hip.hpp, vulkan.hpp); this header ORs them and picks the
// backend whose runtime owns the operands. A backend's concept never accepts
// another runtime's operands, so at most one answers.
//
// It defines MTL5_HAS_DEVICE_BACKEND when a backend is linked. Without one it
// declares nothing, and the operations compile as before.
#include <cstddef>
#include <cstdint>

#include <ranges>
#include <span>

#include <mtl/detail/activation.hpp>
#include <mtl/detail/gemm_op.hpp>
#include <mtl/detail/dispatch_trace.hpp>
#include <mtl/detail/row_reduction.hpp>

#if defined(MTL5_HAS_METAL)
#include <mtl/interface/metal.hpp>
#endif
#if defined(MTL5_HAS_CUDA)
#include <mtl/interface/cuda.hpp>
#endif
#if defined(MTL5_HAS_HIP)
#include <mtl/interface/hip.hpp>
#endif
#if defined(MTL5_HAS_VULKAN)
#include <mtl/interface/vulkan.hpp>
#endif

#if defined(MTL5_HAS_METAL) || defined(MTL5_HAS_CUDA) || defined(MTL5_HAS_HIP) || defined(MTL5_HAS_VULKAN)
#define MTL5_HAS_DEVICE_BACKEND 1

#include <vector>

#include <mtl/interface/device_fallback.hpp>
#include <mtl/mat/dense2D.hpp>

namespace mtl::interface::device {

/// Whether mult<Accumulator>(A, B, C) runs on a device backend.
template <typename Accumulator, typename MA, typename MB, typename MC>
inline constexpr bool gemm_dispatches_v = false
#if defined(MTL5_HAS_METAL)
    || metal::gemm_dispatches_v<Accumulator, MA, MB, MC>
#endif
#if defined(MTL5_HAS_CUDA)
    || cuda::gemm_dispatches_v<Accumulator, MA, MB, MC>
#endif
#if defined(MTL5_HAS_HIP)
    || hip::gemm_dispatches_v<Accumulator, MA, MB, MC>
#endif
#if defined(MTL5_HAS_VULKAN)
    || vulkan::gemm_dispatches_v<Accumulator, MA, MB, MC>
#endif
    ;

/// Whether mult<Accumulator>(A, x, y) runs on a device backend.
template <typename Accumulator, typename M, typename VIn, typename VOut>
inline constexpr bool gemv_dispatches_v = false
#if defined(MTL5_HAS_METAL)
    || metal::gemv_dispatches_v<Accumulator, M, VIn, VOut>
#endif
#if defined(MTL5_HAS_CUDA)
    || cuda::gemv_dispatches_v<Accumulator, M, VIn, VOut>
#endif
#if defined(MTL5_HAS_HIP)
    || hip::gemv_dispatches_v<Accumulator, M, VIn, VOut>
#endif
#if defined(MTL5_HAS_VULKAN)
    || vulkan::gemv_dispatches_v<Accumulator, M, VIn, VOut>
#endif
    ;

/// Whether lu_factor<Accumulator> and cholesky_factor<Accumulator> on A run on
/// a device backend.
template <typename Accumulator, typename M>
inline constexpr bool factor_dispatches_v = false
#if defined(MTL5_HAS_METAL)
    || metal::factor_dispatches_v<Accumulator, M>
#endif
#if defined(MTL5_HAS_CUDA)
    || cuda::factor_dispatches_v<Accumulator, M>
#endif
#if defined(MTL5_HAS_HIP)
    || hip::factor_dispatches_v<Accumulator, M>
#endif
#if defined(MTL5_HAS_VULKAN)
    || vulkan::factor_dispatches_v<Accumulator, M>
#endif
    ;

/// Whether lu_solve<Accumulator> and cholesky_solve<Accumulator> run on a
/// device backend.
template <typename Accumulator, typename M, typename VX, typename VB>
inline constexpr bool solve_dispatches_v = false
#if defined(MTL5_HAS_METAL)
    || metal::solve_dispatches_v<Accumulator, M, VX, VB>
#endif
#if defined(MTL5_HAS_CUDA)
    || cuda::solve_dispatches_v<Accumulator, M, VX, VB>
#endif
#if defined(MTL5_HAS_HIP)
    || hip::solve_dispatches_v<Accumulator, M, VX, VB>
#endif
#if defined(MTL5_HAS_VULKAN)
    || vulkan::solve_dispatches_v<Accumulator, M, VX, VB>
#endif
    ;

/// Whether eigenvalue_symmetric<Accumulator> and eigen_symmetric<Accumulator>
/// on A run on a device backend (CUDA only, #1087).
template <typename Accumulator, typename M>
inline constexpr bool eigen_dispatches_v = false
#if defined(MTL5_HAS_CUDA)
    || cuda::eigen_dispatches_v<Accumulator, M>
#endif
    ;

/// Whether svd<Accumulator> on A runs on a device backend (CUDA only, #1087).
template <typename Accumulator, typename M>
inline constexpr bool svd_dispatches_v = false
#if defined(MTL5_HAS_CUDA)
    || cuda::svd_dispatches_v<Accumulator, M>
#endif
    ;

/// Whether row_max, row_sum and row_sum_squares<Accumulator> on A into r run
/// on a device backend (#1123).
template <typename Accumulator, typename M, typename V>
inline constexpr bool row_reduce_dispatches_v = false
#if defined(MTL5_HAS_METAL)
    || metal::row_reduce_dispatches_v<Accumulator, M, V>
#endif
#if defined(MTL5_HAS_CUDA)
    || cuda::row_reduce_dispatches_v<Accumulator, M, V>
#endif
#if defined(MTL5_HAS_HIP)
    || hip::row_reduce_dispatches_v<Accumulator, M, V>
#endif
#if defined(MTL5_HAS_VULKAN)
    || vulkan::row_reduce_dispatches_v<Accumulator, M, V>
#endif
    ;

/// Whether row_softmax(X, Y) runs on a device backend (#1120).
template <typename MX, typename MY>
inline constexpr bool row_softmax_dispatches_v = false
#if defined(MTL5_HAS_METAL)
    || metal::row_softmax_dispatches_v<MX, MY>
#endif
#if defined(MTL5_HAS_CUDA)
    || cuda::row_softmax_dispatches_v<MX, MY>
#endif
#if defined(MTL5_HAS_HIP)
    || hip::row_softmax_dispatches_v<MX, MY>
#endif
#if defined(MTL5_HAS_VULKAN)
    || vulkan::row_softmax_dispatches_v<MX, MY>
#endif
    ;

/// Whether row_layer_norm(X, gamma, beta, Y) and, with VB = VG,
/// row_rms_norm(X, gamma, Y) run on a device backend (#1121).
template <typename MX, typename VG, typename VB, typename MY>
inline constexpr bool row_norm_dispatches_v = false
#if defined(MTL5_HAS_METAL)
    || metal::row_norm_dispatches_v<MX, VG, VB, MY>
#endif
#if defined(MTL5_HAS_CUDA)
    || cuda::row_norm_dispatches_v<MX, VG, VB, MY>
#endif
#if defined(MTL5_HAS_HIP)
    || hip::row_norm_dispatches_v<MX, VG, VB, MY>
#endif
#if defined(MTL5_HAS_VULKAN)
    || vulkan::row_norm_dispatches_v<MX, VG, VB, MY>
#endif
    ;

/// Whether epilogue(C, b, act, R) and its parts (bias_add, gelu, silu,
/// residual_add) run on a device backend (#1122). VB and MR are void where
/// the call has no bias or no residual.
/// Whether an epilogue's C may be written: a read-only view (tag::read_only)
/// may not. A device handle carries no constness, so the trait refuses it.
template <typename M>
constexpr bool epilogue_writable() {
    if constexpr (requires { M::read_only; }) return !M::read_only;
    else return true;
}

template <typename MC, typename VB, typename MR>
inline constexpr bool epilogue_dispatches_v = epilogue_writable<MC>() && (false
#if defined(MTL5_HAS_METAL)
    || metal::epilogue_dispatches_v<MC, VB, MR>
#endif
#if defined(MTL5_HAS_CUDA)
    || cuda::epilogue_dispatches_v<MC, VB, MR>
#endif
#if defined(MTL5_HAS_HIP)
    || hip::epilogue_dispatches_v<MC, VB, MR>
#endif
#if defined(MTL5_HAS_VULKAN)
    || vulkan::epilogue_dispatches_v<MC, VB, MR>
#endif
    );

/// Whether kv_append(K, V, Kc, Vc, pos0) runs on a device backend (#1137): the
/// caches must be writable.
template <typename MK, typename MV, typename MKc, typename MVc>
inline constexpr bool kv_append_dispatches_v = epilogue_writable<MKc>() && epilogue_writable<MVc>() && (false
#if defined(MTL5_HAS_METAL)
    || metal::kv_append_dispatches_v<MK, MV, MKc, MVc>
#endif
#if defined(MTL5_HAS_CUDA)
    || cuda::kv_append_dispatches_v<MK, MV, MKc, MVc>
#endif
#if defined(MTL5_HAS_HIP)
    || hip::kv_append_dispatches_v<MK, MV, MKc, MVc>
#endif
#if defined(MTL5_HAS_VULKAN)
    || vulkan::kv_append_dispatches_v<MK, MV, MKc, MVc>
#endif
    );

/// Whether causal_attention(Q, Kc, Vc, ..., O) runs on a device backend
/// (#1137): O must be writable.
template <typename MQ, typename MKc, typename MVc, typename MO>
inline constexpr bool attention_dispatches_v = epilogue_writable<MO>() && (false
#if defined(MTL5_HAS_METAL)
    || metal::attention_dispatches_v<MQ, MKc, MVc, MO>
#endif
#if defined(MTL5_HAS_CUDA)
    || cuda::attention_dispatches_v<MQ, MKc, MVc, MO>
#endif
#if defined(MTL5_HAS_HIP)
    || hip::attention_dispatches_v<MQ, MKc, MVc, MO>
#endif
#if defined(MTL5_HAS_VULKAN)
    || vulkan::attention_dispatches_v<MQ, MKc, MVc, MO>
#endif
    );

/// Whether pixel_shuffle(X, grid_w, s, Y) runs on a device backend (#1148). Y
/// must be writable, as an epilogue's C.
template <typename MX, typename MY>
inline constexpr bool pixel_shuffle_dispatches_v = epilogue_writable<MY>() && (false
#if defined(MTL5_HAS_METAL)
    || metal::pixel_shuffle_dispatches_v<MX, MY>
#endif
#if defined(MTL5_HAS_CUDA)
    || cuda::pixel_shuffle_dispatches_v<MX, MY>
#endif
#if defined(MTL5_HAS_HIP)
    || hip::pixel_shuffle_dispatches_v<MX, MY>
#endif
#if defined(MTL5_HAS_VULKAN)
    || vulkan::pixel_shuffle_dispatches_v<MX, MY>
#endif
    );

/// Whether add_rows(X, T, Y) for a dense table T runs on a device backend
/// (#1148). Y must be writable, as an epilogue's C.
template <typename MX, typename MT, typename MY>
inline constexpr bool add_rows_dispatches_v = epilogue_writable<MY>() && (false
#if defined(MTL5_HAS_METAL)
    || metal::add_rows_dispatches_v<MX, MT, MY>
#endif
#if defined(MTL5_HAS_CUDA)
    || cuda::add_rows_dispatches_v<MX, MT, MY>
#endif
#if defined(MTL5_HAS_HIP)
    || hip::add_rows_dispatches_v<MX, MT, MY>
#endif
#if defined(MTL5_HAS_VULKAN)
    || vulkan::add_rows_dispatches_v<MX, MT, MY>
#endif
    );

/// Whether add_rows(X, T, Y) for a block_matrix T runs on a device backend
/// (#1148). Y must be writable.
template <typename MX, typename W, typename MY>
inline constexpr bool block_add_rows_dispatches_v = epilogue_writable<MY>() && (false
#if defined(MTL5_HAS_METAL)
    || metal::block_add_rows_dispatches_v<MX, W, MY>
#endif
#if defined(MTL5_HAS_CUDA)
    || cuda::block_add_rows_dispatches_v<MX, W, MY>
#endif
#if defined(MTL5_HAS_HIP)
    || hip::block_add_rows_dispatches_v<MX, W, MY>
#endif
#if defined(MTL5_HAS_VULKAN)
    || vulkan::block_add_rows_dispatches_v<MX, W, MY>
#endif
    );

/// Whether self_attention(Q, K, V, ..., O) runs on a device backend (#1148).
/// O must be writable.
template <typename MQ, typename MK, typename MV, typename MO>
inline constexpr bool self_attention_dispatches_v = epilogue_writable<MO>() && (false
#if defined(MTL5_HAS_METAL)
    || metal::self_attention_dispatches_v<MQ, MK, MV, MO>
#endif
#if defined(MTL5_HAS_CUDA)
    || cuda::self_attention_dispatches_v<MQ, MK, MV, MO>
#endif
#if defined(MTL5_HAS_HIP)
    || hip::self_attention_dispatches_v<MQ, MK, MV, MO>
#endif
#if defined(MTL5_HAS_VULKAN)
    || vulkan::self_attention_dispatches_v<MQ, MK, MV, MO>
#endif
    );

/// Whether rope(X, ...) runs on a device backend (#1137): VF is void without
/// frequency factors. X must be writable, as an epilogue's C.
template <typename MX, typename VF>
inline constexpr bool rope_dispatches_v = epilogue_writable<MX>() && (false
#if defined(MTL5_HAS_METAL)
    || metal::rope_dispatches_v<MX, VF>
#endif
#if defined(MTL5_HAS_CUDA)
    || cuda::rope_dispatches_v<MX, VF>
#endif
#if defined(MTL5_HAS_HIP)
    || hip::rope_dispatches_v<MX, VF>
#endif
#if defined(MTL5_HAS_VULKAN)
    || vulkan::rope_dispatches_v<MX, VF>
#endif
    );


/// Whether mult(W, X, Y) for a block_matrix W runs on a device backend
/// (#1124).
template <typename W, typename MX, typename MY>
inline constexpr bool block_gemm_dispatches_v = false
#if defined(MTL5_HAS_METAL)
    || metal::block_gemm_dispatches_v<W, MX, MY>
#endif
#if defined(MTL5_HAS_CUDA)
    || cuda::block_gemm_dispatches_v<W, MX, MY>
#endif
#if defined(MTL5_HAS_HIP)
    || hip::block_gemm_dispatches_v<W, MX, MY>
#endif
#if defined(MTL5_HAS_VULKAN)
    || vulkan::block_gemm_dispatches_v<W, MX, MY>
#endif
    ;

/// Whether gather_rows(W, tokens, Y) for a block_matrix W runs on a device
/// backend (#1137).
template <typename W, typename MY>
inline constexpr bool block_gather_dispatches_v = false
#if defined(MTL5_HAS_METAL)
    || metal::block_gather_dispatches_v<W, MY>
#endif
#if defined(MTL5_HAS_CUDA)
    || cuda::block_gather_dispatches_v<W, MY>
#endif
#if defined(MTL5_HAS_HIP)
    || hip::block_gather_dispatches_v<W, MY>
#endif
#if defined(MTL5_HAS_VULKAN)
    || vulkan::block_gather_dispatches_v<W, MY>
#endif
    ;

/// Whether mult(W, x, y) for a block_matrix W runs on a device backend
/// (#1124).
template <typename W, typename VX, typename VY>
inline constexpr bool block_gemv_dispatches_v = false
#if defined(MTL5_HAS_METAL)
    || metal::block_gemv_dispatches_v<W, VX, VY>
#endif
#if defined(MTL5_HAS_CUDA)
    || cuda::block_gemv_dispatches_v<W, VX, VY>
#endif
#if defined(MTL5_HAS_HIP)
    || hip::block_gemv_dispatches_v<W, VX, VY>
#endif
#if defined(MTL5_HAS_VULKAN)
    || vulkan::block_gemv_dispatches_v<W, VX, VY>
#endif
    ;

/// Whether mult_strided_batched runs on a device backend (#1119).
template <typename MA, typename MB, typename MC>
inline constexpr bool gemm_strided_batched_dispatches_v = false
#if defined(MTL5_HAS_METAL)
    || metal::gemm_strided_batched_dispatches_v<MA, MB, MC>
#endif
#if defined(MTL5_HAS_CUDA)
    || cuda::gemm_strided_batched_dispatches_v<MA, MB, MC>
#endif
#if defined(MTL5_HAS_HIP)
    || hip::gemm_strided_batched_dispatches_v<MA, MB, MC>
#endif
#if defined(MTL5_HAS_VULKAN)
    || vulkan::gemm_strided_batched_dispatches_v<MA, MB, MC>
#endif
    ;

/// Whether mult_batched runs on a device backend (#1119).
template <typename MA, typename MB, typename MC>
inline constexpr bool gemm_batched_dispatches_v = false
#if defined(MTL5_HAS_METAL)
    || metal::gemm_batched_dispatches_v<MA, MB, MC>
#endif
#if defined(MTL5_HAS_CUDA)
    || cuda::gemm_batched_dispatches_v<MA, MB, MC>
#endif
#if defined(MTL5_HAS_HIP)
    || hip::gemm_batched_dispatches_v<MA, MB, MC>
#endif
#if defined(MTL5_HAS_VULKAN)
    || vulkan::gemm_batched_dispatches_v<MA, MB, MC>
#endif
    ;

template <typename MA, typename MB, typename MC>
void gemm(const MA& A, const MB& B, MC& C) {
#if defined(MTL5_HAS_METAL)
    if constexpr (metal::gemm_dispatches_v<void, MA, MB, MC>) {
        MTL5_DISPATCH_HIT(gemm_metal);
        return metal::gemm(A, B, C);
    }
#endif
#if defined(MTL5_HAS_CUDA)
    if constexpr (cuda::gemm_dispatches_v<void, MA, MB, MC>) {
        MTL5_DISPATCH_HIT(gemm_cuda);
        return cuda::gemm(A, B, C);
    }
#endif
#if defined(MTL5_HAS_HIP)
    if constexpr (hip::gemm_dispatches_v<void, MA, MB, MC>) {
        MTL5_DISPATCH_HIT(gemm_hip);
        return hip::gemm(A, B, C);
    }
#endif
#if defined(MTL5_HAS_VULKAN)
    if constexpr (vulkan::gemm_dispatches_v<void, MA, MB, MC>) {
        MTL5_DISPATCH_HIT(gemm_vulkan);
        return vulkan::gemm(A, B, C);
    }
#endif
}

template <typename M, typename VIn, typename VOut>
void gemv(const M& A, const VIn& x, VOut& y) {
#if defined(MTL5_HAS_METAL)
    if constexpr (metal::gemv_dispatches_v<void, M, VIn, VOut>) {
        MTL5_DISPATCH_HIT(gemv_metal);
        return metal::gemv(A, x, y);
    }
#endif
#if defined(MTL5_HAS_CUDA)
    if constexpr (cuda::gemv_dispatches_v<void, M, VIn, VOut>) {
        MTL5_DISPATCH_HIT(gemv_cuda);
        return cuda::gemv(A, x, y);
    }
#endif
#if defined(MTL5_HAS_HIP)
    if constexpr (hip::gemv_dispatches_v<void, M, VIn, VOut>) {
        MTL5_DISPATCH_HIT(gemv_hip);
        return hip::gemv(A, x, y);
    }
#endif
#if defined(MTL5_HAS_VULKAN)
    if constexpr (vulkan::gemv_dispatches_v<void, M, VIn, VOut>) {
        MTL5_DISPATCH_HIT(gemv_vulkan);
        return vulkan::gemv(A, x, y);
    }
#endif
}

/// lu_factor on the device; host_factor(H, pivot) is the host routine, for the
/// fallback (device_fallback.hpp).
template <typename M, typename Size, typename HostFactor>
int getrf(M& A, std::vector<Size>& pivot, HostFactor&& host_factor) {
#if defined(MTL5_HAS_METAL)
    if constexpr (metal::factor_dispatches_v<void, M>) {
        MTL5_DISPATCH_HIT(getrf_metal);
        return metal::getrf(A, pivot, host_factor);
    }
#endif
#if defined(MTL5_HAS_CUDA)
    if constexpr (cuda::factor_dispatches_v<void, M>) {
        MTL5_DISPATCH_HIT(getrf_cuda);
        return cuda::getrf(A, pivot, host_factor);
    }
#endif
#if defined(MTL5_HAS_HIP)
    if constexpr (hip::factor_dispatches_v<void, M>) {
        MTL5_DISPATCH_HIT(getrf_hip);
        return hip::getrf(A, pivot, host_factor);
    }
#endif
#if defined(MTL5_HAS_VULKAN)
    if constexpr (vulkan::factor_dispatches_v<void, M>) {
        MTL5_DISPATCH_HIT(getrf_vulkan);
        return vulkan::getrf(A, pivot, host_factor);
    }
#endif
}

/// lu_solve on the device; host_solve(H, pivot, x, b) is the host routine,
/// for a backend that solves on the host (vulkan.hpp).
template <typename M, typename Size, typename VX, typename VB, typename HostSolve>
void getrs(const M& F, const std::vector<Size>& pivot, VX& x, const VB& b, HostSolve&& host_solve) {
#if defined(MTL5_HAS_METAL)
    if constexpr (metal::solve_dispatches_v<void, M, VX, VB>) {
        MTL5_DISPATCH_HIT(getrs_metal);
        return metal::getrs(F, pivot, x, b);
    }
#endif
#if defined(MTL5_HAS_CUDA)
    if constexpr (cuda::solve_dispatches_v<void, M, VX, VB>) {
        MTL5_DISPATCH_HIT(getrs_cuda);
        return cuda::getrs(F, pivot, x, b);
    }
#endif
#if defined(MTL5_HAS_HIP)
    if constexpr (hip::solve_dispatches_v<void, M, VX, VB>) {
        MTL5_DISPATCH_HIT(getrs_hip);
        return hip::getrs(F, pivot, x, b);
    }
#endif
#if defined(MTL5_HAS_VULKAN)
    if constexpr (vulkan::solve_dispatches_v<void, M, VX, VB>) {
        MTL5_DISPATCH_HIT(getrs_vulkan);
        return vulkan::getrs(F, pivot, x, b, host_solve);
    }
#endif
    static_cast<void>(host_solve);
}

/// cholesky_factor on the device; host_factor(H) is the host routine.
template <typename M, typename HostFactor>
int potrf(M& A, HostFactor&& host_factor) {
#if defined(MTL5_HAS_METAL)
    if constexpr (metal::factor_dispatches_v<void, M>) {
        MTL5_DISPATCH_HIT(potrf_metal);
        return metal::potrf(A, host_factor);
    }
#endif
#if defined(MTL5_HAS_CUDA)
    if constexpr (cuda::factor_dispatches_v<void, M>) {
        MTL5_DISPATCH_HIT(potrf_cuda);
        return cuda::potrf(A, host_factor);
    }
#endif
#if defined(MTL5_HAS_HIP)
    if constexpr (hip::factor_dispatches_v<void, M>) {
        MTL5_DISPATCH_HIT(potrf_hip);
        return hip::potrf(A, host_factor);
    }
#endif
#if defined(MTL5_HAS_VULKAN)
    if constexpr (vulkan::factor_dispatches_v<void, M>) {
        MTL5_DISPATCH_HIT(potrf_vulkan);
        return vulkan::potrf(A, host_factor);
    }
#endif
}

/// cholesky_solve on the device; host_solve(H, x, b) is the host routine.
template <typename M, typename VX, typename VB, typename HostSolve>
void potrs(const M& F, VX& x, const VB& b, HostSolve&& host_solve) {
#if defined(MTL5_HAS_METAL)
    if constexpr (metal::solve_dispatches_v<void, M, VX, VB>) {
        MTL5_DISPATCH_HIT(potrs_metal);
        return metal::potrs(F, x, b);
    }
#endif
#if defined(MTL5_HAS_CUDA)
    if constexpr (cuda::solve_dispatches_v<void, M, VX, VB>) {
        MTL5_DISPATCH_HIT(potrs_cuda);
        return cuda::potrs(F, x, b);
    }
#endif
#if defined(MTL5_HAS_HIP)
    if constexpr (hip::solve_dispatches_v<void, M, VX, VB>) {
        MTL5_DISPATCH_HIT(potrs_hip);
        return hip::potrs(F, x, b);
    }
#endif
#if defined(MTL5_HAS_VULKAN)
    if constexpr (vulkan::solve_dispatches_v<void, M, VX, VB>) {
        MTL5_DISPATCH_HIT(potrs_vulkan);
        return vulkan::potrs(F, x, b, host_solve);
    }
#endif
    static_cast<void>(host_solve);
}

/// r[i] = the reduction of row i of A, on the device (#1123).
template <typename M, typename V>
void row_reduce(const M& A, V& r, row_reduction kind) {
#if defined(MTL5_HAS_METAL)
    if constexpr (metal::row_reduce_dispatches_v<void, M, V>) {
        MTL5_DISPATCH_HIT(row_reduce_metal);
        return metal::row_reduce(A, r, kind);
    }
#endif
#if defined(MTL5_HAS_CUDA)
    if constexpr (cuda::row_reduce_dispatches_v<void, M, V>) {
        MTL5_DISPATCH_HIT(row_reduce_cuda);
        return cuda::row_reduce(A, r, kind);
    }
#endif
#if defined(MTL5_HAS_HIP)
    if constexpr (hip::row_reduce_dispatches_v<void, M, V>) {
        MTL5_DISPATCH_HIT(row_reduce_hip);
        return hip::row_reduce(A, r, kind);
    }
#endif
#if defined(MTL5_HAS_VULKAN)
    if constexpr (vulkan::row_reduce_dispatches_v<void, M, V>) {
        MTL5_DISPATCH_HIT(row_reduce_vulkan);
        return vulkan::row_reduce(A, r, kind);
    }
#endif
}

/// Y = the softmax of each row of X, on the device (#1120); under a causal
/// mask (masked), over row i's columns j <= i + offset.
template <typename MX, typename MY>
void row_softmax(const MX& X, MY& Y, bool masked, std::size_t offset) {
#if defined(MTL5_HAS_METAL)
    if constexpr (metal::row_softmax_dispatches_v<MX, MY>) {
        MTL5_DISPATCH_HIT(row_softmax_metal);
        return metal::row_softmax(X, Y, masked, offset);
    }
#endif
#if defined(MTL5_HAS_CUDA)
    if constexpr (cuda::row_softmax_dispatches_v<MX, MY>) {
        MTL5_DISPATCH_HIT(row_softmax_cuda);
        return cuda::row_softmax(X, Y, masked, offset);
    }
#endif
#if defined(MTL5_HAS_HIP)
    if constexpr (hip::row_softmax_dispatches_v<MX, MY>) {
        MTL5_DISPATCH_HIT(row_softmax_hip);
        return hip::row_softmax(X, Y, masked, offset);
    }
#endif
#if defined(MTL5_HAS_VULKAN)
    if constexpr (vulkan::row_softmax_dispatches_v<MX, MY>) {
        MTL5_DISPATCH_HIT(row_softmax_vulkan);
        return vulkan::row_softmax(X, Y, masked, offset);
    }
#endif
}

/// Y = the layer norm (beta not null) or the RMS norm (beta null) of each
/// row of X, on the device (#1121).
template <typename MX, typename VG, typename VB, typename MY>
void row_norm(const MX& X, const VG& gamma, const VB* beta, MY& Y, typename MX::value_type eps) {
#if defined(MTL5_HAS_METAL)
    if constexpr (metal::row_norm_dispatches_v<MX, VG, VB, MY>) {
        MTL5_DISPATCH_HIT(row_norm_metal);
        return metal::row_norm(X, gamma, beta, Y, eps);
    }
#endif
#if defined(MTL5_HAS_CUDA)
    if constexpr (cuda::row_norm_dispatches_v<MX, VG, VB, MY>) {
        MTL5_DISPATCH_HIT(row_norm_cuda);
        return cuda::row_norm(X, gamma, beta, Y, eps);
    }
#endif
#if defined(MTL5_HAS_HIP)
    if constexpr (hip::row_norm_dispatches_v<MX, VG, VB, MY>) {
        MTL5_DISPATCH_HIT(row_norm_hip);
        return hip::row_norm(X, gamma, beta, Y, eps);
    }
#endif
#if defined(MTL5_HAS_VULKAN)
    if constexpr (vulkan::row_norm_dispatches_v<MX, VG, VB, MY>) {
        MTL5_DISPATCH_HIT(row_norm_vulkan);
        return vulkan::row_norm(X, gamma, beta, Y, eps);
    }
#endif
}

/// C = act(C + b) + R, or with residual_op::mul act(C + b) * R, on the device
/// (#1122, #1137); b and R may be null.
template <typename MC, typename VB, typename MR>
void epilogue(MC& C, const VB* b, ::mtl::activation act, const MR* R,
              ::mtl::residual_op rop = ::mtl::residual_op::add, const ::mtl::row_temperature* temp = nullptr) {
#if defined(MTL5_HAS_METAL)
    if constexpr (metal::epilogue_dispatches_v<MC, VB, MR>) {
        MTL5_DISPATCH_HIT(epilogue_metal);
        return metal::epilogue(C, b, act, R, rop, temp);
    }
#endif
#if defined(MTL5_HAS_CUDA)
    if constexpr (cuda::epilogue_dispatches_v<MC, VB, MR>) {
        MTL5_DISPATCH_HIT(epilogue_cuda);
        return cuda::epilogue(C, b, act, R, rop, temp);
    }
#endif
#if defined(MTL5_HAS_HIP)
    if constexpr (hip::epilogue_dispatches_v<MC, VB, MR>) {
        MTL5_DISPATCH_HIT(epilogue_hip);
        return hip::epilogue(C, b, act, R, rop, temp);
    }
#endif
#if defined(MTL5_HAS_VULKAN)
    if constexpr (vulkan::epilogue_dispatches_v<MC, VB, MR>) {
        MTL5_DISPATCH_HIT(epilogue_vulkan);
        return vulkan::epilogue(C, b, act, R, rop, temp);
    }
#endif
}

/// Rotary position embedding over the rows of X on the device (#1137); f may
/// be null.
template <typename MX, typename VF>
void rope(MX& X, const VF* f, const ::mtl::rope_params& p) {
#if defined(MTL5_HAS_METAL)
    if constexpr (metal::rope_dispatches_v<MX, VF>) {
        MTL5_DISPATCH_HIT(rope_metal);
        return metal::rope(X, f, p);
    }
#endif
#if defined(MTL5_HAS_CUDA)
    if constexpr (cuda::rope_dispatches_v<MX, VF>) {
        MTL5_DISPATCH_HIT(rope_cuda);
        return cuda::rope(X, f, p);
    }
#endif
#if defined(MTL5_HAS_HIP)
    if constexpr (hip::rope_dispatches_v<MX, VF>) {
        MTL5_DISPATCH_HIT(rope_hip);
        return hip::rope(X, f, p);
    }
#endif
#if defined(MTL5_HAS_VULKAN)
    if constexpr (vulkan::rope_dispatches_v<MX, VF>) {
        MTL5_DISPATCH_HIT(rope_vulkan);
        return vulkan::rope(X, f, p);
    }
#endif
}

/// Rows pos0 .. of the binary16 caches = K and V, rounded, on the device (#1137).
template <typename MK, typename MV, typename MKc, typename MVc>
void kv_append(const MK& K, const MV& V, MKc& Kc, MVc& Vc, std::size_t pos0) {
#if defined(MTL5_HAS_METAL)
    if constexpr (metal::kv_append_dispatches_v<MK, MV, MKc, MVc>) {
        MTL5_DISPATCH_HIT(kv_append_metal);
        return metal::kv_append(K, V, Kc, Vc, pos0);
    }
#endif
#if defined(MTL5_HAS_CUDA)
    if constexpr (cuda::kv_append_dispatches_v<MK, MV, MKc, MVc>) {
        MTL5_DISPATCH_HIT(kv_append_cuda);
        return cuda::kv_append(K, V, Kc, Vc, pos0);
    }
#endif
#if defined(MTL5_HAS_HIP)
    if constexpr (hip::kv_append_dispatches_v<MK, MV, MKc, MVc>) {
        MTL5_DISPATCH_HIT(kv_append_hip);
        return hip::kv_append(K, V, Kc, Vc, pos0);
    }
#endif
#if defined(MTL5_HAS_VULKAN)
    if constexpr (vulkan::kv_append_dispatches_v<MK, MV, MKc, MVc>) {
        MTL5_DISPATCH_HIT(kv_append_vulkan);
        return vulkan::kv_append(K, V, Kc, Vc, pos0);
    }
#endif
}

/// Causal grouped-query attention over the binary16 caches on the device (#1137).
template <typename MQ, typename MKc, typename MVc, typename MO>
void attention(const MQ& Q, const MKc& Kc, const MVc& Vc, std::size_t head_dim, std::size_t pos0, double scale, MO& O) {
#if defined(MTL5_HAS_METAL)
    if constexpr (metal::attention_dispatches_v<MQ, MKc, MVc, MO>) {
        MTL5_DISPATCH_HIT(attention_metal);
        return metal::attention(Q, Kc, Vc, head_dim, pos0, scale, O);
    }
#endif
#if defined(MTL5_HAS_CUDA)
    if constexpr (cuda::attention_dispatches_v<MQ, MKc, MVc, MO>) {
        MTL5_DISPATCH_HIT(attention_cuda);
        return cuda::attention(Q, Kc, Vc, head_dim, pos0, scale, O);
    }
#endif
#if defined(MTL5_HAS_HIP)
    if constexpr (hip::attention_dispatches_v<MQ, MKc, MVc, MO>) {
        MTL5_DISPATCH_HIT(attention_hip);
        return hip::attention(Q, Kc, Vc, head_dim, pos0, scale, O);
    }
#endif
#if defined(MTL5_HAS_VULKAN)
    if constexpr (vulkan::attention_dispatches_v<MQ, MKc, MVc, MO>) {
        MTL5_DISPATCH_HIT(attention_vulkan);
        return vulkan::attention(Q, Kc, Vc, head_dim, pos0, scale, O);
    }
#endif
}

/// The eigenvalues of the symmetric matrix in A's lower triangle, ascending,
/// and with Q its eigenvectors, on the device. who names the caller in errors.
template <typename M>
auto syevd(const M& A, mat::dense2D<typename M::value_type>* Q, const char* who) {
#if defined(MTL5_HAS_CUDA)
    if constexpr (cuda::eigen_dispatches_v<void, M>) {
        MTL5_DISPATCH_HIT(syevd_cuda);
        return cuda::syevd(A, Q, who);
    }
#endif
}

/// The SVD of A on the device: see interface::svd_parts.
template <typename M>
auto gesvd(const M& A, svd_u want_u, bool thin_v) {
#if defined(MTL5_HAS_CUDA)
    if constexpr (cuda::svd_dispatches_v<void, M>) {
        MTL5_DISPATCH_HIT(gesvd_cuda);
        return cuda::gesvd(A, want_u, thin_v);
    }
#endif
}


template <typename W, typename MX, typename MY>
void block_gemm(const W& A, const MX& X, MY& Y) {
#if defined(MTL5_HAS_METAL)
    if constexpr (metal::block_gemm_dispatches_v<W, MX, MY>) {
        MTL5_DISPATCH_HIT(block_gemm_metal);
        return metal::block_gemm(A, X, Y);
    }
#endif
#if defined(MTL5_HAS_CUDA)
    if constexpr (cuda::block_gemm_dispatches_v<W, MX, MY>) {
        MTL5_DISPATCH_HIT(block_gemm_cuda);
        return cuda::block_gemm(A, X, Y);
    }
#endif
#if defined(MTL5_HAS_HIP)
    if constexpr (hip::block_gemm_dispatches_v<W, MX, MY>) {
        MTL5_DISPATCH_HIT(block_gemm_hip);
        return hip::block_gemm(A, X, Y);
    }
#endif
#if defined(MTL5_HAS_VULKAN)
    if constexpr (vulkan::block_gemm_dispatches_v<W, MX, MY>) {
        MTL5_DISPATCH_HIT(block_gemm_vulkan);
        return vulkan::block_gemm(A, X, Y);
    }
#endif
}

/// Y(i, :) = row tokens[i] of W, decoded, on the device (#1137).
template <typename W, typename MY>
void block_gather(const W& A, std::span<const std::uint32_t> tokens, MY& Y) {
#if defined(MTL5_HAS_METAL)
    if constexpr (metal::block_gather_dispatches_v<W, MY>) {
        MTL5_DISPATCH_HIT(block_gather_metal);
        return metal::block_gather(A, tokens, Y);
    }
#endif
#if defined(MTL5_HAS_CUDA)
    if constexpr (cuda::block_gather_dispatches_v<W, MY>) {
        MTL5_DISPATCH_HIT(block_gather_cuda);
        return cuda::block_gather(A, tokens, Y);
    }
#endif
#if defined(MTL5_HAS_HIP)
    if constexpr (hip::block_gather_dispatches_v<W, MY>) {
        MTL5_DISPATCH_HIT(block_gather_hip);
        return hip::block_gather(A, tokens, Y);
    }
#endif
#if defined(MTL5_HAS_VULKAN)
    if constexpr (vulkan::block_gather_dispatches_v<W, MY>) {
        MTL5_DISPATCH_HIT(block_gather_vulkan);
        return vulkan::block_gather(A, tokens, Y);
    }
#endif
}

template <typename W, typename VX, typename VY>
void block_gemv(const W& A, const VX& x, VY& y) {
#if defined(MTL5_HAS_METAL)
    if constexpr (metal::block_gemv_dispatches_v<W, VX, VY>) {
        MTL5_DISPATCH_HIT(block_gemv_metal);
        return metal::block_gemv(A, x, y);
    }
#endif
#if defined(MTL5_HAS_CUDA)
    if constexpr (cuda::block_gemv_dispatches_v<W, VX, VY>) {
        MTL5_DISPATCH_HIT(block_gemv_cuda);
        return cuda::block_gemv(A, x, y);
    }
#endif
#if defined(MTL5_HAS_HIP)
    if constexpr (hip::block_gemv_dispatches_v<W, VX, VY>) {
        MTL5_DISPATCH_HIT(block_gemv_hip);
        return hip::block_gemv(A, x, y);
    }
#endif
#if defined(MTL5_HAS_VULKAN)
    if constexpr (vulkan::block_gemv_dispatches_v<W, VX, VY>) {
        MTL5_DISPATCH_HIT(block_gemv_vulkan);
        return vulkan::block_gemv(A, x, y);
    }
#endif
}

template <typename T, typename MA, typename MB, typename MC>
void gemm_strided_batched(T alpha, const MA& A, const MB& B, T beta, MC& C, std::size_t batch, ::mtl::gemm_op op_a,
                          ::mtl::gemm_op op_b) {
#if defined(MTL5_HAS_METAL)
    if constexpr (metal::gemm_strided_batched_dispatches_v<MA, MB, MC>) {
        MTL5_DISPATCH_HIT(gemm_strided_batched_metal);
        return metal::gemm_strided_batched(alpha, A, B, beta, C, batch, op_a, op_b);
    }
#endif
#if defined(MTL5_HAS_CUDA)
    if constexpr (cuda::gemm_strided_batched_dispatches_v<MA, MB, MC>) {
        MTL5_DISPATCH_HIT(gemm_strided_batched_cuda);
        return cuda::gemm_strided_batched(alpha, A, B, beta, C, batch, op_a, op_b);
    }
#endif
#if defined(MTL5_HAS_HIP)
    if constexpr (hip::gemm_strided_batched_dispatches_v<MA, MB, MC>) {
        MTL5_DISPATCH_HIT(gemm_strided_batched_hip);
        return hip::gemm_strided_batched(alpha, A, B, beta, C, batch, op_a, op_b);
    }
#endif
#if defined(MTL5_HAS_VULKAN)
    if constexpr (vulkan::gemm_strided_batched_dispatches_v<MA, MB, MC>) {
        MTL5_DISPATCH_HIT(gemm_strided_batched_vulkan);
        return vulkan::gemm_strided_batched(alpha, A, B, beta, C, batch, op_a, op_b);
    }
#endif
}

template <typename T, typename RA, typename RB, typename RC>
void gemm_batched(T alpha, const RA& A, const RB& B, T beta, RC& C, ::mtl::gemm_op op_a, ::mtl::gemm_op op_b) {
    using MA = std::remove_cvref_t<std::ranges::range_value_t<RA>>;
    using MB = std::remove_cvref_t<std::ranges::range_value_t<RB>>;
    using MC = std::remove_cvref_t<std::ranges::range_value_t<RC>>;
#if defined(MTL5_HAS_METAL)
    if constexpr (metal::gemm_batched_dispatches_v<MA, MB, MC>) {
        MTL5_DISPATCH_HIT(gemm_batched_metal);
        return metal::gemm_batched(alpha, A, B, beta, C, op_a, op_b);
    }
#endif
#if defined(MTL5_HAS_CUDA)
    if constexpr (cuda::gemm_batched_dispatches_v<MA, MB, MC>) {
        MTL5_DISPATCH_HIT(gemm_batched_cuda);
        return cuda::gemm_batched(alpha, A, B, beta, C, op_a, op_b);
    }
#endif
#if defined(MTL5_HAS_HIP)
    if constexpr (hip::gemm_batched_dispatches_v<MA, MB, MC>) {
        MTL5_DISPATCH_HIT(gemm_batched_hip);
        return hip::gemm_batched(alpha, A, B, beta, C, op_a, op_b);
    }
#endif
#if defined(MTL5_HAS_VULKAN)
    if constexpr (vulkan::gemm_batched_dispatches_v<MA, MB, MC>) {
        MTL5_DISPATCH_HIT(gemm_batched_vulkan);
        return vulkan::gemm_batched(alpha, A, B, beta, C, op_a, op_b);
    }
#endif
}

/// Y = the s x s patch merge of the grid of patch rows X, on the device
/// (#1148). The caller (mtl::pixel_shuffle) has checked the shapes.
template <typename MX, typename MY>
void pixel_shuffle(const MX& X, std::size_t grid_w, std::size_t s, MY& Y) {
#if defined(MTL5_HAS_METAL)
    if constexpr (metal::pixel_shuffle_dispatches_v<MX, MY>) {
        MTL5_DISPATCH_HIT(pixel_shuffle_metal);
        return metal::pixel_shuffle(X, grid_w, s, Y);
    }
#endif
#if defined(MTL5_HAS_CUDA)
    if constexpr (cuda::pixel_shuffle_dispatches_v<MX, MY>) {
        MTL5_DISPATCH_HIT(pixel_shuffle_cuda);
        return cuda::pixel_shuffle(X, grid_w, s, Y);
    }
#endif
#if defined(MTL5_HAS_HIP)
    if constexpr (hip::pixel_shuffle_dispatches_v<MX, MY>) {
        MTL5_DISPATCH_HIT(pixel_shuffle_hip);
        return hip::pixel_shuffle(X, grid_w, s, Y);
    }
#endif
#if defined(MTL5_HAS_VULKAN)
    if constexpr (vulkan::pixel_shuffle_dispatches_v<MX, MY>) {
        MTL5_DISPATCH_HIT(pixel_shuffle_vulkan);
        return vulkan::pixel_shuffle(X, grid_w, s, Y);
    }
#endif
}

/// Y(i, :) = X(i, :) + T(i, :) on the device, T a dense table (#1148). The
/// caller (mtl::add_rows) has checked the shapes.
template <typename MX, typename MT, typename MY>
void add_rows(const MX& X, const MT& T, MY& Y) {
#if defined(MTL5_HAS_METAL)
    if constexpr (metal::add_rows_dispatches_v<MX, MT, MY>) {
        MTL5_DISPATCH_HIT(add_rows_metal);
        return metal::add_rows(X, T, Y);
    }
#endif
#if defined(MTL5_HAS_CUDA)
    if constexpr (cuda::add_rows_dispatches_v<MX, MT, MY>) {
        MTL5_DISPATCH_HIT(add_rows_cuda);
        return cuda::add_rows(X, T, Y);
    }
#endif
#if defined(MTL5_HAS_HIP)
    if constexpr (hip::add_rows_dispatches_v<MX, MT, MY>) {
        MTL5_DISPATCH_HIT(add_rows_hip);
        return hip::add_rows(X, T, Y);
    }
#endif
#if defined(MTL5_HAS_VULKAN)
    if constexpr (vulkan::add_rows_dispatches_v<MX, MT, MY>) {
        MTL5_DISPATCH_HIT(add_rows_vulkan);
        return vulkan::add_rows(X, T, Y);
    }
#endif
}

/// Y(i, :) = X(i, :) + row i of the block_matrix T, decoded, on the device
/// (#1148). The caller (mtl::add_rows) has checked the shapes.
template <typename MX, typename W, typename MY>
void block_add_rows(const MX& X, const W& T, MY& Y) {
#if defined(MTL5_HAS_METAL)
    if constexpr (metal::block_add_rows_dispatches_v<MX, W, MY>) {
        MTL5_DISPATCH_HIT(block_add_rows_metal);
        return metal::block_add_rows(X, T, Y);
    }
#endif
#if defined(MTL5_HAS_CUDA)
    if constexpr (cuda::block_add_rows_dispatches_v<MX, W, MY>) {
        MTL5_DISPATCH_HIT(block_add_rows_cuda);
        return cuda::block_add_rows(X, T, Y);
    }
#endif
#if defined(MTL5_HAS_HIP)
    if constexpr (hip::block_add_rows_dispatches_v<MX, W, MY>) {
        MTL5_DISPATCH_HIT(block_add_rows_hip);
        return hip::block_add_rows(X, T, Y);
    }
#endif
#if defined(MTL5_HAS_VULKAN)
    if constexpr (vulkan::block_add_rows_dispatches_v<MX, W, MY>) {
        MTL5_DISPATCH_HIT(block_add_rows_vulkan);
        return vulkan::block_add_rows(X, T, Y);
    }
#endif
}

/// Bidirectional multi-head attention on the device (#1148). The caller
/// (mtl::self_attention) has checked the sizes.
template <typename MQ, typename MK, typename MV, typename MO>
void self_attention(const MQ& Q, const MK& K, const MV& V, std::size_t head_dim, double scale, MO& O) {
#if defined(MTL5_HAS_METAL)
    if constexpr (metal::self_attention_dispatches_v<MQ, MK, MV, MO>) {
        MTL5_DISPATCH_HIT(self_attention_metal);
        return metal::self_attention(Q, K, V, head_dim, scale, O);
    }
#endif
#if defined(MTL5_HAS_CUDA)
    if constexpr (cuda::self_attention_dispatches_v<MQ, MK, MV, MO>) {
        MTL5_DISPATCH_HIT(self_attention_cuda);
        return cuda::self_attention(Q, K, V, head_dim, scale, O);
    }
#endif
#if defined(MTL5_HAS_HIP)
    if constexpr (hip::self_attention_dispatches_v<MQ, MK, MV, MO>) {
        MTL5_DISPATCH_HIT(self_attention_hip);
        return hip::self_attention(Q, K, V, head_dim, scale, O);
    }
#endif
#if defined(MTL5_HAS_VULKAN)
    if constexpr (vulkan::self_attention_dispatches_v<MQ, MK, MV, MO>) {
        MTL5_DISPATCH_HIT(self_attention_vulkan);
        return vulkan::self_attention(Q, K, V, head_dim, scale, O);
    }
#endif
}

} // namespace mtl::interface::device

#endif // a device backend
