#pragma once
// MTL5 -- dispatch to the accelerator backends, by the operands' runtime (#1017)
//
// The operations (mult, lu_factor, lu_solve, cholesky_factor, cholesky_solve)
// name no backend: they ask this layer whether their operands live where a
// linked backend computes, and hand them over. Each backend's header defines
// its own predicates (metal.hpp, cuda.hpp, hip.hpp, vulkan.hpp); this header ORs them and picks the
// backend whose runtime owns the operands. A backend's concept never accepts
// another runtime's operands, so at most one answers.
//
// It defines MTL5_HAS_DEVICE_BACKEND when a backend is linked. Without one it
// declares nothing, and the operations compile as before.
#include <mtl/detail/dispatch_trace.hpp>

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

namespace mtl::interface::device {

namespace detail {
/// False for every M, but dependent on it: a static_assert on it fires only
/// when the template that holds it is instantiated.
template <typename M>
inline constexpr bool no_device_factorization_v = false;
} // namespace detail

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
/// a device backend. The Vulkan backend has no factorizations yet (#1022).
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
#if !defined(MTL5_HAS_METAL) && !defined(MTL5_HAS_CUDA) && !defined(MTL5_HAS_HIP)
    // Only the Vulkan backend is linked, and it has no factorizations yet
    // (#1022). lu_factor and cholesky_factor call this only when
    // factor_dispatches_v holds, which it never does here; a direct call is
    // rejected rather than reporting a factorization it did not do.
    static_assert(detail::no_device_factorization_v<M>,
                  "no linked device backend factors this matrix (the Vulkan backend has no factorizations yet)");
    return -1;
#endif
}

template <typename M, typename Size, typename VX, typename VB>
void getrs(const M& F, const std::vector<Size>& pivot, VX& x, const VB& b) {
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
#if !defined(MTL5_HAS_METAL) && !defined(MTL5_HAS_CUDA) && !defined(MTL5_HAS_HIP)
    // Only the Vulkan backend is linked, and it has no factorizations yet
    // (#1022). lu_factor and cholesky_factor call this only when
    // factor_dispatches_v holds, which it never does here; a direct call is
    // rejected rather than reporting a factorization it did not do.
    static_assert(detail::no_device_factorization_v<M>,
                  "no linked device backend factors this matrix (the Vulkan backend has no factorizations yet)");
    return -1;
#endif
}

template <typename M, typename VX, typename VB>
void potrs(const M& F, VX& x, const VB& b) {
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
}

} // namespace mtl::interface::device

#endif // a device backend
