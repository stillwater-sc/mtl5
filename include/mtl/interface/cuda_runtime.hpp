#pragma once
// MTL5 -- runtime::cuda, the CUDA runtime tag (#1018)
//
// The tag and its memory operations, apart from the cuBLAS and cuSOLVER
// operations in cuda.hpp: runtime.hpp includes this header in a build that
// links MTL5::cuda (MTL5_HAS_CUDA), so that runtime::preferred, and with it
// memory_space::device<>, names CUDA there. It uses only the CUDA runtime's C
// API, so it compiles with the host compiler: no nvcc. See cuda.hpp for the
// backend as a whole.
#if defined(MTL5_HAS_CUDA)

#include <complex>
#include <cstddef>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <cuda_runtime_api.h>

#include <mtl/memory/zero_fill.hpp>

namespace mtl::runtime {

/// CUDA: NVIDIA GPUs (#1018). Memory is named by pointers, which CUDA's
/// unified virtual addressing makes unique across the host and every device,
/// so one cudaMemcpy copies in any direction.
///   - device<cuda>: cudaMalloc, which only the GPU touches;
///   - shared<cuda>: cudaMallocManaged, which both sides address (the natural
///     space on a Jetson, whose GPU shares the CPU's memory). Where
///     concurrent_managed_access() is false (Windows, WSL, some Tegra
///     devices), the host must not touch managed memory while a kernel may
///     run: MTL5's own calls wait for the device before they return, but
///     another thread's GPU work is not covered;
///   - pinned<cuda>: cudaMallocHost, page-locked host memory for fast copies.
struct cuda {
    static constexpr const char* name = "cuda";

    /// What a CUDA GPU computes in. Every CUDA GPU has FP64, though on most
    /// consumer and embedded parts (the Jetson's Orin among them) at a small
    /// fraction of FP32.
    template <typename T>
    static constexpr bool supports = std::is_arithmetic_v<T> || std::is_same_v<T, std::complex<float>>
                                     || std::is_same_v<T, std::complex<double>>;

    /// Whether CUDA can run here: a driver and at least one device.
    static bool available() {
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess) {
            (void)cudaGetLastError();   // clear the error, so it is not reported by a later call
            return false;
        }
        return n > 0;
    }

    /// The current device's name, or "" without one.
    static std::string device_name() {
        int dev = 0;
        cudaDeviceProp p{};
        if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return {};
        }
        return p.name;
    }

    /// Whether the host may touch shared (managed) memory while a kernel runs
    /// on the current device: cudaDevAttrConcurrentManagedAccess. False also
    /// without a device.
    static bool concurrent_managed_access() {
        int dev = 0, v = 0;
        if (cudaGetDevice(&dev) != cudaSuccess
            || cudaDeviceGetAttribute(&v, cudaDevAttrConcurrentManagedAccess, dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return v != 0;
    }

    template <typename T>
        requires ::mtl::detail::zero_fill_is_value_init_v<T>
    [[nodiscard]] static T* allocate_device(std::size_t n) {
        return allocate<T>(n, [](void** p, std::size_t b) { return cudaMalloc(p, b); }, false);
    }
    template <typename T> static void deallocate_device(T* p, std::size_t) noexcept { (void)cudaFree(p); }

    template <typename T>
        requires ::mtl::detail::zero_fill_is_value_init_v<T>
    [[nodiscard]] static T* allocate_shared(std::size_t n) {
        return allocate<T>(n, [](void** p, std::size_t b) { return cudaMallocManaged(p, b, cudaMemAttachGlobal); },
                           false);
    }
    template <typename T> static void deallocate_shared(T* p, std::size_t) noexcept { (void)cudaFree(p); }

    template <typename T>
        requires ::mtl::detail::zero_fill_is_value_init_v<T>
    [[nodiscard]] static T* allocate_pinned(std::size_t n) {
        return allocate<T>(n, [](void** p, std::size_t b) { return cudaMallocHost(p, b); }, true);
    }
    template <typename T> static void deallocate_pinned(T* p, std::size_t) noexcept { (void)cudaFreeHost(p); }

    /// Copies between any two of host, device, shared and pinned memory, and
    /// returns when the copy is complete. cudaMemcpy does not wait for a copy
    /// within device memory, so the device is synchronized after it.
    static void copy_bytes(void* dst, const void* src, std::size_t bytes) {
        check(cudaMemcpy(dst, src, bytes, cudaMemcpyDefault), "cudaMemcpy");
        check(cudaDeviceSynchronize(), "cudaMemcpy");
    }

    /// Throws std::runtime_error naming the call and CUDA's message for an
    /// error, and clears CUDA's sticky last error.
    static void check(cudaError_t rc, const char* what) {
        if (rc == cudaSuccess) return;
        (void)cudaGetLastError();
        throw std::runtime_error(std::string("runtime::cuda: ") + what + ": " + cudaGetErrorString(rc));
    }

private:
    /// n zero-filled elements from alloc (any of the three), nullptr for n == 0.
    /// Zero bytes are T{} for the types the allocators accept (zero_fill.hpp).
    /// CUDA's allocations are aligned to at least 256 bytes. A failure to find
    /// memory is std::bad_alloc; any other failure (no device, no driver) is
    /// std::runtime_error with CUDA's message. Pinned memory is host memory and
    /// is zeroed on the host; the others through the device, which is then
    /// synchronized so the host may read shared memory at once.
    template <typename T, typename Alloc>
    static T* allocate(std::size_t n, Alloc alloc, bool host) {
        if (n == 0) return nullptr;
        if (n > static_cast<std::size_t>(-1) / sizeof(T)) throw std::bad_alloc();
        const std::size_t bytes = n * sizeof(T);
        void* p = nullptr;
        const cudaError_t rc = alloc(&p, bytes);
        if (rc == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            throw std::bad_alloc();
        }
        check(rc, "allocation");
        if (host) {
            std::memset(p, 0, bytes);
            return static_cast<T*>(p);
        }
        cudaError_t z = cudaMemset(p, 0, bytes);
        if (z == cudaSuccess) z = cudaDeviceSynchronize();
        if (z != cudaSuccess) {
            (void)cudaFree(p);
            check(z, "zero fill");
        }
        return static_cast<T*>(p);
    }
};

} // namespace mtl::runtime

#endif // MTL5_HAS_CUDA
