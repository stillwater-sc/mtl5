#pragma once
// MTL5 -- runtime::hip, the HIP runtime tag (#1019)
//
// The tag and its memory operations, apart from the rocBLAS and rocSOLVER
// operations in hip.hpp: runtime.hpp includes this header in a build that
// links MTL5::hip (MTL5_HAS_HIP), so that runtime::preferred, and with it
// memory_space::device<>, names HIP there. It uses only the HIP runtime's C API
// for AMD GPUs (__HIP_PLATFORM_AMD__), so it compiles with the host compiler:
// no hipcc. See hip.hpp for the backend as a whole.
#if defined(MTL5_HAS_HIP)

#include <complex>
#include <cstddef>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>

#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP_PLATFORM_NVIDIA__)
#define __HIP_PLATFORM_AMD__ 1   // AMD GPUs: runtime::cuda is the NVIDIA backend
#endif
#include <hip/hip_runtime_api.h>

#include <mtl/memory/zero_fill.hpp>

namespace mtl::runtime {

/// HIP: AMD GPUs through ROCm (#1019). Memory is named by pointers, which
/// HIP's unified virtual addressing makes unique across the host and every
/// device, so one hipMemcpy copies in any direction.
///   - device<hip>: hipMalloc, which only the GPU touches;
///   - shared<hip>: hipMallocManaged, which both sides address (the natural
///     space on an APU such as the Radeon 780M, whose GPU shares the CPU's
///     memory). Where concurrent_managed_access() is false, the host must not
///     touch managed memory while a kernel may run: MTL5's own calls wait for
///     the device before they return, but another thread's GPU work is not
///     covered;
///   - pinned<hip>: hipHostMalloc, page-locked host memory for fast copies.
struct hip {
    static constexpr const char* name = "hip";

    /// What an AMD GPU computes in. Every ROCm GPU has FP64, though consumer
    /// RDNA parts run it at a small fraction of FP32.
    template <typename T>
    static constexpr bool supports = std::is_arithmetic_v<T> || std::is_same_v<T, std::complex<float>>
                                     || std::is_same_v<T, std::complex<double>>;

    /// Whether HIP can run here: a driver and at least one device.
    static bool available() {
        int n = 0;
        if (hipGetDeviceCount(&n) != hipSuccess) {
            (void)hipGetLastError();   // clear the error, so it is not reported by a later call
            return false;
        }
        return n > 0;
    }

    /// The current device's name, or "" without one.
    static std::string device_name() {
        int dev = 0;
        hipDeviceProp_t p{};
        if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&p, dev) != hipSuccess) {
            (void)hipGetLastError();
            return {};
        }
        return p.name;
    }

    /// Whether the host may touch shared (managed) memory while a kernel runs
    /// on the current device: hipDeviceAttributeConcurrentManagedAccess. False also
    /// without a device.
    static bool concurrent_managed_access() {
        int dev = 0, v = 0;
        if (hipGetDevice(&dev) != hipSuccess
            || hipDeviceGetAttribute(&v, hipDeviceAttributeConcurrentManagedAccess, dev) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        return v != 0;
    }

    template <typename T>
        requires ::mtl::detail::zero_fill_is_value_init_v<T>
    [[nodiscard]] static T* allocate_device(std::size_t n) {
        return allocate<T>(n, [](void** p, std::size_t b) { return hipMalloc(p, b); }, false);
    }
    template <typename T> static void deallocate_device(T* p, std::size_t) noexcept { (void)hipFree(p); }

    template <typename T>
        requires ::mtl::detail::zero_fill_is_value_init_v<T>
    [[nodiscard]] static T* allocate_shared(std::size_t n) {
        return allocate<T>(n, [](void** p, std::size_t b) { return hipMallocManaged(p, b, hipMemAttachGlobal); },
                           false);
    }
    template <typename T> static void deallocate_shared(T* p, std::size_t) noexcept { (void)hipFree(p); }

    template <typename T>
        requires ::mtl::detail::zero_fill_is_value_init_v<T>
    [[nodiscard]] static T* allocate_pinned(std::size_t n) {
        return allocate<T>(n, [](void** p, std::size_t b) { return hipHostMalloc(p, b, hipHostMallocDefault); }, true);
    }
    template <typename T> static void deallocate_pinned(T* p, std::size_t) noexcept { (void)hipHostFree(p); }

    /// Copies between any two of host, device, shared and pinned memory, and
    /// returns when the copy is complete. hipMemcpy does not wait for a copy
    /// within device memory, so the device is synchronized after it.
    static void copy_bytes(void* dst, const void* src, std::size_t bytes) {
        check(hipMemcpy(dst, src, bytes, hipMemcpyDefault), "hipMemcpy");
        check(hipDeviceSynchronize(), "hipMemcpy");
    }

    /// Throws std::runtime_error naming the call and HIP's message for an
    /// error, and clears HIP's sticky last error.
    static void check(hipError_t rc, const char* what) {
        if (rc == hipSuccess) return;
        (void)hipGetLastError();
        throw std::runtime_error(std::string("runtime::hip: ") + what + ": " + hipGetErrorString(rc));
    }

private:
    /// n zero-filled elements from alloc (any of the three), nullptr for n == 0.
    /// Zero bytes are T{} for the types the allocators accept (zero_fill.hpp).
    /// HIP's allocations are aligned to at least 256 bytes. A failure to find
    /// memory is std::bad_alloc; any other failure (no device, no driver) is
    /// std::runtime_error with HIP's message. Pinned memory is host memory and
    /// is zeroed on the host; the others through the device, which is then
    /// synchronized so the host may read shared memory at once.
    template <typename T, typename Alloc>
    static T* allocate(std::size_t n, Alloc alloc, bool host) {
        if (n == 0) return nullptr;
        if (n > static_cast<std::size_t>(-1) / sizeof(T)) throw std::bad_alloc();
        const std::size_t bytes = n * sizeof(T);
        void* p = nullptr;
        const hipError_t rc = alloc(&p, bytes);
        if (rc == hipErrorOutOfMemory) {
            (void)hipGetLastError();
            throw std::bad_alloc();
        }
        check(rc, "allocation");
        if (host) {
            std::memset(p, 0, bytes);
            return static_cast<T*>(p);
        }
        hipError_t z = hipMemset(p, 0, bytes);
        if (z == hipSuccess) z = hipDeviceSynchronize();
        if (z != hipSuccess) {
            (void)hipFree(p);
            check(z, "zero fill");
        }
        return static_cast<T*>(p);
    }
};

} // namespace mtl::runtime

#endif // MTL5_HAS_HIP
