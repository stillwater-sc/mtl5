#pragma once
// MTL5 -- device runtimes: the programming model that owns device memory (#1017)
//
// A memory space says how memory behaves (who may touch it, how it is
// allocated); a runtime says which programming model allocated it, and so
// which libraries and kernels may receive it. A CUDA allocation is not a HIP,
// SYCL, Metal, OpenCL or domain-flow allocation, so the device memory kinds
// (memory_space::device<R>, shared<R>, pinned<R>) take the runtime as an
// argument, and dispatch keys on it. The design, and the names, are in
// docs/design/accelerator-backend-architecture.md.
//
// A runtime tag is an empty type. Each backend defines its own in this
// namespace (runtime::cuda, hip, sycl, metal, opencl, vulkan, domain_flow),
// guarded by its MTL5_WITH_* option; this header defines only the ones the
// core needs: none, and preferred.
#include <concepts>
#include <cstddef>

namespace mtl::runtime {

/// No device runtime: host memory, and runtime::preferred in a build that
/// enables no accelerator. It is not a DeviceRuntime, so a device memory kind
/// over it does not compile.
struct none {
    static constexpr const char* name = "none";
};

} // namespace mtl::runtime

// The backends' runtime tags, in a build that links them.
#if defined(MTL5_HAS_METAL)
#include <mtl/interface/metal_runtime.hpp>
#endif
#if defined(MTL5_HAS_CUDA)
#include <mtl/interface/cuda_runtime.hpp>
#endif
#if defined(MTL5_HAS_HIP)
#include <mtl/interface/hip_runtime.hpp>
#endif
#if defined(MTL5_HAS_VULKAN)
#include <mtl/interface/vulkan_runtime.hpp>
#endif

namespace mtl::runtime {

/// The runtime the build selected, and the default argument of every device
/// memory kind, so application code can write memory_space::device<> and name
/// no programming model. MTL5_PREFERRED_RUNTIME names it explicitly (its tag
/// must be declared before this header is included); otherwise it is the
/// enabled backend's runtime (runtime::metal with MTL5::metal, runtime::cuda
/// with MTL5::cuda, runtime::hip with MTL5::hip, runtime::vulkan with
/// MTL5::vulkan), and runtime::none in a build
/// without one. A build that links two backends names its choice with
/// MTL5_PREFERRED_RUNTIME.
#if defined(MTL5_PREFERRED_RUNTIME)
using preferred = MTL5_PREFERRED_RUNTIME;
#elif (defined(MTL5_HAS_METAL) + defined(MTL5_HAS_CUDA) + defined(MTL5_HAS_HIP) + defined(MTL5_HAS_VULKAN)) > 1
#error "more than one accelerator backend is linked: define MTL5_PREFERRED_RUNTIME to choose runtime::preferred"
#elif defined(MTL5_HAS_METAL)
using preferred = metal;
#elif defined(MTL5_HAS_CUDA)
using preferred = cuda;
#elif defined(MTL5_HAS_HIP)
using preferred = hip;
#elif defined(MTL5_HAS_VULKAN)
using preferred = vulkan;
#else
using preferred = none;
#endif

} // namespace mtl::runtime

namespace mtl {

/// A device runtime: the programming model behind a device memory kind.
///
/// Required:
///   - name: for diagnostics and benchmark provenance.
///   - copy_bytes(dst, src, bytes): copies `bytes` bytes and returns when the
///     copy is complete. Either side may be host memory or any memory of this
///     runtime. Source and target do not overlap.
///   - Address spaces: all memory of one kind of one runtime (all of its
///     device<R> memory, say) is one address space, so ranges in it can be
///     compared; memory of different kinds, or host and device memory, need
///     not be, and mtl::copy never compares their addresses.
///   - supports<T>: whether the runtime's devices can compute in T (a device
///     without FP64 says false for double).
///
/// Optional, one pair per memory kind the runtime can allocate:
///   allocate_device<T>(n) / deallocate_device<T>(p, n)
///   allocate_shared<T>(n) / deallocate_shared<T>(p, n)
///   allocate_pinned<T>(n) / deallocate_pinned<T>(p, n)
/// with the contract of AllocatingMemorySpace: n value-initialized elements,
/// nullptr for n == 0, aligned for SIMD loads. A runtime that zero-fills its
/// memory accepts only the types whose value is zero bytes
/// (detail::zero_fill_is_value_init_v, memory/zero_fill.hpp). A kind without its pair cannot
/// own storage, so an owning container in it fails to compile.
///
/// Optional, for a runtime whose memory is not addressed by a pointer (a
/// Metal buffer, an OpenCL cl_mem, a Vulkan VkBuffer):
///   - device_handle<T>, shared_handle<T>: the handle that names device or
///     shared memory, T* when absent. Pinned memory is host memory, named by
///     a pointer. A handle follows std::mdspan's data_handle_type contract
///     (copyable, nothrow movable), and a value-initialized one names no
///     storage; the allocation pair for that kind takes and returns it.
///   - offset(h, i): the handle of element i.
///   - address(h): the host address, for a shared_handle.
///   - copy_bytes overloads for each pair of handle and pointer it copies
///     between; overlaps(a, b, bytes), with == on the handle, to copy within
///     one device space.
template <typename R>
concept DeviceRuntime = requires(void* dst, const void* src, std::size_t bytes) {
    { R::name } -> std::convertible_to<const char*>;
    R::copy_bytes(dst, src, bytes);
    { R::template supports<double> } -> std::convertible_to<bool>;
};

} // namespace mtl
