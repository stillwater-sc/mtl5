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
#include <cstdint>
#include <vector>

#include <cuda_runtime_api.h>

#include <mtl/device/stream_fwd.hpp>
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

    /// What a device::stream<cuda> holds (#1136): the CUDA stream, its device,
    /// the device and shared memory freed by operations on it, which wait()
    /// releases once the work that used it is done, and the stream's own
    /// cuBLAS and cuSOLVER handles. A handle is never moved between streams while work
    /// may be pending on one, which would share its workspace: each stream
    /// has its own, made by cuda.hpp on first use and destroyed with the
    /// stream through release_libraries.
    ///
    /// Device memory a scope allocates comes from the stream's own
    /// stream-ordered pool, where the device has pools: cudaMallocFromPoolAsync
    /// on the stream, and freed by cudaFreeAsync on it, which waits for no other
    /// work. The pool is the stream's alone, so reusing a block never makes the
    /// stream wait for another stream's free, as the device's default pool may. Shared memory,
    /// and device memory without a pool, wait in pending for wait(), whose
    /// cudaFree synchronizes the whole device.
    struct stream_state {
        cudaStream_t       handle = nullptr;
        int                device = 0;
        bool               pools  = false;
        cudaMemPool_t       pool   = nullptr;   // the stream's own, when pools
        std::vector<void*> pending;
        std::vector<void*> ordered;   // from cudaMallocAsync on this stream, not yet freed
        void*              blas   = nullptr;
        void*              solver = nullptr;
        void (*release_libraries)(stream_state&) noexcept = nullptr;
    };

    /// The stream the calling thread's device operations enqueue on, or
    /// nullptr: device::stream<cuda>'s scope sets it for one operation. With
    /// it set, launches, library calls, zero fills and copies go on that
    /// stream without waiting, and frees wait for stream::wait().
    static stream_state*& enqueue_target() noexcept {
        thread_local stream_state* s = nullptr;
        return s;
    }
    /// The CUDA stream of enqueue_target(), or the default stream.
    static cudaStream_t current_stream() noexcept {
        const stream_state* s = enqueue_target();
        return s != nullptr ? s->handle : nullptr;
    }

    /// Frees device or shared memory: at once, or, inside a stream's scope,
    /// once the stream's work is done. Without room to record it, the stream
    /// is waited for and the memory freed now.
    static void release(void* p) noexcept {
        if (p == nullptr) return;
        if (stream_state* s = enqueue_target()) {
            for (std::size_t i = 0; i < s->ordered.size(); ++i)
                if (s->ordered[i] == p) {   // stream-ordered: freed on the stream, after its work
                    s->ordered.erase(s->ordered.begin() + static_cast<std::ptrdiff_t>(i));
                    if (cudaFreeAsync(p, s->handle) == cudaSuccess) return;
                    (void)cudaGetLastError();
                    break;                      // not freed: wait for wait(), as other memory does
                }
            try {
                s->pending.push_back(p);
                return;
            } catch (...) {
                (void)cudaStreamSynchronize(s->handle);
            }
        }
        (void)cudaFree(p);
    }

    /// bytes of uninitialized device memory, for a backend's scratch: from the
    /// stream's pool inside a scope where the device has one, else cudaMalloc.
    /// Freed by release().
    [[nodiscard]] static void* allocate_raw(std::size_t bytes) {
        if (bytes == 0) return nullptr;
        void* p = nullptr;
        const cudaError_t rc = raw_alloc(&p, bytes);
        if (rc == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            throw std::bad_alloc();
        }
        check(rc, "allocation");
        return p;
    }

    template <typename T>
        requires ::mtl::detail::zero_fill_is_value_init_v<T>
    [[nodiscard]] static T* allocate_device(std::size_t n) {
        return allocate<T>(n, [](void** p, std::size_t b) { return raw_alloc(p, b); }, false);
    }
    template <typename T> static void deallocate_device(T* p, std::size_t) noexcept { release(p); }

    template <typename T>
        requires ::mtl::detail::zero_fill_is_value_init_v<T>
    [[nodiscard]] static T* allocate_shared(std::size_t n) {
        return allocate<T>(n, [](void** p, std::size_t b) { return cudaMallocManaged(p, b, cudaMemAttachGlobal); },
                           false);
    }
    template <typename T> static void deallocate_shared(T* p, std::size_t) noexcept { release(p); }

    template <typename T>
        requires ::mtl::detail::zero_fill_is_value_init_v<T>
    [[nodiscard]] static T* allocate_pinned(std::size_t n) {
        return allocate<T>(n, [](void** p, std::size_t b) { return cudaMallocHost(p, b); }, true);
    }
    template <typename T> static void deallocate_pinned(T* p, std::size_t) noexcept { (void)cudaFreeHost(p); }

    /// Copies between any two of host, device, shared and pinned memory, and
    /// returns when the copy is complete. cudaMemcpy does not wait for a copy
    /// within device memory, so the device is synchronized after it. Inside a
    /// stream's scope the copy is enqueued on the stream instead, and a host
    /// operand, pinned or pageable, is in use until the stream's wait(): CUDA
    /// may return before a pageable buffer is read or written.
    static void copy_bytes(void* dst, const void* src, std::size_t bytes) {
        if (const cudaStream_t s = current_stream()) {
            check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, s), "cudaMemcpyAsync");
            return;
        }
        check(cudaMemcpy(dst, src, bytes, cudaMemcpyDefault), "cudaMemcpy");
        check(cudaDeviceSynchronize(), "cudaMemcpy");
    }

    /// Zeroes bytes of device or shared memory: waiting for it, or, inside a
    /// stream's scope, on the stream.
    static void zero_bytes(void* p, std::size_t bytes, const char* what) {
        if (const cudaStream_t s = current_stream()) {
            check(cudaMemsetAsync(p, 0, bytes, s), what);
            return;
        }
        check(cudaMemset(p, 0, bytes), what);
    }

    /// Throws std::runtime_error naming the call and CUDA's message for an
    /// error, and clears CUDA's sticky last error.
    static void check(cudaError_t rc, const char* what) {
        if (rc == cudaSuccess) return;
        (void)cudaGetLastError();
        throw std::runtime_error(std::string("runtime::cuda: ") + what + ": " + cudaGetErrorString(rc));
    }

private:
    /// Device memory: from the current stream's pool, recorded so release()
    /// frees it on the stream, or from cudaMalloc.
    static cudaError_t raw_alloc(void** p, std::size_t bytes) {
        if (stream_state* s = enqueue_target(); s != nullptr && s->pools) {
            try {
                s->ordered.reserve(s->ordered.size() + 1);   // room first, so a recorded pointer is never lost
            } catch (...) {
                return cudaMalloc(p, bytes);
            }
            const cudaError_t rc = cudaMallocFromPoolAsync(p, bytes, s->pool, s->handle);
            if (rc == cudaSuccess) s->ordered.push_back(*p);
            return rc;
        }
        return cudaMalloc(p, bytes);
    }

    /// n zero-filled elements from alloc (any of the three), nullptr for n == 0.
    /// Zero bytes are T{} for the types the allocators accept (zero_fill.hpp).
    /// CUDA's allocations are aligned to at least 256 bytes. A failure to find
    /// memory is std::bad_alloc; any other failure (no device, no driver) is
    /// std::runtime_error with CUDA's message. Pinned memory is host memory and
    /// is zeroed on the host; the others through the device, which is then
    /// synchronized so the host may read shared memory at once. Inside a
    /// stream's scope the zero fill is enqueued on the stream, ahead of the
    /// work that uses the memory, and not waited for.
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
        cudaError_t z = cudaSuccess;
        if (const cudaStream_t s = current_stream()) {
            z = cudaMemsetAsync(p, 0, bytes, s);
        } else {
            z = cudaMemset(p, 0, bytes);
            if (z == cudaSuccess) z = cudaDeviceSynchronize();
        }
        if (z != cudaSuccess) {
            release(p);
            check(z, "zero fill");
        }
        return static_cast<T*>(p);
    }
};

} // namespace mtl::runtime

namespace mtl::device {

/// A CUDA stream (#1136), on the device current when it is made. Operations
/// given it enqueue their work and return; they run in order on the stream,
/// and wait() waits for them. Until then the host must not touch their
/// operands, and an operand must outlive the wait. The stream orders itself
/// with CUDA's legacy default stream, as cudaStreamCreate's streams do, so an
/// operation without a stream, which waits, runs after the stream's work. A
/// program built with CUDA_API_PER_THREAD_DEFAULT_STREAM has a per-thread
/// default stream instead, which that ordering does not cover: there, wait()
/// before an operation without a stream uses the stream's operands.
///
/// An error in enqueueing throws at the call. An error in the work, a
/// kernel's or the device's, throws std::runtime_error from wait(), or from
/// a later call, since CUDA reports an earlier asynchronous error at the next
/// call that checks for one. Neither
/// copied nor moved: operations hold its address while they enqueue. It is
/// used by one thread at a time.
template <>
class stream<runtime::cuda> {
public:
    using runtime_type = runtime::cuda;

    stream() {
        runtime::cuda::check(cudaGetDevice(&s_.device), "cudaGetDevice");
        s_.pool  = make_pool(s_.device);
        s_.pools = s_.pool != nullptr;
        if (const auto rc = cudaStreamCreate(&s_.handle); rc != cudaSuccess) {
            if (s_.pool != nullptr) (void)cudaMemPoolDestroy(s_.pool);
            runtime::cuda::check(rc, "cudaStreamCreate");
        }
    }
    stream(const stream&)            = delete;
    stream& operator=(const stream&) = delete;
    /// Waits for the stream's work, then frees what it used. An error in that
    /// work is not reported here: call wait() to see it.
    ~stream() {
        (void)cudaStreamSynchronize(s_.handle);
        free_pending();
        if (s_.release_libraries != nullptr) {   // on the stream's device, where they were made
            int current = 0;
            const bool restore = cudaGetDevice(&current) == cudaSuccess;
            (void)cudaSetDevice(s_.device);
            s_.release_libraries(s_);
            if (restore) (void)cudaSetDevice(current);
        }
        (void)cudaStreamDestroy(s_.handle);
        // Released by the runtime once any block still out is freed.
        if (s_.pool != nullptr) (void)cudaMemPoolDestroy(s_.pool);
        (void)cudaGetLastError();
    }

    /// Waits for every operation enqueued on the stream, then frees the
    /// temporaries they used. Throws std::runtime_error with CUDA's message
    /// for an error in that work; the temporaries are freed first.
    void wait() {
        const cudaError_t rc = cudaStreamSynchronize(s_.handle);
        free_pending();
        runtime::cuda::check(rc, "stream::wait");
    }

    /// Whether wait() would return at once: the work is done, or has failed.
    [[nodiscard]] bool ready() const noexcept {
        const cudaError_t rc = cudaStreamQuery(s_.handle);
        if (rc == cudaErrorNotReady) return false;
        if (rc != cudaSuccess) (void)cudaGetLastError();
        return true;
    }

    /// The temporaries that wait() will free.
    /// The frees waiting for wait(): shared memory's, and device memory's
    /// where the device has no stream-ordered pool.
    [[nodiscard]] std::size_t pending_frees() const noexcept { return s_.pending.size(); }
    /// Whether the device has a stream-ordered pool, which the stream's
    /// device temporaries come from.
    [[nodiscard]] bool stream_ordered_pool() const noexcept { return s_.pools; }
    /// The CUDA stream, for the caller's own kernels, ordered with MTL5's.
    [[nodiscard]] cudaStream_t native_handle() const noexcept { return s_.handle; }
    /// The device the stream belongs to.
    [[nodiscard]] int device() const noexcept { return s_.device; }

    /// For MTL5's operations that take a stream, not part of the API: while
    /// it lives, the calling thread's device work goes on this stream, with
    /// the stream's device current.
    class scope {
    public:
        explicit scope(stream& s) : prev_(runtime::cuda::enqueue_target()) {
            int current = 0;
            runtime::cuda::check(cudaGetDevice(&current), "cudaGetDevice");
            if (current != s.s_.device) {
                runtime::cuda::check(cudaSetDevice(s.s_.device), "cudaSetDevice");
                restore_ = current;
            }
            runtime::cuda::enqueue_target() = &s.s_;
        }
        scope(const scope&)            = delete;
        scope& operator=(const scope&) = delete;
        ~scope() {
            runtime::cuda::enqueue_target() = prev_;
            if (restore_ >= 0) (void)cudaSetDevice(restore_);
        }

    private:
        runtime::cuda::stream_state* prev_;
        int                          restore_ = -1;
    };

private:
    // After the stream's wait: frees what waited for it. A stream-ordered
    // allocation still recorded outlived its call (an operand the call
    // resized, say); its owner frees it, by cudaFree, which takes pool memory too.
    /// A pool of device memory for this stream alone, keeping its freed
    /// blocks for reuse until the stream goes; nullptr where the device has no
    /// pools or one cannot be made, and the scope then allocates as without one.
    static cudaMemPool_t make_pool(int device) noexcept {
        int supported = 0;
        if (cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, device) != cudaSuccess || supported == 0) {
            (void)cudaGetLastError();
            return nullptr;
        }
        cudaMemPoolProps props{};
        props.allocType     = cudaMemAllocationTypePinned;
        props.location.type = cudaMemLocationTypeDevice;
        props.location.id   = device;
        cudaMemPool_t pool = nullptr;
        if (cudaMemPoolCreate(&pool, &props) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        std::uint64_t keep = ~std::uint64_t{0};
        (void)cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep);
        (void)cudaGetLastError();
        return pool;
    }

    void free_pending() noexcept {
        for (void* p : s_.pending) (void)cudaFree(p);
        s_.pending.clear();
        s_.ordered.clear();
    }

    runtime::cuda::stream_state s_;
};

} // namespace mtl::device

#endif // MTL5_HAS_CUDA
