#pragma once
// Test runtimes for the device memory kinds (#1017). GitHub's hosted runners
// have no GPUs, so the core's rules run against runtimes whose "device"
// memory is host memory underneath. memory_space::device<emulated> still
// declares no host access, so every compile-time rule applies exactly as on a
// real device; nothing in MTL5 dereferences that memory on the host, and the
// tests read it back only through mtl::copy.
#include <cstddef>
#include <cstring>
#include <functional>
#include <new>
#include <type_traits>

#include <mtl/memory/memory_space.hpp>

namespace mtl_test {

/// A runtime that allocates every kind, and counts its allocations and copies.
struct emulated {
    static constexpr const char* name = "emulated";
    template <typename T> static constexpr bool supports = true;

    static inline std::size_t copies = 0, bytes_copied = 0, overlapping_copies = 0;
    static inline std::size_t device_allocs = 0, shared_allocs = 0, pinned_allocs = 0, frees = 0;
    static void reset() {
        copies = bytes_copied = overlapping_copies = 0;
        device_allocs = shared_allocs = pinned_allocs = frees = 0;
    }

    /// Requires disjoint ranges, as DeviceRuntime says; counts a call that
    /// breaks the contract, and then copies forward element by element, as a
    /// conforming runtime may, so the damage is visible.
    static void copy_bytes(void* dst, const void* src, std::size_t bytes) {
        ++copies;
        bytes_copied += bytes;
        auto* d = static_cast<unsigned char*>(dst);
        const auto* s = static_cast<const unsigned char*>(src);
        if (std::less<const unsigned char*>{}(s, d + bytes) && std::less<const unsigned char*>{}(d, s + bytes)) {
            ++overlapping_copies;
            for (std::size_t i = 0; i < bytes; ++i) d[i] = s[i];
            return;
        }
        std::memcpy(dst, src, bytes);
    }

    template <typename T> [[nodiscard]] static T* allocate_device(std::size_t n) {
        ++device_allocs; return mtl::memory_space::host::allocate<T>(n);
    }
    template <typename T> static void deallocate_device(T* p, std::size_t n) noexcept {
        ++frees; mtl::memory_space::host::deallocate<T>(p, n);
    }
    template <typename T> [[nodiscard]] static T* allocate_shared(std::size_t n) {
        ++shared_allocs; return mtl::memory_space::host::allocate<T>(n);
    }
    template <typename T> static void deallocate_shared(T* p, std::size_t n) noexcept {
        ++frees; mtl::memory_space::host::deallocate<T>(p, n);
    }
    template <typename T> [[nodiscard]] static T* allocate_pinned(std::size_t n) {
        ++pinned_allocs; return mtl::memory_space::host::allocate<T>(n);
    }
    template <typename T> static void deallocate_pinned(T* p, std::size_t n) noexcept {
        ++frees; mtl::memory_space::host::deallocate<T>(p, n);
    }
};

/// A second runtime, for the rules that keep runtimes apart.
struct other_emulated {
    static constexpr const char* name = "other emulated";
    template <typename T> static constexpr bool supports = true;
    static void copy_bytes(void* dst, const void* src, std::size_t bytes) { std::memcpy(dst, src, bytes); }
    template <typename T> [[nodiscard]] static T* allocate_device(std::size_t n) {
        return mtl::memory_space::host::allocate<T>(n);
    }
    template <typename T> static void deallocate_device(T* p, std::size_t n) noexcept {
        mtl::memory_space::host::deallocate<T>(p, n);
    }
};

/// A runtime that allocates nothing: its kinds only describe memory the
/// caller owns, as memory_space::device and unified did before #1017.
struct describe_only {
    static constexpr const char* name = "describe only";
    template <typename T> static constexpr bool supports = true;
    static void copy_bytes(void* dst, const void* src, std::size_t bytes) { std::memcpy(dst, src, bytes); }
};

/// A runtime whose devices have no FP64, as Apple GPUs and most Adreno parts.
struct no_fp64 {
    static constexpr const char* name = "no fp64";
    template <typename T> static constexpr bool supports = !std::is_same_v<T, double>;
    static void copy_bytes(void* dst, const void* src, std::size_t bytes) { std::memcpy(dst, src, bytes); }
};

/// A runtime whose memory is named by a buffer object and a byte offset, not a
/// pointer, as a Metal buffer, an OpenCL cl_mem or a Vulkan VkBuffer is
/// (#1017). It exercises the handle path before any such backend exists.
/// Device memory has no host address; shared memory gives one through
/// address(h), as a shared Metal buffer's contents pointer does.
struct buffer_emulated {
    static constexpr const char* name = "buffer emulated";
    template <typename T> static constexpr bool supports = true;

    /// The buffer object: the runtime's, never dereferenced by MTL5.
    struct buffer {
        unsigned char* bytes;
        std::size_t    size;
    };

    template <typename T>
    struct handle {
        buffer*     buf    = nullptr;
        std::size_t offset = 0;   // in bytes
        friend bool operator==(const handle&, const handle&) = default;
    };
    template <typename T> using device_handle = handle<T>;
    template <typename T> using shared_handle = handle<T>;

    static inline std::size_t live = 0, allocs = 0;
    static inline std::size_t to_device = 0, to_host = 0, on_device = 0, host_to_host = 0;
    static inline std::size_t null_address_calls = 0;   // address() of a handle naming no storage
    static void reset() { allocs = to_device = to_host = on_device = host_to_host = null_address_calls = 0; }

    template <typename T>
    static handle<T> offset(handle<T> h, std::size_t i) { return {h.buf, h.offset + i * sizeof(T)}; }
    template <typename T>
    static T* address(handle<T> h) {
        // MTL5 must not ask: a real runtime may dereference the buffer object.
        if (h.buf == nullptr) { ++null_address_calls; return nullptr; }
        return std::launder(reinterpret_cast<T*>(h.buf->bytes + h.offset));
    }
    template <typename T>
    static bool overlaps(handle<T> a, handle<T> b, std::size_t bytes) {
        return a.buf == b.buf && a.offset < b.offset + bytes && b.offset < a.offset + bytes;
    }

    template <typename T>
    static handle<T> allocate(std::size_t n) {
        if (n == 0) return {};
        ++live; ++allocs;
        return {new buffer{reinterpret_cast<unsigned char*>(mtl::memory_space::host::allocate<T>(n)),
                           n * sizeof(T)}, 0};
    }
    template <typename T>
    static void deallocate(handle<T> h, std::size_t n) noexcept {
        --live;
        mtl::memory_space::host::deallocate<T>(reinterpret_cast<T*>(h.buf->bytes), n);
        delete h.buf;
    }
    template <typename T> static handle<T> allocate_device(std::size_t n) { return allocate<T>(n); }
    template <typename T> static void deallocate_device(handle<T> h, std::size_t n) noexcept { deallocate(h, n); }
    template <typename T> static handle<T> allocate_shared(std::size_t n) { return allocate<T>(n); }
    template <typename T> static void deallocate_shared(handle<T> h, std::size_t n) noexcept { deallocate(h, n); }

    // copy_bytes for each pair it can copy between.
    static void copy_bytes(void* dst, const void* src, std::size_t bytes) {
        ++host_to_host; std::memcpy(dst, src, bytes);
    }
    template <typename T>
    static void copy_bytes(handle<T> dst, const void* src, std::size_t bytes) {
        ++to_device; std::memcpy(dst.buf->bytes + dst.offset, src, bytes);
    }
    template <typename T>
    static void copy_bytes(void* dst, handle<T> src, std::size_t bytes) {
        ++to_host; std::memcpy(dst, src.buf->bytes + src.offset, bytes);
    }
    template <typename T>
    static void copy_bytes(handle<T> dst, handle<T> src, std::size_t bytes) {
        ++on_device; std::memcpy(dst.buf->bytes + dst.offset, src.buf->bytes + src.offset, bytes);
    }
};

} // namespace mtl_test
