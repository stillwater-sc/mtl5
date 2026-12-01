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

} // namespace mtl_test
