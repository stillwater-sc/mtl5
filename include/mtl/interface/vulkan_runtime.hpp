#pragma once
// MTL5 -- runtime::vulkan, the Vulkan runtime tag (#1022)
//
// The tag and its memory operations, apart from the operations in
// vulkan.hpp: runtime.hpp includes this header in a build that links
// MTL5::vulkan (MTL5_HAS_VULKAN), so that runtime::preferred, and with it
// memory_space::device<>, names Vulkan there. It depends on nothing else in
// MTL5. See vulkan.hpp for the backend as a whole.
#if defined(MTL5_HAS_VULKAN)

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <mtl/memory/zero_fill.hpp>

extern "C" {
const char* mtl5_vulkan_last_error();
int         mtl5_vulkan_last_error_code();
int         mtl5_vulkan_inject_fault(int site);
int         mtl5_vulkan_inject_fault_after(int site, int skips);
std::size_t mtl5_vulkan_submissions();
double      mtl5_vulkan_set_dispatch_budget(double flops);
std::size_t mtl5_vulkan_sgemm_submissions();
std::size_t mtl5_vulkan_sgemm_staged_submissions();
const char* mtl5_vulkan_init_error();
int         mtl5_vulkan_available();
const char* mtl5_vulkan_device_name();
void*       mtl5_vulkan_alloc(std::size_t bytes, int shared);
void        mtl5_vulkan_free(void* buf);
int         mtl5_vulkan_set_device_mapping(int on);
void*       mtl5_vulkan_contents(const void* buf);
int         mtl5_vulkan_copy_to_buffer(void* dst, std::size_t dst_off, const void* src, std::size_t bytes);
int         mtl5_vulkan_copy_from_buffer(void* dst, const void* src, std::size_t src_off, std::size_t bytes);
int         mtl5_vulkan_copy_buffer(void* dst, std::size_t dst_off, const void* src, std::size_t src_off,
                                    std::size_t bytes);
int         mtl5_vulkan_fill_zero(void* buf, std::size_t off, std::size_t bytes);
int         mtl5_vulkan_sgemm(int trans_a, int trans_b, std::size_t m, std::size_t n, std::size_t k,
                              const void* a, std::size_t a_off, std::size_t a_rows, std::size_t a_cols,
                              const void* b, std::size_t b_off, std::size_t b_rows, std::size_t b_cols,
                              void* c, std::size_t c_off);
int         mtl5_vulkan_sgemv(int trans_a, std::size_t m, std::size_t n,
                              const void* a, std::size_t a_off, std::size_t a_rows, std::size_t a_cols,
                              const void* x, std::size_t x_off, void* y, std::size_t y_off);
std::size_t mtl5_vulkan_set_factor_block(std::size_t nb);
int         mtl5_vulkan_sgetrf(int col_major, std::size_t n, void* a, std::size_t a_off, std::uint32_t* piv,
                               float* diag, int* status);
int         mtl5_vulkan_spotrf(int col_major, std::size_t n, void* a, std::size_t a_off, const void* upper,
                               std::size_t upper_off, float* diag, int* status);
}

namespace mtl::runtime {

/// Vulkan compute (#1022). See the top of this header.
struct vulkan {
    static constexpr const char* name = "vulkan";

    /// Only float: MTL5's shaders compute in float, and most of the GPUs this
    /// backend is for (Adreno among them) have no FP64.
    template <typename T> static constexpr bool supports = std::is_same_v<T, float>;

    /// A VkBuffer with its memory (opaque, owned by the allocation that made
    /// it) and a byte offset into it. A value-initialized handle names no
    /// storage.
    template <typename T>
    struct buffer {
        void*       object = nullptr;
        std::size_t offset = 0;   // in bytes
        friend bool operator==(const buffer&, const buffer&) = default;
    };
    template <typename T> using device_handle = buffer<T>;
    template <typename T> using shared_handle = buffer<T>;

    /// Whether Vulkan can run here: an instance, a device with a compute
    /// queue, and MTL5's pipelines on it, not since lost. init_error() says
    /// why not: the initialization error, or the device loss.
    static bool available() { return mtl5_vulkan_available() != 0; }
    static const char* device_name() { return mtl5_vulkan_device_name(); }
    static const char* init_error() { return mtl5_vulkan_init_error(); }

    template <typename T>
    static buffer<T> offset(buffer<T> h, std::size_t i) { return {h.object, h.offset + i * sizeof(T)}; }

    /// The host address of a shared buffer's element; nullptr for device
    /// memory, which the host does not address. After a device loss Vulkan
    /// no longer guarantees the mapped contents, so host access to shared
    /// memory throws std::runtime_error; pointers taken before the loss must
    /// not be used either.
    template <typename T>
    static T* address(buffer<T> h) {
        auto* base = static_cast<unsigned char*>(mtl5_vulkan_contents(h.object));
        if (base == nullptr && h.object != nullptr && !available())
            throw std::runtime_error(std::string("runtime::vulkan: ") + init_error());
        return base == nullptr ? nullptr : reinterpret_cast<T*>(base + h.offset);
    }

    template <typename T>
    static bool overlaps(buffer<T> a, buffer<T> b, std::size_t bytes) {
        return a.object == b.object && a.offset < b.offset + bytes && b.offset < a.offset + bytes;
    }

    /// Zero-filled: only types whose T{} is zero bytes (zero_fill.hpp).
    template <typename T>
        requires ::mtl::detail::zero_fill_is_value_init_v<T>
    [[nodiscard]] static buffer<T> allocate_device(std::size_t n) { return allocate<T>(n, 0); }
    template <typename T> static void deallocate_device(buffer<T> h, std::size_t) noexcept { mtl5_vulkan_free(h.object); }
    /// The host addresses shared memory through vkMapMemory, whose pointer
    /// Vulkan aligns to minMemoryMapAlignment: at least 64 bytes, so only
    /// types aligned to 64 or less.
    template <typename T>
        requires ::mtl::detail::zero_fill_is_value_init_v<T> && (alignof(T) <= 64)
    [[nodiscard]] static buffer<T> allocate_shared(std::size_t n) { return allocate<T>(n, 1); }
    template <typename T> static void deallocate_shared(buffer<T> h, std::size_t) noexcept { mtl5_vulkan_free(h.object); }

    /// Host to host: DeviceRuntime requires it; mtl::copy uses memmove there.
    static void copy_bytes(void* dst, const void* src, std::size_t bytes) { std::memmove(dst, src, bytes); }
    template <typename T>
    static void copy_bytes(buffer<T> dst, const void* src, std::size_t bytes) {
        check(mtl5_vulkan_copy_to_buffer(dst.object, dst.offset, src, bytes));
    }
    template <typename T>
    static void copy_bytes(void* dst, buffer<T> src, std::size_t bytes) {
        check(mtl5_vulkan_copy_from_buffer(dst, src.object, src.offset, bytes));
    }
    template <typename T>
    static void copy_bytes(buffer<T> dst, buffer<T> src, std::size_t bytes) {
        check(mtl5_vulkan_copy_buffer(dst.object, dst.offset, src.object, src.offset, bytes));
    }

    /// Throws for a nonzero code: std::bad_alloc when memory ran out (code 2,
    /// a staging buffer for a copy, say), std::runtime_error with the Vulkan
    /// layer's message for anything else.
    static void check(int rc) {
        if (rc == 0) return;
        if (rc == 2) throw std::bad_alloc();
        throw std::runtime_error(std::string("runtime::vulkan: ") + mtl5_vulkan_last_error());
    }

private:
    template <typename T>
    static buffer<T> allocate(std::size_t n, int shared) {
        if (n == 0) return {};
        if (n > static_cast<std::size_t>(-1) / sizeof(T)) throw std::bad_alloc();
        void* b = mtl5_vulkan_alloc(n * sizeof(T), shared);
        if (b == nullptr) {
            // Only memory that ran out is std::bad_alloc (code 2); any other
            // failure, a disabled backend among them, carries Vulkan's message.
            if (mtl5_vulkan_last_error_code() == 2) throw std::bad_alloc();
            throw std::runtime_error(std::string("runtime::vulkan: ") + mtl5_vulkan_last_error());
        }
        return {b, 0};
    }
};

} // namespace mtl::runtime

#endif // MTL5_HAS_VULKAN
