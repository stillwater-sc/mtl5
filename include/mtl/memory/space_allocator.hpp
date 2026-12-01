#pragma once
// MTL5 -- a standard allocator over a memory space, for growable arrays (#223)
//
// contiguous_memory_block holds a fixed-size buffer, which is what dense2D and
// dense_vector need. compressed2D's three arrays grow as entries are inserted,
// so they stay standard vectors, and the memory space reaches them through the
// vector's allocator:
//
//   detail::space_vector<T, memory_space::host>  is  std::vector<T>
//   detail::space_vector<T, Space>               is  std::vector<T, space_allocator<T, Space>>
//
// The host case is std::vector<T> itself, not an equivalent allocator, so a
// host compressed2D has the same type, the same storage and the same code as
// before #223, and ref_major() and friends still return std::vector&.
//
// A space's allocate<T>(n) returns n LIVE, value-initialized elements, and its
// deallocate<T>(p, n) destroys them (the contract contiguous_memory_block
// relies on). A standard allocator hands out raw storage instead, and the
// vector constructs and destroys each element itself, through
// allocator_traits. space_allocator therefore asks the space for bytes:
// allocate<std::byte>(n * sizeof(T)) gives storage in which the vector creates
// its T objects, and std::byte has no lifetime to manage. construct and
// destroy are the standard ones (placement new and ~T()), which matters: a
// container may construct through its allocator into storage the allocator
// never gave it (MSVC's vector::insert builds its temporary that way), so an
// allocator must not assume the target already holds a live object.
//
// The space aligns its blocks for SIMD loads (memory_space::host: 64 bytes);
// allocate checks the block against alignof(T) and throws std::bad_alloc if a
// space hands out less.
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

#include <mtl/detail/exceptions.hpp>
#include <mtl/memory/memory_space.hpp>

namespace mtl::detail {

template <typename T, typename Space>
class space_allocator {
    static_assert(MemorySpace<Space>, "space_allocator: Space must be a memory space");
    static_assert(AllocatingMemorySpace<Space, std::byte>,
        "space_allocator: owning storage needs a memory space with an allocator "
        "(a device memory kind has one only where its runtime provides that kind, #1017)");
    static_assert(host_accessible_v<Space>,
        "space_allocator: a growable array constructs its elements on the host, "
        "so its memory space must be host-accessible");

public:
    using value_type  = T;
    using memory_space = Space;
    // Stateless: any two allocators of one space can free each other's storage.
    using propagate_on_container_move_assignment = std::true_type;
    using is_always_equal = std::true_type;

    space_allocator() noexcept = default;
    template <typename U>
    space_allocator(const space_allocator<U, Space>&) noexcept {}

    template <typename U>
    struct rebind { using other = space_allocator<U, Space>; };

    [[nodiscard]] T* allocate(std::size_t n) {
        if (n == 0) return nullptr;
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw_or_abort(std::bad_array_new_length());
        std::byte* raw = Space::template allocate<std::byte>(n * sizeof(T));
        if (raw == nullptr) throw_or_abort(std::bad_alloc());
        if (reinterpret_cast<std::uintptr_t>(raw) % alignof(T) != 0) {
            Space::template deallocate<std::byte>(raw, n * sizeof(T));
            throw_or_abort(std::bad_alloc());
        }
        return reinterpret_cast<T*>(raw);
    }

    void deallocate(T* p, std::size_t n) noexcept {
        if (p == nullptr) return;
        Space::template deallocate<std::byte>(reinterpret_cast<std::byte*>(p), n * sizeof(T));
    }

    template <typename U>
    friend bool operator==(const space_allocator&, const space_allocator<U, Space>&) noexcept {
        return true;
    }
};

template <typename T, typename Space>
struct space_vector_impl { using type = std::vector<T, space_allocator<T, Space>>; };
template <typename T>
struct space_vector_impl<T, ::mtl::memory_space::host> { using type = std::vector<T>; };

/// A growable array in memory space Space: std::vector<T> for host memory.
template <typename T, typename Space>
using space_vector = typename space_vector_impl<T, Space>::type;

} // namespace mtl::detail
