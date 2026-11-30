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
// vector constructs and destroys each element through allocator_traits. To
// keep both contracts without constructing an object over a live one,
// space_allocator provides its own construct and destroy:
//   - construct assigns to the element that allocate already made live;
//   - destroy resets it to a value-initialized T (a no-op for a trivially
//     destructible T), so it releases what it held, and the element stays live
//     for deallocate to destroy.
// So T must be default-constructible and assignable, as every MTL5 value type is.
#include <cstddef>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include <mtl/memory/memory_space.hpp>

namespace mtl::detail {

template <typename T, typename Space>
class space_allocator {
    static_assert(MemorySpace<Space>, "space_allocator: Space must be a memory space");
    static_assert(AllocatingMemorySpace<Space, T>,
        "space_allocator: owning storage needs a memory space with an allocator "
        "(memory_space::device and memory_space::unified get one in #225)");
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

    [[nodiscard]] T* allocate(std::size_t n) { return Space::template allocate<T>(n); }
    void deallocate(T* p, std::size_t n) noexcept { Space::template deallocate<T>(p, n); }

    /// The element at p is already live (allocate made it so): assign to it.
    template <typename U>
    void construct(U* p) { *p = U(); }

    template <typename U, typename Arg>
    void construct(U* p, Arg&& arg) {
        if constexpr (std::is_assignable_v<U&, Arg&&>) *p = std::forward<Arg>(arg);
        else *p = U(std::forward<Arg>(arg));
    }

    template <typename U, typename A0, typename A1, typename... Rest>
    void construct(U* p, A0&& a0, A1&& a1, Rest&&... rest) {
        *p = U(std::forward<A0>(a0), std::forward<A1>(a1), std::forward<Rest>(rest)...);
    }

    /// Leave the element live for deallocate, but release what it held.
    template <typename U>
    void destroy(U* p) noexcept(std::is_nothrow_default_constructible_v<U>
                                && std::is_nothrow_move_assignable_v<U>) {
        if constexpr (!std::is_trivially_destructible_v<U>) *p = U();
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
