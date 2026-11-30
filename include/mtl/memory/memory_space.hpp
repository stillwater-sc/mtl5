#pragma once
// MTL5 -- memory spaces: where a container's elements live (#223)
//
// A memory space is a small policy type that says where storage lives and how
// it is allocated. It is the storage-layer prerequisite for the distributed
// (#224) and GPU (#225) backends: per-rank host buffers and device buffers need
// somewhere to live, and the dispatch traits need to know where the data is,
// not only its scalar type.
//
// A space is a template argument of mat::parameters and vec::parameters (the
// last one, defaulting to memory_space::host), and dense2D and dense_vector
// pass it to their contiguous_memory_block. The default changes nothing:
// memory_space::host allocates as MTL5 always has, with over-aligned new and
// delete (detail::allocate_aligned), so dense2D<double> is the same type with
// the same storage and the same code.
//
// A MemorySpace provides:
//   - host_accessible:   whether host code may read and write the elements.
//                        Element access (A(i, j), v[i], iterators) requires it,
//                        so touching device memory from the host fails to
//                        compile rather than at run time.
//   - device_accessible: whether a device kernel may.
//   - name:              for diagnostics and benchmark provenance.
// An AllocatingMemorySpace also provides
//   - template <class T> static T* allocate(std::size_t n): n value-initialized
//     elements, nullptr for n == 0, aligned for SIMD loads;
//   - template <class T> static void deallocate(T* p, std::size_t n) noexcept.
// A container that owns its storage needs an allocating space. A space without
// an allocator can still describe a view of memory the caller owns.
//
// device and unified are declared, so that types and dispatch can name them,
// but have no allocator yet: the GPU backend (#225) supplies one.
#include <concepts>
#include <cstddef>

#include <mtl/detail/aligned_allocator.hpp>

namespace mtl::memory_space {

/// Host memory: MTL5's default, over-aligned operator new and delete.
struct host {
    static constexpr bool host_accessible   = true;
    static constexpr bool device_accessible = false;
    static constexpr const char* name = "host";

    template <typename T>
    [[nodiscard]] static T* allocate(std::size_t n) { return detail::allocate_aligned<T>(n); }

    template <typename T>
    static void deallocate(T* p, std::size_t n) noexcept { detail::deallocate_aligned<T>(p, n); }
};

/// Device memory, which host code cannot touch. No allocator until #225.
struct device {
    static constexpr bool host_accessible   = false;
    static constexpr bool device_accessible = true;
    static constexpr const char* name = "device";
};

/// Memory that both the host and a device can touch (CUDA managed memory, or
/// the host on an integrated part). No allocator until #225.
struct unified {
    static constexpr bool host_accessible   = true;
    static constexpr bool device_accessible = true;
    static constexpr const char* name = "unified";
};

} // namespace mtl::memory_space

namespace mtl {

/// A memory space: says where elements live and who may touch them.
template <typename S>
concept MemorySpace = requires {
    { S::host_accessible }   -> std::convertible_to<bool>;
    { S::device_accessible } -> std::convertible_to<bool>;
    { S::name }              -> std::convertible_to<const char*>;
};

/// A memory space that can allocate and free storage for T.
template <typename S, typename T = double>
concept AllocatingMemorySpace = MemorySpace<S> && requires(std::size_t n, T* p) {
    { S::template allocate<T>(n) } -> std::same_as<T*>;
    S::template deallocate<T>(p, n);
};

namespace detail {

/// The memory space a type names (T::memory_space), or memory_space::host for
/// a type that names none: a parameter bundle written before #223, an
/// expression, a view or a user type, all of which address host memory.
template <typename T>
struct memory_space_of { using type = memory_space::host; };
template <typename T>
    requires requires { typename T::memory_space; }
struct memory_space_of<T> { using type = typename T::memory_space; };

template <typename T>
using memory_space_of_t = typename memory_space_of<T>::type;

} // namespace detail

/// Whether host code may read and write elements in space S; false for a type
/// that is not a MemorySpace. (`MemorySpace<S> && S::host_accessible` would
/// still substitute S::host_accessible, a hard error for such a type.)
template <typename S>
inline constexpr bool host_accessible_v = [] {
    if constexpr (MemorySpace<S>) return static_cast<bool>(S::host_accessible);
    else return false;
}();

} // namespace mtl
