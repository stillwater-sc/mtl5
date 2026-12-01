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
//   - template <class T> static handle allocate(std::size_t n): n
//     value-initialized elements, a null handle for n == 0, aligned for SIMD
//     loads;
//   - template <class T> static void deallocate(handle h, std::size_t n) noexcept.
// A container that owns its storage needs an allocating space. A space without
// an allocator can still describe a view of memory the caller owns.
//
// A space may also name its storage by something other than a pointer
// (#1017): template <class T> using handle_type = ...; T* when it declares
// none. A Metal buffer, an OpenCL cl_mem or a Vulkan VkBuffer is an object
// addressed by an offset, not an address. The contract is std::mdspan's
// data_handle_type: copyable and nothrow movable, not necessarily
// dereferenceable. A space with a handle that is not a pointer also provides
//   - static handle offset(handle h, std::size_t i): the handle of element i;
//   - static T* address(handle h): the host address of the first element, when
//     the space is host-accessible (never called with a handle that names no
//     storage);
// and a value-initialized handle names no storage. detail::handle_traits
// gives every space this interface, pointers included.
//
// The device memory kinds (#1017) take the runtime that allocates them, the
// programming model, as an argument, so no space carries a vendor's name:
//   - device<R>:  memory only R's devices can touch;
//   - shared<R>:  memory the host and R's devices can both address, under R's
//                 ordering rules (managed, shared or integrated memory);
//   - pinned<R>:  host memory page-locked by R, for fast transfers.
// R defaults to runtime::preferred, the build's runtime. Each kind allocates
// through R where R provides that kind, and is a describe-only space (a view
// of the caller's memory, no owning storage) where it does not. Moving data
// between spaces is explicit: mtl::copy (include/mtl/memory/copy.hpp).
#include <concepts>
#include <cstddef>
#include <type_traits>

#include <mtl/detail/aligned_allocator.hpp>
#include <mtl/memory/runtime.hpp>

namespace mtl::detail {

/// The handle a runtime names memory of one kind by: its device_handle<T>,
/// shared_handle<T> (DeviceRuntime, optional), or T* when it declares none.
template <typename R, typename T>
struct runtime_device_handle { using type = T*; };
template <typename R, typename T>
    requires requires { typename R::template device_handle<T>; }
struct runtime_device_handle<R, T> { using type = typename R::template device_handle<T>; };

template <typename R, typename T>
struct runtime_shared_handle { using type = T*; };
template <typename R, typename T>
    requires requires { typename R::template shared_handle<T>; }
struct runtime_shared_handle<R, T> { using type = typename R::template shared_handle<T>; };

} // namespace mtl::detail

namespace mtl::memory_space {

/// Host memory: MTL5's default, over-aligned operator new and delete.
struct host {
    static constexpr bool host_accessible   = true;
    static constexpr bool device_accessible = false;
    static constexpr const char* name = "host";

    template <typename T>
    using handle_type = T*;

    template <typename T>
    [[nodiscard]] static T* allocate(std::size_t n) { return detail::allocate_aligned<T>(n); }

    template <typename T>
    static void deallocate(T* p, std::size_t n) noexcept { detail::deallocate_aligned<T>(p, n); }
};

/// Device memory of runtime R, which host code cannot touch.
template <typename R = runtime::preferred>
struct device {
    static_assert(DeviceRuntime<R>,
        "memory_space::device<R>: R must be a DeviceRuntime. In a build without an "
        "accelerator runtime::preferred is runtime::none, so device<> names no runtime");
    using runtime = R;
    static constexpr bool host_accessible   = false;
    static constexpr bool device_accessible = true;
    static constexpr const char* name = "device";

    /// R's device_handle<T>, or T* when R declares none.
    template <typename T>
    using handle_type = typename detail::runtime_device_handle<R, T>::type;

    template <typename T>
        requires requires(std::size_t n) { { R::template allocate_device<T>(n) } -> std::same_as<handle_type<T>>; }
    [[nodiscard]] static handle_type<T> allocate(std::size_t n) { return R::template allocate_device<T>(n); }

    // Two overloads, so a pointer space still deduces T from its argument
    // (deallocate(p, n)), while a handle space takes it explicitly.
    template <typename T>
        requires std::is_same_v<handle_type<T>, T*>
              && requires(T* p, std::size_t n) { R::template deallocate_device<T>(p, n); }
    static void deallocate(T* p, std::size_t n) noexcept { R::template deallocate_device<T>(p, n); }
    template <typename T>
        requires (!std::is_same_v<handle_type<T>, T*>)
              && requires(handle_type<T> h, std::size_t n) { R::template deallocate_device<T>(h, n); }
    static void deallocate(handle_type<T> h, std::size_t n) noexcept { R::template deallocate_device<T>(h, n); }

    /// The handle of element i, for a handle that is not an element pointer
    /// (handle_traits steps a T* itself). A pointer to an opaque token is such
    /// a handle, so the constraint is only that R provides offset.
    template <typename H>
        requires requires(H h, std::size_t i) { { R::offset(h, i) } -> std::same_as<H>; }
    [[nodiscard]] static H offset(H h, std::size_t i) { return R::offset(h, i); }
};

/// Memory the host and R's devices can both address (CUDA or HIP managed
/// memory, SYCL USM shared, Metal shared storage, an integrated GPU's memory).
/// Both may address it, but not at the same instant: the host touches it only
/// while no device work writing it is in flight.
template <typename R = runtime::preferred>
struct shared {
    static_assert(DeviceRuntime<R>,
        "memory_space::shared<R>: R must be a DeviceRuntime. In a build without an "
        "accelerator runtime::preferred is runtime::none, so shared<> names no runtime");
    using runtime = R;
    static constexpr bool host_accessible   = true;
    static constexpr bool device_accessible = true;
    static constexpr const char* name = "shared";

    /// R's shared_handle<T>, or T* when R declares none. Shared Metal storage
    /// is a buffer with a host contents pointer, so its handle carries both.
    template <typename T>
    using handle_type = typename detail::runtime_shared_handle<R, T>::type;

    template <typename T>
        requires requires(std::size_t n) { { R::template allocate_shared<T>(n) } -> std::same_as<handle_type<T>>; }
    [[nodiscard]] static handle_type<T> allocate(std::size_t n) { return R::template allocate_shared<T>(n); }

    template <typename T>
        requires std::is_same_v<handle_type<T>, T*>
              && requires(T* p, std::size_t n) { R::template deallocate_shared<T>(p, n); }
    static void deallocate(T* p, std::size_t n) noexcept { R::template deallocate_shared<T>(p, n); }
    template <typename T>
        requires (!std::is_same_v<handle_type<T>, T*>)
              && requires(handle_type<T> h, std::size_t n) { R::template deallocate_shared<T>(h, n); }
    static void deallocate(handle_type<T> h, std::size_t n) noexcept { R::template deallocate_shared<T>(h, n); }

    /// The handle of element i, for a handle that is not an element pointer
    /// (handle_traits steps a T* itself). A pointer to an opaque token is such
    /// a handle, so the constraint is only that R provides offset.
    template <typename H>
        requires requires(H h, std::size_t i) { { R::offset(h, i) } -> std::same_as<H>; }
    [[nodiscard]] static H offset(H h, std::size_t i) { return R::offset(h, i); }

    /// The host address of a handle's first element, for a handle that is not
    /// an element pointer: shared memory is host-accessible.
    template <typename H>
        requires requires(H h) { { R::address(h) } -> std::convertible_to<const volatile void*>; }
    [[nodiscard]] static auto address(H h) { return R::address(h); }
};

/// Host memory page-locked by R, so transfers to and from R's devices can be
/// DMA'd. The host touches it like any host memory; kernels do not. It is
/// host memory, so its handle is always a pointer.
template <typename R = runtime::preferred>
struct pinned {
    static_assert(DeviceRuntime<R>,
        "memory_space::pinned<R>: R must be a DeviceRuntime. In a build without an "
        "accelerator runtime::preferred is runtime::none, so pinned<> names no runtime");
    using runtime = R;
    static constexpr bool host_accessible   = true;
    static constexpr bool device_accessible = false;
    static constexpr const char* name = "pinned";

    template <typename T>
    using handle_type = T*;

    template <typename T>
        requires requires(std::size_t n) { { R::template allocate_pinned<T>(n) } -> std::same_as<T*>; }
    [[nodiscard]] static T* allocate(std::size_t n) { return R::template allocate_pinned<T>(n); }

    template <typename T>
        requires requires(T* p, std::size_t n) { R::template deallocate_pinned<T>(p, n); }
    static void deallocate(T* p, std::size_t n) noexcept { R::template deallocate_pinned<T>(p, n); }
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

namespace detail {

/// The handle space S names T storage by: S::handle_type<T>, or T* for a space
/// that declares none (#1017).
template <typename S, typename T>
struct space_handle { using type = T*; };
template <typename S, typename T>
    requires requires { typename S::template handle_type<T>; }
struct space_handle<S, T> { using type = typename S::template handle_type<T>; };

template <typename S, typename T>
using space_handle_t = typename space_handle<S, T>::type;

} // namespace detail

/// A memory space that can allocate and free storage for T.
template <typename S, typename T = double>
concept AllocatingMemorySpace = MemorySpace<S> && requires(std::size_t n, detail::space_handle_t<S, T> h) {
    { S::template allocate<T>(n) } -> std::same_as<detail::space_handle_t<S, T>>;
    S::template deallocate<T>(h, n);
};

namespace detail {

/// How space S names T storage, with one interface for pointers and for the
/// handles that are not (#1017, following std::mdspan's accessor policy):
///   handle_type        S::handle_type<T>, or T*
///   const_handle_type  const T* for a pointer; the handle itself otherwise
///                      (as for mdspan, constness is the accessor's business)
///   is_pointer         whether handle_type is T*
///   offset(h, i)       the handle of element i: h + i, or S::offset(h, i)
///   address(h)         the host address of the first element, in a
///                      host-accessible space: h, or S::address(h)
///   same(a, b)         whether two handles name the same storage, where that
///                      can be told: equal pointers, or equal handles of a
///                      type with ==; false for a handle without ==
///   is_null(h)         whether h names no storage (nullptr, or a
///                      value-initialized handle of a type with ==)
template <typename S, typename T>
struct handle_traits {
    using handle_type       = space_handle_t<S, T>;
    static constexpr bool is_pointer = std::is_same_v<handle_type, T*>;
    using const_handle_type = std::conditional_t<is_pointer, const T*, handle_type>;

    static_assert(is_pointer || (std::copyable<handle_type> && std::is_nothrow_move_constructible_v<handle_type>),
        "memory space handle: a handle must be copyable and nothrow movable (std::mdspan's "
        "data_handle_type contract)");

    [[nodiscard]] static handle_type offset(handle_type h, std::size_t i) {
        if constexpr (is_pointer) return h + i;
        else {
            static_assert(requires { { S::offset(h, i) } -> std::same_as<handle_type>; },
                "memory space handle: a space whose handle is not a pointer must provide offset(h, i)");
            return S::offset(h, i);
        }
    }

    [[nodiscard]] static T* address(handle_type h) requires (static_cast<bool>(S::host_accessible)) {
        if constexpr (is_pointer) return h;
        else {
            static_assert(requires { { S::address(h) } -> std::same_as<T*>; },
                "memory space handle: a host-accessible space whose handle is not a pointer must "
                "provide address(h), returning T*");
            return S::address(h);
        }
    }
    [[nodiscard]] static const T* address(const_handle_type h)
        requires (static_cast<bool>(S::host_accessible) && is_pointer
                  && !std::is_same_v<handle_type, const_handle_type>) {
        return h;
    }

    [[nodiscard]] static bool same(const_handle_type a, const_handle_type b) noexcept {
        if constexpr (is_pointer || std::equality_comparable<handle_type>) return a == b;
        else { static_cast<void>(a); static_cast<void>(b); return false; }
    }

    [[nodiscard]] static bool is_null(const_handle_type h) noexcept {
        if constexpr (is_pointer) return h == nullptr;
        else if constexpr (std::equality_comparable<handle_type>) return h == handle_type{};
        else { static_cast<void>(h); return false; }
    }
};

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

/// The runtime a memory space belongs to: S::runtime for a device memory kind,
/// runtime::none for host memory and for a space that names no runtime.
template <typename S>
struct runtime_of_space { using type = runtime::none; };
template <typename S>
    requires requires { typename S::runtime; }
struct runtime_of_space<S> { using type = typename S::runtime; };

template <typename S>
using runtime_of_space_t = typename runtime_of_space<S>::type;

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
