#pragma once
// MTL5 -- explicit transfers between memory spaces (#1017)
//
//   copy(src, dst)        dst receives src's elements; blocking
//   copy_to<Space>(x)     a new owning container in Space holding x's elements
//   to_host(x)            copy_to<memory_space::host>(x): always a copy
//
// Data moves between a host and a device space only through these: containers
// convert implicitly only between host-accessible spaces (#1012), and no
// operation inserts a transfer. The argument order is std::linalg::copy's
// (source first), not Kokkos's deep_copy(dst, src).
//
// A transfer is element-exact: it moves bytes, so the value type must be
// trivially copyable, and it never interprets them. That is what lets a posit,
// LNS or fixed-point value reach a domain-flow device unchanged (#251);
// quantization is an operation, not a transfer. Shapes must match as for
// std::linalg::copy: the same value type and orientation (and, for a matrix,
// index base), and the same dimensions at run time, or copy throws. A target
// over the caller's buffer (a view) is written through. Overlapping views of
// one buffer copy correctly when both are host-accessible; in device memory,
// where the runtime's copy needs disjoint ranges, they throw.
//
// The runtime that moves the bytes is the one the device side belongs to.
// Between two host spaces it is a host copy. Two different runtimes have no
// common transport, so copying between them does not compile: stage through
// host memory with two copies.
//
// Phase 1 is synchronous: copy returns when the bytes are in place. Ordered,
// asynchronous copies on a stream<R> come later (see the design doc,
// docs/design/accelerator-backend-architecture.md).
#include <concepts>
#include <cstddef>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <type_traits>

#include <mtl/detail/exceptions.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/mat/parameter.hpp>
#include <mtl/memory/memory_space.hpp>
#include <mtl/tag/storage.hpp>
#include <mtl/vec/dense_vector.hpp>
#include <mtl/vec/parameter.hpp>

namespace mtl::detail {

/// A handle as a runtime's copy_bytes receives it: a T* as void*, any other
/// handle as itself (#1017). Only T* is erased: a handle that is a pointer to
/// something else (an opaque buffer token) is not a host address, and must not
/// reach a copy_bytes(void*, const void*, ...) overload as one.
template <typename T, typename H>
auto transport_target(H h) {
    if constexpr (std::is_same_v<H, T*>) return static_cast<void*>(h);
    else return h;
}
template <typename T, typename H>
auto transport_source(H h) {
    if constexpr (std::is_same_v<H, T*> || std::is_same_v<H, const T*>) return static_cast<const void*>(h);
    else return h;
}

/// Copy n elements of trivially copyable T between two memory spaces, through
/// the runtime that owns the device side (see the header comment). Each side
/// is named by its space's handle (#1017): a pointer, or an object such as a
/// Metal buffer and offset, which the runtime's copy_bytes accepts as it is.
template <typename SrcSpace, typename DstSpace, typename T>
void copy_between_spaces(typename handle_traits<SrcSpace, T>::const_handle_type src,
                         typename handle_traits<DstSpace, T>::handle_type dst, std::size_t n) {
    static_assert(std::is_trivially_copyable_v<T>,
        "mtl::copy: a transfer moves bytes, so the value type must be trivially copyable");
    using ST = handle_traits<SrcSpace, T>;
    using DT = handle_traits<DstSpace, T>;
    using R1 = runtime_of_space_t<SrcSpace>;
    using R2 = runtime_of_space_t<DstSpace>;
    constexpr bool src_host = std::is_same_v<R1, runtime::none>;
    constexpr bool dst_host = std::is_same_v<R2, runtime::none>;
    static_assert(src_host || dst_host || std::is_same_v<R1, R2>,
        "mtl::copy: the source and target belong to different device runtimes, which share "
        "no transport; stage through host memory: copy(src, h); copy(h, dst)");
    // Address ranges are comparable only where both sides share an address
    // space: both host-accessible, or both in the same memory space (one kind
    // of one runtime, as DeviceRuntime specifies). A host range and a device
    // range, or two kinds of one runtime, may live in different address
    // spaces, where equal numbers mean nothing, so neither the same-buffer
    // shortcut nor the overlap check below applies to them.
    constexpr bool both_host_accessible = SrcSpace::host_accessible && DstSpace::host_accessible;
    constexpr bool same_space           = std::is_same_v<SrcSpace, DstSpace>;
    if (n == 0) return;
    const std::size_t bytes = n * sizeof(T);
    if constexpr (src_host && dst_host) {
        static_assert(both_host_accessible,
            "mtl::copy: a space that names no runtime must be host-accessible to be copied");
        const T* s = ST::address(src);
        T* d = DT::address(dst);
        if (s != d) std::memmove(static_cast<void*>(d), static_cast<const void*>(s), bytes);
        return;
    } else {
        using R = std::conditional_t<src_host, R2, R1>;
        // A runtime's copy_bytes requires disjoint ranges, but two views can
        // describe overlapping parts of one buffer: host-accessible ones are
        // copied on the host, overlap and all; device ones are rejected.
        if constexpr (both_host_accessible) {
            const T* s = ST::address(src);
            T* d = DT::address(dst);
            if (s == d) return;   // the same buffer
            const std::less<const T*> before;
            if (before(s, d + n) && before(d, s + n)) {
                std::memmove(static_cast<void*>(d), static_cast<const void*>(s), bytes);
                return;
            }
        } else if constexpr (same_space && ST::is_pointer) {
            if (src == dst) return;   // the same buffer
            const std::less<const T*> before;
            if (before(src, dst + n) && before(dst, src + n))
                throw_or_abort(std::invalid_argument(
                    "mtl::copy: the source and target overlap in device memory"));
        } else if constexpr (same_space) {
            // Handles that are not pointers: only the runtime can tell whether
            // two of them name overlapping storage.
            constexpr bool comparable = std::equality_comparable<typename ST::handle_type>
                && requires { { R::overlaps(dst, src, bytes) } -> std::convertible_to<bool>; };
            static_assert(comparable,
                "mtl::copy: copying within one device space whose handle is not a pointer needs "
                "handles with == and the runtime's overlaps(dst, src, bytes)");
            if constexpr (comparable) {
                if (src == dst) return;   // the same buffer
                if (R::overlaps(dst, src, bytes))
                    throw_or_abort(std::invalid_argument(
                        "mtl::copy: the source and target overlap in device memory"));
            }
        }
        constexpr bool transportable =
            requires { R::copy_bytes(transport_target<T>(dst), transport_source<T>(src), bytes); };
        static_assert(transportable,
            "mtl::copy: the runtime's copy_bytes does not accept these handles; a runtime whose "
            "handles are not pointers provides copy_bytes for each pair it can copy between");
        if constexpr (transportable)
            R::copy_bytes(transport_target<T>(dst), transport_source<T>(src), bytes);
    }
}

/// Parameters with their memory space replaced by Space, for copy_to. Stack
/// storage is host memory, so a fixed-size vector or matrix moving to another
/// space goes on the heap there; a read-only view's copy is a writable owner.
template <typename Params, typename Space>
struct rebind_space {
    static_assert(sizeof(Params) == 0,
        "mtl::copy_to: rebinding the memory space needs a vec::parameters or mat::parameters bundle");
};

template <typename Storage, typename Space>
using rebound_storage_t = std::conditional_t<
    std::is_same_v<Storage, tag::read_only>
        || (std::is_same_v<Storage, tag::on_stack> && !std::is_same_v<Space, memory_space::host>),
    tag::on_heap, Storage>;

template <typename O, typename D, typename St, typename Sz, typename Sp, typename Space>
struct rebind_space<vec::parameters<O, D, St, Sz, Sp>, Space> {
    using type = vec::parameters<O, D, rebound_storage_t<St, Space>, Sz, Space>;
};

template <typename O, typename I, typename D, typename St, typename Sz, typename Sp, typename Space>
struct rebind_space<mat::parameters<O, I, D, St, Sz, Sp>, Space> {
    using type = mat::parameters<O, I, D, rebound_storage_t<St, Space>, Sz, Space>;
};

template <typename Params, typename Space>
using rebind_space_t = typename rebind_space<Params, Space>::type;

} // namespace mtl::detail

namespace mtl {

/// dst receives src's elements (#1017). Both vectors have the same value type
/// and orientation; a different length throws std::length_error. Blocking.
template <typename V, typename P1, typename P2>
    requires (!vec::dense_vector<V, P2>::read_only
              && std::is_same_v<typename P1::orientation, typename P2::orientation>)
void copy(const vec::dense_vector<V, P1>& src, vec::dense_vector<V, P2>& dst) {
    if (static_cast<std::size_t>(src.size()) != static_cast<std::size_t>(dst.size()))
        detail::throw_or_abort(std::length_error("mtl::copy: the vectors have different lengths"));
    detail::copy_between_spaces<typename vec::dense_vector<V, P1>::memory_space,
                                typename vec::dense_vector<V, P2>::memory_space, V>(
        src.data(), dst.data(), static_cast<std::size_t>(src.size()));
}

/// A temporary target, such as a view built at the call site: written through.
template <typename V, typename P1, typename P2>
    requires (!vec::dense_vector<V, P2>::read_only
              && std::is_same_v<typename P1::orientation, typename P2::orientation>)
void copy(const vec::dense_vector<V, P1>& src, vec::dense_vector<V, P2>&& dst) {
    copy(src, dst);
}

/// dst receives src's elements (#1017). Both matrices have the same value
/// type, orientation and index base; other dimensions throw std::length_error.
/// Blocking.
template <typename V, typename P1, typename P2>
    requires (!mat::dense2D<V, P2>::read_only
              && std::is_same_v<typename P1::orientation, typename P2::orientation>
              && std::is_same_v<typename P1::index_type, typename P2::index_type>)
void copy(const mat::dense2D<V, P1>& src, mat::dense2D<V, P2>& dst) {
    if (static_cast<std::size_t>(src.num_rows()) != static_cast<std::size_t>(dst.num_rows())
        || static_cast<std::size_t>(src.num_cols()) != static_cast<std::size_t>(dst.num_cols()))
        detail::throw_or_abort(std::length_error("mtl::copy: the matrices have different dimensions"));
    detail::copy_between_spaces<typename mat::dense2D<V, P1>::memory_space,
                                typename mat::dense2D<V, P2>::memory_space, V>(
        src.data(), dst.data(), static_cast<std::size_t>(src.size()));
}

/// A temporary target, such as a view built at the call site: written through.
template <typename V, typename P1, typename P2>
    requires (!mat::dense2D<V, P2>::read_only
              && std::is_same_v<typename P1::orientation, typename P2::orientation>
              && std::is_same_v<typename P1::index_type, typename P2::index_type>)
void copy(const mat::dense2D<V, P1>& src, mat::dense2D<V, P2>&& dst) {
    copy(src, dst);
}

/// A new owning vector in Space holding x's elements (#1017). Space must be
/// able to allocate. Always a copy, even when Space is x's own space.
template <typename Space, typename V, typename P>
auto copy_to(const vec::dense_vector<V, P>& x) {
    static_assert(MemorySpace<Space>, "mtl::copy_to: Space must be a MemorySpace");
    static_assert(AllocatingMemorySpace<Space, V>,
        "mtl::copy_to: the result owns its storage, so Space must be able to allocate");
    using result_type = vec::dense_vector<V, detail::rebind_space_t<P, Space>>;
    result_type y(static_cast<typename result_type::size_type>(x.size()));
    copy(x, y);
    return y;
}

/// A new owning matrix in Space holding x's elements (#1017). Space must be
/// able to allocate. Always a copy, even when Space is x's own space.
template <typename Space, typename V, typename P>
auto copy_to(const mat::dense2D<V, P>& x) {
    static_assert(MemorySpace<Space>, "mtl::copy_to: Space must be a MemorySpace");
    static_assert(AllocatingMemorySpace<Space, V>,
        "mtl::copy_to: the result owns its storage, so Space must be able to allocate");
    using result_type = mat::dense2D<V, detail::rebind_space_t<P, Space>>;
    using size_type   = typename result_type::size_type;
    result_type y(static_cast<size_type>(x.num_rows()), static_cast<size_type>(x.num_cols()));
    copy(x, y);
    return y;
}

/// A new host container holding x's elements: always a copy (#1017). There is
/// no aliasing variant: a container in shared or pinned memory is already
/// host-accessible, and one in device memory can reach the host only as a copy.
template <typename C>
auto to_host(const C& x) -> decltype(copy_to<memory_space::host>(x)) {
    return copy_to<memory_space::host>(x);
}

} // namespace mtl
