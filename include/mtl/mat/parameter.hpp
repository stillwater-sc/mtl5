#pragma once
// MTL5 -- Matrix parameter bundle (replaces MTL4 matrix::parameters)
// Collects orientation, index style, dimensions, storage, and size_type
#include <cstddef>
#include <mtl/tag/orientation.hpp>
#include <mtl/tag/storage.hpp>
#include <mtl/detail/index.hpp>
#include <mtl/mat/dimension.hpp>
#include <mtl/memory/memory_space.hpp>

namespace mtl::mat {

/// Parameter bundle for matrix types. Space is where the elements live (#223):
/// memory_space::host by default.
template <
    typename Orientation = tag::row_major,
    typename Index       = detail::c_index,
    typename Dimensions  = non_fixed::dimensions,
    typename Storage     = tag::on_heap,
    typename SizeType    = std::size_t,
    typename Space       = memory_space::host
>
struct parameters {
    using orientation = Orientation;
    using index_type  = Index;
    using dimensions_type = Dimensions;
    using storage     = Storage;
    using size_type   = SizeType;
    /// Where the elements live (#223); memory_space::host by default.
    using memory_space = Space;
    static_assert(mtl::MemorySpace<Space>, "mat::parameters: Space must be a MemorySpace");

    static constexpr bool is_fixed = Dimensions::is_fixed;
    static_assert(!std::is_same_v<Storage, tag::on_stack> || is_fixed,
        "Stack storage requires fixed-size dimensions");

    static_assert(
        std::is_same_v<Orientation, tag::row_major> ||
        std::is_same_v<Orientation, tag::col_major>,
        "Orientation must be tag::row_major or tag::col_major"
    );
};

} // namespace mtl::mat
