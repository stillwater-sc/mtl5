#pragma once
// MTL5 -- Vector parameter bundle
#include <cstddef>
#include <type_traits>
#include <mtl/tag/orientation.hpp>
#include <mtl/tag/storage.hpp>
#include <mtl/vec/dimension.hpp>
#include <mtl/memory/memory_space.hpp>

namespace mtl::vec {

/// Parameter bundle for vector types. Space is where the elements live (#223):
/// memory_space::host by default.
template <
    typename Orientation = tag::col_major,
    typename Dimensions  = non_fixed::dimension,
    typename Storage     = tag::on_heap,
    typename SizeType    = std::size_t,
    typename Space       = memory_space::host
>
struct parameters {
    using orientation = Orientation;
    using dimensions_type = Dimensions;
    using storage     = Storage;
    using size_type   = SizeType;
    /// Where the elements live (#223); memory_space::host by default.
    using memory_space = Space;
    static_assert(mtl::MemorySpace<Space>, "vec::parameters: Space must be a MemorySpace");

    static constexpr bool is_fixed = Dimensions::is_fixed;
    static_assert(!std::is_same_v<Storage, tag::on_stack> || is_fixed,
        "Stack storage requires fixed-size dimensions");
};

} // namespace mtl::vec
