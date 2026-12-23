#pragma once
// MTL5 -- Index types (replaces MTL4 c_index / f_index)
// c_index: 0-based (C-style), f_index: 1-based (Fortran-style)
#include <cstddef>
#include <type_traits>
#include <utility>

namespace mtl::detail {

/// 0-based index (C/C++ convention) -- default
struct c_index {
    static constexpr std::size_t base = 0;
    static constexpr std::size_t to_internal(std::size_t i) { return i; }
    static constexpr std::size_t to_external(std::size_t i) { return i; }
};

/// 1-based index (Fortran convention). Index 0 is out of range: to_internal(0)
/// wraps to SIZE_MAX, which every bounds check rejects (dense2D's element
/// access checks ri >= num_rows() when bounds_checking is on), and which is
/// undefined to use without one, like any out-of-range index (#838).
struct f_index {
    static constexpr std::size_t base = 1;
    static constexpr std::size_t to_internal(std::size_t i) { return i - 1; }
    static constexpr std::size_t to_external(std::size_t i) { return i + 1; }
};

/// The first index of M's element access: 1 for a matrix with f_index, else 0.
/// A type that states its own (a static index_base, as map_view does: its
/// indices are positions in its maps) has that. A view with neither, such as
/// trans(A), passes its indices through to the matrix it wraps, so it has that
/// matrix's base.
template <typename M>
constexpr std::size_t index_base_of() {
    if constexpr (requires { M::index_base; })
        return M::index_base;
    else if constexpr (requires { M::index_type::base; })
        return M::index_type::base;
    else if constexpr (requires(const M& x) { x.base(); })
        return index_base_of<std::remove_cvref_t<decltype(std::declval<const M&>().base())>>();
    else
        return 0;
}

} // namespace mtl::detail
