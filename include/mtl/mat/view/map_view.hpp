#pragma once
// MTL5 -- Map view: reindex matrix access via row and column permutation vectors.
// map_view(A, row_map, col_map): A_view(i,j) = A(row_map[i], col_map[j])
#include <cstddef>
#include <stdexcept>
#include <vector>
#include <mtl/config.hpp>
#include <mtl/detail/index.hpp>   // index_base_of
#include <mtl/detail/exceptions.hpp>
#include <mtl/traits/category.hpp>
#include <mtl/traits/ashape.hpp>

namespace mtl::mat::view {

/// Non-owning view with index remapping via permutation vectors.
///
/// Every map entry must index the matrix, checked once at construction in
/// every build (#826); an entry may repeat. Element access (r, c) is checked
/// when bounds_checking is on, as dense2D's is.
template <typename Matrix>
class map_view {
public:
    using value_type      = typename Matrix::value_type;
    using size_type       = typename Matrix::size_type;
    using const_reference = value_type;
    using reference       = value_type;
    /// Its indices are positions in the maps, counted from 0, whatever the
    /// matrix's index base (detail::index_base_of, issue 1133).
    static constexpr std::size_t index_base = 0;

    map_view(const Matrix& m,
             const std::vector<size_type>& row_map,
             const std::vector<size_type>& col_map)
        : ref_(m), row_map_(row_map), col_map_(col_map) {
        // A map entry is an index of m, so it is counted from m's base: 1 to
        // n for a one-based m (issue 1133).
        constexpr auto b = static_cast<size_type>(::mtl::detail::index_base_of<Matrix>());
        for (size_type r : row_map_)
            if (r < b || r - b >= m.num_rows())
                ::mtl::detail::throw_or_abort(std::out_of_range("map_view: row map entry out of range"));
        for (size_type c : col_map_)
            if (c < b || c - b >= m.num_cols())
                ::mtl::detail::throw_or_abort(std::out_of_range("map_view: column map entry out of range"));
    }

    value_type operator()(size_type r, size_type c) const {
        if constexpr (bounds_checking) {
            if (r >= row_map_.size() || c >= col_map_.size())
                ::mtl::detail::throw_or_abort(std::out_of_range("map_view: index out of range"));
        }
        return ref_(row_map_[r], col_map_[c]);
    }

    size_type num_rows() const { return row_map_.size(); }
    size_type num_cols() const { return col_map_.size(); }
    size_type size()     const { return num_rows() * num_cols(); }

    const Matrix& base() const { return ref_; }

private:
    const Matrix& ref_;
    std::vector<size_type> row_map_;
    std::vector<size_type> col_map_;
};

} // namespace mtl::mat::view

namespace mtl::traits {
template <typename Matrix>
struct category<mat::view::map_view<Matrix>> {
    using type = category_t<Matrix>;
};
} // namespace mtl::traits

namespace mtl::ashape {
template <typename Matrix>
struct ashape<::mtl::mat::view::map_view<Matrix>> {
    using type = mat<typename Matrix::value_type>;
};
} // namespace mtl::ashape

namespace mtl {
/// Create a map view with row and column remapping.
template <typename Matrix>
auto mapped(const Matrix& A,
            const std::vector<typename Matrix::size_type>& row_map,
            const std::vector<typename Matrix::size_type>& col_map) {
    return mat::view::map_view<Matrix>(A, row_map, col_map);
}

/// Deleted for an rvalue (#695): the view refers to its matrix, so a view of a
/// temporary dangles once the full expression ends. Name the matrix first.
template <typename Matrix>
void mapped(const Matrix&&,
            const std::vector<typename Matrix::size_type>&,
            const std::vector<typename Matrix::size_type>&) = delete;
} // namespace mtl
