#pragma once
// MTL5 -- Forward declarations for all key types

#include <cstddef>

namespace mtl {

// -- Tags ----------------------------------------------------------------
namespace tag {
    struct row_major;
    struct col_major;
    struct dense;
    struct sparse;
    struct on_stack;
    struct on_heap;
    struct read_only;
} // namespace tag

namespace detail {
    struct c_index;
    struct f_index;
} // namespace detail

// -- Matrix types --------------------------------------------------------
namespace mat {
    template <typename Orientation, typename Index, typename Dimensions,
              typename Storage, typename SizeType, typename Space>
    struct parameters;

    namespace non_fixed { struct dimensions; }
    template <std::size_t R, std::size_t C> struct fixed_dimensions;

    template <typename Value, typename Parameters> class dense2D;
    template <typename Value, typename Parameters> class compressed2D;
    template <typename Value, typename Parameters> class coordinate2D;
    template <typename Value, typename Parameters> class ell_matrix;
    template <typename Value>                      class identity2D;
} // namespace mat

// -- Vector types --------------------------------------------------------
namespace vec {
    template <typename Orientation, typename Dimensions,
              typename Storage, typename SizeType, typename Space>
    struct parameters;

    namespace non_fixed { struct dimension; }
    template <std::size_t N> struct fixed_dimension;

    template <typename Value, typename Parameters> class dense_vector;
    template <typename Value, typename Parameters> class sparse_vector;
    template <typename Value>                      class strided_vector_ref;
} // namespace vec

// -- Math ----------------------------------------------------------------
namespace math {
    template <typename T> struct add;
    template <typename T> struct mult;
    template <typename Op, typename T> struct identity_t;

    template <typename T> constexpr T zero();
    template <typename T> constexpr T one();
} // namespace math

// -- N-dimensional array -----------------------------------------------------
namespace array {
    template <std::size_t N> class shape;
    template <typename Value, std::size_t N, typename Order> class ndarray;
} // namespace array

// -- Tensor types --------------------------------------------------------
namespace tensor {
    template <typename Value, std::size_t Rank, std::size_t Dim> class tensor;
    template <typename Value, std::size_t Dim> class symmetric_tensor;
    template <typename Value, std::size_t Dim> class antisymmetric_tensor;
} // namespace tensor

// -- Generators ----------------------------------------------------------
namespace generators {
    template <typename Value> class hilbert;
    template <typename Value> class lehmer;
    template <typename Value> class lotkin;
    template <typename Value> class ones;
    template <typename Value> class minij;
} // namespace generators

// -- ITL -----------------------------------------------------------------
namespace itl {
    template <typename Real> class basic_iteration;
    template <typename Real> class cyclic_iteration;
    template <typename Real> class noisy_iteration;
} // namespace itl

} // namespace mtl
