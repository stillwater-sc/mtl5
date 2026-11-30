// compressed2D owns growable arrays, so its memory space needs an allocator.
// memory_space::unified is host-accessible but has none until #225: a
// compressed2D in it must not compile, rather than quietly use host memory
// (#223).
// EXPECT-ERROR: needs a memory space with an allocator
#include <cstddef>
#include <mtl/mat/compressed2D.hpp>

using unified_params = mtl::mat::parameters<mtl::tag::row_major, mtl::detail::c_index,
                                            mtl::mat::non_fixed::dimensions, mtl::tag::on_heap,
                                            std::size_t, mtl::memory_space::unified>;

int main() {
    mtl::mat::compressed2D<double, unified_params> A(3, 3);
    return static_cast<int>(A.nnz());
}
