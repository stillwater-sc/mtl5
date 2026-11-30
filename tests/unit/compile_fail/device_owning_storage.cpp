// This translation unit MUST NOT COMPILE.
//
// An owning container allocates through its memory space (#223), and
// memory_space::device has no allocator until the GPU backend (#225) supplies
// one. Constructing an owning device vector must therefore fail with the
// static_assert in contiguous_memory_block, not allocate host memory and call
// it device memory.
//
// EXPECT-ERROR: needs a memory space with an allocator

#include <mtl/vec/dense_vector.hpp>

int main() {
    mtl::vec::dense_vector<double,
        mtl::vec::parameters<mtl::tag::col_major, mtl::vec::non_fixed::dimension, mtl::tag::on_heap,
                             std::size_t, mtl::memory_space::device>> v(4);
    return static_cast<int>(v.size());
}
