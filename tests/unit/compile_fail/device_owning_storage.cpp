// This translation unit MUST NOT COMPILE.
//
// An owning container allocates through its memory space (#223), and
// memory_space::device<R> allocates only where runtime R provides device
// memory (#1017); this runtime provides none. Constructing an owning device vector must therefore fail with the
// static_assert in contiguous_memory_block, not allocate host memory and call
// it device memory.
//
// EXPECT-ERROR: needs a memory space with an allocator

#include <cstddef>
#include <mtl/vec/dense_vector.hpp>

// A device runtime that allocates nothing (#1017): its memory kinds only
// describe memory the caller owns.
struct describe_only {
    static constexpr const char* name = "describe only";
    template <typename T> static constexpr bool supports = true;
    static void copy_bytes(void*, const void*, std::size_t) {}
};

int main() {
    mtl::vec::dense_vector<double,
        mtl::vec::parameters<mtl::tag::col_major, mtl::vec::non_fixed::dimension, mtl::tag::on_heap,
                             std::size_t, mtl::memory_space::device<describe_only>>> v(4);
    return static_cast<int>(v.size());
}
