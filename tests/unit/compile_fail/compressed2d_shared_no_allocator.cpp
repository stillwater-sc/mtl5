// compressed2D owns growable arrays, so its memory space needs an allocator.
// memory_space::shared<R> is host-accessible, but allocates only where runtime
// R provides shared memory (#1017), and this runtime provides none: a
// compressed2D in it must not compile, rather than quietly use host memory
// (#223).
// EXPECT-ERROR: needs a memory space with an allocator
#include <cstddef>
#include <mtl/mat/compressed2D.hpp>

// A device runtime that allocates nothing (#1017): its memory kinds only
// describe memory the caller owns.
struct describe_only {
    static constexpr const char* name = "describe only";
    template <typename T> static constexpr bool supports = true;
    static void copy_bytes(void*, const void*, std::size_t) {}
};

using shared_params = mtl::mat::parameters<mtl::tag::row_major, mtl::detail::c_index,
                                            mtl::mat::non_fixed::dimensions, mtl::tag::on_heap,
                                            std::size_t, mtl::memory_space::shared<describe_only>>;

int main() {
    mtl::mat::compressed2D<double, shared_params> A(3, 3);
    return static_cast<int>(A.nnz());
}
