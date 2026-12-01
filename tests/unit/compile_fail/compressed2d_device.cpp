// compressed2D builds and reads its CSR arrays on the host (the constructors,
// operator(), the inserter, every kernel that walks ref_major()), so a
// compressed2D in a space the host cannot touch must not compile (#223). A
// device-resident CSR comes with a device backend (#225).
// EXPECT-ERROR: must be host-accessible
#include <cstddef>
#include <mtl/mat/compressed2D.hpp>

// A device runtime that allocates nothing (#1017): its memory kinds only
// describe memory the caller owns.
struct describe_only {
    static constexpr const char* name = "describe only";
    template <typename T> static constexpr bool supports = true;
    static void copy_bytes(void*, const void*, std::size_t) {}
};

using device_params = mtl::mat::parameters<mtl::tag::row_major, mtl::detail::c_index,
                                           mtl::mat::non_fixed::dimensions, mtl::tag::on_heap,
                                           std::size_t, mtl::memory_space::device<describe_only>>;

int main() {
    mtl::mat::compressed2D<double, device_params> A(3, 3);
    return static_cast<int>(A.nnz());
}
