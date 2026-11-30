// compressed2D builds and reads its CSR arrays on the host (the constructors,
// operator(), the inserter, every kernel that walks ref_major()), so a
// compressed2D in a space the host cannot touch must not compile (#223). A
// device-resident CSR comes with the GPU backend (#225).
// EXPECT-ERROR: must be host-accessible
#include <cstddef>
#include <mtl/mat/compressed2D.hpp>

using device_params = mtl::mat::parameters<mtl::tag::row_major, mtl::detail::c_index,
                                           mtl::mat::non_fixed::dimensions, mtl::tag::on_heap,
                                           std::size_t, mtl::memory_space::device>;

int main() {
    mtl::mat::compressed2D<double, device_params> A(3, 3);
    return static_cast<int>(A.nnz());
}
