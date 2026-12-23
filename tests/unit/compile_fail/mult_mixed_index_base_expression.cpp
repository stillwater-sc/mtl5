// This translation unit MUST NOT COMPILE.
//
// A + B with a one-based A and a zero-based B reads both at the same indices,
// so it has no element access to give: every index is out of range in one of
// them. mult refuses it at compile time (issue 1133), rather than throwing
// out_of_range at run time or reading out of bounds.
//
// EXPECT-ERROR: different index bases
#include <mtl/mtl.hpp>

int main() {
    using one = mtl::mat::parameters<mtl::tag::row_major, mtl::detail::f_index>;
    mtl::mat::dense2D<double, one> A(2, 2);
    mtl::mat::dense2D<double> B(2, 2), C(2, 2);
    mtl::mult(A + B, B, C);
    return 0;
}
