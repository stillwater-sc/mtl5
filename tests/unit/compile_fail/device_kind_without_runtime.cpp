// This translation unit MUST NOT COMPILE.
//
// A device memory kind defaults to runtime::preferred, the build's runtime
// (#1017). A build that enables no accelerator has none, so naming
// memory_space::device<> there must be a compile error, not host memory
// relabelled as device memory.
//
// EXPECT-ERROR: must be a DeviceRuntime
#include <cstddef>
#include <mtl/vec/dense_vector.hpp>

int main() {
    double buffer[4] = {};
    mtl::vec::dense_vector<double,
        mtl::vec::parameters<mtl::tag::col_major, mtl::vec::non_fixed::dimension, mtl::tag::on_heap,
                             std::size_t, mtl::memory_space::device<>>> v(4, buffer);
    return static_cast<int>(v.size());
}
