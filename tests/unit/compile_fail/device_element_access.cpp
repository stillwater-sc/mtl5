// This translation unit MUST NOT COMPILE.
//
// Storage in a memory space the host cannot access (memory_space::device) has
// no element access (#223): reading it from host code would be undefined
// behaviour at run time, so it is a compile error instead. If the
// `requires host_access` on dense_vector's subscript is ever removed, this file
// starts compiling and the test turns red.
//
// GCC and Clang name the failed constraint (host_access); MSVC 2022 reports
// error C7500, "no function satisfied its constraints".
//
// EXPECT-ERROR: host_access|satisfied its constraints|associated constraints

#include <mtl/vec/dense_vector.hpp>

int main() {
    double buffer[4] = {};
    mtl::vec::dense_vector<double,
        mtl::vec::parameters<mtl::tag::col_major, mtl::vec::non_fixed::dimension, mtl::tag::on_heap,
                             std::size_t, mtl::memory_space::device>> v(4, buffer);
    return static_cast<int>(v[0]);
}
