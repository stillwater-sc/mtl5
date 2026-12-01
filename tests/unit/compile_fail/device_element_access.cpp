// This translation unit MUST NOT COMPILE.
//
// Storage in a memory space the host cannot access (memory_space::device<R>) has
// no element access (#223): reading it from host code would be undefined
// behaviour at run time, so it is a compile error instead. If the
// `requires host_access` on dense_vector's subscript is ever removed, this file
// starts compiling and the test turns red.
//
// GCC and Clang name the failed constraint (host_access); MSVC 2022 reports
// error C7500, "no function satisfied its constraints".
//
// EXPECT-ERROR: host_access|satisfied its constraints|associated constraints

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
    double buffer[4] = {};
    mtl::vec::dense_vector<double,
        mtl::vec::parameters<mtl::tag::col_major, mtl::vec::non_fixed::dimension, mtl::tag::on_heap,
                             std::size_t, mtl::memory_space::device<describe_only>>> v(4, buffer);
    return static_cast<int>(v[0]);
}
