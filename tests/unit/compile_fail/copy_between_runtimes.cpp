// This translation unit MUST NOT COMPILE.
//
// mtl::copy moves bytes through the runtime that owns the device side (#1017).
// Two different runtimes share no transport, so copying device memory of one
// into device memory of another must not compile: the caller stages through
// host memory with two copies.
//
// EXPECT-ERROR: different device runtimes
#include <cstddef>
#include <cstring>
#include <mtl/memory/copy.hpp>

template <int Id>
struct test_runtime {
    static constexpr const char* name = "test";
    template <typename T> static constexpr bool supports = true;
    static void copy_bytes(void* d, const void* s, std::size_t n) { std::memcpy(d, s, n); }
};

template <typename Space>
using vec_in = mtl::vec::dense_vector<double,
    mtl::vec::parameters<mtl::tag::col_major, mtl::vec::non_fixed::dimension, mtl::tag::on_heap,
                         std::size_t, Space>>;

int main() {
    double a[2] = {}, b[2] = {};
    vec_in<mtl::memory_space::device<test_runtime<1>>> x(2, a);
    vec_in<mtl::memory_space::device<test_runtime<2>>> y(2, b);
    mtl::copy(x, y);
    return 0;
}
