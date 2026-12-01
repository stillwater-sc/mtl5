// This translation unit MUST NOT COMPILE.
//
// A runtime may name its memory by a handle that is not a pointer (#1017).
// Two views in one device space can name overlapping parts of one buffer, and
// the runtime's copy_bytes needs disjoint ranges, but only the runtime can
// tell whether two of its handles overlap. A runtime without overlaps(dst,
// src, bytes) therefore cannot copy within one of its device spaces.
//
// EXPECT-ERROR: overlaps\(dst, src, bytes\)
#include <cstddef>
#include <cstring>
#include <mtl/memory/copy.hpp>

struct buffer_runtime {
    static constexpr const char* name = "test";
    template <typename T> static constexpr bool supports = true;

    template <typename T>
    struct handle {
        unsigned char* bytes  = nullptr;
        std::size_t    offset = 0;
        friend bool operator==(const handle&, const handle&) = default;
    };
    template <typename T> using device_handle = handle<T>;
    template <typename T>
    static handle<T> offset(handle<T> h, std::size_t i) { return {h.bytes, h.offset + i * sizeof(T)}; }

    static void copy_bytes(void* d, const void* s, std::size_t n) { std::memcpy(d, s, n); }
    template <typename T>
    static void copy_bytes(handle<T> d, handle<T> s, std::size_t n) {
        std::memcpy(d.bytes + d.offset, s.bytes + s.offset, n);
    }
};

using space = mtl::memory_space::device<buffer_runtime>;
using vec_in = mtl::vec::dense_vector<double,
    mtl::vec::parameters<mtl::tag::col_major, mtl::vec::non_fixed::dimension, mtl::tag::on_heap,
                         std::size_t, space>>;

int main() {
    unsigned char buf[4 * sizeof(double)] = {};
    buffer_runtime::handle<double> h{buf, 0};
    vec_in x(2, h);
    vec_in y(2, buffer_runtime::offset(h, 2));
    mtl::copy(x, y);
    return 0;
}
