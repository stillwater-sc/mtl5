// This translation unit MUST NOT COMPILE.
//
// copy_to<Space>(x) returns a new container that owns its storage (#1017), so
// Space must be able to allocate. A device kind whose runtime provides no
// device memory cannot, and copy_to must say so rather than fail deep inside
// the container.
//
// EXPECT-ERROR: Space must be able to allocate
#include <cstddef>
#include <mtl/memory/copy.hpp>

struct describe_only {
    static constexpr const char* name = "describe only";
    template <typename T> static constexpr bool supports = true;
    static void copy_bytes(void*, const void*, std::size_t) {}
};

int main() {
    mtl::vec::dense_vector<double> h(3, 1.0);
    auto d = mtl::copy_to<mtl::memory_space::device<describe_only>>(h);
    return static_cast<int>(d.size());
}
