// Handles that are not pointers (#1017): a memory space may name its storage
// by an object and an offset (a Metal buffer, an OpenCL cl_mem), following
// std::mdspan's data_handle_type contract. These tests run the storage block,
// the dense containers and mtl::copy against buffer_emulated, whose handle is
// a buffer object and a byte offset (emulated_runtime.hpp), and check that
// every space whose handle is a pointer is unchanged.
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <mtl/mtl.hpp>
#include <mtl/detail/same_object.hpp>

#include "emulated_runtime.hpp"

using namespace mtl;
using mtl_test::buffer_emulated;

namespace {

using bdev  = memory_space::device<buffer_emulated>;
using bshrd = memory_space::shared<buffer_emulated>;
using bh    = buffer_emulated::handle<double>;

template <typename Space>
using vec_in = vec::dense_vector<double, vec::parameters<tag::col_major, vec::non_fixed::dimension,
                                                         tag::on_heap, std::size_t, Space>>;
template <typename Space, typename Orientation = tag::row_major>
using mat_in = mat::dense2D<double, mat::parameters<Orientation, detail::c_index, mat::non_fixed::dimensions,
                                                    tag::on_heap, std::size_t, Space>>;

// The block's heap state before #1017: a pointer, a size and an ownership mode.
struct pointer_heap_layout {
    double*                  data;
    std::size_t              size;
    detail::memory_category  category;
};

} // namespace

TEST_CASE("handle: pointer spaces keep their pointer", "[detail][handle][1017]") {
    using detail::handle_traits;
    STATIC_REQUIRE(std::is_same_v<memory_space::host::handle_type<double>, double*>);
    STATIC_REQUIRE(std::is_same_v<memory_space::pinned<buffer_emulated>::handle_type<double>, double*>);
    STATIC_REQUIRE(std::is_same_v<memory_space::device<mtl_test::emulated>::handle_type<double>, double*>);
    STATIC_REQUIRE(handle_traits<memory_space::host, double>::is_pointer);
    STATIC_REQUIRE(std::is_same_v<handle_traits<memory_space::host, double>::const_handle_type, const double*>);

    // The containers' data() is the pointer it always was.
    STATIC_REQUIRE(std::is_same_v<decltype(std::declval<vec::dense_vector<double>&>().data()), double*>);
    STATIC_REQUIRE(std::is_same_v<decltype(std::declval<const vec::dense_vector<double>&>().data()), const double*>);
    STATIC_REQUIRE(std::is_same_v<decltype(std::declval<mat::dense2D<double>&>().data()), double*>);
    STATIC_REQUIRE(std::is_same_v<decltype(std::declval<const mat::dense2D<double>&>().data()), const double*>);

    // And the block's layout is unchanged.
    STATIC_REQUIRE(sizeof(detail::contiguous_memory_block<double, tag::on_heap>) == sizeof(pointer_heap_layout));

    double buf[4] = {};
    CHECK(handle_traits<memory_space::host, double>::offset(buf, 3) == buf + 3);
}

TEST_CASE("handle: a space can name storage by an object and an offset", "[detail][handle][1017]") {
    using T = detail::handle_traits<bdev, double>;
    STATIC_REQUIRE(std::is_same_v<bdev::handle_type<double>, bh>);
    STATIC_REQUIRE(std::is_same_v<bshrd::handle_type<double>, bh>);
    STATIC_REQUIRE(!T::is_pointer);
    STATIC_REQUIRE(std::is_same_v<T::const_handle_type, bh>);
    STATIC_REQUIRE(AllocatingMemorySpace<bdev, double>);
    STATIC_REQUIRE(AllocatingMemorySpace<bshrd, double>);
    STATIC_REQUIRE(std::is_same_v<vec_in<bdev>::handle_type, bh>);
    STATIC_REQUIRE(std::is_same_v<mat_in<bdev>::const_handle_type, bh>);

    buffer_emulated::buffer b{nullptr, 0};
    const bh h{&b, 8};
    CHECK(T::offset(h, 3) == bh{&b, 8 + 3 * sizeof(double)});
    CHECK(T::is_null(bh{}));
    CHECK_FALSE(T::is_null(h));
    CHECK(T::same(h, bh{&b, 8}));
    CHECK_FALSE(T::same(h, bh{&b, 16}));
}

TEST_CASE("handle: device containers allocate and free through the handle", "[detail][handle][1017]") {
    buffer_emulated::reset();
    const auto live = buffer_emulated::live;
    {
        vec_in<bdev> v(5);
        CHECK(buffer_emulated::live == live + 1);
        CHECK(v.data().buf != nullptr);
        CHECK(v.data().offset == 0);

        vec_in<bdev> moved(std::move(v));   // takes the handle, allocates nothing
        CHECK(buffer_emulated::live == live + 1);
        CHECK(v.size() == 0);
        CHECK(v.data() == bh{});

        vec_in<bdev> w(3);
        w = std::move(moved);               // frees w's buffer, takes moved's
        CHECK(buffer_emulated::live == live + 1);
        CHECK(w.size() == 5);

        vec_in<bdev> empty(0);              // no elements, no buffer
        CHECK(empty.data() == bh{});
        CHECK(buffer_emulated::live == live + 1);

        mat_in<bdev> A(3, 4);
        CHECK(buffer_emulated::live == live + 2);
        A.change_dim(2, 2);                 // resizes through the space
        CHECK(buffer_emulated::live == live + 2);
        CHECK(buffer_emulated::allocs == 4);
    }
    CHECK(buffer_emulated::live == live);
}

TEST_CASE("handle: copy moves data to device buffers and back", "[detail][handle][1017]") {
    buffer_emulated::reset();
    SECTION("vector") {
        const vec::dense_vector<double> h = {1.0, 2.0, 3.0};
        const auto d = copy_to<bdev>(h);
        CHECK(buffer_emulated::to_device == 1);
        const auto back = to_host(d);
        CHECK(buffer_emulated::to_host == 1);
        STATIC_REQUIRE(std::is_same_v<std::remove_cvref_t<decltype(back)>, vec::dense_vector<double>>);
        CHECK(back(0) == 1.0);
        CHECK(back(1) == 2.0);
        CHECK(back(2) == 3.0);
    }
    SECTION("matrix, device to device") {
        const mat::dense2D<double> h = {{1.0, 2.0}, {3.0, 4.0}};
        const auto d = copy_to<bdev>(h);
        mat_in<bdev> d2(2, 2);
        mtl::copy(d, d2);
        CHECK(buffer_emulated::on_device == 1);
        const auto back = to_host(d2);
        CHECK(back(0, 0) == 1.0);
        CHECK(back(0, 1) == 2.0);
        CHECK(back(1, 0) == 3.0);
        CHECK(back(1, 1) == 4.0);
    }
    SECTION("empty") {
        const vec::dense_vector<double> h(0);
        const auto d = copy_to<bdev>(h);
        CHECK(to_host(d).size() == 0);
        CHECK(buffer_emulated::to_device + buffer_emulated::to_host == 0);
    }
}

TEST_CASE("handle: views by offset into one device buffer", "[detail][handle][1017]") {
    buffer_emulated::reset();
    using T = detail::handle_traits<bdev, double>;
    vec_in<bdev> whole(4);
    mtl::copy(vec::dense_vector<double>{1.0, 2.0, 3.0, 4.0}, whole);
    const bh base = whole.data();

    SECTION("disjoint views copy on the device") {
        vec_in<bdev> lo(2, base);
        vec_in<bdev> hi(2, T::offset(base, 2));
        CHECK_FALSE(lo.owns_memory());
        mtl::copy(lo, hi);
        CHECK(buffer_emulated::on_device == 1);
        const auto back = to_host(whole);
        CHECK(back(2) == 1.0);
        CHECK(back(3) == 2.0);
    }
    SECTION("overlapping views are rejected") {
        vec_in<bdev> a(3, base);
        vec_in<bdev> b(3, T::offset(base, 1));
        CHECK_THROWS_AS(mtl::copy(a, b), std::invalid_argument);
        CHECK(buffer_emulated::on_device == 0);
    }
    SECTION("the same view copies nothing") {
        vec_in<bdev> a(4, base);
        mtl::copy(whole, a);
        CHECK(buffer_emulated::on_device == 0);
    }
    SECTION("a view frees nothing") {
        const auto live = buffer_emulated::live;
        { vec_in<bdev> a(4, base); }
        CHECK(buffer_emulated::live == live);
    }
}

TEST_CASE("handle: shared buffers are host-accessible through their address", "[detail][handle][1017]") {
    buffer_emulated::reset();
    vec_in<bshrd> v(3);
    v[0] = 1.0;
    v[1] = 2.0;
    v[2] = 3.0;
    double sum = 0.0;
    for (double x : v) sum += x;
    CHECK(sum == 6.0);
    CHECK(v.begin() == buffer_emulated::address(v.data()));

    SECTION("copy to the host uses the runtime") {
        const auto h = to_host(v);
        CHECK(buffer_emulated::to_host == 1);
        CHECK(h(2) == 3.0);
    }
    SECTION("conversion between host-accessible spaces (#1012) is a host loop") {
        const vec::dense_vector<double> h(v);
        CHECK(h(1) == 2.0);
        vec_in<bshrd> w(3);
        w = h;
        CHECK(w[1] == 2.0);
        CHECK(buffer_emulated::to_host + buffer_emulated::to_device == 0);
    }
    SECTION("a matrix too") {
        mat_in<bshrd> A(2, 2);
        A(1, 0) = 5.0;
        const auto h = to_host(A);
        CHECK(h(1, 0) == 5.0);
    }
    SECTION("overlapping shared views are seen, and copied on the host") {
        using T = detail::handle_traits<bshrd, double>;
        vec_in<bshrd> a(2, v.data());
        vec_in<bshrd> b(2, T::offset(v.data(), 1));
        CHECK(detail::storage_overlaps(a, b));
        mtl::copy(a, b);
        CHECK(buffer_emulated::on_device == 0);
        CHECK(v[1] == 1.0);
        CHECK(v[2] == 2.0);
    }
}

TEST_CASE("handle: an empty container never asks the runtime for a null handle's address (review of issue 1017)",
          "[detail][handle][1017]") {
    buffer_emulated::reset();
    vec_in<bshrd> v;                      // default-constructed: no buffer
    CHECK(v.begin() == nullptr);
    CHECK(v.begin() == v.end());
    vec_in<bshrd> w(3);
    vec_in<bshrd> taken(std::move(w));    // w is left empty
    CHECK(w.begin() == w.end());
    mat_in<bshrd> A;
    CHECK(A.begin() == A.end());
    const vec::dense_vector<double> h(v); // a host loop over nothing
    CHECK(h.size() == 0);
    CHECK(buffer_emulated::null_address_calls == 0);
}
