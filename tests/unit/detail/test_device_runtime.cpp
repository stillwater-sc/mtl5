// The accelerator core (#1017): device memory kinds over a runtime, the
// DeviceRuntime concept, explicit transfers (copy, copy_to, to_host), and the
// dispatch predicates, all run against host-backed test runtimes
// (emulated_runtime.hpp), since hosted CI has no GPUs.
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <mtl/mtl.hpp>
#include <mtl/interface/dispatch_traits.hpp>

#include "emulated_runtime.hpp"

using namespace mtl;
using mtl_test::emulated;

namespace {

using dev    = memory_space::device<emulated>;
using shrd   = memory_space::shared<emulated>;
using pin    = memory_space::pinned<emulated>;
using other  = memory_space::device<mtl_test::other_emulated>;

template <typename Space, typename Orientation = tag::col_major>
using vec_in = vec::dense_vector<double, vec::parameters<Orientation, vec::non_fixed::dimension,
                                                         tag::on_heap, std::size_t, Space>>;
template <typename Space, typename Orientation = tag::row_major, typename Index = detail::c_index>
using mat_in = mat::dense2D<double, mat::parameters<Orientation, Index, mat::non_fixed::dimensions,
                                                    tag::on_heap, std::size_t, Space>>;

// Whether copy(src, dst) is a valid call, for the constraint checks.
template <typename S, typename D>
concept copyable_to = requires(const S& s, D& d) { mtl::copy(s, d); };

} // namespace

TEST_CASE("device runtime: the concept and the build's runtime", "[detail][runtime][1017]") {
    STATIC_REQUIRE(DeviceRuntime<emulated>);
    STATIC_REQUIRE(DeviceRuntime<mtl_test::describe_only>);
    STATIC_REQUIRE_FALSE(DeviceRuntime<runtime::none>);
    STATIC_REQUIRE_FALSE(DeviceRuntime<int>);
    // This build enables no accelerator, so the preferred runtime is none, and
    // device<> would not compile (compile_fail/device_kind_without_runtime.cpp).
    STATIC_REQUIRE(std::is_same_v<runtime::preferred, runtime::none>);
}

TEST_CASE("device runtime: the memory kinds", "[detail][runtime][1017]") {
    STATIC_REQUIRE(MemorySpace<dev>);
    STATIC_REQUIRE(MemorySpace<shrd>);
    STATIC_REQUIRE(MemorySpace<pin>);

    STATIC_REQUIRE_FALSE(dev::host_accessible);
    STATIC_REQUIRE(dev::device_accessible);
    STATIC_REQUIRE(shrd::host_accessible);
    STATIC_REQUIRE(shrd::device_accessible);
    STATIC_REQUIRE(pin::host_accessible);
    STATIC_REQUIRE_FALSE(pin::device_accessible);

    STATIC_REQUIRE(std::is_same_v<dev::runtime, emulated>);
    STATIC_REQUIRE(std::is_same_v<detail::runtime_of_space_t<memory_space::host>, runtime::none>);

    // A kind allocates exactly where its runtime provides that kind.
    STATIC_REQUIRE(AllocatingMemorySpace<dev, double>);
    STATIC_REQUIRE(AllocatingMemorySpace<shrd, double>);
    STATIC_REQUIRE(AllocatingMemorySpace<pin, double>);
    STATIC_REQUIRE(AllocatingMemorySpace<other, double>);
    STATIC_REQUIRE_FALSE(AllocatingMemorySpace<memory_space::shared<mtl_test::other_emulated>, double>);
    STATIC_REQUIRE_FALSE(AllocatingMemorySpace<memory_space::device<mtl_test::describe_only>, double>);
}

TEST_CASE("device runtime: an owning container allocates through its runtime", "[detail][runtime][1017]") {
    emulated::reset();
    {
        vec_in<dev> d(5);
        mat_in<shrd> s(2, 3);
        vec_in<pin> p(4);
        CHECK(d.size() == 5);
        CHECK(s.size() == 6);
        CHECK(emulated::device_allocs == 1);
        CHECK(emulated::shared_allocs == 1);
        CHECK(emulated::pinned_allocs == 1);
        // Shared and pinned memory are host-accessible: element access works.
        s(1, 2) = 7.0;
        p[3] = 2.5;
        CHECK(s(1, 2) == 7.0);
        CHECK(p[3] == 2.5);
    }
    CHECK(emulated::frees == 3);
}

TEST_CASE("device runtime: the dispatch predicates", "[detail][runtime][1017]") {
    using HV = vec_in<memory_space::host>;
    using DV = vec_in<dev>;
    using SM = mat_in<shrd>;
    using OV = vec_in<other>;

    STATIC_REQUIRE(std::is_same_v<interface::runtime_of_t<DV>, emulated>);
    STATIC_REQUIRE(std::is_same_v<interface::runtime_of_t<SM>, emulated>);
    STATIC_REQUIRE(std::is_same_v<interface::runtime_of_t<HV>, runtime::none>);

    STATIC_REQUIRE(interface::same_runtime_v<DV, SM>);
    STATIC_REQUIRE(interface::same_runtime_v<DV>);
    STATIC_REQUIRE_FALSE(interface::same_runtime_v<DV, OV>);
    STATIC_REQUIRE_FALSE(interface::same_runtime_v<DV, HV>);
    STATIC_REQUIRE_FALSE(interface::same_runtime_v<HV, HV>);   // host is not a runtime

    STATIC_REQUIRE(interface::runtime_supports_v<emulated, double>);
    STATIC_REQUIRE(interface::runtime_supports_v<mtl_test::no_fp64, float>);
    STATIC_REQUIRE_FALSE(interface::runtime_supports_v<mtl_test::no_fp64, double>);
    STATIC_REQUIRE_FALSE(interface::runtime_supports_v<runtime::none, float>);

    // The host fast paths still refuse device data, and accept shared data.
    STATIC_REQUIRE_FALSE(interface::host_resident_v<DV>);
    STATIC_REQUIRE(interface::host_resident_v<SM>);
}

TEST_CASE("device runtime: copy moves a vector to the device and back", "[detail][runtime][1017]") {
    emulated::reset();
    vec::dense_vector<double> h = {1.0, 2.0, 3.0, 4.0};
    vec_in<dev> d(4);
    mtl::copy(h, d);
    CHECK(emulated::copies == 1);
    CHECK(emulated::bytes_copied == 4 * sizeof(double));

    vec::dense_vector<double> back(4, 0.0);
    mtl::copy(d, back);
    CHECK(emulated::copies == 2);
    CHECK(back[0] == 1.0);
    CHECK(back[3] == 4.0);

    // Device to device, within one runtime.
    vec_in<dev> d2(4);
    mtl::copy(d, d2);
    vec::dense_vector<double> back2(4, 0.0);
    mtl::copy(d2, back2);
    CHECK(back2[2] == 3.0);
    CHECK(emulated::copies == 4);
}

TEST_CASE("device runtime: copy moves a matrix, in either orientation and index base", "[detail][runtime][1017]") {
    SECTION("row-major, c_index") {
        mat::dense2D<double> h = {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};
        mat_in<dev> d(2, 3);
        mtl::copy(h, d);
        mat::dense2D<double> back(2, 3);
        mtl::copy(d, back);
        CHECK(back(0, 2) == 3.0);
        CHECK(back(1, 0) == 4.0);
    }
    SECTION("column-major, f_index") {
        using HM = mat_in<memory_space::host, tag::col_major, detail::f_index>;
        using DM = mat_in<dev, tag::col_major, detail::f_index>;
        HM h(2, 2);
        h(1, 1) = 1.0; h(1, 2) = 2.0; h(2, 1) = 3.0; h(2, 2) = 4.0;
        DM d(2, 2);
        mtl::copy(h, d);
        HM back(2, 2);
        mtl::copy(d, back);
        CHECK(back(1, 2) == 2.0);
        CHECK(back(2, 1) == 3.0);
    }
}

TEST_CASE("device runtime: copy at the matrix boundaries: 1x1 and empty (review of #1024)",
          "[detail][runtime][1017]") {
    SECTION("a 1x1 matrix round-trips through device memory") {
        mat::dense2D<double> h(1, 1);
        h(0, 0) = 42.0;
        auto d = mtl::copy_to<dev>(h);
        CHECK(mtl::to_host(d)(0, 0) == 42.0);
    }
    SECTION("0x3 into 3x0: the same (zero) element count, other dimensions, so it throws") {
        emulated::reset();
        mat::dense2D<double> h(0, 3);
        mat_in<dev> d(3, 0);
        CHECK_THROWS_AS(mtl::copy(h, d), std::length_error);
        CHECK(emulated::copies == 0);
    }
    SECTION("0x3 into 0x3 copies nothing, and calls no runtime") {
        emulated::reset();
        mat::dense2D<double> h(0, 3);
        mat_in<dev> d(0, 3);
        mtl::copy(h, d);
        auto back = mtl::to_host(d);
        CHECK(back.num_rows() == 0);
        CHECK(back.num_cols() == 3);
        CHECK(emulated::copies == 0);
    }
}

TEST_CASE("device runtime: copy between host spaces needs no runtime", "[detail][runtime][1017]") {
    emulated::reset();
    vec::dense_vector<double> a = {1.0, 2.0, 3.0};
    vec::dense_vector<double> b(3, 0.0);
    mtl::copy(a, b);
    CHECK(b[1] == 2.0);
    CHECK(emulated::copies == 0);

    // Host to pinned memory goes through the pinned memory's runtime.
    vec_in<pin> p(3);
    mtl::copy(a, p);
    CHECK(emulated::copies == 1);
    CHECK(p[2] == 3.0);
}

TEST_CASE("device runtime: copy checks shapes at run time", "[detail][runtime][1017]") {
    vec::dense_vector<double> h(3, 1.0);
    vec_in<dev> d(4);
    CHECK_THROWS_AS(mtl::copy(h, d), std::length_error);

    mat::dense2D<double> hm(2, 3);
    mat_in<dev> dm(3, 2);   // the same element count, other dimensions
    CHECK_THROWS_AS(mtl::copy(hm, dm), std::length_error);

    // Empty containers copy nothing, and call no runtime.
    emulated::reset();
    vec::dense_vector<double> e0;
    vec_in<dev> e1;
    mtl::copy(e0, e1);
    CHECK(emulated::copies == 0);
}

TEST_CASE("device runtime: copy checks value type, orientation and index base at compile time",
          "[detail][runtime][1017]") {
    using HV = vec_in<memory_space::host>;
    using DV = vec_in<dev>;
    using DRow = vec_in<dev, tag::row_major>;
    using DF = vec::dense_vector<float, vec::parameters<tag::col_major, vec::non_fixed::dimension,
                                                        tag::on_heap, std::size_t, dev>>;
    STATIC_REQUIRE(copyable_to<HV, DV>);
    STATIC_REQUIRE_FALSE(copyable_to<HV, DRow>);   // a column vector is not a row vector
    STATIC_REQUIRE_FALSE(copyable_to<HV, DF>);     // a transfer is not a conversion

    using HM = mat_in<memory_space::host>;
    STATIC_REQUIRE(copyable_to<HM, mat_in<dev>>);
    STATIC_REQUIRE_FALSE(copyable_to<HM, mat_in<dev, tag::col_major>>);
    STATIC_REQUIRE_FALSE(copyable_to<HM, mat_in<dev, tag::row_major, detail::f_index>>);

    // A read-only view cannot be a target.
    using RO = vec::dense_vector<double, vec::parameters<tag::col_major, vec::non_fixed::dimension,
                                                         tag::read_only, std::size_t, memory_space::host>>;
    STATIC_REQUIRE_FALSE(copyable_to<DV, RO>);
}

TEST_CASE("device runtime: copy writes through a view of the caller's buffer", "[detail][runtime][1017]") {
    vec::dense_vector<double> h = {5.0, 6.0};
    vec_in<dev> d(2);
    mtl::copy(h, d);

    std::vector<double> buffer(2, 0.0);
    mtl::copy(d, vec::dense_vector<double>(2, buffer.data()));   // a temporary view
    CHECK(buffer[0] == 5.0);
    CHECK(buffer[1] == 6.0);
}

TEST_CASE("device runtime: copy_to and to_host", "[detail][runtime][1017]") {
    emulated::reset();
    mat::dense2D<double> h = {{1.0, 2.0}, {3.0, 4.0}};
    auto d = mtl::copy_to<dev>(h);
    STATIC_REQUIRE(std::is_same_v<decltype(d), mat_in<dev>>);
    CHECK(emulated::device_allocs == 1);
    CHECK(d.num_rows() == 2);

    auto back = mtl::to_host(d);
    STATIC_REQUIRE(std::is_same_v<decltype(back), mat::dense2D<double>>);
    CHECK(back(1, 0) == 3.0);
    CHECK(emulated::copies == 2);

    // to_host always copies, even from host-accessible shared memory.
    auto s = mtl::copy_to<shrd>(h);
    auto hs = mtl::to_host(s);
    CHECK(static_cast<const void*>(hs.data()) != static_cast<const void*>(s.data()));
    hs(0, 0) = 9.0;
    CHECK(s(0, 0) == 1.0);
}

TEST_CASE("device runtime: copy_to rebinds storage the target space cannot hold", "[detail][runtime][1017]") {
    // A fixed-size vector on the stack moves to the heap of the device space.
    using SV = vec::dense_vector<double, vec::parameters<tag::col_major, vec::fixed::dimension<3>, tag::on_stack>>;
    SV s;
    s[0] = 1.0; s[1] = 2.0; s[2] = 3.0;
    auto d = mtl::copy_to<dev>(s);
    STATIC_REQUIRE(std::is_same_v<decltype(d)::actual_storage, tag::on_heap>);
    auto back = mtl::to_host(d);
    STATIC_REQUIRE(std::is_same_v<decltype(back)::actual_storage, tag::on_heap>);
    CHECK(back[2] == 3.0);

    // A read-only view's copy is a writable owner.
    const std::vector<double> buf = {7.0, 8.0};
    vec::dense_vector<double, vec::parameters<tag::col_major, vec::non_fixed::dimension, tag::read_only>>
        view(2, buf.data());
    auto dv = mtl::copy_to<dev>(view);
    STATIC_REQUIRE_FALSE(decltype(dv)::read_only);
    CHECK(mtl::to_host(dv)[1] == 8.0);
}

TEST_CASE("device runtime: compressed2D lives in shared memory its runtime allocates", "[detail][runtime][1017]") {
    using SP = mat::parameters<tag::row_major, detail::c_index, mat::non_fixed::dimensions,
                               tag::on_heap, std::size_t, shrd>;
    emulated::reset();
    {
        mat::compressed2D<double, SP> A(3, 3);
        {
            mat::inserter<mat::compressed2D<double, SP>> ins(A, 1);
            ins[0][0] << 1.0;
            ins[2][1] << 2.0;
        }
        CHECK(A.nnz() == 2);
        CHECK(A(2, 1) == 2.0);
        CHECK(emulated::shared_allocs > 0);
    }
    CHECK(emulated::frees == emulated::shared_allocs);
}

TEST_CASE("device runtime: overlapping views (review of issue 1017)", "[detail][runtime][1017]") {
    SECTION("host-accessible: copied correctly, without the runtime's disjoint-range copy") {
        emulated::reset();
        std::vector<double> buf = {1.0, 2.0, 3.0, 4.0};
        vec_in<shrd> src(3, buf.data());       // buf[0..3)
        vec_in<shrd> dst(3, buf.data() + 1);   // buf[1..4)
        mtl::copy(src, dst);
        CHECK(emulated::overlapping_copies == 0);
        CHECK(buf == std::vector<double>{1.0, 1.0, 2.0, 3.0});
    }
    SECTION("device memory of one runtime: rejected") {
        emulated::reset();
        std::vector<double> buf = {1.0, 2.0, 3.0, 4.0};
        vec_in<dev> src(3, buf.data());
        vec_in<dev> dst(3, buf.data() + 1);
        CHECK_THROWS_AS(mtl::copy(src, dst), std::invalid_argument);
        CHECK(emulated::copies == 0);
    }
    SECTION("disjoint device ranges still use the runtime") {
        emulated::reset();
        std::vector<double> buf = {1.0, 2.0, 3.0, 4.0};
        vec_in<dev> src(2, buf.data());
        vec_in<dev> dst(2, buf.data() + 2);
        mtl::copy(src, dst);
        CHECK(emulated::copies == 1);
        CHECK(emulated::overlapping_copies == 0);
        CHECK(buf == std::vector<double>{1.0, 2.0, 1.0, 2.0});
    }
}

TEST_CASE("device runtime: equal addresses in host and device memory are not the same buffer (review of issue 1017)",
          "[detail][runtime][1017]") {
    // With separate address spaces, a host pointer and a device pointer can
    // hold the same number and name different storage. The emulated device
    // memory here is the host buffer itself, which models exactly that: the
    // copy must still go through the runtime.
    emulated::reset();
    std::vector<double> buf = {1.0, 2.0};
    vec::dense_vector<double> h(2, buf.data());
    vec_in<dev> d(2, buf.data());
    mtl::copy(h, d);
    CHECK(emulated::copies == 1);
    mtl::copy(d, h);
    CHECK(emulated::copies == 2);

    // Two kinds of one runtime need not share an address space either.
    vec_in<pin> p(2, buf.data());
    mtl::copy(p, d);
    CHECK(emulated::copies == 3);

    // Within one address space the same buffer is still a no-op.
    vec_in<dev> d2(2, buf.data());
    mtl::copy(d, d2);
    CHECK(emulated::copies == 3);
}
