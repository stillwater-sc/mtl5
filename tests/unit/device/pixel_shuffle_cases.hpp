#pragma once
// pixel_shuffle(X, grid_w, s, Y) on the device (#1148), checked against the
// host's: one set of cases for every backend. The including test file
// defines, before it includes this header:
//   - MTL5_DISPATCH_TRACE 1, then includes <mtl/mtl.hpp> and its backend;
//   - namespace pixel_shuffle_backend { using rt = runtime::<backend>; void require_device();
//     constexpr auto path = detail::dispatch_trace::path::pixel_shuffle_<backend>; using value_types = ...; }
//   - PIXEL_SHUFFLE_TAG, the Catch2 tag of its backend, such as "[vulkan]".
// require_device() skips a test where the backend has no device, or fails it
// where the backend's MTL5_REQUIRE_* variable is set.
//
// The kernel copies, so the device's Y equals the host's bit for bit.
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <stdexcept>
#include <tuple>

namespace pixel_shuffle_cases {

using namespace mtl;
using pixel_shuffle_backend::rt;
using dev  = memory_space::device<rt>;
using shrd = memory_space::shared<rt>;

template <typename V, typename Space, typename Orientation>
using mat_in = mat::dense2D<V, mat::parameters<Orientation, ::mtl::detail::c_index, mat::non_fixed::dimensions,
                                               tag::on_heap, std::size_t, Space>>;

// Distinct entries, exact in float: patch p, column j holds p * 1024 + j.
template <typename V, typename Orientation>
mat_in<V, memory_space::host, Orientation> patches(std::size_t m, std::size_t n) {
    mat_in<V, memory_space::host, Orientation> X(m, n);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) X(i, j) = V(double(i) * 1024.0 + double(j));
    return X;
}

template <typename HA, typename HB>
std::size_t mismatches(const HA& a, const HB& b) {
    std::size_t bad = 0;
    for (std::size_t i = 0; i < std::size_t(a.num_rows()); ++i)
        for (std::size_t j = 0; j < std::size_t(a.num_cols()); ++j)
            if (!(a(i, j) == b(i, j))) ++bad;
    return bad;
}

template <typename V, typename Space, typename OX, typename OY>
void check_case(std::size_t grid_w, std::size_t grid_h, std::size_t s, std::size_t n) {
    namespace dt = ::mtl::detail::dispatch_trace;
    INFO("grid " << grid_w << " x " << grid_h << ", s " << s << ", n " << n);
    const std::size_t m = grid_w * grid_h, ym = m / (s * s), yn = n * s * s;
    const auto H = patches<V, OX>(m, n);
    mat_in<V, memory_space::host, tag::row_major> want(ym, yn);
    pixel_shuffle(H, grid_w, s, want);
    const auto X = copy_to<Space>(H);
    mat_in<V, Space, OY> Y(ym, yn);
    dt::reset();
    pixel_shuffle(X, grid_w, s, Y);
    CHECK(dt::count(pixel_shuffle_backend::path) == 1);
    CHECK(mismatches(to_host(Y), want) == 0);
}

} // namespace pixel_shuffle_cases

TEMPLATE_LIST_TEST_CASE("pixel_shuffle on the device equals the host's (#1148)", "[pixel_shuffle][1148]" PIXEL_SHUFFLE_TAG,
                        pixel_shuffle_backend::value_types) {
    using namespace pixel_shuffle_cases;
    using V = TestType;
    pixel_shuffle_backend::require_device();
    // A merge of 2 x 2 as in Gemma 3's and LFM2's encoders, of 3 x 3, the
    // identity, and a grid past many workgroups; every orientation.
    check_case<V, dev, tag::row_major, tag::row_major>(4, 6, 2, 5);
    check_case<V, dev, tag::row_major, tag::col_major>(6, 3, 3, 7);
    check_case<V, dev, tag::col_major, tag::row_major>(3, 5, 1, 9);
    check_case<V, dev, tag::col_major, tag::col_major>(8, 4, 2, 3);
    check_case<V, shrd, tag::row_major, tag::row_major>(32, 32, 2, 72);
    check_case<V, dev, tag::row_major, tag::row_major>(64, 48, 4, 16);
}

TEMPLATE_LIST_TEST_CASE("pixel_shuffle on the device: a Y over X's storage, and the refusals (#1148)",
                        "[pixel_shuffle][1148]" PIXEL_SHUFFLE_TAG, pixel_shuffle_backend::value_types) {
    using namespace pixel_shuffle_cases;
    using V = TestType;
    pixel_shuffle_backend::require_device();
    namespace dt = ::mtl::detail::dispatch_trace;
    // Y over X's own buffer, of the same element count: written in place, row
    // 0 of Y would overwrite patches 1 .. 3 before they are read.
    const std::size_t grid_w = 8, grid_h = 8, s = 2, n = 12;
    const auto H = patches<V, tag::row_major>(grid_w * grid_h, n);
    mat_in<V, memory_space::host, tag::row_major> want(16, 48);
    pixel_shuffle(H, grid_w, s, want);
    auto X = copy_to<dev>(H);
    mat_in<V, dev, tag::row_major> Y(16, 48, X.data());
    dt::reset();
    pixel_shuffle(X, grid_w, s, Y);
    CHECK(dt::count(pixel_shuffle_backend::path) == 1);
    CHECK(mismatches(to_host(Y), want) == 0);
    // Shapes are checked before the device is asked.
    mat_in<V, dev, tag::row_major> wrong(16, 47);
    CHECK_THROWS_AS(pixel_shuffle(X, grid_w, s, wrong), std::invalid_argument);
    CHECK_THROWS_AS(pixel_shuffle(X, 6, s, Y), std::invalid_argument);
    // No columns: nothing to do.
    mat_in<V, dev, tag::row_major> E(64, 0), E4(16, 0);
    pixel_shuffle(E, grid_w, s, E4);
    CHECK(E4.num_rows() == 16);
}
