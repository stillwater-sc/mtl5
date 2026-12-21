#pragma once
// The device row reductions (#1123), checked against the host's: one set of
// cases for every backend. The including test file defines, before it
// includes this header:
//   - MTL5_DISPATCH_TRACE 1, then includes <mtl/mtl.hpp> and its backend;
//   - namespace row_reduce_backend { using rt = runtime::<backend>; void require_device();
//     constexpr auto path = detail::dispatch_trace::path::row_reduce_<backend>; using value_types = ...; }
//   - ROW_REDUCE_TAG, the Catch2 tag of its backend, such as "[vulkan]".
// require_device() skips a test where the backend has no device, or fails it
// where the backend's MTL5_REQUIRE_* variable is set.
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace row_reduce_cases {

using namespace mtl;
using row_reduce_backend::rt;
using dev  = memory_space::device<rt>;
using shrd = memory_space::shared<rt>;

template <typename V, typename Space, typename Orientation>
using mat_in = mat::dense2D<V, mat::parameters<Orientation, ::mtl::detail::c_index, mat::non_fixed::dimensions,
                                               tag::on_heap, std::size_t, Space>>;
template <typename V, typename Space>
using vec_in = vec::dense_vector<V, vec::parameters<tag::col_major, vec::non_fixed::dimension, tag::on_heap,
                                                    std::size_t, Space>>;

// Integers in [-3, 3]: every sum and sum of squares of up to a few thousand
// of them is exact in float, so the GPU's results equal the host's.
template <typename V, typename Orientation>
mat_in<V, memory_space::host, Orientation> filled(std::size_t m, std::size_t n, int seed) {
    mat_in<V, memory_space::host, Orientation> A(m, n);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) A(i, j) = V(int((i * 3 + j * 5 + std::size_t(seed)) % 7) - 3);
    return A;
}

template <typename V, typename Space, typename Orientation>
void check_sizes(std::size_t m, std::size_t n) {
    INFO("m = " << m << ", n = " << n);
    const auto H = filled<V, Orientation>(m, n, int(m + n));
    const auto A = copy_to<Space>(H);
    vec_in<V, Space> r(m);
    vec::dense_vector<V> want(m);
    for (const row_reduction kind : {row_reduction::max, row_reduction::sum, row_reduction::sum_squares}) {
        INFO("kind = " << static_cast<int>(kind));
        namespace dt = ::mtl::detail::dispatch_trace;
        dt::reset();
        if (kind == row_reduction::max) {
            row_max(A, r);
            row_max(H, want);
        } else if (kind == row_reduction::sum) {
            row_sum(A, r);
            row_sum(H, want);
        } else {
            row_sum_squares(A, r);
            row_sum_squares(H, want);
        }
        CHECK(dt::count(row_reduce_backend::path) == 1);
        const auto got = to_host(r);
        bool same = true;
        for (std::size_t i = 0; i < m; ++i)
            if (!(got[i] == want[i])) same = false;
        CHECK(same);
    }
}

} // namespace row_reduce_cases

TEMPLATE_LIST_TEST_CASE("row reductions on the device equal the host's, at sizes off the workgroup size",
                        "[row_reduce][1123]" ROW_REDUCE_TAG, row_reduce_backend::value_types) {
    using namespace row_reduce_cases;
    row_reduce_backend::require_device();
    for (const auto [m, n] : {std::pair<std::size_t, std::size_t>{1, 1}, {3, 5}, {2, 63}, {5, 64}, {7, 65},
                              {65, 129}, {130, 1000}, {1, 3000}}) {
        check_sizes<TestType, dev, tag::row_major>(m, n);
        check_sizes<TestType, dev, tag::col_major>(m, n);
    }
    // Shared memory is host-accessible: the Matrix overload takes it and
    // hands it to the device.
    check_sizes<TestType, shrd, tag::row_major>(65, 129);
    check_sizes<TestType, shrd, tag::col_major>(7, 65);
}

TEMPLATE_LIST_TEST_CASE("row reductions on the device: many rows, few columns",
                        "[row_reduce][1123]" ROW_REDUCE_TAG, row_reduce_backend::value_types) {
    using namespace row_reduce_cases;
    row_reduce_backend::require_device();
    // More rows than one dimension of a Vulkan grid holds on some devices.
    check_sizes<TestType, dev, tag::row_major>(70000, 3);
}

TEMPLATE_LIST_TEST_CASE("row reductions on the device: a NaN makes its row's maximum NaN wherever it is",
                        "[row_reduce][1123]" ROW_REDUCE_TAG, row_reduce_backend::value_types) {
    using namespace row_reduce_cases;
    row_reduce_backend::require_device();
    const TestType nan = std::numeric_limits<TestType>::quiet_NaN();
    const std::size_t n = 200;
    // A NaN in the first element (every invocation's start), in an early and a
    // late invocation's share, and in the last element; row 4 has none.
    const std::size_t at[4] = {0, 1, 130, n - 1};
    auto H = filled<TestType, tag::row_major>(5, n, 1);
    for (std::size_t i = 0; i < 4; ++i) H(i, at[i]) = nan;
    const auto A = copy_to<dev>(H);
    vec_in<TestType, dev> r(5);
    row_max(A, r);
    const auto got = to_host(r);
    for (std::size_t i = 0; i < 4; ++i) {
        INFO("row " << i << ", NaN at column " << at[i]);
        CHECK(std::isnan(got[i]));
    }
    CHECK(got[4] == TestType(3));
}

TEMPLATE_LIST_TEST_CASE("row reductions on the device: rows of -inf, and rows without columns",
                        "[row_reduce][1123]" ROW_REDUCE_TAG, row_reduce_backend::value_types) {
    using namespace row_reduce_cases;
    row_reduce_backend::require_device();
    const TestType inf = std::numeric_limits<TestType>::infinity();
    mat_in<TestType, memory_space::host, tag::row_major> H(2, 70);
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 70; ++j) H(i, j) = -inf;
    const auto A = copy_to<dev>(H);
    vec_in<TestType, dev> r(2);
    row_max(A, r);
    auto got = to_host(r);
    CHECK(got[0] == -inf);
    CHECK(got[1] == -inf);

    mat_in<TestType, dev, tag::row_major> E(3, 0);
    vec_in<TestType, dev> e(3);
    row_sum(E, e);
    got = to_host(e);
    CHECK((got[0] == TestType(0) && got[1] == TestType(0) && got[2] == TestType(0)));
    CHECK_THROWS_AS(row_max(E, e), std::invalid_argument);
    vec_in<TestType, dev> wrong(3);   // A has 2 rows
    CHECK_THROWS_AS(row_sum(A, wrong), std::invalid_argument);
}
