#pragma once
// The device row softmax (#1120), checked against the host's: one set of
// cases for every backend. The including test file defines, before it
// includes this header:
//   - MTL5_DISPATCH_TRACE 1, then includes <mtl/mtl.hpp> and its backend;
//   - namespace row_softmax_backend { using rt = runtime::<backend>; void require_device();
//     constexpr auto path = detail::dispatch_trace::path::row_softmax_<backend>; using value_types = ...; }
//   - ROW_SOFTMAX_TAG, the Catch2 tag of its backend, such as "[vulkan]".
// require_device() skips a test where the backend has no device, or fails it
// where the backend's MTL5_REQUIRE_* variable is set.
//
// The GPUs' exponentials differ from the host's in their last bits, so the
// results are compared to a relative tolerance; masked entries, which are
// written as zero, are compared exactly.
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <type_traits>

namespace row_softmax_cases {

using namespace mtl;
using row_softmax_backend::rt;
using dev  = memory_space::device<rt>;
using shrd = memory_space::shared<rt>;

template <typename V, typename Space, typename Orientation>
using mat_in = mat::dense2D<V, mat::parameters<Orientation, ::mtl::detail::c_index, mat::non_fixed::dimensions,
                                               tag::on_heap, std::size_t, Space>>;

template <typename V>
constexpr V tolerance = std::is_same_v<V, float> ? V(2e-5) : V(1e-12);

// Entries in [-6, 6] in steps of 0.5, so a row's exponentials span e^12.
template <typename V, typename Orientation>
mat_in<V, memory_space::host, Orientation> filled(std::size_t m, std::size_t n, int seed) {
    mat_in<V, memory_space::host, Orientation> A(m, n);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) A(i, j) = V(0.5) * V(int((i * 3 + j * 5 + std::size_t(seed)) % 25) - 12);
    return A;
}

template <typename V, typename HY, typename HW>
void check_close(const HY& got, const HW& want, std::size_t m, std::size_t n) {
    bool       close = true;
    std::size_t bad_i = 0, bad_j = 0;
    for (std::size_t i = 0; i < m && close; ++i)
        for (std::size_t j = 0; j < n && close; ++j) {
            const V g = got(i, j), w = want(i, j);
            const bool ok = w == V(0) ? g == V(0) : std::abs(g - w) <= tolerance<V> * w;
            if (!ok) {
                close = false;
                bad_i = i;
                bad_j = j;
            }
        }
    INFO("first difference at (" << bad_i << ", " << bad_j << "): " << got(bad_i, bad_j) << " against "
                                 << want(bad_i, bad_j));
    CHECK(close);
}

template <typename V, typename Space, typename OX, typename OY>
void check_sizes(std::size_t m, std::size_t n) {
    INFO("m = " << m << ", n = " << n);
    const auto H = filled<V, OX>(m, n, int(m + n));
    const auto X = copy_to<Space>(H);
    namespace dt = ::mtl::detail::dispatch_trace;
    for (const std::size_t offset : {std::size_t(0), std::size_t(5), n, std::numeric_limits<std::size_t>::max()}) {
        for (const bool masked : {false, true}) {
            if (!masked && offset != 0) continue;
            INFO("masked " << masked << ", offset " << offset);
            mat_in<V, Space, OY> Y(m, n);
            mat_in<V, memory_space::host, OY> want(m, n);
            dt::reset();
            if (masked) {
                row_softmax(X, Y, causal{offset});
                row_softmax(H, want, causal{offset});
            } else {
                row_softmax(X, Y);
                row_softmax(H, want);
            }
            CHECK(dt::count(row_softmax_backend::path) == 1);
            check_close<V>(to_host(Y), want, m, n);
        }
    }
}

} // namespace row_softmax_cases

TEMPLATE_LIST_TEST_CASE("row softmax on the device equals the host's, at sizes off the workgroup size",
                        "[row_softmax][1120]" ROW_SOFTMAX_TAG, row_softmax_backend::value_types) {
    using namespace row_softmax_cases;
    row_softmax_backend::require_device();
    for (const auto [m, n] : {std::pair<std::size_t, std::size_t>{1, 1}, {3, 5}, {2, 63}, {5, 64}, {7, 65},
                              {65, 129}, {130, 1000}, {1, 3000}}) {
        check_sizes<TestType, dev, tag::row_major, tag::row_major>(m, n);
        check_sizes<TestType, dev, tag::col_major, tag::col_major>(m, n);
    }
    // Operands of different orientations, and shared memory, which the Matrix
    // overload takes and hands to the device.
    check_sizes<TestType, dev, tag::row_major, tag::col_major>(7, 65);
    check_sizes<TestType, dev, tag::col_major, tag::row_major>(65, 7);
    check_sizes<TestType, shrd, tag::row_major, tag::row_major>(65, 129);
}

TEMPLATE_LIST_TEST_CASE("row softmax on the device: many rows, few columns",
                        "[row_softmax][1120]" ROW_SOFTMAX_TAG, row_softmax_backend::value_types) {
    using namespace row_softmax_cases;
    row_softmax_backend::require_device();
    // More rows than one dimension of a Vulkan grid holds on some devices.
    check_sizes<TestType, dev, tag::row_major, tag::row_major>(70000, 3);
}

TEMPLATE_LIST_TEST_CASE("row softmax on the device, in place", "[row_softmax][1120]" ROW_SOFTMAX_TAG,
                        row_softmax_backend::value_types) {
    using namespace row_softmax_cases;
    row_softmax_backend::require_device();
    const auto H = filled<TestType, tag::row_major>(33, 200, 3);
    mat_in<TestType, memory_space::host, tag::row_major> want(33, 200), want_masked(33, 200);
    row_softmax(H, want);
    row_softmax(H, want_masked, causal{4});
    auto X = copy_to<dev>(H);
    row_softmax(X, X);
    check_close<TestType>(to_host(X), want, 33, 200);
    auto Z = copy_to<dev>(H);
    row_softmax(Z, Z, causal{4});
    check_close<TestType>(to_host(Z), want_masked, 33, 200);
}

TEMPLATE_LIST_TEST_CASE("row softmax on the device: special values", "[row_softmax][1120]" ROW_SOFTMAX_TAG,
                        row_softmax_backend::value_types) {
    using namespace row_softmax_cases;
    row_softmax_backend::require_device();
    const TestType nan = std::numeric_limits<TestType>::quiet_NaN();
    const TestType inf = std::numeric_limits<TestType>::infinity();
    const std::size_t n = 200;
    // Rows 0-3: a NaN at the first column (every invocation's start), in an
    // early and a late invocation's share, and at the last column. Row 4: a
    // -inf, whose probability is 0. Row 5: all -inf. Row 6: a NaN past the
    // causal mask's columns, which leaves the row finite.
    auto H = filled<TestType, tag::row_major>(7, n, 1);
    const std::size_t at[4] = {0, 1, 130, n - 1};
    for (std::size_t i = 0; i < 4; ++i) H(i, at[i]) = nan;
    H(4, 70) = -inf;
    for (std::size_t j = 0; j < n; ++j) H(5, j) = -inf;
    H(6, 100) = nan;
    const auto X = copy_to<dev>(H);
    mat_in<TestType, dev, tag::row_major> Y(7, n);
    row_softmax(X, Y);
    auto got = to_host(Y);
    for (std::size_t i = 0; i < 4; ++i) {
        INFO("row " << i << ", NaN at column " << at[i]);
        CHECK(std::isnan(got(i, 5)));
    }
    CHECK(got(4, 70) == TestType(0));
    CHECK(std::isnan(got(5, 0)));
    row_softmax(X, Y, causal{90});   // row 6 keeps columns 0-96
    got = to_host(Y);
    CHECK(!std::isnan(got(6, 0)));
    CHECK(got(6, 100) == TestType(0));
}

TEMPLATE_LIST_TEST_CASE("row softmax on the device: a long row of terms far smaller than its first",
                        "[row_softmax][1120]" ROW_SOFTMAX_TAG, row_softmax_backend::value_types) {
    using namespace row_softmax_cases;
    row_softmax_backend::require_device();
    // 2^24 columns: 64 zeros, then -17s. Every thread's first term is 1, and
    // the rest are e^-17, about 4e-8, which a float sum of 1 rounds away one
    // at a time: the denominator would be 64, not 64 + (2^24 - 64) e^-17.
    const std::size_t n = std::size_t(1) << 24;
    mat_in<TestType, memory_space::host, tag::row_major> H(1, n);
    for (std::size_t j = 0; j < n; ++j) H(0, j) = j < 64 ? TestType(0) : TestType(-17);
    auto X = copy_to<dev>(H);
    row_softmax(X, X);
    const auto got = to_host(X);
    const double sum  = 64.0 + double(n - 64) * std::exp(-17.0);
    const double want = 1.0 / sum;
    INFO("got " << got(0, 0) << ", want " << want);
    CHECK(std::abs(double(got(0, 0)) - want) <= 1e-4 * want);
}

TEMPLATE_LIST_TEST_CASE("row softmax on the device: empty matrices and wrong shapes",
                        "[row_softmax][1120]" ROW_SOFTMAX_TAG, row_softmax_backend::value_types) {
    using namespace row_softmax_cases;
    row_softmax_backend::require_device();
    mat_in<TestType, dev, tag::row_major> E(3, 0), F(3, 0), G(0, 4), H(0, 4);
    row_softmax(E, F);
    row_softmax(G, H);
    mat_in<TestType, dev, tag::row_major> X(3, 4), wrong(2, 4);
    CHECK_THROWS_AS(row_softmax(X, wrong), std::invalid_argument);
}
