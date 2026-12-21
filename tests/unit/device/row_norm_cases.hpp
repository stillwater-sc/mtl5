#pragma once
// The device layer norm and RMS norm (#1121), checked against the host's:
// one set of cases for every backend. The including test file defines, before
// it includes this header:
//   - MTL5_DISPATCH_TRACE 1, then includes <mtl/mtl.hpp> and its backend;
//   - namespace row_norm_backend { using rt = runtime::<backend>; void require_device();
//     constexpr auto path = detail::dispatch_trace::path::row_norm_<backend>; using value_types = ...; }
//   - ROW_NORM_TAG, the Catch2 tag of its backend, such as "[vulkan]".
// require_device() skips a test where the backend has no device, or fails it
// where the backend's MTL5_REQUIRE_* variable is set.
//
// The GPUs sum in another order than the host, so the results are compared
// to a tolerance relative to |gamma| + |beta|, the size of an output.
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <type_traits>

namespace row_norm_cases {

using namespace mtl;
using row_norm_backend::rt;
using dev  = memory_space::device<rt>;
using shrd = memory_space::shared<rt>;

template <typename V, typename Space, typename Orientation>
using mat_in = mat::dense2D<V, mat::parameters<Orientation, ::mtl::detail::c_index, mat::non_fixed::dimensions,
                                               tag::on_heap, std::size_t, Space>>;
template <typename V, typename Space>
using vec_in = vec::dense_vector<V, vec::parameters<tag::col_major, vec::non_fixed::dimension, tag::on_heap,
                                                    std::size_t, Space>>;

template <typename V>
constexpr V tolerance = std::is_same_v<V, float> ? V(2e-5) : V(1e-12);

// Entries in [-6, 6] in steps of 0.5, offset by the row, so rows differ in
// their means and their spreads.
template <typename V, typename Orientation>
mat_in<V, memory_space::host, Orientation> filled(std::size_t m, std::size_t n, int seed) {
    mat_in<V, memory_space::host, Orientation> A(m, n);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j)
            A(i, j) = V(0.5) * V(int((i * 3 + j * 5 + std::size_t(seed)) % 25) - 12) + V(int(i % 7));
    return A;
}

template <typename V>
vec_in<V, memory_space::host> ramp(std::size_t n, V a, V b) {
    vec_in<V, memory_space::host> v(n);
    for (std::size_t j = 0; j < n; ++j) v(j) = a + b * V(int(j % 13));
    return v;
}

template <typename V, typename HY, typename HW, typename G, typename B>
void check_close(const HY& got, const HW& want, std::size_t m, std::size_t n, const G& g, const B* b) {
    bool        close = true;
    std::size_t bad_i = 0, bad_j = 0;
    for (std::size_t i = 0; i < m && close; ++i)
        for (std::size_t j = 0; j < n && close; ++j) {
            const V scale = std::abs(V(g(j))) + (b != nullptr ? std::abs(V((*b)(j))) : V(0));
            if (!(std::abs(V(got(i, j)) - V(want(i, j))) <= tolerance<V> * (scale + V(1)))) {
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
    const auto H  = filled<V, OX>(m, n, int(m + n));
    const auto hg = ramp<V>(n, V(0.5), V(0.125));
    const auto hb = ramp<V>(n, V(-1), V(0.25));
    const auto X  = copy_to<Space>(H);
    const auto g  = copy_to<Space>(hg);
    const auto b  = copy_to<Space>(hb);
    const V    eps = V(1) / V(100000);
    namespace dt = ::mtl::detail::dispatch_trace;
    mat_in<V, Space, OY>              Y(m, n);
    mat_in<V, memory_space::host, OY> want(m, n);
    dt::reset();
    row_layer_norm(X, g, b, Y, eps);
    row_layer_norm(H, hg, hb, want, eps);
    CHECK(dt::count(row_norm_backend::path) == 1);
    check_close<V>(to_host(Y), want, m, n, hg, &hb);
    dt::reset();
    row_rms_norm(X, g, Y, eps);
    row_rms_norm(H, hg, want, eps);
    CHECK(dt::count(row_norm_backend::path) == 1);
    check_close<V>(to_host(Y), want, m, n, hg, static_cast<const decltype(hb)*>(nullptr));
}

} // namespace row_norm_cases

TEMPLATE_LIST_TEST_CASE("row norms on the device equal the host's, at sizes off the workgroup size",
                        "[row_norm][1121]" ROW_NORM_TAG, row_norm_backend::value_types) {
    using namespace row_norm_cases;
    row_norm_backend::require_device();
    for (const auto [m, n] : {std::pair<std::size_t, std::size_t>{1, 1}, {3, 5}, {2, 63}, {5, 64}, {7, 65},
                              {65, 129}, {130, 1000}, {1, 3000}}) {
        check_sizes<TestType, dev, tag::row_major, tag::row_major>(m, n);
        check_sizes<TestType, dev, tag::col_major, tag::col_major>(m, n);
    }
    check_sizes<TestType, dev, tag::row_major, tag::col_major>(7, 65);
    check_sizes<TestType, dev, tag::col_major, tag::row_major>(65, 7);
    check_sizes<TestType, shrd, tag::row_major, tag::row_major>(65, 129);
}

TEMPLATE_LIST_TEST_CASE("row norms on the device: many rows, few columns", "[row_norm][1121]" ROW_NORM_TAG,
                        row_norm_backend::value_types) {
    using namespace row_norm_cases;
    row_norm_backend::require_device();
    // More rows than one dimension of a Vulkan grid holds on some devices.
    check_sizes<TestType, dev, tag::row_major, tag::row_major>(70000, 3);
}

TEMPLATE_LIST_TEST_CASE("row norms on the device, in place", "[row_norm][1121]" ROW_NORM_TAG,
                        row_norm_backend::value_types) {
    using namespace row_norm_cases;
    row_norm_backend::require_device();
    const auto H  = filled<TestType, tag::row_major>(33, 200, 3);
    const auto hg = ramp<TestType>(200, TestType(0.5), TestType(0.125));
    const auto hb = ramp<TestType>(200, TestType(-1), TestType(0.25));
    const auto g = copy_to<dev>(hg);
    const auto b = copy_to<dev>(hb);
    mat_in<TestType, memory_space::host, tag::row_major> want(33, 200), want_rms(33, 200);
    row_layer_norm(H, hg, hb, want, TestType(1e-5));
    row_rms_norm(H, hg, want_rms, TestType(1e-5));
    auto X = copy_to<dev>(H);
    row_layer_norm(X, g, b, X, TestType(1e-5));
    check_close<TestType>(to_host(X), want, 33, 200, hg, &hb);
    auto Z = copy_to<dev>(H);
    row_rms_norm(Z, g, Z, TestType(1e-5));
    check_close<TestType>(to_host(Z), want_rms, 33, 200, hg, static_cast<const decltype(hb)*>(nullptr));
}

TEMPLATE_LIST_TEST_CASE("row norms on the device: a long row of squares far smaller than its first",
                        "[row_norm][1121]" ROW_NORM_TAG, row_norm_backend::value_types) {
    using namespace row_norm_cases;
    row_norm_backend::require_device();
    // 2^24 columns: +1 in columns 0-31 and -1 in 32-63, then +-2^-13 with
    // the same signs, column by column mod 64. Every thread's share has one
    // sign, so the mean is exactly 0, for the layer norm as for the RMS norm.
    // Each thread's sum of squares starts at 1, and each 2^-26 after it
    // rounds away against a float 1 one at a time: the sum of squares would be
    // 64, not 64 + (2^24 - 64) 2^-26, and the first output off by 0.2%.
    // Float only: a double sum keeps them.
    if constexpr (std::is_same_v<TestType, float>) {
        const std::size_t n = std::size_t(1) << 24;
        mat_in<float, memory_space::host, tag::row_major> H(1, n);
        vec_in<float, memory_space::host> hg(n), hb(n);
        for (std::size_t j = 0; j < n; ++j) {
            const float sign = j % 64 < 32 ? 1.0f : -1.0f;
            H(0, j) = sign * (j < 64 ? 1.0f : 1.0f / 8192.0f);
            hg(j)   = 1.0f;
            hb(j)   = 0.0f;
        }
        const auto X = copy_to<dev>(H);
        const auto g = copy_to<dev>(hg);
        const auto b = copy_to<dev>(hb);
        mat_in<float, dev, tag::row_major> Y(1, n);
        const double q    = 64.0 + double(n - 64) / 67108864.0;
        const double want = 1.0 / std::sqrt(q / double(n));
        row_layer_norm(X, g, b, Y, 0.0f);
        auto y = to_host(Y);
        INFO("layer norm: got " << y(0, 0) << ", want " << want);
        CHECK(std::abs(double(y(0, 0)) - want) <= 1e-4 * want);
        row_rms_norm(X, g, Y, 0.0f);
        y = to_host(Y);
        INFO("RMS norm: got " << y(0, 0) << ", want " << want);
        CHECK(std::abs(double(y(0, 0)) - want) <= 1e-4 * want);
    }
}

TEMPLATE_LIST_TEST_CASE("row norms on the device: rows whose sums overflow, though their norms do not",
                        "[row_norm][1121]" ROW_NORM_TAG, row_norm_backend::value_types) {
    using namespace row_norm_cases;
    row_norm_backend::require_device();
    using T = TestType;
    // 200 columns, so the row spans many threads. Row 0: a constant
    // 2^(E - 1) (2^127 in float), whose sum overflows: its layer norm is beta.
    // A power of two, so that its scaled sum, 200 twos, is exact in any
    // order: a constant row's norm is the sign of its mean's rounding error
    // once that error outgrows sqrt(eps), here as unscaled. Row 1: +-2^(E/2 - 1) in
    // turn (2^63 in float), whose squares sum past max: its norms are +-1.
    // Row 2: an ordinary row, which is not rescanned. Row 3: an infinity,
    // which keeps the unscaled sums.
    const std::size_t n = 200;
    const T big = std::ldexp(T(1), std::numeric_limits<T>::max_exponent - 1);
    const T mid = std::ldexp(T(1), std::numeric_limits<T>::max_exponent / 2 - 1);
    mat_in<T, memory_space::host, tag::row_major> H(4, n);
    vec_in<T, memory_space::host> hg(n), hb(n);
    for (std::size_t j = 0; j < n; ++j) {
        H(0, j) = big;
        H(1, j) = j % 2 == 0 ? -mid : mid;
        H(2, j) = T(int(j % 7)) - T(3);
        H(3, j) = j == 150 ? std::numeric_limits<T>::infinity() : T(1);
        hg(j)   = T(1);
        hb(j)   = T(0);
    }
    const auto X = copy_to<dev>(H);
    const auto g = copy_to<dev>(hg);
    const auto b = copy_to<dev>(hb);
    mat_in<T, dev, tag::row_major> Y(4, n);
    mat_in<T, memory_space::host, tag::row_major> want(4, n);
    for (const bool layer : {true, false}) {
        INFO("layer " << layer);
        if (layer) {
            row_layer_norm(X, g, b, Y, T(1));
            row_layer_norm(H, hg, hb, want, T(1));
        } else {
            row_rms_norm(X, g, Y, T(1));
            row_rms_norm(H, hg, want, T(1));
        }
        const auto y = to_host(Y);
        bool ok = true;
        for (std::size_t j = 0; j < n; ++j) {
            if (layer) ok = ok && y(0, j) == T(0);
            ok = ok && std::abs(y(1, j) - (j % 2 == 0 ? T(-1) : T(1))) <= tolerance<T>;
            ok = ok && std::abs(y(2, j) - want(2, j)) <= tolerance<T> * T(4);
        }
        INFO("row 0: " << y(0, 0) << ", row 1: " << y(1, 0) << " " << y(1, 1) << ", row 2: " << y(2, 0)
                       << " against " << want(2, 0));
        CHECK(ok);
        if (!layer) CHECK(std::abs(y(0, 0) - T(1)) <= tolerance<T>);
        // Row 3 as unscaled, as on the host: the infinity's own entry is NaN;
        // the others are NaN under the layer norm (an infinite mean), and 0
        // under the RMS norm (an infinite denominator).
        CHECK(std::isnan(y(3, 150)));
        if (layer) CHECK(std::isnan(y(3, 0)));
        else CHECK(y(3, 0) == T(0));
        CHECK((std::isnan(want(3, 0)) == std::isnan(y(3, 0))));
    }
}

TEMPLATE_LIST_TEST_CASE("row norms on the device: squares that underflow, and a constant row with a large mean",
                        "[row_norm][1121]" ROW_NORM_TAG, row_norm_backend::value_types) {
    using namespace row_norm_cases;
    row_norm_backend::require_device();
    using T = TestType;
    // 200 columns, eps 0. Row 0: +-2^(m/2 - 8) in turn (2^-70 in float), whose
    // squares underflow: its norms are +-1. Row 1: a constant 25165828, whose
    // float mean rounds off it: its layer norm is beta, 0.
    const std::size_t n = 200;
    const T tiny = std::ldexp(T(1), std::numeric_limits<T>::min_exponent / 2 - 8);
    mat_in<T, memory_space::host, tag::row_major> H(2, n);
    vec_in<T, memory_space::host> hg(n), hb(n);
    for (std::size_t j = 0; j < n; ++j) {
        H(0, j) = j % 2 == 0 ? -tiny : tiny;
        H(1, j) = T(25165828);
        hg(j)   = T(1);
        hb(j)   = T(0);
    }
    const auto X = copy_to<dev>(H);
    const auto g = copy_to<dev>(hg);
    const auto b = copy_to<dev>(hb);
    mat_in<T, dev, tag::row_major> Y(2, n);
    for (const bool layer : {true, false}) {
        INFO("layer " << layer);
        if (layer) row_layer_norm(X, g, b, Y, T(0));
        else row_rms_norm(X, g, Y, T(0));
        const auto y = to_host(Y);
        INFO("row 0: " << y(0, 0) << " " << y(0, 1) << ", row 1: " << y(1, 0));
        bool ok = true;
        for (std::size_t j = 0; j < n; ++j) {
            ok = ok && std::abs(y(0, j) - (j % 2 == 0 ? T(-1) : T(1))) <= tolerance<T>;
            if (layer) ok = ok && y(1, j) == T(0);
        }
        CHECK(ok);
    }
}

TEMPLATE_LIST_TEST_CASE("row norms on the device: a mean far below the rounding of the shifted sum",
                        "[row_norm][1121]" ROW_NORM_TAG, row_norm_backend::value_types) {
    using namespace row_norm_cases;
    row_norm_backend::require_device();
    // One 1 among 2^25 - 1 float zeros (see test_row_norm.cpp): the zeros
    // normalize to about -1.7263e-4, which a rounded shifted mean makes 0.
    // Float only: the double sum is exact.
    if constexpr (std::is_same_v<TestType, float>) {
        const std::size_t n = std::size_t(1) << 25;
        mat_in<float, memory_space::host, tag::row_major> H(1, n);
        vec_in<float, memory_space::host> hg(n), hb(n);
        for (std::size_t j = 0; j < n; ++j) {
            H(0, j) = j == 0 ? 1.0f : 0.0f;
            hg(j)   = 1.0f;
            hb(j)   = 0.0f;
        }
        auto X = copy_to<dev>(H);
        const auto g = copy_to<dev>(hg);
        const auto b = copy_to<dev>(hb);
        row_layer_norm(X, g, b, X, 1e-12f);
        const auto x = to_host(X);
        const double mu = 1.0 / double(n), want = -mu / std::sqrt(mu * (1.0 - mu) + 1e-12);
        INFO("got " << x(0, 1) << ", want " << want);
        CHECK(std::abs(double(x(0, 1)) - want) <= 1e-3 * std::abs(want));
    }
}

TEMPLATE_LIST_TEST_CASE("row norms on the device: empty matrices and wrong sizes", "[row_norm][1121]" ROW_NORM_TAG,
                        row_norm_backend::value_types) {
    using namespace row_norm_cases;
    row_norm_backend::require_device();
    vec_in<TestType, dev> g0(0), g4(4), g5(5);
    mat_in<TestType, dev, tag::row_major> E(3, 0), F(3, 0), G(0, 4), H(0, 4);
    row_layer_norm(E, g0, g0, F, TestType(1e-5));
    row_rms_norm(G, g4, H, TestType(1e-5));
    mat_in<TestType, dev, tag::row_major> X(3, 4), Y(3, 4), wrong(2, 4);
    CHECK_THROWS_AS(row_rms_norm(X, g4, wrong, TestType(1e-5)), std::invalid_argument);
    CHECK_THROWS_AS(row_rms_norm(X, g5, Y, TestType(1e-5)), std::invalid_argument);
    CHECK_THROWS_AS(row_layer_norm(X, g4, g5, Y, TestType(1e-5)), std::invalid_argument);
}
