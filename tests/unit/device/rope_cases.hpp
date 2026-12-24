#pragma once
// rope(X, ...) on the device (#1137), checked against the host's: one set of
// cases for every backend. The including test file defines, before it
// includes this header:
//   - MTL5_DISPATCH_TRACE 1, then includes <mtl/mtl.hpp> and its backend;
//   - namespace rope_backend { using rt = runtime::<backend>; void require_device();
//     constexpr auto path = detail::dispatch_trace::path::rope_<backend>; using value_types = ...; }
//   - ROPE_TAG, the Catch2 tag of its backend, such as "[vulkan]".
// require_device() skips a test where the backend has no device, or fails it
// where the backend's MTL5_REQUIRE_* variable is set.
//
// The device builds each angle as the host does, but its division, cos and
// sin may differ in the last bits, and an angle t is carried to t 2^-24 in
// float. A result is compared to the host's within a few ulps of the largest
// angle, times the pair's magnitude (below 3 here), plus the functions'
// error.
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <tuple>
#include <type_traits>

namespace rope_cases {

using namespace mtl;
using rope_backend::rt;
using dev  = memory_space::device<rt>;
using shrd = memory_space::shared<rt>;

template <typename V, typename Space, typename Orientation>
using mat_in = mat::dense2D<V, mat::parameters<Orientation, ::mtl::detail::c_index, mat::non_fixed::dimensions,
                                               tag::on_heap, std::size_t, Space>>;
template <typename V, typename Space>
using vec_in = vec::dense_vector<V, vec::parameters<tag::col_major, vec::non_fixed::dimension, tag::on_heap,
                                                    std::size_t, Space>>;

// Entries in [-2, 2].
template <typename V, typename Orientation>
mat_in<V, memory_space::host, Orientation> filled(std::size_t m, std::size_t n, int seed) {
    mat_in<V, memory_space::host, Orientation> A(m, n);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j)
            A(i, j) = V(0.125) * V(int((i * 7 + j * 13 + std::size_t(seed)) % 33) - 16);
    return A;
}

// Factors in [1, 2]: no angle exceeds its position.
template <typename V>
vec_in<V, memory_space::host> factors(std::size_t n) {
    vec_in<V, memory_space::host> v(n);
    for (std::size_t k = 0; k < n; ++k) v(k) = V(1) + V(0.25) * V(int(k % 5));
    return v;
}

// The bound of the header for a largest angle t_max.
template <typename V>
double bound(double t_max) {
    const double unit = std::is_same_v<V, float> ? std::ldexp(1.0, -24) : std::ldexp(1.0, -53);
    return 3.0 * (64 * unit + 8 * t_max * unit);
}

template <typename HY, typename HW>
void check_close(const HY& got, const HW& want, std::size_t m, std::size_t n, double tol) {
    bool        close = true;
    std::size_t bad_i = 0, bad_j = 0;
    for (std::size_t i = 0; i < m && close; ++i)
        for (std::size_t j = 0; j < n && close; ++j)
            if (!(std::fabs(double(got(i, j)) - double(want(i, j))) <= tol)) {
                close = false;
                bad_i = i;
                bad_j = j;
            }
    INFO("first difference at (" << bad_i << ", " << bad_j << "): " << got(bad_i, bad_j) << " against "
                                 << want(bad_i, bad_j) << ", tolerance " << tol);
    CHECK(close);
}

template <typename V, typename Space, typename Orientation>
void check_case(std::size_t m, std::size_t head_dim, std::size_t heads, std::size_t pos0, rope_mode mode,
                bool with_factors, const rope_scaling& sc) {
    namespace dt = ::mtl::detail::dispatch_trace;
    INFO("m " << m << ", head_dim " << head_dim << ", pos0 " << pos0 << ", neox " << (mode == rope_mode::neox)
              << ", factors " << with_factors << ", YaRN " << (sc.ext_factor != 0));
    const std::size_t n = head_dim * heads;
    const auto H  = filled<V, Orientation>(m, n, int(m + head_dim + pos0));
    const auto hf = factors<V>(head_dim / 2);
    const double ts = std::pow(10000.0, -2.0 / double(head_dim));
    auto want = H;
    auto X    = copy_to<Space>(H);
    dt::reset();
    if (with_factors) {
        const auto f = copy_to<Space>(hf);
        rope(want, head_dim, pos0, ts, hf, mode, sc);
        rope(X, head_dim, pos0, ts, f, mode, sc);
    } else {
        rope(want, head_dim, pos0, ts, mode, sc);
        rope(X, head_dim, pos0, ts, mode, sc);
    }
    CHECK(dt::count(rope_backend::path) == 1);
    check_close(to_host(X), want, m, n, bound<V>(double(pos0 + m)));
}

} // namespace rope_cases

TEMPLATE_LIST_TEST_CASE("rope on the device equals the host's (#1137)", "[rope][1137]" ROPE_TAG,
                        rope_backend::value_types) {
    using namespace rope_cases;
    using V = TestType;
    rope_backend::require_device();
    const rope_scaling yarn{0.25, 1.0, 1.0, 5.0, 23.0};
    for (const rope_mode mode : {rope_mode::normal, rope_mode::neox})
        for (const bool with_factors : {false, true})
            for (const bool scaled : {false, true}) {
                const rope_scaling sc = scaled ? yarn : rope_scaling{};
                // A decode step, a prefill past a workgroup, and positions
                // far along a context.
                check_case<V, dev, tag::row_major>(1, 64, 4, 17, mode, with_factors, sc);
                check_case<V, dev, tag::row_major>(37, 128, 3, 0, mode, with_factors, sc);
                check_case<V, dev, tag::col_major>(9, 64, 2, 8190, mode, with_factors, sc);
                check_case<V, shrd, tag::row_major>(5, 32, 3, 100000, mode, with_factors, sc);
            }
}

// Angles past 2^20, to 3e9 (#1137): Vulkan's shader reduces those by Payne
// and Hanek's method, and its seven-part reduction was off by up to half a
// radian there. Plain RoPE without factors builds every angle by the same
// products on every backend and the host, correctly rounded everywhere, so
// only sin and cos differ: a tolerance of a few float ulps of |x0| + |x1| <=
// 4, whatever the angle. Not with factors: Vulkan divides only to 2.5 ulps,
// and at 3e9 an ulp of the angle is 256 radians (the header's last-bit caveat).
TEMPLATE_LIST_TEST_CASE("rope on the device at large angles (#1137)", "[rope][1137]" ROPE_TAG,
                        rope_backend::value_types) {
    using namespace rope_cases;
    using V = TestType;
    rope_backend::require_device();
    namespace dt = ::mtl::detail::dispatch_trace;
    const std::size_t head_dim = 64, n = 2 * head_dim;
    const double ts = std::pow(10000.0, -2.0 / double(head_dim));   // pair 0 at the position, pair 31 1e4 below
    for (const std::size_t pos0 : {std::size_t{1048570}, std::size_t{16777214}, std::size_t{3000000000u}})
        for (const rope_mode mode : {rope_mode::normal, rope_mode::neox}) {
            INFO("pos0 " << pos0 << ", neox " << (mode == rope_mode::neox));
            const auto H = filled<V, tag::row_major>(3, n, int(pos0 % 31));
            auto want = H;
            auto X    = copy_to<dev>(H);
            dt::reset();
            rope(want, head_dim, pos0, ts, mode);
            rope(X, head_dim, pos0, ts, mode);
            CHECK(dt::count(rope_backend::path) == 1);
            check_close(to_host(X), want, 3, n, 1.6e-6);
        }
}

TEMPLATE_LIST_TEST_CASE("rope on the device: the argument checks, and empty matrices (#1137)", "[rope][1137]" ROPE_TAG,
                        rope_backend::value_types) {
    using namespace rope_cases;
    using V = TestType;
    rope_backend::require_device();
    namespace dt = ::mtl::detail::dispatch_trace;
    auto X = copy_to<dev>(filled<V, tag::row_major>(2, 12, 1));
    const auto f2 = copy_to<dev>(factors<V>(2));
    CHECK_THROWS_AS(rope(X, 0, 0, 0.5), std::invalid_argument);
    CHECK_THROWS_AS(rope(X, 5, 0, 0.5), std::invalid_argument);
    CHECK_THROWS_AS(rope(X, 8, 0, 0.5), std::invalid_argument);
    CHECK_THROWS_AS(rope(X, 6, 0, 0.5, f2), std::invalid_argument);
    mat_in<V, dev, tag::row_major> E(0, 12), Z(3, 0);
    dt::reset();
    rope(E, 6, 0, 0.5);
    rope(Z, 6, 0, 0.5);
    CHECK(dt::count(rope_backend::path) == 0);   // nothing to rotate, no dispatch
}
