#pragma once
// The device epilogue (#1122), checked against the host's: one set of cases
// for every backend. The including test file defines, before it includes
// this header:
//   - MTL5_DISPATCH_TRACE 1, then includes <mtl/mtl.hpp> and its backend;
//   - namespace epilogue_backend { using rt = runtime::<backend>; void require_device();
//     constexpr auto path = detail::dispatch_trace::path::epilogue_<backend>; using value_types = ...; }
//   - EPILOGUE_TAG, the Catch2 tag of its backend, such as "[vulkan]".
// require_device() skips a test where the backend has no device, or fails it
// where the backend's MTL5_REQUIRE_* variable is set.
//
// The GPUs' exponentials and erfc differ from the host's in their last bits,
// so results are compared to a tolerance relative to max(1, |result|).
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>

namespace epilogue_cases {

using namespace mtl;
using epilogue_backend::rt;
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

// Entries in [-6, 6] in steps of 0.5.
template <typename V, typename Orientation>
mat_in<V, memory_space::host, Orientation> filled(std::size_t m, std::size_t n, int seed) {
    mat_in<V, memory_space::host, Orientation> A(m, n);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) A(i, j) = V(0.5) * V(int((i * 3 + j * 5 + std::size_t(seed)) % 25) - 12);
    return A;
}

template <typename V>
vec_in<V, memory_space::host> ramp(std::size_t n) {
    vec_in<V, memory_space::host> v(n);
    for (std::size_t j = 0; j < n; ++j) v(j) = V(0.25) * V(int(j % 9) - 4);
    return v;
}

template <typename V, typename HY, typename HW>
void check_close(const HY& got, const HW& want, std::size_t m, std::size_t n) {
    bool        close = true;
    std::size_t bad_i = 0, bad_j = 0;
    for (std::size_t i = 0; i < m && close; ++i)
        for (std::size_t j = 0; j < n && close; ++j) {
            const V g = got(i, j), w = want(i, j);
            if (!(std::abs(g - w) <= tolerance<V> * std::max(V(1), std::abs(w)))) {
                close = false;
                bad_i = i;
                bad_j = j;
            }
        }
    INFO("first difference at (" << bad_i << ", " << bad_j << "): " << got(bad_i, bad_j) << " against "
                                 << want(bad_i, bad_j));
    CHECK(close);
}

template <typename V, typename Space, typename OC, typename OR>
void check_sizes(std::size_t m, std::size_t n) {
    INFO("m = " << m << ", n = " << n);
    const auto H  = filled<V, OC>(m, n, int(m + n));
    const auto HR = filled<V, OR>(m, n, int(m + 2 * n));
    const auto hb = ramp<V>(n);
    const auto R  = copy_to<Space>(HR);
    const auto b  = copy_to<Space>(hb);
    namespace dt = ::mtl::detail::dispatch_trace;
    for (const activation act : {activation::identity, activation::gelu, activation::gelu_tanh, activation::silu}) {
        INFO("activation " << int(act));
        auto C    = copy_to<Space>(H);
        auto want = H;
        dt::reset();
        epilogue(C, b, act, R);
        epilogue(want, hb, act, HR);
        CHECK(dt::count(epilogue_backend::path) == 1);
        check_close<V>(to_host(C), want, m, n);
    }
}

// A read-only view in device memory is refused: the kernel would write
// through its handle, which carries no constness.
template <typename M>
concept silu_compiles = requires(M& C) { silu(C); };
using ro_view = mat::dense2D<float, mat::parameters<tag::row_major, ::mtl::detail::c_index, mat::non_fixed::dimensions,
                                                    tag::read_only, std::size_t, dev>>;
static_assert(silu_compiles<mat_in<float, dev, tag::row_major>>);
static_assert(!silu_compiles<ro_view>);
static_assert(!silu_compiles<decltype(mat::const_view(std::declval<const mat_in<float, dev, tag::row_major>&>()))>);

} // namespace epilogue_cases

TEMPLATE_LIST_TEST_CASE("epilogue on the device equals the host's, at sizes off the workgroup size",
                        "[epilogue][1122]" EPILOGUE_TAG, epilogue_backend::value_types) {
    using namespace epilogue_cases;
    epilogue_backend::require_device();
    for (const auto [m, n] : {std::pair<std::size_t, std::size_t>{1, 1}, {3, 5}, {2, 63}, {5, 64}, {7, 65},
                              {65, 129}, {130, 1000}, {1, 3000}}) {
        check_sizes<TestType, dev, tag::row_major, tag::row_major>(m, n);
        check_sizes<TestType, dev, tag::col_major, tag::col_major>(m, n);
    }
    check_sizes<TestType, dev, tag::row_major, tag::col_major>(7, 65);
    check_sizes<TestType, dev, tag::col_major, tag::row_major>(65, 7);
    check_sizes<TestType, shrd, tag::row_major, tag::row_major>(65, 129);
    // More elements than one grid of workgroups covers in one step.
    check_sizes<TestType, dev, tag::row_major, tag::row_major>(4000, 4500);
}

TEMPLATE_LIST_TEST_CASE("epilogue on the device: each part on its own", "[epilogue][1122]" EPILOGUE_TAG,
                        epilogue_backend::value_types) {
    using namespace epilogue_cases;
    epilogue_backend::require_device();
    namespace dt = ::mtl::detail::dispatch_trace;
    const std::size_t m = 9, n = 70;
    const auto H  = filled<TestType, tag::row_major>(m, n, 4);
    const auto HR = filled<TestType, tag::row_major>(m, n, 9);
    const auto hb = ramp<TestType>(n);
    const auto R  = copy_to<dev>(HR);
    const auto b  = copy_to<dev>(hb);
    auto run = [&](auto&& op) {
        auto C    = copy_to<dev>(H);
        auto want = H;
        dt::reset();
        op(C, b, R);
        op(want, hb, HR);
        CHECK(dt::count(epilogue_backend::path) == 1);
        check_close<TestType>(to_host(C), want, m, n);
    };
    run([](auto& C, const auto& b, const auto&) { bias_add(C, b); });
    run([](auto& C, const auto&, const auto& R) { residual_add(C, R); });
    run([](auto& C, const auto&, const auto&) { gelu(C); });
    run([](auto& C, const auto&, const auto&) { gelu(C, gelu_approximation::tanh); });
    run([](auto& C, const auto&, const auto&) { silu(C); });
    run([](auto& C, const auto& b, const auto&) { epilogue(C, b, activation::gelu); });
}

TEMPLATE_LIST_TEST_CASE("epilogue on the device: special values", "[epilogue][1122]" EPILOGUE_TAG,
                        epilogue_backend::value_types) {
    using namespace epilogue_cases;
    epilogue_backend::require_device();
    using T = TestType;
    const T inf = std::numeric_limits<T>::infinity(), nan = std::numeric_limits<T>::quiet_NaN();
    mat_in<T, memory_space::host, tag::row_major> H(1, 5);
    H(0, 0) = -inf;
    H(0, 1) = inf;
    H(0, 2) = nan;
    H(0, 3) = T(0);
    H(0, 4) = T(-10);
    for (const activation act : {activation::gelu, activation::gelu_tanh, activation::silu}) {
        INFO("activation " << int(act));
        auto C = copy_to<dev>(H);
        auto want = H;
        if (act == activation::gelu) { gelu(C); gelu(want); }
        if (act == activation::gelu_tanh) { gelu(C, gelu_approximation::tanh); gelu(want, gelu_approximation::tanh); }
        if (act == activation::silu) { silu(C); silu(want); }
        const auto y = to_host(C);
        CHECK(y(0, 0) == T(0));
        CHECK(y(0, 1) == inf);
        CHECK(std::isnan(y(0, 2)));
        CHECK(y(0, 3) == T(0));
        // Far below zero: tiny, negative and accurate, not cancelled to 0.
        INFO("at -10: " << y(0, 4) << " against " << want(0, 4));
        CHECK(y(0, 4) < T(0));
        CHECK(std::abs(y(0, 4) - want(0, 4)) <= T(1e-4) * std::abs(want(0, 4)));
    }
}

TEMPLATE_LIST_TEST_CASE("epilogue on the device: a residual or a bias over the result's storage",
                        "[epilogue][1122]" EPILOGUE_TAG, epilogue_backend::value_types) {
    using namespace epilogue_cases;
    epilogue_backend::require_device();
    const auto H = filled<TestType, tag::row_major>(33, 70, 2);
    auto C = copy_to<dev>(H);
    residual_add(C, C);
    auto want = H;
    residual_add(want, want);
    check_close<TestType>(to_host(C), want, 33, 70);
}

TEMPLATE_LIST_TEST_CASE("epilogue on the device: empty matrices and wrong sizes", "[epilogue][1122]" EPILOGUE_TAG,
                        epilogue_backend::value_types) {
    using namespace epilogue_cases;
    epilogue_backend::require_device();
    mat_in<TestType, dev, tag::row_major> E(0, 4), F(3, 0);
    vec_in<TestType, dev> b4(4), b0(0), b5(5);
    epilogue(E, b4, activation::gelu, E);
    epilogue(F, b0, activation::silu);
    gelu(E);
    mat_in<TestType, dev, tag::row_major> C(3, 4), wrong(2, 4);
    CHECK_THROWS_AS(bias_add(C, b5), std::invalid_argument);
    CHECK_THROWS_AS(residual_add(C, wrong), std::invalid_argument);
}

TEMPLATE_LIST_TEST_CASE("epilogue on the device: the residual multiplied, residual_mul and glu (#1137)",
                        "[epilogue][1137]" EPILOGUE_TAG, epilogue_backend::value_types) {
    using namespace epilogue_cases;
    epilogue_backend::require_device();
    namespace dt = ::mtl::detail::dispatch_trace;
    for (const auto [m, n] : {std::pair<std::size_t, std::size_t>{1, 1}, {7, 65}, {65, 129}, {130, 1000}}) {
        INFO("m = " << m << ", n = " << n);
        const auto H  = filled<TestType, tag::row_major>(m, n, int(m + n));
        const auto HR = filled<TestType, tag::col_major>(m, n, int(m + 2 * n));
        const auto hb = ramp<TestType>(n);
        const auto R  = copy_to<dev>(HR);
        const auto b  = copy_to<dev>(hb);
        auto run = [&](auto&& op) {
            auto C    = copy_to<dev>(H);
            auto want = H;
            dt::reset();
            op(C, b, R);
            op(want, hb, HR);
            CHECK(dt::count(epilogue_backend::path) == 1);
            check_close<TestType>(to_host(C), want, m, n);
        };
        run([](auto& C, const auto&, const auto& R) { residual_mul(C, R); });
        run([](auto& C, const auto&, const auto& R) { glu(C, activation::silu, R); });
        run([](auto& C, const auto&, const auto& R) { glu(C, activation::gelu, R); });
        for (const activation act : {activation::identity, activation::gelu_tanh, activation::silu})
            run([act](auto& C, const auto& b, const auto& R) { epilogue(C, b, act, R, residual_op::mul); });
    }
    // Exact where nothing rounds but the product: (C * R) for small integers
    // and halves, and a multiplied residual never added.
    const auto H  = filled<TestType, tag::row_major>(5, 9, 3);
    const auto HR = filled<TestType, tag::row_major>(5, 9, 11);
    auto C = copy_to<dev>(H);
    residual_mul(C, copy_to<dev>(HR));
    const auto got = to_host(C);
    for (std::size_t i = 0; i < 5; ++i)
        for (std::size_t j = 0; j < 9; ++j) CHECK(got(i, j) == H(i, j) * HR(i, j));
    // R over C's storage: C squared, element by element.
    auto S = copy_to<dev>(H);
    residual_mul(S, S);
    const auto sq = to_host(S);
    for (std::size_t i = 0; i < 5; ++i)
        for (std::size_t j = 0; j < 9; ++j) CHECK(sq(i, j) == H(i, j) * H(i, j));
    mat_in<TestType, dev, tag::row_major> E(0, 4), wrong(2, 4), C3(3, 4);
    residual_mul(E, E);
    CHECK_THROWS_AS(residual_mul(C3, wrong), std::invalid_argument);
    CHECK_THROWS_AS(glu(C3, activation::silu, wrong), std::invalid_argument);
}

TEMPLATE_LIST_TEST_CASE("attention_temperature on the device equals the host's (#1137)",
                        "[epilogue][1137]" EPILOGUE_TAG, epilogue_backend::value_types) {
    using namespace epilogue_cases;
    epilogue_backend::require_device();
    namespace dt = ::mtl::detail::dispatch_trace;
    struct shape { std::size_t m, n, pos0, len; double scale; };
    for (const shape s : {shape{1, 1, 0, 1, 0.1}, {7, 65, 5, 4, 0.1}, {130, 129, 8190, 8192, 0.25},
                          {65, 1000, 0, 1, 0.5}}) {
        INFO("m = " << s.m << ", n = " << s.n << ", pos0 = " << s.pos0 << ", floor_len = " << s.len);
        const auto H = filled<TestType, tag::row_major>(s.m, s.n, int(s.m + s.n));
        auto C = copy_to<dev>(H);
        auto want = H;
        dt::reset();
        attention_temperature(C, s.pos0, s.scale, s.len);
        attention_temperature(want, s.pos0, s.scale, s.len);
        CHECK(dt::count(epilogue_backend::path) == 1);
        check_close<TestType>(to_host(C), want, s.m, s.n);
        auto K = copy_to<dev>(filled<TestType, tag::col_major>(s.m, s.n, 7));
        auto wk = filled<TestType, tag::col_major>(s.m, s.n, 7);
        attention_temperature(K, s.pos0, s.scale, s.len);
        attention_temperature(wk, s.pos0, s.scale, s.len);
        check_close<TestType>(to_host(K), wk, s.m, s.n);
    }
    mat_in<TestType, dev, tag::row_major> C3(3, 4);
    CHECK_THROWS_AS(attention_temperature(C3, 0, 1.0, 0), std::invalid_argument);
}
