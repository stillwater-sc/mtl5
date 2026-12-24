#pragma once
// kv_append and causal_attention on the device (#1137), checked against the
// host's: one set of cases for every backend. The including test file
// defines, before it includes this header:
//   - MTL5_DISPATCH_TRACE 1, then includes <mtl/mtl.hpp> and its backend;
//   - namespace attention_backend { using rt = runtime::<backend>; void require_device();
//     constexpr auto kv_path = ...::kv_append_<backend>, attention_path = ...::attention_<backend>; }
//   - ATTENTION_TAG, the Catch2 tag of its backend, such as "[vulkan]".
// require_device() skips a test where the backend has no device, or fails it
// where the backend's MTL5_REQUIRE_* variable is set.
//
// The device rounds to binary16 as the host does, so its caches equal the
// host's bit for bit. Its dot products and sums run in another order, and its
// exp may differ in the last bits, so a probability can round to the
// neighbouring binary16 (2^-11 of it): an output is compared to the host's
// within 2e-3, for values below 1.
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

namespace attention_cases {

using namespace mtl;
using attention_backend::rt;
using dev  = memory_space::device<rt>;
using shrd = memory_space::shared<rt>;

template <typename V, typename Space, typename Orientation = tag::row_major>
using mat_in = mat::dense2D<V, mat::parameters<Orientation, ::mtl::detail::c_index, mat::non_fixed::dimensions,
                                               tag::on_heap, std::size_t, Space>>;

// Entries in [-1, 1].
template <typename Orientation>
mat_in<float, memory_space::host, Orientation> filled(std::size_t m, std::size_t n, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    mat_in<float, memory_space::host, Orientation> A(m, n);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) A(i, j) = dist(gen);
    return A;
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

template <typename HA, typename HB>
std::size_t mismatches(const HA& a, const HB& b, std::size_t m, std::size_t n) {
    std::size_t bad = 0;
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) bad += a(i, j) != b(i, j) ? 1 : 0;
    return bad;
}

// Tokens first .. first + m - 1 (a prefill, or a decode step when m is 1)
// after tokens 0 .. first - 1, appended and attended to on the device and on
// the host.
template <typename Space, typename Orientation>
void check_case(std::size_t hd, std::size_t n_kv, std::size_t n_heads, std::size_t max_ctx, std::size_t first,
                std::size_t m) {
    namespace dt = ::mtl::detail::dispatch_trace;
    INFO("head_dim " << hd << ", " << n_heads << " heads over " << n_kv << ", cache " << max_ctx << ", rows "
                     << first << " + " << m);
    const std::size_t kc = n_kv * hd, qc = n_heads * hd, n = first + m;
    const double scale = 1.0 / std::sqrt(double(hd));
    const auto HK = filled<tag::row_major>(n, kc, unsigned(hd + n)), HV = filled<tag::row_major>(n, kc, unsigned(hd + n + 1));
    const auto HQ = filled<Orientation>(m, qc, unsigned(hd + n + 2));
    // The host: all n tokens appended at once, then the last m attended.
    mat_in<std::uint16_t, memory_space::host> WK(max_ctx, kc), WV(max_ctx, kc);
    kv_append(HK, HV, WK, WV, 0);
    mat_in<float, memory_space::host, Orientation> WO(m, qc);
    causal_attention(HQ, WK, WV, hd, first, scale, WO);
    // The device: the first tokens, then the m, then the attention.
    auto DK = copy_to<Space>(mat_in<std::uint16_t, memory_space::host>(max_ctx, kc));
    auto DV = copy_to<Space>(mat_in<std::uint16_t, memory_space::host>(max_ctx, kc));
    const auto rows_of = [&](const auto& H, std::size_t r0, std::size_t r) {
        mat_in<float, memory_space::host> T(r, kc);
        for (std::size_t i = 0; i < r; ++i)
            for (std::size_t j = 0; j < kc; ++j) T(i, j) = H(r0 + i, j);
        return copy_to<Space>(T);
    };
    dt::reset();
    if (first > 0) kv_append(rows_of(HK, 0, first), rows_of(HV, 0, first), DK, DV, 0);
    kv_append(rows_of(HK, first, m), rows_of(HV, first, m), DK, DV, first);
    CHECK(dt::count(attention_backend::kv_path) == (first > 0 ? 2u : 1u));
    CHECK(mismatches(to_host(DK), WK, max_ctx, kc) == 0);
    CHECK(mismatches(to_host(DV), WV, max_ctx, kc) == 0);
    const auto DQ = copy_to<Space>(HQ);
    auto DO = copy_to<Space>(mat_in<float, memory_space::host, Orientation>(m, qc));
    causal_attention(DQ, DK, DV, hd, first, scale, DO);
    CHECK(dt::count(attention_backend::attention_path) == 1);
    check_close(to_host(DO), WO, m, qc, 2e-3);
}

} // namespace attention_cases

TEST_CASE("kv_append and causal_attention on the device equal the host's (#1137)", "[attention][1137]" ATTENTION_TAG) {
    using namespace attention_cases;
    attention_backend::require_device();
    // Grouped-query heads over more positions than a workgroup's 128; a head
    // of 256, the kernels' largest (two outputs a thread); one KV head per
    // query head; a decode step far into the cache; shared memory, and a
    // column-major Q and O.
    check_case<dev, tag::row_major>(64, 2, 8, 320, 0, 37);
    check_case<dev, tag::row_major>(64, 2, 8, 320, 250, 1);
    check_case<dev, tag::row_major>(256, 1, 2, 160, 140, 3);
    check_case<dev, tag::row_major>(32, 4, 4, 64, 0, 64);
    check_case<shrd, tag::row_major>(16, 1, 3, 200, 150, 5);
    check_case<dev, tag::col_major>(8, 2, 4, 40, 7, 9);
}

TEST_CASE("causal_attention on the device: head_dim past 256, O over Q, and empty matrices (#1137)",
          "[attention][1137]" ATTENTION_TAG) {
    using namespace attention_cases;
    namespace dt = ::mtl::detail::dispatch_trace;
    attention_backend::require_device();
    auto DK = copy_to<dev>(mat_in<std::uint16_t, memory_space::host>(4, 512));
    auto DV = copy_to<dev>(mat_in<std::uint16_t, memory_space::host>(4, 512));
    auto DQ = copy_to<dev>(filled<tag::row_major>(1, 512, 1));
    auto DO = copy_to<dev>(mat_in<float, memory_space::host>(1, 512));
    CHECK_THROWS_AS(causal_attention(DQ, DK, DV, 512, 0, 0.1, DO), std::invalid_argument);
    // O over Q: computed through a temporary, as with separate operands.
    const auto HK = filled<tag::row_major>(3, 16, 2), HV = filled<tag::row_major>(3, 16, 3);
    const auto HQ = filled<tag::row_major>(2, 32, 4);
    auto EK = copy_to<dev>(mat_in<std::uint16_t, memory_space::host>(3, 16));
    auto EV = copy_to<dev>(mat_in<std::uint16_t, memory_space::host>(3, 16));
    kv_append(copy_to<dev>(HK), copy_to<dev>(HV), EK, EV, 0);
    auto Q1 = copy_to<dev>(HQ);
    auto O1 = copy_to<dev>(mat_in<float, memory_space::host>(2, 32));
    causal_attention(Q1, EK, EV, 8, 1, 0.3, O1);
    causal_attention(Q1, EK, EV, 8, 1, 0.3, Q1);
    CHECK(mismatches(to_host(Q1), to_host(O1), 2, 32) == 0);
    // Empty: nothing dispatched.
    dt::reset();
    auto E0 = copy_to<dev>(mat_in<float, memory_space::host>(0, 32));
    auto F0 = copy_to<dev>(mat_in<float, memory_space::host>(0, 32));
    causal_attention(E0, EK, EV, 8, 1, 0.3, F0);
    auto Z0 = copy_to<dev>(mat_in<float, memory_space::host>(0, 16));
    kv_append(Z0, Z0, EK, EV, 1);
    CHECK(dt::count(attention_backend::attention_path) == 0);
    CHECK(dt::count(attention_backend::kv_path) == 0);
}
