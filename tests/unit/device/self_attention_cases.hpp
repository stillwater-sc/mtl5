#pragma once
// self_attention on the device (#1148), checked against the host's: one set
// of cases for every backend. The including test file defines, before it
// includes this header:
//   - MTL5_DISPATCH_TRACE 1, then includes <mtl/mtl.hpp> and its backend;
//   - namespace self_attention_backend { using rt = runtime::<backend>; void require_device();
//     constexpr auto path = detail::dispatch_trace::path::self_attention_<backend>; }
//   - SELF_ATTENTION_TAG, the Catch2 tag of its backend, such as "[vulkan]".
// require_device() skips a test where the backend has no device, or fails it
// where the backend's MTL5_REQUIRE_* variable is set.
//
// Nothing is rounded to binary16 on either side. The device's dot products
// and sums run in another order and in float, where the host sums the
// softmax in double, and its exp may differ in the last bits: an output is
// compared to the host's within 3e-5, for values below 1. A wrong head, key
// or position is off by about 0.1.
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>

namespace self_attention_cases {

using namespace mtl;
using self_attention_backend::rt;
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
void check_close(const HY& got, const HW& want, double tol) {
    bool        close = true;
    std::size_t bad_i = 0, bad_j = 0;
    for (std::size_t i = 0; i < std::size_t(want.num_rows()) && close; ++i)
        for (std::size_t j = 0; j < std::size_t(want.num_cols()) && close; ++j)
            if (!(std::fabs(double(got(i, j)) - double(want(i, j))) <= tol)) {
                close = false;
                bad_i = i;
                bad_j = j;
            }
    INFO("first difference at (" << bad_i << ", " << bad_j << "): " << got(bad_i, bad_j) << " against "
                                 << want(bad_i, bad_j) << ", tolerance " << tol);
    CHECK(close);
}

// m queries of n_heads heads over n keys and values of n_kv heads, on the
// device and on the host, each operand in its own orientation.
template <typename Space, typename OQ, typename OK, typename OV, typename OO>
void check_case(std::size_t hd, std::size_t n_kv, std::size_t n_heads, std::size_t m, std::size_t n) {
    namespace dt = ::mtl::detail::dispatch_trace;
    INFO("head_dim " << hd << ", " << n_heads << " heads over " << n_kv << ", " << m << " queries over " << n
                     << " keys");
    const std::size_t kc = n_kv * hd, qc = n_heads * hd;
    const double scale = 1.0 / std::sqrt(double(hd));
    const auto HQ = filled<OQ>(m, qc, unsigned(hd + m + 1));   // one declaration each: their types differ
    const auto HK = filled<OK>(n, kc, unsigned(hd + n + 2));
    const auto HV = filled<OV>(n, kc, unsigned(hd + n + 3));
    mat_in<float, memory_space::host, OO> want(m, qc);
    self_attention(HQ, HK, HV, hd, scale, want);
    const auto DQ = copy_to<Space>(HQ);
    const auto DK = copy_to<Space>(HK);
    const auto DV = copy_to<Space>(HV);
    auto DO = copy_to<Space>(mat_in<float, memory_space::host, OO>(m, qc));
    dt::reset();
    self_attention(DQ, DK, DV, hd, scale, DO);
    CHECK(dt::count(self_attention_backend::path) == 1);
    check_close(to_host(DO), want, 3e-5);
}

} // namespace self_attention_cases

TEST_CASE("self_attention on the device equals the host's (#1148)", "[self_attention][1148]" SELF_ATTENTION_TAG) {
    using namespace self_attention_cases;
    self_attention_backend::require_device();
    using R = tag::row_major;
    using C = tag::col_major;
    // A ViT-B layer: 16 x 16 patches and a class token, 12 heads of 64.
    check_case<dev, R, R, R, R>(64, 12, 12, 257, 257);
    // Grouped heads; head_dim at the kernel's 256 (two outputs a thread), 129
    // (the second output for one thread only) and 1; fewer queries than keys,
    // and more keys than a workgroup's 128.
    check_case<dev, R, R, R, R>(256, 2, 4, 9, 300);
    check_case<dev, R, R, R, R>(129, 1, 3, 4, 130);
    check_case<dev, R, R, R, R>(1, 4, 8, 5, 3);
    // One key: every probability 1, O = V's row.
    check_case<dev, R, R, R, R>(16, 2, 2, 6, 1);
    // Column-major operands, alone and mixed.
    check_case<dev, C, R, R, R>(32, 4, 4, 33, 33);
    check_case<dev, R, C, C, R>(32, 2, 4, 33, 40);
    check_case<dev, C, C, C, C>(48, 3, 6, 20, 70);
    // In shared memory.
    check_case<shrd, R, R, R, R>(64, 4, 4, 65, 65);
}

TEST_CASE("self_attention on the device keeps the many small terms of a long weighted sum (#1148)",
          "[self_attention][1148]" SELF_ATTENTION_TAG) {
    using namespace self_attention_cases;
    self_attention_backend::require_device();
    // As on the host: one key at score 0 and 65536 with 2^-26 of its weight
    // each, below half an ulp of a float sum near 1, and V all ones, so O is
    // 1. Added one at a time in float, the small ones vanish and O is about
    // 1 - 2^-10; in partial sums of 128 positions, only the first partial
    // sum's 127 are lost, 2^-19 in all.
    const std::size_t n = 65537;
    mat_in<float, memory_space::host> HQ(1, 1), HK(n, 1), HV(n, 1);
    HQ(0, 0) = 1.0f;
    HK(0, 0) = 0.0f;
    for (std::size_t j = 1; j < n; ++j) HK(j, 0) = float(-26.0 * std::log(2.0));
    for (std::size_t j = 0; j < n; ++j) HV(j, 0) = 1.0f;
    const auto Q = copy_to<dev>(HQ), K = copy_to<dev>(HK), V = copy_to<dev>(HV);
    auto O = copy_to<dev>(mat_in<float, memory_space::host>(1, 1));
    self_attention(Q, K, V, 1, 1.0, O);
    CHECK(std::fabs(to_host(O)(0, 0) - 1.0f) < 1e-5f);
}

namespace self_attention_cases {

// One query of head_dim 1 over keys of the given scores and values, on the
// device, against the host's double sums.
template <typename Score, typename Value>
void check_long(std::size_t n, Score score, Value value) {
    mat_in<float, memory_space::host> HQ(1, 1), HK(n, 1), HV(n, 1), want(1, 1);
    HQ(0, 0) = 1.0f;
    for (std::size_t j = 0; j < n; ++j) {
        HK(j, 0) = score(j);
        HV(j, 0) = value(j);
    }
    self_attention(HQ, HK, HV, 1, 1.0, want);
    const auto Q = copy_to<dev>(HQ), K = copy_to<dev>(HK), V = copy_to<dev>(HV);
    auto O = copy_to<dev>(mat_in<float, memory_space::host>(1, 1));
    self_attention(Q, K, V, 1, 1.0, O);
    check_close(to_host(O), want, 3e-5);
}

} // namespace self_attention_cases

TEST_CASE("self_attention on the device keeps the small terms of a long softmax sum and of the block totals (#1148)",
          "[self_attention][1148]" SELF_ATTENTION_TAG) {
    using namespace self_attention_cases;
    self_attention_backend::require_device();
    // The denominator: 128 keys at score 0, one a thread, then 524288 at
    // -25 ln 2, 4096 a thread, each below half an ulp of the thread's sum of
    // 1. Their values are 8192 and the first ones' 0, so O = 128 / (128 +
    // 2^-6) = 0.999878. Dropped from the sums, O is about 1.
    const float low25 = float(-25.0 * std::log(2.0));
    check_long(128 + 524288, [&](std::size_t j) { return j < 128 ? 0.0f : low25; },
               [](std::size_t j) { return j < 128 ? 0.0f : 8192.0f; });
    // The weighted sum's total: one key at score 0 and 2^20 at -32 ln 2, V
    // all ones, so O is 1. Each block of 128 small weights sums to about
    // 2^-25, below half an ulp of the total near 1: added to it in float,
    // every block is lost and O is about 1 - 2^-12.
    const float low32 = float(-32.0 * std::log(2.0));
    check_long(1 + (std::size_t(1) << 20), [&](std::size_t j) { return j == 0 ? 0.0f : low32; },
               [](std::size_t) { return 1.0f; });
}

TEST_CASE("self_attention on the device: an O over an operand, and the refusals (#1148)",
          "[self_attention][1148]" SELF_ATTENTION_TAG) {
    using namespace self_attention_cases;
    self_attention_backend::require_device();
    const std::size_t hd = 32, n = 40, c = 2 * hd;
    const auto HQ = filled<tag::row_major>(n, c, 41), HK = filled<tag::row_major>(n, c, 42);
    const auto HV = filled<tag::row_major>(n, c, 43);
    mat_in<float, memory_space::host> want(n, c);
    self_attention(HQ, HK, HV, hd, 0.25, want);
    // O is Q, K or V: written in place, a block would overwrite a key, value
    // or query another block still reads.
    {
        auto Q = copy_to<dev>(HQ);
        const auto K = copy_to<dev>(HK), V = copy_to<dev>(HV);
        self_attention(Q, K, V, hd, 0.25, Q);
        check_close(to_host(Q), want, 3e-5);
    }
    {
        const auto Q = copy_to<dev>(HQ), V = copy_to<dev>(HV);
        auto K = copy_to<dev>(HK);
        self_attention(Q, K, V, hd, 0.25, K);
        check_close(to_host(K), want, 3e-5);
    }
    {
        const auto Q = copy_to<dev>(HQ), K = copy_to<dev>(HK);
        auto V = copy_to<dev>(HV);
        self_attention(Q, K, V, hd, 0.25, V);
        check_close(to_host(V), want, 3e-5);
    }
    // A column-major O over V's row-major buffer.
    {
        const auto Q = copy_to<dev>(HQ), K = copy_to<dev>(HK);
        auto V = copy_to<dev>(HV);
        mat_in<float, dev, tag::col_major> O(n, c, V.data());
        self_attention(Q, K, V, hd, 0.25, O);
        check_close(to_host(O), want, 3e-5);
    }
    // The host's checks run before the device is asked; head_dim above the
    // kernel's 256 is the device's own refusal.
    const auto Q = copy_to<dev>(HQ), K = copy_to<dev>(HK), V = copy_to<dev>(HV);
    mat_in<float, dev> O(n, c), wrong(n, c + 1), V2(n - 1, c);
    CHECK_THROWS_AS(self_attention(Q, K, V2, hd, 1.0, O), std::invalid_argument);
    CHECK_THROWS_AS(self_attention(Q, K, V, hd, 1.0, wrong), std::invalid_argument);
    CHECK_THROWS_AS(self_attention(Q, K, V, 3, 1.0, O), std::invalid_argument);
    mat_in<float, dev> Qb(2, 257), Kb(2, 257), Vb(2, 257), Ob(2, 257);
    CHECK_THROWS_AS(self_attention(Qb, Kb, Vb, 257, 1.0, Ob), std::invalid_argument);
}
