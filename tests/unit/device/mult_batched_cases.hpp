#pragma once
// Batched and strided gemm on the device (#1119), checked against the host:
// one set of cases for every backend. The including test file defines,
// before it includes this header:
//   - MTL5_DISPATCH_TRACE 1, then includes <mtl/mtl.hpp> and its backend;
//   - namespace mult_batched_backend { using rt = runtime::<backend>; void require_device();
//     constexpr auto strided_path = ..., batched_path = ...; using value_types = ...; }
//   - MULT_BATCHED_TAG, the Catch2 tag of its backend, such as "[cuda]".
// require_device() skips a test where the backend has no device, or fails it
// where the backend's MTL5_REQUIRE_* variable is set.
//
// The entries are small integers and alpha and beta powers of two, so every
// product is exact in float: the device must give the host's result.
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <ranges>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <vector>

namespace mult_batched_cases {

using namespace mtl;
using mult_batched_backend::rt;
using dev  = memory_space::device<rt>;
using shrd = memory_space::shared<rt>;

template <typename V, typename Space, typename Orientation>
using mat_in = mat::dense2D<V, mat::parameters<Orientation, ::mtl::detail::c_index, mat::non_fixed::dimensions,
                                               tag::on_heap, std::size_t, Space>>;

// Whether mult_batched takes these ranges. A range that yields device
// matrices by value is refused: the call keeps their device addresses, and a
// temporary would free its storage before the library reads it.
template <typename RA, typename RB, typename RC>
concept batched_takes = requires(const RA& a, const RB& b, RC& c) { mtl::mult_batched(a, b, c); };

template <typename V>
struct make_device {
    mat_in<V, dev, tag::row_major> operator()(int) const { return mat_in<V, dev, tag::row_major>(2, 2); }
};
template <typename V>
using by_value = decltype(std::views::iota(0, 2) | std::views::transform(make_device<V>{}));

template <typename V, typename Orientation>
mat_in<V, memory_space::host, Orientation> filled(std::size_t rows, std::size_t cols, int seed) {
    mat_in<V, memory_space::host, Orientation> X(rows, cols);
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t c = 0; c < cols; ++c) X(r, c) = V(int((r * 7 + c * 3 + std::size_t(seed)) % 11) - 5);
    return X;
}

template <typename H1, typename H2>
bool same(const H1& got, const H2& want) {
    for (std::size_t r = 0; r < std::size_t(want.num_rows()); ++r)
        for (std::size_t c = 0; c < std::size_t(want.num_cols()); ++c)
            if (!(got(r, c) == want(r, c))) return false;
    return true;
}

// One strided product on the device, against the host's, for these
// orientations and transposes.
template <typename V, typename Space, typename OA, typename OB, typename OC>
void check_strided(std::size_t batch, std::size_t m, std::size_t n, std::size_t k, gemm_op oa, gemm_op ob, V alpha,
                   V beta) {
    INFO("batch " << batch << ", " << m << " x " << n << " x " << k << ", op_a " << int(oa) << ", op_b " << int(ob)
                  << ", alpha " << alpha << ", beta " << beta);
    const bool ta = oa == gemm_op::trans, tb = ob == gemm_op::trans;
    const auto HA = filled<V, OA>(batch * (ta ? k : m), ta ? m : k, 1);
    const auto HB = filled<V, OB>(batch * (tb ? n : k), tb ? k : n, 2);
    auto want     = filled<V, OC>(batch * m, n, 3);
    auto C        = copy_to<Space>(want);
    const auto A  = copy_to<Space>(HA);
    const auto B  = copy_to<Space>(HB);
    namespace dt = ::mtl::detail::dispatch_trace;
    dt::reset();
    mult_strided_batched(alpha, A, B, beta, C, batch, oa, ob);
    CHECK(dt::count(mult_batched_backend::strided_path) == 1);
    mult_strided_batched(alpha, HA, HB, beta, want, batch, oa, ob);
    CHECK(same(to_host(C), want));
}

} // namespace mult_batched_cases

TEMPLATE_LIST_TEST_CASE("mult_strided_batched on the device equals the host's", "[mult_batched][1119]" MULT_BATCHED_TAG,
                        mult_batched_backend::value_types) {
    using namespace mult_batched_cases;
    mult_batched_backend::require_device();
    using T = TestType;
    using R = tag::row_major;
    using C = tag::col_major;
    for (const gemm_op oa : {gemm_op::none, gemm_op::trans})
        for (const gemm_op ob : {gemm_op::none, gemm_op::trans}) {
            check_strided<T, dev, R, R, R>(3, 5, 7, 9, oa, ob, T(1), T(0));
            check_strided<T, dev, R, R, R>(4, 17, 33, 65, oa, ob, T(0.5), T(-2));
            check_strided<T, dev, C, C, C>(3, 5, 7, 9, oa, ob, T(2), T(1));
            check_strided<T, dev, R, C, C>(2, 6, 4, 3, oa, ob, T(1), T(0.25));
            check_strided<T, dev, C, R, R>(2, 6, 4, 3, oa, ob, T(-1), T(0));
        }
    check_strided<T, shrd, R, R, R>(8, 64, 64, 64, gemm_op::none, gemm_op::trans, T(0.125), T(0));
    check_strided<T, dev, R, R, R>(1, 1, 1, 1, gemm_op::none, gemm_op::none, T(1), T(0));
}

TEMPLATE_LIST_TEST_CASE("mult_strided_batched on the device: beta == 0, alpha == 0, empty k and overlap",
                        "[mult_batched][1119]" MULT_BATCHED_TAG, mult_batched_backend::value_types) {
    using namespace mult_batched_cases;
    mult_batched_backend::require_device();
    using T = TestType;
    using R = tag::row_major;
    const T nan = std::numeric_limits<T>::quiet_NaN();
    const std::size_t batch = 3, m = 4, n = 5, k = 6;
    auto HA = filled<T, R>(batch * m, k, 1);
    auto HB = filled<T, R>(batch * k, n, 2);
    // beta == 0: a NaN in C is not read.
    mat_in<T, memory_space::host, R> HN(batch * m, n);
    for (std::size_t r = 0; r < batch * m; ++r)
        for (std::size_t c = 0; c < n; ++c) HN(r, c) = nan;
    auto C = copy_to<dev>(HN);
    mult_strided_batched(T(1), copy_to<dev>(HA), copy_to<dev>(HB), T(0), C, batch);
    mat_in<T, memory_space::host, R> want(batch * m, n);
    mult_strided_batched(HA, HB, want, batch);
    CHECK(same(to_host(C), want));
    // alpha == 0: a NaN in A or B is not read; C = beta C.
    HA(0, 0) = nan;
    HB(1, 1) = nan;
    const auto C0 = to_host(C);
    mult_strided_batched(T(0), copy_to<dev>(HA), copy_to<dev>(HB), T(3), C, batch);
    auto scaled = C0;
    for (std::size_t r = 0; r < batch * m; ++r)
        for (std::size_t c = 0; c < n; ++c) scaled(r, c) = T(3) * C0(r, c);
    CHECK(same(to_host(C), scaled));
    // k == 0: C = beta C too, and beta == 0 clears it.
    mat_in<T, dev, R> E(batch * m, 0), F(0, n);
    mult_strided_batched(T(1), E, F, T(0.5), C, batch);
    for (std::size_t r = 0; r < batch * m; ++r)
        for (std::size_t c = 0; c < n; ++c) scaled(r, c) = T(0.5) * scaled(r, c);
    CHECK(same(to_host(C), scaled));
    mult_strided_batched(T(1), E, F, T(0), C, batch);
    mat_in<T, memory_space::host, R> zero(batch * m, n);
    for (std::size_t r = 0; r < batch * m; ++r)
        for (std::size_t c = 0; c < n; ++c) zero(r, c) = T(0);
    CHECK(same(to_host(C), zero));
    // C the same object as A: A is read as it was.
    const auto HS = filled<T, R>(batch * 4, 4, 5);
    const auto HT = filled<T, R>(batch * 4, 4, 6);
    auto S = copy_to<dev>(HS);
    mult_strided_batched(T(1), S, copy_to<dev>(HT), T(0), S, batch, gemm_op::trans, gemm_op::none);
    mat_in<T, memory_space::host, R> ws(batch * 4, 4);
    mult_strided_batched(T(1), HS, HT, T(0), ws, batch, gemm_op::trans, gemm_op::none);
    CHECK(same(to_host(S), ws));
}

TEMPLATE_LIST_TEST_CASE("mult_batched on the device: ranges of matrices", "[mult_batched][1119]" MULT_BATCHED_TAG,
                        mult_batched_backend::value_types) {
    using namespace mult_batched_cases;
    mult_batched_backend::require_device();
    using T = TestType;
    using R = tag::row_major;
    namespace dt = ::mtl::detail::dispatch_trace;
    const std::size_t batch = 5, m = 9, n = 17, k = 33;
    for (const gemm_op oa : {gemm_op::none, gemm_op::trans})
        for (const gemm_op ob : {gemm_op::none, gemm_op::trans}) {
            INFO("op_a " << int(oa) << ", op_b " << int(ob));
            const bool ta = oa == gemm_op::trans, tb = ob == gemm_op::trans;
            std::vector<mat_in<T, memory_space::host, R>> HA, HB, HC;
            std::vector<mat_in<T, dev, R>> A, B, C;
            for (std::size_t i = 0; i < batch; ++i) {
                HA.push_back(filled<T, R>(ta ? k : m, ta ? m : k, int(i)));
                HB.push_back(filled<T, R>(tb ? n : k, tb ? k : n, int(i) + 1));
                HC.push_back(filled<T, R>(m, n, int(i) + 2));
                A.push_back(copy_to<dev>(HA.back()));
                B.push_back(copy_to<dev>(HB.back()));
                C.push_back(copy_to<dev>(HC.back()));
            }
            dt::reset();
            mult_batched(T(0.5), A, B, T(2), C, oa, ob);
            CHECK(dt::count(mult_batched_backend::batched_path) == 1);
            mult_batched(T(0.5), HA, HB, T(2), HC, oa, ob);
            bool ok = true;
            for (std::size_t i = 0; i < batch; ++i) ok = ok && same(to_host(C[i]), HC[i]);
            CHECK(ok);
        }
    // Each result its own A: every input is read as it was, as on the host.
    std::vector<mat_in<T, memory_space::host, R>> HA = {filled<T, R>(4, 4, 1), filled<T, R>(4, 4, 2)};
    std::vector<mat_in<T, memory_space::host, R>> HB = {filled<T, R>(4, 4, 3), filled<T, R>(4, 4, 4)};
    std::vector<mat_in<T, dev, R>> A, B;
    for (std::size_t i = 0; i < 2; ++i) {
        A.push_back(copy_to<dev>(HA[i]));
        B.push_back(copy_to<dev>(HB[i]));
    }
    std::vector<mat_in<T, memory_space::host, R>> want(2, mat_in<T, memory_space::host, R>(4, 4));
    mult_batched(HA, HB, want);
    mult_batched(A, B, A);
    CHECK(same(to_host(A[0]), want[0]));
    CHECK(same(to_host(A[1]), want[1]));
}

TEMPLATE_LIST_TEST_CASE("mult_batched on the device: the refusals", "[mult_batched][1119]" MULT_BATCHED_TAG,
                        mult_batched_backend::value_types) {
    using namespace mult_batched_cases;
    mult_batched_backend::require_device();
    using T = TestType;
    using R = tag::row_major;
    using DV = std::vector<mat_in<T, dev, R>>;
    static_assert(batched_takes<DV, DV, DV>);
    static_assert(!batched_takes<by_value<T>, DV, DV>);
    static_assert(!batched_takes<DV, by_value<T>, DV>);
    static_assert(!batched_takes<DV, DV, by_value<T>>);
    static_assert(!batched_takes<DV, DV, const DV>);   // results that yield const matrices
    std::vector<mat_in<T, dev, R>> A, B, one;   // device matrices are moved, not copied
    for (int i = 0; i < 2; ++i) {
        A.emplace_back(3, 3);
        B.emplace_back(3, 3);
    }
    one.emplace_back(3, 3);
    CHECK_THROWS_AS(mult_batched(A, B, one), std::invalid_argument);
    // Two results that are one matrix.
    mat_in<T, dev, R> W(3, 3);
    std::array<mat_in<T, dev, R>*, 2> twice{&W, &W};
    CHECK_THROWS_AS(mult_batched(A, B, twice | std::views::transform([](auto* p) -> mat_in<T, dev, R>& { return *p; })),
                    std::invalid_argument);
    mat_in<T, dev, R> SA(6, 3), SB(6, 3), SC(6, 4);
    CHECK_THROWS_AS(mult_strided_batched(SA, SB, SC, 2), std::invalid_argument);
    CHECK_THROWS_AS(mult_strided_batched(SA, SB, SC, 4), std::invalid_argument);
}
