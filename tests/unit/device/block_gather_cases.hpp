#pragma once
// gather_rows(W, tokens, Y) for block-quantized W on the device (#1137): an
// embedding lookup, checked against the host's decode, one set of cases for
// every backend. The including test file defines, before it includes this
// header:
//   - MTL5_DISPATCH_TRACE 1, then includes <mtl/mtl.hpp> and its backend;
//   - namespace block_gather_backend { using rt = runtime::<backend>; void require_device();
//     constexpr auto path = ...; }
//   - BLOCK_GATHER_TAG, the Catch2 tag of its backend, such as "[cuda]".
// require_device() skips a test where the backend has no device, or fails it
// where the backend's MTL5_REQUIRE_* variable is set.
//
// The weights are decoded on the device with the host's arithmetic, but a
// GPU may contract q4_k's d sc q - dmin m into one fused multiply-add, so a
// weight is checked to within a float rounding of its row's largest
// magnitude.
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <vector>

namespace block_gather_cases {

using namespace mtl;
using block_gather_backend::rt;
using dev  = memory_space::device<rt>;
using shrd = memory_space::shared<rt>;

template <typename Space, typename Orientation>
using fmat = mat::dense2D<float, mat::parameters<Orientation, ::mtl::detail::c_index, mat::non_fixed::dimensions,
                                                 tag::on_heap, std::size_t, Space>>;
using schemes = std::tuple<mx::mxint8, mx::mxfp4, ggml::q8_0, ggml::q4_k, ggml::q6_k, ggml::q4_0, ggml::q5_0, ggml::f16,
                           ggml::bf16>;

inline void put16(std::vector<std::byte>& b, std::size_t at, std::uint16_t v) {
    b[at]     = std::byte(v & 0xff);
    b[at + 1] = std::byte(v >> 8);
}

// Random blocks whose scales are finite, normal binary16 values near 1 (or
// E8M0 exponents near 0), so no weight is a NaN, an infinity or a subnormal,
// which a GPU may flush (as in block_gemv_cases.hpp).
template <typename S>
std::vector<std::byte> random_blocks(std::size_t blocks, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> byte(0, 255), mant(0, 1023), ex(13, 16);
    std::vector<std::byte> b(blocks * S::block_bytes);
    for (auto& v : b) v = std::byte(byte(gen));
    const auto scale = [&] { return static_cast<std::uint16_t>((ex(gen) << 10) | mant(gen)); };
    for (std::size_t k = 0; k < blocks; ++k) {
        const std::size_t o = k * S::block_bytes;
        if constexpr (std::is_same_v<S, ggml::q8_0>) put16(b, o, scale());
        if constexpr (std::is_same_v<S, ggml::q4_k>) { put16(b, o, scale()); put16(b, o + 2, scale()); }
        if constexpr (std::is_same_v<S, ggml::q6_k>) put16(b, o + 208, scale());
        if constexpr (std::is_same_v<S, ggml::q4_0> || std::is_same_v<S, ggml::q5_0> || std::is_same_v<S, ggml::f16>)
            put16(b, o, scale());   // d, or the f16 weight itself
        if constexpr (std::is_same_v<S, ggml::bf16>)   // a normal bfloat16 in [2^-2, 4), either sign
            put16(b, o, static_cast<std::uint16_t>(((byte(gen) & 1) << 15) | ((125 + byte(gen) % 4) << 7) | (byte(gen) & 0x7f)));
        if constexpr (std::is_same_v<S, mx::mxint8> || std::is_same_v<S, mx::mxfp4>)
            b[o] = std::byte(120 + byte(gen) % 15);
    }
    return b;
}

// The rows of Y that are not row tokens[i] of V, decoded (see the header).
template <typename S, typename HY>
std::size_t mismatches(const mat::block_matrix_view<S>& V, const std::vector<std::uint32_t>& tokens, const HY& Y) {
    std::vector<float> row(V.num_cols());
    std::size_t bad = 0;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        V.decode_row(tokens[i], row.data());
        float big = 1.0f;
        for (const float w : row) big = std::max(big, std::fabs(w));
        bool ok = true;
        for (std::size_t j = 0; j < row.size(); ++j)
            if (!(std::fabs(Y(i, j) - row[j]) <= 2e-7f * big)) ok = false;
        if (!ok) ++bad;
    }
    return bad;
}

} // namespace block_gather_cases

TEMPLATE_LIST_TEST_CASE("gather_rows on the device equals the host's decode (#1137)",
                        "[block_gather][1137]" BLOCK_GATHER_TAG, block_gather_cases::schemes) {
    using namespace block_gather_cases;
    namespace dt = mtl::detail::dispatch_trace;
    block_gather_backend::require_device();
    using S = TestType;
    // A table of 37 rows; rows of 3 blocks, and of more weights than a
    // workgroup has threads. Repeated tokens, the first and the last row.
    const std::vector<std::uint32_t> tokens = {5, 0, 36, 5, 17, 36, 1};
    for (const std::size_t blocks : {std::size_t{3}, S::block_size == 256 ? std::size_t{5} : std::size_t{40}}) {
        const std::size_t rows = 37, cols = blocks * S::block_size;
        INFO("cols = " << cols);
        const auto bytes = random_blocks<S>(rows * blocks, unsigned(blocks) + 3);
        const mat::block_matrix_view<S> V(rows, cols, bytes);
        const mat::block_matrix<S, dev> W(V);
        fmat<dev, tag::row_major> Y(tokens.size(), cols);
        dt::reset();
        gather_rows(W, tokens, Y);
        CHECK(dt::count(block_gather_backend::path) == 1);
        CHECK(mismatches(V, tokens, to_host(Y)) == 0);
        fmat<dev, tag::col_major> K(tokens.size(), cols);
        gather_rows(W, tokens, K);
        CHECK(mismatches(V, tokens, to_host(K)) == 0);
        // Shared memory, and the host path over the same table.
        const mat::block_matrix<S, shrd> WS(V);
        fmat<shrd, tag::row_major> YS(tokens.size(), cols);
        dt::reset();
        gather_rows(WS, tokens, YS);
        CHECK(dt::count(block_gather_backend::path) == 1);
        CHECK(mismatches(V, tokens, to_host(YS)) == 0);
        mat::dense2D<float> H(tokens.size(), cols);
        gather_rows(V, tokens, H);
        CHECK(mismatches(V, tokens, H) == 0);
    }
}

TEMPLATE_LIST_TEST_CASE("gather_rows on the device: no tokens, wrong sizes and a token past the table (#1137)",
                        "[block_gather][1137]" BLOCK_GATHER_TAG, block_gather_cases::schemes) {
    using namespace block_gather_cases;
    block_gather_backend::require_device();
    using S = TestType;
    const std::size_t rows = 4, cols = S::block_size;
    const auto bytes = random_blocks<S>(rows, 9);
    const mat::block_matrix<S, dev> W(mat::block_matrix_view<S>(rows, cols, bytes));
    fmat<dev, tag::row_major> E(0, cols), Y(2, cols), wrong(3, cols);
    gather_rows(W, std::vector<std::uint32_t>{}, E);
    const std::vector<std::uint32_t> two = {1, 3}, past = {1, 4};
    CHECK_THROWS_AS(gather_rows(W, two, wrong), std::invalid_argument);
    CHECK_THROWS_AS(gather_rows(W, past, Y), std::out_of_range);
}

// A read-only view in device memory is refused as Y.
namespace block_gather_cases {
template <typename W, typename M>
concept gather_compiles = requires(const W& w, std::span<const std::uint32_t> t, M& Y) { gather_rows(w, t, Y); };
using ro_view = mat::dense2D<float, mat::parameters<tag::row_major, ::mtl::detail::c_index, mat::non_fixed::dimensions,
                                                    tag::read_only, std::size_t, dev>>;
static_assert(gather_compiles<mat::block_matrix<ggml::q8_0, dev>, fmat<dev, tag::row_major>>);
static_assert(!gather_compiles<mat::block_matrix<ggml::q8_0, dev>, ro_view>);
} // namespace block_gather_cases
