// GGML's block formats as BlockSchemes, and block_matrix on the host (#1124).
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <stdexcept>
#include <random>
#include <vector>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>

using namespace mtl;

namespace {

void put16(std::vector<std::byte>& b, std::size_t at, std::uint16_t v) {
    b[at]     = std::byte(v & 0xff);
    b[at + 1] = std::byte(v >> 8);
}

// Random blocks whose scales are finite, normal binary16 values near 1, so no
// weight is a NaN, an infinity or a subnormal.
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

} // namespace

TEST_CASE("ggml::fp16_to_float decodes binary16 exactly", "[ggml][1124]") {
    CHECK(ggml::fp16_to_float(0x3c00) == 1.0f);
    CHECK(ggml::fp16_to_float(0xc000) == -2.0f);
    CHECK(ggml::fp16_to_float(0x3555) == 0.333251953125f);
    CHECK(ggml::fp16_to_float(0x7bff) == 65504.0f);
    CHECK(ggml::fp16_to_float(0x0001) == std::ldexp(1.0f, -24));   // the smallest subnormal
    CHECK(ggml::fp16_to_float(0x03ff) == std::ldexp(1023.0f, -24));
    CHECK(ggml::fp16_to_float(0x7c00) == std::numeric_limits<float>::infinity());
    CHECK(std::isnan(ggml::fp16_to_float(0x7e00)));
    CHECK(std::signbit(ggml::fp16_to_float(0x8000)));
    CHECK(ggml::fp16_to_float(0x8000) == 0.0f);
}

using schemes = std::tuple<ggml::q8_0, ggml::q4_k, ggml::q6_k, ggml::q4_0, ggml::q5_0, ggml::f16, ggml::bf16>;

TEMPLATE_LIST_TEST_CASE("ggml schemes: decode_element equals decode, bit for bit", "[ggml][1124]", schemes) {
    using S = TestType;
    static_assert(ElementDecodableScheme<S>);
    const auto b = random_blocks<S>(16, 7);
    std::array<float, S::block_size> all{};
    bool same = true;
    for (std::size_t k = 0; k < 16; ++k) {
        S::decode(b.data() + k * S::block_bytes, all.data());
        for (std::size_t j = 0; j < S::block_size; ++j)
            same = same && std::bit_cast<std::uint32_t>(S::decode_element(b.data() + k * S::block_bytes, j)) ==
                               std::bit_cast<std::uint32_t>(all[j]);
    }
    CHECK(same);
}

TEST_CASE("ggml::q8_0 decodes a known block", "[ggml][1124]") {
    std::vector<std::byte> b(34);
    put16(b, 0, 0x3800);   // d = 0.5
    for (int j = 0; j < 32; ++j) b[2 + j] = std::byte(static_cast<std::uint8_t>(static_cast<std::int8_t>(j - 16)));
    std::array<float, 32> y{};
    ggml::q8_0::decode(b.data(), y.data());
    for (int j = 0; j < 32; ++j) CHECK(y[j] == 0.5f * float(j - 16));
}

TEST_CASE("ggml::q4_k decodes a known block", "[ggml][1124]") {
    // d = 1, dmin = 0.5; sub-block s has the 6-bit scale s + 33 and min s + 17
    // (both above 15, so the packed high bits of sub-blocks 4-7 are used);
    // weight l of a sub-block has the quant l % 16.
    std::vector<std::byte> b(144);
    put16(b, 0, 0x3c00);
    put16(b, 2, 0x3800);
    std::uint8_t sc[8], mn[8];
    for (int s = 0; s < 8; ++s) { sc[s] = std::uint8_t(s + 33); mn[s] = std::uint8_t(s + 17); }
    std::uint8_t q[12] = {};
    for (int s = 0; s < 4; ++s) {
        q[s]     = std::uint8_t((sc[s] & 63) | ((sc[s + 4] >> 4) << 6));
        q[s + 4] = std::uint8_t((mn[s] & 63) | ((mn[s + 4] >> 4) << 6));
        q[s + 8] = std::uint8_t((sc[s + 4] & 15) | ((mn[s + 4] & 15) << 4));
    }
    for (int i = 0; i < 12; ++i) b[4 + i] = std::byte(q[i]);
    for (int p = 0; p < 4; ++p)        // byte l of pair p: sub-block 2p low, 2p + 1 high
        for (int l = 0; l < 32; ++l) b[16 + 32 * p + l] = std::byte(std::uint8_t((l % 16) | ((l % 16) << 4)));
    std::array<float, 256> y{};
    ggml::q4_k::decode(b.data(), y.data());
    bool ok = true;
    for (int s = 0; s < 8; ++s)
        for (int l = 0; l < 32; ++l) ok = ok && y[32 * s + l] == float(s + 33) * float(l % 16) - 0.5f * float(s + 17);
    CHECK(ok);
}

TEST_CASE("ggml::q6_k decodes a known block", "[ggml][1124]") {
    // d = 0.25; sub-block scales i - 8; every ql byte 0x21 (nibbles 1 and 2)
    // and every qh byte 0b11100100 (2-bit fields 0, 1, 2, 3).
    std::vector<std::byte> b(210);
    for (int i = 0; i < 128; ++i) b[i] = std::byte(0x21);
    for (int i = 0; i < 64; ++i) b[128 + i] = std::byte(0xE4);
    for (int i = 0; i < 16; ++i) b[192 + i] = std::byte(static_cast<std::uint8_t>(static_cast<std::int8_t>(i - 8)));
    put16(b, 208, 0x3400);
    std::array<float, 256> y{};
    ggml::q6_k::decode(b.data(), y.data());
    bool ok = true;
    for (int h = 0; h < 2; ++h)
        for (int k = 0; k < 4; ++k)
            for (int l = 0; l < 32; ++l) {
                const int q = ((k < 2) ? 1 : 2) | (k << 4);   // low nibble, high field k
                const int scale = 8 * h + l / 16 + 2 * k - 8;
                ok = ok && y[128 * h + 32 * k + l] == 0.25f * float(scale) * float(q - 32);
            }
    CHECK(ok);
}

TEST_CASE("ggml::q4_0 and q5_0 decode known blocks, as ggml's dequantize_row (#1138)", "[ggml][1138]") {
    // Byte j of the quants holds j in its low nibble and 15 - j in its high.
    SECTION("q4_0: x = d * (q - 8)") {
        std::vector<std::byte> b(18);
        put16(b, 0, 0x3800);   // d = 0.5
        for (int j = 0; j < 16; ++j) b[2 + j] = std::byte(std::uint8_t(j | ((15 - j) << 4)));
        std::array<float, 32> y{};
        ggml::q4_0::decode(b.data(), y.data());
        bool ok = true;
        for (int j = 0; j < 16; ++j)
            ok = ok && y[j] == float(j - 8) * 0.5f && y[j + 16] == float(15 - j - 8) * 0.5f;
        CHECK(ok);
    }
    SECTION("q5_0: x = d * (q - 16), the fifth bits from qh as ggml extracts them") {
        std::vector<std::byte> b(22);
        put16(b, 0, 0x3400);   // d = 0.25
        const std::uint32_t qh = 0xA5C3965Au;
        for (int i = 0; i < 4; ++i) b[2 + i] = std::byte(std::uint8_t(qh >> (8 * i)));
        for (int j = 0; j < 16; ++j) b[6 + j] = std::byte(std::uint8_t(j | ((15 - j) << 4)));
        std::array<float, 32> y{};
        ggml::q5_0::decode(b.data(), y.data());
        bool ok = true;
        for (int j = 0; j < 16; ++j) {
            // ggml: xh_0 = ((qh >> (j + 0)) << 4) & 0x10, xh_1 = (qh >> (j + 12)) & 0x10.
            const int xh0 = int(((qh >> j) << 4) & 0x10u), xh1 = int((qh >> (j + 12)) & 0x10u);
            ok = ok && y[j] == float((j | xh0) - 16) * 0.25f && y[j + 16] == float(((15 - j) | xh1) - 16) * 0.25f;
        }
        CHECK(ok);
    }
}

TEST_CASE("ggml::f16 and bf16 decode one weight each (#1138)", "[ggml][1138]") {
    std::vector<std::byte> b(2);
    put16(b, 0, 0xc000);
    CHECK(ggml::f16::decode_element(b.data(), 0) == -2.0f);
    put16(b, 0, 0x0001);   // the smallest binary16 subnormal, kept
    CHECK(ggml::f16::decode_element(b.data(), 0) == std::ldexp(1.0f, -24));
    put16(b, 0, 0x3fc0);   // bfloat16 1.5
    CHECK(ggml::bf16::decode_element(b.data(), 0) == 1.5f);
    float y = 0.0f;
    put16(b, 0, 0xff80);   // -inf
    ggml::bf16::decode(b.data(), &y);
    CHECK(y == -std::numeric_limits<float>::infinity());
    CHECK(ggml::bf16_to_float(0x0001) == std::bit_cast<float>(0x00010000u));   // a float subnormal
    STATIC_REQUIRE(ggml::f16::block_size == 1);
    STATIC_REQUIRE(ggml::bf16::block_bytes == 2);
}

using all_schemes = std::tuple<mx::mxint8, mx::mxfp4, ggml::q8_0, ggml::q4_k, ggml::q6_k, ggml::q4_0, ggml::q5_0, ggml::f16,
                           ggml::bf16>;

TEMPLATE_LIST_TEST_CASE("block_matrix on the host: mult equals the view's", "[block_matrix][1124]", all_schemes) {
    using S = TestType;
    const std::size_t rows = 5, cols = 2 * S::block_size;
    const auto b = random_blocks<S>(rows * 2, 11);
    const mat::block_matrix_view<S> V(rows, cols, b);
    const mat::block_matrix<S> W(V);
    CHECK(W.num_rows() == rows);
    CHECK(W.num_cols() == cols);
    CHECK(W.blocks_per_row() == 2);
    vec::dense_vector<float> x(cols), y(rows), want(rows);
    for (std::size_t j = 0; j < cols; ++j) x[j] = float(int(j % 7) - 3);
    mult(W, x, y);
    mult(V, x, want);
    for (std::size_t i = 0; i < rows; ++i) CHECK(y[i] == want[i]);
    CHECK(W.view()(3, cols - 1) == V(3, cols - 1));
    vec::dense_vector<float> wrong(rows + 1);
    CHECK_THROWS_AS(mult(W, x, wrong), std::invalid_argument);
}

namespace {
// Host memory whose allocator throws while `fail` is set.
struct flaky_space {
    static inline bool fail = false;
    static constexpr bool host_accessible   = true;
    static constexpr bool device_accessible = false;
    static constexpr const char* name = "flaky";
    template <typename T>
    using handle_type = T*;
    template <typename T>
    [[nodiscard]] static T* allocate(std::size_t n) {
        if (fail) throw std::bad_alloc();
        return mtl::memory_space::host::allocate<T>(n);
    }
    template <typename T>
    static void deallocate(T* p, std::size_t n) noexcept { mtl::memory_space::host::deallocate<T>(p, n); }
};
} // namespace

TEST_CASE("block_matrix: a failed copy assignment leaves the target as it was", "[block_matrix][1124]") {
    using S = ggml::q8_0;
    const auto big = random_blocks<S>(2, 3), small = random_blocks<S>(1, 4);
    const mat::block_matrix_view<S> VB(2, 32, big), VS(1, 32, small);
    const mat::block_matrix<S, flaky_space> B(VB);
    mat::block_matrix<S, flaky_space> T(VS);
    flaky_space::fail = true;
    CHECK_THROWS_AS(T = B, std::bad_alloc);
    flaky_space::fail = false;
    CHECK(T.num_rows() == 1);
    CHECK(T.bytes().size() == S::block_bytes);
    CHECK(T.view()(0, 5) == VS(0, 5));
    T = B;   // and a copy that succeeds takes the source's shape and bytes
    CHECK(T.num_rows() == 2);
    CHECK(T.view()(1, 31) == VB(1, 31));
}
