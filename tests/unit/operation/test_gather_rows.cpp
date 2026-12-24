// gather_rows(W, tokens, Y) on the host (#1137): an embedding lookup from a
// block-quantized table, against block_matrix_view::decode_row; one-based and
// double results; a Y over the view's own bytes; wrong sizes and tokens past
// the table.
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include <mtl/mtl.hpp>

using namespace mtl;

namespace {

// q8_0 rows whose weights are small integers times d = 0.5: block k of row r
// holds q = (r * 7 + t + k) % 9 - 4 at weight t.
std::vector<std::byte> q8_rows(std::size_t rows, std::size_t blocks) {
    std::vector<std::byte> b(rows * blocks * ggml::q8_0::block_bytes);
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t k = 0; k < blocks; ++k) {
            const std::size_t o = (r * blocks + k) * ggml::q8_0::block_bytes;
            b[o]     = std::byte(0x00);   // binary16 0.5 = 0x3800
            b[o + 1] = std::byte(0x38);
            for (std::size_t t = 0; t < 32; ++t)
                b[o + 2 + t] = std::byte(static_cast<unsigned char>(static_cast<signed char>(int((r * 7 + t + k) % 9) - 4)));
        }
    return b;
}

float weight(std::size_t r, std::size_t j) { return 0.5f * float(int((r * 7 + j % 32 + j / 32) % 9) - 4); }

} // namespace

TEST_CASE("gather_rows decodes row tokens[i] of the table into Y(i, :) (#1137)", "[block_gather][1137]") {
    const std::size_t rows = 6, blocks = 2, cols = blocks * 32;
    const auto bytes = q8_rows(rows, blocks);
    const mat::block_matrix_view<ggml::q8_0> V(rows, cols, bytes);
    const std::vector<std::uint32_t> tokens = {3, 0, 5, 3};

    SECTION("a view into a zero-based float matrix") {
        mat::dense2D<float> Y(tokens.size(), cols);
        gather_rows(V, tokens, Y);
        for (std::size_t i = 0; i < tokens.size(); ++i)
            for (std::size_t j = 0; j < cols; ++j) CHECK(Y(i, j) == weight(tokens[i], j));
    }
    SECTION("a host block_matrix into a one-based column-major double matrix") {
        const mat::block_matrix<ggml::q8_0> W(V);
        mat::dense2D<double, mat::parameters<tag::col_major, mtl::detail::f_index>> Y(tokens.size(), cols);
        gather_rows(W, tokens, Y);
        for (std::size_t i = 0; i < tokens.size(); ++i)
            for (std::size_t j = 0; j < cols; ++j) CHECK(Y(i + 1, j + 1) == double(weight(tokens[i], j)));
    }
    SECTION("no tokens") {
        mat::dense2D<float> E(0, cols);
        gather_rows(V, std::vector<std::uint32_t>{}, E);
    }
    SECTION("wrong sizes, and a token past the table, before anything is written") {
        mat::dense2D<float> wrong_rows(3, cols), wrong_cols(4, cols + 32), Y(2, cols);
        for (std::size_t i = 0; i < 2; ++i)
            for (std::size_t j = 0; j < cols; ++j) Y(i, j) = 7.0f;
        CHECK_THROWS_AS(gather_rows(V, tokens, wrong_rows), std::invalid_argument);
        CHECK_THROWS_AS(gather_rows(V, tokens, wrong_cols), std::invalid_argument);
        const std::vector<std::uint32_t> past = {1, 6};
        CHECK_THROWS_AS(gather_rows(V, past, Y), std::out_of_range);
        CHECK(Y(0, 0) == 7.0f);
    }
}

TEST_CASE("gather_rows into a Y over the view's own bytes goes through a temporary (#1137)", "[block_gather][1137]") {
    // A buffer that holds the table's bytes and, after them, room for Y: the
    // view covers all of it, so Y lies inside the bytes it decodes. Row 1 of
    // Y is written before row 0 of the table would be read again.
    const std::size_t rows = 4, cols = 32;
    const auto table = q8_rows(rows, 1);
    const std::size_t ybytes = 2 * cols * sizeof(float);
    const std::size_t extra_rows = (ybytes + ggml::q8_0::block_bytes - 1) / ggml::q8_0::block_bytes;
    alignas(float) static unsigned char buf[(4 + 8) * 34 + 64];
    std::memcpy(buf, table.data(), table.size());
    const std::size_t all_rows = rows + extra_rows;
    const mat::block_matrix_view<ggml::q8_0> V(all_rows, cols, std::span<const std::byte>(
                                                                    reinterpret_cast<const std::byte*>(buf),
                                                                    all_rows * ggml::q8_0::block_bytes));
    // Y over the first rows of the table itself.
    mat::dense2D<float> Y(2, cols, reinterpret_cast<float*>(buf));
    const std::vector<std::uint32_t> tokens = {2, 0};
    gather_rows(V, tokens, Y);
    for (std::size_t j = 0; j < cols; ++j) {
        CHECK(Y(0, j) == weight(2, j));
        CHECK(Y(1, j) == weight(0, j));
    }
}

TEST_CASE("gather_rows into a Y over the tokens reads every token first (#1137)", "[block_gather][1137]") {
    // A q8_0 table whose row r holds the constant r + 1 (d = 1), and a
    // dense2D<std::uint32_t> Y whose first elements are the tokens {2, 0}:
    // row 0 of Y (all 3s) written over tokens[1] would make the second
    // token read row 3 (all 4s) instead of row 0 (all 1s).
    const std::size_t rows = 4, cols = 32;
    std::vector<std::byte> bytes(rows * ggml::q8_0::block_bytes);
    for (std::size_t r = 0; r < rows; ++r) {
        const std::size_t o = r * ggml::q8_0::block_bytes;
        bytes[o]     = std::byte(0x00);   // binary16 1.0 = 0x3c00
        bytes[o + 1] = std::byte(0x3c);
        for (std::size_t t = 0; t < 32; ++t) bytes[o + 2 + t] = std::byte(static_cast<unsigned char>(r + 1));
    }
    const mat::block_matrix_view<ggml::q8_0> V(rows, cols, bytes);
    std::vector<std::uint32_t> buf(2 * cols, 0);
    buf[0] = 2;
    buf[1] = 0;
    const std::span<const std::uint32_t> tokens(buf.data(), 2);
    mat::dense2D<std::uint32_t> Y(2, cols, buf.data());
    gather_rows(V, tokens, Y);
    for (std::size_t j = 0; j < cols; ++j) {
        CHECK(Y(0, j) == 3u);
        CHECK(Y(1, j) == 1u);
    }
}
