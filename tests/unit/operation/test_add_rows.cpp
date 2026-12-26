// add_rows(X, T, Y) on the host (#1148): Y(i, :) = X(i, :) + T(i, :), the
// learned position embeddings of a vision encoder. A dense table of more
// rows than X, in both orientations, one-based and mixed value types; a
// block-quantized table against block_matrix_view::decode_row; Y = X; a Y
// over the table's or X's storage; an expression X; and the shape checks.
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <mtl/mtl.hpp>

using namespace mtl;

namespace {

// Exact in float: x(i, j) = i + j / 8, t(i, j) = 100 i - j.
float xe(std::size_t i, std::size_t j) { return float(i) + float(j) / 8.0f; }
float te(std::size_t i, std::size_t j) { return 100.0f * float(i) - float(j); }

template <typename M>
void fill(M& A, float (*f)(std::size_t, std::size_t)) {
    for (std::size_t i = 0; i < std::size_t(A.num_rows()); ++i)
        for (std::size_t j = 0; j < std::size_t(A.num_cols()); ++j) A(i, j) = f(i, j);
}

template <typename M>
bool sums(const M& Y, std::size_t base = 0) {
    for (std::size_t i = 0; i < std::size_t(Y.num_rows()); ++i)
        for (std::size_t j = 0; j < std::size_t(Y.num_cols()); ++j)
            if (Y(i + base, j + base) != xe(i, j) + te(i, j)) return false;
    return true;
}

// q8_0 rows whose weights are small integers times d = 0.5.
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

template <typename M, typename S>
bool decoded_sums(const M& Y, const mat::block_matrix_view<S>& V) {
    std::vector<float> row(V.num_cols());
    for (std::size_t i = 0; i < std::size_t(Y.num_rows()); ++i) {
        V.decode_row(i, row.data());
        for (std::size_t j = 0; j < row.size(); ++j)
            if (Y(i, j) != xe(i, j) + row[j]) return false;
    }
    return true;
}

} // namespace

TEST_CASE("add_rows adds row i of the table to row i of X (#1148)", "[add_rows][1148]") {
    // A table of 9 rows for 5 patches: only its first 5 rows are read.
    mat::dense2D<float> X(5, 7), T(9, 7), Y(5, 7);
    fill(X, xe);
    fill(T, te);
    add_rows(X, T, Y);
    CHECK(sums(Y));
    // Column-major operands, and a double result.
    mat::dense2D<float, mat::parameters<tag::col_major>> Xc(5, 7), Tc(6, 7);
    fill(Xc, xe);
    fill(Tc, te);
    mat::dense2D<double, mat::parameters<tag::col_major>> Yc(5, 7);
    add_rows(Xc, Tc, Yc);
    CHECK(sums(Yc));
    // One-based.
    using one = mat::parameters<tag::row_major, detail::f_index>;
    mat::dense2D<float, one> X1(5, 7), T1(5, 7), Y1(5, 7);
    for (std::size_t i = 0; i < 5; ++i)
        for (std::size_t j = 0; j < 7; ++j) {
            X1(i + 1, j + 1) = xe(i, j);
            T1(i + 1, j + 1) = te(i, j);
        }
    add_rows(X1, T1, Y1);
    CHECK(sums(Y1, 1));
}

TEST_CASE("add_rows in place, and a Y over the table's or X's storage (#1148)", "[add_rows][1148]") {
    mat::dense2D<float> X(4, 6), T(4, 6);
    fill(X, xe);
    fill(T, te);
    add_rows(X, T, X);   // Y = X: each entry read before it is written
    CHECK(sums(X));
    fill(X, xe);
    add_rows(X, T, T);   // Y = T, likewise
    CHECK(sums(T));
    fill(T, te);
    mat::dense2D<float> B(4, 6);
    fill(B, xe);
    add_rows(B, B, B);   // Y = X = T: each entry twice itself
    bool doubled = true;
    for (std::size_t i = 0; i < 4; ++i)
        for (std::size_t j = 0; j < 6; ++j)
            if (B(i, j) != 2.0f * xe(i, j)) doubled = false;
    CHECK(doubled);
    // A column-major Y over the row-major table's buffer: written in place,
    // Y(1, 0) (the table's second element) would change T(0, 1) before it
    // is read.
    fill(X, xe);
    mat::dense2D<float, mat::parameters<tag::col_major>> Y(4, 6, T.data());
    add_rows(X, T, Y);
    CHECK(sums(Y));
    // The same over X's buffer.
    fill(T, te);
    mat::dense2D<float, mat::parameters<tag::col_major>> Z(4, 6, X.data());
    add_rows(X, T, Z);
    CHECK(sums(Z));
}

TEST_CASE("add_rows of an expression over Y's own storage goes through a temporary (#1148)", "[add_rows][1148]") {
    // X = A + A reads A each time an entry is asked for, and Y is A,
    // column-major over its row-major buffer.
    mat::dense2D<float> A(2, 3), T(2, 3);
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 3; ++j) {
            A(i, j) = xe(i, j) / 2.0f;
            T(i, j) = te(i, j);
        }
    mat::dense2D<float, mat::parameters<tag::col_major>> Y(2, 3, A.data());
    add_rows(A + A, T, Y);
    CHECK(sums(Y));
}

// A writable adapter that shows no storage: Y(i, j) is A(j, i). Over a
// square A, written in place, Y(0, 1) = A(1, 0) would change X(1, 0) before
// row 1 reads it.
struct transposing {
    using value_type = float;
    using size_type  = std::size_t;
    mat::dense2D<float>* A;
    size_type num_rows() const { return A->num_cols(); }
    size_type num_cols() const { return A->num_rows(); }
    size_type size() const { return A->size(); }
    float operator()(size_type i, size_type j) const { return (*A)(j, i); }
    float& operator()(size_type i, size_type j) { return (*A)(j, i); }
};

TEST_CASE("add_rows into a Y that shows no storage goes through a temporary (#1148)", "[add_rows][1148]") {
    mat::dense2D<float> X(3, 3), T(3, 3);
    fill(X, xe);
    fill(T, te);
    transposing Y{&X};
    add_rows(X, T, Y);
    CHECK(sums(Y));
    // The same with a block table: a square 32 x 32 X, one Q8_0 block a row.
    mat::dense2D<float> W(32, 32);
    fill(W, xe);
    const auto bytes = q8_rows(32, 1);
    const mat::block_matrix_view<ggml::q8_0> V(32, 32, bytes);
    transposing Z{&W};
    add_rows(W, V, Z);
    CHECK(decoded_sums(Z, V));
}

TEST_CASE("add_rows into a Y over a host block_matrix's own bytes goes through a temporary (#1148)",
          "[add_rows][1148]") {
    // 2 x 64 floats (512 bytes) over the 8 rows of a 64-column Q8_0 table
    // (544 bytes): written in place, row 0 of Y would overwrite the table's
    // rows 0 .. 7 before row 1 is decoded.
    const std::size_t rows = 8, blocks = 2, cols = blocks * 32;
    const auto bytes = q8_rows(rows, blocks);
    const mat::block_matrix_view<ggml::q8_0> V(rows, cols, bytes);
    mat::block_matrix<ggml::q8_0> W(V);
    mat::dense2D<float> X(2, cols);
    fill(X, xe);
    auto* over = reinterpret_cast<float*>(const_cast<unsigned char*>(W.bytes().data()));
    mat::dense2D<float> Y(2, cols, over);
    add_rows(X, W, Y);
    CHECK(decoded_sums(Y, V));
}

TEST_CASE("add_rows with a block-quantized table decodes each row (#1148)", "[add_rows][1148]") {
    const std::size_t rows = 6, blocks = 2, cols = blocks * 32;
    const auto bytes = q8_rows(rows, blocks);
    const mat::block_matrix_view<ggml::q8_0> V(rows, cols, bytes);
    mat::dense2D<float> X(4, cols), Y(4, cols);
    fill(X, xe);
    add_rows(X, V, Y);
    CHECK(decoded_sums(Y, V));
    // A block_matrix in host memory, into X itself, column-major.
    const mat::block_matrix<ggml::q8_0> W(V);
    mat::dense2D<float, mat::parameters<tag::col_major>> Xc(4, cols);
    fill(Xc, xe);
    add_rows(Xc, W, Xc);
    CHECK(decoded_sums(Xc, V));
}

TEST_CASE("add_rows refuses a short or narrow table, or a wrong Y (#1148)", "[add_rows][1148]") {
    mat::dense2D<float> X(4, 3), T(4, 3), Y(4, 3);
    mat::dense2D<float> shorter(3, 3), narrow(4, 2), wrong(4, 4);
    CHECK_THROWS_AS(add_rows(X, shorter, Y), std::invalid_argument);
    CHECK_THROWS_AS(add_rows(X, narrow, Y), std::invalid_argument);
    CHECK_THROWS_AS(add_rows(X, T, wrong), std::invalid_argument);
    const auto bytes = q8_rows(3, 1);
    const mat::block_matrix_view<ggml::q8_0> V(3, 32, bytes);
    mat::dense2D<float> X4(4, 32), Y4(4, 32);
    CHECK_THROWS_AS(add_rows(X4, V, Y4), std::invalid_argument);   // 3 table rows for 4
    // No rows: nothing to add, the shapes still checked.
    mat::dense2D<float> E(0, 3), TE(0, 3), YE(0, 3);
    add_rows(E, TE, YE);
    CHECK(YE.num_rows() == 0);
}
