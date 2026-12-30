// pixel_shuffle(X, grid_w, s, Y) on the host (#1148): the patch merge of
// llama.cpp's vision encoders, checked element by element against its
// definition; both orientations, one-based and mixed value types; a Y over
// X's own storage; and the shape checks.
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <stdexcept>

#include <mtl/mtl.hpp>

using namespace mtl;

namespace {

// Entry (p, j) of patch p: distinct for every (p, j), so a misplaced copy
// shows.
float entry(std::size_t p, std::size_t j) { return float(p) * 1000.0f + float(j); }

template <typename M>
void fill_patches(M& X) {
    for (std::size_t p = 0; p < std::size_t(X.num_rows()); ++p)
        for (std::size_t j = 0; j < std::size_t(X.num_cols()); ++j) X(p, j) = entry(p, j);
}

// Y(bx + bw by, (dy s + dx) n + j) = patch (bx s + dx) + grid_w (by s + dy),
// column j: synapse's pixel_shuffle, written out once more.
template <typename M>
bool merged(const M& Y, std::size_t grid_w, std::size_t grid_h, std::size_t s, std::size_t n,
            std::size_t base = 0) {
    const std::size_t bw = grid_w / s;
    for (std::size_t by = 0; by < grid_h / s; ++by)
        for (std::size_t bx = 0; bx < bw; ++bx)
            for (std::size_t dy = 0; dy < s; ++dy)
                for (std::size_t dx = 0; dx < s; ++dx)
                    for (std::size_t j = 0; j < n; ++j) {
                        const std::size_t p = (bx * s + dx) + grid_w * (by * s + dy);
                        if (Y(bx + bw * by + base, (dy * s + dx) * n + j + base) != entry(p, j)) return false;
                    }
    return true;
}

} // namespace

TEST_CASE("pixel_shuffle merges each s x s block of patches into one row (#1148)", "[pixel_shuffle][1148]") {
    for (const std::size_t s : {1u, 2u, 3u}) {
        const std::size_t grid_w = 2 * s, grid_h = 3 * s, n = 5;
        INFO("s " << s);
        mat::dense2D<float> X(grid_w * grid_h, n);
        fill_patches(X);
        mat::dense2D<float> Y(grid_w * grid_h / (s * s), n * s * s);
        pixel_shuffle(X, grid_w, s, Y);
        CHECK(merged(Y, grid_w, grid_h, s, n));
        // Column-major on either side, and a float to double copy.
        mat::dense2D<float, mat::parameters<tag::col_major>> Xc(X.num_rows(), n);
        fill_patches(Xc);
        mat::dense2D<double, mat::parameters<tag::col_major>> Yc(Y.num_rows(), Y.num_cols());
        pixel_shuffle(Xc, grid_w, s, Yc);
        CHECK(merged(Yc, grid_w, grid_h, s, n));
    }
}

TEST_CASE("pixel_shuffle: a 2 x 2 merge by hand (#1148)", "[pixel_shuffle][1148]") {
    // A 2 x 2 grid of one-column patches: rows 0 1 / 2 3 become one row 0 1 2 3.
    // A 4 x 2 grid: two blocks side by side, (0 1 4 5) and (2 3 6 7).
    mat::dense2D<float> X(8, 1);
    for (std::size_t p = 0; p < 8; ++p) X(p, 0) = float(p);
    mat::dense2D<float> Y(2, 4);
    pixel_shuffle(X, 4, 2, Y);
    const float want[2][4] = {{0, 1, 4, 5}, {2, 3, 6, 7}};
    for (std::size_t r = 0; r < 2; ++r)
        for (std::size_t c = 0; c < 4; ++c) CHECK(Y(r, c) == want[r][c]);
}

TEST_CASE("pixel_shuffle into one-based matrices (#1148)", "[pixel_shuffle][1148]") {
    using one = mat::parameters<tag::row_major, detail::f_index>;
    const std::size_t grid_w = 4, grid_h = 2, s = 2, n = 3;
    mat::dense2D<float, one> X(grid_w * grid_h, n);
    for (std::size_t p = 0; p < grid_w * grid_h; ++p)
        for (std::size_t j = 0; j < n; ++j) X(p + 1, j + 1) = entry(p, j);
    mat::dense2D<float, one> Y(2, 12);
    pixel_shuffle(X, grid_w, s, Y);
    CHECK(merged(Y, grid_w, grid_h, s, n, 1));
}

TEST_CASE("pixel_shuffle into a Y over X's own storage goes through a temporary (#1148)", "[pixel_shuffle][1148]") {
    // X and Y hold the same number of elements: Y over X's buffer, as a
    // caller reusing one activation buffer would make it. Written in place,
    // row 0 of Y would overwrite patches 1 .. s^2 - 1 before they are read.
    const std::size_t grid_w = 4, grid_h = 4, s = 2, n = 6;
    mat::dense2D<float> X(grid_w * grid_h, n);
    fill_patches(X);
    mat::dense2D<float> Y(grid_w * grid_h / 4, n * 4, X.data());
    pixel_shuffle(X, grid_w, s, Y);
    CHECK(merged(Y, grid_w, grid_h, s, n));
}

TEST_CASE("pixel_shuffle of an expression over Y's own storage goes through a temporary (#1148)", "[pixel_shuffle][1148]") {
    // X = A + A reads A each time an element is asked for, and Y is over A's
    // buffer: written in place, row 0 of Y (A(0..3) doubled) would change
    // A(2) and A(3) before row 1 reads them. The expression shows no storage,
    // so it is taken as overlapping.
    mat::dense2D<float> A(8, 1);
    for (std::size_t p = 0; p < 8; ++p) A(p, 0) = float(p + 1);
    mat::dense2D<float> Y(2, 4, A.data());
    pixel_shuffle(A + A, 4, 2, Y);
    const float want[2][4] = {{2, 4, 10, 12}, {6, 8, 14, 16}};
    for (std::size_t r = 0; r < 2; ++r)
        for (std::size_t c = 0; c < 4; ++c) CHECK(Y(r, c) == want[r][c]);
}

// A writable adapter that shows no storage: a rows x cols row-major matrix
// over a float buffer, as a caller reshaping one activation buffer would
// make it without a dense2D.
struct reshaped {
    using value_type = float;
    using size_type  = std::size_t;
    float* p;
    size_type rows, cols;
    size_type num_rows() const { return rows; }
    size_type num_cols() const { return cols; }
    size_type size() const { return rows * cols; }
    float operator()(size_type i, size_type j) const { return p[i * cols + j]; }
    float& operator()(size_type i, size_type j) { return p[i * cols + j]; }
};

TEST_CASE("pixel_shuffle into a Y that shows no storage goes through a temporary (#1190)", "[pixel_shuffle][1190]") {
    // Y over X's buffer, seen only through the adapter: written in place, row
    // 0 of Y (patches 0 1 4 5) would overwrite patches 2 and 3 before row 1
    // reads them.
    mat::dense2D<float> X(8, 1);
    for (std::size_t p = 0; p < 8; ++p) X(p, 0) = float(p);
    reshaped Y{X.data(), 2, 4};
    pixel_shuffle(X, 4, 2, Y);
    const float want[2][4] = {{0, 1, 4, 5}, {2, 3, 6, 7}};
    for (std::size_t r = 0; r < 2; ++r)
        for (std::size_t c = 0; c < 4; ++c) CHECK(Y(r, c) == want[r][c]);
}

TEST_CASE("pixel_shuffle refuses a grid not made of s x s blocks, or a wrong Y (#1148)", "[pixel_shuffle][1148]") {
    mat::dense2D<float> X(12, 2), Y(3, 8);   // a 4 x 3 grid
    CHECK_THROWS_AS(pixel_shuffle(X, 4, 2, Y), std::invalid_argument);   // grid_h 3 is odd
    CHECK_THROWS_AS(pixel_shuffle(X, 5, 1, Y), std::invalid_argument);   // 5 does not divide 12
    CHECK_THROWS_AS(pixel_shuffle(X, 0, 1, Y), std::invalid_argument);
    CHECK_THROWS_AS(pixel_shuffle(X, 4, 0, Y), std::invalid_argument);
    mat::dense2D<float> X2(16, 2), wrong(4, 7), right(4, 8);
    CHECK_THROWS_AS(pixel_shuffle(X2, 4, 2, wrong), std::invalid_argument);
    pixel_shuffle(X2, 4, 2, right);
    // An s whose square wraps in std::size_t: refused, not a division by
    // zero, though an empty grid s wide passes every other check.
    if constexpr (sizeof(std::size_t) >= 8) {
        const std::size_t big = std::size_t(1) << 32;
        mat::dense2D<float> Z(0, 0);
        CHECK_THROWS_AS(pixel_shuffle(Z, big, big, Z), std::invalid_argument);
    }
    // No columns: nothing to copy, the shapes still checked.
    mat::dense2D<float> E(16, 0), E4(4, 0);
    pixel_shuffle(E, 4, 2, E4);
    CHECK(E4.num_rows() == 4);
}
