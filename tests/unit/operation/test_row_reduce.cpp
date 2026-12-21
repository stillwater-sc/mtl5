// row_max, row_sum and row_sum_squares on the host (#1123): the reductions the
// device kernels are checked against (tests/unit/device/row_reduce_cases.hpp).
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <stdexcept>

#include <mtl/mtl.hpp>

using namespace mtl;

namespace {

template <typename Orientation>
mat::dense2D<double, mat::parameters<Orientation>> sample() {
    mat::dense2D<double, mat::parameters<Orientation>> A(3, 4);
    const double v[3][4] = {{1, -2, 3, 0.5}, {-4, -1, -7, -2}, {0, 0, 0, 0}};
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 4; ++j) A(i, j) = v[i][j];
    return A;
}

template <typename Orientation>
void check_sample() {
    const auto A = sample<Orientation>();
    vec::dense_vector<double> r(3);
    row_max(A, r);
    CHECK(r[0] == 3.0);
    CHECK(r[1] == -1.0);
    CHECK(r[2] == 0.0);
    row_sum(A, r);
    CHECK(r[0] == 2.5);
    CHECK(r[1] == -14.0);
    CHECK(r[2] == 0.0);
    row_sum_squares(A, r);
    CHECK(r[0] == 14.25);
    CHECK(r[1] == 70.0);
    CHECK(r[2] == 0.0);
}

} // namespace

TEST_CASE("row reductions: maximum, sum and sum of squares of each row", "[row_reduce][1123]") {
    check_sample<tag::row_major>();
    check_sample<tag::col_major>();
}

TEST_CASE("row reductions: a NaN makes its row's maximum NaN wherever it is", "[row_reduce][1123]") {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (std::size_t at = 0; at < 3; ++at) {
        mat::dense2D<double> A(1, 3);
        A(0, 0) = 1.0;
        A(0, 1) = 5.0;
        A(0, 2) = 2.0;
        A(0, at) = nan;
        vec::dense_vector<double> r(1);
        row_max(A, r);
        INFO("NaN at column " << at);
        CHECK(std::isnan(r[0]));
    }
}

TEST_CASE("row reductions: the maximum of a row of -inf is -inf", "[row_reduce][1123]") {
    const double inf = std::numeric_limits<double>::infinity();
    mat::dense2D<double> A(1, 2);
    A(0, 0) = -inf;
    A(0, 1) = -inf;
    vec::dense_vector<double> r(1);
    row_max(A, r);
    CHECK(r[0] == -inf);
}

TEST_CASE("row reductions: rows without columns", "[row_reduce][1123]") {
    mat::dense2D<double> A(2, 0);
    vec::dense_vector<double> r(2);
    r[0] = r[1] = 7.0;
    row_sum(A, r);
    CHECK(r[0] == 0.0);
    CHECK(r[1] == 0.0);
    r[0] = 7.0;
    row_sum_squares(A, r);
    CHECK(r[0] == 0.0);
    CHECK_THROWS_AS(row_max(A, r), std::invalid_argument);
    // No rows: nothing to reduce, and nothing to refuse.
    mat::dense2D<double> E(0, 0);
    vec::dense_vector<double> e(0);
    row_max(E, e);
}

TEST_CASE("row reductions: a result of the wrong size is refused", "[row_reduce][1123]") {
    mat::dense2D<double> A(3, 2);
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 2; ++j) A(i, j) = 1.0;
    vec::dense_vector<double> r(2);
    CHECK_THROWS_AS(row_max(A, r), std::invalid_argument);
    CHECK_THROWS_AS(row_sum(A, r), std::invalid_argument);
    CHECK_THROWS_AS(row_sum_squares(A, r), std::invalid_argument);
}

TEST_CASE("row reductions: the accumulator rounds each row once", "[row_reduce][1123]") {
    // 1 + 2^-24 + 2^-24 in float: each step rounds back to 1 in float, but a
    // double accumulator keeps both halves and rounds 1 + 2^-23 once.
    mat::dense2D<float> A(1, 3);
    A(0, 0) = 1.0f;
    A(0, 1) = std::ldexp(1.0f, -24);
    A(0, 2) = std::ldexp(1.0f, -24);
    vec::dense_vector<float> r(1);
    row_sum(A, r);
    CHECK(r[0] == 1.0f);
    row_sum<double>(A, r);
    CHECK(r[0] == 1.0f + std::ldexp(1.0f, -23));
}

TEST_CASE("row reductions: a result over the matrix's own storage", "[row_reduce][1123]") {
    // r is A's first column: reduced through a temporary, so every row sees A
    // as it was.
    mat::dense2D<double, mat::parameters<tag::col_major>> A(3, 2);
    A(0, 0) = 1; A(0, 1) = 10;
    A(1, 0) = 2; A(1, 1) = 20;
    A(2, 0) = 3; A(2, 1) = 30;
    vec::dense_vector<double> r(3, A.data());
    row_sum(A, r);
    CHECK(A(0, 0) == 11.0);
    CHECK(A(1, 0) == 22.0);
    CHECK(A(2, 0) == 33.0);
}

TEST_CASE("row reductions: the sums of a complex matrix, which has no ordering", "[row_reduce][1123]") {
    // row_max needs an ordering; the sums must not instantiate it.
    using C = std::complex<double>;
    mat::dense2D<C> A(1, 2);
    A(0, 0) = C(1, 2);
    A(0, 1) = C(3, -1);
    vec::dense_vector<C> r(1);
    row_sum(A, r);
    CHECK(r[0] == C(4, 1));
    row_sum_squares(A, r);   // (1+2i)^2 + (3-i)^2 = (-3+4i) + (8-6i)
    CHECK(r[0] == C(5, -2));
}

TEST_CASE("row reductions: a strided result over the matrix's own storage", "[row_reduce][1123]") {
    // r is A's second column of a row-major 3 x 2 matrix, a stride-2 view:
    // reduced through an owning temporary, since a view has no size
    // constructor.
    mat::dense2D<double> A(3, 2);
    A(0, 0) = 1; A(0, 1) = 10;
    A(1, 0) = 2; A(1, 1) = 20;
    A(2, 0) = 3; A(2, 1) = 30;
    vec::strided_vector_ref<double> r(A.data() + 1, 3, 2);
    row_sum(A, r);
    CHECK(A(0, 1) == 11.0);
    CHECK(A(1, 1) == 22.0);
    CHECK(A(2, 1) == 33.0);
}

TEST_CASE("row reductions: a one-based matrix (f_index)", "[row_reduce][1123]") {
    // Element access counts from 1; r stays zero-based.
    using P = mat::parameters<tag::row_major, mtl::detail::f_index>;
    mat::dense2D<double, P> A(2, 3);
    A(1, 1) = 1; A(1, 2) = 5; A(1, 3) = 2;
    A(2, 1) = -1; A(2, 2) = -3; A(2, 3) = -2;
    vec::dense_vector<double> r(2);
    row_max(A, r);
    CHECK(r[0] == 5.0);
    CHECK(r[1] == -1.0);
    row_sum(A, r);
    CHECK(r[0] == 8.0);
    CHECK(r[1] == -6.0);
    row_sum_squares(A, r);
    CHECK(r[0] == 30.0);
    CHECK(r[1] == 14.0);
}

TEST_CASE("row reductions: the transpose of a one-based matrix", "[row_reduce][1123]") {
    // trans(A) has no index type of its own: it passes its indices to A,
    // which counts from 1.
    using P = mat::parameters<tag::row_major, mtl::detail::f_index>;
    mat::dense2D<double, P> A(3, 2);
    A(1, 1) = 1; A(1, 2) = -1;
    A(2, 1) = 5; A(2, 2) = -3;
    A(3, 1) = 2; A(3, 2) = -2;
    vec::dense_vector<double> r(2);
    row_max(trans(A), r);
    CHECK(r[0] == 5.0);
    CHECK(r[1] == -1.0);
    row_sum(trans(A), r);
    CHECK(r[0] == 8.0);
    CHECK(r[1] == -6.0);
    row_sum_squares(trans(A), r);
    CHECK(r[0] == 30.0);
    CHECK(r[1] == 14.0);
}
