// row_softmax on the host (#1120): the softmax of each row, in place and out
// of place, with and without a causal mask.
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include <mtl/mtl.hpp>

using namespace mtl;

// Integer matrices are refused at compile time: their softmax would truncate.
template <typename MX, typename MY>
concept softmax_compiles = requires(const MX& X, MY& Y) { row_softmax(X, Y); };
static_assert(softmax_compiles<mat::dense2D<double>, mat::dense2D<double>>);
static_assert(!softmax_compiles<mat::dense2D<int>, mat::dense2D<double>>);
static_assert(!softmax_compiles<mat::dense2D<double>, mat::dense2D<int>>);

namespace {

// The softmax of x[0..k) as the formula gives it, in long double.
std::vector<double> reference(const std::vector<double>& x, std::size_t k) {
    long double mx = x[0];
    for (std::size_t j = 1; j < k; ++j) mx = std::max<long double>(mx, x[j]);
    long double s = 0;
    for (std::size_t j = 0; j < k; ++j) s += std::exp(static_cast<long double>(x[j]) - mx);
    std::vector<double> y(x.size(), 0.0);
    for (std::size_t j = 0; j < k; ++j) y[j] = static_cast<double>(std::exp(static_cast<long double>(x[j]) - mx) / s);
    return y;
}

mat::dense2D<double> sample(std::size_t m, std::size_t n) {
    mat::dense2D<double> X(m, n);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) X(i, j) = 0.25 * double(int((i * 7 + j * 3) % 11) - 5);
    return X;
}

bool near(double got, double want) { return std::abs(got - want) <= 1e-14 * std::max(1.0, std::abs(want)); }

} // namespace

TEST_CASE("row_softmax: each row against the formula", "[row_softmax][1120]") {
    const auto X = sample(4, 9);
    mat::dense2D<double> Y(4, 9);
    row_softmax(X, Y);
    for (std::size_t i = 0; i < 4; ++i) {
        std::vector<double> x(9);
        for (std::size_t j = 0; j < 9; ++j) x[j] = X(i, j);
        const auto want = reference(x, 9);
        double sum = 0;
        for (std::size_t j = 0; j < 9; ++j) {
            INFO("(" << i << ", " << j << ")");
            CHECK(near(Y(i, j), want[j]));
            sum += Y(i, j);
        }
        CHECK(std::abs(sum - 1.0) <= 1e-14);
    }
}

TEST_CASE("row_softmax: large entries do not overflow", "[row_softmax][1120]") {
    // exp(1000) overflows; with the row maximum subtracted it is exp(0).
    mat::dense2D<double> X = {{1000.0, 999.0, 998.0}, {-1000.0, -1001.0, -1002.0}};
    mat::dense2D<double> Y(2, 3);
    row_softmax(X, Y);
    const auto want = reference({0.0, -1.0, -2.0}, 3);
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 3; ++j) CHECK(near(Y(i, j), want[j]));
}

TEST_CASE("row_softmax: in place equals out of place", "[row_softmax][1120]") {
    const auto X = sample(5, 17);
    mat::dense2D<double> Y(5, 17);
    row_softmax(X, Y);
    auto Z = X;
    row_softmax(Z, Z);
    bool same = true;
    for (std::size_t i = 0; i < 5; ++i)
        for (std::size_t j = 0; j < 17; ++j) same = same && Z(i, j) == Y(i, j);
    CHECK(same);
}

TEST_CASE("row_softmax: a result over part of the input's storage goes through a temporary", "[row_softmax][1120]") {
    // X is rows 0-1 of a 3 x 3 buffer and Y rows 1-2: Y's row 0 is X's row 1,
    // which X's row 1 softmax must still read after row 0's is written.
    std::vector<double> buf = {1, 2, 3, 4, 6, 8, 0, 0, 0};
    mat::dense2D<double> X(2, 3, buf.data());
    mat::dense2D<double> Y(2, 3, buf.data() + 3);
    row_softmax(X, Y);
    const auto r0 = reference({1, 2, 3}, 3), r1 = reference({4, 6, 8}, 3);
    for (std::size_t j = 0; j < 3; ++j) {
        CHECK(near(buf[3 + j], r0[j]));
        CHECK(near(buf[6 + j], r1[j]));
    }
}

TEST_CASE("row_softmax: a causal mask", "[row_softmax][1120]") {
    const std::size_t m = 6, n = 6;
    const auto X = sample(m, n);
    for (const std::size_t offset : {std::size_t(0), std::size_t(2), std::size_t(5), std::size_t(6), std::size_t(1000),
                                     std::numeric_limits<std::size_t>::max()}) {
        INFO("offset " << offset);
        mat::dense2D<double> Y(m, n);
        row_softmax(X, Y, causal{offset});
        for (std::size_t i = 0; i < m; ++i) {
            const std::size_t k = offset >= n ? n : std::min(n, i + offset + 1);
            std::vector<double> x(n);
            for (std::size_t j = 0; j < n; ++j) x[j] = X(i, j);
            const auto want = reference(x, k);
            for (std::size_t j = 0; j < n; ++j) {
                INFO("(" << i << ", " << j << ")");
                if (j < k)
                    CHECK(near(Y(i, j), want[j]));
                else
                    CHECK(Y(i, j) == 0.0);
            }
        }
    }
    // offset 0 on a square matrix: row 0 is all on its first column.
    mat::dense2D<double> Y(m, n);
    row_softmax(X, Y, causal{});
    CHECK(Y(0, 0) == 1.0);
    // In place under the mask.
    auto Z = X;
    row_softmax(Z, Z, causal{2});
    row_softmax(X, Y, causal{2});
    bool same = true;
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) same = same && Z(i, j) == Y(i, j);
    CHECK(same);
}

TEST_CASE("row_softmax: special values", "[row_softmax][1120]") {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    mat::dense2D<double> X = {{1.0, nan, 2.0}, {-inf, 0.0, 0.0}, {-inf, -inf, -inf}, {inf, 0.0, 1.0}, {1.0, 2.0, nan}};
    mat::dense2D<double> Y(5, 3);
    row_softmax(X, Y);
    for (std::size_t j = 0; j < 3; ++j) CHECK(std::isnan(Y(0, j)));   // a NaN: the whole row
    CHECK(Y(1, 0) == 0.0);                                             // -inf: probability 0
    CHECK(Y(1, 1) == 0.5);
    for (std::size_t j = 0; j < 3; ++j) CHECK(std::isnan(Y(2, j)));    // all -inf: -inf - -inf
    CHECK(std::isnan(Y(3, 0)));                                        // +inf: inf - inf
    // A NaN in a masked-out column does not reach the row: under causal{1},
    // row 0 keeps columns 0 and 1.
    mat::dense2D<double> W = {{1.0, 2.0, nan}};
    mat::dense2D<double> Z(1, 3);
    row_softmax(W, Z, causal{1});
    CHECK(near(Z(0, 0), reference({1.0, 2.0, 0.0}, 2)[0]));
    CHECK(near(Z(0, 1), reference({1.0, 2.0, 0.0}, 2)[1]));
    CHECK(Z(0, 2) == 0.0);
}

TEST_CASE("row_softmax: float, column-major and one-based operands", "[row_softmax][1120]") {
    const auto X = sample(3, 7);
    mat::dense2D<double> want(3, 7);
    row_softmax(X, want);

    mat::dense2D<float> F(3, 7);
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 7; ++j) F(i, j) = static_cast<float>(X(i, j));
    mat::dense2D<float> G(3, 7);
    row_softmax(F, G);

    mat::dense2D<double, mat::parameters<tag::col_major>> C(3, 7);
    row_softmax(X, C);

    using P1 = mat::parameters<tag::row_major, mtl::detail::f_index>;
    mat::dense2D<double, P1> O(3, 7), Q(3, 7);
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 7; ++j) O(i + 1, j + 1) = X(i, j);
    row_softmax(O, Q);

    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 7; ++j) {
            INFO("(" << i << ", " << j << ")");
            CHECK(std::abs(G(i, j) - want(i, j)) <= 1e-6);
            CHECK(C(i, j) == want(i, j));
            CHECK(Q(i + 1, j + 1) == want(i, j));
        }
}

TEST_CASE("row_softmax: a float row longer than 2^24", "[row_softmax][1120]") {
    // 2^25 zeros: each exponential is 1, and a float sum that adds them one
    // at a time stops at 2^24, which would make each probability 2^-24.
    const std::size_t n = std::size_t(1) << 25;
    mat::dense2D<float> X(1, n);
    for (std::size_t j = 0; j < n; ++j) X(0, j) = 0.0f;
    row_softmax(X, X);
    CHECK(X(0, 0) == std::ldexp(1.0f, -25));
    CHECK(X(0, n - 1) == std::ldexp(1.0f, -25));
    mat::dense2D<float> Z = {{0.0f, 0.0f}};
    row_softmax(Z, Z);
    CHECK(Z(0, 0) == 0.5f);
    CHECK(Z(0, 1) == 0.5f);
}

TEST_CASE("row_softmax: empty matrices and wrong shapes", "[row_softmax][1120]") {
    mat::dense2D<double> E(0, 4), F(0, 4);
    row_softmax(E, F);
    mat::dense2D<double> G(3, 0), H(3, 0);
    row_softmax(G, H);
    mat::dense2D<double> X(3, 4), wrong_rows(2, 4), wrong_cols(3, 5);
    CHECK_THROWS_AS(row_softmax(X, wrong_rows), std::invalid_argument);
    CHECK_THROWS_AS(row_softmax(X, wrong_cols), std::invalid_argument);
}

TEST_CASE("row softmax: a 16-bit size type wider than 64,512 columns", "[row_softmax][1121]") {
    // The block loop's next start, 64512 + 1024, would wrap a 16-bit counter.
    using P16 = mat::parameters<tag::row_major, mtl::detail::c_index, mat::non_fixed::dimensions, tag::on_heap,
                                std::uint16_t>;
    const std::size_t n = 65000;
    mat::dense2D<double, P16> X(1, n), Y(1, n);
    for (std::size_t j = 0; j < n; ++j) X(0, j) = 0.0;
    row_softmax(X, Y);
    CHECK(std::abs(Y(0, 0) - 1.0 / double(n)) <= 1e-18);
}
