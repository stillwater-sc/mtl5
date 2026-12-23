// Y = W X for block-quantized W on the host (#1124): mult(block_matrix_view,
// X, Y) and mult(block_matrix, X, Y), against the decoded weights.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <tuple>
#include <type_traits>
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
        if constexpr (std::is_same_v<S, mx::mxint8> || std::is_same_v<S, mx::mxfp4>)
            b[o] = std::byte(120 + byte(gen) % 15);
    }
    return b;
}

template <typename M>
void fill(M& X, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> d(-1.0, 1.0);
    for (std::size_t i = 0; i < std::size_t(X.num_rows()); ++i)
        for (std::size_t j = 0; j < std::size_t(X.num_cols()); ++j) X(i, j) = static_cast<typename M::value_type>(d(gen));
}

// The entries of Y off W X, the decoded weights summed in long double, by
// more than `rel` of the sum of the products' magnitudes.
template <typename S, typename MX, typename MY>
std::size_t mismatches(const mat::block_matrix_view<S>& V, const MX& X, const MY& Y, double rel) {
    std::vector<float> row(V.num_cols());
    std::size_t bad = 0;
    for (std::size_t i = 0; i < V.num_rows(); ++i) {
        V.decode_row(i, row.data());
        for (std::size_t j = 0; j < std::size_t(X.num_cols()); ++j) {
            long double sum = 0, mag = 0;
            for (std::size_t l = 0; l < row.size(); ++l) {
                const long double t = (long double)row[l] * (long double)X(l, j);
                sum += t;
                mag += std::fabs(t);
            }
            if (!(std::fabs((long double)Y(i, j) - sum) <= rel * mag + 1e-30L)) ++bad;
        }
    }
    return bad;
}

using schemes = std::tuple<mx::mxint8, mx::mxfp4, ggml::q8_0, ggml::q4_k, ggml::q6_k>;

} // namespace

TEMPLATE_LIST_TEST_CASE("block gemm on the host: W X against the decoded weights", "[block_gemm][1124]", schemes) {
    using S = TestType;
    // 130 rows: two whole tiles of 64 and a short one.
    const std::size_t m = 130, blocks = 3, k = blocks * S::block_size, n = 7;
    const auto b = random_blocks<S>(m * blocks, 1);
    const mat::block_matrix_view<S> V(m, k, b);
    SECTION("row-major") {
        mat::dense2D<float> X(k, n), Y(m, n);
        fill(X, 2);
        mult(V, X, Y);
        CHECK(mismatches(V, X, Y, 1e-5) == 0);
    }
    SECTION("column-major X and Y") {
        mat::dense2D<float, mat::parameters<tag::col_major>> X(k, n), Y(m, n);
        fill(X, 3);
        mult(V, X, Y);
        CHECK(mismatches(V, X, Y, 1e-5) == 0);
    }
    SECTION("double X and Y: the tile is double") {
        mat::dense2D<double> X(k, n), Y(m, n);
        fill(X, 4);
        mult(V, X, Y);
        CHECK(mismatches(V, X, Y, 1e-13) == 0);
    }
    SECTION("a one-based Y") {
        // Y alone: the copy-out writes it.
        using one = mat::parameters<tag::row_major, mtl::detail::f_index>;
        mat::dense2D<float, one> Y(m, n);
        mat::dense2D<float> X0(k, n), Y0(m, n);
        fill(X0, 8);
        mult(V, X0, Y);
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j) Y0(i, j) = Y(i + 1, j + 1);
        CHECK(mismatches(V, X0, Y0, 1e-5) == 0);
    }
    SECTION("a one-based X, and X and Y both one-based (issue 1133)") {
        using one = mat::parameters<tag::row_major, mtl::detail::f_index>;
        mat::dense2D<float> X0(k, n), Y0(m, n);
        fill(X0, 9);
        mat::dense2D<float, one> X(k, n), Y1(m, n);
        for (std::size_t i = 0; i < k; ++i)
            for (std::size_t j = 0; j < n; ++j) X(i + 1, j + 1) = X0(i, j);
        mat::dense2D<float> Y(m, n);
        mult(V, X, Y);
        CHECK(mismatches(V, X0, Y, 1e-5) == 0);
        mult(V, X, Y1);
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j) Y0(i, j) = Y1(i + 1, j + 1);
        CHECK(mismatches(V, X0, Y0, 1e-5) == 0);
        // A view of a one-based X is copied from its base.
        mat::dense2D<float, one> Xt(n, k);
        for (std::size_t i = 0; i < k; ++i)
            for (std::size_t j = 0; j < n; ++j) Xt(j + 1, i + 1) = X0(i, j);
        mat::dense2D<float> Yt(m, n);
        mult(V, trans(Xt), Yt);
        CHECK(mismatches(V, X0, Yt, 1e-5) == 0);
    }
    SECTION("block_matrix on the host is the view's product") {
        const mat::block_matrix<S> W(V);
        mat::dense2D<float> X(k, n), Y(m, n), Z(m, n);
        fill(X, 5);
        mult(W, X, Y);
        mult(V, X, Z);
        bool same = true;
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j) same = same && Y(i, j) == Z(i, j);
        CHECK(same);
    }
}

TEST_CASE("block gemm on the host: Y over X, empty shapes, and the refusals", "[block_gemm][1124]") {
    using S = ggml::q8_0;
    const std::size_t k = 64, n = 5;
    const auto b = random_blocks<S>(k * 2, 6);
    const mat::block_matrix_view<S> V(k, k, b);
    mat::dense2D<float> X(k, n), X0(k, n);
    fill(X, 7);
    X0 = X;
    mult(V, X, X);   // through a temporary: every tile reads X as it was
    CHECK(mismatches(V, X0, X, 1e-5) == 0);
    mat::dense2D<float> wrong(k + 1, n), empty_x(k, 0), empty_y(k, 0);
    CHECK_THROWS_AS(mult(V, X0, wrong), std::invalid_argument);
    CHECK_THROWS_AS(mult(V, wrong, X), std::invalid_argument);
    mult(V, empty_x, empty_y);
    CHECK(empty_y.num_cols() == 0);
    const std::vector<std::byte> none;
    const mat::block_matrix_view<S> E(0, k, none);
    mat::dense2D<float> e(0, n);
    mult(E, X0, e);
    CHECK(e.num_rows() == 0);
}

TEST_CASE("block gemm on the host: an expression X that reads Y is evaluated once", "[block_gemm][1124]") {
    // Y = W (Y + Y) over 130 rows, three tiles: each tile must read Y as it
    // was at the call, not the rows earlier tiles have written.
    using S = ggml::q8_0;
    const std::size_t m = 128, n = 3;
    const auto b = random_blocks<S>(m * 4, 11);
    const mat::block_matrix_view<S> V(m, m, b);
    mat::dense2D<float> Y(m, n), twice(m, n), want(m, n);
    fill(Y, 12);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) twice(i, j) = Y(i, j) + Y(i, j);
    mult(V, twice, want);
    mult(V, Y + Y, Y);
    // Counted entry by entry, so a NaN (unequal to everything) is a miss.
    std::size_t differ = 0;
    double worst = 0;
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            if (!(Y(i, j) == want(i, j))) ++differ;
            worst = std::max(worst, double(std::fabs(Y(i, j) - want(i, j))) / (1e-30 + std::fabs(want(i, j))));
        }
    UNSCOPED_INFO("worst relative difference " << worst);
    CHECK(differ == 0);
}
