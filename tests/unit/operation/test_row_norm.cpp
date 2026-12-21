// row_layer_norm and row_rms_norm on the host (#1121): against the formulas,
// in place and out of place.
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <vector>

#include <mtl/mtl.hpp>

using namespace mtl;

// Integer matrices are refused at compile time: their norms would truncate.
template <typename MX, typename V, typename MY>
concept layer_norm_compiles = requires(const MX& X, const V& g, MY& Y) { row_layer_norm(X, g, g, Y, 1); };
static_assert(layer_norm_compiles<mat::dense2D<double>, vec::dense_vector<double>, mat::dense2D<double>>);
static_assert(!layer_norm_compiles<mat::dense2D<int>, vec::dense_vector<int>, mat::dense2D<double>>);
// So are complex ones: a norm compares magnitudes, and complex values have no
// order.
static_assert(!layer_norm_compiles<mat::dense2D<std::complex<double>>, vec::dense_vector<std::complex<double>>,
                                   mat::dense2D<std::complex<double>>>);

namespace {

mat::dense2D<double> sample(std::size_t m, std::size_t n) {
    mat::dense2D<double> X(m, n);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) X(i, j) = 0.25 * double(int((i * 7 + j * 3) % 11) - 5) + double(i);
    return X;
}

vec::dense_vector<double> ramp(std::size_t n, double a, double b) {
    vec::dense_vector<double> v(n);
    for (std::size_t j = 0; j < n; ++j) v(j) = a + b * double(j);
    return v;
}

// The norm of row x as the formulas give it, in long double.
std::vector<double> reference(const std::vector<double>& x, const vec::dense_vector<double>& g,
                              const vec::dense_vector<double>* b, double eps) {
    const std::size_t n = x.size();
    long double mean = 0, q = 0;
    if (b != nullptr) {
        for (double v : x) mean += v;
        mean /= n;
    }
    for (double v : x) q += (v - mean) * (v - mean);
    const long double inv = 1.0L / std::sqrt(q / n + eps);
    std::vector<double> y(n);
    for (std::size_t j = 0; j < n; ++j)
        y[j] = static_cast<double>((x[j] - mean) * inv * g(j) + (b != nullptr ? (long double)(*b)(j) : 0.0L));
    return y;
}

bool near(double got, double want) { return std::abs(got - want) <= 1e-13 * std::max(1.0, std::abs(want)); }

template <typename MY>
void check_rows(const mat::dense2D<double>& X, const MY& Y, const vec::dense_vector<double>& g,
                const vec::dense_vector<double>* b, double eps) {
    for (std::size_t i = 0; i < X.num_rows(); ++i) {
        std::vector<double> x(X.num_cols());
        for (std::size_t j = 0; j < X.num_cols(); ++j) x[j] = X(i, j);
        const auto want = reference(x, g, b, eps);
        for (std::size_t j = 0; j < X.num_cols(); ++j) {
            INFO("(" << i << ", " << j << ")");
            CHECK(near(Y(i, j), want[j]));
        }
    }
}

} // namespace

TEST_CASE("row norms: each row against the formulas", "[row_norm][1121]") {
    const auto X = sample(4, 9);
    const auto g = ramp(9, 0.5, 0.25), b = ramp(9, -1.0, 0.125);
    mat::dense2D<double> Y(4, 9);
    row_layer_norm(X, g, b, Y, 1e-5);
    check_rows(X, Y, g, &b, 1e-5);
    row_rms_norm(X, g, Y, 1e-6);
    check_rows(X, Y, g, nullptr, 1e-6);
}

TEST_CASE("row norms: a layer-normed row has mean beta and, with gamma 1, variance near 1", "[row_norm][1121]") {
    const auto X = sample(3, 64);
    vec::dense_vector<double> ones(64), zeros(64);
    for (std::size_t j = 0; j < 64; ++j) {
        ones(j)  = 1.0;
        zeros(j) = 0.0;
    }
    mat::dense2D<double> Y(3, 64);
    row_layer_norm(X, ones, zeros, Y, 0.0);
    for (std::size_t i = 0; i < 3; ++i) {
        double mean = 0, var = 0;
        for (std::size_t j = 0; j < 64; ++j) mean += Y(i, j);
        mean /= 64;
        for (std::size_t j = 0; j < 64; ++j) var += (Y(i, j) - mean) * (Y(i, j) - mean);
        var /= 64;
        CHECK(std::abs(mean) <= 1e-14);
        CHECK(std::abs(var - 1.0) <= 1e-13);
    }
}

TEST_CASE("row norms: a constant row, and a large offset that a mean of squares would cancel", "[row_norm][1121]") {
    // A constant row has variance 0: eps keeps it finite, and the result is beta.
    mat::dense2D<double> C = {{3.0, 3.0, 3.0, 3.0}};
    const auto g = ramp(4, 1.0, 1.0), b = ramp(4, 0.5, 0.0);
    mat::dense2D<double> Y(1, 4);
    row_layer_norm(C, g, b, Y, 1e-5);
    for (std::size_t j = 0; j < 4; ++j) CHECK(Y(0, j) == 0.5);
    // 1e8 + {-1, 1}: the variance is 1, which E[x^2] - E[x]^2 loses to
    // cancellation in double.
    mat::dense2D<double> O = {{1e8 - 1.0, 1e8 + 1.0}};
    vec::dense_vector<double> one2(2), zero2(2);
    one2(0) = one2(1) = 1.0;
    zero2(0) = zero2(1) = 0.0;
    mat::dense2D<double> Z(1, 2);
    row_layer_norm(O, one2, zero2, Z, 0.0);
    CHECK(Z(0, 0) == -1.0);
    CHECK(Z(0, 1) == 1.0);
}

TEST_CASE("row norms: in place equals out of place", "[row_norm][1121]") {
    const auto X = sample(5, 17);
    const auto g = ramp(17, 0.5, 0.25), b = ramp(17, -1.0, 0.125);
    mat::dense2D<double> Y(5, 17);
    row_layer_norm(X, g, b, Y, 1e-5);
    auto Z = X;
    row_layer_norm(Z, g, b, Z, 1e-5);
    mat::dense2D<double> R(5, 17);
    row_rms_norm(X, g, R, 1e-5);
    auto W = X;
    row_rms_norm(W, g, W, 1e-5);
    bool same = true;
    for (std::size_t i = 0; i < 5; ++i)
        for (std::size_t j = 0; j < 17; ++j) same = same && Z(i, j) == Y(i, j) && W(i, j) == R(i, j);
    CHECK(same);
}

TEST_CASE("row norms: a result over part of the input's storage goes through a temporary", "[row_norm][1121]") {
    std::vector<double> buf = {1, 2, 4, 3, 5, 9, 0, 0, 0};
    mat::dense2D<double> X(2, 3, buf.data());
    mat::dense2D<double> Y(2, 3, buf.data() + 3);
    const auto g = ramp(3, 1.0, 0.5);
    const auto r0 = reference({1, 2, 4}, g, nullptr, 1e-6), r1 = reference({3, 5, 9}, g, nullptr, 1e-6);
    row_rms_norm(X, g, Y, 1e-6);
    for (std::size_t j = 0; j < 3; ++j) {
        CHECK(near(buf[3 + j], r0[j]));
        CHECK(near(buf[6 + j], r1[j]));
    }
}

TEST_CASE("row norms: a float row longer than 2^24", "[row_norm][1121]") {
    // 2^25 columns, 1 and 3 in turn: the mean is 2 and the variance 1, so the
    // layer norm is -1 and 1. A float sum taken one term at a time stops
    // being exact at 2^24 and gets the mean wrong. The RMS norm of 2^25 ones
    // is 1; a float sum of their squares stops at 2^24, which would give
    // sqrt(2).
    const std::size_t n = std::size_t(1) << 25;
    mat::dense2D<float> X(1, n), R(1, n);
    vec::dense_vector<float> g(n), b(n);
    for (std::size_t j = 0; j < n; ++j) {
        X(0, j) = j % 2 == 0 ? 1.0f : 3.0f;
        R(0, j) = 1.0f;
        g(j)    = 1.0f;
        b(j)    = 0.0f;
    }
    row_layer_norm(X, g, b, X, 0.0f);
    row_rms_norm(R, g, R, 0.0f);
    CHECK(X(0, 0) == -1.0f);
    CHECK(X(0, n - 1) == 1.0f);
    CHECK(R(0, 0) == 1.0f);
    CHECK(R(0, n - 1) == 1.0f);
}

TEST_CASE("row norms: rows whose sums overflow, though their norms do not", "[row_norm][1121]") {
    // The sums of these float rows overflow; their means, variances and
    // norms do not. Each row is summed again, scaled by a power of two.
    vec::dense_vector<float> g(4), b(4);
    for (std::size_t j = 0; j < 4; ++j) {
        g(j) = 1.0f;
        b(j) = 0.0f;
    }
    auto run = [&](std::initializer_list<float> row, bool layer, float eps) {
        mat::dense2D<float> X(1, 4), Y(1, 4);
        std::size_t j = 0;
        for (float v : row) X(0, j++) = v;
        if (layer) row_layer_norm(X, g, b, Y, eps);
        else row_rms_norm(X, g, Y, eps);
        return Y;
    };
    const float big = 1e38f, mid = 1e19f, p126 = std::ldexp(1.0f, 126), p63 = std::ldexp(1.0f, 63);
    // A constant row: its sum overflows, and its layer norm is beta.
    for (const float c : {big, p126}) {
        const auto Y = run({c, c, c, c}, true, 1.0f);
        for (std::size_t j = 0; j < 4; ++j) CHECK(Y(0, j) == 0.0f);
    }
    // Squares that overflow when summed: the RMS norm of a constant row is 1,
    // and of +-c in turn, +-1, for the layer norm as for the RMS norm.
    {
        const auto Y = run({mid, mid, mid, mid}, false, 1e-5f);
        for (std::size_t j = 0; j < 4; ++j) CHECK(std::abs(Y(0, j) - 1.0f) <= 1e-6f);
    }
    for (const float c : {mid, p63})
        for (const bool layer : {true, false}) {
            INFO("c = " << c << ", layer " << layer);
            const auto Y = run({-c, c, -c, c}, layer, 1.0f);
            for (std::size_t j = 0; j < 4; ++j) CHECK(std::abs(Y(0, j) - (j % 2 == 0 ? -1.0f : 1.0f)) <= 1e-6f);
        }
    // A row whose sum is fine is not rescanned: bit-identical to the formula.
    {
        const auto Y = run({1.0f, 2.0f, 3.0f, 6.0f}, true, 0.0f);
        const float inv = 1.0f / std::sqrt(14.0f / 4.0f);
        CHECK(Y(0, 0) == (1.0f - 3.0f) * inv);
    }
    // An infinity or a NaN in the row still gives NaN.
    CHECK(std::isnan(run({1.0f, std::numeric_limits<float>::infinity(), 1.0f, 1.0f}, true, 1.0f)(0, 0)));
    CHECK(std::isnan(run({1.0f, std::numeric_limits<float>::quiet_NaN(), 1.0f, 1.0f}, false, 1.0f)(0, 0)));
}

TEST_CASE("row norms: squares that underflow, a large eps, and a constant row with a large mean",
          "[row_norm][1121]") {
    vec::dense_vector<float> g1(1), b1(1), g3(3), b3(3);
    g1(0) = 1.0f;
    b1(0) = 0.0f;
    for (std::size_t j = 0; j < 3; ++j) {
        g3(j) = 1.0f;
        b3(j) = 0.0f;
    }
    // 1e-30 squared underflows: its RMS norm is 1, not infinity.
    {
        mat::dense2D<float> X = {{1e-30f}}, Y(1, 1);
        row_rms_norm(X, g1, Y, 0.0f);
        CHECK(std::abs(Y(0, 0) - 1.0f) <= 1e-6f);
    }
    // A double square below the smallest subnormal: x = 2^-538, eps =
    // 2^-1074, so x / sqrt(x^2 + eps) = 1/sqrt(1 + 4) (not 0.5).
    {
        mat::dense2D<double> X = {{std::ldexp(1.0, -538)}}, Y(1, 1);
        vec::dense_vector<double> g(1);
        g(0) = 1.0;
        row_rms_norm(X, g, Y, std::ldexp(1.0, -1074));
        CHECK(std::abs(Y(0, 0) - 1.0 / std::sqrt(5.0)) <= 1e-15);
    }
    // q/n + eps overflows, though both are finite: x = 1.5 2^63, eps = 2^127,
    // so x / sqrt(x^2 + eps) = 1.5 / sqrt(2.25 + 2).
    {
        mat::dense2D<float> X = {{1.5f * std::ldexp(1.0f, 63)}}, Y(1, 1);
        row_rms_norm(X, g1, Y, std::ldexp(1.0f, 127));
        CHECK(std::abs(Y(0, 0) - float(1.5 / std::sqrt(4.25))) <= 1e-6f);
    }
    // A constant row whose float mean rounds off its value: deviations from
    // the first element are exactly 0, so its layer norm is beta.
    {
        mat::dense2D<float> X = {{25165828.0f, 25165828.0f, 25165828.0f}}, Y(1, 3);
        row_layer_norm(X, g3, b3, Y, 1e-5f);
        for (std::size_t j = 0; j < 3; ++j) CHECK(Y(0, j) == 0.0f);
    }
    // A row of zeros, and a constant row with eps 0, are beta too.
    {
        mat::dense2D<float> Z = {{0.0f, 0.0f, 0.0f}}, C = {{2.0f, 2.0f, 2.0f}}, Y(1, 3);
        row_rms_norm(Z, g3, Y, 0.0f);
        CHECK(Y(0, 1) == 0.0f);
        row_layer_norm(C, g3, b3, Y, 0.0f);
        CHECK(Y(0, 1) == 0.0f);
    }
}

TEST_CASE("row norms: a mean far below the rounding of the shifted sum", "[row_norm][1121]") {
    // One 1 among 2^25 - 1 float zeros: the deviations from the first
    // element sum to 1 - 2^25, which rounds to -2^25, a mean of -1 for
    // 2^-25 - 1. The deviations' sum corrects it: the zeros normalize to
    // -2^-25 / sqrt(2^-25 (1 - 2^-25)), about -1.7263e-4, not 0.
    const std::size_t n = std::size_t(1) << 25;
    mat::dense2D<float> X(1, n);
    vec::dense_vector<float> g(n), b(n);
    for (std::size_t j = 0; j < n; ++j) {
        X(0, j) = j == 0 ? 1.0f : 0.0f;
        g(j)    = 1.0f;
        b(j)    = 0.0f;
    }
    row_layer_norm(X, g, b, X, 1e-12f);
    const double mu = 1.0 / double(n), want = -mu / std::sqrt(mu * (1.0 - mu) + 1e-12);
    INFO("got " << X(0, 1) << ", want " << want);
    CHECK(std::abs(double(X(0, 1)) - want) <= 1e-4 * std::abs(want));
}

TEST_CASE("row norms: a deviation sum that one running float would lose", "[row_norm][1121]") {
    // 2^26 columns: a 1, then 2^25 zeros, then 2^25 - 1 ones; the mean is
    // 1/2 and every deviation +-1/2, so the layer norm is -1 and +1. The
    // deviations' sum, one running float, would stop growing during the
    // zeros, and its correction gave -1.291 and +0.775.
    const std::size_t n = std::size_t(1) << 26, h = std::size_t(1) << 25;
    mat::dense2D<float> X(1, n);
    vec::dense_vector<float> g(n), b(n);
    for (std::size_t j = 0; j < n; ++j) {
        X(0, j) = j == 0 || j > h ? 1.0f : 0.0f;
        g(j)    = 1.0f;
        b(j)    = 0.0f;
    }
    row_layer_norm(X, g, b, X, 0.0f);
    INFO("got " << X(0, 1) << " and " << X(0, n - 1));
    CHECK(std::abs(X(0, 1) + 1.0f) <= 1e-5f);
    CHECK(std::abs(X(0, n - 1) - 1.0f) <= 1e-5f);
}

TEST_CASE("row norms: a 16-bit size type wider than 64,512 columns", "[row_norm][1121]") {
    // The block loop's next start, 64512 + 1024, would wrap a 16-bit counter.
    using P16 = mat::parameters<tag::row_major, mtl::detail::c_index, mat::non_fixed::dimensions, tag::on_heap,
                                std::uint16_t>;
    const std::size_t n = 65000;
    mat::dense2D<double, P16> X(1, n), Y(1, n);
    vec::dense_vector<double> g(n), b(n);
    for (std::size_t j = 0; j < n; ++j) {
        X(0, j) = j % 2 == 0 ? 1.0 : 3.0;
        g(j)    = 1.0;
        b(j)    = 0.0;
    }
    row_layer_norm(X, g, b, Y, 0.0);
    CHECK(Y(0, 0) == -1.0);
    row_rms_norm(X, g, Y, 0.0);
    CHECK(std::abs(Y(0, 0) - 1.0 / std::sqrt(5.0)) <= 1e-14);
}

TEST_CASE("row norms: float, column-major and one-based operands", "[row_norm][1121]") {
    const auto X = sample(3, 7);
    const auto g = ramp(7, 0.5, 0.25), b = ramp(7, -1.0, 0.125);
    mat::dense2D<double> want(3, 7);
    row_layer_norm(X, g, b, want, 1e-5);

    mat::dense2D<double, mat::parameters<tag::col_major>> C(3, 7);
    row_layer_norm(X, g, b, C, 1e-5);

    using P1 = mat::parameters<tag::row_major, mtl::detail::f_index>;
    mat::dense2D<double, P1> O(3, 7), Q(3, 7);
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 7; ++j) O(i + 1, j + 1) = X(i, j);
    row_layer_norm(O, g, b, Q, 1e-5);

    mat::dense2D<float> F(3, 7), G(3, 7);
    vec::dense_vector<float> gf(7), bf(7);
    for (std::size_t j = 0; j < 7; ++j) {
        gf(j) = float(g(j));
        bf(j) = float(b(j));
        for (std::size_t i = 0; i < 3; ++i) F(i, j) = float(X(i, j));
    }
    row_layer_norm(F, gf, bf, G, 1e-5f);

    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 7; ++j) {
            INFO("(" << i << ", " << j << ")");
            CHECK(C(i, j) == want(i, j));
            CHECK(Q(i + 1, j + 1) == want(i, j));
            CHECK(std::abs(G(i, j) - want(i, j)) <= 1e-5);
        }
}

TEST_CASE("row norms: empty matrices and wrong sizes", "[row_norm][1121]") {
    vec::dense_vector<double> g0(0), g4(4), g5(5);
    mat::dense2D<double> E(0, 4), F(0, 4);
    row_rms_norm(E, g4, F, 1e-5);
    mat::dense2D<double> G(3, 0), H(3, 0);
    row_layer_norm(G, g0, g0, H, 1e-5);
    mat::dense2D<double> X(3, 4), Y(3, 4), wrong(2, 4);
    CHECK_THROWS_AS(row_rms_norm(X, g4, wrong, 1e-5), std::invalid_argument);
    CHECK_THROWS_AS(row_rms_norm(X, g5, Y, 1e-5), std::invalid_argument);
    CHECK_THROWS_AS(row_layer_norm(X, g4, g5, Y, 1e-5), std::invalid_argument);
}
