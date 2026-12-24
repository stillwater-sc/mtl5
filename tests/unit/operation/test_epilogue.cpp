// bias_add, gelu, silu, residual_add and the fused epilogue on the host
// (#1122): against the formulas, special values, accuracy far below zero,
// and operands over the result's storage.
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

#include <mtl/mtl.hpp>

using namespace mtl;

// Integer and complex matrices are refused at compile time: the activations
// compare and divide.
template <typename M>
concept gelu_compiles = requires(M& C) { gelu(C); };
static_assert(gelu_compiles<mat::dense2D<double>>);
static_assert(!gelu_compiles<mat::dense2D<int>>);
static_assert(!gelu_compiles<mat::dense2D<std::complex<double>>>);

// An ordered field with no exp, erfc or tanh, and no +=: bias_add and residual_add take
// it, since they do not instantiate the activations; gelu and silu would not.
namespace plain {
struct field {
    double v = 0;
    constexpr field() = default;
    constexpr field(int x) : v(x) {}
    constexpr explicit field(double x) : v(x) {}
    friend constexpr field operator+(field a, field b) { return field(a.v + b.v); }
    friend constexpr field operator-(field a, field b) { return field(a.v - b.v); }
    friend constexpr field operator*(field a, field b) { return field(a.v * b.v); }
    friend constexpr field operator/(field a, field b) { return field(a.v / b.v); }
    friend constexpr field operator-(field a) { return field(-a.v); }
    friend constexpr auto operator<=>(field a, field b) = default;
};
} // namespace plain
template <>
struct std::numeric_limits<plain::field> : std::numeric_limits<double> {
    static constexpr bool is_specialized = true;
};

// An ordered field with exp, erfc, sqrt and tanh but no log (activations, not
// the temperature), and one with log but no exp or erfc (the temperature,
// not the activations), for #1137: each path instantiates only its own.
namespace nolog {
struct field {
    double v = 0;
    constexpr field() = default;
    constexpr field(int x) : v(x) {}
    constexpr explicit field(double x) : v(x) {}
    friend constexpr field operator+(field a, field b) { return field(a.v + b.v); }
    friend constexpr field operator-(field a, field b) { return field(a.v - b.v); }
    friend constexpr field operator*(field a, field b) { return field(a.v * b.v); }
    friend constexpr field operator/(field a, field b) { return field(a.v / b.v); }
    friend constexpr field operator-(field a) { return field(-a.v); }
    friend constexpr auto operator<=>(field a, field b) = default;
    friend field exp(field a) { return field(std::exp(a.v)); }
    friend field erfc(field a) { return field(std::erfc(a.v)); }
    friend field sqrt(field a) { return field(std::sqrt(a.v)); }
    friend field tanh(field a) { return field(std::tanh(a.v)); }
};
} // namespace nolog
template <>
struct std::numeric_limits<nolog::field> : std::numeric_limits<double> {
    static constexpr bool is_specialized = true;
};
namespace logonly {
struct field {
    double v = 0;
    constexpr field() = default;
    constexpr field(int x) : v(x) {}
    constexpr explicit field(double x) : v(x) {}
    friend constexpr field operator+(field a, field b) { return field(a.v + b.v); }
    friend constexpr field operator-(field a, field b) { return field(a.v - b.v); }
    friend constexpr field operator*(field a, field b) { return field(a.v * b.v); }
    friend constexpr field operator/(field a, field b) { return field(a.v / b.v); }
    friend constexpr field operator-(field a) { return field(-a.v); }
    friend constexpr auto operator<=>(field a, field b) = default;
    friend field log(field a) { return field(std::log(a.v)); }
};
} // namespace logonly
template <>
struct std::numeric_limits<logonly::field> : std::numeric_limits<double> {
    static constexpr bool is_specialized = true;
};

// A writable matrix whose rows are stored apart: no contiguous storage, so
// every alias check on it answers "may overlap".
struct row_lists {
    using value_type = double;
    using size_type  = std::size_t;
    std::vector<std::vector<double>> rows;
    row_lists(std::size_t m, std::size_t n) : rows(m, std::vector<double>(n)) {}
    size_type num_rows() const { return rows.size(); }
    size_type num_cols() const { return rows.empty() ? 0 : rows[0].size(); }
    size_type size() const { return num_rows() * num_cols(); }
    double  operator()(std::size_t i, std::size_t j) const { return rows[i][j]; }
    double& operator()(std::size_t i, std::size_t j) { return rows[i][j]; }
};

namespace {

long double gelu_ref(long double x) { return x * std::erfc(-x / std::sqrt(2.0L)) / 2; }
long double gelu_tanh_ref(long double x) {
    const long double c = std::sqrt(2.0L / std::numbers::pi_v<long double>);
    return x / 2 * (1 + std::tanh(c * (x + 0.044715L * x * x * x)));
}
long double silu_ref(long double x) { return x / (1 + std::exp(-x)); }

bool near(double got, long double want, double rel = 1e-14) {
    return std::abs(got - double(want)) <= rel * std::max(1.0, double(std::abs(want)));
}

mat::dense2D<double> sample(std::size_t m, std::size_t n) {
    mat::dense2D<double> X(m, n);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) X(i, j) = 0.375 * double(int((i * 7 + j * 3) % 23) - 11);
    return X;
}

} // namespace

TEST_CASE("epilogue: each activation against its formula", "[epilogue][1122]") {
    const auto X = sample(5, 9);
    auto G = X, T = X, S = X;
    gelu(G);
    gelu(T, gelu_approximation::tanh);
    silu(S);
    for (std::size_t i = 0; i < 5; ++i)
        for (std::size_t j = 0; j < 9; ++j) {
            INFO("x = " << X(i, j));
            CHECK(near(G(i, j), gelu_ref(X(i, j))));
            CHECK(near(T(i, j), gelu_tanh_ref(X(i, j)), 1e-13));
            CHECK(near(S(i, j), silu_ref(X(i, j))));
        }
}

TEST_CASE("epilogue: bias, residual, and the fused pass equals the three in turn", "[epilogue][1122]") {
    const auto X = sample(4, 7), R = sample(4, 7);
    vec::dense_vector<double> b(7);
    for (std::size_t j = 0; j < 7; ++j) b(j) = 0.25 * double(j) - 0.5;
    for (const activation act : {activation::identity, activation::gelu, activation::gelu_tanh, activation::silu}) {
        INFO("activation " << int(act));
        auto F = X, P = X;
        epilogue(F, b, act, R);
        bias_add(P, b);
        if (act == activation::gelu) gelu(P);
        if (act == activation::gelu_tanh) gelu(P, gelu_approximation::tanh);
        if (act == activation::silu) silu(P);
        residual_add(P, R);
        bool same = true;
        for (std::size_t i = 0; i < 4; ++i)
            for (std::size_t j = 0; j < 7; ++j) same = same && F(i, j) == P(i, j);
        CHECK(same);
        auto Q = X;
        epilogue(Q, b, act);
        CHECK(Q(1, 2) + R(1, 2) == F(1, 2));
    }
    auto B = X;
    bias_add(B, b);
    CHECK(B(2, 3) == X(2, 3) + b(3));
    auto C = X;
    residual_add(C, R);
    CHECK(C(3, 6) == X(3, 6) + R(3, 6));
}

TEST_CASE("epilogue: special values, and accuracy far below zero", "[epilogue][1122]") {
    const double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
    mat::dense2D<double> X = {{-inf, inf, nan, -40.0, -10.0, 0.0}};
    for (const activation act : {activation::gelu, activation::gelu_tanh, activation::silu}) {
        INFO("activation " << int(act));
        auto Y = X;
        vec::dense_vector<double> z(6);
        for (std::size_t j = 0; j < 6; ++j) z(j) = 0.0;
        epilogue(Y, z, act);
        CHECK(Y(0, 0) == 0.0);      // the limit, not -inf * 0
        CHECK(Y(0, 1) == inf);
        CHECK(std::isnan(Y(0, 2)));
        CHECK(Y(0, 5) == 0.0);
        // Far below zero the result is tiny but not 0, and keeps its relative
        // accuracy, which 1 + erf(x) or 1 + tanh(u) would cancel away.
        const long double want = act == activation::gelu        ? gelu_ref(-10.0L)
                                 : act == activation::gelu_tanh ? -10.0L / (1 + std::exp(-2 * std::sqrt(2.0L / std::numbers::pi_v<long double>) *
                                                                                          (-10.0L + 0.044715L * -1000.0L)))
                                                                : silu_ref(-10.0L);
        INFO("at -10: " << Y(0, 4) << " against " << double(want));
        CHECK(Y(0, 4) < 0.0);
        CHECK(std::abs(Y(0, 4) - double(want)) <= 1e-12 * std::abs(double(want)));
    }
}

TEST_CASE("epilogue: a residual or a bias over the result's storage", "[epilogue][1122]") {
    // C += C, with R the same object, doubles C.
    auto C = sample(3, 4);
    const auto X = C;
    residual_add(C, C);
    CHECK(C(2, 3) == 2 * X(2, 3));
    // R over part of C's storage: R's elements are read before C overwrites
    // them.
    std::vector<double> buf = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    mat::dense2D<double> A(2, 3, buf.data()), R(2, 3, buf.data() + 3);
    residual_add(A, R);
    CHECK(buf[0] == 1 + 4);
    CHECK(buf[3] == 4 + 7);
    CHECK(buf[5] == 6 + 9);
    // A bias over C's storage: its row 0.
    std::vector<double> buf2 = {1, 2, 3, 10, 20, 30};
    mat::dense2D<double> D(2, 3, buf2.data());
    vec::dense_vector<double> b(3, buf2.data());
    bias_add(D, b);
    CHECK(buf2[0] == 2);
    CHECK(buf2[3] == 11);
    CHECK(buf2[5] == 33);
}

TEST_CASE("epilogue: a residual expression that reads C elsewhere, and a sparse bias", "[epilogue][1122]") {
    // trans(C) + Z reads C(1, 0) after C(0, 1) is written, so it is copied
    // first: C + trans(C) is {{2, 5}, {5, 8}}.
    mat::dense2D<double> C = {{1, 2}, {3, 4}}, Z = {{0, 0}, {0, 0}};
    residual_add(C, trans(C) + Z);
    CHECK(C(0, 0) == 2);
    CHECK(C(0, 1) == 5);
    CHECK(C(1, 0) == 5);
    CHECK(C(1, 1) == 8);
    // A plain view of C as the residual.
    mat::dense2D<double> D = {{1, 2}, {3, 4}};
    residual_add(D, trans(D));
    CHECK(D(1, 0) == 5);
    // A bias read through Vector's operator(): a sparse vector.
    mat::dense2D<double> E = {{1, 2, 3}};
    vec::sparse_vector<double> s(3);
    s[1] = 10.0;
    bias_add(E, s);
    CHECK(E(0, 0) == 1);
    CHECK(E(0, 1) == 12);
    CHECK(E(0, 2) == 3);
}

TEST_CASE("epilogue: a C without contiguous storage takes one copy of R and b", "[epilogue][1122]") {
    row_lists C(2, 3);
    mat::dense2D<double> R(2, 3);
    vec::dense_vector<double> b(3);
    for (std::size_t j = 0; j < 3; ++j) {
        b(j) = double(j);
        for (std::size_t i = 0; i < 2; ++i) {
            C(i, j) = double(i * 3 + j);
            R(i, j) = 100.0;
        }
    }
    epilogue(C, b, activation::identity, R);
    CHECK(C(0, 0) == 100);
    CHECK(C(1, 2) == 5 + 2 + 100);
    residual_add(C, R);
    CHECK(C(1, 2) == 207);
    // A bias over C's row 0: row 1 must add the bias as it was, not as row
    // 0's write left it.
    row_lists D(2, 3);
    for (std::size_t j = 0; j < 3; ++j) {
        D(0, j) = double(j + 1);
        D(1, j) = 10.0;
    }
    vec::dense_vector<double> over(3, D.rows[0].data());
    bias_add(D, over);
    CHECK(D(0, 2) == 6);
    CHECK(D(1, 0) == 11);
    CHECK(D(1, 2) == 13);
}

TEST_CASE("epilogue: float, column-major and one-based operands", "[epilogue][1122]") {
    const auto X = sample(3, 7), R = sample(3, 7);
    vec::dense_vector<double> b(7);
    for (std::size_t j = 0; j < 7; ++j) b(j) = 0.125 * double(j);
    auto want = X;
    epilogue(want, b, activation::silu, R);

    mat::dense2D<double, mat::parameters<tag::col_major>> C(3, 7);
    using P1 = mat::parameters<tag::row_major, mtl::detail::f_index>;
    mat::dense2D<double, P1> O(3, 7);
    mat::dense2D<float> F(3, 7), FR(3, 7);
    vec::dense_vector<float> fb(7);
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 7; ++j) {
            C(i, j)         = X(i, j);
            O(i + 1, j + 1) = X(i, j);
            F(i, j)         = float(X(i, j));
            FR(i, j)        = float(R(i, j));
            fb(j)           = float(b(j));
        }
    epilogue(C, b, activation::silu, R);
    epilogue(O, b, activation::silu, R);
    epilogue(F, fb, activation::silu, FR);
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 7; ++j) {
            INFO("(" << i << ", " << j << ")");
            CHECK(C(i, j) == want(i, j));
            CHECK(O(i + 1, j + 1) == want(i, j));
            CHECK(std::abs(F(i, j) - want(i, j)) <= 1e-5 * std::max(1.0, std::abs(want(i, j))));
        }
}

TEST_CASE("epilogue: bias_add and residual_add on a type with no exp or erfc", "[epilogue][1122]") {
    mat::dense2D<plain::field> C(2, 3), R(2, 3);
    vec::dense_vector<plain::field> b(3);
    for (std::size_t j = 0; j < 3; ++j) {
        b(j) = plain::field(double(j));
        for (std::size_t i = 0; i < 2; ++i) {
            C(i, j) = plain::field(double(i + j));
            R(i, j) = plain::field(10.0);
        }
    }
    bias_add(C, b);
    residual_add(C, R);
    CHECK(C(1, 2).v == 1 + 2 + 2 + 10);
}

TEST_CASE("epilogue: empty matrices and wrong sizes", "[epilogue][1122]") {
    mat::dense2D<double> E(0, 4), F(3, 0);
    vec::dense_vector<double> b4(4), b0(0), b5(5);
    epilogue(E, b4, activation::gelu, E);
    epilogue(F, b0, activation::silu);
    gelu(E);
    mat::dense2D<double> C(3, 4), wrong(2, 4);
    CHECK_THROWS_AS(bias_add(C, b5), std::invalid_argument);
    CHECK_THROWS_AS(residual_add(C, wrong), std::invalid_argument);
    CHECK_THROWS_AS(epilogue(C, b4, activation::gelu, wrong), std::invalid_argument);
}

TEST_CASE("epilogue: the residual multiplied, residual_mul and glu (#1137)", "[epilogue][1137]") {
    mat::dense2D<double> C = {{1, -2, 3}, {0.5, 4, -1}}, R = {{2, 3, -1}, {4, 0.5, 10}};
    const auto X = C;
    // C(i, j) *= R(i, j).
    residual_mul(C, R);
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 3; ++j) CHECK(C(i, j) == X(i, j) * R(i, j));
    // glu(C, silu, R) is silu(C) * R: SwiGLU's silu(gate) * up.
    auto G = X, S = X;
    glu(G, activation::silu, R);
    silu(S);
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 3; ++j) CHECK(G(i, j) == S(i, j) * R(i, j));
    // epilogue(C, b, act, R, residual_op::mul) is act(C + b) * R, and the
    // default residual_op is still add.
    vec::dense_vector<double> b = {1, 0, -1};
    auto E = X, P = X, A = X;
    epilogue(E, b, activation::gelu, R, residual_op::mul);
    epilogue(P, b, activation::gelu);
    epilogue(A, b, activation::gelu, R);
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 3; ++j) {
            CHECK(E(i, j) == P(i, j) * R(i, j));
            CHECK(A(i, j) == P(i, j) + R(i, j));
        }
    // R over C's storage: C itself squares C; trans(C) is copied first.
    auto Q = X;
    residual_mul(Q, Q);
    CHECK(Q(1, 1) == 16);
    mat::dense2D<double> T = {{1, 2}, {3, 4}};
    residual_mul(T, trans(T));
    CHECK(T(0, 1) == 6);
    CHECK(T(1, 0) == 6);
    CHECK(T(1, 1) == 16);
    // A one-based residual, and wrong sizes.
    mat::dense2D<double, mat::parameters<tag::row_major, mtl::detail::f_index>> O(2, 3);
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 3; ++j) O(i + 1, j + 1) = R(i, j);
    auto U = X;
    residual_mul(U, O);
    CHECK(U(1, 2) == X(1, 2) * R(1, 2));
    mat::dense2D<double> wrong(3, 3);
    CHECK_THROWS_AS(residual_mul(C, wrong), std::invalid_argument);
    CHECK_THROWS_AS(glu(C, activation::silu, wrong), std::invalid_argument);
    // A type with no exp or erfc takes residual_mul.
    mat::dense2D<plain::field> F(1, 2), FR(1, 2);
    F(0, 0) = plain::field(3.0);
    F(0, 1) = plain::field(-2.0);
    FR(0, 0) = plain::field(4.0);
    FR(0, 1) = plain::field(5.0);
    residual_mul(F, FR);
    CHECK(F(0, 0).v == 12);
    CHECK(F(0, 1).v == -10);
}

TEST_CASE("attention_temperature scales row i by 1 + scale ln(floor((pos0 + i) / floor_len) + 1) (#1137)",
          "[epilogue][1137]") {
    // synapse's (and llama.cpp's) form, in double: rows at positions 5..12,
    // floor_len 4, so the quotients are 1, 1, 1, 2, 2, 2, 2, 3.
    const std::size_t m = 8, n = 3, pos0 = 5, len = 4;
    const double scale = 0.1;
    mat::dense2D<double> X(m, n);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) X(i, j) = double(i) - double(j) + 0.5;
    const auto X0 = X;
    attention_temperature(X, pos0, scale, len);
    for (std::size_t i = 0; i < m; ++i) {
        const double t = std::log(std::floor(double(pos0 + i) / double(len)) + 1.0) * scale + 1.0;
        for (std::size_t j = 0; j < n; ++j) CHECK(std::abs(X(i, j) - X0(i, j) * t) <= 1e-15 * std::abs(X0(i, j) * t));
    }
    // Position 0 to floor_len - 1 have quotient 0: the factor is 1 exactly.
    mat::dense2D<double> Y = {{1, 2}, {3, 4}};
    attention_temperature(Y, 0, 0.5, 10);
    CHECK(Y(0, 0) == 1);
    CHECK(Y(1, 1) == 4);
    // A one-based matrix: row 1 is position pos0.
    mat::dense2D<double, mat::parameters<tag::row_major, mtl::detail::f_index>> O(2, 1);
    O(1, 1) = 2;
    O(2, 1) = 2;
    attention_temperature(O, 3, 1.0, 4);   // positions 3, 4: quotients 0, 1
    CHECK(O(1, 1) == 2);
    CHECK(std::abs(O(2, 1) - 2 * (1 + std::log(2.0))) <= 1e-15);
    mat::dense2D<double> E(0, 3);
    attention_temperature(E, 0, 1.0, 1);
    CHECK_THROWS_AS(attention_temperature(Y, 0, 1.0, 0), std::invalid_argument);
}

TEST_CASE("epilogue: the activations take a type with no log, the temperature one with no exp (#1137)",
          "[epilogue][1137]") {
    mat::dense2D<nolog::field> A(1, 2), R(1, 2);
    A(0, 0) = nolog::field(1.0);
    A(0, 1) = nolog::field(-2.0);
    R(0, 0) = nolog::field(3.0);
    R(0, 1) = nolog::field(0.5);
    mat::dense2D<nolog::field> G = A;
    silu(A);
    CHECK(std::abs(A(0, 0).v - 1.0 / (1.0 + std::exp(-1.0))) <= 1e-12);
    gelu(G);
    glu(G, activation::silu, R);
    mat::dense2D<logonly::field> X(2, 1);
    X(0, 0) = logonly::field(2.0);
    X(1, 0) = logonly::field(2.0);
    attention_temperature(X, 3, 0.5, 2);   // q = 1, then 2
    CHECK(std::abs(X(0, 0).v - 2.0 * (1 + 0.5 * std::log(2.0))) <= 1e-12);
    CHECK(std::abs(X(1, 0).v - 2.0 * (1 + 0.5 * std::log(3.0))) <= 1e-12);
}

TEST_CASE("attention_temperature: a last position past std::size_t throws, before anything is written (#1137)",
          "[epilogue][1137]") {
    constexpr std::size_t top = std::numeric_limits<std::size_t>::max();
    mat::dense2D<double> X(2, 1);
    X(0, 0) = 1.0;
    X(1, 0) = 1.0;
    CHECK_THROWS_AS(attention_temperature(X, top, 1.0, 1), std::invalid_argument);
    CHECK(X(0, 0) == 1.0);
    CHECK(X(1, 0) == 1.0);
    attention_temperature(X, top - 1, 0.0, 1);   // rows at top - 1 and top: representable
    CHECK(X(1, 0) == 1.0);
    mat::dense2D<double> E(0, 1), Z(2, 0);
    attention_temperature(E, top, 1.0, 1);   // no rows, no last position
    attention_temperature(Z, top, 1.0, 1);   // rows but no elements: nothing to scale
    CHECK_THROWS_AS(attention_temperature(Z, top, 1.0, 0), std::invalid_argument);   // floor_len still checked
}

// + and * returning different proxy types, each converting to the field:
// the residual step assigns each to T on its own (#1137).
namespace proxy {
struct field;
struct sum { double v; };
struct product { double v; };
struct field {
    double v = 0;
    constexpr field() = default;
    constexpr field(int x) : v(x) {}
    constexpr explicit field(double x) : v(x) {}
    constexpr field(sum s) : v(s.v) {}
    constexpr field(product p) : v(p.v) {}
    friend constexpr sum operator+(field a, field b) { return {a.v + b.v}; }
    friend constexpr field operator-(field a, field b) { return field(a.v - b.v); }
    friend constexpr product operator*(field a, field b) { return {a.v * b.v}; }
    friend constexpr field operator/(field a, field b) { return field(a.v / b.v); }
    friend constexpr field operator-(field a) { return field(-a.v); }
    friend constexpr auto operator<=>(field a, field b) = default;
};
} // namespace proxy
template <>
struct std::numeric_limits<proxy::field> : std::numeric_limits<double> {
    static constexpr bool is_specialized = true;
};

TEST_CASE("epilogue: residual_add and residual_mul on a type whose + and * return different types (#1137)",
          "[epilogue][1137]") {
    static_assert(Field<proxy::field>);
    mat::dense2D<proxy::field> C(1, 2), R(1, 2);
    C(0, 0) = proxy::field(2.0);
    C(0, 1) = proxy::field(3.0);
    R(0, 0) = proxy::field(5.0);
    R(0, 1) = proxy::field(7.0);
    residual_add(C, R);
    CHECK(C(0, 0).v == 7.0);
    residual_mul(C, R);
    CHECK(C(0, 1).v == 70.0);
}
