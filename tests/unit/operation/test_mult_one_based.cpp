// mult with one-based (f_index) dense operands (issue 1133). Every kernel
// addresses its operands from index 0, which for f_index is to_internal(0) =
// SIZE_MAX: the product threw out_of_range with bounds checking on and was
// undefined without it. mult now multiplies a one-based operand through a
// zero-based view of its elements, so the generic, threaded, BLAS and SIMD
// paths all take it.
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_template_test_macros.hpp>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <mtl/mtl.hpp>

using namespace mtl;

namespace {

using one_rm = mat::parameters<tag::row_major, mtl::detail::f_index>;
using one_cm = mat::parameters<tag::col_major, mtl::detail::f_index>;

template <typename M>
constexpr std::size_t base_of() {
    return M::index_type::base;
}

/// A(i, j) = i + j + 1, set through M's own index base: the issue's
/// A = [[1,2,3],[2,3,4]] at 2 x 3.
template <typename M>
M make_a(std::size_t m, std::size_t k) {
    constexpr std::size_t b = base_of<M>();
    M A(m, k);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < k; ++j) A(i + b, j + b) = typename M::value_type(i + j + 1);
    return A;
}

/// B(i, j) = n i + j: the issue's B = [[0,1],[2,3],[4,5]] at 3 x 2.
template <typename M>
M make_b(std::size_t k, std::size_t n) {
    constexpr std::size_t b = base_of<M>();
    M B(k, n);
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t j = 0; j < n; ++j) B(i + b, j + b) = typename M::value_type(n * i + j);
    return B;
}

/// C(i, j) of A B, counted from zero, for make_a and make_b.
double want(std::size_t i, std::size_t j, std::size_t k, std::size_t n) {
    double s = 0;
    for (std::size_t p = 0; p < k; ++p) s += double(i + p + 1) * double(n * p + j);
    return s;
}

template <typename M>
bool matches(const M& C, std::size_t k) {
    constexpr std::size_t b = base_of<M>();
    const std::size_t m = C.num_rows(), n = C.num_cols();
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j)
            if (double(C(i + b, j + b)) != want(i, j, k, n)) return false;
    return true;
}

/// mult(A, B, C) with A, B and C of the given types, at m x k times k x n.
template <typename MA, typename MB, typename MC>
bool product_matches(std::size_t m, std::size_t k, std::size_t n) {
    const auto A = make_a<MA>(m, k);
    const auto B = make_b<MB>(k, n);
    MC C(m, n);
    mult(A, B, C);
    return matches(C, k);
}

} // namespace

TEMPLATE_TEST_CASE("mult: one-based operands, one at a time and all at once (issue 1133)", "[mult][1133]",
                   float, double, std::int32_t) {
    using Z = mat::dense2D<TestType>;
    using O = mat::dense2D<TestType, one_rm>;
    using OC = mat::dense2D<TestType, one_cm>;
    // The issue's 2 x 3 times 3 x 2: 16 22 / 22 31.
    SECTION("the issue's table") {
        CHECK(want(0, 0, 3, 2) == 16);
        CHECK(want(1, 1, 3, 2) == 31);
        CHECK(product_matches<Z, Z, Z>(2, 3, 2));
        CHECK(product_matches<O, Z, Z>(2, 3, 2));
        CHECK(product_matches<Z, O, Z>(2, 3, 2));
        CHECK(product_matches<Z, Z, O>(2, 3, 2));
        CHECK(product_matches<O, O, O>(2, 3, 2));
    }
    // Large enough for the blocked, SIMD and threaded kernels (and BLAS, where
    // linked, for float and double).
    SECTION("past the small-matrix paths, in both orientations") {
        CHECK(product_matches<O, O, O>(67, 45, 53));
        CHECK(product_matches<OC, Z, O>(67, 45, 53));
        CHECK(product_matches<Z, OC, OC>(67, 45, 53));
        CHECK(product_matches<OC, OC, Z>(67, 45, 53));
    }
}

TEST_CASE("mult: a transposed one-based operand (issue 1133)", "[mult][1133]") {
    using O = mat::dense2D<double, one_rm>;
    // At is k x m, so trans(At) is A.
    O At(3, 2);
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 3; ++j) At(j + 1, i + 1) = double(i + j + 1);
    const auto B = make_b<O>(3, 2);
    mat::dense2D<double> C(2, 2);
    mult(trans(At), B, C);
    CHECK(matches(C, 3));
}

TEST_CASE("mult: A * B with one-based operands (issue 1133)", "[mult][1133]") {
    const auto A = make_a<mat::dense2D<double, one_rm>>(2, 3);
    const auto B = make_b<mat::dense2D<double>>(3, 2);
    mat::dense2D<double> C = A * B;
    CHECK(matches(C, 3));
}

TEST_CASE("mult: a one-based C over a one-based A reads A as it was (issue 1133)", "[mult][1133]") {
    // Square, so C = A A may be written into A: the zero-based views share
    // A's storage, so the overlap check still sends it through a temporary.
    using O = mat::dense2D<double, one_rm>;
    O A(3, 3);
    mat::dense2D<double> A0(3, 3), want_c(3, 3);
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j) A(i + 1, j + 1) = A0(i, j) = double(3 * i + j + 1);
    mult(A0, A0, want_c);
    mult(A, A, A);
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j) CHECK(A(i + 1, j + 1) == want_c(i, j));
}

TEMPLATE_TEST_CASE("mult: a one-based matrix times a vector (issue 1133)", "[mult][1133]", float, double,
                   std::int32_t) {
    // The issue's gemv: A one-based, x = 1, y = 6 9.
    SECTION("the issue's gemv, row- and column-major") {
        const auto A = make_a<mat::dense2D<TestType, one_rm>>(2, 3);
        const auto Ac = make_a<mat::dense2D<TestType, one_cm>>(2, 3);
        vec::dense_vector<TestType> x(3, TestType(1)), y(2), yc(2);
        mult(A, x, y);
        mult(Ac, x, yc);
        CHECK(y(0) == TestType(6));
        CHECK(y(1) == TestType(9));
        CHECK(yc(0) == TestType(6));
        CHECK(yc(1) == TestType(9));
    }
    SECTION("past the small-matrix paths") {
        const std::size_t m = 70, k = 45;
        const auto A = make_a<mat::dense2D<TestType, one_rm>>(m, k);
        const auto Ac = make_a<mat::dense2D<TestType, one_cm>>(m, k);
        vec::dense_vector<TestType> x(k, TestType(1)), y(m), yc(m);
        mult(A, x, y);
        mult(Ac, x, yc);
        bool ok = true;
        for (std::size_t i = 0; i < m; ++i) {
            // sum over j of (i + j + 1)
            const auto w = TestType(k * (i + 1) + k * (k - 1) / 2);
            ok = ok && y(i) == w && yc(i) == w;
        }
        CHECK(ok);
    }
    SECTION("A * x") {
        const auto A = make_a<mat::dense2D<TestType, one_rm>>(2, 3);
        vec::dense_vector<TestType> x(3, TestType(1));
        vec::dense_vector<TestType> y = A * x;
        CHECK(y(0) == TestType(6));
        CHECK(y(1) == TestType(9));
    }
    SECTION("a transposed one-based matrix: mult and operator*") {
        // At is 3 x 2, so trans(At) is the issue's A.
        mat::dense2D<TestType, one_rm> At(3, 2);
        for (std::size_t i = 0; i < 2; ++i)
            for (std::size_t j = 0; j < 3; ++j) At(j + 1, i + 1) = TestType(i + j + 1);
        vec::dense_vector<TestType> x(3, TestType(1)), y(2);
        mult(trans(At), x, y);
        vec::dense_vector<TestType> z = trans(At) * x;
        CHECK(y(0) == TestType(6));
        CHECK(y(1) == TestType(9));
        CHECK(z(0) == TestType(6));
        CHECK(z(1) == TestType(9));
    }
}

TEST_CASE("mult: views over a one-based matrix pass its indices through (issue 1133)", "[mult][1133]") {
    // The same 4 x 4 values, one zero-based and one one-based: each view of the
    // one-based matrix must multiply as the same view of the zero-based one.
    const std::size_t n = 4;
    mat::dense2D<double> Z(n, n);
    mat::dense2D<double, one_rm> O(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) Z(i, j) = O(i + 1, j + 1) = double(n * i + j + 1);
    const auto B = make_b<mat::dense2D<double>>(n, 3);
    vec::dense_vector<double> x(n);
    for (std::size_t i = 0; i < n; ++i) x(i) = double(i + 1);

    auto same = [&](const auto& vz, const auto& vo) {
        mat::dense2D<double> Cz(n, 3), Co(n, 3);
        mult(vz, B, Cz);
        mult(vo, B, Co);
        vec::dense_vector<double> yz(n), yo(n);
        mult(vz, x, yz);
        mult(vo, x, yo);
        const vec::dense_vector<double> sz = vz * x, so = vo * x;
        bool ok = true;
        for (std::size_t i = 0; i < n; ++i) {
            ok = ok && yz(i) == yo(i) && sz(i) == so(i) && yz(i) == sz(i);
            for (std::size_t j = 0; j < 3; ++j) ok = ok && Cz(i, j) == Co(i, j);
        }
        return ok;
    };
    CHECK(same(upper(Z), upper(O)));
    CHECK(same(lower(Z), lower(O)));
    CHECK(same(strict_upper(Z), strict_upper(O)));
    CHECK(same(hermitian(Z), hermitian(O)));
    CHECK(same(banded(Z, 1, 1), banded(O, 1, 1)));
}

TEST_CASE("mapped: a map over a one-based matrix holds its indices (issue 1133)", "[mult][1133]") {
    // A map entry is an index of the matrix: 1 to n for a one-based one. The
    // view itself is indexed from 0, by position in its maps.
    using O = mat::dense2D<double, one_rm>;
    O A(3, 3);
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j) A(i + 1, j + 1) = double(3 * i + j + 1);
    // Rows 3 and 1, columns 2 and 3: [[8, 9], [2, 3]].
    const auto V = mapped(A, std::vector<std::size_t>{3, 1}, std::vector<std::size_t>{2, 3});
    CHECK(V(0, 0) == 8);
    CHECK(V(1, 1) == 3);
    CHECK_THROWS_AS(mapped(A, std::vector<std::size_t>{0}, std::vector<std::size_t>{1}), std::out_of_range);
    CHECK_THROWS_AS(mapped(A, std::vector<std::size_t>{1}, std::vector<std::size_t>{4}), std::out_of_range);

    vec::dense_vector<double> x(2, 1.0), y(2), r(2);
    const vec::dense_vector<double> z = V * x;
    mult(V, x, y);
    row_sum(V, r);
    CHECK(z(0) == 17);
    CHECK(z(1) == 5);
    CHECK(y(0) == 17);
    CHECK(y(1) == 5);
    CHECK(r(0) == 17);
    CHECK(r(1) == 5);
}

TEST_CASE("mult: expressions over one-based matrices (issue 1133)", "[mult][1133]") {
    // An expression has its operands' base: 2.0 * A, A + A and -A over a
    // one-based A are read from 1, and the gemm's dense copy of them is
    // zero-based.
    using O = mat::dense2D<double, one_rm>;
    const auto A = make_a<O>(2, 3);
    const auto A0 = make_a<mat::dense2D<double>>(2, 3);
    const auto B = make_b<mat::dense2D<double>>(3, 2);
    const auto B1 = make_b<O>(3, 2);
    vec::dense_vector<double> x(3, 1.0), y(2);

    mat::dense2D<double> C(2, 2), C2(2, 2);
    mult(2.0 * A, B, C);
    mult(A0, B, C2);
    O C1(2, 2);
    mult(A + A, B1, C1);   // a one-based C too: the adaptor, then the dense copy
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 2; ++j) {
            CHECK(C(i, j) == 2 * C2(i, j));
            CHECK(C1(i + 1, j + 1) == 2 * C2(i, j));
        }
    mult(-A, x, y);
    CHECK(y(0) == -6);
    CHECK(y(1) == -9);
    const vec::dense_vector<double> z = (A + A) * x;
    CHECK(z(0) == 12);
    CHECK(z(1) == 18);
}

TEST_CASE("mat_mat_times_expr: one-based operands count the inner index from 1 (issue 1133)", "[mult][1133]") {
    using O = mat::dense2D<double, one_rm>;
    const auto A = make_a<O>(2, 3);
    const auto B = make_b<O>(3, 2);
    const mat::expr::mat_mat_times_expr<const O&, const O&> P(A, B);
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 2; ++j) CHECK(P(i + 1, j + 1) == want(i, j, 3, 2));
}

TEMPLATE_TEST_CASE("mult: a y over the matrix behind an expression reads it as it was (issue 1133)", "[mult][1133]",
                   (mat::dense2D<double>), (mat::dense2D<double, one_rm>)) {
    // y is A's second row. Read lazily, the kernel wrote y(0) into A before
    // it read that row: [6, 20] for [6, 14]. The gemv now evaluates the
    // expression into a dense copy first, as the gemm does (issue 886).
    constexpr std::size_t b = base_of<TestType>();
    TestType A(2, 2);
    A(0 + b, 0 + b) = 1;
    A(0 + b, 1 + b) = 2;
    A(1 + b, 0 + b) = 3;
    A(1 + b, 1 + b) = 4;
    vec::dense_vector<double> x(2, 1.0);
    vec::dense_vector<double> y(2, A.data() + 2);
    mult(A + A, x, y);
    CHECK(y(0) == 6);
    CHECK(y(1) == 14);
    CHECK(A(1 + b, 0 + b) == 6);   // y wrote A's storage
    A(1 + b, 0 + b) = 3;
    A(1 + b, 1 + b) = 4;
    mult<long double>(A + A, x, y);   // the scalar kernel
    CHECK(y(0) == 6);
    CHECK(y(1) == 14);
}

TEST_CASE("mult: a float matrix times double vectors takes the generic gemv (issue 1133)", "[mult][1133]") {
    // ?gemv takes a matrix and vectors of one type. With BLAS linked, a float
    // matrix with double vectors reached the BLAS call and did not compile;
    // the expression's dense copy above made A + A one. All three take the
    // generic kernel.
    mat::dense2D<float> A(2, 2);
    mat::dense2D<float, one_rm> A1(2, 2);
    A(0, 0) = A1(1, 1) = 1;
    A(0, 1) = A1(1, 2) = 2;
    A(1, 0) = A1(2, 1) = 3;
    A(1, 1) = A1(2, 2) = 4;
    vec::dense_vector<double> x(2, 1.0), y(2), y1(2), ye(2);
    mult(A, x, y);
    mult(A1, x, y1);
    mult(A + A, x, ye);
    CHECK(y(0) == 3);
    CHECK(y(1) == 7);
    CHECK(y1(0) == 3);
    CHECK(y1(1) == 7);
    CHECK(ye(0) == 6);
    CHECK(ye(1) == 14);
}
