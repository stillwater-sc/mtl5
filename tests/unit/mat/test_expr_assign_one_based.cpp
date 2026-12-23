// Assigning a matrix expression when either side is one-based (f_index)
// (issue 1142). dense2D's expression constructor, operator=, += and -=, and
// fused_assign, fused_plus_assign and evaluate, read the expression and wrote
// the target from index 0. For f_index that is to_internal(0) = SIZE_MAX, so
// every case below threw out_of_range with bounds checking on, and was
// undefined without it. Each side is now addressed from its own base, by
// position: the (r, c)-th element counted from 0.
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_template_test_macros.hpp>

#include <cstddef>

#include <mtl/mtl.hpp>

using namespace mtl;

namespace {

using one_rm = mat::parameters<tag::row_major, mtl::detail::f_index>;
using one_cm = mat::parameters<tag::col_major, mtl::detail::f_index>;

template <typename M>
constexpr std::size_t base_of() {
    return M::index_type::base;
}

/// An n x n matrix with element (i, j), counted from 0, equal to n i + j + 1,
/// set through M's own index base: [[1,2],[3,4]] at n = 2.
template <typename M>
M make(std::size_t n) {
    constexpr std::size_t b = base_of<M>();
    M A(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) A(i + b, j + b) = double(n * i + j + 1);
    return A;
}

/// Whether M's (i, j)-th element, counted from 0, is f(i, j) for every i, j.
template <typename M, typename F>
bool holds(const M& A, std::size_t n, F f) {
    constexpr std::size_t b = base_of<M>();
    if (A.num_rows() != n || A.num_cols() != n) return false;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            if (A(i + b, j + b) != f(i, j)) return false;
    return true;
}

/// n i + j + 1: the element make() sets.
auto elem(std::size_t n) {
    return [n](std::size_t i, std::size_t j) { return double(n * i + j + 1); };
}

} // namespace

TEMPLATE_TEST_CASE("expression constructor reads a one-based expression from its base (issue 1142)",
                   "[mat][expr][index_base]", one_rm, one_cm) {
    using A1 = mat::dense2D<double, TestType>;
    const auto A = make<A1>(2);
    const auto e = elem(2);

    SECTION("zero-based target") {
        const mat::dense2D<double> C = 2.0 * A;
        CHECK(holds(C, 2, [&](auto i, auto j) { return 2.0 * e(i, j); }));
    }
    SECTION("one-based target") {
        const A1 D = A + A;
        CHECK(holds(D, 2, [&](auto i, auto j) { return 2.0 * e(i, j); }));
    }
    SECTION("over a view: 2.0 * trans(A)") {
        const mat::dense2D<double> C = 2.0 * trans(A);
        CHECK(holds(C, 2, [&](auto i, auto j) { return 2.0 * e(j, i); }));
    }
}

TEMPLATE_TEST_CASE("operator= of an expression, across index bases (issue 1142)",
                   "[mat][expr][index_base]", one_rm, one_cm) {
    using A1 = mat::dense2D<double, TestType>;
    const auto A = make<A1>(2);
    const auto Z = make<mat::dense2D<double>>(2);
    const auto e = elem(2);
    const auto twice = [&](std::size_t i, std::size_t j) { return 2.0 * e(i, j); };

    SECTION("zero-based target, one-based expression") {
        mat::dense2D<double> C(2, 2);
        C = A + A;
        CHECK(holds(C, 2, twice));
    }
    SECTION("one-based target, zero-based expression") {
        A1 D(2, 2);
        D = 2.0 * Z;
        CHECK(holds(D, 2, twice));
    }
    SECTION("one-based target, one-based expression") {
        A1 D(2, 2);
        D = A + A;
        CHECK(holds(D, 2, twice));
    }
    SECTION("one-based target resized by the assignment") {
        A1 D(1, 1);
        D = -A;
        CHECK(holds(D, 2, [&](auto i, auto j) { return -e(i, j); }));
    }
}

TEMPLATE_TEST_CASE("+= and -= of an expression, across index bases (issue 1142)",
                   "[mat][expr][index_base]", one_rm, one_cm) {
    using A1 = mat::dense2D<double, TestType>;
    const auto A = make<A1>(2);
    const auto Z = make<mat::dense2D<double>>(2);
    const auto e = elem(2);

    SECTION("one-based target") {
        A1 D = make<A1>(2);
        D += 2.0 * Z;
        CHECK(holds(D, 2, [&](auto i, auto j) { return 3.0 * e(i, j); }));
        D -= A + A;
        CHECK(holds(D, 2, e));
    }
    SECTION("zero-based target") {
        mat::dense2D<double> C = make<mat::dense2D<double>>(2);
        C += 2.0 * A;
        CHECK(holds(C, 2, [&](auto i, auto j) { return 3.0 * e(i, j); }));
        C -= A + A;
        CHECK(holds(C, 2, e));
    }
}

TEMPLATE_TEST_CASE("an aliased one-based assignment goes through its temporary by position (issue 1142)",
                   "[mat][expr][index_base][alias]", one_rm, one_cm) {
    using A1 = mat::dense2D<double, TestType>;
    const auto e = elem(3);
    const auto sym = [&](std::size_t i, std::size_t j) { return e(i, j) + e(j, i); };

    SECTION("A = A + trans(A)") {
        auto A = make<A1>(3);
        A = A + trans(A);
        CHECK(holds(A, 3, sym));   // [[2,6,10],[6,10,14],[10,14,18]]
    }
    SECTION("A += 1.0 * trans(A)") {
        auto A = make<A1>(3);
        A += 1.0 * trans(A);
        CHECK(holds(A, 3, sym));
    }
    SECTION("A -= 1.0 * trans(A)") {
        auto A = make<A1>(3);
        A -= 1.0 * trans(A);
        CHECK(holds(A, 3, [&](auto i, auto j) { return e(i, j) - e(j, i); }));
    }
}

TEMPLATE_TEST_CASE("fused_assign, fused_plus_assign and evaluate across index bases (issue 1142)",
                   "[mat][expr][index_base][fuse]", one_rm, one_cm) {
    using A1 = mat::dense2D<double, TestType>;
    const auto A = make<A1>(2);
    const auto Z = make<mat::dense2D<double>>(2);
    const auto e = elem(2);
    const auto twice = [&](std::size_t i, std::size_t j) { return 2.0 * e(i, j); };

    SECTION("evaluate of a one-based expression") {
        const auto C = mtl::evaluate(A + A);
        CHECK(holds(C, 2, twice));
    }
    SECTION("fused_assign into a one-based target") {
        A1 D(2, 2);
        mtl::fused_assign(D, 2.0 * Z);
        CHECK(holds(D, 2, twice));
    }
    SECTION("fused_assign of a one-based expression") {
        mat::dense2D<double> C(2, 2);
        mtl::fused_assign(C, A + A);
        CHECK(holds(C, 2, twice));
    }
    SECTION("fused_assign through the temporary: aliased and resized") {
        auto B = make<A1>(2);
        mtl::fused_assign(B, 1.0 * trans(B));
        CHECK(holds(B, 2, [&](auto i, auto j) { return e(j, i); }));
        A1 D(1, 1);
        mtl::fused_assign(D, A + A);
        CHECK(holds(D, 2, twice));
    }
    SECTION("fused_plus_assign, in place and aliased") {
        A1 D = make<A1>(2);
        mtl::fused_plus_assign(D, 2.0 * Z);
        CHECK(holds(D, 2, [&](auto i, auto j) { return 3.0 * e(i, j); }));
        auto B = make<A1>(2);
        mtl::fused_plus_assign(B, trans(B) * 1.0);
        CHECK(holds(B, 2, [&](auto i, auto j) { return e(i, j) + e(j, i); }));
    }
}
