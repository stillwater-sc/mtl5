// convert, project_onto and embed_into with one-based (f_index) matrices
// (issue 1143). convert read its source, and wrote its destination, from
// index 0: for f_index that is to_internal(0) = SIZE_MAX, out_of_range with
// bounds checking on, undefined without. The matrix overloads of project_onto
// and embed_into took only dense2D<Source> with the default parameters, so a
// one-based or column-major source found no overload. convert now addresses
// each side from its own base, by position; project_onto and embed_into take
// any host dense2D and return one with its orientation and index base.
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_template_test_macros.hpp>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <mtl/mtl.hpp>

using namespace mtl;

namespace {

using one_rm = mat::parameters<tag::row_major, mtl::detail::f_index>;
using one_cm = mat::parameters<tag::col_major, mtl::detail::f_index>;
using zero_cm = mat::parameters<tag::col_major>;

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
        for (std::size_t j = 0; j < n; ++j) A(i + b, j + b) = typename M::value_type(n * i + j + 1);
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

auto elem(std::size_t n) {
    return [n](std::size_t i, std::size_t j) { return double(n * i + j + 1); };
}

} // namespace

TEMPLATE_TEST_CASE("convert across index bases (issue 1143)", "[convert][index_base]", one_rm, one_cm) {
    using A1 = mat::dense2D<double, TestType>;
    using F1 = mat::dense2D<float, TestType>;
    const auto A = make<A1>(3);
    const auto Z = make<mat::dense2D<double>>(3);
    const auto e = elem(3);

    SECTION("one-based source, zero-based destination") {
        mat::dense2D<float> C(3, 3);
        convert(A, C);
        CHECK(holds(C, 3, e));
    }
    SECTION("zero-based source, one-based destination") {
        F1 D(3, 3);
        convert(Z, D);
        CHECK(holds(D, 3, e));
    }
    SECTION("both one-based") {
        F1 D(3, 3);
        convert(A, D);
        CHECK(holds(D, 3, e));
    }
    SECTION("out of place: convert<float>(A) is zero-based") {
        const auto C = convert<float>(A);
        STATIC_REQUIRE(std::is_same_v<std::remove_cvref_t<decltype(C)>, mat::dense2D<float>>);
        CHECK(holds(C, 3, e));
    }
    SECTION("a view of a one-based matrix: trans(A)") {
        mat::dense2D<float> C(3, 3);
        convert(trans(A), C);
        CHECK(holds(C, 3, [&](auto i, auto j) { return e(j, i); }));
    }
}

TEMPLATE_TEST_CASE("project_onto and embed_into keep a one-based source's index base (issue 1143)",
                   "[projection][index_base]", one_rm, one_cm, zero_cm) {
    using A1 = mat::dense2D<double, TestType>;
    const auto A = make<A1>(3);
    const auto e = elem(3);

    SECTION("project_onto<float>") {
        const auto P = project_onto<float>(A);
        using R = std::remove_cvref_t<decltype(P)>;
        STATIC_REQUIRE(std::is_same_v<typename R::index_type, typename TestType::index_type>);
        STATIC_REQUIRE(std::is_same_v<typename R::orientation, typename TestType::orientation>);
        STATIC_REQUIRE(std::is_same_v<typename R::value_type, float>);
        CHECK(holds(P, 3, e));
    }
    SECTION("scaled project_onto<std::int8_t> saturates") {
        const auto P = project_onto<std::int8_t>(A, 20.0);   // 20 * (1..9): 20..180, clamped at 127
        CHECK(holds(P, 3, [&](auto i, auto j) {
            const double v = 20.0 * e(i, j);
            return static_cast<std::int8_t>(v > 127.0 ? 127.0 : v);
        }));
    }
    SECTION("embed_into<double> of a float source") {
        const auto F = make<mat::dense2D<float, TestType>>(3);
        const auto E = embed_into<double>(F);
        using R = std::remove_cvref_t<decltype(E)>;
        STATIC_REQUIRE(std::is_same_v<typename R::index_type, typename TestType::index_type>);
        STATIC_REQUIRE(std::is_same_v<typename R::orientation, typename TestType::orientation>);
        CHECK(holds(E, 3, e));
    }
    SECTION("scaled embed_into<double> of an int8 source") {
        const auto Q = make<mat::dense2D<std::int8_t, TestType>>(3);
        const auto E = embed_into<double>(Q, 0.5);
        CHECK(holds(E, 3, [&](auto i, auto j) { return 0.5 * e(i, j); }));
    }
}

TEST_CASE("project_onto of a default dense2D still returns dense2D<Target> (issue 1143)", "[projection]") {
    const auto Z = make<mat::dense2D<double>>(2);
    const auto P = project_onto<float>(Z);
    STATIC_REQUIRE(std::is_same_v<std::remove_cvref_t<decltype(P)>, mat::dense2D<float>>);
    CHECK(holds(P, 2, elem(2)));
}
