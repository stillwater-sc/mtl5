// mult_strided_batched and mult_batched on the host (#1119): every
// transpose combination against a per-product reference, alpha and beta,
// what beta == 0 and alpha == 0 leave unread, orientations and index bases,
// results over an input's storage, and the refusals.
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <ranges>
#include <span>
#include <stdexcept>
#include <vector>

#include <mtl/mtl.hpp>

using namespace mtl;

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

// A read-only matrix that counts its element reads, with no storage the
// alias checks can see.
struct counted {
    using value_type      = double;
    using size_type       = std::size_t;
    using const_reference = double;
    using reference       = double;
    std::size_t rows, cols;
    static inline std::size_t reads = 0;
    size_type num_rows() const { return rows; }
    size_type num_cols() const { return cols; }
    size_type size() const { return rows * cols; }
    double operator()(std::size_t, std::size_t) const { ++reads; return 1.0; }
};

// A row-major adapter over a padded buffer: row r starts at data() + pitch*r.
// It has data(), so its storage is visible, but its rows are not packed.
struct padded {
    using value_type      = double;
    using size_type       = std::size_t;
    using const_reference = const double&;
    using reference       = double&;
    using orientation     = tag::row_major;
    using memory_space    = mtl::memory_space::host;
    double* p;
    std::size_t rows, cols, pitch;
    size_type num_rows() const { return rows; }
    size_type num_cols() const { return cols; }
    size_type size() const { return rows * cols; }
    double* data() const { return p; }
    double& operator()(std::size_t r, std::size_t c) const { return p[r * pitch + c]; }
};

// Whether mult_batched takes results in a range of type RC.
template <typename RC>
concept batched_result = requires(const std::vector<mat::dense2D<double>>& w, RC& c) { mult_batched(w, w, c); };

// Whether mult_strided_batched takes a C of type MC.
template <typename MC>
concept strided_result = requires(const mat::dense2D<double>& w, MC& c) { mult_strided_batched(w, w, c, std::size_t(1)); };

namespace {

// Small integers, so every product and sum below is exact in double.
template <typename M>
void fill(M& X, int seed) {
    constexpr std::size_t b = mtl::detail::index_base_of<M>();
    for (std::size_t r = 0; r < std::size_t(X.num_rows()); ++r)
        for (std::size_t c = 0; c < std::size_t(X.num_cols()); ++c)
            X(r + b, c + b) = double(int((r * 7 + c * 3 + std::size_t(seed)) % 11) - 5);
}

// Element (r, c) of op(X_i), X stacked along its rows, rows_per rows each.
template <typename M>
double op_at(const M& X, std::size_t i, std::size_t rows_per, gemm_op op, std::size_t r, std::size_t c) {
    constexpr std::size_t b = mtl::detail::index_base_of<M>();
    return op == gemm_op::trans ? X(i * rows_per + c + b, r + b) : X(i * rows_per + r + b, c + b);
}

// The strided product, element by element: C_i = alpha op(A_i) op(B_i) + beta C_i.
template <typename MA, typename MB, typename MC>
mat::dense2D<double> reference(double alpha, const MA& A, gemm_op oa, const MB& B, gemm_op ob, double beta,
                               const MC& C, std::size_t batch) {
    constexpr std::size_t bc = mtl::detail::index_base_of<MC>();
    const std::size_t ra = A.num_rows() / batch, rb = B.num_rows() / batch, m = C.num_rows() / batch;
    const std::size_t n = C.num_cols(), k = oa == gemm_op::trans ? ra : A.num_cols();
    mat::dense2D<double> R(batch * m, n);
    for (std::size_t i = 0; i < batch; ++i)
        for (std::size_t r = 0; r < m; ++r)
            for (std::size_t c = 0; c < n; ++c) {
                double s = 0;
                for (std::size_t l = 0; l < k; ++l) s += op_at(A, i, ra, oa, r, l) * op_at(B, i, rb, ob, l, c);
                R(i * m + r, c) = alpha * s + (beta == 0 ? 0.0 : beta * C(i * m + r + bc, c + bc));
            }
    return R;
}

template <typename MC>
bool equal(const MC& C, const mat::dense2D<double>& R) {
    constexpr std::size_t b = mtl::detail::index_base_of<MC>();
    for (std::size_t r = 0; r < R.num_rows(); ++r)
        for (std::size_t c = 0; c < R.num_cols(); ++c)
            if (!(double(C(r + b, c + b)) == R(r, c))) return false;
    return true;
}

constexpr std::size_t batch = 3, m = 4, n = 5, k = 6;

// A and B stacked for the given transposes: op(A_i) is m x k, op(B_i) k x n.
template <typename M = mat::dense2D<double>>
M stacked_a(gemm_op oa) { M A(batch * (oa == gemm_op::trans ? k : m), oa == gemm_op::trans ? m : k); fill(A, 1); return A; }
template <typename M = mat::dense2D<double>>
M stacked_b(gemm_op ob) { M B(batch * (ob == gemm_op::trans ? n : k), ob == gemm_op::trans ? k : n); fill(B, 2); return B; }

} // namespace

TEST_CASE("mult_strided_batched: every transpose, alpha and beta", "[mult_batched][1119]") {
    for (const gemm_op oa : {gemm_op::none, gemm_op::trans})
        for (const gemm_op ob : {gemm_op::none, gemm_op::trans}) {
            INFO("op_a " << int(oa) << ", op_b " << int(ob));
            const auto A = stacked_a(oa);
            const auto B = stacked_b(ob);
            mat::dense2D<double> C(batch * m, n);
            fill(C, 3);
            const auto want = reference(0.5, A, oa, B, ob, -2.0, C, batch);
            mult_strided_batched(0.5, A, B, -2.0, C, batch, oa, ob);
            CHECK(equal(C, want));
        }
    // The short form: alpha 1, beta 0, no transposes.
    const auto A = stacked_a(gemm_op::none);
    const auto B = stacked_b(gemm_op::none);
    mat::dense2D<double> C(batch * m, n);
    const auto want = reference(1.0, A, gemm_op::none, B, gemm_op::none, 0.0, C, batch);
    mult_strided_batched(A, B, C, batch);
    CHECK(equal(C, want));
}

TEST_CASE("mult_strided_batched: beta == 0 does not read C, alpha == 0 does not read A or B", "[mult_batched][1119]") {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    auto A = stacked_a(gemm_op::none);
    auto B = stacked_b(gemm_op::none);
    mat::dense2D<double> C(batch * m, n);
    for (std::size_t r = 0; r < C.num_rows(); ++r)
        for (std::size_t c = 0; c < n; ++c) C(r, c) = nan;
    mult_strided_batched(1.0, A, B, 0.0, C, batch);
    CHECK(equal(C, reference(1.0, A, gemm_op::none, B, gemm_op::none, 0.0, C, batch)));
    const auto C0 = C;
    A(0, 0) = nan;
    B(1, 1) = nan;
    mult_strided_batched(0.0, A, B, 3.0, C, batch);
    bool scaled = true;
    for (std::size_t r = 0; r < C.num_rows(); ++r)
        for (std::size_t c = 0; c < n; ++c) scaled = scaled && C(r, c) == 3.0 * C0(r, c);
    CHECK(scaled);
    // An empty inner dimension: C = beta C too.
    mat::dense2D<double> E(batch * m, 0), F(0, n);
    mult_strided_batched(1.0, E, F, 2.0, C, batch);
    CHECK(C(1, 1) == 6.0 * C0(1, 1));
}

TEST_CASE("mult_strided_batched: column-major, one-based and float operands", "[mult_batched][1119]") {
    using CM = mat::dense2D<double, mat::parameters<tag::col_major>>;
    using OB = mat::dense2D<double, mat::parameters<tag::row_major, mtl::detail::f_index>>;
    for (const gemm_op oa : {gemm_op::none, gemm_op::trans})
        for (const gemm_op ob : {gemm_op::none, gemm_op::trans}) {
            INFO("op_a " << int(oa) << ", op_b " << int(ob));
            const auto A = stacked_a<CM>(oa);
            const auto B = stacked_b<OB>(ob);
            CM C(batch * m, n);
            fill(C, 3);
            const auto want = reference(2.0, A, oa, B, ob, 1.0, C, batch);
            mult_strided_batched(2.0, A, B, 1.0, C, batch, oa, ob);
            CHECK(equal(C, want));
            OB D(batch * m, n);
            fill(D, 4);
            const auto want_d = reference(1.0, A, oa, B, ob, -1.0, D, batch);
            mult_strided_batched(1.0, A, B, -1.0, D, batch, oa, ob);
            CHECK(equal(D, want_d));
        }
    mat::dense2D<float> A(batch * m, k), B(batch * k, n), C(batch * m, n);
    fill(A, 1);
    fill(B, 2);
    mult_strided_batched(A, B, C, batch);
    CHECK(equal(C, reference(1.0, A, gemm_op::none, B, gemm_op::none, 0.0, C, batch)));
}

TEST_CASE("mult_strided_batched: a result over an input's storage reads the input as it was", "[mult_batched][1119]") {
    // Square products, C the same object as A, then as B.
    mat::dense2D<double> A(batch * 4, 4), B(batch * 4, 4);
    fill(A, 1);
    fill(B, 2);
    auto C = A;
    const auto want_a = reference(1.0, A, gemm_op::none, B, gemm_op::trans, 0.0, C, batch);
    mult_strided_batched(1.0, C, B, 0.0, C, batch, gemm_op::none, gemm_op::trans);
    CHECK(equal(C, want_a));
    auto D = B;
    const auto want_b = reference(1.0, A, gemm_op::trans, B, gemm_op::none, 0.0, D, batch);
    mult_strided_batched(1.0, A, D, 0.0, D, batch, gemm_op::trans, gemm_op::none);
    CHECK(equal(D, want_b));
}

TEST_CASE("mult_strided_batched: a result without contiguous storage, and alpha in C", "[mult_batched][1119]") {
    // Stacked 1 x 1 products: C = [2 * 4, 3 * 5].
    mat::dense2D<double> A = {{2}, {3}}, B = {{4}, {5}};
    row_lists L(2, 1);
    mult_strided_batched(1.0, A, B, 0.0, L, 2);
    CHECK(L(0, 0) == 8);
    CHECK(L(1, 0) == 15);
    std::vector<row_lists> Ls(2, row_lists(1, 1));
    std::vector<mat::dense2D<double>> As = {mat::dense2D<double>{{2}}, mat::dense2D<double>{{3}}};
    std::vector<mat::dense2D<double>> Bs = {mat::dense2D<double>{{4}}, mat::dense2D<double>{{5}}};
    mult_batched(1.0, As, Bs, 0.0, Ls);
    CHECK(Ls[1](0, 0) == 15);
    // alpha an element of C: read once, before the first product changes it.
    mat::dense2D<double> C = {{2}, {7}};
    mult_strided_batched(C(0, 0), A, B, 0.0, C, 2);
    CHECK(C(0, 0) == 16);
    CHECK(C(1, 0) == 30);
    std::vector<mat::dense2D<double>> Cs = {mat::dense2D<double>{{2}}, mat::dense2D<double>{{7}}};
    mult_batched(Cs[0](0, 0), As, Bs, 0.0, Cs);
    CHECK(Cs[1](0, 0) == 30);
}

TEST_CASE("mult_batched: results through a view with a mutable callable", "[mult_batched][1119]") {
    // A transform_view whose callable is not const cannot be iterated as
    // const; the results are still written through it.
    std::vector<mat::dense2D<double>> As = {mat::dense2D<double>{{2}}, mat::dense2D<double>{{3}}};
    std::vector<mat::dense2D<double>> Bs = {mat::dense2D<double>{{4}}, mat::dense2D<double>{{5}}};
    mat::dense2D<double> X(1, 1), Y(1, 1);
    std::array<mat::dense2D<double>*, 2> out{&X, &Y};
    int calls = 0;
    mult_batched(As, Bs, out | std::views::transform([calls](auto* p) mutable -> mat::dense2D<double>& {
                             ++calls;
                             return *p;
                         }));
    CHECK(X(0, 0) == 8);
    CHECK(Y(0, 0) == 15);
}

TEST_CASE("mult_batched: alpha == 0 copies no input, and results returned by value", "[mult_batched][1119]") {
    // alpha == 0: neither form reads A, not even to copy it, though C's
    // storage cannot be told apart from A's.
    counted A{batch * m, k};
    mat::dense2D<double> B(batch * k, n), C(batch * m, n);
    fill(B, 2);
    counted::reads = 0;
    mult_strided_batched(0.0, A, B, 0.0, C, batch);
    CHECK(counted::reads == 0);
    CHECK(C(2, 3) == 0.0);
    std::vector<counted> As(2, counted{m, k});
    std::vector<mat::dense2D<double>> Bs(2, mat::dense2D<double>(k, n)), Cs(2, mat::dense2D<double>(m, n));
    mult_batched(0.0, As, Bs, 0.0, Cs);
    CHECK(counted::reads == 0);
    // Results that a view returns by value: dense2D views over a buffer.
    std::vector<mat::dense2D<double>> P = {mat::dense2D<double>{{2}}, mat::dense2D<double>{{3}}};
    std::vector<mat::dense2D<double>> Q = {mat::dense2D<double>{{4}}, mat::dense2D<double>{{5}}};
    std::vector<double> buf(2, 0.0);
    mult_batched(P, Q, std::views::iota(0, 2) | std::views::transform([&buf](int i) {
                           return mat::dense2D<double>(1, 1, buf.data() + i);
                       }));
    CHECK(buf[0] == 8);
    CHECK(buf[1] == 15);
}

TEST_CASE("mult_strided_batched: padded rows, and read-only results", "[mult_batched][1119]") {
    // A 2x1 operand over {2, 99, 3, 99}, pitch 2, batch 2: products 2*4 and
    // 3*5. Taking its rows as packed would read the 99.
    std::vector<double> a = {2, 99, 3, 99}, c = {0, -1, 0, -1};
    padded A{a.data(), 2, 1, 2}, C{c.data(), 2, 1, 2};
    mat::dense2D<double> B{{4}, {5}};
    mult_strided_batched(A, B, C, 2);
    CHECK(c[0] == 8);
    CHECK(c[2] == 15);
    CHECK(c[1] == -1); // the padding is not written
    CHECK(c[3] == -1);
    // A const matrix or a read-only view is not a result.
    using RO = decltype(mat::const_view(std::size_t(1), std::size_t(1), static_cast<const double*>(nullptr)));
    static_assert(!strided_result<const mat::dense2D<double>>);
    static_assert(!strided_result<RO>);
    static_assert(strided_result<mat::dense2D<double>>);
    // Likewise a range of results that yields const matrices.
    static_assert(!batched_result<const std::vector<mat::dense2D<double>>>);
    static_assert(!batched_result<std::span<const mat::dense2D<double>>>);
    static_assert(batched_result<std::vector<mat::dense2D<double>>>);
    static_assert(batched_result<std::span<mat::dense2D<double>>>);
}

TEST_CASE("mult_strided_batched: the refusals", "[mult_batched][1119]") {
    mat::dense2D<double> A(batch * m, k), B(batch * k, n), C(batch * m, n), C2(batch * m, n + 1), A5(batch * m + 1, k);
    CHECK_THROWS_AS(mult_strided_batched(A, B, C2, batch), std::invalid_argument);
    CHECK_THROWS_AS(mult_strided_batched(A5, B, C, batch), std::invalid_argument);
    CHECK_THROWS_AS(mult_strided_batched(A, B, C, 0), std::invalid_argument);
    CHECK_THROWS_AS(mult_strided_batched(1.0, A, B, 0.0, C, batch, gemm_op::trans, gemm_op::none), std::invalid_argument);
    mat::dense2D<double> E(0, k), F(0, n), G(0, n);
    mult_strided_batched(E, F, G, 0);   // nothing, and nothing to refuse
}

TEST_CASE("mult_batched: ranges of matrices", "[mult_batched][1119]") {
    for (const gemm_op oa : {gemm_op::none, gemm_op::trans})
        for (const gemm_op ob : {gemm_op::none, gemm_op::trans}) {
            INFO("op_a " << int(oa) << ", op_b " << int(ob));
            const auto SA = stacked_a(oa);
            const auto SB = stacked_b(ob);
            mat::dense2D<double> SC(batch * m, n);
            fill(SC, 3);
            const auto want = reference(0.25, SA, oa, SB, ob, 4.0, SC, batch);
            std::vector<mat::dense2D<double>> A, B, C;
            const std::size_t ra = SA.num_rows() / batch, rb = SB.num_rows() / batch;
            for (std::size_t i = 0; i < batch; ++i) {
                A.emplace_back(ra, SA.num_cols());
                B.emplace_back(rb, SB.num_cols());
                C.emplace_back(m, n);
                for (std::size_t r = 0; r < ra; ++r) for (std::size_t c = 0; c < SA.num_cols(); ++c) A[i](r, c) = SA(i * ra + r, c);
                for (std::size_t r = 0; r < rb; ++r) for (std::size_t c = 0; c < SB.num_cols(); ++c) B[i](r, c) = SB(i * rb + r, c);
                for (std::size_t r = 0; r < m; ++r) for (std::size_t c = 0; c < n; ++c) C[i](r, c) = SC(i * m + r, c);
            }
            mult_batched(0.25, A, B, 4.0, std::span(C), oa, ob);
            bool same = true;
            for (std::size_t i = 0; i < batch; ++i)
                for (std::size_t r = 0; r < m; ++r)
                    for (std::size_t c = 0; c < n; ++c) same = same && C[i](r, c) == want(i * m + r, c);
            CHECK(same);
        }
}

TEST_CASE("mult_batched: results over inputs, and the refusals", "[mult_batched][1119]") {
    std::vector<mat::dense2D<double>> A(2, mat::dense2D<double>(3, 3)), B(2, mat::dense2D<double>(3, 3));
    fill(A[0], 1);
    fill(A[1], 2);
    fill(B[0], 3);
    fill(B[1], 4);
    // C_0 is A_1 and C_1 is A_0: each product reads the A it was given.
    const auto A0 = A[0], A1 = A[1];
    mat::dense2D<double> P0(3, 3), P1(3, 3);
    mult(A0, B[0], P0);
    mult(A1, B[1], P1);
    std::vector<mat::dense2D<double>> C;
    C.push_back(mat::dense2D<double>(3, 3, &A[1](0, 0)));
    C.push_back(mat::dense2D<double>(3, 3, &A[0](0, 0)));
    mult_batched(A, B, C);
    CHECK(equal(A[1], reference(1.0, A0, gemm_op::none, B[0], gemm_op::none, 0.0, P0, 1)));
    CHECK(equal(A[0], reference(1.0, A1, gemm_op::none, B[1], gemm_op::none, 0.0, P1, 1)));
    // Two results over one storage.
    std::vector<mat::dense2D<double>> D;
    mat::dense2D<double> W(3, 3);
    D.push_back(mat::dense2D<double>(3, 3, &W(0, 0)));
    D.push_back(mat::dense2D<double>(3, 3, &W(0, 0)));
    CHECK_THROWS_AS(mult_batched(A, B, D), std::invalid_argument);
    // Counts and shapes.
    std::vector<mat::dense2D<double>> one(1, mat::dense2D<double>(3, 3)), odd = {mat::dense2D<double>(3, 3), mat::dense2D<double>(3, 2)};
    CHECK_THROWS_AS(mult_batched(A, B, one), std::invalid_argument);
    CHECK_THROWS_AS(mult_batched(A, B, odd), std::invalid_argument);
    std::vector<mat::dense2D<double>> none;
    mult_batched(none, none, none);
}
