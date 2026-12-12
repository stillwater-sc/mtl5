// The CUDA backend (#1018): runtime::cuda's memory and copies, and mult, LU,
// Cholesky, the symmetric eigensolver and the SVD (#1087) on cuBLAS and
// cuSOLVER, checked against MTL5's host routines.
// Built only with -DMTL5_WITH_CUDA=ON; each test skips itself where no CUDA
// device exists, unless MTL5_REQUIRE_CUDA is set (as on a GPU runner), where a
// missing device is a failure. GitHub's hosted runners have no NVIDIA GPU, so
// CI compiles these and runs them to the skip; a GPU machine runs them in full.
// The dispatch trace (#944) shows which kernel each call chose.
#define MTL5_DISPATCH_TRACE 1
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <type_traits>
#include <vector>

#include <mtl/mtl.hpp>
#include <mtl/interface/cuda.hpp>

using namespace mtl;
using cuda = runtime::cuda;

namespace {

using dev  = memory_space::device<cuda>;
using shrd = memory_space::shared<cuda>;
using pin  = memory_space::pinned<cuda>;

template <typename Space, typename Orientation = tag::row_major, typename V = float>
using mat_in = mat::dense2D<V, mat::parameters<Orientation, detail::c_index, mat::non_fixed::dimensions,
                                               tag::on_heap, std::size_t, Space>>;
template <typename Space, typename V = float>
using vec_in = vec::dense_vector<V, vec::parameters<tag::col_major, vec::non_fixed::dimension,
                                                    tag::on_heap, std::size_t, Space>>;

void require_cuda() {
    if (cuda::available()) return;
    if (std::getenv("MTL5_REQUIRE_CUDA") != nullptr) FAIL("MTL5_REQUIRE_CUDA is set, but no CUDA device");
    SKIP("no CUDA device");
}

template <typename V>
V tol() { return std::is_same_v<V, float> ? V(1e-3) : V(1e-10); }

template <typename Orientation, typename V = float>
mat_in<memory_space::host, Orientation, V> filled(std::size_t r, std::size_t c, int seed) {
    mat_in<memory_space::host, Orientation, V> A(r, c);
    for (std::size_t i = 0; i < r; ++i)
        for (std::size_t j = 0; j < c; ++j)
            A(i, j) = V(int((i * 3 + j * 5 + std::size_t(seed)) % 7) - 3);
    return A;
}

template <typename M1, typename M2, typename V>
bool close(const M1& X, const M2& Y, V t) {
    if (X.num_rows() != Y.num_rows() || X.num_cols() != Y.num_cols()) return false;
    for (std::size_t i = 0; i < X.num_rows(); ++i)
        for (std::size_t j = 0; j < X.num_cols(); ++j)
            if (!(std::abs(X(i, j) - Y(i, j)) <= t)) return false;   // a NaN fails
    return true;
}

template <typename Space, typename V, typename OA, typename OB, typename OC>
void check_gemm(std::size_t m, std::size_t k, std::size_t n) {
    const auto A = filled<OA, V>(m, k, 1);
    const auto B = filled<OB, V>(k, n, 2);
    mat_in<memory_space::host, OC, V> ref(m, n);
    mult(A, B, ref);
    const auto dA = copy_to<Space>(A);
    const auto dB = copy_to<Space>(B);
    mat_in<Space, OC, V> dC(m, n);
    mult(dA, dB, dC);
    CHECK(close(to_host(dC), ref, tol<V>()));
}

// Nonsymmetric, with the largest entry of each column off the diagonal, so
// partial pivoting swaps rows.
template <typename Orientation, typename V>
mat_in<memory_space::host, Orientation, V> nonsymmetric(std::size_t n) {
    mat_in<memory_space::host, Orientation, V> A(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            A(i, j) = V(int((i * 7 + j * 3) % 5) - 2) + (i == (j + 1) % n ? V(4 * n) : V(0));
    return A;
}

// Symmetric positive definite, with a nonzero upper triangle that the
// factorization must leave alone.
template <typename Orientation, typename V>
mat_in<memory_space::host, Orientation, V> spd(std::size_t n) {
    mat_in<memory_space::host, Orientation, V> A(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            A(i, j) = i == j ? V(2 * n) : V(int((i + j) % 3) - 1);
    return A;
}

template <typename V>
vec::dense_vector<V> rhs(std::size_t n) {
    vec::dense_vector<V> b(n);
    for (std::size_t i = 0; i < n; ++i) b(i) = V(int(i % 4) - 1);
    return b;
}

template <typename Space, typename Orientation, typename V>
void check_lu(std::size_t n) {
    const auto A = nonsymmetric<Orientation, V>(n);
    auto ref = A;
    std::vector<std::size_t> ref_piv;
    REQUIRE(lu_factor(ref, ref_piv) == 0);
    vec::dense_vector<V> ref_x(n);
    lu_solve(ref, ref_piv, ref_x, rhs<V>(n));

    auto dA = copy_to<Space>(A);
    std::vector<std::size_t> piv;
    REQUIRE(lu_factor(dA, piv) == 0);
    CHECK(piv == ref_piv);
    CHECK(close(to_host(dA), ref, tol<V>()));

    const auto db = copy_to<Space>(rhs<V>(n));
    vec_in<Space, V> dx(n);
    lu_solve(dA, piv, dx, db);
    const auto x = to_host(dx);
    for (std::size_t i = 0; i < n; ++i) CHECK(std::abs(x(i) - ref_x(i)) < tol<V>());
}

template <typename Space, typename Orientation, typename V>
void check_cholesky(std::size_t n) {
    const auto A = spd<Orientation, V>(n);
    auto ref = A;
    REQUIRE(cholesky_factor(ref) == 0);
    vec::dense_vector<V> ref_x(n);
    cholesky_solve(ref, ref_x, rhs<V>(n));

    auto dA = copy_to<Space>(A);
    REQUIRE(cholesky_factor(dA) == 0);
    // cuSOLVER leaves the other triangle alone, as the host does.
    CHECK(close(to_host(dA), ref, tol<V>()));

    const auto db = copy_to<Space>(rhs<V>(n));
    vec_in<Space, V> dx(n);
    cholesky_solve(dA, dx, db);
    const auto x = to_host(dx);
    for (std::size_t i = 0; i < n; ++i) CHECK(std::abs(x(i) - ref_x(i)) < tol<V>());
}

// Symmetric in its lower triangle, with an upper triangle that differs from
// it, so a solver that reads the wrong triangle gives other eigenvalues.
template <typename Orientation, typename V>
mat_in<memory_space::host, Orientation, V> lower_symmetric(std::size_t n) {
    mat_in<memory_space::host, Orientation, V> A(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            A(i, j) = i >= j ? V(int((i * 5 + j * 3) % 7) - 3) + (i == j ? V(n) : V(0)) : V(9 + int(i));
    return A;
}

// The symmetric matrix that A's lower triangle defines.
template <typename V, typename M>
mat::dense2D<V> symmetrized(const M& A) {
    const std::size_t n = A.num_rows();
    mat::dense2D<V> S(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) S(i, j) = i >= j ? A(i, j) : A(j, i);
    return S;
}

// The larger of e and |r|, or infinity for a NaN r: std::max would drop the
// NaN and keep e, so a NaN in the result would pass (review).
template <typename V>
V max_error(V e, V r) {
    r = std::abs(r);
    return r == r ? std::max(e, r) : std::numeric_limits<V>::infinity();
}

// max |(X^T X - I)(i, j)| over the columns of X.
template <typename V>
V orthonormality_error(const mat::dense2D<V>& X) {
    V e = V(0);
    for (std::size_t a = 0; a < X.num_cols(); ++a)
        for (std::size_t b = 0; b < X.num_cols(); ++b) {
            V d = V(0);
            for (std::size_t i = 0; i < X.num_rows(); ++i) d += X(i, a) * X(i, b);
            e = max_error(e, d - (a == b ? V(1) : V(0)));
        }
    return e;
}

// max |(U diag(s) V^T - A)(i, j)| over the first k columns of U and V.
template <typename V, typename M>
V reconstruction_error(const M& A, const mat::dense2D<V>& U, const std::vector<V>& s, const mat::dense2D<V>& W) {
    V e = V(0);
    for (std::size_t i = 0; i < A.num_rows(); ++i)
        for (std::size_t j = 0; j < A.num_cols(); ++j) {
            V d = V(0);
            for (std::size_t k = 0; k < s.size(); ++k) d += U(i, k) * s[k] * W(j, k);
            e = max_error(e, d - A(i, j));
        }
    return e;
}

template <typename Space, typename Orientation, typename V>
void check_eigen(std::size_t n) {
    const auto A   = lower_symmetric<Orientation, V>(n);
    const auto S   = symmetrized<V>(A);
    const auto ref = eigenvalue_symmetric(S);
    V scale = V(1);
    for (std::size_t i = 0; i < n; ++i) scale = std::max(scale, std::abs(ref(i)));
    const V t = tol<V>() * scale;

    const auto dA = copy_to<Space>(A);
    const auto w  = eigenvalue_symmetric(dA);
    REQUIRE(w.size() == n);
    for (std::size_t i = 0; i < n; ++i) CHECK(std::abs(w(i) - ref(i)) <= t);

    const auto [w2, Q] = eigen_symmetric(dA);
    REQUIRE(Q.num_rows() == n);
    REQUIRE(Q.num_cols() == n);
    for (std::size_t i = 0; i < n; ++i) CHECK(std::abs(w2(i) - ref(i)) <= t);
    CHECK(orthonormality_error(Q) <= tol<V>());
    for (std::size_t k = 0; k < n; ++k)   // S q_k = lambda_k q_k
        for (std::size_t i = 0; i < n; ++i) {
            V d = V(0);
            for (std::size_t j = 0; j < n; ++j) d += S(i, j) * Q(j, k);
            CHECK(std::abs(d - w2(k) * Q(i, k)) <= t);
        }
    CHECK(close(to_host(dA), A, V(0)));   // A is not changed
}

template <typename Space, typename Orientation, typename V>
void check_svd(std::size_t m, std::size_t n) {
    const auto A = filled<Orientation, V>(m, n, 4);
    const std::size_t k = std::min(m, n);
    mat::dense2D<V> rU, rS, rV;
    svd(A, rU, rS, rV);   // the host's singular values
    std::vector<V> ref(k);
    V scale = V(1);
    for (std::size_t j = 0; j < k; ++j) scale = std::max(scale, ref[j] = rS(j, j));
    const V t = tol<V>() * scale;
    const auto dA = copy_to<Space>(A);

    mat::dense2D<V> U, S, W;
    svd(dA, U, S, W);
    REQUIRE(U.num_rows() == m);
    REQUIRE(U.num_cols() == m);
    REQUIRE(S.num_rows() == m);
    REQUIRE(S.num_cols() == n);
    REQUIRE(W.num_rows() == n);
    REQUIRE(W.num_cols() == n);
    std::vector<V> s(k);
    for (std::size_t j = 0; j < k; ++j) {
        s[j] = S(j, j);
        CHECK(std::abs(s[j] - ref[j]) <= t);
    }
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j)
            if (i != j) CHECK(S(i, j) == V(0));
    CHECK(reconstruction_error(A, U, s, W) <= t);
    CHECK(orthonormality_error(U) <= tol<V>());
    CHECK(orthonormality_error(W) <= tol<V>());

    mat::dense2D<V> Ut, Wt;
    vec::dense_vector<V> st;
    svd(dA, Ut, st, Wt);   // thin
    REQUIRE(Ut.num_rows() == m);
    REQUIRE(Ut.num_cols() == k);
    REQUIRE(st.size() == k);
    REQUIRE(Wt.num_rows() == n);
    REQUIRE(Wt.num_cols() == k);
    std::vector<V> sv(k);
    for (std::size_t j = 0; j < k; ++j) {
        sv[j] = st(j);
        CHECK(std::abs(sv[j] - ref[j]) <= t);
    }
    CHECK(reconstruction_error(A, Ut, sv, Wt) <= t);
    CHECK(orthonormality_error(Ut) <= tol<V>());
    CHECK(orthonormality_error(Wt) <= tol<V>());

    mat::dense2D<V> Wv;
    vec::dense_vector<V> sw;
    svd(dA, sw, Wv);   // V only: ||A v_j|| is s_j, and 0 past min(m, n)
    REQUIRE(sw.size() == k);
    REQUIRE(Wv.num_rows() == n);
    REQUIRE(Wv.num_cols() == n);
    CHECK(orthonormality_error(Wv) <= tol<V>());
    for (std::size_t j = 0; j < n; ++j) {
        V norm2 = V(0);
        for (std::size_t i = 0; i < m; ++i) {
            V d = V(0);
            for (std::size_t l = 0; l < n; ++l) d += A(i, l) * Wv(l, j);
            norm2 += d * d;
        }
        CHECK(std::abs(std::sqrt(norm2) - (j < k ? sw(j) : V(0))) <= t);
        if (j < k) CHECK(std::abs(sw(j) - ref[j]) <= t);
    }
    CHECK(close(to_host(dA), A, V(0)));   // A is not changed
}

struct initialized { int value = 7; };
struct member_pointer_holder { int initialized::* p; };   // trivial, but its null is not zero bytes
struct opted_in { float x, y; };

} // namespace

template <>
struct mtl::zero_fill_is_value_init<opted_in> : std::true_type {};

TEST_CASE("cuda: the runtime and its memory kinds", "[cuda][1018]") {
    STATIC_REQUIRE(DeviceRuntime<cuda>);
    STATIC_REQUIRE(cuda::supports<float>);
    STATIC_REQUIRE(cuda::supports<double>);
    STATIC_REQUIRE(std::is_same_v<dev::handle_type<float>, float*>);
    STATIC_REQUIRE(!dev::host_accessible);
    STATIC_REQUIRE(shrd::host_accessible);
    STATIC_REQUIRE(pin::host_accessible);
    STATIC_REQUIRE(AllocatingMemorySpace<dev, double>);
    STATIC_REQUIRE(AllocatingMemorySpace<shrd, double>);
    STATIC_REQUIRE(AllocatingMemorySpace<pin, double>);
    STATIC_REQUIRE(AllocatingMemorySpace<dev, std::complex<double>>);
    // Zero bytes are not T{} for a type with a default member initializer, nor
    // for a pointer to member (-1 under the Itanium ABI), so no zero-filling
    // kind accepts them; a type of one's own is opted in (review of #1031).
    STATIC_REQUIRE(!AllocatingMemorySpace<dev, initialized>);
    STATIC_REQUIRE(!AllocatingMemorySpace<shrd, initialized>);
    STATIC_REQUIRE(!AllocatingMemorySpace<pin, initialized>);
    STATIC_REQUIRE(!AllocatingMemorySpace<dev, member_pointer_holder>);
    STATIC_REQUIRE(!AllocatingMemorySpace<dev, int initialized::*>);
    STATIC_REQUIRE(AllocatingMemorySpace<dev, opted_in>);
    require_cuda();
    INFO("device: " << cuda::device_name());
    CHECK(!cuda::device_name().empty());
}

TEST_CASE("cuda: allocations are zero-filled, and copy moves data every way", "[cuda][1018]") {
    require_cuda();
    SECTION("device") {
        vec_in<dev, double> d(5);
        const auto z = to_host(d);
        for (std::size_t i = 0; i < 5; ++i) CHECK(z(i) == 0.0);
        const vec::dense_vector<double> h = {1.0, 2.0, 3.0, 4.0, 5.0};
        copy(h, d);
        vec_in<dev, double> d2(5);
        copy(d, d2);   // device to device
        CHECK(to_host(d2)(4) == 5.0);
    }
    SECTION("shared memory is host-accessible") {
        vec_in<shrd> s(3);
        CHECK(s[0] == 0.0f);
        s[1] = 7.0f;
        const vec_in<dev> d = copy_to<dev>(s);
        CHECK(to_host(d)(1) == 7.0f);
    }
    SECTION("pinned memory") {
        vec_in<pin> p(4);
        CHECK(p[3] == 0.0f);
        p[2] = 3.0f;
        const vec_in<dev> d = copy_to<dev>(p);
        CHECK(to_host(d)(2) == 3.0f);
    }
    SECTION("overlapping views of one device buffer are rejected") {
        vec_in<dev> whole = copy_to<dev>(vec::dense_vector<float>{1.0f, 2.0f, 3.0f, 4.0f});
        vec_in<dev> lo(2, whole.data());
        vec_in<dev> hi(2, whole.data() + 2);
        copy(lo, hi);
        CHECK(to_host(whole)(3) == 2.0f);
        vec_in<dev> overlapping(2, whole.data() + 1);
        CHECK_THROWS_AS(copy(lo, overlapping), std::invalid_argument);
    }
}

TEMPLATE_TEST_CASE("cuda: mult of matrices runs on cuBLAS, in every orientation", "[cuda][1018]", float, double) {
    require_cuda();
    using R = tag::row_major;
    using C = tag::col_major;
    namespace dt = detail::dispatch_trace;
    dt::reset();
    // Rectangular, so a transposed operand or a swapped dimension shows.
    check_gemm<dev, TestType, R, R, R>(5, 3, 4);
    check_gemm<dev, TestType, R, R, C>(5, 3, 4);
    check_gemm<dev, TestType, R, C, R>(5, 3, 4);
    check_gemm<dev, TestType, R, C, C>(5, 3, 4);
    check_gemm<dev, TestType, C, R, R>(5, 3, 4);
    check_gemm<dev, TestType, C, R, C>(5, 3, 4);
    check_gemm<dev, TestType, C, C, R>(5, 3, 4);
    check_gemm<dev, TestType, C, C, C>(5, 3, 4);
    check_gemm<shrd, TestType, R, C, R>(5, 3, 4);
    check_gemm<shrd, TestType, C, R, C>(64, 48, 80);
    check_gemm<dev, TestType, R, R, R>(1, 1, 1);
    CHECK(dt::count(dt::path::gemm_cuda) == 11);
}

TEST_CASE("cuda: mult of matrices at the edges", "[cuda][1018]") {
    require_cuda();
    SECTION("an empty inner dimension gives zeros") {
        mat_in<dev> A(3, 0), B(0, 2);
        mat_in<dev> C = copy_to<dev>(filled<tag::row_major>(3, 2, 4));
        mult(A, B, C);
        const auto h = to_host(C);
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 2; ++j) CHECK(h(i, j) == 0.0f);
    }
    SECTION("C the same matrix as an operand goes through a temporary") {
        const auto A = filled<tag::row_major, double>(4, 4, 1);
        const auto B = filled<tag::row_major, double>(4, 4, 2);
        mat::dense2D<double> ref(4, 4);
        mult(A, B, ref);
        auto dA = copy_to<dev>(A);
        const auto dB = copy_to<dev>(B);
        mult(dA, dB, dA);
        CHECK(close(to_host(dA), ref, 1e-12));
    }
    SECTION("C the same matrix as B goes through a temporary (#1104)") {
        const auto A = filled<tag::row_major, double>(4, 4, 1);
        const auto B = filled<tag::row_major, double>(4, 4, 2);
        mat::dense2D<double> ref(4, 4);
        mult(A, B, ref);
        const auto dA = copy_to<dev>(A);
        auto dB = copy_to<dev>(B);
        mult(dA, dB, dB);
        CHECK(close(to_host(dB), ref, 1e-12));
    }
}

TEMPLATE_TEST_CASE("cuda: mult of a matrix and a vector runs on cuBLAS", "[cuda][1018]", float, double) {
    require_cuda();
    const vec::dense_vector<TestType> x = {TestType(1), TestType(-2), TestType(3)};
    SECTION("row-major, device") {
        const auto A = filled<tag::row_major, TestType>(5, 3, 1);
        vec::dense_vector<TestType> ref(5);
        mult(A, x, ref);
        const auto dA = copy_to<dev>(A);
        const auto dx = copy_to<dev>(x);
        vec_in<dev, TestType> dy(5);
        mult(dA, dx, dy);
        const auto y = to_host(dy);
        for (std::size_t i = 0; i < 5; ++i) CHECK(std::abs(y(i) - ref(i)) < tol<TestType>());
    }
    SECTION("column-major, shared") {
        const auto A = filled<tag::col_major, TestType>(5, 3, 2);
        vec::dense_vector<TestType> ref(5);
        mult(A, x, ref);
        const auto sA = copy_to<shrd>(A);
        const auto sx = copy_to<shrd>(x);
        vec_in<shrd, TestType> sy(5);
        namespace dt = detail::dispatch_trace;
        dt::reset();
        mult(sA, sx, sy);
        CHECK(dt::count(dt::path::gemv_cuda) == 1);
        for (std::size_t i = 0; i < 5; ++i) CHECK(std::abs(sy[i] - ref(i)) < tol<TestType>());
    }
    SECTION("an empty inner dimension gives zeros") {
        mat_in<dev, tag::row_major, TestType> A(2, 0);
        vec_in<dev, TestType> e(0);
        vec_in<dev, TestType> y = copy_to<dev>(vec::dense_vector<TestType>{TestType(5), TestType(6)});
        mult(A, e, y);
        CHECK(to_host(y)(1) == TestType(0));
    }
    SECTION("y in A's storage, or the same vector as x, goes through a temporary (#1104)") {
        const auto A = filled<tag::row_major, TestType>(3, 3, 3);
        vec::dense_vector<TestType> ref(3);
        mult(A, x, ref);
        {
            auto dA = copy_to<dev>(A);
            const auto dx = copy_to<dev>(x);
            vec_in<dev, TestType> y(3, dA.data());   // A's first row
            mult(dA, dx, y);
            const auto h = to_host(y);
            for (std::size_t i = 0; i < 3; ++i) CHECK(std::abs(h(i) - ref(i)) < tol<TestType>());
        }
        {
            const auto dA = copy_to<dev>(A);
            auto dx = copy_to<dev>(x);
            mult(dA, dx, dx);
            const auto h = to_host(dx);
            for (std::size_t i = 0; i < 3; ++i) CHECK(std::abs(h(i) - ref(i)) < tol<TestType>());
        }
    }
}

TEMPLATE_TEST_CASE("cuda: lu_factor and lu_solve run on cuSOLVER, in either orientation", "[cuda][1018]", float,
                   double) {
    require_cuda();
    namespace dt = detail::dispatch_trace;
    dt::reset();
    check_lu<dev, tag::row_major, TestType>(5);
    check_lu<dev, tag::col_major, TestType>(5);
    check_lu<shrd, tag::row_major, TestType>(6);
    check_lu<shrd, tag::col_major, TestType>(33);
    check_lu<dev, tag::row_major, TestType>(1);
    CHECK(dt::count(dt::path::getrf_cuda) == 5);
    CHECK(dt::count(dt::path::getrs_cuda) == 5);
}

TEMPLATE_TEST_CASE("cuda: cholesky_factor and cholesky_solve run on cuSOLVER, in either orientation", "[cuda][1018]",
                   float, double) {
    require_cuda();
    namespace dt = detail::dispatch_trace;
    dt::reset();
    check_cholesky<dev, tag::row_major, TestType>(5);
    check_cholesky<dev, tag::col_major, TestType>(5);
    check_cholesky<shrd, tag::row_major, TestType>(6);
    check_cholesky<shrd, tag::col_major, TestType>(33);
    check_cholesky<dev, tag::col_major, TestType>(1);
    CHECK(dt::count(dt::path::potrf_cuda) == 5);
    CHECK(dt::count(dt::path::potrs_cuda) == 5);
}

TEST_CASE("cuda: a failed factorization returns the host's code and factor", "[cuda][1018]") {
    require_cuda();
    SECTION("a singular matrix in LU") {
        mat_in<memory_space::host, tag::row_major, double> A(3, 3);
        A(0, 0) = 1; A(0, 1) = 2; A(0, 2) = 3;
        A(1, 0) = 2; A(1, 1) = 4; A(1, 2) = 6;   // twice row 0
        A(2, 0) = 1; A(2, 1) = 0; A(2, 2) = 1;
        auto ref = A;
        std::vector<std::size_t> ref_piv;
        const int ref_info = lu_factor(ref, ref_piv);
        REQUIRE(ref_info != 0);
        auto dA = copy_to<dev>(A);
        std::vector<std::size_t> piv;
        CHECK(lu_factor(dA, piv) == ref_info);
        CHECK(piv == ref_piv);
        CHECK(close(to_host(dA), ref, 0.0));
    }
    SECTION("an indefinite matrix in Cholesky") {
        auto A = spd<tag::col_major, float>(4);
        A(2, 2) = -50.0f;
        auto ref = A;
        const int ref_info = cholesky_factor(ref);
        REQUIRE(ref_info == 3);
        auto dA = copy_to<dev>(A);
        CHECK(cholesky_factor(dA) == ref_info);
        CHECK(close(to_host(dA), ref, 0.0f));
    }
    SECTION("a NaN pivot in LU, which getrf does not report (it reports only exact zeros)") {
        auto A = nonsymmetric<tag::col_major, double>(4);
        for (std::size_t j = 0; j < 4; ++j) A(1, j) = std::numeric_limits<double>::quiet_NaN();
        auto ref = A;
        std::vector<std::size_t> ref_piv;
        const int ref_info = lu_factor(ref, ref_piv);
        REQUIRE(ref_info != 0);
        auto dA = copy_to<dev>(A);
        std::vector<std::size_t> piv;
        CHECK(lu_factor(dA, piv) == ref_info);
    }
    SECTION("a NaN pivot in Cholesky") {
        auto A = spd<tag::row_major, double>(3);
        A(1, 1) = std::numeric_limits<double>::quiet_NaN();
        auto ref = A;
        const int ref_info = cholesky_factor(ref);
        REQUIRE(ref_info == 2);
        auto dA = copy_to<dev>(A);
        CHECK(cholesky_factor(dA) == ref_info);
    }
}

TEST_CASE("cuda: factorization edges", "[cuda][1018]") {
    require_cuda();
    SECTION("an empty matrix is factored, and an empty system solved") {
        mat_in<dev> A(0, 0);
        std::vector<std::size_t> piv(3);
        CHECK(lu_factor(A, piv) == 0);
        CHECK(piv.empty());
        CHECK(cholesky_factor(A) == 0);
        vec_in<dev> x(0), b(0);
        lu_solve(A, piv, x, b);
        cholesky_solve(A, x, b);
    }
    SECTION("x the same vector as b solves in place") {
        const std::size_t n = 4;
        const auto A = spd<tag::row_major, double>(n);
        auto ref = A;
        REQUIRE(cholesky_factor(ref) == 0);
        vec::dense_vector<double> ref_x(n);
        cholesky_solve(ref, ref_x, rhs<double>(n));
        auto dA = copy_to<dev>(A);
        REQUIRE(cholesky_factor(dA) == 0);
        auto xb = copy_to<dev>(rhs<double>(n));
        cholesky_solve(dA, xb, xb);
        const auto x = to_host(xb);
        for (std::size_t i = 0; i < n; ++i) CHECK(std::abs(x(i) - ref_x(i)) < 1e-12);

        auto L = copy_to<dev>(A);
        std::vector<std::size_t> piv;
        REQUIRE(lu_factor(L, piv) == 0);
        auto yb = copy_to<dev>(rhs<double>(n));
        lu_solve(L, piv, yb, yb);
        const auto y = to_host(yb);
        for (std::size_t i = 0; i < n; ++i) CHECK(std::abs(y(i) - ref_x(i)) < 1e-12);
    }
    SECTION("x overlapping part of b goes through a temporary") {
        const std::size_t n = 3;
        const auto A = spd<tag::col_major, double>(n);
        auto ref = A;
        REQUIRE(cholesky_factor(ref) == 0);
        vec::dense_vector<double> ref_x(n);
        cholesky_solve(ref, ref_x, rhs<double>(n));
        auto dA = copy_to<dev>(A);
        REQUIRE(cholesky_factor(dA) == 0);
        vec::dense_vector<double> h(n + 1);
        for (std::size_t i = 0; i < n; ++i) h(i) = rhs<double>(n)(i);
        vec_in<dev, double> whole = copy_to<dev>(h);
        vec_in<dev, double> b(n, whole.data());
        vec_in<dev, double> x(n, whole.data() + 1);
        cholesky_solve(dA, x, b);
        const auto got = to_host(whole);
        for (std::size_t i = 0; i < n; ++i) CHECK(std::abs(got(i + 1) - ref_x(i)) < 1e-12);
    }
    SECTION("mismatched product operands are rejected in every build (review of #1032)") {
        // Called on the backend directly: mult's assert would stop a debug
        // build first. Without the check the library reads past B and x.
        mat_in<dev> A(3, 4), B(2, 5), C(3, 5);
        CHECK_THROWS_AS(interface::cuda::gemm(A, B, C), std::invalid_argument);
        vec_in<dev> x(2), y(3);
        CHECK_THROWS_AS(interface::cuda::gemv(A, x, y), std::invalid_argument);
    }
    SECTION("a non-square matrix is rejected") {
        mat_in<dev> A(2, 3);
        std::vector<std::size_t> piv;
        CHECK_THROWS_AS(lu_factor(A, piv), std::invalid_argument);
        CHECK_THROWS_AS(cholesky_factor(A), std::invalid_argument);
    }
    SECTION("a non-square factor is rejected by the solves (review)") {
        // Its rows match the vectors, so only a shape check stops it: the
        // library would read a 3 x 3 factor from 3 elements.
        mat_in<dev> F(3, 1);
        std::vector<std::size_t> piv = {0, 1, 2};
        vec_in<dev> x(3), b(3);
        CHECK_THROWS_AS(lu_solve(F, piv, x, b), std::invalid_argument);
        CHECK_THROWS_AS(cholesky_solve(F, x, b), std::invalid_argument);
    }
}

TEST_CASE("cuda: what does not reach the GPU", "[cuda][1018]") {
    // A non-default accumulator, a pinned operand, a value type cuBLAS does not
    // take, and mixed value types all stay off the device.
    STATIC_REQUIRE(!interface::cuda::factor_dispatches_v<double, mat_in<shrd, tag::row_major, double>>);
    STATIC_REQUIRE(interface::cuda::factor_dispatches_v<void, mat_in<shrd, tag::row_major, double>>);
    STATIC_REQUIRE(!interface::cuda::factor_dispatches_v<void, mat_in<shrd, tag::row_major, int>>);
    STATIC_REQUIRE(!interface::cuda::gemm_dispatches_v<void, mat_in<shrd>, mat_in<pin>, mat_in<shrd>>);
    STATIC_REQUIRE(!interface::cuda::gemm_dispatches_v<void, mat_in<dev, tag::row_major, float>,
                                                       mat_in<dev, tag::row_major, double>,
                                                       mat_in<dev, tag::row_major, double>>);
    STATIC_REQUIRE(!interface::cuda::gemv_dispatches_v<void, mat_in<shrd>, vec_in<pin>, vec_in<shrd>>);
    require_cuda();
    namespace dt = detail::dispatch_trace;
    mat_in<shrd> A(1, 1);
    A(0, 0) = 3.0f;
    vec_in<pin> x(1);
    x[0] = 2.0f;
    vec_in<shrd> y(1);
    dt::reset();
    mult(A, x, y);   // host path: the shared operands are read through their host addresses
    CHECK(y[0] == 6.0f);
    CHECK(dt::count(dt::path::gemv_cuda) == 0);
}

TEMPLATE_TEST_CASE("cuda: eigenvalue_symmetric and eigen_symmetric run on cuSOLVER, in either orientation",
                   "[cuda][1087]", float, double) {
    require_cuda();
    namespace dt = detail::dispatch_trace;
    dt::reset();
    check_eigen<dev, tag::row_major, TestType>(5);
    check_eigen<dev, tag::col_major, TestType>(5);
    check_eigen<shrd, tag::row_major, TestType>(6);
    check_eigen<shrd, tag::col_major, TestType>(33);
    check_eigen<dev, tag::row_major, TestType>(1);
    CHECK(dt::count(dt::path::syevd_cuda) == 10);   // eigenvalue_symmetric and eigen_symmetric
}

TEMPLATE_TEST_CASE("cuda: svd runs on cuSOLVER, tall, wide and square, in either orientation", "[cuda][1087]", float,
                   double) {
    require_cuda();
    namespace dt = detail::dispatch_trace;
    dt::reset();
    check_svd<dev, tag::row_major, TestType>(5, 3);
    check_svd<dev, tag::row_major, TestType>(3, 5);
    check_svd<dev, tag::col_major, TestType>(5, 3);
    check_svd<dev, tag::col_major, TestType>(3, 5);
    check_svd<shrd, tag::row_major, TestType>(4, 4);
    check_svd<shrd, tag::col_major, TestType>(33, 7);
    check_svd<shrd, tag::row_major, TestType>(7, 33);
    check_svd<dev, tag::col_major, TestType>(1, 1);
    CHECK(dt::count(dt::path::gesvd_cuda) == 8 * 3);   // full, thin and V only
    const auto A = filled<tag::row_major, TestType>(4, 3, 2);
    const auto [U, S, W] = svd(copy_to<dev>(A));   // the tuple form
    CHECK(U.num_rows() == 4);
    CHECK(S.num_cols() == 3);
    CHECK(W.num_rows() == 3);
}

TEST_CASE("cuda: eigen and svd edges", "[cuda][1087]") {
    require_cuda();
    SECTION("a NaN or an infinity is an error, as on the host") {
        for (float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
            auto A = lower_symmetric<tag::row_major, float>(4);
            A(2, 1) = bad;
            const auto dA = copy_to<dev>(A);
            CHECK_THROWS_AS(eigenvalue_symmetric(dA), std::invalid_argument);
            CHECK_THROWS_AS(eigen_symmetric(dA), std::invalid_argument);
            mat::dense2D<float> U, S, W;
            CHECK_THROWS_AS(svd(dA, U, S, W), std::invalid_argument);
            const auto sA = copy_to<shrd>(A);
            CHECK_THROWS_AS(eigenvalue_symmetric(sA), std::invalid_argument);
        }
    }
    SECTION("a finite matrix whose sum of |a| overflows is not taken for an infinite one") {
        mat_in<memory_space::host, tag::col_major, float> A(2, 2);
        A(0, 0) = A(1, 1) = 3e38f;
        A(0, 1) = A(1, 0) = 0.0f;
        const auto w = eigenvalue_symmetric(copy_to<dev>(A));
        CHECK(w(0) == 3e38f);
        CHECK(w(1) == 3e38f);
    }
    SECTION("a non-square matrix has no eigenvalues") {
        const auto dA = copy_to<dev>(filled<tag::row_major>(3, 4, 1));
        CHECK_THROWS_AS(eigenvalue_symmetric(dA), std::invalid_argument);
        CHECK_THROWS_AS(eigen_symmetric(dA), std::invalid_argument);
    }
    SECTION("an empty matrix gives the host's sizes and identities") {
        mat_in<dev> E(0, 0);
        CHECK(eigenvalue_symmetric(E).size() == 0);
        mat_in<dev, tag::row_major> W0(0, 3);
        mat::dense2D<float> U, S, V;
        svd(W0, U, S, V);
        CHECK(U.num_rows() == 0);
        CHECK(S.num_cols() == 3);
        REQUIRE(V.num_rows() == 3);
        CHECK(V(2, 2) == 1.0f);
        CHECK(V(0, 2) == 0.0f);
        vec::dense_vector<float> s;
        svd(W0, s, V);
        CHECK(s.size() == 0);
        CHECK(V(1, 1) == 1.0f);
        svd(W0, U, s, V);
        CHECK(V.num_rows() == 3);
        CHECK(V.num_cols() == 0);
    }
}

TEST_CASE("cuda: the eigen and svd tests' error measures see a NaN (review)", "[cuda][1087]") {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    mat::dense2D<float> Q(2, 2);
    Q(0, 0) = Q(1, 1) = 1.0f;
    Q(0, 1) = Q(1, 0) = 0.0f;
    CHECK(orthonormality_error(Q) == 0.0f);
    Q(1, 0) = nan;
    CHECK(!(orthonormality_error(Q) <= 1.0f));
    mat::dense2D<float> A(2, 2), U(2, 2), W(2, 2);
    A(0, 0) = A(1, 1) = U(0, 0) = U(1, 1) = W(0, 0) = W(1, 1) = 1.0f;
    A(0, 1) = A(1, 0) = U(0, 1) = U(1, 0) = W(0, 1) = W(1, 0) = 0.0f;
    CHECK(reconstruction_error(A, U, std::vector<float>{1.0f, 1.0f}, W) == 0.0f);
    U(1, 1) = nan;
    CHECK(!(reconstruction_error(A, U, std::vector<float>{1.0f, 1.0f}, W) <= 1.0f));
}

TEST_CASE("cuda: eigen and svd that do not reach the GPU", "[cuda][1087]") {
    STATIC_REQUIRE(interface::device::eigen_dispatches_v<void, mat_in<dev, tag::row_major, double>>);
    STATIC_REQUIRE(interface::device::svd_dispatches_v<void, mat_in<shrd, tag::col_major, float>>);
    STATIC_REQUIRE(!interface::device::eigen_dispatches_v<double, mat_in<shrd, tag::row_major, double>>);
    STATIC_REQUIRE(!interface::device::svd_dispatches_v<void, mat_in<pin, tag::row_major, double>>);
    STATIC_REQUIRE(!interface::device::svd_dispatches_v<void, mat_in<shrd, tag::row_major, int>>);
}

TEST_CASE("cuda: each device gets its own library handles (review)", "[cuda][1018]") {
    // A cuBLAS handle belongs to the device current when it was made; after
    // cudaSetDevice a thread must not reuse another device's handle.
    require_cuda();
    int devices = 0;
    REQUIRE(cudaGetDeviceCount(&devices) == cudaSuccess);
    if (devices < 2) SKIP("needs two CUDA devices");
    const auto A = filled<tag::row_major>(3, 3, 1);
    mat::dense2D<float> ref(3, 3);
    mult(A, A, ref);
    for (int d : {0, 1, 0}) {
        REQUIRE(cudaSetDevice(d) == cudaSuccess);
        const auto dA = copy_to<dev>(A);   // allocated on device d
        mat_in<dev> dC(3, 3);
        mult(dA, dA, dC);
        CHECK(close(to_host(dC), ref, 1e-4f));
    }
    REQUIRE(cudaSetDevice(0) == cudaSuccess);
}

#if !defined(MTL5_PREFERRED_RUNTIME)
TEST_CASE("cuda: device<> names CUDA in a CUDA build", "[cuda][1018]") {
    STATIC_REQUIRE(std::is_same_v<runtime::preferred, cuda>);
    STATIC_REQUIRE(std::is_same_v<memory_space::device<>, dev>);
    require_cuda();
    vec_in<memory_space::device<>> d(2);
    CHECK(to_host(d)(1) == 0.0f);
}
#endif
