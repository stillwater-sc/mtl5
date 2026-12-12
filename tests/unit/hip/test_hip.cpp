// The HIP backend (#1019): runtime::hip's memory and copies, and mult, LU and
// Cholesky on rocBLAS and rocSOLVER, checked against MTL5's host routines.
// Built only with -DMTL5_WITH_HIP=ON; each test skips itself where no HIP
// device exists, unless MTL5_REQUIRE_HIP is set (as on a GPU runner), where a
// missing device is a failure. GitHub's hosted runners have no AMD GPU, so CI
// compiles these and runs them to the skip; a GPU machine runs them in full.
// The dispatch trace (#944) shows which kernel each call chose.
#define MTL5_DISPATCH_TRACE 1
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <type_traits>
#include <vector>

#include <mtl/mtl.hpp>
#include <mtl/interface/hip.hpp>

using namespace mtl;
using hip = runtime::hip;

namespace {

using dev  = memory_space::device<hip>;
using shrd = memory_space::shared<hip>;
using pin  = memory_space::pinned<hip>;

template <typename Space, typename Orientation = tag::row_major, typename V = float>
using mat_in = mat::dense2D<V, mat::parameters<Orientation, detail::c_index, mat::non_fixed::dimensions,
                                               tag::on_heap, std::size_t, Space>>;
template <typename Space, typename V = float>
using vec_in = vec::dense_vector<V, vec::parameters<tag::col_major, vec::non_fixed::dimension,
                                                    tag::on_heap, std::size_t, Space>>;

void require_hip() {
    if (hip::available()) return;
    if (std::getenv("MTL5_REQUIRE_HIP") != nullptr) FAIL("MTL5_REQUIRE_HIP is set, but no HIP device");
    SKIP("no HIP device");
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
    // rocSOLVER leaves the other triangle alone, as the host does.
    CHECK(close(to_host(dA), ref, tol<V>()));

    const auto db = copy_to<Space>(rhs<V>(n));
    vec_in<Space, V> dx(n);
    cholesky_solve(dA, dx, db);
    const auto x = to_host(dx);
    for (std::size_t i = 0; i < n; ++i) CHECK(std::abs(x(i) - ref_x(i)) < tol<V>());
}

struct initialized { int value = 7; };
struct member_pointer_holder { int initialized::* p; };   // trivial, but its null is not zero bytes
struct opted_in { float x, y; };

} // namespace

template <>
struct mtl::zero_fill_is_value_init<opted_in> : std::true_type {};

TEST_CASE("hip: the runtime and its memory kinds", "[hip][1019]") {
    STATIC_REQUIRE(DeviceRuntime<hip>);
    STATIC_REQUIRE(hip::supports<float>);
    STATIC_REQUIRE(hip::supports<double>);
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
    require_hip();
    INFO("device: " << hip::device_name());
    CHECK(!hip::device_name().empty());
}

TEST_CASE("hip: allocations are zero-filled, and copy moves data every way", "[hip][1019]") {
    require_hip();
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

TEMPLATE_TEST_CASE("hip: mult of matrices runs on rocBLAS, in every orientation", "[hip][1019]", float, double) {
    require_hip();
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
    CHECK(dt::count(dt::path::gemm_hip) == 11);
}

TEST_CASE("hip: mult of matrices at the edges", "[hip][1019]") {
    require_hip();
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

TEMPLATE_TEST_CASE("hip: mult of a matrix and a vector runs on rocBLAS", "[hip][1019]", float, double) {
    require_hip();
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
        CHECK(dt::count(dt::path::gemv_hip) == 1);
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

TEMPLATE_TEST_CASE("hip: lu_factor and lu_solve run on rocSOLVER, in either orientation", "[hip][1019]", float,
                   double) {
    require_hip();
    namespace dt = detail::dispatch_trace;
    dt::reset();
    check_lu<dev, tag::row_major, TestType>(5);
    check_lu<dev, tag::col_major, TestType>(5);
    check_lu<shrd, tag::row_major, TestType>(6);
    check_lu<shrd, tag::col_major, TestType>(33);
    check_lu<dev, tag::row_major, TestType>(1);
    CHECK(dt::count(dt::path::getrf_hip) == 5);
    CHECK(dt::count(dt::path::getrs_hip) == 5);
}

TEMPLATE_TEST_CASE("hip: cholesky_factor and cholesky_solve run on rocSOLVER, in either orientation", "[hip][1019]",
                   float, double) {
    require_hip();
    namespace dt = detail::dispatch_trace;
    dt::reset();
    check_cholesky<dev, tag::row_major, TestType>(5);
    check_cholesky<dev, tag::col_major, TestType>(5);
    check_cholesky<shrd, tag::row_major, TestType>(6);
    check_cholesky<shrd, tag::col_major, TestType>(33);
    check_cholesky<dev, tag::col_major, TestType>(1);
    CHECK(dt::count(dt::path::potrf_hip) == 5);
    CHECK(dt::count(dt::path::potrs_hip) == 5);
}

TEST_CASE("hip: a failed factorization returns the host's code and factor", "[hip][1019]") {
    require_hip();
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

TEST_CASE("hip: factorization edges", "[hip][1019]") {
    require_hip();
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
        CHECK_THROWS_AS(interface::hip::gemm(A, B, C), std::invalid_argument);
        vec_in<dev> x(2), y(3);
        CHECK_THROWS_AS(interface::hip::gemv(A, x, y), std::invalid_argument);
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

TEST_CASE("hip: what does not reach the GPU", "[hip][1019]") {
    // A non-default accumulator, a pinned operand, a value type rocBLAS does not
    // take, and mixed value types all stay off the device.
    STATIC_REQUIRE(!interface::hip::factor_dispatches_v<double, mat_in<shrd, tag::row_major, double>>);
    STATIC_REQUIRE(interface::hip::factor_dispatches_v<void, mat_in<shrd, tag::row_major, double>>);
    STATIC_REQUIRE(!interface::hip::factor_dispatches_v<void, mat_in<shrd, tag::row_major, int>>);
    STATIC_REQUIRE(!interface::hip::gemm_dispatches_v<void, mat_in<shrd>, mat_in<pin>, mat_in<shrd>>);
    STATIC_REQUIRE(!interface::hip::gemm_dispatches_v<void, mat_in<dev, tag::row_major, float>,
                                                       mat_in<dev, tag::row_major, double>,
                                                       mat_in<dev, tag::row_major, double>>);
    STATIC_REQUIRE(!interface::hip::gemv_dispatches_v<void, mat_in<shrd>, vec_in<pin>, vec_in<shrd>>);
    require_hip();
    namespace dt = detail::dispatch_trace;
    mat_in<shrd> A(1, 1);
    A(0, 0) = 3.0f;
    vec_in<pin> x(1);
    x[0] = 2.0f;
    vec_in<shrd> y(1);
    dt::reset();
    mult(A, x, y);   // host path: the shared operands are read through their host addresses
    CHECK(y[0] == 6.0f);
    CHECK(dt::count(dt::path::gemv_hip) == 0);
}

TEST_CASE("hip: each device gets its own library handles (review)", "[hip][1019]") {
    // A rocBLAS handle belongs to the device current when it was made; after
    // hipSetDevice a thread must not reuse another device's handle.
    require_hip();
    int devices = 0;
    REQUIRE(hipGetDeviceCount(&devices) == hipSuccess);
    if (devices < 2) SKIP("needs two HIP devices");
    const auto A = filled<tag::row_major>(3, 3, 1);
    mat::dense2D<float> ref(3, 3);
    mult(A, A, ref);
    for (int d : {0, 1, 0}) {
        REQUIRE(hipSetDevice(d) == hipSuccess);
        const auto dA = copy_to<dev>(A);   // allocated on device d
        mat_in<dev> dC(3, 3);
        mult(dA, dA, dC);
        CHECK(close(to_host(dC), ref, 1e-4f));
    }
    REQUIRE(hipSetDevice(0) == hipSuccess);
}

#if !defined(MTL5_PREFERRED_RUNTIME)
TEST_CASE("hip: device<> names HIP in a HIP build", "[hip][1019]") {
    STATIC_REQUIRE(std::is_same_v<runtime::preferred, hip>);
    STATIC_REQUIRE(std::is_same_v<memory_space::device<>, dev>);
    require_hip();
    vec_in<memory_space::device<>> d(2);
    CHECK(to_host(d)(1) == 0.0f);
}
#endif
