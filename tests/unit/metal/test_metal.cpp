// The Metal backend (#1021): runtime::metal's buffers and copies, and mult on
// MPS, checked against MTL5's host kernels. Built only with
// -DMTL5_WITH_METAL=ON; each test skips itself where no Metal device with MPS
// support exists. GitHub's hosted macOS runners have one (a paravirtual
// device, probed for #1021), so these run in CI.
// The dispatch trace (#944) shows which kernel mult chose.
#define MTL5_DISPATCH_TRACE 1
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <type_traits>
#include <vector>

#include <mtl/mtl.hpp>
#include <mtl/interface/metal.hpp>

using namespace mtl;
using metal = runtime::metal;

namespace {

using dev  = memory_space::device<metal>;
using shrd = memory_space::shared<metal>;

template <typename Space, typename Orientation = tag::row_major, typename V = float>
using mat_in = mat::dense2D<V, mat::parameters<Orientation, detail::c_index, mat::non_fixed::dimensions,
                                               tag::on_heap, std::size_t, Space>>;
template <typename Space, typename V = float>
using vec_in = vec::dense_vector<V, vec::parameters<tag::col_major, vec::non_fixed::dimension,
                                                    tag::on_heap, std::size_t, Space>>;

// Skips without a Metal device, unless MTL5_REQUIRE_METAL is set (as in the
// CI lane), where a missing device is a failure, not a silent skip.
void require_metal() {
    if (metal::available()) return;
    if (std::getenv("MTL5_REQUIRE_METAL") != nullptr) FAIL("MTL5_REQUIRE_METAL is set, but no Metal device with MPS support");
    SKIP("no Metal device with MPS support");
}

template <typename Orientation, typename V = float>
mat_in<memory_space::host, Orientation, V> filled(std::size_t r, std::size_t c, int seed) {
    mat_in<memory_space::host, Orientation, V> A(r, c);
    for (std::size_t i = 0; i < r; ++i)
        for (std::size_t j = 0; j < c; ++j)
            A(i, j) = V(int((i * 3 + j * 5 + std::size_t(seed)) % 7) - 3);
    return A;
}

template <typename M1, typename M2>
bool close(const M1& X, const M2& Y, float tol = 1e-4f) {
    if (X.num_rows() != Y.num_rows() || X.num_cols() != Y.num_cols()) return false;
    for (std::size_t i = 0; i < X.num_rows(); ++i)
        for (std::size_t j = 0; j < X.num_cols(); ++j)
            // Written so that a NaN fails: it compares false with everything.
            if (!(std::abs(float(X(i, j)) - float(Y(i, j))) <= tol)) return false;
    return true;
}

// C = A * B on the GPU, in the given orientations, against the host product.
template <typename Space, typename OA, typename OB, typename OC>
void check_gemm(std::size_t m, std::size_t k, std::size_t n) {
    const auto A = filled<OA>(m, k, 1);
    const auto B = filled<OB>(k, n, 2);
    mat_in<memory_space::host, OC> ref(m, n);
    mult(A, B, ref);

    const auto dA = copy_to<Space>(A);
    const auto dB = copy_to<Space>(B);
    mat_in<Space, OC> dC(m, n);
    mult(dA, dB, dC);
    CHECK(close(to_host(dC), ref));
}

} // namespace

TEST_CASE("metal: the runtime and its memory kinds", "[metal][1021]") {
    STATIC_REQUIRE(DeviceRuntime<metal>);
    STATIC_REQUIRE(metal::supports<float>);
    STATIC_REQUIRE(!metal::supports<double>);
    STATIC_REQUIRE(std::is_same_v<dev::handle_type<float>, metal::buffer<float>>);
    STATIC_REQUIRE(std::is_same_v<shrd::handle_type<float>, metal::buffer<float>>);
    STATIC_REQUIRE(!dev::host_accessible);
    STATIC_REQUIRE(shrd::host_accessible);
    STATIC_REQUIRE(AllocatingMemorySpace<dev, float>);
    STATIC_REQUIRE(AllocatingMemorySpace<shrd, float>);
    // T{} is not zero bytes for these (review of #1031).
    struct initialized { int value = 7; };
    struct member_pointer_holder { int initialized::* p; };
    STATIC_REQUIRE(!AllocatingMemorySpace<dev, initialized>);
    STATIC_REQUIRE(!AllocatingMemorySpace<shrd, initialized>);
    STATIC_REQUIRE(!AllocatingMemorySpace<dev, member_pointer_holder>);
    require_metal();
    INFO("device: " << metal::device_name());
    CHECK(metal::device_name()[0] != '\0');
}

TEST_CASE("metal: buffers are zero-filled, and copy moves data both ways", "[metal][1021]") {
    require_metal();
    SECTION("device (private storage)") {
        vec_in<dev> d(5);
        const auto z = to_host(d);
        for (std::size_t i = 0; i < 5; ++i) CHECK(z(i) == 0.0f);
        const vec::dense_vector<float> h = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
        copy(h, d);
        const auto back = to_host(d);
        for (std::size_t i = 0; i < 5; ++i) CHECK(back(i) == h(i));
        vec_in<dev> d2(5);
        copy(d, d2);   // buffer to buffer
        CHECK(to_host(d2)(4) == 5.0f);
    }
    SECTION("shared storage is host-accessible") {
        vec_in<shrd> s(3);
        CHECK(s[0] == 0.0f);
        s[1] = 7.0f;
        CHECK(to_host(s)(1) == 7.0f);
        vec_in<dev> d = copy_to<dev>(s);
        CHECK(to_host(d)(1) == 7.0f);
    }
    SECTION("views by offset into one device buffer") {
        vec_in<dev> whole = copy_to<dev>(vec::dense_vector<float>{1.0f, 2.0f, 3.0f, 4.0f});
        vec_in<dev> lo(2, whole.data());
        vec_in<dev> hi(2, metal::offset(whole.data(), 2));
        copy(lo, hi);
        const auto back = to_host(whole);
        CHECK(back(2) == 1.0f);
        CHECK(back(3) == 2.0f);
        vec_in<dev> overlapping(2, metal::offset(whole.data(), 1));
        CHECK_THROWS_AS(copy(lo, overlapping), std::invalid_argument);
    }
}

TEST_CASE("metal: mult of matrices runs on MPS, in every orientation", "[metal][1021]") {
    require_metal();
    using R = tag::row_major;
    using C = tag::col_major;
    // Rectangular, so a transposed operand or a swapped dimension shows.
    check_gemm<dev, R, R, R>(5, 3, 4);
    check_gemm<dev, R, R, C>(5, 3, 4);
    check_gemm<dev, R, C, R>(5, 3, 4);
    check_gemm<dev, R, C, C>(5, 3, 4);
    check_gemm<dev, C, R, R>(5, 3, 4);
    check_gemm<dev, C, R, C>(5, 3, 4);
    check_gemm<dev, C, C, R>(5, 3, 4);
    check_gemm<dev, C, C, C>(5, 3, 4);
    check_gemm<shrd, R, C, R>(5, 3, 4);
    check_gemm<shrd, C, R, C>(64, 48, 80);
    check_gemm<dev, R, R, R>(1, 1, 1);
}

TEST_CASE("metal: mult of matrices at the edges", "[metal][1021]") {
    require_metal();
    SECTION("an empty inner dimension gives zeros") {
        mat_in<dev> A(3, 0), B(0, 2);
        mat_in<dev> C = copy_to<dev>(filled<tag::row_major>(3, 2, 4));
        mult(A, B, C);
        const auto h = to_host(C);
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 2; ++j) CHECK(h(i, j) == 0.0f);
    }
    SECTION("an empty result writes nothing") {
        mat_in<dev> A(0, 3), B(3, 2), C(0, 2);
        mult(A, B, C);
        CHECK(C.num_rows() == 0);
    }
    SECTION("C the same matrix as an operand goes through a temporary") {
        const auto A = filled<tag::row_major>(4, 4, 1);
        const auto B = filled<tag::row_major>(4, 4, 2);
        mat::dense2D<float> ref(4, 4);
        mult(A, B, ref);
        mat_in<dev> dA = copy_to<dev>(A);
        const auto dB = copy_to<dev>(B);
        mult(dA, dB, dA);
        CHECK(close(to_host(dA), ref));
    }
    SECTION("C the same matrix as B goes through a temporary (#1104)") {
        const auto A = filled<tag::row_major>(4, 4, 1);
        const auto B = filled<tag::row_major>(4, 4, 2);
        mat::dense2D<float> ref(4, 4);
        mult(A, B, ref);
        const auto dA = copy_to<dev>(A);
        mat_in<dev> dB = copy_to<dev>(B);
        mult(dA, dB, dB);
        CHECK(close(to_host(dB), ref));
    }
}

TEST_CASE("metal: mult of a matrix and a vector runs on MPS", "[metal][1021]") {
    require_metal();
    const vec::dense_vector<float> x = {1.0f, -2.0f, 3.0f};
    SECTION("row-major") {
        const auto A = filled<tag::row_major>(5, 3, 1);
        vec::dense_vector<float> ref(5);
        mult(A, x, ref);
        const auto dA = copy_to<dev>(A);
        const auto dx = copy_to<dev>(x);
        vec_in<dev> dy(5);
        mult(dA, dx, dy);
        const auto y = to_host(dy);
        for (std::size_t i = 0; i < 5; ++i) CHECK(std::abs(y(i) - ref(i)) < 1e-4f);
    }
    SECTION("column-major, in shared memory") {
        const auto A = filled<tag::col_major>(5, 3, 2);
        vec::dense_vector<float> ref(5);
        mult(A, x, ref);
        const auto dA = copy_to<shrd>(A);
        const auto dx = copy_to<shrd>(x);
        vec_in<shrd> dy(5);
        mult(dA, dx, dy);
        for (std::size_t i = 0; i < 5; ++i) CHECK(std::abs(dy[i] - ref(i)) < 1e-4f);
    }
    SECTION("an empty inner dimension gives zeros") {
        mat_in<dev> A(2, 0);
        vec_in<dev> e(0);
        vec_in<dev> y = copy_to<dev>(vec::dense_vector<float>{5.0f, 6.0f});
        mult(A, e, y);
        CHECK(to_host(y)(1) == 0.0f);
    }
    SECTION("y in A's storage, or the same vector as x, goes through a temporary (#1104)") {
        const auto A = filled<tag::row_major>(3, 3, 3);
        vec::dense_vector<float> ref(3);
        mult(A, x, ref);
        {
            mat_in<dev> dA = copy_to<dev>(A);
            const auto dx = copy_to<dev>(x);
            vec_in<dev> y(3, dA.data());   // A's first row
            mult(dA, dx, y);
            const auto h = to_host(y);
            for (std::size_t i = 0; i < 3; ++i) CHECK(std::abs(h(i) - ref(i)) < 1e-4f);
        }
        {
            const auto dA = copy_to<dev>(A);
            vec_in<dev> dx = copy_to<dev>(x);
            mult(dA, dx, dx);
            const auto h = to_host(dx);
            for (std::size_t i = 0; i < 3; ++i) CHECK(std::abs(h(i) - ref(i)) < 1e-4f);
        }
    }
}

TEST_CASE("metal: double takes the host path in shared memory", "[metal][1021]") {
    // Apple GPUs have no FP64: double never reaches MPS. Shared memory is
    // host-accessible, so the host kernels compute it in place.
    require_metal();
    const auto A = filled<tag::row_major, double>(3, 2, 1);
    const auto B = filled<tag::row_major, double>(2, 3, 2);
    mat::dense2D<double> ref(3, 3);
    mult(A, B, ref);
    const auto sA = copy_to<shrd>(A);
    const auto sB = copy_to<shrd>(B);
    mat_in<shrd, tag::row_major, double> sC(3, 3);
    mult(sA, sB, sC);
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j) CHECK(sC(i, j) == ref(i, j));
}

TEST_CASE("metal: shared and device operands both reach MPS, not the host loop", "[metal][1021]") {
    require_metal();
    namespace dt = detail::dispatch_trace;
    const auto A = filled<tag::row_major>(3, 3, 1);
    const vec::dense_vector<float> x = {1.0f, 2.0f, 3.0f};

    dt::reset();
    const auto sA = copy_to<shrd>(A);
    mat_in<shrd> sC(3, 3);
    mult(sA, sA, sC);   // host-accessible, so it enters the Matrix overload
    const auto sx = copy_to<shrd>(x);
    vec_in<shrd> sy(3);
    mult(sA, sx, sy);
    CHECK(dt::count(dt::path::gemm_metal) == 1);
    CHECK(dt::count(dt::path::gemv_metal) == 1);
    CHECK(dt::count(dt::path::gemm_generic) == 0);
    CHECK(dt::count(dt::path::gemv_generic) == 0);

    dt::reset();
    const auto dA = copy_to<dev>(A);
    mat_in<dev> dC(3, 3);
    mult(dA, dA, dC);
    CHECK(dt::count(dt::path::gemm_metal) == 1);
}

TEST_CASE("metal: byte copies at unaligned offsets keep their neighbours (review of #1021)", "[metal][1021]") {
    // On macOS a blit needs four-byte offsets and sizes; a transfer that is
    // not aligned goes through a staging window and must not touch the bytes
    // around it.
    require_metal();
    using bvec = vec_in<dev, unsigned char>;
    vec::dense_vector<unsigned char> h(7);
    for (std::size_t i = 0; i < 7; ++i) h(i) = static_cast<unsigned char>(10 + i);

    bvec d(7);                                   // a 7-byte private buffer
    copy(h, d);
    CHECK(to_host(d)(6) == 16);

    // An unaligned view written from the host: bytes 1..3.
    bvec mid(3, metal::offset(d.data(), 1));
    copy(vec::dense_vector<unsigned char>{1, 2, 3}, mid);
    auto back = to_host(d);
    CHECK(back(0) == 10);
    CHECK(back(1) == 1);
    CHECK(back(3) == 3);
    CHECK(back(4) == 14);

    // Device to device, unaligned on both sides: bytes 1..3 to bytes 4..6.
    bvec tail(3, metal::offset(d.data(), 4));
    copy(mid, tail);
    back = to_host(d);
    CHECK(back(3) == 3);
    CHECK(back(4) == 1);
    CHECK(back(6) == 3);

    // And read back through an unaligned view.
    const auto part = to_host(mid);
    CHECK(part(0) == 1);
    CHECK(part(2) == 3);

    bvec one(1);                                 // a one-byte allocation
    CHECK(to_host(one)(0) == 0);
}

// Only without MTL5_PREFERRED_RUNTIME, which names another runtime on purpose.
#if !defined(MTL5_PREFERRED_RUNTIME)
TEST_CASE("metal: device<> names Metal in a Metal build (review of #1028)", "[metal][1021]") {
    STATIC_REQUIRE(std::is_same_v<runtime::preferred, metal>);
    STATIC_REQUIRE(std::is_same_v<memory_space::device<>, dev>);
    STATIC_REQUIRE(std::is_same_v<memory_space::shared<>, shrd>);
    require_metal();
    vec_in<memory_space::device<>> d(2);
    CHECK(to_host(d)(1) == 0.0f);
}
#endif

TEST_CASE("metal: a pinned operand stays on the host path (review of #1028)", "[metal][1021]") {
    // pinned<metal> is host memory named by a pointer, which MPS cannot read
    // as a buffer: the product runs on the host, with the shared operands
    // read through their host addresses.
    using pin = memory_space::pinned<metal>;
    STATIC_REQUIRE(!interface::metal::gemv_dispatches_v<void, mat_in<shrd>, vec_in<pin>, vec_in<shrd>>);
    STATIC_REQUIRE(!interface::metal::gemm_dispatches_v<void, mat_in<shrd>, mat_in<pin>, mat_in<shrd>>);
    require_metal();
    namespace dt = detail::dispatch_trace;
    mat_in<shrd> A(1, 1);
    A(0, 0) = 3.0f;
    float xbuf[1] = {2.0f};
    vec_in<pin> x(1, xbuf);
    vec_in<shrd> y(1);
    dt::reset();
    mult(A, x, y);
    CHECK(y[0] == 6.0f);
    CHECK(dt::count(dt::path::gemv_metal) == 0);
}

// ---- LU and Cholesky (#1021 part 2) -------------------------------------

namespace {

// A well-conditioned nonsymmetric matrix whose partial pivoting swaps rows:
// the largest entry of each column is off the diagonal.
template <typename Orientation>
mat_in<memory_space::host, Orientation> nonsymmetric(std::size_t n) {
    mat_in<memory_space::host, Orientation> A(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            A(i, j) = float(int((i * 7 + j * 3) % 5) - 2) + (i == (j + 1) % n ? float(4 * n) : 0.0f);
    return A;
}

// A symmetric positive definite matrix: diagonally dominant, with a nonzero
// upper triangle that the factorization must leave alone.
template <typename Orientation>
mat_in<memory_space::host, Orientation> spd(std::size_t n) {
    mat_in<memory_space::host, Orientation> A(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            A(i, j) = i == j ? float(2 * n) : float(int((i + j) % 3) - 1);
    return A;
}

vec::dense_vector<float> rhs(std::size_t n) {
    vec::dense_vector<float> b(n);
    for (std::size_t i = 0; i < n; ++i) b(i) = float(int(i % 4) - 1);
    return b;
}

template <typename Space, typename Orientation>
void check_lu(std::size_t n) {
    const auto A = nonsymmetric<Orientation>(n);
    auto ref = A;
    std::vector<std::size_t> ref_piv;
    REQUIRE(lu_factor(ref, ref_piv) == 0);
    vec::dense_vector<float> ref_x(n);
    lu_solve(ref, ref_piv, ref_x, rhs(n));

    auto dA = copy_to<Space>(A);
    std::vector<std::size_t> piv;
    REQUIRE(lu_factor(dA, piv) == 0);
    CHECK(piv == ref_piv);
    CHECK(close(to_host(dA), ref, 1e-3f));

    const auto db = copy_to<Space>(rhs(n));
    vec_in<Space> dx(n);
    lu_solve(dA, piv, dx, db);
    const auto x = to_host(dx);
    for (std::size_t i = 0; i < n; ++i) CHECK(std::abs(x(i) - ref_x(i)) < 1e-4f);
}

template <typename Space, typename Orientation>
void check_cholesky(std::size_t n, float tol = 1e-4f) {
    const auto A = spd<Orientation>(n);
    auto ref = A;
    REQUIRE(cholesky_factor(ref) == 0);
    vec::dense_vector<float> ref_x(n);
    cholesky_solve(ref, ref_x, rhs(n));

    auto dA = copy_to<Space>(A);
    REQUIRE(cholesky_factor(dA) == 0);
    const auto L = to_host(dA);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j <= i; ++j) CHECK(std::abs(L(i, j) - ref(i, j)) < tol);
    // The strictly upper triangle is the input's, as on the host (#1104).
    std::size_t changed = 0;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = i + 1; j < n; ++j) changed += L(i, j) != A(i, j);
    CHECK(changed == 0);

    const auto db = copy_to<Space>(rhs(n));
    vec_in<Space> dx(n);
    cholesky_solve(dA, dx, db);
    const auto x = to_host(dx);
    for (std::size_t i = 0; i < n; ++i) CHECK(std::abs(x(i) - ref_x(i)) < tol);
}

// Sets interface::metal::cholesky_gpu_min_order for one scope, so that a test
// reaches the GPU's blocked Cholesky at small orders in a LAPACK build too.
struct gpu_cholesky_from {
    std::size_t saved = interface::metal::cholesky_gpu_min_order;
    explicit gpu_cholesky_from(std::size_t n) { interface::metal::cholesky_gpu_min_order = n; }
    ~gpu_cholesky_from() { interface::metal::cholesky_gpu_min_order = saved; }
    gpu_cholesky_from(const gpu_cholesky_from&) = delete;
    gpu_cholesky_from& operator=(const gpu_cholesky_from&) = delete;
};

} // namespace

TEST_CASE("metal: lu_factor and lu_solve run on MPS, in either orientation", "[metal][1021]") {
    require_metal();
    namespace dt = detail::dispatch_trace;
    dt::reset();
    check_lu<dev, tag::row_major>(5);
    check_lu<dev, tag::col_major>(5);
    check_lu<shrd, tag::row_major>(6);
    check_lu<shrd, tag::col_major>(33);
    check_lu<dev, tag::row_major>(1);
    CHECK(dt::count(dt::path::getrf_metal) == 5);
    CHECK(dt::count(dt::path::getrs_metal) == 5);
}

TEST_CASE("metal: cholesky_factor and cholesky_solve on Metal memory, in either orientation", "[metal][1021]") {
    require_metal();
    namespace dt = detail::dispatch_trace;
    dt::reset();
    check_cholesky<dev, tag::row_major>(5);
    check_cholesky<dev, tag::col_major>(5);
    check_cholesky<shrd, tag::row_major>(6);
    check_cholesky<shrd, tag::col_major>(33);
    check_cholesky<dev, tag::col_major>(1);
    CHECK(dt::count(dt::path::potrf_metal) == 5);
    CHECK(dt::count(dt::path::potrs_metal) == 5);
    // With LAPACK linked, the host factors orders below
    // cholesky_gpu_min_order (#1036); without it, the GPU always does.
#if defined(MTL5_HAS_LAPACK)
    CHECK(dt::count(dt::path::potrf_metal_host) == 5);
#else
    CHECK(dt::count(dt::path::potrf_metal_host) == 0);
#endif
}

// The GPU factorization itself, before any host fallback: it must report
// success (status 0, a positive diagonal) and leave the host's factor. Through
// cholesky_factor, a GPU path that always failed would still pass, finished by
// the host (review of #1042).
template <typename Space, typename Orientation>
void check_gpu_cholesky_succeeds(std::size_t n, float tol = 1e-3f) {
    const auto A = spd<Orientation>(n);
    auto ref = A;
    REQUIRE(cholesky_factor(ref) == 0);
    const auto dA = copy_to<Space>(A);
    mat_in<Space, Orientation> dF(n, n);
    std::vector<float> diag(n, -1.0f);
    int status = -1;
    const auto ha = dA.data();
    const auto hf = dF.data();
    REQUIRE(mtl5_metal_spotrf(std::is_same_v<Orientation, tag::col_major> ? 1 : 0, n, ha.object, ha.offset,
                              hf.object, hf.offset, diag.data(), &status) == 0);
    CHECK(status == 0);
    for (std::size_t i = 0; i < n; ++i) CHECK(diag[i] > 0.0f);
    const auto F = to_host(dF);
    std::size_t off = 0, changed = 0;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            if (j <= i) off += !(std::abs(F(i, j) - ref(i, j)) < tol);
            else        changed += F(i, j) != A(i, j);   // the input's, as on the host (#1104)
        }
    CHECK(off == 0);
    CHECK(changed == 0);
}

TEST_CASE("metal: cholesky_factor factors blocks on the GPU, across the block edges (#1036)", "[metal][1036]") {
    require_metal();
    namespace dt = detail::dispatch_trace;
    const gpu_cholesky_from every_order(0);
    dt::reset();
    // Blocks are 64 wide: 63 and 64 are one block, 65 leaves a one-row panel,
    // and 129 and 200 end on a partial block.
    for (std::size_t n : {63u, 64u, 65u, 129u, 200u}) {
        check_cholesky<dev, tag::row_major>(n, 1e-3f);
        check_cholesky<dev, tag::col_major>(n, 1e-3f);
        check_cholesky<shrd, tag::row_major>(n, 1e-3f);
        check_cholesky<shrd, tag::col_major>(n, 1e-3f);
        check_gpu_cholesky_succeeds<dev, tag::row_major>(n);
        check_gpu_cholesky_succeeds<dev, tag::col_major>(n);
        check_gpu_cholesky_succeeds<shrd, tag::row_major>(n);
        check_gpu_cholesky_succeeds<shrd, tag::col_major>(n);
    }
    CHECK(dt::count(dt::path::potrf_metal) == 20);
    CHECK(dt::count(dt::path::potrf_metal_host) == 0);
}

// Factors A = spd(n) on the GPU with mtl5_metal_spotrf and checks the result
// without a host factorization, which at n = 4160 took over 10 s per run:
// L * L^T, formed by MPS, against A, and the strictly upper triangle against
// A's, exactly (#1104).
template <typename Space, typename Orientation>
void check_large_gpu_cholesky(std::size_t n) {
    const auto A = spd<Orientation>(n);
    const auto dA = copy_to<Space>(A);
    mat_in<Space, Orientation> dF(n, n);
    std::vector<float> diag(n, -1.0f);
    int status = -1;
    const auto ha = dA.data();
    const auto hf = dF.data();
    REQUIRE(mtl5_metal_spotrf(std::is_same_v<Orientation, tag::col_major> ? 1 : 0, n, ha.object, ha.offset,
                              hf.object, hf.offset, diag.data(), &status) == 0);
    REQUIRE(status == 0);
    const auto F = to_host(dF);
    mat_in<memory_space::host, tag::row_major> L(n, n), Lt(n, n);
    std::size_t changed = 0;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            L(i, j)  = j <= i ? F(i, j) : 0.0f;
            Lt(j, i) = L(i, j);
            if (j > i) changed += F(i, j) != A(i, j);
        }
    CHECK(changed == 0);
    const auto dL = copy_to<dev>(L);
    const auto dLt = copy_to<dev>(Lt);
    mat_in<dev, tag::row_major> dP(n, n);
    mult(dL, dLt, dP);
    const auto P = to_host(dP);
    // Relative to the diagonal, 2n. Counted with a negated comparison, so a
    // NaN counts: std::max would keep the finite value it already had.
    const float tol = 1e-5f * float(2 * n);
    float worst = 0.0f;
    std::size_t off = 0;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j <= i; ++j) {
            const float e = std::abs(P(i, j) - A(i, j));
            if (!(e < tol)) ++off;
            else worst = std::max(worst, e);
        }
    CAPTURE(worst);
    CHECK(off == 0);
}

TEST_CASE("metal: Cholesky with 128-wide blocks keeps the upper triangle (#1104)", "[metal][1104]") {
    // From n = 4096 the blocks are 128 wide (mtl5_metal_spotrf). 4160 is 32
    // full blocks and a partial one of 64.
    require_metal();
    namespace dt = detail::dispatch_trace;
    const gpu_cholesky_from every_order(0);
    check_large_gpu_cholesky<dev, tag::row_major>(4160);
    check_large_gpu_cholesky<shrd, tag::col_major>(4160);
    // Through cholesky_factor too: the GPU path, and the triangle kept.
    dt::reset();
    const auto A = spd<tag::row_major>(4160);
    auto dA = copy_to<dev>(A);
    REQUIRE(cholesky_factor(dA) == 0);
    CHECK(dt::count(dt::path::potrf_metal) == 1);
    CHECK(dt::count(dt::path::potrf_metal_host) == 0);
    const auto F = to_host(dA);
    std::size_t changed = 0;
    for (std::size_t i = 0; i < 4160; ++i)
        for (std::size_t j = i + 1; j < 4160; ++j) changed += F(i, j) != A(i, j);
    CHECK(changed == 0);
}

TEST_CASE("metal: a failure in a later block returns the host's code and factor (#1036)", "[metal][1036]") {
    // The blocks after a failed one are meaningless; the host factors a copy
    // of the input, so the code and the contents of A are the host's.
    require_metal();
    const gpu_cholesky_from every_order(0);
    auto check = [](auto A) {
        A(150, 150) = -1.0e4f;
        auto ref = A;
        const int ref_info = cholesky_factor(ref);
        REQUIRE(ref_info == 151);
        auto dA = copy_to<dev>(A);
        CHECK(cholesky_factor(dA) == ref_info);
        CHECK(close(to_host(dA), ref, 0.0f));
    };
    check(spd<tag::row_major>(200));
    check(spd<tag::col_major>(200));
}

TEST_CASE("metal: a failed factorization returns the host's code and factor", "[metal][1021]") {
    // MPS's status names no pivot, so the host routine factors a copy of the
    // input: the code and the contents of A are the host's.
    require_metal();
    SECTION("a singular matrix in LU") {
        mat_in<memory_space::host, tag::row_major> A(3, 3);
        A(0, 0) = 1.0f; A(0, 1) = 2.0f; A(0, 2) = 3.0f;
        A(1, 0) = 2.0f; A(1, 1) = 4.0f; A(1, 2) = 6.0f;   // twice row 0
        A(2, 0) = 1.0f; A(2, 1) = 0.0f; A(2, 2) = 1.0f;
        auto ref = A;
        std::vector<std::size_t> ref_piv;
        const int ref_info = lu_factor(ref, ref_piv);
        REQUIRE(ref_info != 0);
        auto dA = copy_to<dev>(A);
        std::vector<std::size_t> piv;
        CHECK(lu_factor(dA, piv) == ref_info);
        CHECK(piv == ref_piv);
        CHECK(close(to_host(dA), ref, 0.0f));
    }
    SECTION("an indefinite matrix in Cholesky") {
        auto A = spd<tag::col_major>(4);
        A(2, 2) = -50.0f;
        auto ref = A;
        const int ref_info = cholesky_factor(ref);
        REQUIRE(ref_info == 3);
        auto dA = copy_to<dev>(A);
        CHECK(cholesky_factor(dA) == ref_info);
        CHECK(close(to_host(dA), ref, 0.0f));
    }
    SECTION("a NaN pivot in LU, which MPS may not report") {
        auto A = nonsymmetric<tag::col_major>(4);
        for (std::size_t j = 0; j < 4; ++j) A(1, j) = std::nanf("");
        auto ref = A;
        std::vector<std::size_t> ref_piv;
        const int ref_info = lu_factor(ref, ref_piv);
        REQUIRE(ref_info != 0);
        auto dA = copy_to<dev>(A);
        std::vector<std::size_t> piv;
        CHECK(lu_factor(dA, piv) == ref_info);
    }
    SECTION("a NaN pivot, which MPS may not report") {
        auto A = spd<tag::row_major>(3);
        A(1, 1) = std::nanf("");
        auto ref = A;
        const int ref_info = cholesky_factor(ref);
        REQUIRE(ref_info == 2);
        auto dA = copy_to<dev>(A);
        CHECK(cholesky_factor(dA) == ref_info);
    }
}

TEST_CASE("metal: factorization edges", "[metal][1021]") {
    require_metal();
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
    SECTION("x the same vector as b goes through a temporary") {
        const std::size_t n = 4;
        const auto A = spd<tag::row_major>(n);
        auto ref = A;
        REQUIRE(cholesky_factor(ref) == 0);
        vec::dense_vector<float> ref_x(n);
        cholesky_solve(ref, ref_x, rhs(n));
        auto dA = copy_to<dev>(A);
        REQUIRE(cholesky_factor(dA) == 0);
        auto xb = copy_to<dev>(rhs(n));
        cholesky_solve(dA, xb, xb);
        const auto x = to_host(xb);
        for (std::size_t i = 0; i < n; ++i) CHECK(std::abs(x(i) - ref_x(i)) < 1e-4f);

        auto L = copy_to<dev>(A);
        std::vector<std::size_t> piv;
        REQUIRE(lu_factor(L, piv) == 0);
        auto yb = copy_to<dev>(rhs(n));
        lu_solve(L, piv, yb, yb);
        const auto y = to_host(yb);
        for (std::size_t i = 0; i < n; ++i) CHECK(std::abs(y(i) - ref_x(i)) < 1e-4f);
    }
    SECTION("mismatched product operands are rejected in every build (review of #1032)") {
        // Called on the backend directly: mult's assert would stop a debug
        // build first. Without the check the library reads past B and x.
        mat_in<dev> A(3, 4), B(2, 5), C(3, 5);
        CHECK_THROWS_AS(interface::metal::gemm(A, B, C), std::invalid_argument);
        vec_in<dev> x(2), y(3);
        CHECK_THROWS_AS(interface::metal::gemv(A, x, y), std::invalid_argument);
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
    SECTION("a non-default accumulator is not offered to MPS") {
        STATIC_REQUIRE(!interface::metal::factor_dispatches_v<double, mat_in<shrd>>);
        STATIC_REQUIRE(interface::metal::factor_dispatches_v<void, mat_in<shrd>>);
        STATIC_REQUIRE(!interface::metal::factor_dispatches_v<void, mat_in<shrd, tag::row_major, double>>);
    }
}
