// MTL5 Phase 14 -- Tests for LAPACK dispatch paths
// These tests verify that the dispatch logic in LU, QR, Cholesky, SVD, and
// eigenvalue operations produces correct results. When MTL5_HAS_LAPACK is defined,
// the LAPACK-accelerated paths are exercised; otherwise the C++ fallback paths are tested.
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/vec/dense_vector.hpp>
#include <mtl/operation/lu.hpp>
#include <mtl/operation/qr.hpp>
#include <mtl/operation/cholesky.hpp>
#include <mtl/operation/svd.hpp>
#include <mtl/operation/eigenvalue_symmetric.hpp>
#include <mtl/operation/eigenvalue.hpp>
#include <mtl/operation/mult.hpp>
#include <mtl/operation/norms.hpp>
#include <mtl/operation/operators.hpp>
#include <mtl/math/identity.hpp>
#include <vector>
#include <cmath>
#include <complex>
#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>

using namespace mtl;
using Catch::Matchers::WithinAbs;
using cplxd = std::complex<double>;

// -- LU dispatch -------------------------------------------------------------

TEST_CASE("lu_factor and lu_solve produce correct solution", "[interface][lapack]") {
    // A = [2 1; 5 3], b = [4; 7] => x = [5; -6]
    mat::dense2D<double> A(2, 2);
    A(0,0) = 2.0; A(0,1) = 1.0;
    A(1,0) = 5.0; A(1,1) = 3.0;

    vec::dense_vector<double> b = {4.0, 7.0};
    vec::dense_vector<double> x(2, 0.0);

    std::vector<std::size_t> pivot;
    int info = lu_factor(A, pivot);
    REQUIRE(info == 0);

    lu_solve(A, pivot, x, b);
    REQUIRE_THAT(x(0), WithinAbs(5.0, 1e-10));
    REQUIRE_THAT(x(1), WithinAbs(-6.0, 1e-10));
}

TEST_CASE("lu_apply convenience function", "[interface][lapack]") {
    mat::dense2D<double> A(3, 3);
    A(0,0) = 1; A(0,1) = 2; A(0,2) = 3;
    A(1,0) = 4; A(1,1) = 5; A(1,2) = 6;
    A(2,0) = 7; A(2,1) = 8; A(2,2) = 10;

    vec::dense_vector<double> b = {1.0, 2.0, 3.0};
    vec::dense_vector<double> x(3, 0.0);

    int info = lu_apply(A, x, b);
    REQUIRE(info == 0);

    // Verify: original A * x should equal b
    // Reconstruct original A
    mat::dense2D<double> A_orig(3, 3);
    A_orig(0,0) = 1; A_orig(0,1) = 2; A_orig(0,2) = 3;
    A_orig(1,0) = 4; A_orig(1,1) = 5; A_orig(1,2) = 6;
    A_orig(2,0) = 7; A_orig(2,1) = 8; A_orig(2,2) = 10;

    vec::dense_vector<double> Ax(3, 0.0);
    mult(A_orig, x, Ax);
    for (int i = 0; i < 3; ++i)
        REQUIRE_THAT(Ax(i), WithinAbs(b(i), 1e-10));
}

// -- QR dispatch -------------------------------------------------------------

TEST_CASE("qr_factor produces valid Q and R", "[interface][lapack]") {
    mat::dense2D<double> A(3, 3);
    A(0,0) = 12; A(0,1) = -51; A(0,2) = 4;
    A(1,0) = 6;  A(1,1) = 167; A(1,2) = -68;
    A(2,0) = -4; A(2,1) = 24;  A(2,2) = -41;

    // Save original
    mat::dense2D<double> A_orig(3, 3);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            A_orig(i, j) = A(i, j);

    vec::dense_vector<double> tau;
    int info = qr_factor(A, tau);
    REQUIRE(info == 0);

    auto Q = qr_extract_Q(A, tau);
    auto R = qr_extract_R(A);

    // Verify Q*R = A_orig
    mat::dense2D<double> QR(3, 3);
    mult(Q, R, QR);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            REQUIRE_THAT(QR(i, j), WithinAbs(A_orig(i, j), 1e-8));
}

TEST_CASE("qr_factor's generic path gives LAPACK geqrf's R, signs included (#672)",
          "[interface][lapack][672]") {
    // From 5.22.0 the generic reflector takes dlarfg's sign, so the R of a
    // LAPACK build and of the generic loop agree to rounding, diagonal signs
    // included. Before, the generic R had a non-negative diagonal and geqrf's
    // did not. A non-void accumulator keeps qr_factor on the generic path in
    // a LAPACK build; without LAPACK both calls run it.
    mat::dense2D<double> A(4, 3);
    A(0,0) = 12; A(0,1) = -51; A(0,2) = 4;
    A(1,0) = 6;  A(1,1) = 167; A(1,2) = -68;
    A(2,0) = -4; A(2,1) = 24;  A(2,2) = -41;
    A(3,0) = 1;  A(3,1) = -2;  A(3,2) = 3;
    mat::dense2D<double> B(4, 3);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 3; ++j)
            B(i, j) = A(i, j);

    vec::dense_vector<double> ta, tb;
    REQUIRE(qr_factor(A, ta) == 0);            // geqrf in a LAPACK build
    REQUIRE(qr_factor<double>(B, tb) == 0);    // always the generic loop
    for (int i = 0; i < 3; ++i)
        for (int j = i; j < 3; ++j)
            REQUIRE_THAT(B(i, j), WithinAbs(A(i, j), 1e-12));
    REQUIRE(A(0, 0) < 0.0);                    // pivot 12 > 0: onto -||x||
}

// -- Cholesky dispatch -------------------------------------------------------

TEST_CASE("cholesky_factor and cholesky_solve on SPD matrix", "[interface][lapack]") {
    // A = [4 2; 2 3] (SPD), b = [1; 2] => x = [-1/8; 3/4]
    mat::dense2D<double> A(2, 2);
    A(0,0) = 4.0; A(0,1) = 2.0;
    A(1,0) = 2.0; A(1,1) = 3.0;

    int info = cholesky_factor(A);
    REQUIRE(info == 0);

    // Verify L(0,0) = sqrt(4) = 2
    REQUIRE_THAT(A(0,0), WithinAbs(2.0, 1e-10));

    vec::dense_vector<double> b = {1.0, 2.0};
    vec::dense_vector<double> x(2, 0.0);

    cholesky_solve(A, x, b);
    REQUIRE_THAT(x(0), WithinAbs(-0.125, 1e-10));
    REQUIRE_THAT(x(1), WithinAbs(0.75, 1e-10));
}

TEST_CASE("cholesky_factor detects non-SPD matrix", "[interface][lapack]") {
    mat::dense2D<double> A(2, 2);
    A(0,0) = 1.0; A(0,1) = 2.0;
    A(1,0) = 2.0; A(1,1) = 1.0;  // Not positive definite

    int info = cholesky_factor(A);
    REQUIRE(info != 0);
}

namespace {

/// A symmetric positive definite n x n matrix (diagonally dominant), with a
/// non-symmetric marker in its strictly upper triangle: cholesky_factor reads
/// only the lower triangle and must leave the upper one as it was.
template <typename T, typename Orientation>
mat::dense2D<T, mat::parameters<Orientation>> spd_with_upper_marker(std::size_t n) {
    mat::dense2D<T, mat::parameters<Orientation>> A(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            A(i, j) = j > i ? T(1000 + 7 * i + j)
                            : (i == j ? T(n) + T(1) : T(((i * 31 + j * 17) % 13)) / T(13) - T(0.5));
    return A;
}

template <typename T, typename Orientation>
void check_cholesky_against_generic(std::size_t n, T tol) {
    auto A = spd_with_upper_marker<T, Orientation>(n);
    auto R = A;
    REQUIRE(cholesky_factor(A) == 0);                                // LAPACK
    REQUIRE(cholesky_factor(R, tag::subtract_term_by_term{}) == 0);   // never LAPACK
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            if (j <= i) CHECK(std::abs(A(i, j) - R(i, j)) <= tol);
            else        CHECK(A(i, j) == T(1000 + 7 * i + j));        // untouched
        }
}

} // namespace

TEST_CASE("cholesky_factor factors either orientation in place, as the generic path does (#1036)",
          "[interface][lapack][1036]") {
    // n = 200 runs LAPACK's blocked potrf, not only its unblocked kernel.
    for (std::size_t n : {1u, 2u, 37u, 200u}) {
        check_cholesky_against_generic<double, tag::row_major>(n, 1e-12);
        check_cholesky_against_generic<double, tag::col_major>(n, 1e-12);
        check_cholesky_against_generic<float, tag::row_major>(n, 1e-4f);
        check_cholesky_against_generic<float, tag::col_major>(n, 1e-4f);
    }
}

namespace {

/// A general m x n matrix whose entries are distinct, and whose LU needs
/// row interchanges.
template <typename T, typename Orientation>
mat::dense2D<T, mat::parameters<Orientation>> general_matrix(std::size_t m, std::size_t n) {
    mat::dense2D<T, mat::parameters<Orientation>> A(m, n);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j)
            A(i, j) = T(((i * 37 + j * 11) % 23)) / T(23) - T(0.5) + (i == j ? T(0.25) : T(0));
    return A;
}

/// Agreement to rounding: |x - y| <= 64 eps max(1, |y|).
template <typename T>
bool close(T x, T y) {
    return std::abs(x - y) <= T(64) * std::numeric_limits<T>::epsilon() * std::max(T(1), std::abs(y));
}

template <typename T>
void check_row_major_lu_matches_col_major(std::size_t n) {
    auto R = general_matrix<T, tag::row_major>(n, n);
    auto C = general_matrix<T, tag::col_major>(n, n);
    std::vector<std::size_t> pr(n), pc(n);
    REQUIRE(lu_factor(R, pr) == lu_factor(C, pc));
    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(pr[i] == pc[i]);
        for (std::size_t j = 0; j < n; ++j) REQUIRE(close(R(i, j), C(i, j)));
    }
}

template <typename T>
void check_row_major_qr_matches_col_major(std::size_t m, std::size_t n) {
    auto R = general_matrix<T, tag::row_major>(m, n);
    auto C = general_matrix<T, tag::col_major>(m, n);
    vec::dense_vector<T> tr, tc;
    REQUIRE(qr_factor(R, tr) == qr_factor(C, tc));
    REQUIRE(tr.size() == tc.size());
    for (std::size_t k = 0; k < tr.size(); ++k) REQUIRE(close(tr[k], tc[k]));
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) REQUIRE(close(R(i, j), C(i, j)));
}

} // namespace

// With LAPACK, a row-major matrix is transposed into column-major scratch and
// back (cache-blocked since issue 1040), so it gets the column-major factor and
// pivots. Only to rounding: the scratch is a different buffer from the
// column-major matrix's own storage, and Accelerate's geqrf gives a tau that
// differs in the last bit between the two (seen on macOS CI). Sizes cross the
// transpose's 32-element tiles, and the QR shapes are tall and wide, where a
// swapped rows/cols in either copy would show far above rounding.
TEST_CASE("a row-major LU and QR equal the column-major ones (issue 1040)",
          "[interface][lapack][1040]") {
    for (std::size_t n : {1u, 2u, 31u, 33u, 200u}) {
        check_row_major_lu_matches_col_major<double>(n);
        check_row_major_lu_matches_col_major<float>(n);
    }
    const std::size_t shapes[][2] = {{1, 1}, {33, 33}, {70, 45}, {45, 70}, {200, 129}, {1, 40}, {40, 1}};
    for (const auto& s : shapes) {
        check_row_major_qr_matches_col_major<double>(s[0], s[1]);
        check_row_major_qr_matches_col_major<float>(s[0], s[1]);
    }
}

TEST_CASE("cholesky_factor reports the first non-positive pivot in either orientation (#1036)",
          "[interface][lapack][1036]") {
    auto check = [](auto A) {
        const std::size_t n = A.num_rows();
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j <= i; ++j) A(i, j) = i == j ? 4.0 : 0.0;
        A(3, 3) = -1.0;   // the leading 4 x 4 minor is not positive definite
        CHECK(cholesky_factor(A) == 4);
    };
    check(mat::dense2D<double, mat::parameters<tag::row_major>>(6, 6));
    check(mat::dense2D<double, mat::parameters<tag::col_major>>(6, 6));
}

// -- SVD dispatch ------------------------------------------------------------

TEST_CASE("svd decomposes matrix correctly", "[interface][lapack]") {
    mat::dense2D<double> A(2, 2);
    A(0,0) = 3.0; A(0,1) = 0.0;
    A(1,0) = 0.0; A(1,1) = 4.0;

    mat::dense2D<double> U, S, V;
    svd(A, U, S, V, 1e-10);

    // Singular values should be 4 and 3 (sorted descending for LAPACK, may vary for C++)
    std::vector<double> sv = {S(0,0), S(1,1)};
    std::sort(sv.begin(), sv.end());
    REQUIRE_THAT(sv[0], WithinAbs(3.0, 1e-6));
    REQUIRE_THAT(sv[1], WithinAbs(4.0, 1e-6));
}

TEST_CASE("svd: U*S*V^T reconstructs A", "[interface][lapack]") {
    mat::dense2D<double> A(2, 2);
    A(0,0) = 1.0; A(0,1) = 2.0;
    A(1,0) = 3.0; A(1,1) = 4.0;

    mat::dense2D<double> U, S, V;
    svd(A, U, S, V, 1e-10);

    // Reconstruct: A_recon = U * S * V^T
    mat::dense2D<double> US(2, 2), A_recon(2, 2);
    mult(U, S, US);

    // V^T
    mat::dense2D<double> VT(2, 2);
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            VT(i, j) = V(j, i);

    mult(US, VT, A_recon);

    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            REQUIRE_THAT(A_recon(i, j), WithinAbs(A(i, j), 1e-6));
}

// -- Eigenvalue dispatch -----------------------------------------------------

TEST_CASE("eigenvalue_symmetric produces correct eigenvalues", "[interface][lapack]") {
    // Diagonal matrix: eigenvalues = {1, 2, 3}
    mat::dense2D<double> A(3, 3);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            A(i, j) = (i == j) ? static_cast<double>(i + 1) : 0.0;

    auto eigs = eigenvalue_symmetric(A);
    REQUIRE(eigs.size() == 3);
    REQUIRE_THAT(eigs(0), WithinAbs(1.0, 1e-8));
    REQUIRE_THAT(eigs(1), WithinAbs(2.0, 1e-8));
    REQUIRE_THAT(eigs(2), WithinAbs(3.0, 1e-8));
}

TEST_CASE("eigenvalue_symmetric on 2x2 SPD", "[interface][lapack]") {
    // A = [2 1; 1 2], eigenvalues = 1 and 3
    mat::dense2D<double> A(2, 2);
    A(0,0) = 2.0; A(0,1) = 1.0;
    A(1,0) = 1.0; A(1,1) = 2.0;

    auto eigs = eigenvalue_symmetric(A);
    REQUIRE(eigs.size() == 2);
    REQUIRE_THAT(eigs(0), WithinAbs(1.0, 1e-8));
    REQUIRE_THAT(eigs(1), WithinAbs(3.0, 1e-8));
}

// -- Complex Hermitian eigenvalue dispatch (cheev/zheev) ---------------------
// eigenvalue_symmetric routes a complex Hermitian matrix to LAPACK heev when
// MTL5_HAS_LAPACK is defined AND the matrix is column-major (LAPACK is
// column-major; the dispatch guards on !is_row_major_v<M>, exactly as the real
// syev / geev / BLAS-L3 dispatch tests do). dense2D defaults to row-major, so
// these tests use col-major explicitly -- otherwise the call silently takes the
// generic path and the cross-check proves nothing. eigenvalue_symmetric_generic
// is ALWAYS the in-house path, so comparing the two is the genuine native-vs-
// LAPACK cross-check the self-consistent #414 tests could not do. (In a build
// without LAPACK, eigenvalue_symmetric also runs generic, so the comparison
// degenerates to a still-valid native self-check.)
using col_params = mat::parameters<tag::col_major>;
using cmat       = mat::dense2D<cplxd, col_params>;

// Hermitian A = 2*I + v*v^H has eigenvalues {2 (mult n-1), 2+||v||^2}. With
// v = {1, i, 1+i, 2}, ||v||^2 = 8, so the spectrum is {2, 2, 2, 10} -- a known,
// degenerate spectrum that also stresses the repeated-eigenvalue subspace.
static cmat hermitian_rank1_update() {
    const std::size_t n = 4;
    cplxd v[4] = { cplxd(1,0), cplxd(0,1), cplxd(1,1), cplxd(2,0) };
    cmat A(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            A(i, j) = (i == j ? cplxd(2,0) : cplxd(0,0)) + v[i] * std::conj(v[j]);
    return A;
}

TEST_CASE("heev dispatch: complex Hermitian 2x2 known spectrum",
          "[interface][lapack][complex]") {
    // [[2, i], [-i, 2]] has eigenvalues 1 and 3.
    cmat A(2, 2);
    A(0,0) = cplxd(2,0);  A(0,1) = cplxd(0,1);
    A(1,0) = cplxd(0,-1); A(1,1) = cplxd(2,0);

    auto eigs = eigenvalue_symmetric(A);   // zheev under LAPACK, generic otherwise
    REQUIRE(eigs.size() == 2);
    REQUIRE_THAT(eigs(0), WithinAbs(1.0, 1e-9));
    REQUIRE_THAT(eigs(1), WithinAbs(3.0, 1e-9));
}

TEST_CASE("heev dispatch: known degenerate spectrum {2,2,2,10}",
          "[interface][lapack][complex]") {
    auto A = hermitian_rank1_update();
    auto eigs = eigenvalue_symmetric(A);
    REQUIRE(eigs.size() == 4);
    REQUIRE_THAT(eigs(0), WithinAbs(2.0,  1e-9));
    REQUIRE_THAT(eigs(1), WithinAbs(2.0,  1e-9));
    REQUIRE_THAT(eigs(2), WithinAbs(2.0,  1e-9));
    REQUIRE_THAT(eigs(3), WithinAbs(10.0, 1e-9));
}

TEST_CASE("heev vs native: eigenvalues agree on a dense 5x5 Hermitian",
          "[interface][lapack][complex]") {
    constexpr std::size_t n = 5;
    cmat A(n, n);
    for (std::size_t i = 0; i < n; ++i) {
        A(i, i) = cplxd(double(2 * i + 1), 0.0);
        for (std::size_t j = i + 1; j < n; ++j) {
            cplxd z(0.5 * double(i + 1) - 0.25 * double(j),
                    0.3 * double(j + 1) - 0.2 * double(i));
            A(i, j) = z;
            A(j, i) = std::conj(z);
        }
    }

    auto native = eigenvalue_symmetric_generic(A);  // in-house reduction + QR
    auto disp   = eigenvalue_symmetric(A);           // LAPACK zheev when available

    REQUIRE(native.size() == n);
    REQUIRE(disp.size()   == n);
    // Both ascending; compare elementwise. Under LAPACK this is native vs zheev.
    for (std::size_t i = 0; i < n; ++i)
        REQUIRE_THAT(disp(i), WithinAbs(native(i), 1e-9));
}

// -- #417: the DEFAULT (row-major) dense2D now dispatches to LAPACK too -------
// The eigen/SVD/geev dispatches build a column-major copy through the (i,j)
// accessor, so the old !is_row_major_v guard was redundant and only kept the
// default matrix type on the generic path. These tests use the DEFAULT
// (row-major) dense2D -- no col_params -- and check the LAPACK result matches the
// in-house path. (Verified out-of-band that a row-major-only eigen translation
// unit references dsyev_/zheev_ after the guard drop; before it, none did, so the
// dispatch really was dead for row-major.)

TEST_CASE("row-major dispatch: real symmetric eigenvalues match generic",
          "[interface][lapack][rowmajor]") {
    constexpr std::size_t n = 4;
    mat::dense2D<double> A(n, n);   // default row-major
    for (std::size_t i = 0; i < n; ++i) {
        A(i, i) = double(i + 1);
        for (std::size_t j = i + 1; j < n; ++j) {
            double v = 0.3 * double(i + 1) - 0.1 * double(j);
            A(i, j) = v; A(j, i) = v;
        }
    }
    auto disp = eigenvalue_symmetric(A);            // dsyev under LAPACK (row-major now)
    auto gen  = eigenvalue_symmetric_generic(A);    // in-house
    REQUIRE(disp.size() == n);
    for (std::size_t i = 0; i < n; ++i)
        REQUIRE_THAT(disp(i), WithinAbs(gen(i), 1e-9));
}

TEST_CASE("row-major dispatch: complex Hermitian eigenvalues match generic",
          "[interface][lapack][rowmajor][complex]") {
    constexpr std::size_t n = 4;
    mat::dense2D<cplxd> A(n, n);   // default row-major -- the case #416 could not cover
    for (std::size_t i = 0; i < n; ++i) {
        A(i, i) = cplxd(double(i + 2), 0.0);
        for (std::size_t j = i + 1; j < n; ++j) {
            cplxd z(0.4 * double(i + 1) - 0.1 * double(j),
                    0.25 * double(j) - 0.15 * double(i + 1));
            A(i, j) = z; A(j, i) = std::conj(z);
        }
    }
    auto disp = eigenvalue_symmetric(A);            // zheev under LAPACK (row-major now)
    auto gen  = eigenvalue_symmetric_generic(A);    // in-house reduction + QR
    REQUIRE(disp.size() == n);
    for (std::size_t i = 0; i < n; ++i)
        REQUIRE_THAT(disp(i), WithinAbs(gen(i), 1e-9));
}

TEST_CASE("row-major dispatch: general eigenvalue (geev) known real spectrum",
          "[interface][lapack][rowmajor]") {
    // Upper-triangular, so the eigenvalues are the diagonal {2, 3, 5}. Not
    // symmetric -> exercises the general geev dispatch, not syev.
    mat::dense2D<double> A(3, 3);   // default row-major
    A(0,0)=2; A(0,1)=1; A(0,2)=0;
    A(1,0)=0; A(1,1)=3; A(1,2)=1;
    A(2,0)=0; A(2,1)=0; A(2,2)=5;

    auto eigs = eigenvalue(A);      // geev under LAPACK (row-major now), else in-house QR
    REQUIRE(eigs.size() == 3);
    std::vector<double> re{ eigs(0).real(), eigs(1).real(), eigs(2).real() };
    std::sort(re.begin(), re.end());
    REQUIRE_THAT(re[0], WithinAbs(2.0, 1e-9));
    REQUIRE_THAT(re[1], WithinAbs(3.0, 1e-9));
    REQUIRE_THAT(re[2], WithinAbs(5.0, 1e-9));
    for (std::size_t i = 0; i < 3; ++i)
        REQUIRE_THAT(eigs(i).imag(), WithinAbs(0.0, 1e-9));
}

// -- Empty input and failing info codes (#849) --------------------------------
//
// With LAPACK, syev and gesdd were called with lda = 0 for an empty A; both
// reject it, and reference LAPACK's xerbla prints the bad parameter and stops
// the process, so before #849 these cases did not fail: they ended the test
// binary. Without LAPACK the same cases check the generic paths.

TEST_CASE("eigenvalue_symmetric of a 0x0 matrix is empty (#849)", "[interface][lapack][849]") {
    mat::dense2D<double> A(0, 0);
    REQUIRE(eigenvalue_symmetric(A).size() == 0);
    mat::dense2D<float> Af(0, 0);
    REQUIRE(eigenvalue_symmetric(Af).size() == 0);
    mat::dense2D<cplxd> Ac(0, 0);
    REQUIRE(eigenvalue_symmetric(Ac).size() == 0);
}

TEST_CASE("full svd of an empty matrix: identity U and V, empty S (#849)", "[interface][lapack][849]") {
    const auto check = [](std::size_t m, std::size_t n) {
        INFO("A is " << m << " x " << n);
        mat::dense2D<double> A(m, n), U, S, V;
        svd(A, U, S, V);
        REQUIRE(U.num_rows() == m);
        REQUIRE(U.num_cols() == m);
        REQUIRE(S.num_rows() == m);
        REQUIRE(S.num_cols() == n);
        REQUIRE(V.num_rows() == n);
        REQUIRE(V.num_cols() == n);
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < m; ++j) REQUIRE(U(i, j) == (i == j ? 1.0 : 0.0));
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) REQUIRE(V(i, j) == (i == j ? 1.0 : 0.0));
    };
    check(0, 0);
    check(3, 0);
    check(0, 3);

    mat::dense2D<float> Af(2, 0), Uf, Sf, Vf;
    svd(Af, Uf, Sf, Vf);
    REQUIRE(Uf.num_rows() == 2);
    REQUIRE(Sf.num_cols() == 0);
    REQUIRE(Vf.num_rows() == 0);
}

#ifdef MTL5_HAS_LAPACK
// A NaN or Inf in A. syev and heev return info > 0 for it (the QL/QR iteration
// does not converge; info = 2 for this 3x3 with reference LAPACK and
// OpenBLAS), and before #849 that info code was dropped and NaN eigenvalues
// came back as a result. Since #853 the input is rejected before LAPACK runs,
// with std::invalid_argument, on every path.
TEST_CASE("eigenvalue_symmetric throws when syev or heev fails (#849)", "[interface][lapack][849]") {
    for (const double bad : {std::nan(""), HUGE_VAL}) {
        INFO("bad entry " << bad);
        mat::dense2D<double> A(3, 3);
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j) A(i, j) = 0.0;
        A(0, 0) = 2; A(1, 1) = bad; A(2, 2) = 2;
        A(0, 1) = A(1, 0) = 1; A(1, 2) = A(2, 1) = 1;
        REQUIRE_THROWS_AS(eigenvalue_symmetric(A), std::invalid_argument);

        mat::dense2D<float> Af(3, 3);
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j) Af(i, j) = static_cast<float>(A(i, j));
        REQUIRE_THROWS_AS(eigenvalue_symmetric(Af), std::invalid_argument);

        mat::dense2D<cplxd> Ac(3, 3);
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j) Ac(i, j) = cplxd(A(i, j), 0.0);
        REQUIRE_THROWS_AS(eigenvalue_symmetric(Ac), std::invalid_argument);
    }
}

// syev copies a 1x1 A to W without iterating and returns info = 0, so [Inf]
// came back as {Inf}. Since #853 every size is rejected alike, as
// docs/algorithms/eigenvalues.md says.
TEST_CASE("eigenvalue_symmetric of a 1x1 [Inf] throws (#849, #853)", "[interface][lapack][849]") {
    mat::dense2D<double> A(1, 1);
    A(0, 0) = HUGE_VAL;
    REQUIRE_THROWS_AS(eigenvalue_symmetric(A), std::invalid_argument);
}
#endif
