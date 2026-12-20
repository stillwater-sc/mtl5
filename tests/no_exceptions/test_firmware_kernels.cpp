// MTL5 -- the kernels that firmware runs build and work without exceptions,
// RTTI or threads (issue 1114, eaw issue 79)
//
// Built like test_no_exceptions.cpp (-fno-exceptions -fno-rtti -Werror, GCC
// and Clang), with the default pool and with MTL5_HAS_THREADS 0, the serial
// pool of a C++ library without threads (a bare-metal toolchain's). It
// instantiates the kernels the embodied-ai-workloads MCU firmware uses, in
// float and double, so a raw throw on their paths fails the build. (That all
// of <mtl/mtl.hpp> can be included is test_no_exceptions_all_headers.cpp.) A
// plain executable: Catch2 itself needs exceptions.
#ifdef NDEBUG
#  undef NDEBUG
#endif

#include <mtl/mat/dense2D.hpp>
#include <mtl/memory/copy.hpp>
#include <mtl/operation/cholesky.hpp>
#include <mtl/operation/dot.hpp>
#include <mtl/operation/inv.hpp>
#include <mtl/operation/lu.hpp>
#include <mtl/operation/mult.hpp>
#include <mtl/operation/norms.hpp>
#include <mtl/operation/trans.hpp>
#include <mtl/vec/dense_vector.hpp>

#if MTL5_HAS_EXCEPTIONS
#  error "this test must be built with exceptions disabled"
#endif

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAILED: %s\n", what);
        ++failures;
    }
}

template <typename T>
void kernels(const char* type, T tol) {
    using M = mtl::mat::dense2D<T>;
    using V = mtl::vec::dense_vector<T>;
    std::printf("%s\n", type);

    // gemm and gemv: small integers, so exact in either type.
    const std::size_t n = 40;
    M A(n, n), B(n, n), C(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            A(i, j) = T((i + 2 * j) % 7) - T(3);
            B(i, j) = T((3 * i + j) % 5) - T(2);
        }
    mtl::mult(A, B, C);
    bool ok = true;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            T ref = 0;
            for (std::size_t k = 0; k < n; ++k) ref += A(i, k) * B(k, j);
            ok = ok && C(i, j) == ref;
        }
    check(ok, "mult(A, B, C)");
    M At(n, n);
    mtl::mult(mtl::trans(A), B, At);
    check(At(1, 2) == [&] { T r = 0; for (std::size_t k = 0; k < n; ++k) r += A(k, 1) * B(k, 2); return r; }(),
          "mult(trans(A), B, C)");

    // An SPD system, as the ESKF's innovation covariance is.
    const std::size_t m = 9;
    M S(m, m);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < m; ++j) S(i, j) = (i == j) ? T(m) : T(1) / T(1 + i + j);
    V xs(m), b(m), x(m), y(m);
    for (std::size_t i = 0; i < m; ++i) xs(i) = T(i) - T(4);
    mtl::mult(S, xs, b);
    auto close = [&](const V& v) {
        for (std::size_t i = 0; i < m; ++i)
            if (!(std::abs(v(i) - xs(i)) < tol)) return false;
        return true;
    };

    M L(S);
    check(mtl::cholesky_factor(L) == 0, "cholesky_factor");
    mtl::cholesky_solve(L, x, b);
    check(close(x), "cholesky_solve");

    M LU(S);
    std::vector<std::size_t> piv;
    check(mtl::lu_factor(LU, piv) == 0, "lu_factor");
    mtl::lu_solve(LU, piv, y, b);
    check(close(y), "lu_solve");

    M Si = mtl::inv(S);
    V z(m);
    mtl::mult(Si, b, z);
    check(close(z), "inv");

    M Sc(m, m);
    mtl::copy(S, Sc);
    check(Sc(3, 5) == S(3, 5), "copy");
    check(std::abs(mtl::dot(xs, xs) - T(60)) < tol, "dot");
    check(std::abs(mtl::two_norm(xs) - std::sqrt(T(60))) < tol, "two_norm");
}

} // namespace

int main() {
    kernels<float>("float", 1e-4f);
    kernels<double>("double", 1e-12);
#if !MTL5_HAS_THREADS
    check(mtl::parallel::pool().size() == 1u, "serial pool size");
#endif
    if (failures == 0) std::printf("firmware kernels without exceptions: all checks passed\n");
    return failures == 0 ? 0 : 1;
}
