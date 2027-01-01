// A NaN that compares as a number: a posit's NaR is equal to itself and less than
// every number, so `r <= tol` took it for a converged residual. Seven Krylov
// solvers returned 0, converged, with a NaR in x.
//
// Each solver runs on mtl5_test::nar_shim, which is a double with a posit's NaR,
// and must end as it does on double_shim, whose NaN is unordered.
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <mtl/itl/itl.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/operation/norms.hpp>
#include <mtl/vec/dense_vector.hpp>
#include <mtl5_test/nar_shim.hpp>
#include <mtl5_test/native_shim.hpp>

using namespace mtl;
using mtl5_test::double_shim;
using mtl5_test::nar_shim;

namespace {

template <typename T>
T nan_of() { return std::numeric_limits<T>::quiet_NaN(); }

/// The identity for `good` calls, of solve and adjoint_solve together, and then NaN.
template <typename T>
struct breaking_pc {
    int good;
    mutable int calls = 0;
    void solve(vec::dense_vector<T>& z, const vec::dense_vector<T>& r) const {
        const bool ok = calls++ < good;
        for (std::size_t i = 0; i < r.size(); ++i) z(i) = ok ? r(i) : nan_of<T>();
    }
    void adjoint_solve(vec::dense_vector<T>& z, const vec::dense_vector<T>& r) const { solve(z, r); }
};

template <typename T>
mat::dense2D<T> tridiagonal(std::size_t n) {
    mat::dense2D<T> A(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            A(i, j) = T(i == j ? 4.0 + 0.5 * double(i) : (i == j + 1 || j == i + 1) ? -1.0 : 0.0);
    return A;
}

struct outcome {
    int error, iterations;
    bool operator==(const outcome&) const = default;
};

/// Every solver's outcome on a 12 x 12 SPD system; b(5) is a NaN on request.
template <typename T>
std::vector<std::pair<std::string, outcome>> outcomes(int good_calls, bool nan_in_b) {
    using V = vec::dense_vector<T>;
    const std::size_t n = 12;
    const auto A = tridiagonal<T>(n);
    V b(n);
    for (std::size_t i = 0; i < n; ++i) b(i) = T(1.0 + 0.25 * double(i % 5));
    itl::basic_iteration<T> proto(b, 60, T(1e-9));
    if (nan_in_b) b(5) = nan_of<T>();

    std::vector<std::pair<std::string, outcome>> out;
    auto run = [&](const char* name, auto&& solver) {
        V x(n, T(0));
        auto iter = proto;
        const breaking_pc<T> M{good_calls};
        const int error = solver(x, M, iter);
        out.push_back({name, {error, iter.iterations()}});
    };
    run("cg",           [&](V& x, const auto& M, auto& it) { return itl::cg(A, x, b, M, it); });
    run("minres",       [&](V& x, const auto& M, auto& it) { return itl::minres(A, x, b, M, it); });
    run("bicg",         [&](V& x, const auto& M, auto& it) { return itl::bicg(A, x, b, M, it); });
    run("cgs",          [&](V& x, const auto& M, auto& it) { return itl::cgs(A, x, b, M, it); });
    run("bicgstab",     [&](V& x, const auto& M, auto& it) { return itl::bicgstab(A, x, b, M, it); });
    run("bicgstab_ell", [&](V& x, const auto& M, auto& it) { return itl::bicgstab_ell(A, x, b, M, it, 2); });
    run("qmr",          [&](V& x, const auto& M, auto& it) { return itl::qmr(A, x, b, M, it); });
    run("tfqmr",        [&](V& x, const auto& M, auto& it) { return itl::tfqmr(A, x, b, M, it); });
    run("gmres",        [&](V& x, const auto& M, auto& it) { return itl::gmres(A, x, b, M, it, 5); });
    run("idr_s",        [&](V& x, const auto& M, auto& it) { return itl::idr_s(A, x, b, M, it, 2); });
    return out;
}

void check_same_outcomes(int good_calls, bool nan_in_b, bool succeeds) {
    const auto nar = outcomes<nar_shim>(good_calls, nan_in_b);
    const auto ieee = outcomes<double_shim>(good_calls, nan_in_b);
    REQUIRE(nar.size() == ieee.size());
    for (std::size_t i = 0; i < nar.size(); ++i) {
        INFO(nar[i].first << " after " << good_calls << " good calls: error " << nar[i].second.error << " in "
                          << nar[i].second.iterations << " iterations, with an unordered NaN " << ieee[i].second.error
                          << " in " << ieee[i].second.iterations);
        CHECK((nar[i].second.error == 0) == succeeds);
        CHECK(nar[i].second == ieee[i].second);
    }
}

/// The same with a NaN in one entry.
template <typename T>
mat::dense2D<T> with_nan(std::size_t n) {
    auto A = tridiagonal<T>(n);
    A(n - 1, n - 1) = nan_of<T>();
    return A;
}

} // namespace

TEST_CASE("nar_shim compares as a posit", "[itl][nar]") {
    const nar_shim nar = nan_of<nar_shim>(), zero(0), low = std::numeric_limits<nar_shim>::lowest();
    CHECK(nar == nar);
    CHECK_FALSE(nar != nar);
    CHECK(nar < low);
    CHECK(nar <= zero);
    CHECK_FALSE(nar >= zero);
    CHECK(low < zero);
}

TEST_CASE("The iteration control does not take a NaR for a converged residual", "[itl][iteration][nar]") {
    const nar_shim nar = nan_of<nar_shim>();
    itl::basic_iteration<nar_shim> it(nar_shim(1), 100, nar_shim(1e-2));
    CHECK_FALSE(it.converged_now(nar));
    CHECK_FALSE(it.is_finished());
    CHECK(it.finished(nar));
    CHECK(it.error_code() == itl::basic_iteration<nar_shim>::non_finite);
    // Nor when the reference norm is one too: NaR <= NaR holds.
    it.reset(nar);
    CHECK_FALSE(it.converged_now(nar));
    CHECK(it.finished(nar));
    CHECK(it.error_code() == 6);
    // Numbers are judged as before.
    it.reset(nar_shim(1));
    CHECK_FALSE(it.finished(std::numeric_limits<nar_shim>::max()));
    CHECK(it.finished(nar_shim(0)));
    CHECK(it.error_code() == 0);

    std::ostringstream out;
    itl::cyclic_iteration<nar_shim> cyc(nar_shim(1), 100, nar_shim(1e-2), 10, nar_shim(0), out);
    CHECK(cyc.finished(nar));
    CHECK(cyc.error_code() == 6);
}

TEST_CASE("The norms keep a NaR", "[norms][nar]") {
    const nar_shim nar = nan_of<nar_shim>();
    for (const double other : {0.0, 1.0})
        for (const std::size_t at : {0, 1, 2}) {
            INFO("NaR at " << at << " among " << other);
            vec::dense_vector<nar_shim> v(3, nar_shim(other));
            v(at) = nar;
            CHECK(one_norm(v) == nar);
            CHECK(two_norm(v) == nar);
            CHECK(infinity_norm(v) == nar);
            mat::dense2D<nar_shim> A(3, 3);
            for (std::size_t i = 0; i < 3; ++i)
                for (std::size_t j = 0; j < 3; ++j) A(i, j) = nar_shim(other);
            A(at, 1) = nar;
            CHECK(one_norm(A) == nar);
            CHECK(infinity_norm(A) == nar);
            CHECK(frobenius_norm(A) == nar);
        }
    vec::dense_vector<nar_shim> w(2, nar_shim(-3));
    w(1) = nar_shim(2);
    CHECK(infinity_norm(w) == nar_shim(3));
}

TEST_CASE("Krylov solvers report a NaR as they do a NaN", "[itl][krylov][nar]") {
    check_same_outcomes(1000, false, true);   // a preconditioner that works
    for (const int good : {0, 1, 2, 3, 4, 5, 6, 7}) check_same_outcomes(good, false, false);
    check_same_outcomes(1000, true, false);   // a NaN in b
}

TEST_CASE("Eigensolvers do not converge on a NaN", "[itl][eigen][nar]") {
    const std::size_t n = 6;
    CHECK_FALSE(itl::power_iteration(with_nan<double>(n), vec::dense_vector<double>(n, 1.0), 20).converged);
    CHECK_FALSE(itl::power_iteration(with_nan<nar_shim>(n), vec::dense_vector<nar_shim>(n, nar_shim(1)), 20, nar_shim(1e-10)).converged);
    // Lanczos and Arnoldi hand the projected matrix to an eigensolver that refuses it.
    CHECK_THROWS(itl::lanczos(with_nan<double>(n), vec::dense_vector<double>(n, 1.0), 1));
    CHECK_THROWS(itl::lanczos(with_nan<nar_shim>(n), vec::dense_vector<nar_shim>(n, nar_shim(1)), 1));
    CHECK_THROWS(itl::arnoldi(with_nan<double>(n), vec::dense_vector<double>(n, 1.0), 1));
    // They do on the same matrix without it.
    CHECK(itl::power_iteration(tridiagonal<nar_shim>(n), vec::dense_vector<nar_shim>(n, nar_shim(1)), 2000, nar_shim(1e-8)).converged);
    CHECK(itl::lanczos(tridiagonal<double>(n), vec::dense_vector<double>(n, 1.0), 1).converged);
    CHECK(itl::lanczos(tridiagonal<nar_shim>(n), vec::dense_vector<nar_shim>(n, nar_shim(1)), 1).converged);
    CHECK(itl::arnoldi(tridiagonal<double>(n), vec::dense_vector<double>(n, 1.0), 1).converged);
}
