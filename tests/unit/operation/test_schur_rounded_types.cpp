// MTL5 -- schur() in number types whose precision depends on the magnitude (#1231)
//
// Two stand-ins, each a double rounded after every operation:
//   tapered  45 significant bits near 1 and one fewer for each factor of 16
//            away from it, as a posit with two exponent bits has
//   half     11 significant bits, nothing finer than 2^-24, and infinity above
//            65504: IEEE half
//
// In the first, schur() lost the orthogonality of Q: lanv2() normalized its
// rotations by lengths near eps, where few bits are left. In the second, the
// iteration did not converge: the deflation test compares a subdiagonal entry
// with its diagonal neighbours, and rounding in the subnormal range keeps it
// above that bound.
#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <cmath>
#include <compare>
#include <limits>
#include <random>
#include <stdexcept>
#include <mtl/mtl.hpp>
#include <mtl5_test/limits_of.hpp>

using namespace mtl;

namespace {

struct tapered_format {
    static constexpr double eps = 0x1p-44;
    static double round(double x) {
        if (x == 0 || !std::isfinite(x)) return x;
        const int e = std::ilogb(x);
        const int bits = std::max(1, 45 - std::abs(e) / 4);
        const int ulp = e - bits + 1;
        return std::ldexp(std::nearbyint(std::ldexp(x, -ulp)), ulp);
    }
};

struct half_format {
    static constexpr double eps = 0x1p-10;
    static double round(double x) {
        if (x == 0 || !std::isfinite(x)) return x;
        const int ulp = std::max(std::ilogb(x) - 10, -24);
        const double r = std::ldexp(std::nearbyint(std::ldexp(x, -ulp)), ulp);
        return std::abs(r) > 65504.0 ? std::copysign(HUGE_VAL, r) : r;
    }
};

template <typename Format>
struct rounded {
    double v = 0.0;
    rounded() = default;
    rounded(double d) : v(Format::round(d)) {}
    explicit operator double() const { return v; }
    friend rounded operator+(rounded a, rounded b) { return a.v + b.v; }
    friend rounded operator-(rounded a, rounded b) { return a.v - b.v; }
    friend rounded operator*(rounded a, rounded b) { return a.v * b.v; }
    friend rounded operator/(rounded a, rounded b) { return a.v / b.v; }
    friend rounded operator-(rounded a) { return -a.v; }
    rounded& operator+=(rounded o) { return *this = *this + o; }
    rounded& operator-=(rounded o) { return *this = *this - o; }
    rounded& operator*=(rounded o) { return *this = *this * o; }
    rounded& operator/=(rounded o) { return *this = *this / o; }
    friend bool operator==(rounded a, rounded b) { return a.v == b.v; }
    friend auto operator<=>(rounded a, rounded b) { return a.v <=> b.v; }
    friend rounded sqrt(rounded a) { return std::sqrt(a.v); }
    friend rounded abs(rounded a) { return std::abs(a.v); }
};

using tapered = rounded<tapered_format>;
using half = rounded<half_format>;

} // namespace

template <> class std::numeric_limits<tapered> : public mtl5_test::limits_of<tapered, double> {
public:
    static constexpr int digits = 45;
    static tapered epsilon() noexcept { return tapered_format::eps; }
    static tapered min() noexcept { return 0x1p-176; }
    static tapered max() noexcept { return 0x1p176; }
    static tapered lowest() noexcept { return -0x1p176; }
};

template <> class std::numeric_limits<half> : public mtl5_test::limits_of<half, double> {
public:
    static constexpr int digits = 11;
    static half epsilon() noexcept { return half_format::eps; }
    static half min() noexcept { return 0x1p-14; }
    static half max() noexcept { return 65504.0; }
    static half lowest() noexcept { return -65504.0; }
    static half denorm_min() noexcept { return 0x1p-24; }
};

namespace {

template <typename T>
double eps_of() { return double(std::numeric_limits<T>::epsilon()); }

struct errors { double backward, orthogonal; };   // in units of eps

/// ||A Q - Q R||_F / ||A||_F and ||Q^T Q - I||_F, computed in double.
template <typename T>
errors measure(const mat::dense2D<T>& A, const mat::dense2D<T>& Q, const mat::dense2D<T>& R) {
    const std::size_t n = A.num_rows();
    double b = 0, a = 0, o = 0;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            double e = 0, g = i == j ? -1.0 : 0.0;
            for (std::size_t k = 0; k < n; ++k) {
                e += double(A(i, k)) * double(Q(k, j)) - double(Q(i, k)) * double(R(k, j));
                g += double(Q(k, i)) * double(Q(k, j));
            }
            b += e * e;
            o += g * g;
            a += double(A(i, j)) * double(A(i, j));
        }
    return {std::sqrt(b / a) / eps_of<T>(), std::sqrt(o) / eps_of<T>()};
}

/// A random orthogonal matrix. Its Schur form has 2x2 blocks [c s; -s c],
/// for which both lengths lanv2() normalizes by are rounding errors.
mat::dense2D<double> random_orthogonal(std::size_t n, unsigned seed) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<double> u(-1, 1);
    mat::dense2D<double> F(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) F(i, j) = u(g);
    vec::dense_vector<double> tau(n);
    qr_factor(F, tau);
    return qr_extract_Q(F, tau);
}

template <typename T>
mat::dense2D<T> converted(const mat::dense2D<double>& A) {
    mat::dense2D<T> B(A.num_rows(), A.num_cols());
    for (std::size_t i = 0; i < A.num_rows(); ++i)
        for (std::size_t j = 0; j < A.num_cols(); ++j) B(i, j) = T(A(i, j));
    return B;
}

/// |cs^2 + sn^2 - 1| of lanv2()'s rotation for the block [a b; c d], in eps.
template <typename T>
double rotation_error(double a, double b, double c, double d) {
    T ta(a), tb(b), tc(c), td(d), r1, i1, r2, i2, cs, sn;
    detail::lanv2(ta, tb, tc, td, r1, i1, r2, i2, cs, sn, std::numeric_limits<T>::epsilon());
    return std::abs(double(cs) * double(cs) + double(sn) * double(sn) - 1) / eps_of<T>();
}

} // namespace

TEST_CASE("lanv2: the rotation is orthogonal however small the lengths it is formed from",
          "[operation][schur]") {
    std::mt19937 g(3);
    std::uniform_real_distribution<double> u(0.5, 1);
    for (int i = 0; i < 200; ++i) {
        const double s = u(g), t = u(g), w = u(g);
        for (const double tiny : {1e-3, 1e-6, 1e-9, 1e-12}) {
            INFO("tiny = " << tiny << ", sample " << i);
            // Complex eigenvalues of a nearly normal block: a - d and b + c are tiny.
            CHECK(rotation_error<tapered>(0.5, s, -s * (1 + tiny * t), 0.5 * (1 + tiny * w)) < 8);
            // Real eigenvalues, with c and the eigenvalue gap tiny.
            CHECK(rotation_error<tapered>(tiny * s, t, tiny * tiny * w, tiny * t * 0.1) < 8);
            // (Almost) equal real eigenvalues of a tiny block.
            CHECK(rotation_error<tapered>(0.5, tiny * s, tiny * t, 0.5) < 8);
            CHECK(rotation_error<tapered>(0.5, tiny * s, tiny * tiny * t, 0.5) < 8);
        }
    }
}

TEST_CASE("schur: Q stays orthogonal in a type with tapered precision", "[operation][schur]") {
    for (const std::size_t n : {std::size_t(8), std::size_t(16)})
        for (unsigned seed = 1; seed <= 8; ++seed) {
            INFO("n = " << n << ", seed " << seed);
            const auto A = converted<tapered>(random_orthogonal(n, seed));
            const auto r = schur(A);
            const errors e = measure(A, r.Q, r.T);
            CHECK(e.backward < 4.0 * double(n));
            CHECK(e.orthogonal < 8.0 * double(n));
        }
}

TEST_CASE("schur: converges in a type whose range is not much wider than 1/eps", "[operation][schur]") {
    // Most eigenvalues of a Hilbert matrix, and of these graded matrices, are
    // below the smallest normal number of half.
    for (const std::size_t n : {std::size_t(8), std::size_t(12), std::size_t(16)}) {
        mat::dense2D<half> H(n, n);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) H(i, j) = half(1.0 / double(i + j + 1));
        INFO("hilbert, n = " << n);
        schur_result<half> r;
        REQUIRE_NOTHROW(r = schur(H));
        const errors e = measure(H, r.Q, r.T);
        CHECK(e.backward < 8.0 * double(n));
        CHECK(e.orthogonal < 16.0 * double(n));

        for (unsigned seed = 1; seed <= 8; ++seed) {
            INFO("graded, n = " << n << ", seed " << seed);
            auto U = random_orthogonal(n, seed);
            for (std::size_t j = 0; j < n; ++j)
                for (std::size_t i = 0; i < n; ++i) U(i, j) *= std::pow(10.0, -6.0 * double(j) / double(n - 1));
            const auto A = converted<half>(U);
            REQUIRE_NOTHROW(r = schur(A));
            const errors g = measure(A, r.Q, r.T);
            CHECK(g.backward < 8.0 * double(n));
            CHECK(g.orthogonal < 16.0 * double(n));
        }
    }
}

namespace {

/// francis_qr() on a Hessenberg matrix with few sweeps allowed. With none, the
/// first deflation test is also the last one before it gives up.
template <detail::francis_output Output>
void with_few_sweeps(mat::dense2D<double> H, double tol, vec::dense_vector<double>& wr,
                     vec::dense_vector<double>& wi, int max_its = 0) {
    detail::francis_options<double> opt;
    opt.tol = tol;
    opt.max_its = max_its;
    opt.eps = std::numeric_limits<double>::epsilon();
    detail::francis_qr<Output>(H, static_cast<mat::dense2D<double>*>(nullptr), wr, wi, opt);
}

template <detail::francis_output Output>
void check_last_deflation() {
    vec::dense_vector<double> wr, wi;

    // The bound is eps max |h_ij|, also when the caller's tol is larger:
    // 1e-12 is below 1e-10 but above eps, so this matrix has not converged.
    mat::dense2D<double> H(3, 3);
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j) H(i, j) = 0.0;
    H(0, 0) = H(1, 1) = H(2, 2) = 1e-4;
    H(0, 2) = 1.0;
    H(1, 0) = H(2, 1) = 1e-12;
    CHECK_THROWS_AS(with_few_sweeps<Output>(H, 1e-10, wr, wi), std::runtime_error);
    H(1, 0) = H(2, 1) = 1e-17;      // below eps, and above tol (|h11| + |h22|)
    CHECK_NOTHROW(with_few_sweeps<Output>(H, 1e-16, wr, wi));

    // A trailing 2x2 block that the ordinary test isolates is solved as a
    // pair, even if its own subdiagonal entry is below eps max |h_ij|.
    H(0, 0) = 1.0;
    H(0, 2) = H(1, 0) = 0.0;
    H(1, 1) = H(2, 2) = 1e-20;
    H(1, 2) = -1e-18;
    H(2, 1) = 1e-18;
    REQUIRE_NOTHROW(with_few_sweeps<Output>(H, 1e-16, wr, wi));
    CHECK(std::abs(std::abs(wi(1)) - 1e-18) < 1e-30);
    CHECK(wi(1) == -wi(2));
}

} // namespace

TEST_CASE("francis_qr: the last deflation before giving up", "[operation][schur]") {
    check_last_deflation<detail::francis_output::schur_form>();
    check_last_deflation<detail::francis_output::eigenvalues>();
}

TEST_CASE("francis_qr: gives up, and does not loop, when a sweep makes a NaN", "[operation][eigenvalue]") {
    // The subnormal entry makes the first sweep divide by zero. Beside a NaN
    // the ordinary test rejects even a zero entry, and the last deflation test
    // took the same one again and again, each time restarting the count.
    const double h[4][4] = {{0.5, -1, 0, 1e-17}, {0, 0, 0, 0}, {0, 1e-310, 1e-310, 1}, {0, 0, -1, 1e-17}};
    mat::dense2D<double> H(4, 4);
    for (std::size_t i = 0; i < 4; ++i)
        for (std::size_t j = 0; j < 4; ++j) H(i, j) = h[i][j];
    vec::dense_vector<double> wr, wi;
    CHECK_THROWS_AS(with_few_sweeps<detail::francis_output::eigenvalues>(H, 1e-16, wr, wi, 1),
                    std::runtime_error);
}

TEST_CASE("eigenvalue: converges in a type whose range is not much wider than 1/eps",
          "[operation][eigenvalue]") {
    for (const std::size_t n : {std::size_t(8), std::size_t(12), std::size_t(16)})
        for (unsigned seed = 1; seed <= 8; ++seed) {
            INFO("graded, n = " << n << ", seed " << seed);
            auto U = random_orthogonal(n, seed);
            for (std::size_t j = 0; j < n; ++j)
                for (std::size_t i = 0; i < n; ++i) U(i, j) *= std::pow(10.0, -6.0 * double(j) / double(n - 1));
            CHECK_NOTHROW(eigenvalue(converted<half>(U), std::numeric_limits<half>::epsilon()));
        }
}
