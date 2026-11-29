// Tests for mtl::simd::exp and the lane-wise min / max (#654).
// They pass on both backends (Highway when MTL5_HAS_HIGHWAY, scalar fallback
// otherwise). The accuracy bounds asserted here are the ones documented in
// include/mtl/simd/math.hpp.
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_template_test_macros.hpp>

#include <mtl/simd/batch.hpp>
#include <mtl/simd/math.hpp>

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

using mtl::simd::batch;

template <typename T>
T exp_one(T x) {
    T out;
    mtl::simd::exp(&x, &out, 1);
    return out;
}

/// The reference in a wider type: double for float lanes, long double for
/// double lanes. Where long double is double (MSVC, Apple ARM64) the reference
/// is std::exp itself, whose own error then adds to the measured one.
inline double reference(float x) { return std::exp(static_cast<double>(x)); }
inline long double reference(double x) { return std::exp(static_cast<long double>(x)); }
constexpr bool wide_double_reference = LDBL_MANT_DIG > DBL_MANT_DIG;

/// The spacing of T at the magnitude of v: an ULP of the result, and the
/// subnormal spacing below the normal range.
template <typename T, typename W>
W ulp_at(W v) {
    v = std::fabs(v);
    if (v < static_cast<W>(std::numeric_limits<T>::min())) return static_cast<W>(std::numeric_limits<T>::denorm_min());
    return std::ldexp(W(1), std::ilogb(v) - std::numeric_limits<T>::digits + 1);
}

/// Error of y against the reference, in ULPs of T.
template <typename T, typename W>
double ulp_error(T y, W ref) {
    return static_cast<double>(std::fabs(static_cast<W>(y) - ref) / ulp_at<T>(ref));
}

template <typename T>
struct sweep_result {
    double max_ulp = 0;
    T worst{};
    std::size_t count = 0;
    std::size_t nonfinite = 0;   // results that are NaN or infinite for a finite reference
};

/// Evaluate exp over xs with the range form and measure against the reference.
template <typename T>
sweep_result<T> measure(const std::vector<T>& xs) {
    std::vector<T> ys(xs.size());
    mtl::simd::exp(xs.data(), ys.data(), xs.size());
    sweep_result<T> r;
    for (std::size_t i = 0; i < xs.size(); ++i) {
        const auto ref = reference(xs[i]);
        // Only finite, nonzero references: the out-of-range lanes are checked
        // as special values.
        if (!(ref > 0) || ref > static_cast<decltype(ref)>(std::numeric_limits<T>::max())) continue;
        ++r.count;
        // A NaN error would fail every comparison and never raise max_ulp, so
        // a non-finite result is counted on its own (local review).
        if (!std::isfinite(ys[i])) { ++r.nonfinite; r.worst = xs[i]; continue; }
        const double e = ulp_error(ys[i], ref);
        if (!(e <= r.max_ulp)) { r.max_ulp = e; r.worst = xs[i]; }
    }
    return r;
}

std::uint32_t bits(float x) { std::uint32_t b; std::memcpy(&b, &x, 4); return b; }
float from_bits(std::uint32_t b) { float x; std::memcpy(&x, &b, 4); return x; }

} // namespace

TEST_CASE("simd::exp float: below 1.5 ULP over the finite range", "[simd][exp]") {
    // Every 409th float bit pattern between lo and hi, both signs (about 5.5
    // million values), and every float within
    // 20000 patterns of each boundary: 0, hi, lo, and where the result becomes
    // subnormal (x near -87.34).
    const float hi = 0x1.62e42ep+6f, lo = -0x1.9fe368p+6f;
    std::vector<float> xs;
    for (std::uint32_t b = 0; b <= bits(hi); b += 409) xs.push_back(from_bits(b));
    for (std::uint32_t b = bits(-0.0f); b <= bits(lo); b += 409) xs.push_back(from_bits(b));
    for (float c : {0.0f, -0.0f, hi, lo, -87.336544f}) {
        float u = c, d = c;
        for (int i = 0; i < 20000; ++i) {
            u = std::nextafter(u, std::numeric_limits<float>::infinity());
            d = std::nextafter(d, -std::numeric_limits<float>::infinity());
            xs.push_back(u);
            xs.push_back(d);
        }
    }
    const auto r = measure(xs);
    INFO("worst x = " << r.worst << " over " << r.count << " values");
    CHECK(r.count > 500000);
    CHECK(r.nonfinite == 0);
    // Measured: 1.003 ULP (x = 26.7169) over every 61st pattern.
    CHECK(r.max_ulp < 1.5);
}

TEST_CASE("simd::exp double: below 2 ULP over the finite range", "[simd][exp]") {
    const double hi = 0x1.62e42fefa39efp+9, lo = -0x1.74910d52d3051p+9;
    std::mt19937_64 g(654);
    std::uniform_real_distribution<double> u(lo, hi), small(-1.0, 1.0);
    std::vector<double> xs;
    for (int i = 0; i < 400000; ++i) xs.push_back(u(g));
    for (int i = 0; i < 100000; ++i) xs.push_back(small(g));
    for (double c : {0.0, hi, lo, -708.3964185322641}) {
        double up = c, dn = c;
        for (int i = 0; i < 20000; ++i) {
            up = std::nextafter(up, std::numeric_limits<double>::infinity());
            dn = std::nextafter(dn, -std::numeric_limits<double>::infinity());
            xs.push_back(up);
            xs.push_back(dn);
        }
    }
    const auto r = measure(xs);
    INFO("worst x = " << r.worst << " over " << r.count << " values"
         << (wide_double_reference ? "" : " (reference is std::exp in double)"));
    CHECK(r.count > 500000);
    CHECK(r.nonfinite == 0);
    // Measured: 1.66 ULP (x = -291.45). Against a double std::exp the
    // reference's own error adds up to 1 ULP.
    CHECK(r.max_ulp < (wide_double_reference ? 2.0 : 3.0));
}

TEMPLATE_TEST_CASE("simd::exp special values", "[simd][exp]", float, double) {
    using T = TestType;
    using L = std::numeric_limits<T>;
    const T hi = mtl::simd::detail::exp_constants<T>::hi;
    const T lo = mtl::simd::detail::exp_constants<T>::lo;
    CHECK(exp_one(T(0)) == T(1));
    CHECK(exp_one(T(-0.0)) == T(1));
    CHECK(exp_one(L::infinity()) == L::infinity());
    CHECK(exp_one(-L::infinity()) == T(0));
    CHECK(std::isnan(exp_one(L::quiet_NaN())));
    // The boundaries: hi is finite, the next value overflows; lo is a nonzero
    // subnormal, the next value below underflows to +0.
    CHECK(std::isfinite(exp_one(hi)));
    CHECK(exp_one(std::nextafter(hi, L::infinity())) == L::infinity());
    CHECK(exp_one(lo) > T(0));
    CHECK(exp_one(lo) < L::min());
    CHECK(exp_one(std::nextafter(lo, -L::infinity())) == T(0));
    CHECK_FALSE(std::signbit(exp_one(std::nextafter(lo, -L::infinity()))));
    CHECK(exp_one(L::max()) == L::infinity());
    CHECK(exp_one(L::lowest()) == T(0));
    // exp(1) and exp(-1) within the bound.
    CHECK(ulp_error(exp_one(T(1)), reference(T(1))) < 2.0);
    CHECK(ulp_error(exp_one(T(-1)), reference(T(-1))) < 2.0);
}

TEMPLATE_TEST_CASE("simd::exp lanes are independent and the range form agrees", "[simd][exp]", float, double) {
    // The same value in every lane position, among other values, gives the
    // same result; and the range form's tail (a padded batch) agrees with its
    // vector body for every length.
    using T = TestType;
    constexpr std::size_t W = batch<T>::size;
    const T probes[] = {T(-20.25), T(0.125), T(3.5), T(-87.0), T(41.0)};
    for (T v : probes) {
        const T expect = exp_one(v);
        for (std::size_t pos = 0; pos < W; ++pos) {
            std::vector<T> xs(W), ys(W);
            for (std::size_t j = 0; j < W; ++j) xs[j] = T(0.5) * T(j) - T(1);
            xs[pos] = v;
            mtl::simd::exp(batch<T>::load_unaligned(xs.data())).store_unaligned(ys.data());
            CHECK(ys[pos] == expect);
        }
    }
    std::mt19937_64 g(6540);
    std::uniform_real_distribution<T> u(T(-50), T(50));
    for (std::size_t n = 0; n <= 3 * W + 1; ++n) {
        std::vector<T> xs(n), ys(n);
        for (auto& x : xs) x = u(g);
        mtl::simd::exp(xs.data(), ys.data(), n);
        for (std::size_t i = 0; i < n; ++i) CHECK(ys[i] == exp_one(xs[i]));
        // In place.
        std::vector<T> zs = xs;
        mtl::simd::exp(zs.data(), zs.data(), n);
        CHECK(zs == ys);
    }
}

TEMPLATE_TEST_CASE("batch min and max follow std::min and std::max", "[simd]", float, double,
                   std::int32_t, std::uint32_t) {
    using T = TestType;
    using B = batch<T>;
    constexpr std::size_t W = B::size;
    std::vector<T> a(W), b(W), lo(W), hi(W);
    for (std::size_t i = 0; i < W; ++i) {
        a[i] = static_cast<T>(3 * i + 1);
        b[i] = static_cast<T>(i % 2 == 0 ? 3 * i + 2 : 3 * i);
    }
    min(B::load_unaligned(a.data()), B::load_unaligned(b.data())).store_unaligned(lo.data());
    max(B::load_unaligned(a.data()), B::load_unaligned(b.data())).store_unaligned(hi.data());
    for (std::size_t i = 0; i < W; ++i) {
        CHECK(lo[i] == (std::min)(a[i], b[i]));
        CHECK(hi[i] == (std::max)(a[i], b[i]));
    }
    if constexpr (std::is_floating_point_v<T>) {
        // A NaN in b gives a; a NaN in a gives the NaN, on every backend.
        const T nan = std::numeric_limits<T>::quiet_NaN();
        auto lane0 = [&](B v) { std::vector<T> t(W); v.store_unaligned(t.data()); return t[0]; };
        CHECK(lane0(min(B(T(2)), B(nan))) == T(2));
        CHECK(lane0(max(B(T(2)), B(nan))) == T(2));
        CHECK(std::isnan(lane0(min(B(nan), B(T(2))))));
        CHECK(std::isnan(lane0(max(B(nan), B(T(2))))));
    }
}
