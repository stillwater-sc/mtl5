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
#include <type_traits>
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

// Bit patterns (x, exp(x)) that every build must reproduce: the scalar and
// Highway backends run one algorithm (#654), so they agree bit for bit
// (issue 1105). Checked when written on x86-64 (scalar, Highway baseline and
// -march=native, GCC and Clang) and on AArch64 under qemu (scalar, Highway
// NEON, SVE_256 and scalable SVE2): all identical.
namespace {
constexpr std::uint64_t exp_bits_f64[][2] = {
    {0xc087400000000000ULL, 0x0000000000000002ULL}, {0xc08543e367dc03ffULL, 0x02933de2f16e0272ULL},
    {0xc08347c6cfb807fdULL, 0x084dcde2c83c3c12ULL}, {0xc0814baa37940bfcULL, 0x0e07151acf5afb17ULL},
    {0xc07e9f1b3ee01ff4ULL, 0x13c1e06a0e7f32faULL}, {0xc07aa6e20e9827f2ULL, 0x197bb093586a7338ULL},
    {0xc076aea8de502fefULL, 0x1f3571e086f7fd96ULL}, {0xc072b66fae0837ecULL, 0x24f09bbc59d477ebULL},
    {0xc06d7c6cfb807fd2ULL, 0x2aa9b9ab4a022cc3ULL}, {0xc0658bfa9af08fceULL, 0x3063ec645645c439ULL},
    {0xc05b371074c13f93ULL, 0x361edc2f0974114eULL}, {0xc046ac576742bf05ULL, 0x3bd7e6711d9cc61eULL},
    {0x40322ae435fa0218ULL, 0x4192828a0cabe554ULL}, {0x40546b9dce9e6097ULL, 0x474cabb2661ba096ULL},
    {0x4062264147df2050ULL, 0x4d06345ccfe964abULL}, {0x406a16b3a86f1054ULL, 0x52c1325bcc99b30aULL},
    {0x40710393047f802eULL, 0x587aa2f96e055180ULL}, {0x4074fbcc34c77830ULL, 0x5e34a11456ecc429ULL},
    {0x4078f405650f7032ULL, 0x63eff40ea6f0e4ffULL}, {0x407cec3e95576834ULL, 0x69a8bf31ec1c209fULL},
    {0x4080723be2cfb01bULL, 0x6f632a685f045603ULL}, {0x40826e587af3ac1eULL, 0x751dafb6e5fedfcfULL},
    {0x40846a751317a81fULL, 0x7ad6fdbce8291084ULL}, {0x40866691ab3ba420ULL, 0x7ff0000000000000ULL},
    {0xbff0000000000000ULL, 0x3fd78b56362cef37ULL}, {0xbfe0000000000000ULL, 0x3fe368b2fc6f960aULL},
    {0x01a56e1fc2f8f359ULL, 0x3ff0000000000000ULL}, {0x3fe62e42fefa39efULL, 0x4000000000000000ULL},
    {0x3ff0000000000000ULL, 0x4005bf0a8b14576aULL}, {0x4004000000000000ULL, 0x40285d6fd931e0bbULL},
    {0x4024000000000000ULL, 0x40d5829dcf950560ULL}, {0x4059000000000000ULL, 0x48f3494a9b171bf5ULL},
    {0xc059000000000000ULL, 0x36ea8c1f14e2af5cULL}, {0x40862d999999999aULL, 0x7fed75ae7a50ee14ULL},
};
constexpr std::uint32_t exp_bits_f32[][2] = {
    {0xc2cc0000U, 0x00000004U}, {0xc2bacc54U, 0x00004c4dU},
    {0xc2a998a9U, 0x024a8be2U}, {0xc29864fdU, 0x08866bcdU},
    {0xc2873152U, 0x0eb26ad5U}, {0xc26bfb4cU, 0x14ecd0baU},
    {0xc24993f5U, 0x1b1d29ccU}, {0xc2272c9eU, 0x21509a93U},
    {0xc204c546U, 0x278a70edU}, {0xc1c4bbdeU, 0x2db7c0f8U},
    {0xc17fda60U, 0x33f3e5c8U}, {0xc0ec7a06U, 0x3a21dd13U},
    {0x3f9b02ccU, 0x4056d7b8U}, {0x411cfdb6U, 0x468e94c2U},
    {0x41934d8aU, 0x4cbd3fc9U}, {0x41d81c38U, 0x52fb310eU},
    {0x420e7573U, 0x5926b442U}, {0x4230dccaU, 0x5f5d4478U},
    {0x42534422U, 0x6592d86eU}, {0x4275ab79U, 0x6bc2e8acU},
    {0x428c0968U, 0x72015a16U}, {0x429d3d14U, 0x782bb0b5U},
    {0x42ae70bfU, 0x7e63e27dU}, {0x42bfa46bU, 0x7f800000U},
    {0xbf800000U, 0x3ebc5ab2U}, {0xbf000000U, 0x3f1b4598U},
    {0x0da24260U, 0x3f800000U}, {0x3f317218U, 0x40000000U},
    {0x3f800000U, 0x402df854U}, {0x40200000U, 0x4142eb7fU},
    {0x41200000U, 0x46ac14eeU}, {0x42480000U, 0x638c881fU},
    {0xc2480000U, 0x1b692bebU}, {0x42b16666U, 0x7f7a37fcU},
};

template <typename T, typename U, std::size_t N>
void check_exp_bits(const U (&table)[N][2]) {
    std::vector<T> x(N), y(N);
    for (std::size_t i = 0; i < N; ++i) std::memcpy(&x[i], &table[i][0], sizeof(T));
    mtl::simd::exp(x.data(), y.data(), N);   // the vector body and its tail
    for (std::size_t i = 0; i < N; ++i) {
        U got;
        std::memcpy(&got, &y[i], sizeof(T));
        INFO("x = " << x[i]);
        CHECK(got == table[i][1]);
        CHECK(exp_one(x[i]) == y[i]);         // one value at a time: the same bits
    }
}
} // namespace

TEST_CASE("simd::exp gives the same bits on every backend (issue 1105)", "[simd][exp]") {
    check_exp_bits<double>(exp_bits_f64);
    check_exp_bits<float>(exp_bits_f32);
}

TEMPLATE_TEST_CASE("simd::exp special values in every lane (issue 1105)", "[simd][exp]", float, double) {
    // Each special value at every position of a range that spans two full
    // batches and a tail, among ordinary values: the special value's lane
    // gives its result, and its neighbours are untouched. A NaN comes back as
    // the input NaN, sign and payload (math.hpp).
    using T = TestType;
    using L = std::numeric_limits<T>;
    using U = std::conditional_t<sizeof(T) == 8, std::uint64_t, std::uint32_t>;
    constexpr std::size_t W = batch<T>::size;
    const std::size_t n = 2 * W + 1;
    const T e = exp_one(T(1));
    U nan_bits;
    {
        const T q = L::quiet_NaN();
        std::memcpy(&nan_bits, &q, sizeof(T));
        nan_bits |= U(0x5);                        // a payload
        nan_bits |= U(1) << (8 * sizeof(T) - 1);   // and the sign bit
    }
    T nan;
    std::memcpy(&nan, &nan_bits, sizeof(T));
    REQUIRE(std::isnan(nan));
    const T hi = mtl::simd::detail::exp_constants<T>::hi;
    for (std::size_t k = 0; k < n; ++k) {
        for (const T v : {T(0), T(-0.0), L::infinity(), -L::infinity(), nan, std::nextafter(hi, L::infinity()),
                          L::lowest()}) {
            std::vector<T> x(n, T(1)), y(n, T(-7));
            x[k] = v;
            mtl::simd::exp(x.data(), y.data(), n);
            INFO("lane " << k << " of " << n << ", x = " << v);
            for (std::size_t i = 0; i < n; ++i)
                if (i != k) CHECK(y[i] == e);
            if (std::isnan(v)) {
                U got;
                std::memcpy(&got, &y[k], sizeof(T));
                CHECK(got == nan_bits);
            } else if (v == T(0)) {
                CHECK(y[k] == T(1));
            } else if (v == -L::infinity() || v == L::lowest()) {
                CHECK(y[k] == T(0));
                CHECK_FALSE(std::signbit(y[k]));
            } else {
                CHECK(y[k] == L::infinity());
            }
        }
    }
}
