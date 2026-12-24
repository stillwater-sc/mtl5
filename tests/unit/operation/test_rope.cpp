// rope(X, head_dim, pos0, theta_scale[, freq_factors][, mode][, scaling]) on
// the host (#1137): against branes-ai/synapse's single-position kernel (a
// port of ggml's CPU rope, copied below), and against the angle formula in
// double; both pair layouts, frequency factors, YaRN, prefill rows, both
// orientations, one-based X, double, and the argument checks.
//
// The comparisons allow a few float roundings: a lane with FMA may contract
// x0 c - x1 s differently in the two copies.
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include <mtl/mtl.hpp>

using namespace mtl;

namespace {

// synapse's kernels::rope (sdk/include/branes/synapse/kernels/attention.hpp
// at adb0591), for one position: x holds heads of head_dim floats.
void synapse_rope(std::span<const float> x, std::span<float> out, std::size_t head_dim, std::uint32_t pos,
                  float theta_scale, std::span<const float> freq_factors, bool neox, const rope_scaling& sc) {
    const float freq_scale = float(sc.freq_scale), ext_factor = float(sc.ext_factor);
    const float attn_factor = float(sc.attn_factor), corr_low = float(sc.corr_low), corr_high = float(sc.corr_high);
    const std::size_t stride = neox ? 1 : 2;
    const std::size_t offset = neox ? head_dim / 2 : 1;
    float theta = static_cast<float>(pos);
    for (std::size_t i = 0; i < head_dim / 2; ++i) {
        const float ff = freq_factors.empty() ? 1.0f : freq_factors[i];
        const float theta_extrap = theta / ff;
        const float theta_interp = freq_scale * theta_extrap;
        float t = theta_interp;
        float mscale = attn_factor;
        if (ext_factor != 0.0f) {
            const float y = (static_cast<float>(i) - corr_low) / std::max(0.001f, corr_high - corr_low);
            const float ramp_mix = (1 - std::min(1.0f, std::max(0.0f, y))) * ext_factor;
            t = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;
            mscale *= 1.0f + 0.1f * std::log(1.0f / freq_scale);
        }
        const float c = std::cos(t) * mscale;
        const float s = std::sin(t) * mscale;
        const std::size_t a = stride * i;
        for (std::size_t h = 0; h < x.size(); h += head_dim) {
            const float x0 = x[h + a];
            const float x1 = x[h + a + offset];
            out[h + a] = x0 * c - x1 * s;
            out[h + a + offset] = x0 * s + x1 * c;
        }
        theta *= theta_scale;
    }
}

std::vector<float> random_values(std::size_t n, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> d(-2.0f, 2.0f);
    std::vector<float> v(n);
    for (auto& x : v) x = d(gen);
    return v;
}

template <typename M>
void fill(M& X, const std::vector<float>& v, std::size_t base = 0) {
    using S = decltype(X.num_rows());
    const std::size_t n = X.num_cols();
    for (std::size_t i = 0; i < std::size_t(X.num_rows()); ++i)
        for (std::size_t j = 0; j < n; ++j) X(S(i + base), S(j + base)) = static_cast<typename M::value_type>(v[i * n + j]);
}

// Whether rope(X) at pos0 matches synapse_rope row by row, to a few float
// roundings of each pair's magnitude.
template <typename M>
bool matches_synapse(const M& X, const std::vector<float>& x0, std::size_t head_dim, std::size_t pos0, float ts,
                     const std::vector<float>& ff, bool neox, const rope_scaling& sc, std::size_t base = 0) {
    using S = decltype(X.num_rows());
    const std::size_t n = X.num_cols();
    std::vector<float> want(n);
    for (std::size_t i = 0; i < std::size_t(X.num_rows()); ++i) {
        synapse_rope(std::span<const float>(x0.data() + i * n, n), want, head_dim, std::uint32_t(pos0 + i), ts, ff, neox,
                     sc);
        for (std::size_t j = 0; j < n; ++j) {
            const double got = double(X(S(i + base), S(j + base)));
            if (!(std::fabs(got - want[j]) <= 4e-6 * (1 + std::fabs(want[j])))) return false;
        }
    }
    return true;
}

} // namespace

TEST_CASE("rope equals synapse's kernel: both pair layouts, factors, YaRN, prefill rows (#1137)", "[rope][1137]") {
    const std::size_t head_dim = 64, heads = 3, cols = head_dim * heads;
    const float ts = rope_theta_scale(10000.0f, head_dim);
    std::vector<float> ff(head_dim / 2);
    for (std::size_t k = 0; k < ff.size(); ++k) ff[k] = 1.0f + 0.25f * float(k % 5);
    vec::dense_vector<float> fv(ff.size());
    for (std::size_t k = 0; k < ff.size(); ++k) fv(k) = ff[k];
    const auto corr = rope_yarn_corr_dims(head_dim, 4096, 10000.0f, 32.0f, 1.0f);
    const rope_scaling yarn{0.25, 1.0, 1.0, double(corr[0]), double(corr[1])};
    for (const bool neox : {false, true})
        for (const bool factors : {false, true})
            for (const bool scaled : {false, true})
                for (const std::size_t pos0 : {std::size_t{0}, std::size_t{7}, std::size_t{4093}}) {
                    INFO("neox " << neox << ", factors " << factors << ", YaRN " << scaled << ", pos0 " << pos0);
                    const std::size_t rows = 5;
                    const auto x0 = random_values(rows * cols, unsigned(pos0 + 3));
                    mat::dense2D<float> X(rows, cols);
                    fill(X, x0);
                    const rope_mode mode = neox ? rope_mode::neox : rope_mode::normal;
                    const rope_scaling sc = scaled ? yarn : rope_scaling{};
                    if (factors)
                        rope(X, head_dim, pos0, ts, fv, mode, sc);
                    else
                        rope(X, head_dim, pos0, ts, mode, sc);
                    CHECK(matches_synapse(X, x0, head_dim, pos0, ts, factors ? ff : std::vector<float>{}, neox, sc));
                }
}

TEST_CASE("rope turns pair k by (pos0 + i) theta_scale^k, in both layouts (#1137)", "[rope][1137]") {
    // In double, against the formula itself: the pairs and the signs, not
    // only agreement with a copy.
    const std::size_t head_dim = 8, cols = 16;
    const double ts = 0.5;
    for (const bool neox : {false, true}) {
        mat::dense2D<double> X(3, cols);
        const auto x0 = random_values(3 * cols, 11);
        fill(X, x0);
        rope(X, head_dim, 2, ts, neox ? rope_mode::neox : rope_mode::normal);
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t h = 0; h < cols; h += head_dim)
                for (std::size_t k = 0; k < head_dim / 2; ++k) {
                    const std::size_t a = h + (neox ? k : 2 * k), o = a + (neox ? head_dim / 2 : 1);
                    const double t = double(2 + i) * std::pow(ts, double(k));
                    const double u = x0[i * cols + a], v = x0[i * cols + o];
                    CHECK(std::fabs(X(i, a) - (u * std::cos(t) - v * std::sin(t))) <= 1e-12);
                    CHECK(std::fabs(X(i, o) - (u * std::sin(t) + v * std::cos(t))) <= 1e-12);
                }
    }
}

TEST_CASE("rope over a column-major and a one-based X equals the row-major result (#1137)", "[rope][1137]") {
    const std::size_t head_dim = 16, rows = 4, cols = 32;
    const auto x0 = random_values(rows * cols, 5);
    const float ts = rope_theta_scale(500000.0f, head_dim);
    mat::dense2D<float> R(rows, cols);
    mat::dense2D<float, mat::parameters<tag::col_major>> C(rows, cols);
    mat::dense2D<float, mat::parameters<tag::row_major, mtl::detail::f_index>> O(rows, cols);
    fill(R, x0);
    fill(C, x0);
    fill(O, x0, 1);
    rope(R, head_dim, 100, ts, rope_mode::neox);
    rope(C, head_dim, 100, ts, rope_mode::neox);
    rope(O, head_dim, 100, ts, rope_mode::neox);
    // Within a few ulps, not bit for bit: the orientations' loops vectorize
    // and contract differently (SVE2, FMA lanes).
    for (std::size_t i = 0; i < rows; ++i)
        for (std::size_t j = 0; j < cols; ++j) {
            const float tol = 4e-6f * (1.0f + std::fabs(R(i, j)));
            CHECK(std::fabs(C(i, j) - R(i, j)) <= tol);
            CHECK(std::fabs(O(i + 1, j + 1) - R(i, j)) <= tol);
        }
    CHECK(matches_synapse(O, x0, head_dim, 100, ts, {}, true, {}, 1));
}

TEST_CASE("rope: the argument checks, before anything is written (#1137)", "[rope][1137]") {
    mat::dense2D<float> X(2, 12);
    const auto x0 = random_values(24, 2);
    fill(X, x0);
    vec::dense_vector<float> f3(3), f2(2);
    const auto unchanged = [&] {
        for (std::size_t i = 0; i < 2; ++i)
            for (std::size_t j = 0; j < 12; ++j)
                if (X(i, j) != x0[i * 12 + j]) return false;
        return true;
    };
    CHECK_THROWS_AS(rope(X, 0, 0, 0.5), std::invalid_argument);    // head_dim 0
    CHECK(unchanged());
    CHECK_THROWS_AS(rope(X, 3, 0, 0.5), std::invalid_argument);    // odd
    CHECK(unchanged());
    CHECK_THROWS_AS(rope(X, 8, 0, 0.5), std::invalid_argument);    // does not divide 12
    CHECK(unchanged());
    CHECK_THROWS_AS(rope(X, 6, 0, 0.5, f2), std::invalid_argument);   // 2 factors for 3 pairs
    CHECK(unchanged());
    constexpr std::size_t top = std::numeric_limits<std::size_t>::max();
    CHECK_THROWS_AS(rope(X, 6, top, 0.5), std::invalid_argument);  // the second row's position wraps
    CHECK(unchanged());   // not even the first row
    for (std::size_t k = 0; k < 3; ++k) f3(k) = 1.0f;
    rope(X, 6, 0, 0.5, f3);   // a factor vector of the right size
    mat::dense2D<float> E(0, 12), Z(3, 0);
    rope(E, 6, top, 0.5);   // no rows
    rope(Z, 6, top, 0.5);   // no columns: every head_dim divides 0
    rope(X, 6, top - 1, 0.5);   // rows at top - 1 and top
}

TEST_CASE("rope_theta_scale and rope_yarn_corr_dims follow ggml's float arithmetic (#1137)", "[rope][1137]") {
    CHECK(rope_theta_scale(10000.0f, 128) == std::pow(10000.0f, -2.0f / 128.0f));
    CHECK_THROWS_AS(rope_theta_scale(10000.0f, 0), std::invalid_argument);
    // Llama 3's YaRN-free defaults give a range inside [0, n_dims - 1].
    const auto c = rope_yarn_corr_dims(128, 8192, 500000.0f, 32.0f, 1.0f);
    CHECK(c[0] >= 0.0f);
    CHECK(c[1] <= 127.0f);
    CHECK(c[0] <= c[1]);
    CHECK(c[0] == std::floor(c[0]));
    CHECK(c[1] == std::ceil(c[1]));
}

TEST_CASE("rope keeps a long double position past 2^53 (#1137)", "[rope][1137]") {
    // A long double with a 64-bit significand holds 2^53 + 1; through double
    // it would round to 2^53, an angle one radian off.
    if constexpr (std::numeric_limits<long double>::digits > 53 && std::numeric_limits<std::size_t>::digits > 53) {
        const auto pos = static_cast<std::size_t>((std::uint64_t{1} << 53) + 1);
        mat::dense2D<long double> X(1, 2);
        X(0, 0) = 1.0L;
        X(0, 1) = 0.0L;
        rope(X, 2, pos, 1.0);
        const long double t = static_cast<long double>(pos);
        CHECK(X(0, 0) == std::cos(t));
        CHECK(X(0, 1) == std::sin(t));
    } else {
        SUCCEED("long double is double here: nothing past 2^53 to keep");
    }
}

TEST_CASE("rope selects YaRN by the converted ext_factor (#1137)", "[rope][1137]") {
    // 1e-50 is not zero in double but is in float: plain RoPE, mscale 1, as
    // the kernels decide it. Under YaRN, mscale would be 1 + 0.1 ln 4.
    mat::dense2D<float> X(1, 2);
    X(0, 0) = 1.0f;
    X(0, 1) = 0.0f;
    rope(X, 2, 0, 1.0, rope_mode::normal, rope_scaling{0.25, 1e-50, 1.0, 0.0, 0.0});
    CHECK(X(0, 0) == 1.0f);
    CHECK(X(0, 1) == 0.0f);
}
