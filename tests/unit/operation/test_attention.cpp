// MTL5 -- kv_append and causal_attention on the host (#1137)
//
// Against a copy of branes-ai/synapse's kernels (kv_append, attend_group and
// softmax at adb0591), which follow ggml's CPU path: decode steps, a prefill
// from position 0 and one after earlier tokens, grouped-query heads, both
// orientations, one-based operands, an O over Q, and the checks.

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

// synapse's softmax (kernels/elementwise.hpp), scalar: float exp, double sum.
void synapse_softmax(std::span<float> x) {
    float mx = x[0];
    for (const float v : x) mx = std::max(mx, v);
    for (float& v : x) v = std::exp(v - mx);
    double sum = 0.0;
    for (const float v : x) sum += v;
    const auto scale = static_cast<float>(1.0 / sum);
    for (float& v : x) v *= scale;
}

float r16(float x) { return ggml::fp16_to_float(ggml::float_to_fp16(x)); }

// synapse's kv_layer, kv_append and attention for one token at position pos:
// q holds n_heads heads, the cache rows of n_kv heads, all of head_dim.
struct synapse_cache {
    std::size_t max_ctx, n_kv, hd;
    std::vector<std::uint16_t> k, v;
    synapse_cache(std::size_t c, std::size_t n, std::size_t d) : max_ctx(c), n_kv(n), hd(d), k(c * n * d), v(c * n * d) {}
    std::size_t row() const { return n_kv * hd; }
    void append(std::span<const float> kr, std::span<const float> vr, std::size_t pos) {
        for (std::size_t i = 0; i < row(); ++i) {
            k[pos * row() + i] = ggml::float_to_fp16(kr[i]);
            v[pos * row() + i] = ggml::float_to_fp16(vr[i]);
        }
    }
    std::vector<float> attend(std::span<const float> q, std::size_t pos, std::size_t n_heads, float scale) const {
        const std::size_t group = n_heads / n_kv, n_pos = pos + 1;
        std::vector<float> out(n_heads * hd, 0.0f), qg(group * hd), scores(group * n_pos), kv(hd);
        for (std::size_t g = 0; g < n_kv; ++g) {
            for (std::size_t i = 0; i < group * hd; ++i) qg[i] = r16(q[g * group * hd + i]);
            for (std::size_t t = 0; t < n_pos; ++t) {
                for (std::size_t d = 0; d < hd; ++d) kv[d] = ggml::fp16_to_float(k[t * row() + g * hd + d]);
                for (std::size_t j = 0; j < group; ++j) {
                    float dot = 0.0f;
                    for (std::size_t d = 0; d < hd; ++d) dot += qg[j * hd + d] * kv[d];
                    scores[j * n_pos + t] = dot * scale;
                }
            }
            for (std::size_t j = 0; j < group; ++j) {
                synapse_softmax(std::span<float>(scores).subspan(j * n_pos, n_pos));
                for (std::size_t t = 0; t < n_pos; ++t) scores[j * n_pos + t] = r16(scores[j * n_pos + t]);
            }
            for (std::size_t t = 0; t < n_pos; ++t) {
                for (std::size_t d = 0; d < hd; ++d) kv[d] = ggml::fp16_to_float(v[t * row() + g * hd + d]);
                for (std::size_t j = 0; j < group; ++j)
                    for (std::size_t d = 0; d < hd; ++d)
                        out[(g * group + j) * hd + d] += scores[j * n_pos + t] * kv[d];
            }
        }
        return out;
    }
};

std::vector<float> random_values(std::size_t n, unsigned seed, float lo = -2.0f, float hi = 2.0f) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(gen);
    return v;
}

template <typename M>
void fill(M& A, const std::vector<float>& v, std::size_t base = 0) {
    using S = typename M::size_type;
    const auto c = static_cast<std::size_t>(A.num_cols());
    for (std::size_t i = 0; i < static_cast<std::size_t>(A.num_rows()); ++i)
        for (std::size_t j = 0; j < c; ++j) A(S(i + base), S(j + base)) = typename M::value_type(v[i * c + j]);
}

// Float re-association aside (a compiler may fuse a product and a sum), the
// host computes synapse's operations in synapse's order.
bool close(float a, float b) { return std::fabs(a - b) <= 1e-6f * (1.0f + std::fabs(b)); }

using cache_t = mat::dense2D<std::uint16_t>;

} // namespace

TEST_CASE("causal_attention equals synapse's kernel, decode and prefill (#1137)", "[attention][1137]") {
    const std::size_t hd = 8, n_kv = 2, n_heads = 6, max_ctx = 24, kc = n_kv * hd, qc = n_heads * hd;
    const float scale = 1.0f / std::sqrt(float(hd));
    const std::size_t n_tok = 11;
    const auto qv = random_values(n_tok * qc, 1), kv = random_values(n_tok * kc, 2), vv = random_values(n_tok * kc, 3);
    // synapse, one token at a time.
    synapse_cache ref(max_ctx, n_kv, hd);
    std::vector<std::vector<float>> want(n_tok);
    for (std::size_t p = 0; p < n_tok; ++p) {
        ref.append(std::span<const float>(kv).subspan(p * kc, kc), std::span<const float>(vv).subspan(p * kc, kc), p);
        want[p] = ref.attend(std::span<const float>(qv).subspan(p * qc, qc), p, n_heads, scale);
    }
    SECTION("decode: one row a step") {
        cache_t Kc(max_ctx, kc), Vc(max_ctx, kc);
        for (std::size_t p = 0; p < n_tok; ++p) {
            mat::dense2D<float> Q(1, qc), K(1, kc), V(1, kc), O(1, qc);
            fill(Q, std::vector<float>(qv.begin() + long(p * qc), qv.begin() + long((p + 1) * qc)));
            fill(K, std::vector<float>(kv.begin() + long(p * kc), kv.begin() + long((p + 1) * kc)));
            fill(V, std::vector<float>(vv.begin() + long(p * kc), vv.begin() + long((p + 1) * kc)));
            kv_append(K, V, Kc, Vc, p);
            causal_attention(Q, Kc, Vc, hd, p, scale, O);
            for (std::size_t j = 0; j < qc; ++j) CHECK(close(O(0, j), want[p][j]));
        }
        for (std::size_t i = 0; i < n_tok * kc; ++i) {
            CHECK(Kc(i / kc, i % kc) == ref.k[i]);
            CHECK(Vc(i / kc, i % kc) == ref.v[i]);
        }
    }
    SECTION("prefill: rows 0 .. 10 at once, and rows 4 .. 10 after a prefill of 0 .. 3") {
        for (const std::size_t first : {std::size_t{0}, std::size_t{4}}) {
            cache_t Kc(max_ctx, kc), Vc(max_ctx, kc);
            if (first > 0) {
                mat::dense2D<float> K(first, kc), V(first, kc);
                fill(K, std::vector<float>(kv.begin(), kv.begin() + long(first * kc)));
                fill(V, std::vector<float>(vv.begin(), vv.begin() + long(first * kc)));
                kv_append(K, V, Kc, Vc, 0);
            }
            const std::size_t m = n_tok - first;
            mat::dense2D<float> Q(m, qc), K(m, kc), V(m, kc), O(m, qc);
            fill(Q, std::vector<float>(qv.begin() + long(first * qc), qv.end()));
            fill(K, std::vector<float>(kv.begin() + long(first * kc), kv.end()));
            fill(V, std::vector<float>(vv.begin() + long(first * kc), vv.end()));
            kv_append(K, V, Kc, Vc, first);
            causal_attention(Q, Kc, Vc, hd, first, scale, O);
            for (std::size_t i = 0; i < m; ++i)
                for (std::size_t j = 0; j < qc; ++j) CHECK(close(O(i, j), want[first + i][j]));
        }
    }
}

TEST_CASE("causal_attention reads no cache row past a row's position (#1137)", "[attention][1137]") {
    const std::size_t hd = 4, kc = 8, qc = 16, max_ctx = 10;
    cache_t Kc(max_ctx, kc), Vc(max_ctx, kc);
    mat::dense2D<float> K(6, kc), V(6, kc), Q(3, qc), O(3, qc), O2(3, qc);
    fill(K, random_values(6 * kc, 4));
    fill(V, random_values(6 * kc, 5));
    fill(Q, random_values(3 * qc, 6));
    kv_append(K, V, Kc, Vc, 0);
    causal_attention(Q, Kc, Vc, hd, 2, 0.5, O);   // rows at positions 2, 3, 4
    // Rows 5 .. 9 changed: no output changes.
    for (std::size_t t = 5; t < max_ctx; ++t)
        for (std::size_t j = 0; j < kc; ++j) {
            Kc(t, j) = ggml::float_to_fp16(100.0f);
            Vc(t, j) = ggml::float_to_fp16(-100.0f);
        }
    causal_attention(Q, Kc, Vc, hd, 2, 0.5, O2);
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < qc; ++j) CHECK(O2(i, j) == O(i, j));
    // Row 4 changed: the last row's output changes, the first two do not.
    for (std::size_t j = 0; j < kc; ++j) Vc(4, j) = ggml::float_to_fp16(50.0f);
    causal_attention(Q, Kc, Vc, hd, 2, 0.5, O2);
    bool last_changed = false;
    for (std::size_t j = 0; j < qc; ++j) {
        CHECK(O2(0, j) == O(0, j));
        CHECK(O2(1, j) == O(1, j));
        last_changed = last_changed || O2(2, j) != O(2, j);
    }
    CHECK(last_changed);
}

TEST_CASE("kv_append rounds to binary16, to nearest and ties to even (#1137)", "[attention][1137]") {
    CHECK(ggml::float_to_fp16(1.0f) == 0x3c00u);
    CHECK(ggml::float_to_fp16(-2.0f) == 0xc000u);
    CHECK(ggml::float_to_fp16(65504.0f) == 0x7bffu);
    CHECK(ggml::float_to_fp16(65520.0f) == 0x7c00u);                       // rounds up past the largest
    CHECK(ggml::float_to_fp16(1.0f + std::ldexp(1.0f, -11)) == 0x3c00u);   // a tie, to the even 1
    CHECK(ggml::float_to_fp16(1.0f + 3 * std::ldexp(1.0f, -11)) == 0x3c02u);
    CHECK(ggml::float_to_fp16(std::ldexp(1.0f, -24)) == 0x0001u);          // the smallest subnormal
    CHECK(ggml::float_to_fp16(std::ldexp(1.0f, -25)) == 0x0000u);          // a tie, to the even 0
    CHECK(ggml::float_to_fp16(-0.0f) == 0x8000u);
    CHECK(ggml::float_to_fp16(std::numeric_limits<float>::infinity()) == 0x7c00u);
    const std::uint16_t nan = ggml::float_to_fp16(std::numeric_limits<float>::quiet_NaN());
    CHECK((nan & 0x7c00u) == 0x7c00u);
    CHECK((nan & 0x3ffu) != 0u);
    // Through kv_append, into a one-based column-major cache from a column-major K.
    mat::dense2D<float, mat::parameters<tag::col_major>> K(2, 3), V(2, 3);
    mat::dense2D<std::uint16_t, mat::parameters<tag::col_major, mtl::detail::f_index>> Kc(4, 3), Vc(4, 3);
    const auto k = random_values(6, 7), v = random_values(6, 8);
    fill(K, k);
    fill(V, v);
    kv_append(K, V, Kc, Vc, 1);
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 3; ++j) {
            CHECK(Kc(i + 2, j + 1) == ggml::float_to_fp16(k[i * 3 + j]));
            CHECK(Vc(i + 2, j + 1) == ggml::float_to_fp16(v[i * 3 + j]));
        }
    CHECK(Kc(1, 1) == 0u);   // row 0 untouched
    CHECK(Kc(4, 3) == 0u);   // row 3 untouched
}

TEST_CASE("causal_attention on empty and 1 x 1 operands, and a scale past float's range (#1137)",
          "[attention][1137]") {
    SECTION("empty: nothing appended, nothing written") {
        cache_t Kc(3, 4), Vc(3, 4);
        mat::dense2D<float> K0(0, 4), Q0(0, 8), O0(0, 8);
        kv_append(K0, K0, Kc, Vc, 3);   // no rows, at the caches' end
        causal_attention(Q0, Kc, Vc, 4, 3, 0.5, O0);
        for (std::size_t t = 0; t < 3; ++t)
            for (std::size_t j = 0; j < 4; ++j) CHECK(Kc(t, j) == 0u);
    }
    SECTION("1 x 1: one head of 1 over one position is that position's value") {
        cache_t Kc(1, 1), Vc(1, 1);
        mat::dense2D<float> K(1, 1), V(1, 1), Q(1, 1), O(1, 1);
        K(0, 0) = 0.75f;
        V(0, 0) = -1.3f;
        Q(0, 0) = 2.0f;
        kv_append(K, V, Kc, Vc, 0);
        causal_attention(Q, Kc, Vc, 1, 0, 1.0, O);
        CHECK(O(0, 0) == ggml::fp16_to_float(Vc(0, 0)));
        CHECK(O(0, 0) == r16(-1.3f));
    }
    SECTION("a double scale past float's range stays finite in double") {
        // Scores 0 and 1e40: the second position takes all the weight. A
        // scale narrowed to float would be infinite, and 0 * inf a NaN.
        cache_t Kc(2, 1), Vc(2, 1);
        mat::dense2D<float> K(2, 1), V(2, 1);
        K(0, 0) = 0.0f;
        K(1, 0) = 1.0f;
        V(0, 0) = 0.0f;
        V(1, 0) = 1.0f;
        kv_append(K, V, Kc, Vc, 0);
        mat::dense2D<double> Q(1, 1), O(1, 1);
        Q(0, 0) = 1.0;
        causal_attention(Q, Kc, Vc, 1, 1, 1e40, O);
        CHECK(O(0, 0) == 1.0);
    }
}

TEST_CASE("causal_attention over col-major and one-based operands equals the row-major result (#1137)",
          "[attention][1137]") {
    const std::size_t hd = 4, kc = 8, qc = 16, max_ctx = 6;
    cache_t Kc(max_ctx, kc), Vc(max_ctx, kc);
    mat::dense2D<float> K(5, kc), V(5, kc), Q(3, qc), O(3, qc);
    fill(K, random_values(5 * kc, 9));
    fill(V, random_values(5 * kc, 10));
    const auto qv = random_values(3 * qc, 11);
    fill(Q, qv);
    kv_append(K, V, Kc, Vc, 0);
    causal_attention(Q, Kc, Vc, hd, 2, 0.5, O);
    mat::dense2D<float, mat::parameters<tag::col_major>> Qc(3, qc), Oc(3, qc);
    mat::dense2D<float, mat::parameters<tag::row_major, mtl::detail::f_index>> Q1(3, qc), O1(3, qc);
    mat::dense2D<std::uint16_t, mat::parameters<tag::col_major, mtl::detail::f_index>> Kc1(max_ctx, kc), Vc1(max_ctx, kc);
    for (std::size_t t = 0; t < max_ctx; ++t)
        for (std::size_t j = 0; j < kc; ++j) {
            Kc1(t + 1, j + 1) = Kc(t, j);
            Vc1(t + 1, j + 1) = Vc(t, j);
        }
    fill(Qc, qv);
    fill(Q1, qv, 1);
    causal_attention(Qc, Kc, Vc, hd, 2, 0.5, Oc);
    causal_attention(Q1, Kc1, Vc1, hd, 2, 0.5, O1);
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < qc; ++j) {
            CHECK(close(Oc(i, j), O(i, j)));
            CHECK(close(O1(i + 1, j + 1), O(i, j)));
        }
}

TEST_CASE("causal_attention with O over Q, in double, and its checks (#1137)", "[attention][1137]") {
    const std::size_t hd = 4, kc = 4, qc = 8, max_ctx = 5;
    cache_t Kc(max_ctx, kc), Vc(max_ctx, kc);
    mat::dense2D<float> K(3, kc), V(3, kc), Q(2, qc), O(2, qc);
    fill(K, random_values(3 * kc, 12));
    fill(V, random_values(3 * kc, 13));
    const auto qv = random_values(2 * qc, 14);
    fill(Q, qv);
    kv_append(K, V, Kc, Vc, 0);
    causal_attention(Q, Kc, Vc, hd, 1, 0.5, O);
    SECTION("O over Q") {
        causal_attention(Q, Kc, Vc, hd, 1, 0.5, Q);
        for (std::size_t i = 0; i < 2; ++i)
            for (std::size_t j = 0; j < qc; ++j) CHECK(Q(i, j) == O(i, j));
    }
    SECTION("O under an expression of Q: computed through a temporary") {
        // 1 * trans(T) reads T lazily; with O = T, a row written first would
        // change the rows read after it.
        mat::dense2D<float> T(qc, 2);
        for (std::size_t i = 0; i < 2; ++i)
            for (std::size_t j = 0; j < qc; ++j) T(j, i) = Q(i, j);
        mat::dense2D<float> Want(2, qc);
        causal_attention(1.0f * trans(T), Kc, Vc, hd, 1, 0.5, Want);
        // O must be 2 x qc: the expression is over a qc x 2 matrix, so the
        // output overlays a 2 x qc matrix over T's buffer.
        mat::dense2D<float> Over(2, qc, T.data());
        causal_attention(1.0f * trans(T), Kc, Vc, hd, 1, 0.5, Over);
        for (std::size_t i = 0; i < 2; ++i)
            for (std::size_t j = 0; j < qc; ++j) CHECK(Over(i, j) == Want(i, j));
    }
    SECTION("in double, within the binary16 roundings of float's") {
        mat::dense2D<double> Qd(2, qc), Od(2, qc);
        fill(Qd, qv);
        causal_attention(Qd, Kc, Vc, hd, 1, 0.5, Od);
        for (std::size_t i = 0; i < 2; ++i)
            for (std::size_t j = 0; j < qc; ++j) CHECK(std::fabs(Od(i, j) - double(O(i, j))) <= 4e-3);
    }
    SECTION("the checks, before anything is written") {
        mat::dense2D<float> O0(2, qc);
        fill(O0, std::vector<float>(2 * qc, 7.0f));
        const auto unchanged = [&] {
            for (std::size_t i = 0; i < 2; ++i)
                for (std::size_t j = 0; j < qc; ++j)
                    if (O0(i, j) != 7.0f) return false;
            return true;
        };
        cache_t Small(max_ctx, 6), Other(max_ctx + 1, kc);
        mat::dense2D<float> Wrong(2, qc + 1);
        CHECK_THROWS_AS(causal_attention(Q, Kc, Vc, 0, 1, 0.5, O0), std::invalid_argument);       // head_dim 0
        CHECK_THROWS_AS(causal_attention(Q, Kc, Vc, 3, 1, 0.5, O0), std::invalid_argument);       // 3 divides no 8
        CHECK_THROWS_AS(causal_attention(Q, Small, Small, 2, 1, 0.5, O0), std::invalid_argument); // 4 heads over 3
        CHECK_THROWS_AS(causal_attention(Q, Kc, Other, hd, 1, 0.5, O0), std::invalid_argument);  // caches differ
        CHECK_THROWS_AS(causal_attention(Q, Kc, Vc, hd, 4, 0.5, O0), std::invalid_argument);     // positions 4, 5 of 5
        CHECK_THROWS_AS(causal_attention(Q, Kc, Vc, hd, std::numeric_limits<std::size_t>::max(), 0.5, O0),
                        std::invalid_argument);
        CHECK_THROWS_AS(causal_attention(Q, Kc, Vc, hd, 1, 0.5, Wrong), std::invalid_argument);   // O's shape
        CHECK(unchanged());
        cache_t K0(max_ctx, kc), V0(max_ctx, kc);
        mat::dense2D<float> Kw(3, kc + 1);
        CHECK_THROWS_AS(kv_append(K, Kw, K0, V0, 0), std::invalid_argument);                      // K and V differ
        CHECK_THROWS_AS(kv_append(Kw, Kw, K0, V0, 0), std::invalid_argument);                     // into 4 columns
        CHECK_THROWS_AS(kv_append(K, V, K0, V0, 3), std::invalid_argument);                       // rows 3 .. 5 of 5
        CHECK_THROWS_AS(kv_append(K, V, K0, K0, 0), std::invalid_argument);                       // one cache
        CHECK_THROWS_AS(kv_append(K, V, K0, Other, 0), std::invalid_argument);                    // caches differ
        // Two caches over one buffer, the second a row on: rows would collide.
        std::vector<std::uint16_t> shared((max_ctx + 1) * kc, 0u);
        cache_t A(max_ctx, kc, shared.data()), B(max_ctx, kc, shared.data() + kc);
        CHECK_THROWS_AS(kv_append(K, V, A, B, 0), std::invalid_argument);                         // caches overlap
        CHECK(std::all_of(shared.begin(), shared.end(), [](std::uint16_t h) { return h == 0u; }));
        for (std::size_t t = 0; t < max_ctx; ++t)
            for (std::size_t j = 0; j < kc; ++j) CHECK(K0(t, j) == 0u);
    }
}
