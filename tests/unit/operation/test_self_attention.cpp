// MTL5 -- self_attention on the host (#1148): bidirectional multi-head
// attention, checked against a long double reference.
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <utility>
#include <stdexcept>
#include <vector>

#include <mtl/mtl.hpp>

using namespace mtl;

namespace {

template <typename M>
void random_fill(M& A, unsigned seed, double lo = -1.0, double hi = 1.0) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> dist(lo, hi);
    constexpr std::size_t b = detail::index_base_of<M>();
    using S = typename M::size_type;
    for (std::size_t i = 0; i < std::size_t(A.num_rows()); ++i)
        for (std::size_t j = 0; j < std::size_t(A.num_cols()); ++j)
            A(static_cast<S>(i + b), static_cast<S>(j + b)) = typename M::value_type(dist(gen));
}

// O(i, head h) = sum_j p_j V_j, p = softmax_j(scale q_i . K_j), in long
// double, from zero-based copies.
struct reference {
    std::vector<std::vector<long double>> o;
    std::vector<std::vector<long double>> mag;   // sum_j p_j |V_j|, per element
};

template <typename MQ, typename MK, typename MV>
reference attend(const MQ& Q, const MK& K, const MV& V, std::size_t hd, double scale) {
    const std::size_t m = Q.num_rows(), n = K.num_rows(), heads = Q.num_cols() / hd, group = heads / (K.num_cols() / hd);
    constexpr std::size_t bq = detail::index_base_of<MQ>(), bk = detail::index_base_of<MK>(), bv = detail::index_base_of<MV>();
    reference r{std::vector<std::vector<long double>>(m, std::vector<long double>(Q.num_cols())),
                std::vector<std::vector<long double>>(m, std::vector<long double>(Q.num_cols()))};
    std::vector<long double> s(n);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t h = 0; h < heads; ++h) {
            const std::size_t qo = h * hd, ko = h / group * hd;
            long double mx = -INFINITY;
            for (std::size_t j = 0; j < n; ++j) {
                long double dot = 0;
                for (std::size_t d = 0; d < hd; ++d)
                    dot += (long double)Q(i + bq, qo + d + bq) * (long double)K(j + bk, ko + d + bk);
                s[j] = dot * scale;
                mx   = std::max(mx, s[j]);
            }
            long double sum = 0;
            for (std::size_t j = 0; j < n; ++j) sum += s[j] = std::exp(s[j] - mx);
            for (std::size_t d = 0; d < hd; ++d) {
                long double acc = 0, a = 0;
                for (std::size_t j = 0; j < n; ++j) {
                    const long double v = (long double)V(j + bv, ko + d + bv);
                    acc += s[j] / sum * v;
                    a += s[j] / sum * std::fabs(v);
                }
                r.o[i][qo + d]   = acc;
                r.mag[i][qo + d] = a;
            }
        }
    return r;
}

// The largest error of O against r, relative to sum_j p_j |V_j| (and 1, so
// that a near-cancelling sum is not held to its own tiny size).
template <typename MO>
double worst(const MO& O, const reference& r) {
    constexpr std::size_t b = detail::index_base_of<MO>();
    double w = 0;
    for (std::size_t i = 0; i < r.o.size(); ++i)
        for (std::size_t j = 0; j < r.o[i].size(); ++j) {
            const long double e = std::fabs((long double)O(i + b, j + b) - r.o[i][j]) / (r.mag[i][j] + 1.0L);
            if (std::isnan(e)) return double(e);   // the worst, and no later error may replace it
            w = std::max(w, double(e));
        }
    return w;
}

} // namespace

TEST_CASE("self_attention matches the long double reference (#1148)", "[self_attention][1148]") {
    const std::size_t n = 9, hd = 8;
    SECTION("one KV head a query head, float, as a vision encoder") {
        mat::dense2D<float> Q(n, 4 * hd), K(n, 4 * hd), V(n, 4 * hd), O(n, 4 * hd);
        random_fill(Q, 1);
        random_fill(K, 2);
        random_fill(V, 3);
        const double scale = 1.0 / std::sqrt(double(hd));
        self_attention(Q, K, V, hd, scale, O);
        CHECK(worst(O, attend(Q, K, V, hd, scale)) < 1e-6);
    }
    SECTION("grouped heads, double, column-major and one-based operands, fewer queries than keys") {
        using one = mat::parameters<tag::row_major, detail::f_index>;
        mat::dense2D<double, mat::parameters<tag::col_major>> Q(5, 6 * hd), O(5, 6 * hd);
        mat::dense2D<double, one> K(n, 2 * hd), V(n, 2 * hd);
        random_fill(Q, 4);
        random_fill(K, 5);
        random_fill(V, 6);
        self_attention(Q, K, V, hd, 0.5, O);
        CHECK(worst(O, attend(Q, K, V, hd, 0.5)) < 1e-14);
    }
    SECTION("large scores do not overflow: the maximum is subtracted first") {
        mat::dense2D<float> Q(n, hd), K(n, hd), V(n, hd), O(n, hd);
        random_fill(Q, 7);
        random_fill(K, 8);
        random_fill(V, 9);
        self_attention(Q, K, V, hd, 400.0, O);   // scores up to ~3200: exp alone overflows float
        CHECK(worst(O, attend(Q, K, V, hd, 400.0)) < 1e-5);
    }
}

TEST_CASE("the test's error measure reports a NaN wherever it is (#1148)", "[self_attention][1148]") {
    mat::dense2D<float> Q(3, 2), K(3, 2), V(3, 2), O(3, 2);
    random_fill(Q, 51);
    random_fill(K, 52);
    random_fill(V, 53);
    self_attention(Q, K, V, 2, 1.0, O);
    const auto r = attend(Q, K, V, 2, 1.0);
    CHECK(worst(O, r) < 1e-6);
    for (const auto [i, j] : {std::pair<std::size_t, std::size_t>{0, 0}, {1, 0}, {2, 1}}) {   // first, middle, last
        mat::dense2D<float> P(O);
        P(i, j) = std::numeric_limits<float>::quiet_NaN();
        CHECK(std::isnan(worst(P, r)));
    }
}

TEST_CASE("self_attention keeps the many small terms of a long weighted sum (#1148)", "[self_attention][1148]") {
    // One key at score 0 and 65536 at -26 ln 2: each of those has 2^-26 of
    // the first one's weight, below half an ulp of a float sum near 1. V is
    // all ones, so O is the sum of the probabilities, 1. Added one at a time
    // in float, the small ones vanish and O is about 1 - 2^-10.
    const std::size_t n = 65537;
    mat::dense2D<float> Q(1, 1), K(n, 1), V(n, 1), O(1, 1);
    Q(0, 0) = 1.0f;
    K(0, 0) = 0.0f;
    for (std::size_t j = 1; j < n; ++j) K(j, 0) = float(-26.0 * std::log(2.0));
    for (std::size_t j = 0; j < n; ++j) V(j, 0) = 1.0f;
    self_attention(Q, K, V, 1, 1.0, O);
    CHECK(std::fabs(O(0, 0) - 1.0f) < 1e-6f);
}

TEST_CASE("self_attention is bidirectional: the first query sees the last key (#1148)", "[self_attention][1148]") {
    const std::size_t n = 6, hd = 4;
    mat::dense2D<float> Q(n, hd), K(n, hd), V(n, hd), O1(n, hd), O2(n, hd);
    random_fill(Q, 11);
    random_fill(K, 12);
    random_fill(V, 13);
    self_attention(Q, K, V, hd, 1.0, O1);
    for (std::size_t d = 0; d < hd; ++d) V(n - 1, d) += 1.0f;   // only the last position's value
    self_attention(Q, K, V, hd, 1.0, O2);
    bool row0_changed = false;
    for (std::size_t d = 0; d < hd; ++d) row0_changed |= O1(0, d) != O2(0, d);
    CHECK(row0_changed);   // causal attention would leave row 0 alone
}

TEST_CASE("self_attention's softmax: equal scores average V, a constant V comes back (#1148)", "[self_attention][1148]") {
    const std::size_t n = 5, hd = 3;
    mat::dense2D<double> Q(2, hd), K(n, hd), V(n, hd), O(2, hd);
    random_fill(Q, 14);
    for (std::size_t j = 0; j < n; ++j)
        for (std::size_t d = 0; d < hd; ++d) K(j, d) = 0.0;   // every score 0
    random_fill(V, 15);
    self_attention(Q, K, V, hd, 1.0, O);
    for (std::size_t d = 0; d < hd; ++d) {
        double mean = 0;
        for (std::size_t j = 0; j < n; ++j) mean += V(j, d) / n;
        CHECK(std::fabs(O(0, d) - mean) < 1e-15);
        CHECK(std::fabs(O(1, d) - mean) < 1e-15);
    }
    random_fill(K, 16);
    for (std::size_t j = 0; j < n; ++j)
        for (std::size_t d = 0; d < hd; ++d) V(j, d) = 0.25;
    self_attention(Q, K, V, hd, 1.0, O);
    for (std::size_t d = 0; d < hd; ++d) CHECK(std::fabs(O(0, d) - 0.25) < 1e-15);
}

namespace {

// A writable adapter that shows no storage: Y(i, j) is A(i, j) of the
// matrix it is over.
struct adapter {
    using value_type = float;
    using size_type  = std::size_t;
    mat::dense2D<float>* A;
    size_type num_rows() const { return A->num_rows(); }
    size_type num_cols() const { return A->num_cols(); }
    size_type size() const { return A->size(); }
    float operator()(size_type i, size_type j) const { return (*A)(i, j); }
    float& operator()(size_type i, size_type j) { return (*A)(i, j); }
};

} // namespace

TEST_CASE("self_attention with O over an operand goes through a temporary (#1148)", "[self_attention][1148]") {
    const std::size_t n = 6, hd = 4;
    mat::dense2D<float> Q(n, 2 * hd), K(n, 2 * hd), V(n, 2 * hd);
    random_fill(Q, 21);
    random_fill(K, 22);
    random_fill(V, 23);
    const auto want = attend(Q, K, V, hd, 1.0);
    SECTION("O is K: row 0 written in place would change a key every later row reads") {
        mat::dense2D<float> Kc(K);
        self_attention(Q, Kc, V, hd, 1.0, Kc);
        CHECK(worst(Kc, want) < 1e-6);
    }
    SECTION("O is V") {
        mat::dense2D<float> Vc(V);
        self_attention(Q, K, Vc, hd, 1.0, Vc);
        CHECK(worst(Vc, want) < 1e-6);
    }
    SECTION("O is Q") {   // correct in place too on the host, which copies each query head first
        mat::dense2D<float> Qc(Q);
        self_attention(Qc, K, V, hd, 1.0, Qc);
        CHECK(worst(Qc, want) < 1e-6);
    }
    SECTION("O shows no storage, and is over V") {
        mat::dense2D<float> Vc(V);
        adapter O{&Vc};
        self_attention(Q, K, Vc, hd, 1.0, O);
        CHECK(worst(O, want) < 1e-6);
    }
    SECTION("K is an expression over O's storage") {
        mat::dense2D<float> H(n, 2 * hd);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < 2 * hd; ++j) H(i, j) = K(i, j) / 2.0f;
        self_attention(Q, H + H, V, hd, 1.0, H);   // H + H reads H when each entry is asked for
        CHECK(worst(H, want) < 1e-6);
    }
}

TEST_CASE("self_attention refuses wrong shapes (#1148)", "[self_attention][1148]") {
    mat::dense2D<float> Q(4, 8), K(5, 8), V(5, 8), O(4, 8);
    random_fill(Q, 31);
    random_fill(K, 32);
    random_fill(V, 33);
    mat::dense2D<float> V2(5, 4), V3(4, 8), O2(4, 4), K0(0, 8), V0(0, 8), K6(5, 6), V6(5, 6);
    CHECK_THROWS_AS(self_attention(Q, K, V2, 4, 1.0, O), std::invalid_argument);   // V not K's shape
    CHECK_THROWS_AS(self_attention(Q, K, V3, 4, 1.0, O), std::invalid_argument);
    CHECK_THROWS_AS(self_attention(Q, K, V, 4, 1.0, O2), std::invalid_argument);   // O not Q's shape
    CHECK_THROWS_AS(self_attention(Q, K, V, 0, 1.0, O), std::invalid_argument);    // head_dim 0
    CHECK_THROWS_AS(self_attention(Q, K, V, 3, 1.0, O), std::invalid_argument);    // does not divide 8
    CHECK_THROWS_AS(self_attention(Q, K6, V6, 2, 1.0, O), std::invalid_argument);  // 4 heads over 3
    CHECK_THROWS_AS(self_attention(Q, K0, V0, 4, 1.0, O), std::invalid_argument);  // no keys
    // Nothing to compute: no queries.
    mat::dense2D<float> Qe(0, 8), Oe(0, 8);
    self_attention(Qe, K, V, 4, 1.0, Oe);
}
