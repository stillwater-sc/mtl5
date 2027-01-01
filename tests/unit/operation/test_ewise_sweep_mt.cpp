// Threaded element-wise sweeps (#297 batch 10). The dense vector/matrix
// expression-template assignments (y = a + b, C += A + B, ...) evaluate one
// output element per index with no cross-element dependency, so
// detail::parallel_ewise distributes them over contiguous chunks. Each output
// element is produced by exactly one chunk with the identical per-element
// computation, so the parallel result is BIT-IDENTICAL to the serial loop: we
// assert exact equality (==) against the inline element-wise math, on sizes
// large enough to actually split across the pool.
//
// Sets MTL5_NUM_THREADS before the pool's first use (the only in-process way to
// exercise the threading). Run under TSan (-DMTL5_SANITIZE=thread) for races on
// the disjoint output writes.
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_set>
#include <vector>

#include <mtl/vec/dense_vector.hpp>
#include <mtl/vec/operators.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/mat/operators.hpp>
#include <mtl/detail/ewise.hpp>
#include <mtl/traits/elem_work.hpp>
#include <mtl/mat/expr/mat_mat_times_expr.hpp>
#include <mtl/detail/thread_pool.hpp>

using namespace mtl;

namespace {

const int g_set_threads = [] {
#if defined(_WIN32)
    _putenv_s("MTL5_NUM_THREADS", "4");
#else
    setenv("MTL5_NUM_THREADS", "4", /*overwrite=*/1);
#endif
    return 0;
}();

double vv(std::size_t i) { return 0.5 + std::sin(0.7 * static_cast<double>(i)); }
double ww(std::size_t i) { return -0.25 + std::cos(0.31 * static_cast<double>(i)); }

} // namespace

/// Minimal matrix expression that records which thread evaluated each element, so
/// a test can observe how a dense2D assignment distributed the sweep (#313).
/// operator() is const and writes one distinct slot per (r,c) -- no race.
/// At namespace scope (not unnamed) so the is_expression specialization below
/// names it unambiguously.
struct probe_expr {
    using value_type = double;
    using size_type  = std::size_t;

    std::size_t R, C;
    std::vector<std::size_t>* tid;   // R*C slots, hashed thread id per element

    size_type num_rows() const { return R; }
    size_type num_cols() const { return C; }
    size_type size()     const { return R * C; }

    value_type operator()(size_type r, size_type c) const {
        (*tid)[r * C + c] = std::hash<std::thread::id>{}(std::this_thread::get_id());
        return static_cast<double>(r * C + c);
    }
};

namespace mtl::traits {
template <> struct is_expression<::probe_expr> : std::true_type {};
} // namespace mtl::traits

TEST_CASE("ewise vector sweep == elementwise math, bit-exact",
          "[operation][ewise][vector][threading][mt]") {
    if (mtl::detail::thread_pool::instance().size() < 2)
        WARN("pool < 2 workers: the parallel sweep is not exercised (set MTL5_NUM_THREADS)");

    const std::size_t n = 300000;   // > grain*2 (65536*2) -> actually splits
    vec::dense_vector<double> a(n), b(n);
    for (std::size_t i = 0; i < n; ++i) { a(i) = vv(i); b(i) = ww(i); }

    SECTION("operator= from expression") {
        vec::dense_vector<double> c(n);
        c = a + b;
        for (std::size_t i = 0; i < n; ++i) REQUIRE(c(i) == a(i) + b(i));
    }
    SECTION("construct from expression") {
        vec::dense_vector<double> c = a - b;
        REQUIRE(c.size() == n);
        for (std::size_t i = 0; i < n; ++i) REQUIRE(c(i) == a(i) - b(i));
    }
    SECTION("operator+= / operator-= from expression") {
        vec::dense_vector<double> c(n);
        for (std::size_t i = 0; i < n; ++i) c(i) = vv(i) * 2.0;
        vec::dense_vector<double> ref(n);
        for (std::size_t i = 0; i < n; ++i) ref(i) = c(i);

        c += a + b;
        for (std::size_t i = 0; i < n; ++i) REQUIRE(c(i) == ref(i) + (a(i) + b(i)));
        c -= a - b;
        for (std::size_t i = 0; i < n; ++i)
            REQUIRE(c(i) == (ref(i) + (a(i) + b(i))) - (a(i) - b(i)));
    }
}

TEST_CASE("ewise matrix sweep == elementwise math, bit-exact",
          "[operation][ewise][matrix][threading][mt]") {
    if (mtl::detail::thread_pool::instance().size() < 2)
        WARN("pool < 2 workers: the parallel sweep is not exercised (set MTL5_NUM_THREADS)");

    const std::size_t R = 4000, C = 64;   // rows > grain*2 (grain = 65536/C) -> splits
    mat::dense2D<double> A(R, C), B(R, C);
    for (std::size_t r = 0; r < R; ++r)
        for (std::size_t c = 0; c < C; ++c) { A(r, c) = vv(r * C + c); B(r, c) = ww(r * C + c); }

    SECTION("operator= from expression") {
        mat::dense2D<double> D(R, C);
        D = A + B;
        for (std::size_t r = 0; r < R; ++r)
            for (std::size_t c = 0; c < C; ++c) REQUIRE(D(r, c) == A(r, c) + B(r, c));
    }
    SECTION("construct from expression") {
        mat::dense2D<double> D = A - B;
        REQUIRE(D.num_rows() == R); REQUIRE(D.num_cols() == C);
        for (std::size_t r = 0; r < R; ++r)
            for (std::size_t c = 0; c < C; ++c) REQUIRE(D(r, c) == A(r, c) - B(r, c));
    }
    SECTION("operator+= / operator-= from expression") {
        mat::dense2D<double> D(R, C);
        for (std::size_t r = 0; r < R; ++r)
            for (std::size_t c = 0; c < C; ++c) D(r, c) = vv(r * C + c) * 2.0;
        mat::dense2D<double> ref = D;   // copy (default copy, serial)

        D += A + B;
        for (std::size_t r = 0; r < R; ++r)
            for (std::size_t c = 0; c < C; ++c)
                REQUIRE(D(r, c) == ref(r, c) + (A(r, c) + B(r, c)));
    }
}

// -- flattened 2D sweep (#313) ----------------------------------------------
// The matrix sweep flattens (r,c) to a linear element index before chunking, so
// the split follows the ELEMENT count, not the row count. A row-per-unit
// decomposition leaves a 1 x N expression with a single work unit -- forever
// serial no matter how much work the row holds.

TEST_CASE("flattened 2D sweep covers the index space exactly once and splits",
          "[operation][ewise][matrix][threading][mt]") {
    const auto pool = mtl::detail::thread_pool::instance().size();
    if (pool < 2)
        WARN("pool < 2 workers: the parallel sweep is not exercised (set MTL5_NUM_THREADS)");

    // 1 x 300000: one row, > grain*2 (65536*2) elements -> splits when flattened.
    const std::size_t R = 1, C = 300000;
    std::vector<int>         visits(R * C, 0);          // each element written by one chunk
    std::vector<std::size_t> tid(R * C, 0);

    mtl::detail::parallel_ewise_2d(R, C, 1, [&](std::size_t r, std::size_t c) {
        visits[r * C + c] += 1;
        tid[r * C + c] = std::hash<std::thread::id>{}(std::this_thread::get_id());
    });

    // Every (r,c) produced exactly once: a wrong flattening would double-visit one
    // element and miss another, which this catches either way.
    for (std::size_t i = 0; i < R * C; ++i) REQUIRE(visits[i] == 1);

    // ... and the work actually reached more than one thread.
    std::unordered_set<std::size_t> threads(tid.begin(), tid.end());
    if (pool >= 2) REQUIRE(threads.size() > 1);

    // The row-major decomposition maps the linear index back correctly.
    std::vector<std::size_t> rr(R * C, 0), cc(R * C, 0);
    mtl::detail::parallel_ewise_2d(R, C, 1, [&](std::size_t r, std::size_t c) {
        rr[r * C + c] = r;
        cc[r * C + c] = c;
    });
    for (std::size_t i = 0; i < R * C; ++i) {
        REQUIRE(rr[i] == i / C);
        REQUIRE(cc[i] == i % C);
    }
}

TEST_CASE("a wide/short matrix assignment splits across the pool",
          "[operation][ewise][matrix][threading][mt]") {
    const auto pool = mtl::detail::thread_pool::instance().size();
    if (pool < 2) {
        WARN("pool < 2 workers: the parallel sweep is not exercised (set MTL5_NUM_THREADS)");
        return;
    }

    // The acceptance criterion of #313, observed through the real assignment path:
    // a 1 x 300000 expression has ONE row, so a row-per-work-unit sweep can never
    // split it. Flattened, its 300000 elements chunk across the pool.
    const std::size_t R = 1, C = 300000;
    std::vector<std::size_t> tid(R * C, 0);
    mat::dense2D<double> D(R, C);
    D = probe_expr{R, C, &tid};

    std::unordered_set<std::size_t> threads(tid.begin(), tid.end());
    REQUIRE(threads.size() > 1);

    // Every element still evaluated, exactly where it belongs.
    for (std::size_t c = 0; c < C; ++c) REQUIRE(D(0, c) == static_cast<double>(c));

    // A tall 300000 x 1 expression splits too -- the flattening did not trade one
    // shape for the other.
    std::vector<std::size_t> tid_tall(C * R, 0);
    mat::dense2D<double> T(C, R);
    T = probe_expr{C, R, &tid_tall};
    std::unordered_set<std::size_t> threads_tall(tid_tall.begin(), tid_tall.end());
    REQUIRE(threads_tall.size() > 1);
}

TEST_CASE("wide/short matrix sweep == elementwise math, bit-exact",
          "[operation][ewise][matrix][threading][mt]") {
    if (mtl::detail::thread_pool::instance().size() < 2)
        WARN("pool < 2 workers: the parallel sweep is not exercised (set MTL5_NUM_THREADS)");

    // Shapes with too few rows to split row-wise, but plenty of total elements.
    auto check = [](std::size_t R, std::size_t C) {
        mat::dense2D<double> A(R, C), B(R, C);
        for (std::size_t r = 0; r < R; ++r)
            for (std::size_t c = 0; c < C; ++c) {
                A(r, c) = vv(r * C + c);
                B(r, c) = ww(r * C + c);
            }

        mat::dense2D<double> D(R, C);
        D = A + B;                                  // operator=
        for (std::size_t r = 0; r < R; ++r)
            for (std::size_t c = 0; c < C; ++c) REQUIRE(D(r, c) == A(r, c) + B(r, c));

        mat::dense2D<double> E = A - B;             // construct
        REQUIRE(E.num_rows() == R); REQUIRE(E.num_cols() == C);
        for (std::size_t r = 0; r < R; ++r)
            for (std::size_t c = 0; c < C; ++c) REQUIRE(E(r, c) == A(r, c) - B(r, c));

        E += A + B;                                 // operator+=
        for (std::size_t r = 0; r < R; ++r)
            for (std::size_t c = 0; c < C; ++c)
                REQUIRE(E(r, c) == (A(r, c) - B(r, c)) + (A(r, c) + B(r, c)));

        E -= A - B;                                 // operator-=
        for (std::size_t r = 0; r < R; ++r)
            for (std::size_t c = 0; c < C; ++c)
                REQUIRE(E(r, c) == ((A(r, c) - B(r, c)) + (A(r, c) + B(r, c)))
                                   - (A(r, c) - B(r, c)));
    };

    SECTION("1 x 300000") { check(1, 300000); }
    SECTION("2 x 150000") { check(2, 150000); }
}

TEST_CASE("ewise sweep boundary cases", "[operation][ewise][threading][mt][edge]") {
    // Empty and tiny (below the split threshold -> serial body) must still work.
    {
        vec::dense_vector<double> a(0), b(0), c;
        c = a + b;
        REQUIRE(c.size() == 0);
    }
    {
        vec::dense_vector<double> a(3), b(3);
        for (std::size_t i = 0; i < 3; ++i) { a(i) = double(i); b(i) = double(2 * i); }
        vec::dense_vector<double> c = a + b;
        for (std::size_t i = 0; i < 3; ++i) REQUIRE(c(i) == a(i) + b(i));
    }
    {
        mat::dense2D<double> A(0, 0), B(0, 0), D;
        D = A + B;
        REQUIRE(D.num_rows() == 0);
    }
    {
        // Degenerate 2D extents: the flattened sweep must not divide by a zero
        // column count (it returns before the r = t / cols decomposition).
        int calls = 0;
        mtl::detail::parallel_ewise_2d(5, 0, 1, [&](std::size_t, std::size_t) { ++calls; });
        mtl::detail::parallel_ewise_2d(0, 5, 1, [&](std::size_t, std::size_t) { ++calls; });
        REQUIRE(calls == 0);

        // Single element: below the split threshold -> one serial body call.
        mtl::detail::parallel_ewise_2d(1, 1, 1, [&](std::size_t r, std::size_t c) {
            ++calls; REQUIRE(r == 0); REQUIRE(c == 0);
        });
        REQUIRE(calls == 1);
    }
}

// -- per-element work hint (issue 424) ---------------------------------------
// A lazy product's element is an inner product of length K, so its sweep must
// size its grain from K, not from 1: a 200 x 200 product is 40000 elements,
// under the 2 x 65536 split threshold of a unit-cost sweep, but 40000 x K work.

/// A leaf operand for a lazy product that records which threads read it.
/// Only reads at k == 0 (one per output element) are recorded, under a mutex.
/// With a value array it exposes data(), so the alias check of an assignment
/// can see that it does not overlap the target and the sweep runs directly;
/// without one (vals == nullptr) the check must assume it might, and the
/// assignment goes through a temporary (mat/expr/expr_alias.hpp).
struct probe_operand {
    using value_type = double;
    using size_type  = std::size_t;

    std::size_t R, C;
    std::mutex* m;
    std::unordered_set<std::size_t>* threads;
    const std::vector<double>* vals = nullptr;   // R*C values, row-major

    size_type num_rows() const { return R; }
    size_type num_cols() const { return C; }
    size_type size()     const { return R * C; }

    value_type operator()(size_type r, size_type c) const {
        if (c == 0) {
            const std::lock_guard<std::mutex> lock(*m);
            threads->insert(std::hash<std::thread::id>{}(std::this_thread::get_id()));
        }
        return vv(r * C + c);
    }
};

/// The same probe with its values in a vector it exposes through data().
struct probe_stored_operand : probe_operand {
    const double* data() const { return vals->data(); }
};

TEST_CASE("elem_work_v is 1 for ordinary expressions and K for a lazy product",
          "[operation][ewise][matrix][424]") {
    using M   = mat::dense2D<double>;
    using ref = const M&;
    const std::size_t n = 6, k = 11;
    M A(n, k), B(k, n), S(n, n);
    for (std::size_t r = 0; r < n; ++r)
        for (std::size_t c = 0; c < k; ++c) { A(r, c) = vv(r * k + c); B(c, r) = ww(r * k + c); }
    for (std::size_t r = 0; r < n; ++r)
        for (std::size_t c = 0; c < n; ++c) S(r, c) = vv(r + c);

    REQUIRE(traits::elem_work_v(S) == 1);
    REQUIRE(traits::elem_work_v(S + S) == 1);
    REQUIRE(traits::elem_work_v(S - 2.0 * S) == 1);
    REQUIRE(traits::elem_work_v(-S) == 1);

    const mat::expr::mat_mat_times_expr<ref, ref> P(A, B);
    REQUIRE(P.inner_dim() == k);
    REQUIRE(traits::elem_work_v(P) == k);
    // The hint passes up through the expressions around a product.
    REQUIRE(traits::elem_work_v(P + 0.0 * S) == k);
    REQUIRE(traits::elem_work_v(2.0 * P) == k);
    REQUIRE(traits::elem_work_v(-P) == k);
    // A product over a product: each of its K elements costs K.
    using PE = mat::expr::mat_mat_times_expr<ref, ref>;
    const mat::expr::mat_mat_times_expr<const PE&, ref> PP(P, S);
    REQUIRE(traits::elem_work_v(PP) == n * k);
}

TEST_CASE("a lazy 200 x 200 product splits across the pool", "[operation][ewise][matrix][threading][mt][424]") {
    const auto pool = mtl::detail::thread_pool::instance().size();
    if (pool < 2)
        WARN("pool < 2 workers: the parallel sweep is not exercised (set MTL5_NUM_THREADS)");

    const std::size_t n = 200, k = 200;
    std::mutex m;
    std::unordered_set<std::size_t> threads;
    std::vector<double> vals(n * k);
    for (std::size_t i = 0; i < n * k; ++i) vals[i] = vv(i);
    mat::dense2D<double> B(k, n);
    for (std::size_t r = 0; r < k; ++r)
        for (std::size_t c = 0; c < n; ++c) B(r, c) = ww(r * n + c);

    mat::dense2D<double> ref_p(n, n);   // the serial inner products, in the same order
    for (std::size_t r = 0; r < n; ++r)
        for (std::size_t c = 0; c < n; ++c) {
            double acc = 0.0;
            for (std::size_t i = 0; i < k; ++i) acc += vv(r * k + i) * B(i, c);
            ref_p(r, c) = acc;
        }

    // Each sweep must split on its own: reset the record before each one.
    auto split = [&](auto&& op) {
        threads.clear();
        op();
        return threads.size();
    };

    SECTION("an operand with storage: each direct sweep") {
        const probe_stored_operand A{{n, k, &m, &threads, &vals}};
        const mat::expr::mat_mat_times_expr<const probe_stored_operand&, const mat::dense2D<double>&> P(A, B);
        REQUIRE(traits::elem_work_v(P) == k);

        std::optional<mat::dense2D<double>> D;
        const auto t_ctor = split([&] { D.emplace(P); });
        const auto t_assign = split([&] { *D = P; });
        for (std::size_t r = 0; r < n; ++r)
            for (std::size_t c = 0; c < n; ++c) REQUIRE((*D)(r, c) == ref_p(r, c));
        const auto t_plus = split([&] { *D += P; });
        for (std::size_t r = 0; r < n; ++r)
            for (std::size_t c = 0; c < n; ++c) REQUIRE((*D)(r, c) == ref_p(r, c) + ref_p(r, c));
        const auto t_minus = split([&] { *D -= P; });
        for (std::size_t r = 0; r < n; ++r)
            for (std::size_t c = 0; c < n; ++c)
                REQUIRE((*D)(r, c) == (ref_p(r, c) + ref_p(r, c)) - ref_p(r, c));
        if (pool >= 2) {
            CHECK(t_ctor > 1);
            CHECK(t_assign > 1);
            CHECK(t_plus > 1);
            CHECK(t_minus > 1);
        }
    }
    SECTION("an operand without storage: the assignment evaluates through a temporary") {
        const probe_operand A{n, k, &m, &threads};
        const mat::expr::mat_mat_times_expr<const probe_operand&, const mat::dense2D<double>&> P(A, B);
        mat::dense2D<double> D(n, n);
        const auto t_assign = split([&] { D = P; });
        for (std::size_t r = 0; r < n; ++r)
            for (std::size_t c = 0; c < n; ++c) REQUIRE(D(r, c) == ref_p(r, c));
        if (pool >= 2) CHECK(t_assign > 1);
    }
}

TEST_CASE("lazy product sweeps == the serial inner products, bit-exact",
          "[operation][ewise][matrix][threading][mt][424]") {
    using M   = mat::dense2D<double>;
    using ref = const M&;
    const std::size_t n = 200, k = 150;
    M A(n, k), B(k, n), S(n, n);
    for (std::size_t r = 0; r < n; ++r)
        for (std::size_t c = 0; c < k; ++c) A(r, c) = vv(r * k + c);
    for (std::size_t r = 0; r < k; ++r)
        for (std::size_t c = 0; c < n; ++c) B(r, c) = ww(r * n + c);
    for (std::size_t r = 0; r < n; ++r)
        for (std::size_t c = 0; c < n; ++c) S(r, c) = vv(r + 7 * c);

    M ref_p(n, n);
    for (std::size_t r = 0; r < n; ++r)
        for (std::size_t c = 0; c < n; ++c) {
            double acc = 0.0;
            for (std::size_t i = 0; i < k; ++i) acc += A(r, i) * B(i, c);
            ref_p(r, c) = acc;
        }
    const mat::expr::mat_mat_times_expr<ref, ref> P(A, B);

    SECTION("construct") {
        const M D(P);
        for (std::size_t r = 0; r < n; ++r)
            for (std::size_t c = 0; c < n; ++c) REQUIRE(D(r, c) == ref_p(r, c));
    }
    SECTION("operator=") {
        M D(n, n);
        D = P;
        for (std::size_t r = 0; r < n; ++r)
            for (std::size_t c = 0; c < n; ++c) REQUIRE(D(r, c) == ref_p(r, c));
    }
    SECTION("operator+= and operator-=") {
        M D = S;
        D += P;
        for (std::size_t r = 0; r < n; ++r)
            for (std::size_t c = 0; c < n; ++c) REQUIRE(D(r, c) == S(r, c) + ref_p(r, c));
        D -= P;
        for (std::size_t r = 0; r < n; ++r)
            for (std::size_t c = 0; c < n; ++c)
                REQUIRE(D(r, c) == (S(r, c) + ref_p(r, c)) - ref_p(r, c));
    }
    SECTION("a product inside a sum") {
        M D(n, n);
        D = P + 0.5 * S;
        for (std::size_t r = 0; r < n; ++r)
            for (std::size_t c = 0; c < n; ++c) REQUIRE(D(r, c) == ref_p(r, c) + 0.5 * S(r, c));
    }
}
