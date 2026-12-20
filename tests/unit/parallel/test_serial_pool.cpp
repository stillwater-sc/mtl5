// MTL5 -- the serial pool, for C++ libraries without threads (eaw issue 79)
//
// MTL5_HAS_THREADS 0 (<mtl/detail/threads.hpp>) replaces the threaded pool
// with a serial one of the same interface: what a bare-metal toolchain such
// as an Arduino Zephyr core's gets, since its libstdc++ has no std::thread.
// Forcing it here, on a hosted build with exceptions, checks its contract and
// that the kernels give the one-thread results on it. MTL5_NUM_THREADS and
// configure() cannot make it threaded.
#define MTL5_HAS_THREADS 0

#include <catch2/catch_test_macros.hpp>

#include <mtl/mat/dense2D.hpp>
#include <mtl/operation/cholesky.hpp>
#include <mtl/operation/lu.hpp>
#include <mtl/operation/mult.hpp>
#include <mtl/parallel/thread_pool.hpp>
#include <mtl/vec/dense_vector.hpp>

#include <cmath>
#include <cstddef>
#include <type_traits>
#include <vector>

#ifdef _GLIBCXX_MUTEX
#  error "the serial pool must not include <mutex>"
#endif

static_assert(std::is_same_v<mtl::parallel::thread_pool, mtl::parallel::pool_serial::thread_pool>,
              "the pool's names carry the serial mode, so it cannot link to a threaded pool");
static_assert(mtl::parallel::thread_pool::spin_us == 0);

TEST_CASE("serial pool: a pool of one, whatever is asked for", "[parallel][serial_pool]") {
    // Before the pool exists, configure() takes the request, clamped to the one
    // hardware thread. Another test case may have created the pool first (a
    // random order), so this part runs only if none has.
    if (!mtl::parallel::detail::config().created)
        CHECK(mtl::parallel::configure(8));
    CHECK(mtl::parallel::pool().size() == 1u);
    CHECK_FALSE(mtl::parallel::configure(2));    // the pool exists now, in any order
    mtl::parallel::thread_pool p(16);
    CHECK(p.size() == 1u);
}

TEST_CASE("serial pool: run() runs tid 0 once on the caller, count clamped to 1", "[parallel][serial_pool]") {
    auto& p = mtl::parallel::pool();
    std::vector<unsigned> tids;
    p.run(4, [&](unsigned tid) { tids.push_back(tid); });
    CHECK(tids == std::vector<unsigned>{0u});
    tids.clear();
    p.run(0, [&](unsigned tid) { tids.push_back(tid); });
    CHECK(tids.empty());

    // The serial fast path leaves the region state alone, as the threaded one does.
    bool inside = true;
    p.run(1, [&](unsigned) { inside = mtl::parallel::detail::in_region(); });
    CHECK_FALSE(inside);

    // A function, not only a lambda.
    static unsigned calls = 0;
    struct f { static void call(unsigned) { ++calls; } };
    p.run(2, f::call);
    CHECK(calls == 1u);
}

TEST_CASE("serial pool: the chunked loops run as one chunk", "[parallel][serial_pool]") {
    auto& p = mtl::parallel::pool();
    std::vector<std::pair<std::size_t, std::size_t>> chunks;
    p.parallel_for(1000, 1, [&](std::size_t b, std::size_t e) { chunks.emplace_back(b, e); });
    REQUIRE(chunks.size() == 1u);
    CHECK(chunks[0] == std::pair<std::size_t, std::size_t>{0, 1000});

    const double s = p.parallel_reduce<double>(1000, 1, [](std::size_t b, std::size_t e) {
        double acc = 0;
        for (std::size_t i = b; i < e; ++i) acc += double(i);
        return acc;
    });
    CHECK(s == 499500.0);

    unsigned combines = 0;
    const double a = p.parallel_accumulate<double>(
        1000, 1, [] { return 0.0; },
        [](double& acc, std::size_t b, std::size_t e) { for (std::size_t i = b; i < e; ++i) acc += 1.0; },
        [&](double& into, const double& from) { ++combines; into += from; });
    CHECK(a == 1000.0);
    CHECK(combines == 0u);
}

TEST_CASE("serial pool: kernels give their results", "[parallel][serial_pool]") {
    // Large enough that the threaded GEMM would split the work.
    const std::size_t n = 96;
    mtl::mat::dense2D<double> A(n, n), B(n, n), C(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            A(i, j) = double((i + 2 * j) % 7) - 3.0;
            B(i, j) = double((3 * i + j) % 5) - 2.0;
        }
    mtl::mult(A, B, C);
    for (std::size_t i = 0; i < n; i += 17)
        for (std::size_t j = 0; j < n; j += 13) {
            double ref = 0;
            for (std::size_t k = 0; k < n; ++k) ref += A(i, k) * B(k, j);
            CHECK(C(i, j) == ref);               // small integers: exact
        }

    // SPD system: Cholesky and LU solve it to rounding.
    const std::size_t m = 12;
    mtl::mat::dense2D<double> S(m, m), L(m, m), LU(m, m);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < m; ++j) S(i, j) = (i == j) ? double(m) : 1.0 / double(1 + i + j);
    mtl::vec::dense_vector<double> xs(m), b(m), x(m);
    for (std::size_t i = 0; i < m; ++i) xs(i) = double(i) - 5.0;
    mtl::mult(S, xs, b);
    L = S;
    REQUIRE(mtl::cholesky_factor(L) == 0);
    mtl::cholesky_solve(L, x, b);
    for (std::size_t i = 0; i < m; ++i) CHECK(std::abs(x(i) - xs(i)) < 1e-12);
    LU = S;
    std::vector<std::size_t> piv;
    REQUIRE(mtl::lu_factor(LU, piv) == 0);
    mtl::vec::dense_vector<double> y(m);
    mtl::lu_solve(LU, piv, y, b);
    for (std::size_t i = 0; i < m; ++i) CHECK(std::abs(y(i) - xs(i)) < 1e-12);
}
