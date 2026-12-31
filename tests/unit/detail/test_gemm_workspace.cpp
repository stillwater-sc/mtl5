// The blocked GEMM's per-thread workspace (issue 1210): the packed panels are
// kept from one call to the next instead of being allocated, and zeroed, on
// every call.
//
// What must hold:
//   * the workspace grows, never shrinks, keeps its data when reused, zeroes
//     new storage, honours the alignment asked for, and is per thread;
//   * a second identical GEMM allocates nothing more;
//   * what an earlier call left in a reused slot never reaches C. The poison
//     tests fill every slot with NaN (or, for the 8-bit kernel, with the
//     largest values) through a large multiply, then multiply ragged shapes on
//     the reused slots and compare them bit for bit with the same products on
//     fresh, zeroed slots.
//
// The part of a packed panel that can carry stale data into C is the quad
// kernel's k tail: k is rounded up to a multiple of four, and the padded
// elements are multiplied with real ones. Ragged rows of A and columns of B
// only feed rows and columns of the C tile that are never stored. A packer
// that skipped its k-tail zeros fails the quad case below (checked by hand on
// issue 1210's branch).
//
// The pool is sized at its first use from MTL5_NUM_THREADS, so this file sets
// it to 4 before anything uses the pool, as test_gemm_mt.cpp does.
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_template_test_macros.hpp>

#include <mtl/detail/gemm_blocked.hpp>
#include <mtl/detail/gemm_workspace.hpp>
#include <mtl/detail/thread_pool.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <random>
#include <iterator>
#include <thread>
#include <utility>
#include <vector>

namespace {

const int g_set_threads = [] {
#if defined(_WIN32)
    _putenv_s("MTL5_NUM_THREADS", "4");
#else
    setenv("MTL5_NUM_THREADS", "4", /*overwrite=*/1);
#endif
    return 0;
}();

using mtl::detail::gemm_workspace;

bool aligned_to(const void* p, std::size_t a) {
    return reinterpret_cast<std::uintptr_t>(p) % a == 0;
}

// Row-major m x k times k x n into a fresh m x n C (beta = 0).
template <typename TC, typename TA, typename TB, mtl::detail::gemm_kernel Kern>
std::vector<TC> multiply(std::size_t m, std::size_t n, std::size_t k,
                         const std::vector<TA>& A, const std::vector<TB>& B, unsigned nt) {
    std::vector<TC> C(m * n, TC(0));
    mtl::detail::gemm_blocked<TC, TA, TB, Kern>(
        m, n, k, TC(1), A.data(), static_cast<std::ptrdiff_t>(k), 1,
        B.data(), static_cast<std::ptrdiff_t>(n), 1, TC(0), C.data(), n, nt);
    return C;
}

template <typename T>
std::vector<T> random_values(std::size_t count, std::uint64_t seed) {
    std::vector<T> v(count);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> d(-1.0, 1.0);
    for (auto& x : v) x = static_cast<T>(d(rng));
    return v;
}

// Shapes with ragged edges in every dimension: m and n off the register tile,
// k off the cache block and off the quad group of four.
struct shape { std::size_t m, n, k; };
constexpr shape ragged[] = {
    {1, 1, 1}, {7, 5, 3}, {13, 29, 17}, {65, 33, 130}, {130, 70, 259}, {200, 9, 513},
};
constexpr shape poison = {256, 128, 520};   // at least each ragged shape, every dimension

// The threaded nest runs only on a pool of two or more workers; on one, every
// nt = 4 call falls back to the serial nest. The threaded checks then say so.
bool pool_is_threaded() {
    if (mtl::parallel::pool().size() >= 2) return true;
    WARN("the pool has one worker: the threaded workspace slots are not exercised");
    return false;
}

} // namespace

TEST_CASE("gemm_workspace: grows, keeps, zeroes, aligns, releases", "[detail][gemm][workspace]") {
    gemm_workspace ws;
    CHECK(ws.bytes() == 0);
    CHECK(ws.get<double>(0, 0) == nullptr);

    double* p = ws.get<double>(0, 100);
    REQUIRE(p != nullptr);
    CHECK(ws.allocations() == 1);
    CHECK(ws.slots_in_use() == 1);
    CHECK(aligned_to(p, 64));
    CHECK(ws.bytes() == 100 * sizeof(double));
    bool zero = true;
    for (std::size_t i = 0; i < 100; ++i) zero = zero && p[i] == 0.0;
    CHECK(zero);

    p[0] = 3.5;
    p[99] = -1.25;
    double* q = ws.get<double>(0, 50);           // smaller: the same block, data kept
    CHECK(q == p);
    CHECK(q[0] == 3.5);
    CHECK(ws.get<double>(0, 100)[99] == -1.25);  // the same size: still kept
    CHECK(ws.bytes() == 100 * sizeof(double));
    CHECK(ws.allocations() == 1);                // neither allocated

    double* r = ws.get<double>(0, 300);          // larger: a new, zeroed block
    REQUIRE(r != nullptr);
    CHECK(ws.bytes() == 300 * sizeof(double));
    zero = true;
    for (std::size_t i = 0; i < 300; ++i) zero = zero && r[i] == 0.0;
    CHECK(zero);

    float* f = ws.get<float>(0, 10, 256);         // stronger alignment: reallocated
    CHECK(aligned_to(f, 256));
    CHECK(ws.bytes() == 300 * sizeof(double));    // ... at the size it had: never shrinks
    CHECK(ws.get<float>(0, 10, 64) == f);         // weaker alignment is met by what is there
    double* g = ws.get<double>(0, 400);           // grows again, keeping the 256 alignment
    CHECK(aligned_to(g, 256));
    CHECK(ws.bytes() == 400 * sizeof(double));
    CHECK(static_cast<void*>(ws.get<float>(0, 10, 256)) == static_cast<void*>(g));   // no reallocation

    std::int8_t* s = ws.get<std::int8_t>(3, 7);   // slots 1 and 2 stay empty
    REQUIRE(s != nullptr);
    CHECK(ws.bytes() == 400 * sizeof(double) + 7);
    CHECK(ws.slots_in_use() == 2);

    ws.release();
    CHECK(ws.bytes() == 0);
    CHECK(ws.slots_in_use() == 0);
    CHECK(ws.get<double>(0, 4) != nullptr);
    CHECK(ws.bytes() == 4 * sizeof(double));
}

TEST_CASE("gemm_workspace: each thread has its own", "[detail][gemm][workspace]") {
    gemm_workspace& mine = gemm_workspace::local();
    (void)mine.get<double>(0, 16);
    const std::size_t mine_bytes = mine.bytes();
    const gemm_workspace* other = nullptr;
    std::size_t other_bytes = 1;
    std::thread t([&] {
        other = &gemm_workspace::local();
        other_bytes = gemm_workspace::local().bytes();
    });
    t.join();
    CHECK(other != &mine);
    CHECK(other_bytes == 0);
    CHECK(mine.bytes() == mine_bytes);
}

TEST_CASE("gemm_workspace: only built-in arithmetic types", "[detail][gemm][workspace]") {
    struct number { double v; };   // trivially copyable, but a user type
    static_assert(mtl::detail::gemm_workspace_type<double>);
    static_assert(mtl::detail::gemm_workspace_type<float>);
    static_assert(mtl::detail::gemm_workspace_type<std::int8_t>);
    static_assert(mtl::detail::gemm_workspace_type<std::uint8_t>);
    static_assert(mtl::detail::gemm_workspace_type<std::int32_t>);
    static_assert(!mtl::detail::gemm_workspace_type<number>);
}

namespace {
// A thread_local whose destructor runs a GEMM. Declared before the thread's
// first GEMM, it is constructed before that thread's workspace, so it is
// destroyed after it, which is where a static destructor's GEMM runs too.
struct late_gemm {
    const std::vector<double>* A = nullptr;
    const std::vector<double>* B = nullptr;
    std::size_t m = 0, n = 0, k = 0;
    std::vector<double>* out = nullptr;
    bool* workspace_alive = nullptr;
    ~late_gemm() {
        if (out == nullptr) return;
        *workspace_alive = gemm_workspace::local_if_alive() != nullptr;
        *out = multiply<double, double, double, mtl::detail::gemm_kernel::widening>(m, n, k, *A, *B, 1);
    }
};
} // namespace

TEST_CASE("gemm_blocked: a GEMM after the thread's workspace is destroyed uses per-call storage",
          "[detail][gemm][workspace]") {
    const std::size_t m = 37, n = 21, k = 45;
    const auto A = random_values<double>(m * k, 7);
    const auto B = random_values<double>(k * n, 8);
    const auto reference = multiply<double, double, double, mtl::detail::gemm_kernel::widening>(m, n, k, A, B, 1);
    std::vector<double> late;
    bool alive = true;
    std::size_t held = 0;
    std::thread t([&] {
        thread_local late_gemm guard;
        guard.A = &A; guard.B = &B; guard.m = m; guard.n = n; guard.k = k;
        guard.out = &late; guard.workspace_alive = &alive;
        // This thread's first GEMM constructs its workspace, after the guard.
        (void)multiply<double, double, double, mtl::detail::gemm_kernel::widening>(m, n, k, A, B, 1);
        held = gemm_workspace::local().bytes();
    });
    t.join();
    CHECK(held > 0);            // the thread's GEMM used its workspace
    CHECK_FALSE(alive);         // the late GEMM found the workspace gone ...
    CHECK(late == reference);   // ... and multiplied on per-call storage
}

TEMPLATE_TEST_CASE("gemm_blocked: a second identical call allocates nothing more",
                   "[detail][gemm][workspace]", float, double) {
    gemm_workspace& ws = gemm_workspace::local();
    const bool threaded = pool_is_threaded();
    for (unsigned nt : {1u, 4u}) {
        INFO("nt=" << nt);
        ws.release();
        const std::size_t m = 150, n = 90, k = 200;
        const auto A = random_values<TestType>(m * k, 1);
        const auto B = random_values<TestType>(k * n, 2);
        const auto C1 = multiply<TestType, TestType, TestType, mtl::detail::gemm_kernel::widening>(m, n, k, A, B, nt);
        const std::size_t held = ws.bytes();
        const std::size_t allocated = ws.allocations();
        CHECK(held > 0);
        if (nt > 1 && threaded) CHECK(ws.slots_in_use() > 2);   // the threaded nest's slots
        const auto C2 = multiply<TestType, TestType, TestType, mtl::detail::gemm_kernel::widening>(m, n, k, A, B, nt);
        CHECK(ws.allocations() == allocated);   // nothing allocated the second time
        CHECK(ws.bytes() == held);
        CHECK(C1 == C2);
    }
}

TEMPLATE_TEST_CASE("gemm_blocked: what an earlier call left in the workspace never reaches C",
                   "[detail][gemm][workspace]", float, double) {
    constexpr auto Kern = mtl::detail::gemm_kernel::widening;
    gemm_workspace& ws = gemm_workspace::local();
    const bool threaded = pool_is_threaded();
    const TestType nan = std::numeric_limits<TestType>::quiet_NaN();
    for (unsigned nt : {1u, 4u}) {
        INFO("nt=" << nt);
        std::vector<std::vector<TestType>> As, Bs, fresh;
        std::size_t most_slots = 0;
        for (const shape& s : ragged) {
            As.push_back(random_values<TestType>(s.m * s.k, 10 + s.m));
            Bs.push_back(random_values<TestType>(s.k * s.n, 20 + s.n));
            ws.release();   // each reference on new, zeroed slots
            fresh.push_back(multiply<TestType, TestType, TestType, Kern>(s.m, s.n, s.k, As.back(), Bs.back(), nt));
            most_slots = std::max(most_slots, ws.slots_in_use());
        }
        if (nt > 1 && threaded) CHECK(most_slots > 2);   // some shape ran the threaded nest
        // Poison: NaN in every slot the shapes use, serial and threaded. The
        // poison shape is at least as large as each shape in every dimension.
        const std::vector<TestType> PA(poison.m * poison.k, nan), PB(poison.k * poison.n, nan);
        (void)multiply<TestType, TestType, TestType, Kern>(poison.m, poison.n, poison.k, PA, PB, 4);
        (void)multiply<TestType, TestType, TestType, Kern>(poison.m, poison.n, poison.k, PA, PB, 1);
        for (std::size_t i = 0; i < std::size(ragged); ++i) {
            const shape& s = ragged[i];
            INFO("m=" << s.m << " n=" << s.n << " k=" << s.k);
            const auto reused = multiply<TestType, TestType, TestType, Kern>(s.m, s.n, s.k, As[i], Bs[i], nt);
            bool finite = true;
            for (TestType c : reused) finite = finite && std::isfinite(c);
            CHECK(finite);
            CHECK(reused == fresh[i]);
        }
    }
}

TEST_CASE("gemm_blocked quad kernel: what an earlier call left never reaches C",
          "[detail][gemm][workspace]") {
    constexpr auto Kern = mtl::detail::gemm_kernel::quad;
    using TA = std::uint8_t;
    using TB = std::int8_t;
    gemm_workspace& ws = gemm_workspace::local();
    const bool threaded = pool_is_threaded();
    for (unsigned nt : {1u, 4u}) {
        INFO("nt=" << nt);
        std::vector<std::vector<TA>> As;
        std::vector<std::vector<TB>> Bs;
        std::vector<std::vector<std::int32_t>> fresh;
        std::size_t most_slots = 0;
        for (const shape& s : ragged) {
            std::vector<TA> A(s.m * s.k);
            std::vector<TB> B(s.k * s.n);
            for (std::size_t i = 0; i < A.size(); ++i) A[i] = static_cast<TA>((i * 7) % 11);
            for (std::size_t i = 0; i < B.size(); ++i) B[i] = static_cast<TB>(static_cast<int>((i * 5) % 9) - 4);
            ws.release();
            fresh.push_back(multiply<std::int32_t, TA, TB, Kern>(s.m, s.n, s.k, A, B, nt));
            most_slots = std::max(most_slots, ws.slots_in_use());
            As.push_back(std::move(A));
            Bs.push_back(std::move(B));
        }
        if (nt > 1 && threaded) CHECK(most_slots > 2);   // some shape ran the threaded nest
        // Poison with the largest operands, so any stale element read into a
        // product changes the sum.
        const std::vector<TA> PA(poison.m * poison.k, TA(255));
        const std::vector<TB> PB(poison.k * poison.n, TB(127));
        (void)multiply<std::int32_t, TA, TB, Kern>(poison.m, poison.n, poison.k, PA, PB, 4);
        (void)multiply<std::int32_t, TA, TB, Kern>(poison.m, poison.n, poison.k, PA, PB, 1);
        for (std::size_t i = 0; i < std::size(ragged); ++i) {
            const shape& s = ragged[i];
            INFO("m=" << s.m << " n=" << s.n << " k=" << s.k);
            CHECK(multiply<std::int32_t, TA, TB, Kern>(s.m, s.n, s.k, As[i], Bs[i], nt) == fresh[i]);
        }
    }
}
