#pragma once
// MTL5 -- persistent thread pool for on-node parallel kernels (#221), public API
// since #630 (it was mtl::detail::thread_pool, which remains as an alias).
//
// A process-wide pool of long-lived worker threads, sized once: by configure()
// if that ran first, else from MTL5_NUM_THREADS (clamped to hardware
// concurrency; default 1 = serial, no workers, zero overhead). Replaces the
// per-call std::thread spawn/join that the blocked GEMM used, so a kernel that
// runs many small parallel regions (e.g. the GEMM (jc,pc) loops) pays a cheap
// condition-variable handoff instead of thread creation each time. A waiting
// worker, and the caller in its join, first spin for up to spin_us (#805):
// regions that follow each other closely then never put a core to sleep, which
// on a board whose idle states take over a millisecond to leave (the Ventuno
// Q's A78C) made every handoff cost that millisecond. MTL5's own
// kernels run on pool(), so code that runs its parallel work there too shares
// one set of workers with them instead of oversubscribing the cores.
//
// Contract of run(count, task):
//   * task(tid) runs once for each tid in [0, count); count is clamped to size().
//   * The CALLING thread runs tid 0; pool workers run 1..count-1.
//   * run() blocks until every tid has completed, and every task's writes
//     happen-before the caller's next action after run() returns.
//   * A region started while another is in progress -- nested inside a task, or
//     concurrently from another thread -- runs serially on its caller, all tids
//     in order. It never deadlocks and never oversubscribes.
//   * The first exception thrown by any tid is rethrown after all tids join.
//     Built without exceptions (#652), a task cannot throw, and neither run()
//     nor the workers have a try/catch.
//   * detail::in_region() is true on every tid of a region the pool runs on
//     more than one thread, and on every tid of a region that runs serially
//     because another is in progress (#640). It is false outside a region, and
//     the serial fast path (a pool of one, or count <= 1) leaves it as it was:
//     that path has no MTL5 parallelism for a vendor library to compete with.
//   * run() does not allocate. The task is held as a pointer to the caller's
//     callable plus a function pointer, never copied into a std::function, so
//     this holds whatever the callable captures.
// The static tid->work partition is the caller's, so a kernel that wants
// bit-identical results across thread counts (as the GEMM does) keeps that
// guarantee.
//
// No OpenMP/TBB -- just the C++ standard concurrency runtime, for portability.
// A C++ library without that runtime (MTL5_HAS_THREADS 0, <mtl/detail/threads.hpp>:
// bare-metal and Zephyr toolchains) gets a serial pool of the same interface
// instead, defined below the threaded one's helpers.
//
// One pool across shared libraries (#639): the pool and configure()'s state
// are function-local statics in inline functions, so each shared object built
// with -fvisibility=hidden (Python extension modules), and each Windows DLL,
// would hold its own copy. Defining MTL5_SHARED_POOL in every module that
// includes this header (linking the MTL5::shared_pool CMake target does it)
// makes them all use the one pool defined by the mtl5_pool library, or by
// the single translation unit that includes
// <mtl/parallel/shared_pool_definition.hpp>. Each module looks the pool up
// once; run() stays inline. Every module must see the same thread_pool
// layout: a change to the class's data members must bump the version suffix
// of shared_pool_vN() below (v2 since #805 made two members atomic), so a
// stale module fails to link.
// The third, shared_region_thread_v1(), is the per-thread region state (#640),
// exported so that it too is one per thread for the whole process.
//
// A second pool type with the same interface and contract, spin_pool
// (<mtl/parallel/spin_pool.hpp>, #636), dispatches and joins without a mutex
// for callers in a real-time loop. Defining MTL5_POOL_SPIN makes pool(), and
// so MTL5's kernels, use it instead of this one; it must be defined, or not,
// in every translation unit alike. The chunked loops (parallel_for,
// parallel_reduce, parallel_accumulate) are the detail:: templates below,
// shared by both pools, so a kernel's partition is the same on either.
#include <mtl/detail/threads.hpp>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>
#if MTL5_HAS_THREADS
#  include <condition_variable>
#  include <mutex>
#  include <thread>
#endif

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86) || defined(_M_ARM64))
#  include <intrin.h>
#endif

#include <mtl/detail/exceptions.hpp>

/// thread_pool::spin_us, in microseconds (#805; default 1000); 0 sleeps at
/// once, as the pool did before. A compile-time setting: define it alike in
/// every translation unit, as MTL5_POOL_SPIN.
#ifndef MTL5_THREAD_POOL_SPIN_US
#define MTL5_THREAD_POOL_SPIN_US 1000
#endif

#if !MTL5_HAS_THREADS && (defined(MTL5_SHARED_POOL) || defined(MTL5_POOL_SPIN))
#  error "MTL5_SHARED_POOL and MTL5_POOL_SPIN need a C++ library with threads (MTL5_HAS_THREADS is 0)"
#endif

#if defined(MTL5_SHARED_POOL)
#  if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(MTL5_SHARED_POOL_BUILD)
#      define MTL5_SHARED_POOL_API __declspec(dllexport)
#    else
#      define MTL5_SHARED_POOL_API __declspec(dllimport)
#    endif
#  else
#    define MTL5_SHARED_POOL_API __attribute__((visibility("default")))
#  endif
#endif

namespace mtl::parallel {

// The two modes are different code under the same source names, so each gets
// its own inline namespace: a process that mixes a module defining
// MTL5_SHARED_POOL with one that does not, both default-visible, must not let
// the dynamic linker merge, say, the shared mode's `static pool_config&` with
// the local mode's `static pool_config` object, or route one mode's
// configure() to the other's pool. Source code names mtl::parallel::thread_pool
// either way.
//
// Exceptions on or off (#652) is part of the name too, as _noexc. The workers
// run worker_loop() as compiled where the pool was built, which has no catch
// without exceptions, so an exception-enabled module that ran a throwing task
// on such a pool would terminate instead of rethrowing. With the mode in the
// name, a module built the other way from the mtl5_pool library fails to link
// against it, and two translation units of one module built different ways
// get a pool each instead of sharing one worker_loop().
#if !MTL5_HAS_THREADS && MTL5_HAS_EXCEPTIONS
inline namespace pool_serial {
#elif !MTL5_HAS_THREADS
inline namespace pool_serial_noexc {
#elif defined(MTL5_SHARED_POOL) && MTL5_HAS_EXCEPTIONS
inline namespace pool_shared {
#elif defined(MTL5_SHARED_POOL)
inline namespace pool_shared_noexc {
#elif MTL5_HAS_EXCEPTIONS
inline namespace pool_local {
#else
inline namespace pool_local_noexc {
#endif

class thread_pool;

namespace detail {

/// Clamp a requested thread count to [1, hardware concurrency].
inline unsigned clamp_pool_threads(unsigned long v) {
#if MTL5_HAS_THREADS
    unsigned hw = std::thread::hardware_concurrency();
#else
    unsigned hw = 1;   // no threads: the pool is serial (MTL5_HAS_THREADS)
#endif
    if (hw == 0) hw = 1;
    if (v < 1) return 1u;
    return static_cast<unsigned>(v < hw ? v : hw);
}

/// Read environment variable `name` as a whole unsigned decimal: digits
/// only, no sign, space or trailing characters, at most 0xFFFFFFFF. False
/// when it is unset or not such a number. strtoul, which both pool variables
/// used, accepts a leading '-' and wraps: MTL5_POOL_SPIN=-1 became the
/// largest spin, 4294967295 iterations (issue 876).
inline bool env_unsigned(const char* name, unsigned& out) {
    const char* e = std::getenv(name);
    if (e == nullptr || *e == '\0') return false;
    constexpr unsigned long max = 0xFFFFFFFFul;
    unsigned long v = 0;
    for (const char* p = e; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return false;
        const unsigned long d = static_cast<unsigned long>(*p - '0');
        if (v > (max - d) / 10) return false;   // out of range: invalid
        v = v * 10 + d;
    }
    out = static_cast<unsigned>(v);
    return true;
}

/// Resolve the pool size from MTL5_NUM_THREADS (clamped to hardware
/// concurrency); 1 when unset/invalid (see env_unsigned).
inline unsigned resolve_pool_threads() {
    unsigned v = 0;
    if (env_unsigned("MTL5_NUM_THREADS", v) && v >= 1)
        return clamp_pool_threads(v);
    return 1u;
}

/// What configure() asked for, and whether the pool already exists. One mutex
/// orders configure() against the pool's construction, so a configure() that
/// returns true is the size the pool gets.
struct pool_config {
#if MTL5_HAS_THREADS
    std::mutex mtx;
#endif
    unsigned requested = 0;   // 0: not configured, use MTL5_NUM_THREADS
    bool created = false;
};

#if defined(MTL5_SHARED_POOL)
/// The process's one pool and its configuration, defined once (by the
/// mtl5_pool library or <mtl/parallel/shared_pool_definition.hpp>) and
/// exported, so every module that defines MTL5_SHARED_POOL binds to them.
MTL5_SHARED_POOL_API pool_config& shared_pool_config_v1();
MTL5_SHARED_POOL_API thread_pool& shared_pool_v2();
struct region_thread;
MTL5_SHARED_POOL_API region_thread& shared_region_thread_v1() noexcept;
#endif

inline pool_config& config() {
#if defined(MTL5_SHARED_POOL)
    static pool_config& c = shared_pool_config_v1();
#else
    static pool_config c;
#endif
    return c;
}

enum : unsigned char { outside_region = 0, inside_region = 1, pool_worker = 2 };

/// This thread's region state (#640). Thread-local, and in the shared mode
/// exported with the pool: a task that one module starts may call into another
/// module, which must see the state the first one set.
struct region_thread {
    /// outside_region, inside_region (running a tid of a region), or
    /// pool_worker (a worker runs nothing but region tids).
    unsigned char state;
    /// An external library's thread team was set to one for this region; on a
    /// pool worker, for good. Lets every later call skip setting it again.
    bool vendor_capped;
    /// Run, then cleared, when a thread that is not a pool worker leaves its
    /// outermost region: the vendor cap's restore. One slot, MTL5-internal.
    void (*on_exit)() noexcept;
};

inline region_thread& this_region_thread() noexcept {
#if defined(MTL5_SHARED_POOL)
    return shared_region_thread_v1();
#elif MTL5_HAS_THREADS
    thread_local region_thread t{};
    return t;
#else
    static region_thread t{};   // no threads: one thread, one state
    return t;
#endif
}

/// True while this thread runs a tid of an MTL5 region (see the contract at
/// the top of this header). An external library that runs a thread team of
/// its own runs it on one thread here: MTL5 already occupies the cores.
inline bool in_region() noexcept { return this_region_thread().state != outside_region; }

/// True on the pool's worker threads, which are inside a region whenever they
/// run anything at all.
inline bool on_pool_worker() noexcept { return this_region_thread().state == pool_worker; }

/// Marks the scope of a region tid on a thread that is not a pool worker, and
/// restores the state after, so a region nested in another leaves the outer
/// one's state set. Leaving the outermost region runs on_exit.
class region_scope {
public:
    region_scope() noexcept : t_(this_region_thread()), prev_(t_.state) {
        if (prev_ == outside_region) t_.state = inside_region;
    }
    ~region_scope() {
        t_.state = prev_;
        if (prev_ == outside_region && t_.on_exit) {
            void (*f)() noexcept = t_.on_exit;
            t_.on_exit = nullptr;
            f();
        }
    }
    region_scope(const region_scope&) = delete;
    region_scope& operator=(const region_scope&) = delete;
private:
    region_thread& t_;
    unsigned char prev_;
};

inline unsigned claim_pool_size() {
    pool_config& c = config();
#if MTL5_HAS_THREADS
    std::lock_guard<std::mutex> lk(c.mtx);
#endif
    c.created = true;
    return c.requested != 0 ? c.requested : resolve_pool_threads();
}

// The chunked loops of both pool types. Each takes the pool and needs only its
// size() and run(), so the partition -- which kernels rely on for results that
// are bit-identical across thread counts -- is written once.

/// Team for a chunked loop over n units on a pool of `pool_size`: the pool, or
/// max_threads if that is smaller and nonzero, cut so each chunk holds >= grain
/// units; 1 (serial) when the pool is serial or n < 2 * grain.
inline unsigned team_for(std::size_t n, std::size_t grain, unsigned max_threads,
                         unsigned pool_size) noexcept {
    unsigned team = (max_threads != 0 && max_threads < pool_size) ? max_threads : pool_size;
    if (team <= 1 || grain == 0 || n < grain * 2) return 1;
    const std::size_t max_chunks = n / grain;
    if (static_cast<std::size_t>(team) > max_chunks)
        team = static_cast<unsigned>(max_chunks);
    return team;
}

/// parallel_for on `pool`; see thread_pool::parallel_for.
template <typename Pool, typename Body>
void chunked_for(Pool& pool, std::size_t n, std::size_t grain, unsigned max_threads,
                 Body&& body) {
    if (n == 0) return;
    const unsigned team = team_for(n, grain, max_threads, pool.size());
    if (team <= 1) { body(std::size_t{0}, n); return; }
    const std::size_t chunk = (n + team - 1) / team;
    pool.run(team, [&](unsigned tid) {
        const std::size_t b = static_cast<std::size_t>(tid) * chunk;
        if (b >= n) return;
        body(b, (n < b + chunk) ? n : b + chunk);
    });
}

/// parallel_reduce on `pool`; see thread_pool::parallel_reduce.
template <typename T, typename Pool, typename MapFn>
T chunked_reduce(Pool& pool, std::size_t n, std::size_t grain, unsigned max_threads,
                 MapFn&& map) {
    if (n == 0) return T{};
    const unsigned team = team_for(n, grain, max_threads, pool.size());
    if (team <= 1) return map(std::size_t{0}, n);
    const std::size_t chunk = (n + team - 1) / team;
    std::vector<T> partials(team, T{});
    pool.run(team, [&](unsigned tid) {
        const std::size_t b = static_cast<std::size_t>(tid) * chunk;
        if (b >= n) return;
        partials[tid] = map(b, (n < b + chunk) ? n : b + chunk);
    });
    T acc = T{};
    // Combine with operator+ only (not +=), honoring the documented contract
    // so plus-only result types work. Deterministic tid order.
    for (unsigned t = 0; t < team; ++t) acc = acc + partials[t];
    return acc;
}

/// parallel_accumulate on `pool`; see thread_pool::parallel_accumulate.
template <typename Acc, typename Pool, typename InitFn, typename MapFn, typename CombineFn>
Acc chunked_accumulate(Pool& pool, std::size_t n, std::size_t grain, unsigned max_threads,
                       InitFn&& init, MapFn&& map, CombineFn&& combine) {
    const unsigned team = team_for(n, grain, max_threads, pool.size());
    if (team <= 1) {
        Acc acc = init();
        map(acc, std::size_t{0}, n);
        return acc;
    }
    const std::size_t chunk = (n + team - 1) / team;
    // Each partial on its own cache line: map() updates its partial for the
    // whole chunk, and contiguous partials shared lines between threads --
    // 1.1-1.4x slower at 4 threads in a memory-bound loop (issue 876). 128
    // bytes covers the 128-byte lines of Apple silicon and x86's adjacent-line
    // prefetch. alignas(Acc) keeps a stricter alignment of Acc's own: a
    // wrapper less aligned than its member is ill-formed.
    struct alignas(128) alignas(Acc) padded {
        Acc v;
    };
    std::vector<padded> partials;
    partials.reserve(team);
    for (unsigned t = 0; t < team; ++t) partials.push_back(padded{init()});
    pool.run(team, [&](unsigned tid) {
        const std::size_t b = static_cast<std::size_t>(tid) * chunk;
        if (b >= n) return;
        map(partials[tid].v, b, (n < b + chunk) ? n : b + chunk);
    });
    for (unsigned t = 1; t < team; ++t) combine(partials[0].v, partials[t].v);
    return std::move(partials[0].v);
}

/// One spin-wait iteration: a pause hint to the core, nothing else.
inline void cpu_relax() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(_MSC_VER) && defined(_M_ARM64)
    __yield();
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
}

/// One iteration of a spin wait: a pause, and every 64th iteration a yield,
/// so a thread the scheduler has queued on this core behind the spinner runs
/// within a few microseconds instead of after the whole spin.
inline void spin_step(unsigned i) noexcept {
#if MTL5_HAS_THREADS
    if ((i & 63u) == 63u) std::this_thread::yield();
    else cpu_relax();
#else
    (void)i;
    cpu_relax();   // no threads: nothing to yield to (MTL5_HAS_THREADS)
#endif
}

} // namespace detail

#if !MTL5_HAS_THREADS

/// The pool without threads (MTL5_HAS_THREADS is 0, <mtl/detail/threads.hpp>):
/// thread_pool's interface and contract with size() always 1. run() and the
/// chunked loops take the threaded pool's serial fast path, so every region
/// runs on the caller, in tid order, and a kernel's result is its one-thread
/// result. Nothing here allocates or synchronizes.
class thread_pool {
public:
    /// A pool of one, whatever `n` asks for: there are no threads to start.
    explicit thread_pool(unsigned /*n*/) noexcept {}

    /// Process-wide pool.
    static thread_pool& instance() {
        static thread_pool pool(detail::claim_pool_size());
        return pool;
    }

    /// Total logical workers: the caller alone.
    unsigned size() const noexcept { return 1; }

    /// No worker ever waits, so nothing spins.
    static constexpr unsigned spin_us = 0;

    /// Run task(tid) for tid in [0, count), count clamped to size(): task(0)
    /// once, on the caller, when count >= 1. As in the threaded pool's serial
    /// fast path, the region state (detail::in_region()) is left as it was.
    template <typename Fn>
    void run(unsigned count, Fn&& fn) {
        if (count != 0) fn(0u);
    }

    template <typename Body>
    void parallel_for(std::size_t n, std::size_t grain, Body&& body) {
        parallel_for(n, grain, 0u, std::forward<Body>(body));
    }

    template <typename Body>
    void parallel_for(std::size_t n, std::size_t grain, unsigned max_threads, Body&& body) {
        detail::chunked_for(*this, n, grain, max_threads, std::forward<Body>(body));
    }

    template <typename T, typename MapFn>
    T parallel_reduce(std::size_t n, std::size_t grain, MapFn&& map) {
        return parallel_reduce<T>(n, grain, 0u, std::forward<MapFn>(map));
    }

    template <typename T, typename MapFn>
    T parallel_reduce(std::size_t n, std::size_t grain, unsigned max_threads, MapFn&& map) {
        return detail::chunked_reduce<T>(*this, n, grain, max_threads, std::forward<MapFn>(map));
    }

    template <typename Acc, typename InitFn, typename MapFn, typename CombineFn>
    Acc parallel_accumulate(std::size_t n, std::size_t grain,
                            InitFn&& init, MapFn&& map, CombineFn&& combine) {
        return parallel_accumulate<Acc>(n, grain, 0u, std::forward<InitFn>(init),
                                        std::forward<MapFn>(map),
                                        std::forward<CombineFn>(combine));
    }

    template <typename Acc, typename InitFn, typename MapFn, typename CombineFn>
    Acc parallel_accumulate(std::size_t n, std::size_t grain, unsigned max_threads,
                            InitFn&& init, MapFn&& map, CombineFn&& combine) {
        return detail::chunked_accumulate<Acc>(*this, n, grain, max_threads,
                                               std::forward<InitFn>(init),
                                               std::forward<MapFn>(map),
                                               std::forward<CombineFn>(combine));
    }

    thread_pool(const thread_pool&) = delete;
    thread_pool& operator=(const thread_pool&) = delete;
};

#else // MTL5_HAS_THREADS

class thread_pool {
public:
    /// Construct a pool with `n` total logical workers (n-1 background threads +
    /// the caller). n < 1 is treated as 1 (serial).
    ///
    /// If a worker can't be created, the constructor stops and joins the
    /// workers it started and rethrows the std::system_error. It used to
    /// unwind with them still waiting on wake_, which was destroyed before
    /// workers_: pthread_cond_destroy blocked, and the process hung
    /// (thread_pool(2000) under ulimit -v 400000, issue 876). n is not capped:
    /// a pool may deliberately hold more threads than cores.
    explicit thread_pool(unsigned n) : n_(n < 1 ? 1 : n) {
        workers_.reserve(n_ > 0 ? n_ - 1 : 0);
#if MTL5_HAS_EXCEPTIONS
        try {
            for (unsigned i = 1; i < n_; ++i)
                workers_.emplace_back([this, i] { worker_loop(i); });
        } catch (...) {
            shutdown();   // a joinable std::thread left behind would terminate
            throw;
        }
#else
        for (unsigned i = 1; i < n_; ++i)            // a failed spawn aborts (#652)
            workers_.emplace_back([this, i] { worker_loop(i); });
#endif
    }

    /// Process-wide pool, sized on first use (see configure()).
    static thread_pool& instance() {
#if defined(MTL5_SHARED_POOL)
        static thread_pool& pool = detail::shared_pool_v2();
#else
        static thread_pool pool(detail::claim_pool_size());
#endif
        return pool;
    }

    /// Total logical workers, including the calling thread (>= 1).
    unsigned size() const noexcept { return n_; }

    /// How long a waiting thread spins before it sleeps on the condition
    /// variable, in microseconds (#805): a worker waiting for the next region,
    /// and the caller waiting for the region's last tid. It has to cover the
    /// serial work a kernel does between regions: on the Ventuno Q at 4
    /// threads, 50 us left LU at 76 ms (22 ms on one thread), 200 us fixed LU,
    /// and QR, LQ and Hessenberg needed 1000 us, which made them 1.5-1.6x
    /// faster than one thread where they had been 1.5-2.2x slower. 3000 us
    /// gained nothing more. The cost is up to spin_us of a core per worker
    /// after a burst of regions ends. A region that starts or finishes after
    /// the spin costs what it did before: one condition-variable wake.
    static constexpr unsigned spin_us = MTL5_THREAD_POOL_SPIN_US;

    /// Run task(tid) for tid in [0, count); see the contract at the top of this
    /// header. Does not allocate.
    template <typename Fn>
    void run(unsigned count, Fn&& fn) {
        // A function name deduces Fn as a function reference, which has no
        // object address to type-erase; run it through a pointer object.
        if constexpr (std::is_function_v<std::remove_reference_t<Fn>>) {
            auto* fp = std::addressof(fn);
            run_impl(count, fp);
        } else {
            run_impl(count, fn);
        }
    }

    /// Partition [0, n) into contiguous chunks across the pool and run
    /// body(begin, end) per chunk. Runs serially (a single body(0, n)) when the
    /// pool is serial or n is too small to amortize the handoff; otherwise caps
    /// the team so each chunk holds >= `grain` iteration units. Contiguous,
    /// deterministic chunking -> element-wise callers stay bit-identical across
    /// thread counts (each output element is produced by exactly one chunk).
    /// Does not allocate.
    template <typename Body>
    void parallel_for(std::size_t n, std::size_t grain, Body&& body) {
        parallel_for(n, grain, 0u, std::forward<Body>(body));
    }

    /// parallel_for with the team capped at `max_threads` (0: no cap, the whole
    /// pool), for a caller that runs at a thread count of its own below size().
    template <typename Body>
    void parallel_for(std::size_t n, std::size_t grain, unsigned max_threads, Body&& body) {
        detail::chunked_for(*this, n, grain, max_threads, std::forward<Body>(body));
    }

    /// Reduce over [0, n): map(begin, end) returns a partial T; partials are
    /// combined with operator+ in chunk (tid) order. Runs serially (a single
    /// map(0, n)) when the pool is serial or n is below the grain.
    ///
    /// Deterministic for a fixed thread count, but NOT bit-identical to the
    /// serial reduction -- chunking changes the summation grouping/associativity.
    /// Callers that need serial-exact results must not rely on this.
    ///
    /// Allocates: a threaded call holds its partials in a std::vector<T>.
    template <typename T, typename MapFn>
    T parallel_reduce(std::size_t n, std::size_t grain, MapFn&& map) {
        return parallel_reduce<T>(n, grain, 0u, std::forward<MapFn>(map));
    }

    /// parallel_reduce with the team capped at `max_threads` (0: no cap). The
    /// result depends on the team, so it is deterministic for a fixed cap.
    template <typename T, typename MapFn>
    T parallel_reduce(std::size_t n, std::size_t grain, unsigned max_threads, MapFn&& map) {
        return detail::chunked_reduce<T>(*this, n, grain, max_threads, std::forward<MapFn>(map));
    }

    /// Reduce over [0, n) into accumulator partials that are combined by the
    /// caller's `combine`, not by `+` on a result type (#582).
    ///
    /// `init()` returns an empty accumulator; `map(acc, begin, end)` adds one
    /// chunk's terms to it; `combine(into, from)` folds a partial into another.
    /// The chunking is parallel_for's: contiguous, deterministic, capped so each
    /// chunk holds >= `grain` units. Partials are folded in tid order, starting
    /// from tid 0's.
    ///
    /// Serially (one thread, or n too small to split) this is exactly
    /// `acc = init(); map(acc, 0, n);`, so a caller's single-threaded result is
    /// unchanged. Threaded, the result equals the serial one whenever `combine`
    /// and `map` are exact -- a super-accumulator such as a quire -- whatever
    /// the thread count. For a rounding accumulator it is deterministic for a
    /// fixed thread count but regrouped, as parallel_reduce is.
    ///
    /// Allocates: a threaded call holds its partials in a std::vector<Acc>.
    template <typename Acc, typename InitFn, typename MapFn, typename CombineFn>
    Acc parallel_accumulate(std::size_t n, std::size_t grain,
                            InitFn&& init, MapFn&& map, CombineFn&& combine) {
        return parallel_accumulate<Acc>(n, grain, 0u, std::forward<InitFn>(init),
                                        std::forward<MapFn>(map),
                                        std::forward<CombineFn>(combine));
    }

    /// parallel_accumulate with the team capped at `max_threads` (0: no cap).
    template <typename Acc, typename InitFn, typename MapFn, typename CombineFn>
    Acc parallel_accumulate(std::size_t n, std::size_t grain, unsigned max_threads,
                            InitFn&& init, MapFn&& map, CombineFn&& combine) {
        return detail::chunked_accumulate<Acc>(*this, n, grain, max_threads,
                                               std::forward<InitFn>(init),
                                               std::forward<MapFn>(map),
                                               std::forward<CombineFn>(combine));
    }

    thread_pool(const thread_pool&) = delete;
    thread_pool& operator=(const thread_pool&) = delete;

    ~thread_pool() { shutdown(); }

private:
    /// Stop and join the workers started so far.
    void shutdown() noexcept {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            ++generation_;
        }
        wake_.notify_all();
        for (auto& w : workers_) if (w.joinable()) w.join();
    }

    /// Spin until done() or spin_us have passed; true if done() became true.
    /// The clock is read only every 64th iteration, the one that yields.
    template <typename Pred>
    static bool spin_until(Pred done) {
        if constexpr (spin_us == 0) return done();  // 0: sleep at once, no spin
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us);
        for (unsigned i = 0;; ++i) {
            if (done()) return true;
            if ((i & 63u) == 63u && std::chrono::steady_clock::now() >= deadline) return false;
            detail::spin_step(i);
        }
    }

    /// run()'s body, for a task that is an object (a lambda, a functor or a
    /// function pointer).
    template <typename F>
    void run_impl(unsigned count, F& fn) {
        if (count == 0) return;
        if (count > n_) count = n_;
        if (n_ <= 1 || count <= 1) {                 // serial fast path
            for (unsigned t = 0; t < count; ++t) fn(t);
            return;
        }

        std::unique_lock<std::mutex> lk(mtx_);
        if (busy_) {                                  // no nesting: run serially
            lk.unlock();
            detail::region_scope in_region;
            for (unsigned t = 0; t < count; ++t) fn(t);
            return;
        }
        busy_ = true;
        worker_exc_ = nullptr;
        // The task is a pointer to fn plus a trampoline, not a copy of fn: run()
        // does not return until every tid has completed, so fn outlives every
        // call, and nothing is allocated however large fn's captures are.
        ctx_ = const_cast<void*>(static_cast<const void*>(std::addressof(fn)));
        call_ = [](void* ctx, unsigned tid) { (*static_cast<F*>(ctx))(tid); };
        active_ = count;
        remaining_ = count - 1;                       // workers 1..count-1
        ++generation_;
        lk.unlock();
        wake_.notify_all();

#if MTL5_HAS_EXCEPTIONS
        std::exception_ptr caller_exc;
        try {
            detail::region_scope in_region;
            fn(0);
        } catch (...) { caller_exc = std::current_exception(); }
#else
        {
            detail::region_scope in_region;
            fn(0);
        }
#endif

        spin_until([&] { return remaining_.load(std::memory_order_acquire) == 0; });
        lk.lock();
        done_.wait(lk, [&] { return remaining_ == 0; });
        ctx_ = nullptr;
        call_ = nullptr;
        busy_ = false;
#if MTL5_HAS_EXCEPTIONS
        std::exception_ptr worker_exc = worker_exc_;
        lk.unlock();

        if (caller_exc) std::rethrow_exception(caller_exc);
        if (worker_exc) std::rethrow_exception(worker_exc);
#else
        lk.unlock();
#endif
    }

    void worker_loop(unsigned tid) {
        // A worker runs nothing but region tids, so its state is set for good.
        detail::this_region_thread().state = detail::pool_worker;
        std::unique_lock<std::mutex> lk(mtx_);
        // Workers are created at generation_ == 0 (which only ever increments),
        // so start "behind" 0: a region dispatched before this worker reached the
        // wait (a startup race) is still observed as generation_ != seen.
        std::uint64_t seen = 0;
        for (;;) {
            // Spin for the next region before sleeping (#805). The stop path
            // bumps generation_ too, so this sees it. Everything the region
            // needs is still read under the lock below.
            lk.unlock();
            spin_until([&] { return generation_.load(std::memory_order_acquire) != seen; });
            lk.lock();
            wake_.wait(lk, [&] { return generation_ != seen || stop_; });
            if (stop_) return;
            seen = generation_;
            if (tid < active_ && call_) {
                void* ctx = ctx_;             // the caller's fn, by address
                void (*call)(void*, unsigned) = call_;
                lk.unlock();
#if MTL5_HAS_EXCEPTIONS
                try { call(ctx, tid); }
                catch (...) {
                    lk.lock();
                    if (!worker_exc_) worker_exc_ = std::current_exception();
                    lk.unlock();
                }
#else
                call(ctx, tid);
#endif
                lk.lock();
                if (--remaining_ == 0) { lk.unlock(); done_.notify_one(); lk.lock(); }
            }
            // tid >= active_: not part of this region; wait for the next one.
        }
    }

    const unsigned n_;
    std::vector<std::thread> workers_;

    std::mutex mtx_;
    std::condition_variable wake_;   // workers wait for a new region
    std::condition_variable done_;   // caller waits for the region to finish
    void* ctx_ = nullptr;            // the region's callable, by address
    void (*call_)(void*, unsigned) = nullptr;  // invokes *ctx_ for one tid
    unsigned active_ = 0;            // tids [0, active_) participate this region
    // Written only under mtx_, so the condition variables' predicates see them
    // as before; atomic so the spins can read them without the lock.
    std::atomic<unsigned> remaining_{0};        // worker tids still running this region
    std::atomic<std::uint64_t> generation_{0};  // bumped to start a region (or to stop)
    bool busy_ = false;             // a region is in progress
    bool stop_ = false;
    std::exception_ptr worker_exc_;
};

#endif // MTL5_HAS_THREADS

#if !defined(MTL5_POOL_SPIN)
// The selection is part of the name, as the shared mode is: a module that
// defines MTL5_POOL_SPIN and one that does not cannot have their pool()
// merged. Under MTL5_POOL_SPIN, <mtl/parallel/spin_pool.hpp> defines them.
inline namespace pool_select_thread {

/// The pool type MTL5's kernels run on: thread_pool, or spin_pool under
/// MTL5_POOL_SPIN.
using default_pool = thread_pool;

/// The process-wide pool that MTL5's kernels run on.
inline default_pool& pool() { return thread_pool::instance(); }

} // inline namespace pool_select_thread
#endif

/// Size the process-wide pool from code, instead of MTL5_NUM_THREADS.
///
/// Takes effect only before the pool's first use: the first pool() call, or
/// the first MTL5 kernel that runs threaded. `threads` is clamped to the
/// hardware concurrency, as MTL5_NUM_THREADS is, and overrides it. Returns
/// true if the pool will have that size; false, changing nothing, if the pool
/// already exists or `threads` is 0. pool().size() is the size actually in use.
inline bool configure(unsigned threads) {
    if (threads == 0) return false;
    detail::pool_config& c = detail::config();
#if MTL5_HAS_THREADS
    std::lock_guard<std::mutex> lk(c.mtx);
#endif
    if (c.created) return false;
    c.requested = detail::clamp_pool_threads(threads);
    return true;
}

} // inline namespace pool_shared / pool_local (_noexc)
} // namespace mtl::parallel

#if defined(MTL5_POOL_SPIN)
#  include <mtl/parallel/spin_pool.hpp>
#endif
