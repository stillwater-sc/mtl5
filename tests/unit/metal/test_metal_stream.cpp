// MTL5 -- device streams on Metal (#1136)
//
// The shared stream cases (tests/unit/device/stream_cases.hpp) on a Metal
// stream. The test skips itself without a Metal device, unless
// MTL5_REQUIRE_METAL is set.
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/metal.hpp>

namespace stream_backend {
using rt = mtl::runtime::metal;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_METAL") != nullptr) FAIL("MTL5_REQUIRE_METAL is set, but no Metal device with MPS support");
    SKIP("no Metal device with MPS support");
}

/// Commits to s a command buffer that waits on a shared event, which a
/// thread signals once open is true. The thread reads open only until then,
/// and the gate outlives the stream's work, so it never reads a gone flag.
template <typename S>
void enqueue_gate(S& s, std::atomic<bool>& open) {
    void* gate = mtl5_metal_stream_hold(s.state());
    if (gate == nullptr) rt::check(5);
    try {
        std::thread([gate, &open] {
            while (!open.load()) std::this_thread::yield();
            mtl5_metal_stream_release(gate);
        }).detach();
    } catch (...) {   // no thread to open it: release the stream now
        mtl5_metal_stream_release(gate);
        throw;
    }
}

/// The command buffers enqueue() commits to s. Metal has no stream capture:
/// a command buffer committed to the shared queue meanwhile, which a call
/// that ignored the stream would commit, throws instead.
template <typename S, typename F>
std::size_t captured_nodes(S& s, F&& enqueue) {
    const std::size_t shared = mtl5_metal_shared_commits(), before = s.commits();
    enqueue();
    if (mtl5_metal_shared_commits() != shared) throw std::runtime_error("work went to the shared queue");
    return s.commits() - before;
}

/// A command buffer keeps the buffers it uses, so no free waits for wait(),
/// let alone for another stream.
template <typename S>
bool isolated_frees(const S&) { return true; }
/// Host memory: Metal allocates no pinned memory, and a product with an
/// operand in host memory runs on the host.
using host_path_space = mtl::memory_space::host;
/// An upload is staged at the call and blitted on the stream.
inline constexpr bool uploads_enqueue = true;
} // namespace stream_backend

#define STREAM_TAG "[metal]"
#include "../device/stream_cases.hpp"

TEST_CASE("metal: a factorization inside a stream's scope waits for the stream first (#1136)",
          "[stream][1136][metal]") {
    using namespace stream_cases;
    stream_backend::require_device();
    // No stream overload factors, but a factorization called inside a
    // stream's scope reads its pivots and diagonal on the host: behind a gate
    // that a thread opens 200 ms on, it waits for its command buffers. Read
    // before the GPU wrote it, the diagonal is a new buffer's zeros, which
    // factor_or_fall_back takes for a failed pivot and refactors on the host,
    // so this checks the result, not which of the two paths gave it.
    const hmat H = filled(64, 64, 73);
    auto       ref = H;
    std::vector<std::size_t> ref_piv;
    REQUIRE(lu_factor(ref, ref_piv) == 0);
    auto A = copy_to<shrd>(H);
    std::vector<std::size_t> piv;
    strm s;
    int  info = -1;
    {
        gate        held(s);
        std::thread opener([&held] {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            held.open();
        });
        try {
            const strm::scope on(s);
            info = lu_factor(A, piv);
        } catch (...) {   // a joinable thread may not be destroyed
            opener.join();
            throw;
        }
        opener.join();
        CHECK_FALSE(held.fired());
    }
    s.wait();
    CHECK(info == 0);
    CHECK(piv == ref_piv);

    // The C function itself, where no host fallback hides a diagonal read
    // too early: inside the scope, behind the gate, its pivots and diagonal
    // are those it returns outside a stream.
    const std::size_t m = 64;
    auto              F1 = copy_to<shrd>(H), F2 = copy_to<shrd>(H);
    const auto        h1 = F1.data();
    const auto        h2 = F2.data();
    const auto        S  = copy_to<shrd>(H);
    const auto        hsrc = S.data();
    std::vector<std::uint32_t> p1(m), p2(m);
    std::vector<float>         d1(m), d2(m, -1.0f);
    int                        st1 = -1, st2 = -1;
    REQUIRE(mtl5_metal_sgetrf(0, m, hsrc.object, hsrc.offset, h1.object, h1.offset, p1.data(), d1.data(), &st1) == 0);
    int rc = -1;
    {
        gate        held(s);
        std::thread opener([&held] {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            held.open();
        });
        try {
            const strm::scope on(s);
            rc = mtl5_metal_sgetrf(0, m, hsrc.object, hsrc.offset, h2.object, h2.offset, p2.data(), d2.data(), &st2);
        } catch (...) {
            opener.join();
            throw;
        }
        opener.join();
        CHECK_FALSE(held.fired());
    }
    s.wait();
    CHECK(rc == 0);
    CHECK(st2 == st1);
    CHECK(p2 == p1);
    CHECK(d2 == d1);
}
