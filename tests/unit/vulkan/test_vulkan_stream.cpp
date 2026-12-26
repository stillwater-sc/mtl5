// MTL5 -- device streams on Vulkan (#1136)
//
// The shared stream cases (tests/unit/device/stream_cases.hpp) on a Vulkan
// stream. The test skips itself without a Vulkan device, unless
// MTL5_REQUIRE_VULKAN is set.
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
#include <mtl/interface/vulkan.hpp>

namespace stream_backend {
using rt = mtl::runtime::vulkan;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_VULKAN") != nullptr)
        FAIL("MTL5_REQUIRE_VULKAN is set, but Vulkan is not available: " << rt::init_error());
    SKIP("no Vulkan device: " << rt::init_error());
}

/// Submits to s a command buffer that waits on an event, which a thread sets
/// once open is true. The thread reads open only until then, and the gate
/// outlives the stream's work, so it never reads a gone flag.
template <typename S>
void enqueue_gate(S& s, std::atomic<bool>& open) {
    void* gate = mtl5_vulkan_stream_hold(s.state());
    if (gate == nullptr) rt::check(mtl5_vulkan_last_error_code() != 0 ? mtl5_vulkan_last_error_code() : 5);
    try {
        std::thread([gate, &open] {
            while (!open.load()) std::this_thread::yield();
            mtl5_vulkan_stream_release(gate);
        }).detach();
    } catch (...) {   // no thread to open it: release the stream now
        mtl5_vulkan_stream_release(gate);
        throw;
    }
}

/// The commands enqueue() records on s. Vulkan has no stream capture: a
/// submission made outside any stream meanwhile, which a call that ignored
/// the stream would make, throws instead.
template <typename S, typename F>
std::size_t captured_nodes(S& s, F&& enqueue) {
    const std::size_t off = mtl5_vulkan_off_stream_submissions(), before = s.commands();
    enqueue();
    if (mtl5_vulkan_off_stream_submissions() != off) throw std::runtime_error("work was submitted off the stream");
    return s.commands() - before;
}

/// The backend has one queue, which every stream shares, so a stream's work
/// runs after work submitted before it on another stream.
template <typename S>
bool isolated_frees(const S&) { return false; }
/// Host memory: an operand there keeps a product on the host.
using host_path_space = mtl::memory_space::host;
/// An upload is staged at the call and copied on the stream.
inline constexpr bool uploads_enqueue = true;
} // namespace stream_backend

#define STREAM_TAG "[vulkan]"
#include "../device/stream_cases.hpp"

TEST_CASE("vulkan: a temporary freed on a stream is freed by its wait (#1136)", "[stream][1136][vulkan]") {
    using namespace stream_cases;
    stream_backend::require_device();
    // C = C * B goes through a temporary. Its free during the call waits for
    // wait(): the recorded product that uses it has not even been submitted.
    const hmat HA = filled(64, 64, 81), HB = filled(64, 64, 82);
    const auto B  = copy_to<dev>(HB);
    auto       C1 = copy_to<dev>(HA);
    auto       C2 = copy_to<dev>(HA);
    mult(C1, B, C1);
    strm s;
    mult(C2, B, C2, s);
    CHECK(s.pending_frees() >= 1);
    s.wait();
    CHECK(s.pending_frees() == 0);
    check_same(to_host(C2), to_host(C1), 1e-5);
}

TEST_CASE("vulkan: a factorization inside a stream's scope waits for the stream first (#1136)",
          "[stream][1136][vulkan]") {
    using namespace stream_cases;
    stream_backend::require_device();
    // No stream overload factors, but a factorization called inside a
    // stream's scope reads its pivots and diagonal on the host, so it waits
    // for the stream first. Behind a gate that a thread opens 200 ms on, the
    // scope records a copy of the matrix into F2, which is not submitted until
    // the scope ends, then factors F2: the factorization's own submissions
    // must come after the copy. The C functions are called directly, where no
    // host fallback could hide a read made too early, and the results are
    // those the factorization gives outside a stream.
    const std::size_t m = 64;
    const hmat        H = filled(m, m, 91);
    auto              F1 = copy_to<shrd>(H);
    fmat<shrd>        F2(m, m);   // zeros until the copy
    const auto        S  = copy_to<shrd>(H);
    const auto        h1 = F1.data();
    const auto        h2 = F2.data();
    const auto        hs = S.data();
    std::vector<std::uint32_t> p1(m), p2(m);
    std::vector<float>         d1(m), d2(m, -1.0f);
    int                        st1 = -1, st2 = -1;
    REQUIRE(mtl5_vulkan_sgetrf(0, m, h1.object, h1.offset, p1.data(), d1.data(), &st1) == 0);
    strm s;
    int  rc = -1;
    {
        gate        held(s);
        std::thread opener([&held] {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            held.open();
        });
        try {
            const strm::scope on(s);
            rc = mtl5_vulkan_copy_buffer(h2.object, h2.offset, hs.object, hs.offset, m * m * sizeof(float));
            if (rc == 0) rc = mtl5_vulkan_sgetrf(0, m, h2.object, h2.offset, p2.data(), d2.data(), &st2);
        } catch (...) {   // a joinable thread may not be destroyed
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
    check_same(to_host(F2), to_host(F1), 0.0);
}
