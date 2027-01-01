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
#include <string>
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

/// Submits to s a command buffer that waits on a timeline semaphore, which a
/// thread signals once open is true; skips where the device has none. The thread reads open only until then, and the gate
/// outlives the stream's work, so it never reads a gone flag.
template <typename S>
void enqueue_gate(S& s, std::atomic<bool>& open) {
    void* gate = mtl5_vulkan_stream_hold(s.state());
    if (gate == nullptr && mtl5_vulkan_last_error_code() == 6)   // unsupported
        SKIP("no VK_KHR_timeline_semaphore for the test gate");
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

TEST_CASE("vulkan: work behind a gate does not run until the gate opens (#1136)", "[stream][1136][vulkan]") {
    using namespace stream_cases;
    stream_backend::require_device();
    // The other cases rely on the gate holding the stream's later work. A
    // small product takes well under 200 ms, so its result, in zero-filled
    // shared memory, is still zero then if the gate holds it. The result is
    // read through its mapping, which does not wait for the stream; ready()
    // would not do, since it also counts the gate's own submission.
    const hmat HA = filled(32, 32, 111), HB = filled(32, 32, 112);
    const auto A = copy_to<dev>(HA), B = copy_to<dev>(HB);
    fmat<dev>  C1(32, 32);
    fmat<shrd> C2(32, 32);
    mult(A, B, C1);
    const volatile float* c2 = rt::address(C2.data());
    REQUIRE(c2 != nullptr);
    const auto written = [c2] {
        std::size_t n = 0;
        for (std::size_t i = 0; i < 32 * 32; ++i) n += c2[i] != 0.0f ? 1 : 0;
        return n;
    };
    strm s;
    {
        gate held(s);
        mult(A, B, C2, s);
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        CHECK(written() == 0);
        CHECK_FALSE(s.ready());
        CHECK_FALSE(held.fired());
        held.open();
        s.wait();
    }
    CHECK(s.ready());
    check_same(to_host(C2), to_host(C1), 0.0);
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

TEST_CASE("vulkan: a stream's wait inside its own scope frees what waited for it (#1136)", "[stream][1136][vulkan]") {
    using namespace stream_cases;
    stream_backend::require_device();
    // An upload in the scope leaves its staging buffer to the stream's wait.
    // A wait made inside the scope frees it, rather than deferring it again.
    fmat<dev>         D(32, 32);
    const hmat        H = filled(32, 32, 101);
    const auto        d = D.data();
    strm              s;
    const std::size_t live = mtl5_vulkan_live_allocations();
    {
        const strm::scope on(s);
        REQUIRE(mtl5_vulkan_copy_to_buffer(d.object, d.offset, &H(0, 0), 32 * 32 * sizeof(float)) == 0);
        CHECK(s.pending_frees() == 1);
        CHECK(mtl5_vulkan_live_allocations() == live + 1);
        s.wait();
        CHECK(s.pending_frees() == 0);
        CHECK(mtl5_vulkan_live_allocations() == live);
    }
    check_same(to_host(D), H, 0.0);
}

TEST_CASE("vulkan: profiling a stream whose submission failed reports the failure (#1136)", "[stream][1136][vulkan]") {
    using namespace stream_cases;
    stream_backend::require_device();
    if (mtl5_vulkan_profile_supported() == 0) SKIP("the queue cannot write timestamps");
    // The submission at the end of the call fails (fault site 4), so the
    // timestamps it would write never are: wait() reports the failure, and
    // neither waits for those queries nor counts the dispatch that never ran.
    using prof = mtl::runtime::vulkan_profile;
    const auto softmaxes = [] {
        std::size_t n = 0;
        const prof  p = prof::read();
        for (int ph = 0; ph < prof::phases; ++ph) n += p.dispatches[ph][prof::srowsoftmax];
        return n;
    };
    const auto X = copy_to<dev>(filled(16, 16, 111));
    fmat<dev>  Y(16, 16);
    strm       s;
    row_softmax(X, Y, s);
    s.wait();   // the kernel compiled, the stream's first command buffers made
    REQUIRE(mtl5_vulkan_profile(1) == 0);
    struct profiling_off {
        ~profiling_off() { mtl5_vulkan_profile(0); }
    } const off;
    const std::size_t before = softmaxes();
    mtl5_vulkan_inject_fault(4);
    row_softmax(X, Y, s);
    std::string what;
    try {
        s.wait();
    } catch (const std::runtime_error& e) {
        what = e.what();
    }
    mtl5_vulkan_inject_fault(0);
    INFO("wait() threw: " << what);
    // The submission's own failure, VK_ERROR_UNKNOWN as fault site 4 makes
    // it; reading the unwritten queries instead gave VK_NOT_READY on lavapipe.
    CHECK(what.find("VkResult -13") != std::string::npos);
    CHECK(softmaxes() == before);
    row_softmax(X, Y, s);   // the stream works again, and is timed
    CHECK_NOTHROW(s.wait());
    CHECK(softmaxes() == before + 1);
}

TEST_CASE("vulkan: a product on a stream is not split along its inner index (#1222)", "[stream][1222][vulkan]") {
    using namespace stream_cases;
    stream_backend::require_device();
    // The split's scratch is the context's, reused by the next call, so work
    // that runs later, on a stream, takes the whole product.
    const std::size_t workgroups = mtl5_vulkan_set_split_k(8), steps = mtl5_vulkan_set_split_min_steps(64);
    struct restore {
        std::size_t w, s;
        ~restore() {
            mtl5_vulkan_set_split_k(w);
            mtl5_vulkan_set_split_min_steps(s);
        }
    } guard{workgroups, steps};
    const hmat HA = filled(128, 256, 121), HB = filled(256, 128, 122);
    const auto A = copy_to<dev>(HA), B = copy_to<dev>(HB);
    fmat<dev>  C1(128, 128), C2(128, 128);
    std::size_t before = mtl5_vulkan_sgemm_split_runs();
    mult(A, B, C1);
    CHECK(mtl5_vulkan_sgemm_split_runs() - before == 1);
    before = mtl5_vulkan_sgemm_split_runs();
    strm s;
    mult(A, B, C2, s);
    s.wait();
    CHECK(mtl5_vulkan_sgemm_split_runs() == before);
    check_same(to_host(C2), to_host(C1), 1e-4);
}
