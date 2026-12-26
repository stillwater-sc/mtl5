// Device operations on a HIP stream (#1136): mtl::device::stream<runtime::hip>
// and the stream overloads of <mtl/device/stream.hpp>, in the shared cases of
// tests/unit/device/stream_cases.hpp. Each test skips itself without a
// HIP device, unless MTL5_REQUIRE_HIP is set. An error in a stream's work
// is tested in test_hip_stream_error.cpp, apart, because it leaves the
// process's HIP context unusable.
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/hip.hpp>

namespace stream_backend {
using rt = mtl::runtime::hip;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_HIP") != nullptr) FAIL("MTL5_REQUIRE_HIP is set, but no HIP device");
    SKIP("no HIP device");
}
using native_stream = hipStream_t;

inline void hold(void* gate) {
    auto& open = *static_cast<std::atomic<bool>*>(gate);
    while (!open.load()) std::this_thread::yield();
}
/// Enqueues on s a host function that holds the stream until open is true.
template <typename S>
void enqueue_gate(S& s, std::atomic<bool>& open) {
    rt::check(hipLaunchHostFunc(s.native_handle(), &hold, &open), "hipLaunchHostFunc");
}

/// The number of graph nodes that enqueue() puts on s, captured rather than
/// run. Work that goes to the null stream instead fails the capture,
/// which throws.
template <typename S, typename F>
std::size_t captured_nodes(S& stream, F&& enqueue) {
    const native_stream s = stream.native_handle();
    rt::check(hipStreamBeginCapture(s, hipStreamCaptureModeRelaxed), "hipStreamBeginCapture");
    try {
        enqueue();
    } catch (...) {
        hipGraph_t g = nullptr;
        (void)hipStreamEndCapture(s, &g);
        if (g != nullptr) (void)hipGraphDestroy(g);
        throw;
    }
    hipGraph_t g = nullptr;
    rt::check(hipStreamEndCapture(s, &g), "hipStreamEndCapture");
    std::size_t n = 0;
    const hipError_t rc = hipGraphGetNodes(g, nullptr, &n);
    (void)hipGraphDestroy(g);
    rt::check(rc, "hipGraphGetNodes");
    return n;
}
/// Whether freeing the stream's temporaries never waits for another stream:
/// with a stream-ordered pool, they are freed on the stream.
template <typename S>
bool isolated_frees(const S& s) { return s.stream_ordered_pool(); }
/// Pinned memory: a product with an operand there runs on the host.
using host_path_space = mtl::memory_space::pinned<rt>;
/// A copy from pageable memory may wait for the stream's earlier work.
inline constexpr bool uploads_enqueue = false;
} // namespace stream_backend

#define STREAM_TAG "[hip]"
#include "../device/stream_cases.hpp"
