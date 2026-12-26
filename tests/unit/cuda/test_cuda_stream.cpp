// Device operations on a CUDA stream (#1136): mtl::device::stream<runtime::cuda>
// and the stream overloads of <mtl/device/stream.hpp>, in the shared cases of
// tests/unit/device/stream_cases.hpp. Each test skips itself without a
// CUDA device, unless MTL5_REQUIRE_CUDA is set. An error in a stream's work
// is tested in test_cuda_stream_error.cpp, apart, because it leaves the
// process's CUDA context unusable.
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/cuda.hpp>

namespace stream_backend {
using rt = mtl::runtime::cuda;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_CUDA") != nullptr) FAIL("MTL5_REQUIRE_CUDA is set, but no CUDA device");
    SKIP("no CUDA device");
}
using native_stream = cudaStream_t;

inline void CUDART_CB hold(void* gate) {
    auto& open = *static_cast<std::atomic<bool>*>(gate);
    while (!open.load()) std::this_thread::yield();
}
/// Enqueues on s a host function that holds the stream until open is true.
inline void enqueue_gate(native_stream s, std::atomic<bool>& open) {
    rt::check(cudaLaunchHostFunc(s, &hold, &open), "cudaLaunchHostFunc");
}

/// The number of graph nodes that enqueue() puts on s, captured rather than
/// run. Work that goes to the legacy default stream instead fails the capture,
/// which throws.
template <typename F>
std::size_t captured_nodes(native_stream s, F&& enqueue) {
    rt::check(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed), "cudaStreamBeginCapture");
    try {
        enqueue();
    } catch (...) {
        cudaGraph_t g = nullptr;
        (void)cudaStreamEndCapture(s, &g);
        if (g != nullptr) (void)cudaGraphDestroy(g);
        throw;
    }
    cudaGraph_t g = nullptr;
    rt::check(cudaStreamEndCapture(s, &g), "cudaStreamEndCapture");
    std::size_t n = 0;
    const cudaError_t rc = cudaGraphGetNodes(g, nullptr, &n);
    (void)cudaGraphDestroy(g);
    rt::check(rc, "cudaGraphGetNodes");
    return n;
}
} // namespace stream_backend

#define STREAM_TAG "[cuda]"
#include "../device/stream_cases.hpp"
