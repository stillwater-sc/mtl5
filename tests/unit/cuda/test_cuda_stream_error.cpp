// An error in a CUDA stream's work surfaces from wait() (#1136), not from
// the call that enqueued it. A host function holds the stream until the call
// has returned; then the work reads an address no allocation owns,
// which faults on the device and leaves the process's CUDA context unusable,
// so this test has an executable of its own. It skips itself without a
// CUDA device, unless MTL5_REQUIRE_CUDA is set.
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/cuda.hpp>

namespace {
using namespace mtl;
using rt  = runtime::cuda;
using dev = memory_space::device<rt>;
using fmat = mat::dense2D<float, mat::parameters<tag::row_major, ::mtl::detail::c_index, mat::non_fixed::dimensions,
                                                 tag::on_heap, std::size_t, dev>>;
// A host function on the stream that holds it until the test opens the gate:
// the work after it cannot run, or fail, before then.
void CUDART_CB hold(void* gate) {
    auto& open = *static_cast<std::atomic<bool>*>(gate);
    while (!open.load()) std::this_thread::yield();
}
} // namespace

TEST_CASE("an error in a stream's work throws from wait(), not from the call (#1136)", "[stream][1136][cuda]") {
    if (!rt::available()) {
        if (std::getenv("MTL5_REQUIRE_CUDA") != nullptr) FAIL("MTL5_REQUIRE_CUDA is set, but no CUDA device");
        SKIP("no CUDA device");
    }
    fmat C(64, 64), Y(64, 64);
    fmat bad(64, 64, reinterpret_cast<float*>(std::uintptr_t{0x1000}));   // a view of no allocation
    row_softmax(C, C);   // compiles the softmax kernel, so the stream's call only enqueues
    std::atomic<bool> open{false}, fired{false};   // made before the stream, so they outlive its wait
    device::stream<rt> s;
    // Opens the gate after 10 s, should the enqueue below wait for its work:
    // the test then fails, rather than hanging.
    std::thread watchdog([&] {
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!open.load() && std::chrono::steady_clock::now() < end)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (!open.load()) {   // fired first, so a call it releases sees it
            fired = true;
            open  = true;
        }
    });
    struct opener {   // opens the gate and ends the watchdog on every way out, before the stream waits
        std::atomic<bool>& gate;
        std::thread&       watchdog;
        ~opener() {
            gate = true;
            watchdog.join();
        }
    } release{open, watchdog};
    rt::check(cudaLaunchHostFunc(s.native_handle(), &hold, &open), "cudaLaunchHostFunc");
    CHECK_NOTHROW(row_softmax(bad, Y, s));   // enqueued behind the gate: it has not run
    CHECK_FALSE(fired.load());               // and the call returned with the gate shut
    open = true;
    CHECK_THROWS_AS(s.wait(), std::runtime_error);
}
