// MTL5 -- Vulkan backend: a lost device (#1104)
//
// A device loss disables the backend for the rest of the process, so this
// test runs in an executable of its own: test_vulkan.cpp's cases would fail
// after it. Fault site 5 (mtl5_vulkan_inject_fault) makes the next queue
// submission report VK_ERROR_DEVICE_LOST without submitting.

#include <catch2/catch_test_macros.hpp>

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <thread>

#include <mtl/mtl.hpp>
#include <mtl/interface/vulkan.hpp>

using namespace mtl;
using vulkan = runtime::vulkan;

namespace {

using dev  = memory_space::device<vulkan>;
using shrd = memory_space::shared<vulkan>;

template <typename Space, typename Orientation = tag::row_major>
using mat_in = mat::dense2D<float, mat::parameters<Orientation, detail::c_index, mat::non_fixed::dimensions,
                                                   tag::on_heap, std::size_t, Space>>;

void require_vulkan() {
    if (vulkan::available()) return;
    if (std::getenv("MTL5_REQUIRE_VULKAN") != nullptr)
        FAIL("MTL5_REQUIRE_VULKAN is set, but Vulkan is not available: " << vulkan::init_error());
    SKIP("Vulkan is not available: " << vulkan::init_error());
}

} // namespace

TEST_CASE("vulkan: a lost device disables the backend, and says why (#1104)", "[vulkan][1104]") {
    require_vulkan();
    mat::dense2D<float> A(3, 3), B(3, 3);
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j) {
            A(i, j) = float(i + j);
            B(i, j) = float(i == j);
        }
    const auto dA = copy_to<dev>(A);
    const auto dB = copy_to<dev>(B);
    mat_in<dev> dC(3, 3);
    auto sA = copy_to<shrd>(A);
    // Before the loss: the product runs, and shared memory is addressed.
    mult(dA, dB, dC);
    CHECK(vulkan::address(sA.data()) != nullptr);

    // The loss comes from another thread while a stream's scope has work
    // recorded and not submitted. That work is never submitted now, so the
    // stream is ready: its wait() returns at once (#1136).
    device::stream<vulkan> s;
    {
        const device::stream<vulkan>::scope on(s);
        const auto hc = dC.data();
        const auto ha = dA.data();
        REQUIRE(mtl5_vulkan_copy_buffer(hc.object, hc.offset, ha.object, ha.offset, 9 * sizeof(float)) == 0);
        CHECK(mtl5_vulkan_stream_ready(s.state()) == 0);   // recorded, not submitted
        bool        threw = false;
        std::thread other([&] {
            mtl5_vulkan_inject_fault(5);
            try {
                mult(dA, dB, dC);
            } catch (const std::runtime_error&) {
                threw = true;
            }
        });
        other.join();
        CHECK(threw);
        CHECK(mtl5_vulkan_inject_fault(0) == 0);   // the fault was taken
        CHECK(mtl5_vulkan_stream_ready(s.state()) == 1);
    }
    CHECK(s.ready());

    // Lost for good: not available, with the reason, and every later call
    // refused rather than run.
    CHECK_FALSE(vulkan::available());
    const std::string why = vulkan::init_error();
    CAPTURE(why);
    CHECK(why.find("lost") != std::string::npos);
    CHECK(mtl5_vulkan_max_buffer_bytes() == 0);
    CHECK_THROWS_AS(mult(dA, dB, dC), std::runtime_error);
    const auto ha = dA.data();
    const auto hb = dB.data();
    const auto hc = dC.data();
    CHECK(mtl5_vulkan_sgemm(0, 0, 3, 3, 3, ha.object, ha.offset, 3, 3, hb.object, hb.offset, 3, 3, hc.object,
                            hc.offset) != 0);
    // Host access to shared memory throws: Vulkan no longer guarantees the
    // mapped contents.
    CHECK_THROWS_AS(vulkan::address(sA.data()), std::runtime_error);
}
