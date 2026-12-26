// An error in a CUDA stream's work surfaces from wait() (#1136), not from
// the call that enqueued it. The work reads an address no allocation owns,
// which faults on the device and leaves the process's CUDA context unusable,
// so this test has an executable of its own. It skips itself without a
// CUDA device, unless MTL5_REQUIRE_CUDA is set.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/cuda.hpp>

namespace {
using namespace mtl;
using rt  = runtime::cuda;
using dev = memory_space::device<rt>;
using fmat = mat::dense2D<float, mat::parameters<tag::row_major, ::mtl::detail::c_index, mat::non_fixed::dimensions,
                                                 tag::on_heap, std::size_t, dev>>;
} // namespace

TEST_CASE("an error in a stream's work throws from wait(), not from the call (#1136)", "[stream][1136][cuda]") {
    if (!rt::available()) {
        if (std::getenv("MTL5_REQUIRE_CUDA") != nullptr) FAIL("MTL5_REQUIRE_CUDA is set, but no CUDA device");
        SKIP("no CUDA device");
    }
    const std::size_t n = 2048;
    fmat A(n, n), B(n, n), C(n, n), Y(64, 64);
    fmat bad(64, 64, reinterpret_cast<float*>(std::uintptr_t{0x1000}));   // a view of no allocation
    row_softmax(C, C);   // compiles the softmax kernel, so the stream's calls only enqueue
    device::stream<rt> s;
    // The gemm runs for milliseconds, so the softmax's fault comes after its
    // call has returned.
    CHECK_NOTHROW(mult(A, B, C, s));
    CHECK_NOTHROW(row_softmax(bad, Y, s));
    CHECK_THROWS_AS(s.wait(), std::runtime_error);
}
