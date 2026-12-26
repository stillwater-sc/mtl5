// Device operations on a CUDA stream (#1136): mtl::device::stream<runtime::cuda>
// and the stream overloads of <mtl/device/stream.hpp>, in the shared cases of
// tests/unit/device/stream_cases.hpp. Each test skips itself without a
// CUDA device, unless MTL5_REQUIRE_CUDA is set. An error in a stream's work
// is tested in test_cuda_stream_error.cpp, apart, because it leaves the
// process's CUDA context unusable.
#include <cstdlib>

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
} // namespace stream_backend

#define STREAM_TAG "[cuda]"
#include "../device/stream_cases.hpp"
