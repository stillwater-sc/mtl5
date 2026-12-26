// Device operations on a HIP stream (#1136): mtl::device::stream<runtime::hip>
// and the stream overloads of <mtl/device/stream.hpp>, in the shared cases of
// tests/unit/device/stream_cases.hpp. Each test skips itself without a
// HIP device, unless MTL5_REQUIRE_HIP is set. An error in a stream's work
// is tested in test_hip_stream_error.cpp, apart, because it leaves the
// process's HIP context unusable.
#include <cstdlib>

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
} // namespace stream_backend

#define STREAM_TAG "[hip]"
#include "../device/stream_cases.hpp"
