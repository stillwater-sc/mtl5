// The HIP epilogue: bias add, GELU, SiLU and residual add (#1122), through MTL5's kernel compiled by hipRTC
// (hip_rtc.hpp): the shared cases in tests/unit/device/epilogue_cases.hpp,
// in float and double. Each test skips itself without a HIP device, unless
// MTL5_REQUIRE_HIP is set. test_hip_row_reduce.cpp checks, with no device,
// that the kernels compile.
#define MTL5_DISPATCH_TRACE 1
#include <cstdlib>
#include <tuple>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/hip.hpp>

namespace epilogue_backend {
using rt = mtl::runtime::hip;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_HIP") != nullptr) FAIL("MTL5_REQUIRE_HIP is set, but no HIP device");
    SKIP("no HIP device");
}
constexpr auto path = mtl::detail::dispatch_trace::path::epilogue_hip;
using value_types = std::tuple<float, double>;
} // namespace epilogue_backend

#define EPILOGUE_TAG "[hip]"
#include "../device/epilogue_cases.hpp"
