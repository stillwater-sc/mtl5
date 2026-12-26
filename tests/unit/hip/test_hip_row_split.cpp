// The HIP row norms, row softmax and row reductions with a row longer than
// one block (#1174): many blocks of threads share the row (the *_split
// kernels in include/mtl/interface/device_kernel_source.hpp, compiled by
// hipRTC (hip_rtc.hpp)). The cases are in tests/unit/device/row_split_cases.hpp, in float
// and double. Each test skips itself without a HIP device, unless
// MTL5_REQUIRE_HIP is set.
#include <cstddef>
#include <cstdlib>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/hip.hpp>

namespace row_split_backend {
using rt = mtl::runtime::hip;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_HIP") != nullptr) FAIL("MTL5_REQUIRE_HIP is set, but no HIP device");
    SKIP("no HIP device");
}
inline std::size_t set_row_block(std::size_t block) { return mtl::interface::hip::set_row_block(block); }
inline std::size_t split_runs() { return mtl::interface::hip::row_split_runs(); }
} // namespace row_split_backend

#define ROW_SPLIT_NAME "HIP"
#define ROW_SPLIT_TAG "[1174][hip]"
#define ROW_SPLIT_DEFAULT_BLOCK (16 * 1024)
#define ROW_SPLIT_MAX_ROWS 64
#define ROW_SPLIT_DOUBLE 1
#include "../device/row_split_cases.hpp"
