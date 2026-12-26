// The Metal row norms, row softmax and row reductions with a row longer than
// one block (#1174): many threadgroups share the row (the *_split kernels in
// src/mtl5_metal.mm). The cases are in tests/unit/device/row_split_cases.hpp.
// Each test skips itself without a Metal device, unless MTL5_REQUIRE_METAL
// is set.
#include <cstddef>
#include <cstdlib>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/metal.hpp>

namespace row_split_backend {
using rt = mtl::runtime::metal;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_METAL") != nullptr) FAIL("MTL5_REQUIRE_METAL is set, but no Metal device with MPS support");
    SKIP("no Metal device with MPS support");
}
inline std::size_t set_row_block(std::size_t block) { return mtl5_metal_set_row_block(block); }
inline std::size_t split_runs() { return mtl5_metal_row_split_runs(); }
} // namespace row_split_backend

#define ROW_SPLIT_NAME "Metal"
#define ROW_SPLIT_TAG "[1174][metal]"
#define ROW_SPLIT_DEFAULT_BLOCK (8 * 1024)
#include "../device/row_split_cases.hpp"
