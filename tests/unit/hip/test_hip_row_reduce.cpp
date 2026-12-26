// The HIP row reductions (#1123), through MTL5's kernel compiled by hipRTC
// (hip_rtc.hpp): the shared cases in tests/unit/device/row_reduce_cases.hpp,
// in float and double. Each skips itself without a HIP device, unless
// MTL5_REQUIRE_HIP is set. The kernels' compilation needs no device, so the
// CI lane, which has none, checks that they compile.
#define MTL5_DISPATCH_TRACE 1
#include <cstdlib>
#include <string>
#include <tuple>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/hip.hpp>

namespace row_reduce_backend {
using rt = mtl::runtime::hip;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_HIP") != nullptr) FAIL("MTL5_REQUIRE_HIP is set, but no HIP device");
    SKIP("no HIP device");
}
constexpr auto path = mtl::detail::dispatch_trace::path::row_reduce_hip;
using value_types = std::tuple<float, double>;
} // namespace row_reduce_backend

#define ROW_REDUCE_TAG "[hip]"
#include "../device/row_reduce_cases.hpp"

TEST_CASE("hip: MTL5's kernels compile through hipRTC, with no device", "[hip][row_reduce][1123]") {
    // A CDNA and an RDNA target, and a CDNA one with its target features as a
    // device's gcnArchName gives them (gfx1100 has no sramecc or xnack).
    for (const std::string arch : {"gfx90a", "gfx1100", "gfx90a:sramecc+:xnack-"}) {
        INFO(arch);
        const std::vector<char> code = mtl::interface::hip::detail::compile_code(arch);
        CHECK(!code.empty());
        const std::string text(code.begin(), code.end());
        CHECK(text.find("mtl5_srow_reduce") != std::string::npos);
        CHECK(text.find("mtl5_drow_reduce") != std::string::npos);
        CHECK(text.find("mtl5_srow_softmax") != std::string::npos);   // #1120
        CHECK(text.find("mtl5_drow_softmax") != std::string::npos);
        CHECK(text.find("mtl5_srow_norm") != std::string::npos);   // #1121
        CHECK(text.find("mtl5_drow_norm") != std::string::npos);
        CHECK(text.find("mtl5_sepilogue") != std::string::npos);   // #1122
        CHECK(text.find("mtl5_depilogue") != std::string::npos);
        CHECK(text.find("mtl5_block_gemv") != std::string::npos);   // #1124
        CHECK(text.find("mtl5_block_gemm") != std::string::npos);
        CHECK(text.find("mtl5_block_gather") != std::string::npos);   // #1137
        CHECK(text.find("mtl5_srope") != std::string::npos);
        CHECK(text.find("mtl5_drope") != std::string::npos);
        CHECK(text.find("mtl5_spixel_shuffle") != std::string::npos);
        CHECK(text.find("mtl5_dpixel_shuffle") != std::string::npos);
        CHECK(text.find("mtl5_sadd_rows") != std::string::npos);
        CHECK(text.find("mtl5_dadd_rows") != std::string::npos);
        CHECK(text.find("mtl5_block_add_rows") != std::string::npos);
        CHECK(text.find("mtl5_kv_append") != std::string::npos);
        CHECK(text.find("mtl5_attention") != std::string::npos);
        CHECK(text.find("mtl5_self_attention") != std::string::npos);
    }
    CHECK_THROWS(mtl::interface::hip::detail::compile_code("gfx_not_a_target"));
}
