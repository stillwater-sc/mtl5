// The CUDA row reductions (#1123), through MTL5's kernel compiled by NVRTC
// (cuda_rtc.hpp): the shared cases in tests/unit/device/row_reduce_cases.hpp,
// in float and double. Each skips itself without a CUDA device, unless
// MTL5_REQUIRE_CUDA is set. The kernels' compilation needs no device, so the
// CI lane, which has none, checks that they compile.
#define MTL5_DISPATCH_TRACE 1
#include <algorithm>
#include <cstdlib>
#include <string>
#include <tuple>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/cuda.hpp>

namespace row_reduce_backend {
using rt = mtl::runtime::cuda;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_CUDA") != nullptr) FAIL("MTL5_REQUIRE_CUDA is set, but no CUDA device");
    SKIP("no CUDA device");
}
constexpr auto path = mtl::detail::dispatch_trace::path::row_reduce_cuda;
using value_types = std::tuple<float, double>;
} // namespace row_reduce_backend

#define ROW_REDUCE_TAG "[cuda]"
#include "../device/row_reduce_cases.hpp"

TEST_CASE("cuda: MTL5's kernels compile through NVRTC, with no device", "[cuda][row_reduce][1123]") {
    // The oldest and the newest architecture this NVRTC knows: the PTX names
    // both kernels.
    int n = 0;
    REQUIRE(nvrtcGetNumSupportedArchs(&n) == NVRTC_SUCCESS);
    REQUIRE(n > 0);
    std::vector<int> archs(static_cast<std::size_t>(n));
    REQUIRE(nvrtcGetSupportedArchs(archs.data()) == NVRTC_SUCCESS);
    const int oldest = *std::min_element(archs.begin(), archs.end());
    const int newest = *std::max_element(archs.begin(), archs.end());
    for (const int arch : {oldest, newest}) {
        INFO("compute_" << arch);
        const std::string ptx = mtl::interface::cuda::detail::compile_ptx(arch);
        CHECK(ptx.find("mtl5_srow_reduce") != std::string::npos);
        CHECK(ptx.find("mtl5_drow_reduce") != std::string::npos);
        CHECK(ptx.find("mtl5_srow_softmax") != std::string::npos);   // #1120
        CHECK(ptx.find("mtl5_drow_softmax") != std::string::npos);
        CHECK(ptx.find("mtl5_srow_norm") != std::string::npos);   // #1121
        CHECK(ptx.find("mtl5_drow_norm") != std::string::npos);
        CHECK(ptx.find("mtl5_sepilogue") != std::string::npos);   // #1122
        CHECK(ptx.find("mtl5_depilogue") != std::string::npos);
        CHECK(ptx.find("mtl5_block_gemv") != std::string::npos);   // #1124
        CHECK(ptx.find("mtl5_block_gemm") != std::string::npos);
        CHECK(ptx.find("mtl5_block_gather") != std::string::npos);   // #1137
        CHECK(ptx.find("mtl5_srope") != std::string::npos);
        CHECK(ptx.find("mtl5_drope") != std::string::npos);
        CHECK(ptx.find("mtl5_spixel_shuffle") != std::string::npos);
        CHECK(ptx.find("mtl5_dpixel_shuffle") != std::string::npos);
        CHECK(ptx.find("mtl5_sadd_rows") != std::string::npos);
        CHECK(ptx.find("mtl5_dadd_rows") != std::string::npos);
        CHECK(ptx.find("mtl5_block_add_rows") != std::string::npos);
        CHECK(ptx.find("mtl5_kv_append") != std::string::npos);
        CHECK(ptx.find("mtl5_attention") != std::string::npos);
        CHECK(ptx.find("mtl5_self_attention") != std::string::npos);
    }
    // A device newer than NVRTC compiles for the newest architecture it knows.
    CHECK(mtl::interface::cuda::detail::nvrtc_arch(1000) == newest);
    CHECK_THROWS(mtl::interface::cuda::detail::nvrtc_arch(1));
}
