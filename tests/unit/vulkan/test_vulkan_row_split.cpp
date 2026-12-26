// The Vulkan row norms, row softmax and row reductions with a row longer than
// one block (#1170): many workgroups share the row (src/vulkan/*_split.comp).
// The shared cases are in tests/unit/device/row_split_cases.hpp; the case
// here checks the dispatch budget, which only Vulkan has. Each test skips
// itself without a Vulkan device, unless MTL5_REQUIRE_VULKAN is set.
#include <cstddef>
#include <cstdlib>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/vulkan.hpp>

namespace row_split_backend {
using rt = mtl::runtime::vulkan;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_VULKAN") != nullptr)
        FAIL("MTL5_REQUIRE_VULKAN is set, but Vulkan is not available: " << rt::init_error());
    SKIP("no Vulkan device: " << rt::init_error());
}
inline std::size_t set_row_block(std::size_t block) { return mtl5_vulkan_set_row_block(block); }
inline std::size_t split_runs() { return mtl5_vulkan_row_split_runs(); }
} // namespace row_split_backend

#define ROW_SPLIT_NAME "Vulkan"
#define ROW_SPLIT_TAG "[1170][vulkan]"
#define ROW_SPLIT_DEFAULT_BLOCK (64 * 1024)
#include "../device/row_split_cases.hpp"

namespace {
/// The dispatch budget for one scope, restored after it, a throw included.
struct dispatch_budget_scope {
    double previous;
    explicit dispatch_budget_scope(double flops) : previous(mtl5_vulkan_set_dispatch_budget(flops)) {}
    ~dispatch_budget_scope() { mtl5_vulkan_set_dispatch_budget(previous); }
    dispatch_budget_scope(const dispatch_budget_scope&) = delete;
    dispatch_budget_scope& operator=(const dispatch_budget_scope&) = delete;
};
} // namespace

TEST_CASE("row operations on Vulkan: the split passes give the same result in one submission or many (#1170)",
          "[row_norm][row_softmax][1170][vulkan]") {
    require_device();
    const row_block_scope scope(256);
    const auto H = filled(3, 1317, 51);
    const auto hg = ramp(1317, 1.0f, 0.0625f), hb = ramp(1317, 0.5f, 0.0f);
    const auto X = copy_to<dev>(H);
    const auto g = copy_to<dev>(hg);
    const auto b = copy_to<dev>(hb);
    fmat<dev> Y1(3, 1317), Y2(3, 1317), S1(3, 1317), S2(3, 1317);
    row_layer_norm(X, g, b, Y1, 1e-5f);
    row_softmax(X, S1);
    std::size_t many = 0;
    {
        // A budget below one pass: each dispatch is its own submission.
        const dispatch_budget_scope budget(1.0);
        const std::size_t           subs = mtl5_vulkan_submissions();
        row_layer_norm(X, g, b, Y2, 1e-5f);
        row_softmax(X, S2);
        many = mtl5_vulkan_submissions() - subs;
    }
    CHECK(many >= 6);   // the norm's six block passes, at least
    CHECK(max_diff(to_host(Y2), to_host(Y1)) == 0.0);
    CHECK(max_diff(to_host(S2), to_host(S1)) == 0.0);
}
