// The Vulkan kv_append and causal_attention (#1137), through
// src/vulkan/skvappend.comp and sattention.comp: the shared cases in
// tests/unit/device/attention_cases.hpp. Each test skips itself without a
// Vulkan device, unless MTL5_REQUIRE_VULKAN is set.
#define MTL5_DISPATCH_TRACE 1
#include <cstdlib>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/vulkan.hpp>

namespace attention_backend {
using rt = mtl::runtime::vulkan;
inline void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_VULKAN") != nullptr)
        FAIL("MTL5_REQUIRE_VULKAN is set, but Vulkan is not available: " << rt::init_error());
    SKIP("no Vulkan device: " << rt::init_error());
}
constexpr auto kv_path        = mtl::detail::dispatch_trace::path::kv_append_vulkan;
constexpr auto attention_path = mtl::detail::dispatch_trace::path::attention_vulkan;
} // namespace attention_backend

#define ATTENTION_TAG "[vulkan]"
#include "../device/attention_cases.hpp"

TEST_CASE("Vulkan causal_attention splits a long call within the dispatch budget (#1137)", "[attention][1137][vulkan]") {
    using namespace attention_cases;
    attention_backend::require_device();
    // A budget of about four (row, head) pairs a submission: 37 rows of 8
    // heads give many submissions, whose results equal one submission's.
    const std::size_t hd = 16, n_kv = 2, n_heads = 8, max_ctx = 64, m = 37;
    const auto HK = filled<tag::row_major>(m, n_kv * hd, 41), HV = filled<tag::row_major>(m, n_kv * hd, 42);
    const auto HQ = filled<tag::row_major>(m, n_heads * hd, 43);
    auto DK = copy_to<dev>(mat_in<std::uint16_t, memory_space::host>(max_ctx, n_kv * hd));
    auto DV = copy_to<dev>(mat_in<std::uint16_t, memory_space::host>(max_ctx, n_kv * hd));
    kv_append(copy_to<dev>(HK), copy_to<dev>(HV), DK, DV, 0);
    const auto DQ = copy_to<dev>(HQ);
    auto one  = copy_to<dev>(mat_in<float, memory_space::host>(m, n_heads * hd));
    auto many = copy_to<dev>(mat_in<float, memory_space::host>(m, n_heads * hd));
    causal_attention(DQ, DK, DV, hd, 0, 0.25, one);
    const double previous = mtl5_vulkan_set_dispatch_budget(4.0 * double(m) * (8.0 * double(hd) + 5.0));
    const std::size_t before = mtl5_vulkan_submissions();
    causal_attention(DQ, DK, DV, hd, 0, 0.25, many);
    const std::size_t submissions = mtl5_vulkan_submissions() - before;
    mtl5_vulkan_set_dispatch_budget(previous);
    CHECK(submissions >= 30);   // the work over the budget: 8 * 703 / 148, about 38
    CHECK(mismatches(to_host(many), to_host(one), m, n_heads * hd) == 0);
}
