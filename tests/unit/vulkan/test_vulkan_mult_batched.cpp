// mult_strided_batched and mult_batched over Vulkan shared memory (#1119):
// Vulkan is not dispatched yet, so they run on the host, through the host
// address of each shared buffer (its data() is a handle, not a pointer).
// Each test skips itself without a Vulkan device, unless MTL5_REQUIRE_VULKAN
// is set.
#include <cstddef>
#include <cstdlib>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/vulkan.hpp>

namespace {
using rt   = mtl::runtime::vulkan;
using shrd = mtl::memory_space::shared<rt>;
using SM   = mtl::mat::dense2D<float, mtl::mat::parameters<mtl::tag::row_major, mtl::detail::c_index,
                                                           mtl::mat::non_fixed::dimensions, mtl::tag::on_heap,
                                                           std::size_t, shrd>>;
void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_VULKAN") != nullptr)
        FAIL("MTL5_REQUIRE_VULKAN is set, but Vulkan is not available: " << rt::init_error());
    SKIP("no Vulkan device: " << rt::init_error());
}
void fill(SM& X, int seed) {
    for (std::size_t r = 0; r < X.num_rows(); ++r)
        for (std::size_t c = 0; c < X.num_cols(); ++c) X(r, c) = float(int((r * 7 + c * 3 + std::size_t(seed)) % 11) - 5);
}
} // namespace

TEST_CASE("mult_strided_batched over Vulkan shared memory runs on the host", "[vulkan][mult_batched][1119]") {
    require_device();
    const std::size_t batch = 3, m = 4, n = 5, k = 6;
    SM A(batch * m, k), B(batch * n, k), C(batch * m, n);
    fill(A, 1);
    fill(B, 2);
    mtl::mat::dense2D<float> HA(batch * m, k), HB(batch * n, k), HC(batch * m, n);
    for (std::size_t r = 0; r < batch * m; ++r) for (std::size_t c = 0; c < k; ++c) HA(r, c) = A(r, c);
    for (std::size_t r = 0; r < batch * n; ++r) for (std::size_t c = 0; c < k; ++c) HB(r, c) = B(r, c);
    mtl::mult_strided_batched(0.5f, A, B, 0.0f, C, batch, mtl::gemm_op::none, mtl::gemm_op::trans);
    mtl::mult_strided_batched(0.5f, HA, HB, 0.0f, HC, batch, mtl::gemm_op::none, mtl::gemm_op::trans);
    bool same = true;
    for (std::size_t r = 0; r < batch * m; ++r)
        for (std::size_t c = 0; c < n; ++c) same = same && C(r, c) == HC(r, c);
    CHECK(same);
    std::vector<SM> As, Bs, Cs;
    for (int i = 0; i < 2; ++i) {
        As.emplace_back(m, k);
        Bs.emplace_back(k, n);
        Cs.emplace_back(m, n);
        fill(As.back(), i);
        fill(Bs.back(), i + 1);
    }
    mtl::mult_batched(As, Bs, Cs);
    mtl::mat::dense2D<float> P(m, k), Q(k, n), R(m, n);
    for (std::size_t r = 0; r < m; ++r) for (std::size_t c = 0; c < k; ++c) P(r, c) = As[1](r, c);
    for (std::size_t r = 0; r < k; ++r) for (std::size_t c = 0; c < n; ++c) Q(r, c) = Bs[1](r, c);
    mtl::mult(P, Q, R);
    CHECK(Cs[1](3, 4) == R(3, 4));
}
