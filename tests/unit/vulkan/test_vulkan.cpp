// The Vulkan backend (#1022): runtime::vulkan's buffers and copies, and mult
// through MTL5's own shaders, checked against MTL5's host kernels. Built only
// with -DMTL5_WITH_VULKAN=ON; each test skips itself where no Vulkan device
// with a compute queue exists. The CI lane runs them on Mesa's lavapipe, a CPU
// implementation of Vulkan; the Adreno 623 procedure is in
// docs/architecture/vulkan-backend.md.
// The dispatch trace (#944) shows which kernel mult chose.
#define MTL5_DISPATCH_TRACE 1
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <mtl/mtl.hpp>
#include <mtl/interface/vulkan.hpp>

using namespace mtl;
using vulkan = runtime::vulkan;

namespace {

using dev  = memory_space::device<vulkan>;
using shrd = memory_space::shared<vulkan>;

template <typename Space, typename Orientation = tag::row_major, typename V = float>
using mat_in = mat::dense2D<V, mat::parameters<Orientation, detail::c_index, mat::non_fixed::dimensions,
                                               tag::on_heap, std::size_t, Space>>;
template <typename Space, typename V = float>
using vec_in = vec::dense_vector<V, vec::parameters<tag::col_major, vec::non_fixed::dimension,
                                                    tag::on_heap, std::size_t, Space>>;

// Skips without a Vulkan device, unless MTL5_REQUIRE_VULKAN is set (as in the
// CI lane and on the Adreno board), where a missing device is a failure, not
// a silent skip.
void require_vulkan() {
    if (vulkan::available()) return;
    if (std::getenv("MTL5_REQUIRE_VULKAN") != nullptr)
        FAIL("MTL5_REQUIRE_VULKAN is set, but Vulkan is not available: " << vulkan::init_error());
    SKIP("no Vulkan device: " << vulkan::init_error());
}

// Turns off mapping of device memory for the test's allocations, so copies
// take the staging-buffer and transfer-command paths a discrete GPU takes,
// and restores the setting when it goes out of scope.
struct unmapped_device_memory {
    int previous = mtl5_vulkan_set_device_mapping(0);
    ~unmapped_device_memory() { mtl5_vulkan_set_device_mapping(previous); }
};

// Small integers, so every product and sum is exact in float and the GPU's
// result can be compared with the host's exactly when k is small.
template <typename Orientation, typename V = float>
mat_in<memory_space::host, Orientation, V> filled(std::size_t r, std::size_t c, int seed) {
    mat_in<memory_space::host, Orientation, V> A(r, c);
    for (std::size_t i = 0; i < r; ++i)
        for (std::size_t j = 0; j < c; ++j)
            A(i, j) = V(int((i * 3 + j * 5 + std::size_t(seed)) % 7) - 3);
    return A;
}

template <typename M1, typename M2>
bool close(const M1& X, const M2& Y, float tol = 1e-4f) {
    if (X.num_rows() != Y.num_rows() || X.num_cols() != Y.num_cols()) return false;
    for (std::size_t i = 0; i < X.num_rows(); ++i)
        for (std::size_t j = 0; j < X.num_cols(); ++j)
            // Written so that a NaN fails: it compares false with everything.
            if (!(std::abs(float(X(i, j)) - float(Y(i, j))) <= tol)) return false;
    return true;
}

// C = A * B on the GPU, in the given orientations, against the host product.
template <typename Space, typename OA, typename OB, typename OC>
void check_gemm(std::size_t m, std::size_t k, std::size_t n) {
    INFO("m = " << m << ", k = " << k << ", n = " << n);
    const auto A = filled<OA>(m, k, 1);
    const auto B = filled<OB>(k, n, 2);
    mat_in<memory_space::host, OC> ref(m, n);
    mult(A, B, ref);

    const auto dA = copy_to<Space>(A);
    const auto dB = copy_to<Space>(B);
    mat_in<Space, OC> dC(m, n);
    mult(dA, dB, dC);
    CHECK(close(to_host(dC), ref));
}

template <typename Orientation, typename Space>
void check_gemv(std::size_t m, std::size_t n) {
    INFO("m = " << m << ", n = " << n);
    const auto A = filled<Orientation>(m, n, 3);
    vec::dense_vector<float> x(n);
    for (std::size_t j = 0; j < n; ++j) x(j) = float(int(j % 5) - 2);
    vec::dense_vector<float> ref(m);
    mult(A, x, ref);
    const auto dA = copy_to<Space>(A);
    const auto dx = copy_to<Space>(x);
    vec_in<Space> dy(m);
    mult(dA, dx, dy);
    const auto y = to_host(dy);
    bool ok = true;
    for (std::size_t i = 0; i < m; ++i)
        if (!(std::abs(y(i) - ref(i)) <= 1e-4f)) ok = false;
    CHECK(ok);
}

} // namespace

TEST_CASE("vulkan: the runtime and its memory kinds", "[vulkan][1022]") {
    STATIC_REQUIRE(DeviceRuntime<vulkan>);
    STATIC_REQUIRE(vulkan::supports<float>);
    STATIC_REQUIRE(!vulkan::supports<double>);
    STATIC_REQUIRE(std::is_same_v<dev::handle_type<float>, vulkan::buffer<float>>);
    STATIC_REQUIRE(std::is_same_v<shrd::handle_type<float>, vulkan::buffer<float>>);
    STATIC_REQUIRE(!dev::host_accessible);
    STATIC_REQUIRE(shrd::host_accessible);
    STATIC_REQUIRE(AllocatingMemorySpace<dev, float>);
    STATIC_REQUIRE(AllocatingMemorySpace<shrd, float>);
    // Buffers are zero-filled, so T{} must be zero bytes.
    struct initialized { int value = 7; };
    STATIC_REQUIRE(!AllocatingMemorySpace<dev, initialized>);
    STATIC_REQUIRE(!AllocatingMemorySpace<shrd, initialized>);
    require_vulkan();
    INFO("device: " << vulkan::device_name());
    CHECK(vulkan::device_name()[0] != '\0');
    // The Vulkan spec's minimum for maxStorageBufferRange is 2^27 bytes.
    INFO("max buffer: " << vulkan::max_buffer_bytes());
    CHECK(vulkan::max_buffer_bytes() >= (std::size_t{1} << 27));
}

TEST_CASE("vulkan: buffers are zero-filled, and copy moves data both ways", "[vulkan][1022]") {
    require_vulkan();
    auto exercise = [] {
        vec_in<dev> d(5);
        const auto z = to_host(d);
        for (std::size_t i = 0; i < 5; ++i) CHECK(z(i) == 0.0f);
        const vec::dense_vector<float> h = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
        copy(h, d);
        const auto back = to_host(d);
        for (std::size_t i = 0; i < 5; ++i) CHECK(back(i) == h(i));
        vec_in<dev> d2(5);
        copy(d, d2);   // buffer to buffer
        CHECK(to_host(d2)(4) == 5.0f);
        vec_in<shrd> s(5);
        copy(d, s);    // device to shared
        CHECK(s[2] == 3.0f);
    };
    SECTION("device memory, mapped where the device allows") { exercise(); }
    SECTION("device memory through staging buffers and transfer commands") {
        unmapped_device_memory unmapped;
        exercise();
    }
    SECTION("shared memory is host-accessible") {
        vec_in<shrd> s(3);
        CHECK(s[0] == 0.0f);
        s[1] = 7.0f;
        CHECK(to_host(s)(1) == 7.0f);
        vec_in<dev> d = copy_to<dev>(s);
        CHECK(to_host(d)(1) == 7.0f);
    }
    SECTION("views by offset into one device buffer") {
        vec_in<dev> whole = copy_to<dev>(vec::dense_vector<float>{1.0f, 2.0f, 3.0f, 4.0f});
        vec_in<dev> lo(2, whole.data());
        vec_in<dev> hi(2, vulkan::offset(whole.data(), 2));
        copy(lo, hi);
        const auto back = to_host(whole);
        CHECK(back(2) == 1.0f);
        CHECK(back(3) == 2.0f);
        vec_in<dev> overlapping(2, vulkan::offset(whole.data(), 1));
        CHECK_THROWS_AS(copy(lo, overlapping), std::invalid_argument);
    }
}

TEST_CASE("vulkan: byte copies at unaligned offsets keep their neighbours", "[vulkan][1022]") {
    // vkCmdFillBuffer needs four-byte offsets and sizes; the copies do not.
    // Through staging buffers, an unaligned transfer must leave the bytes
    // around it alone.
    require_vulkan();
    unmapped_device_memory unmapped;
    using bvec = vec_in<dev, unsigned char>;
    vec::dense_vector<unsigned char> h(7);
    for (std::size_t i = 0; i < 7; ++i) h(i) = static_cast<unsigned char>(10 + i);

    bvec d(7);
    copy(h, d);
    CHECK(to_host(d)(6) == 16);

    bvec mid(3, vulkan::offset(d.data(), 1));   // bytes 1..3
    copy(vec::dense_vector<unsigned char>{1, 2, 3}, mid);
    auto back = to_host(d);
    CHECK(back(0) == 10);
    CHECK(back(1) == 1);
    CHECK(back(3) == 3);
    CHECK(back(4) == 14);

    bvec tail(3, vulkan::offset(d.data(), 4));  // bytes 4..6, from bytes 1..3
    copy(mid, tail);
    back = to_host(d);
    CHECK(back(3) == 3);
    CHECK(back(4) == 1);
    CHECK(back(6) == 3);

    // Zeroing an unaligned range (the fill's fallback through a staging copy).
    REQUIRE(mtl5_vulkan_fill_zero(d.data().object, 2, 3) == 0);
    back = to_host(d);
    CHECK(back(1) == 1);
    CHECK(back(2) == 0);
    CHECK(back(4) == 0);
    CHECK(back(5) == 2);

    bvec one(1);
    CHECK(to_host(one)(0) == 0);
}

TEST_CASE("vulkan: mult of matrices runs on the GPU, in every orientation", "[vulkan][1022]") {
    require_vulkan();
    using R = tag::row_major;
    using C = tag::col_major;
    // Rectangular, so a transposed operand or a swapped dimension shows.
    check_gemm<dev, R, R, R>(5, 3, 4);
    check_gemm<dev, R, R, C>(5, 3, 4);
    check_gemm<dev, R, C, R>(5, 3, 4);
    check_gemm<dev, R, C, C>(5, 3, 4);
    check_gemm<dev, C, R, R>(5, 3, 4);
    check_gemm<dev, C, R, C>(5, 3, 4);
    check_gemm<dev, C, C, R>(5, 3, 4);
    check_gemm<dev, C, C, C>(5, 3, 4);
    check_gemm<shrd, R, C, R>(5, 3, 4);
    check_gemm<dev, R, R, R>(1, 1, 1);
}

TEST_CASE("vulkan: mult across the shaders' 64 x 128 tiles", "[vulkan][1022]") {
    // Sizes on both sides of the tile edges (64 rows and 128 columns of the
    // product the shader computes), and k across several of the staged
    // shader's 8-step tiles of B, with a partial last one. Each orientation
    // below names the shader it takes (see the next test). The entries are
    // integers in [-3, 3] and k < 100, so every partial sum is an integer
    // below 2^24: exact in float, whatever the order of the additions.
    require_vulkan();
    using R = tag::row_major;
    using C = tag::col_major;
    // m, k, n
    check_gemm<dev, R, R, R>(64, 16, 128);    // direct: exactly one tile
    check_gemm<dev, R, R, R>(65, 33, 129);    // direct: one row and one column over
    check_gemm<dev, R, R, R>(63, 15, 127);    // direct: one short of a tile
    check_gemm<dev, R, R, R>(17, 15, 33);
    check_gemm<dev, R, C, R>(65, 17, 129);    // staged
    check_gemm<shrd, R, C, R>(64, 80, 48);    // staged
    check_gemm<dev, R, C, R>(130, 95, 70);    // staged
    check_gemm<dev, C, C, R>(129, 95, 65);    // C^T = B^T A^T, direct
    check_gemm<dev, R, R, C>(200, 9, 257);    // C^T, swapped back to C = A B: direct
    check_gemm<dev, C, R, C>(130, 70, 95);    // direct, as C^T
    check_gemm<dev, R, C, C>(33, 47, 130);    // staged, as C^T
}

TEST_CASE("vulkan: each orientation of mult takes the shader meant for it", "[vulkan][1022]") {
    // sgemm.comp reads B directly and is the faster one when B's columns are
    // adjacent in memory; when they are not but A's rows are, the backend
    // computes C^T = B^T A^T instead. Only the remaining case stages B
    // through shared memory, in sgemm_staged.comp. A column-major C is
    // computed as C^T to begin with, which swaps the roles of A and B.
    require_vulkan();
    using R = tag::row_major;
    using C = tag::col_major;
    auto staged = [](auto&& run) {
        const std::size_t before = mtl5_vulkan_sgemm_staged_submissions();
        run();
        return mtl5_vulkan_sgemm_staged_submissions() - before;
    };
    CHECK(staged([] { check_gemm<dev, R, R, R>(70, 33, 45); }) == 0);
    CHECK(staged([] { check_gemm<dev, C, R, R>(70, 33, 45); }) == 0);
    CHECK(staged([] { check_gemm<dev, C, C, R>(70, 33, 45); }) == 0);   // as C^T = B^T A^T
    CHECK(staged([] { check_gemm<dev, R, C, R>(70, 33, 45); }) == 1);
    CHECK(staged([] { check_gemm<dev, C, C, C>(70, 33, 45); }) == 0);
    CHECK(staged([] { check_gemm<dev, C, R, C>(70, 33, 45); }) == 0);
    CHECK(staged([] { check_gemm<dev, R, R, C>(70, 33, 45); }) == 0);   // C^T, swapped back to C = A B
    CHECK(staged([] { check_gemm<dev, R, C, C>(70, 33, 45); }) == 1);
}

TEST_CASE("vulkan: a one-column or one-row product runs sgemv.comp, in every orientation (#1139, #1159)",
          "[vulkan][1139][1159]") {
    // The gemm shaders' 64 x 128 tiles would compute a whole tile for one
    // column of C. C = op(A) b and C = a^T op(B) run sgemv.comp: by rows for
    // a row-major A or a column-major B, through its TRANSPOSED variant
    // otherwise (#1159). A column-major C is computed as C^T = B^T A^T, which
    // swaps the two cases. The shapes give the variant's groups of 64 rows a
    // partial last group (70, 129) and several groups (200).
    require_vulkan();
    using R = tag::row_major;
    using C = tag::col_major;
    // sgemv alone: one sgemv submission and no sgemm one.
    auto ran_gemv = [](auto&& run) {
        const std::size_t v = mtl5_vulkan_sgemv_submissions(), g = mtl5_vulkan_sgemm_submissions();
        run();
        return mtl5_vulkan_sgemv_submissions() - v == 1 && mtl5_vulkan_sgemm_submissions() - g == 0;
    };
    for (const auto [m, k, n] : {std::array<std::size_t, 3>{70, 45, 1}, {1, 45, 70}, {1, 300, 1}, {129, 1, 1},
                                 {200, 333, 1}, {1, 333, 200}}) {
        INFO("m = " << m << ", k = " << k << ", n = " << n);
        CHECK(ran_gemv([&] { check_gemm<dev, R, R, R>(m, k, n); }));
        CHECK(ran_gemv([&] { check_gemm<dev, C, R, R>(m, k, n); }));
        CHECK(ran_gemv([&] { check_gemm<dev, R, C, R>(m, k, n); }));
        CHECK(ran_gemv([&] { check_gemm<dev, C, C, R>(m, k, n); }));
        CHECK(ran_gemv([&] { check_gemm<dev, R, R, C>(m, k, n); }));
        CHECK(ran_gemv([&] { check_gemm<dev, C, R, C>(m, k, n); }));
        CHECK(ran_gemv([&] { check_gemm<dev, R, C, C>(m, k, n); }));
        CHECK(ran_gemv([&] { check_gemm<dev, C, C, C>(m, k, n); }));
    }
    // An m past 32 bits is refused, not wrapped: with trans_a, m + 64 once
    // wrapped to a small value and the grid divided by zero (#1159).
    {
        vec_in<dev> buf(64);
        const auto h = buf.data();
        for (const std::size_t huge : {std::numeric_limits<std::size_t>::max(), std::size_t{0xffffffffu} - 10})
            for (const int trans : {0, 1})
                CHECK(mtl5_vulkan_sgemv(trans, huge, 1, h.object, h.offset, 1, 1, h.object, h.offset, h.object,
                                        h.offset) != 0);
    }
    // Two columns do not run sgemv.comp.
    const std::size_t v = mtl5_vulkan_sgemv_submissions();
    check_gemm<dev, R, R, R>(70, 45, 2);
    CHECK(mtl5_vulkan_sgemv_submissions() == v);
}

TEST_CASE("vulkan: a product with a few columns or rows runs sgemmfew.comp, in every orientation (#1160)",
          "[vulkan][1160]") {
    // Up to the bound, sgemmfew.comp reads A once for every column of B, in
    // groups of eight columns, one dispatch each: by A's rows when they are
    // contiguous, through its TRANSPOSED variant otherwise. A few rows run
    // as C^T = op(B)^T op(A)^T. Above the bound, the gemm shaders run.
    require_vulkan();
    using R = tag::row_major;
    using C = tag::col_major;
    const std::size_t bound = mtl5_vulkan_set_few_columns(16);
    const std::size_t inner = mtl5_vulkan_set_few_min_inner(0);   // every k, to test the shader (#1197)
    // `groups` sgemmfew dispatches and no sgemm or sgemv one.
    auto ran_few = [](std::size_t groups, auto&& run) {
        const std::size_t f = mtl5_vulkan_sgemmfew_submissions(), g = mtl5_vulkan_sgemm_submissions(),
                          v = mtl5_vulkan_sgemv_submissions();
        run();
        return mtl5_vulkan_sgemmfew_submissions() - f == groups && mtl5_vulkan_sgemm_submissions() == g &&
               mtl5_vulkan_sgemv_submissions() == v;
    };
    // Partial groups of 8 columns (3, 13) and of 64 rows (70, 129), whole
    // ones (8, 16, 64), and k shorter than a workgroup (1, 5).
    for (const auto [m, k, n] : {std::array<std::size_t, 3>{70, 45, 2}, {3, 45, 70}, {129, 300, 8}, {16, 5, 200},
                                 {64, 1, 13}, {13, 333, 64}, {200, 64, 16}}) {
        INFO("m = " << m << ", k = " << k << ", n = " << n);
        const std::size_t groups = (std::min(m, n) + 7) / 8;
        CHECK(ran_few(groups, [&] { check_gemm<dev, R, R, R>(m, k, n); }));
        CHECK(ran_few(groups, [&] { check_gemm<dev, C, R, R>(m, k, n); }));
        CHECK(ran_few(groups, [&] { check_gemm<dev, R, C, R>(m, k, n); }));
        CHECK(ran_few(groups, [&] { check_gemm<dev, C, C, R>(m, k, n); }));
        CHECK(ran_few(groups, [&] { check_gemm<dev, R, R, C>(m, k, n); }));
        CHECK(ran_few(groups, [&] { check_gemm<dev, C, R, C>(m, k, n); }));
        CHECK(ran_few(groups, [&] { check_gemm<dev, R, C, C>(m, k, n); }));
        CHECK(ran_few(groups, [&] { check_gemm<dev, C, C, C>(m, k, n); }));
    }
    // Past the bound, the gemm shaders; with the bound at 1, none of this.
    const std::size_t f = mtl5_vulkan_sgemmfew_submissions();
    check_gemm<dev, R, R, R>(70, 45, 17);
    mtl5_vulkan_set_few_columns(1);
    check_gemm<dev, R, R, R>(70, 45, 2);
    CHECK(mtl5_vulkan_sgemmfew_submissions() == f);
    mtl5_vulkan_set_few_columns(bound);
    mtl5_vulkan_set_few_min_inner(inner);
}

TEST_CASE("vulkan: a few columns by A's rows with a short inner index run the gemm (#1197)", "[vulkan][1197]") {
    // sgemmfew.comp's default variant computes 4 rows a workgroup whatever k
    // is: with k below 128 the gemm was faster, and a tall product was one
    // dispatch long enough to lose the Adreno 623. Its TRANSPOSED variant, for
    // an A with adjacent columns, still runs at any k.
    require_vulkan();
    using R = tag::row_major;
    using C = tag::col_major;
    const std::size_t bound = mtl5_vulkan_set_few_columns(8);
    const std::size_t inner = mtl5_vulkan_set_few_min_inner(128);
    // The sgemmfew and the sgemm submissions that `run` makes.
    auto counts = [] {
        return std::array<std::size_t, 2>{mtl5_vulkan_sgemmfew_submissions(), mtl5_vulkan_sgemm_submissions()};
    };
    auto ran = [&](auto&& run) {
        const auto before = counts();
        run();
        const auto after = counts();
        return std::array<std::size_t, 2>{after[0] - before[0], after[1] - before[1]};
    };
    for (const std::size_t n : {std::size_t{2}, std::size_t{8}}) {
        INFO("n = " << n);
        // By rows: the gemm below 128, sgemmfew from 128 on.
        CHECK(ran([&] { check_gemm<dev, R, R, R>(200, 4, n); }) == std::array<std::size_t, 2>{0, 1});
        CHECK(ran([&] { check_gemm<dev, R, R, R>(200, 127, n); }) == std::array<std::size_t, 2>{0, 1});
        CHECK(ran([&] { check_gemm<dev, R, R, R>(200, 128, n); }) == std::array<std::size_t, 2>{1, 0});
        // TRANSPOSED: sgemmfew at a short k too.
        CHECK(ran([&] { check_gemm<dev, C, R, R>(200, 4, n); }) == std::array<std::size_t, 2>{1, 0});
    }
    // A short k stays on sgemmfew where the gemm cannot run the product: 2
    // rows times a column-major B of 65535 * 128 + 1 columns is C^T = B^T A^T
    // by B's rows for sgemmfew, but the gemm's tiles across would be 65536,
    // past the 65535 workgroups Vulkan guarantees (review of #1197).
    // Its 2,097,121 workgroups go in blocks within the dispatch budget: in
    // one dispatch they took about 3 s on the Adreno 623 and lost the device.
    const std::size_t wide = std::size_t{65535} * 128 + 1;
    CHECK_NOTHROW(check_gemm<dev, R, C, R>(2, 2, wide));
    // The blocks: 50 workgroups of 4 rows at k = 128, each counted as
    // 2 * 64 * (128 + 650) FLOPs. A budget of 10 workgroups' gives 5 dispatches
    // a group of columns, a budget of 0 one dispatch a workgroup.
    struct budget_guard {
        double previous;
        ~budget_guard() { mtl5_vulkan_set_dispatch_budget(previous); }
    } guard{mtl5_vulkan_set_dispatch_budget(10 * 2.0 * 64.0 * (128 + 650))};
    CHECK(ran([&] { check_gemm<dev, R, R, R>(200, 128, 4); }) == std::array<std::size_t, 2>{5, 0});
    CHECK(ran([&] { check_gemm<dev, R, R, R>(199, 128, 8); }) == std::array<std::size_t, 2>{5, 0});
    mtl5_vulkan_set_dispatch_budget(0);
    CHECK(ran([&] { check_gemm<dev, R, R, R>(20, 128, 2); }) == std::array<std::size_t, 2>{5, 0});
    // TRANSPOSED is not split.
    CHECK(ran([&] { check_gemm<dev, C, R, R>(200, 128, 4); }) == std::array<std::size_t, 2>{1, 0});
    mtl5_vulkan_set_few_columns(bound);
    mtl5_vulkan_set_few_min_inner(inner);
}

TEST_CASE("vulkan: a long inner index runs the default variants, not TRANSPOSED (review of #1160)",
          "[vulkan][1160]") {
    // Each invocation of a TRANSPOSED variant sums half of the inner index
    // for one row. With 2 rows and k = 2^24 that was one dispatch of about
    // 3 s on the Adreno 623, whose driver loses the device after about one.
    // Past k = 2^19, the default variants run, whose 64 invocations share a
    // row, here reading a column-major A by its strided rows.
    require_vulkan();
    using R = tag::row_major;
    using C = tag::col_major;
    const std::size_t bound = mtl5_vulkan_set_few_columns(8);
    const std::size_t at = std::size_t{1} << 19;
    for (const std::size_t n : {std::size_t{1}, std::size_t{2}}) {
        INFO("n = " << n);
        std::size_t t = mtl5_vulkan_transposed_submissions();
        check_gemm<dev, C, R, R>(2, at, n);   // the longest the variants run
        CHECK(mtl5_vulkan_transposed_submissions() - t == 1);
        t = mtl5_vulkan_transposed_submissions();
        const std::size_t f = mtl5_vulkan_sgemmfew_submissions(), v = mtl5_vulkan_sgemv_submissions();
        check_gemm<dev, C, R, R>(2, at + 1, n);
        CHECK(mtl5_vulkan_transposed_submissions() == t);
        CHECK(mtl5_vulkan_sgemmfew_submissions() + mtl5_vulkan_sgemv_submissions() - f - v == 1);
    }
    mtl5_vulkan_set_few_columns(bound);
}

TEST_CASE("vulkan: operands at offsets inside larger buffers", "[vulkan][1022]") {
    // The shaders bind whole buffers and take each operand's element offset
    // as a push constant: matrices viewed at an offset must be read and
    // written there, and nothing around them touched.
    require_vulkan();
    const auto A = filled<tag::row_major>(6, 5, 1);
    const auto B = filled<tag::col_major>(5, 7, 2);
    mat::dense2D<float> ref(6, 7);
    mult(A, B, ref);

    // One buffer holding A at 3, B at 40 and C at 101, every other element a
    // nonzero sentinel, so a store outside C would show.
    vec::dense_vector<float> sentinel(300);
    for (std::size_t i = 0; i < 300; ++i) sentinel(i) = 42.0f;
    vec_in<dev> pool = copy_to<dev>(sentinel);
    mat_in<dev> dA(6, 5, vulkan::offset(pool.data(), 3));
    mat_in<dev, tag::col_major> dB(5, 7, vulkan::offset(pool.data(), 40));
    mat_in<dev> dC(6, 7, vulkan::offset(pool.data(), 101));
    copy(A, dA);
    copy(B, dB);
    mult(dA, dB, dC);
    CHECK(close(to_host(dC), ref));
    const auto all = to_host(pool);
    for (std::size_t i = 0; i < 3; ++i) CHECK(all(i) == 42.0f);       // before A
    for (std::size_t i = 75; i < 101; ++i) CHECK(all(i) == 42.0f);    // between B (40..74) and C
    for (std::size_t i = 143; i < 150; ++i) CHECK(all(i) == 42.0f);   // after C (101..142), before x

    vec_in<dev> dx(7, vulkan::offset(pool.data(), 150));
    vec_in<dev> dy(6, vulkan::offset(pool.data(), 160));
    const vec::dense_vector<float> x = {1.0f, -1.0f, 2.0f, 0.0f, 3.0f, -2.0f, 1.0f};
    copy(x, dx);
    vec::dense_vector<float> y6(6);
    mult(ref, x, y6);
    mult(dC, dx, dy);
    const auto y = to_host(dy);
    for (std::size_t i = 0; i < 6; ++i) CHECK(std::abs(y(i) - y6(i)) <= 1e-3f);
}

TEST_CASE("vulkan: mult of matrices at the edges", "[vulkan][1022]") {
    require_vulkan();
    SECTION("an empty inner dimension gives zeros") {
        mat_in<dev> A(3, 0), B(0, 2);
        mat_in<dev> C = copy_to<dev>(filled<tag::row_major>(3, 2, 4));
        mult(A, B, C);
        const auto h = to_host(C);
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 2; ++j) CHECK(h(i, j) == 0.0f);
    }
    SECTION("an empty inner dimension gives zeros in unmapped device memory") {
        unmapped_device_memory unmapped;
        mat_in<dev> A(3, 0), B(0, 2);
        mat_in<dev> C = copy_to<dev>(filled<tag::row_major>(3, 2, 4));
        mult(A, B, C);
        const auto h = to_host(C);
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 2; ++j) CHECK(h(i, j) == 0.0f);
    }
    SECTION("an empty result writes nothing") {
        mat_in<dev> A(0, 3), B(3, 2), C(0, 2);
        mult(A, B, C);
        CHECK(C.num_rows() == 0);
    }
    SECTION("C the same matrix as an operand goes through a temporary") {
        const auto A = filled<tag::row_major>(20, 20, 1);
        const auto B = filled<tag::row_major>(20, 20, 2);
        mat::dense2D<float> ref(20, 20);
        mult(A, B, ref);
        mat_in<dev> dA = copy_to<dev>(A);
        const auto dB = copy_to<dev>(B);
        mult(dA, dB, dA);
        CHECK(close(to_host(dA), ref));
    }
    SECTION("mismatched dimensions throw") {
        // Through the backend wrapper, which checks in every build: mult
        // asserts the dimensions first, which aborts a build without NDEBUG.
        mat_in<dev> A(3, 2), B(3, 2), C(3, 2);
        CHECK_THROWS_AS(interface::vulkan::gemm(A, B, C), std::invalid_argument);
    }
}

TEST_CASE("vulkan: mult of a matrix and a vector runs on the GPU", "[vulkan][1022]") {
    require_vulkan();
    check_gemv<tag::row_major, dev>(5, 3);
    check_gemv<tag::col_major, dev>(5, 3);
    check_gemv<tag::col_major, shrd>(5, 3);
    // Rows longer than the 64-wide workgroup, and many rows.
    check_gemv<tag::row_major, dev>(300, 200);
    check_gemv<tag::col_major, dev>(1000, 70);
    check_gemv<tag::col_major, dev>(64, 500);    // the transposed variant: one whole group (#1159)
    check_gemv<tag::col_major, dev>(65, 1);      // a group of one row after it
    SECTION("an empty inner dimension gives zeros") {
        mat_in<dev> A(2, 0);
        vec_in<dev> e(0);
        vec_in<dev> y = copy_to<dev>(vec::dense_vector<float>{5.0f, 6.0f});
        mult(A, e, y);
        CHECK(to_host(y)(1) == 0.0f);
    }
}

TEST_CASE("vulkan: double takes the host path in shared memory", "[vulkan][1022]") {
    // The shaders compute in float: double never reaches them. Shared memory
    // is host-accessible, so the host kernels compute it in place.
    require_vulkan();
    const auto A = filled<tag::row_major, double>(3, 2, 1);
    const auto B = filled<tag::row_major, double>(2, 3, 2);
    mat::dense2D<double> ref(3, 3);
    mult(A, B, ref);
    const auto sA = copy_to<shrd>(A);
    const auto sB = copy_to<shrd>(B);
    mat_in<shrd, tag::row_major, double> sC(3, 3);
    namespace dt = detail::dispatch_trace;
    dt::reset();
    mult(sA, sB, sC);
    CHECK(dt::count(dt::path::gemm_vulkan) == 0);
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j) CHECK(sC(i, j) == ref(i, j));
}

TEST_CASE("vulkan: shared and device operands both reach the shaders, not the host loop", "[vulkan][1022]") {
    require_vulkan();
    namespace dt = detail::dispatch_trace;
    const auto A = filled<tag::row_major>(3, 3, 1);
    const vec::dense_vector<float> x = {1.0f, 2.0f, 3.0f};

    dt::reset();
    const auto sA = copy_to<shrd>(A);
    mat_in<shrd> sC(3, 3);
    mult(sA, sA, sC);   // host-accessible, so it enters the Matrix overload
    const auto sx = copy_to<shrd>(x);
    vec_in<shrd> sy(3);
    mult(sA, sx, sy);
    CHECK(dt::count(dt::path::gemm_vulkan) == 1);
    CHECK(dt::count(dt::path::gemv_vulkan) == 1);
    CHECK(dt::count(dt::path::gemm_generic) == 0);
    CHECK(dt::count(dt::path::gemv_generic) == 0);

    dt::reset();
    const auto dA = copy_to<dev>(A);
    mat_in<dev> dC(3, 3);
    mult(dA, dA, dC);
    CHECK(dt::count(dt::path::gemm_vulkan) == 1);
}

// Only without MTL5_PREFERRED_RUNTIME, which names another runtime on purpose.
#if !defined(MTL5_PREFERRED_RUNTIME)
TEST_CASE("vulkan: device<> names Vulkan in a Vulkan build", "[vulkan][1022]") {
    STATIC_REQUIRE(std::is_same_v<runtime::preferred, vulkan>);
    STATIC_REQUIRE(std::is_same_v<memory_space::device<>, dev>);
    STATIC_REQUIRE(std::is_same_v<memory_space::shared<>, shrd>);
    require_vulkan();
    vec_in<memory_space::device<>> d(2);
    CHECK(to_host(d)(1) == 0.0f);
}
#endif

TEST_CASE("vulkan: a pinned operand stays on the host path", "[vulkan][1022]") {
    // pinned<vulkan> is host memory named by a pointer, which a shader cannot
    // bind: the product runs on the host, with the shared operands read
    // through their host addresses.
    using pin = memory_space::pinned<vulkan>;
    STATIC_REQUIRE(!interface::vulkan::gemv_dispatches_v<void, mat_in<shrd>, vec_in<pin>, vec_in<shrd>>);
    STATIC_REQUIRE(!interface::vulkan::gemm_dispatches_v<void, mat_in<shrd>, mat_in<pin>, mat_in<shrd>>);
    require_vulkan();
    namespace dt = detail::dispatch_trace;
    mat_in<shrd> A(1, 1);
    A(0, 0) = 3.0f;
    float xbuf[1] = {2.0f};
    vec_in<pin> x(1, xbuf);
    vec_in<shrd> y(1);
    dt::reset();
    mult(A, x, y);
    CHECK(y[0] == 6.0f);
    CHECK(dt::count(dt::path::gemv_vulkan) == 0);
}

// Over-aligned element types, opted into zero-filled memory as a program would.
struct alignas(128) wide_element { float v[32]; };
struct alignas(64) line_element { float v[16]; };
template <> struct mtl::zero_fill_is_value_init<wide_element> : std::true_type {};
template <> struct mtl::zero_fill_is_value_init<line_element> : std::true_type {};

namespace {
// A space a program might define over mapped Vulkan memory, naming it by a
// pointer rather than a runtime::vulkan buffer (review of #1047).
struct mapped_pointer_space {
    using runtime = mtl::runtime::vulkan;
    static constexpr bool host_accessible   = true;
    static constexpr bool device_accessible = true;
    static constexpr const char* name = "mapped_pointer";
};
} // namespace

TEST_CASE("vulkan: only spaces named by a Vulkan buffer reach the shaders (review of #1047)", "[vulkan][1022]") {
    // A pointer-named space cannot be bound as a buffer: it stays on the host
    // path instead of failing to compile inside the backend.
    using P = mapped_pointer_space;
    STATIC_REQUIRE(!interface::vulkan::gemm_dispatches_v<void, mat_in<P>, mat_in<P>, mat_in<P>>);
    STATIC_REQUIRE(!interface::vulkan::gemv_dispatches_v<void, mat_in<P>, vec_in<P>, vec_in<P>>);
    STATIC_REQUIRE(interface::vulkan::gemm_dispatches_v<void, mat_in<shrd>, mat_in<dev>, mat_in<shrd>>);
    require_vulkan();   // so a run without a device reports every case skipped
}

TEST_CASE("vulkan: shared memory holds only types its mapping can align (review of #1047)", "[vulkan][1022]") {
    // vkMapMemory's pointer is aligned to minMemoryMapAlignment, at least 64.
    STATIC_REQUIRE(!AllocatingMemorySpace<shrd, wide_element>);
    STATIC_REQUIRE(AllocatingMemorySpace<shrd, line_element>);
    STATIC_REQUIRE(AllocatingMemorySpace<dev, wide_element>);   // never addressed by the host
    require_vulkan();   // so a run without a device reports every case skipped
}

TEST_CASE("vulkan: the C entry points accept empty products (review of #1047)", "[vulkan][1022]") {
    // The C++ wrappers return before calling them, but the entry points are
    // declared for direct use: an empty result must be a no-op, not a
    // division by an empty grid.
    require_vulkan();
    const vec::dense_vector<float> seed = {1.0f, 2.0f, 3.0f, 4.0f};
    vec_in<dev> buf = copy_to<dev>(seed);
    const auto h = buf.data();
    auto unchanged = [&] {
        const auto now = to_host(buf);
        for (std::size_t i = 0; i < 4; ++i)
            if (!(now(i) == seed(i))) return false;
        return true;
    };
    CHECK(mtl5_vulkan_sgemv(0, 0, 3, h.object, 0, 0, 3, h.object, 0, h.object, 0) == 0);
    CHECK(unchanged());
    CHECK(mtl5_vulkan_sgemm(0, 0, 0, 2, 3, h.object, 0, 0, 3, h.object, 0, 3, 2, h.object, 0) == 0);
    CHECK(unchanged());
    CHECK(mtl5_vulkan_sgemm(0, 0, 2, 0, 3, h.object, 0, 2, 3, h.object, 0, 3, 0, h.object, 0) == 0);
    CHECK(unchanged());
}

TEST_CASE("vulkan: running out of memory is bad_alloc, any other failure runtime_error (review of #1047)", "[vulkan][1022]") {
    // Faults injected into the Vulkan layer (mtl5_vulkan_inject_fault) take
    // the failure paths no working device reaches.
    require_vulkan();
    SECTION("device memory that runs out, on every memory type") {
        mtl5_vulkan_inject_fault(1);
        CHECK_THROWS_AS(vec_in<dev>(4), std::bad_alloc);
        CHECK(mtl5_vulkan_last_error_code() == 2);
        CHECK(vulkan::available());     // running out does not disable the backend
        vec_in<dev> d(4);               // and the next allocation succeeds
        CHECK(to_host(d)(3) == 0.0f);
    }
    SECTION("a Vulkan failure while zero-filling a new buffer") {
        // Unmapped device memory is zero-filled by a submission, whose fence
        // reset is made to fail with VK_ERROR_UNKNOWN: not memory exhaustion.
        unmapped_device_memory unmapped;
        mtl5_vulkan_inject_fault(2);
        CHECK_THROWS_AS(vec_in<dev>(4), std::runtime_error);
        CHECK(mtl5_vulkan_last_error_code() != 2);
        CHECK(vulkan::available());     // no submission was made, so none is lost
        vec_in<dev> d(4);
        CHECK(to_host(d)(0) == 0.0f);
    }
    SECTION("a copy whose staging buffer runs out") {
        // Unmapped device memory is written through a staging buffer, whose
        // allocation is made to run out: the copy raises bad_alloc too.
        unmapped_device_memory unmapped;
        vec_in<dev> d(4);
        mtl5_vulkan_inject_fault(1);
        CHECK_THROWS_AS(copy(vec::dense_vector<float>{1.0f, 2.0f, 3.0f, 4.0f}, d), std::bad_alloc);
        copy(vec::dense_vector<float>{1.0f, 2.0f, 3.0f, 4.0f}, d);   // and then succeeds
        CHECK(to_host(d)(3) == 4.0f);
    }
    SECTION("a Vulkan failure in a product") {
        const auto A = filled<tag::row_major>(4, 4, 1);
        const auto dA = copy_to<dev>(A);
        mat_in<dev> dC(4, 4);
        mtl5_vulkan_inject_fault(2);
        CHECK_THROWS_AS(mult(dA, dA, dC), std::runtime_error);
        mat::dense2D<float> ref(4, 4);
        mult(A, A, ref);
        mult(dA, dA, dC);               // the backend still works
        CHECK(close(to_host(dC), ref));
    }
    mtl5_vulkan_inject_fault(0);
}

namespace {
// A space that describes caller-owned Vulkan buffers and allocates nothing
// (review of #1047): containers in it are views, built from a handle.
struct borrowed_vulkan_space {
    using runtime = mtl::runtime::vulkan;
    static constexpr bool host_accessible   = false;
    static constexpr bool device_accessible = true;
    static constexpr const char* name = "borrowed_vulkan";
    template <typename T> using handle_type = mtl::runtime::vulkan::buffer<T>;
    template <typename H>
    static H offset(H h, std::size_t i) { return mtl::runtime::vulkan::offset(h, i); }
};
} // namespace

TEST_CASE("vulkan: a borrowed result, disjoint or overlapping an operand (review of #1047)", "[vulkan][1022]") {
    using B = borrowed_vulkan_space;
    STATIC_REQUIRE(interface::vulkan::gemm_dispatches_v<void, mat_in<dev>, mat_in<dev>, mat_in<B>>);
    STATIC_REQUIRE(interface::vulkan::gemv_dispatches_v<void, mat_in<dev>, vec_in<dev>, vec_in<B>>);
    require_vulkan();
    const auto A = filled<tag::row_major>(3, 3, 1);
    mat::dense2D<float> ref(3, 3);
    mult(A, A, ref);
    const auto dA = copy_to<dev>(A);
    vec_in<dev> pool(9);
    mat_in<B> C(3, 3, pool.data());   // disjoint from A: the direct path
    interface::vulkan::gemm(dA, dA, C);
    CHECK(close(to_host(mat_in<dev>(copy_to<dev>(to_host(C)))), ref));
    // A borrowed result over A's own storage: computed through a temporary in
    // device memory and copied back by handle.
    auto dA2 = copy_to<dev>(A);
    mat_in<B> overlapping(3, 3, dA2.data());
    interface::vulkan::gemm(dA2, dA2, overlapping);
    CHECK(close(to_host(dA2), ref));

    // Empty operands overlap nothing, even with a handle inside C's range:
    // C = 0, with no false overlap reported.
    mat_in<B> empty_a(3, 0, vulkan::offset(pool.data(), 1));
    mat_in<B> empty_b(0, 3, vulkan::offset(pool.data(), 2));
    CHECK_NOTHROW(interface::vulkan::gemm(empty_a, empty_b, C));
    const auto zeroed = to_host(pool);
    for (std::size_t i = 0; i < 9; ++i) CHECK(zeroed(i) == 0.0f);

    vec_in<dev> ybuf(3);
    vec_in<B> y(3, ybuf.data());
    const auto dx = copy_to<dev>(vec::dense_vector<float>{1.0f, 0.0f, -1.0f});
    interface::vulkan::gemv(dA, dx, y);
    vec::dense_vector<float> yref(3);
    mult(A, vec::dense_vector<float>{1.0f, 0.0f, -1.0f}, yref);
    const auto yh = to_host(ybuf);
    for (std::size_t i = 0; i < 3; ++i) CHECK(std::abs(yh(i) - yref(i)) <= 1e-4f);
}

TEST_CASE("vulkan: the C entry points zero the result for an empty inner dimension (review of #1047)", "[vulkan][1022]") {
    // The operands of an empty inner dimension may be value-initialized
    // handles, which name no buffer: they must not be read.
    require_vulkan();
    vec_in<dev> out = copy_to<dev>(vec::dense_vector<float>{5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f});
    const auto h = out.data();
    CHECK(mtl5_vulkan_sgemm(0, 0, 2, 3, 0, nullptr, 0, 2, 0, nullptr, 0, 0, 3, h.object, h.offset) == 0);
    auto back = to_host(out);
    for (std::size_t i = 0; i < 6; ++i) CHECK(back(i) == 0.0f);
    copy(vec::dense_vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, out);
    CHECK(mtl5_vulkan_sgemv(0, 4, 0, nullptr, 0, 4, 0, nullptr, 0, h.object, h.offset) == 0);
    back = to_host(out);
    for (std::size_t i = 0; i < 4; ++i) CHECK(back(i) == 0.0f);
    CHECK(back(4) == 5.0f);   // beyond y: untouched
}

namespace {
// Parameter bundles derived from the library's, as a program might write them
// (review of #1047): dispatch admits them, so the aliasing path must compile.
struct derived_mat_params : mat::parameters<tag::col_major> {
    using memory_space = ::mtl::memory_space::device<::mtl::runtime::vulkan>;
};
struct derived_vec_params : vec::parameters<> {
    using memory_space = ::mtl::memory_space::device<::mtl::runtime::vulkan>;
};
} // namespace

TEST_CASE("vulkan: results with derived parameter bundles (review of #1047)", "[vulkan][1022]") {
    using DM = mat::dense2D<float, derived_mat_params>;
    using DV = vec::dense_vector<float, derived_vec_params>;
    STATIC_REQUIRE(interface::vulkan::gemm_dispatches_v<void, mat_in<dev>, mat_in<dev>, DM>);
    STATIC_REQUIRE(interface::vulkan::gemv_dispatches_v<void, mat_in<dev>, vec_in<dev>, DV>);
    require_vulkan();
    const auto A = filled<tag::row_major>(3, 3, 1);
    mat::dense2D<float> ref(3, 3);
    mult(A, A, ref);
    const auto dA = copy_to<dev>(A);
    DM C(3, 3);
    interface::vulkan::gemm(dA, dA, C);
    // to_host rebinds only the library's own bundles: read back through a
    // device matrix of the same orientation.
    mat_in<dev, tag::col_major> C2(3, 3);
    copy(C, C2);
    const auto hC = to_host(C2);
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j) CHECK(std::abs(hC(i, j) - ref(i, j)) <= 1e-4f);
    DV y(3);
    interface::vulkan::gemv(dA, copy_to<dev>(vec::dense_vector<float>{1.0f, 0.0f, -1.0f}), y);
    vec::dense_vector<float> yref(3);
    mult(A, vec::dense_vector<float>{1.0f, 0.0f, -1.0f}, yref);
    vec_in<dev> y2(3);
    copy(y, y2);
    const auto hy = to_host(y2);
    for (std::size_t i = 0; i < 3; ++i) CHECK(std::abs(hy(i) - yref(i)) <= 1e-4f);
}

TEST_CASE("vulkan: a large product runs as row blocks, each its own submission", "[vulkan][1022]") {
    // A GPU driver resets a job that runs too long (about a second on the
    // Adreno 623), so sgemm splits a product into submissions within a FLOP
    // budget: blocks of rows of tiles, and parts of the inner index when one
    // row of tiles is already too much. The budget counts the work the shader
    // does: every invocation of a 64 x 128 tile runs all its steps of k, so
    // a row of tiles costs 2 * 64 * 128 = 16384 FLOPs per step of k and per
    // 128 columns. The result must not change, in either orientation of C,
    // or when the product is computed as C^T. check_gemm takes m, k, n.
    require_vulkan();
    struct budget_guard {
        double previous = mtl5_vulkan_set_dispatch_budget(1.0);
        ~budget_guard() { mtl5_vulkan_set_dispatch_budget(previous); }
    } guard;
    // The number of submissions each product takes.
    auto submissions = [](auto&& run) {
        const std::size_t before = mtl5_vulkan_sgemm_submissions();
        run();
        return mtl5_vulkan_sgemm_submissions() - before;
    };
    using R = tag::row_major;
    using C = tag::col_major;
    // 300 x 45 x 33: 5 rows of tiles, one tile across, 16384 * 45 = 737280
    // FLOPs per row of tiles.
    mtl5_vulkan_set_dispatch_budget(737280.0);
    CHECK(submissions([] { check_gemm<dev, R, C, R>(300, 45, 33); }) == 5);   // staged: one row of tiles each
    CHECK(submissions([] { check_gemm<dev, C, R, C>(45, 45, 300); }) == 5);   // C^T: blocks of C's columns
    CHECK(submissions([] { check_gemm<dev, C, C, R>(33, 45, 300); }) == 5);   // C^T = B^T A^T: blocks of C's columns
    // ... and as C^T, 300 x 45 x 33 is one row of tiles three tiles across,
    // 3 * 737280 FLOPs: k splits into 3 parts of 15 steps.
    CHECK(submissions([] { check_gemm<dev, C, C, R>(300, 45, 33); }) == 3);
    // Two rows of tiles per block: 128, 128 and 44 rows.
    mtl5_vulkan_set_dispatch_budget(2 * 737280.0);
    CHECK(submissions([] { check_gemm<dev, R, R, R>(300, 45, 33); }) == 3);
    // Just under one row of tiles: k in 2 parts (23 and 22 steps), then one
    // row of tiles per block.
    mtl5_vulkan_set_dispatch_budget(737279.0);
    CHECK(submissions([] { check_gemm<dev, R, R, R>(300, 45, 33); }) == 10);
    CHECK(submissions([] { check_gemm<dev, R, C, R>(300, 45, 33); }) == 10);   // staged
    CHECK(submissions([] { check_gemm<shrd, R, R, R>(64, 45, 128); }) == 2);   // exactly one tile, k in 2 parts
    // A product within the budget is one submission, even when m is not a
    // multiple of the tile (review of #1050); one just over it splits into
    // blocks. 160 x 9 x 21 is 3 rows of tiles, 3 * 16384 * 9 = 442368 FLOPs.
    mtl5_vulkan_set_dispatch_budget(442368.0);
    CHECK(submissions([] { check_gemm<dev, R, R, R>(160, 9, 21); }) == 1);
    mtl5_vulkan_set_dispatch_budget(442367.0);
    CHECK(submissions([] { check_gemm<dev, R, R, R>(160, 9, 21); }) == 2);   // 128 rows, then 32
    // A budget far beyond any product is one submission, without overflow;
    // one that is not a number is the smallest: one row of tiles and one
    // step of k (review of #1050).
    mtl5_vulkan_set_dispatch_budget(1e300);
    CHECK(submissions([] { check_gemm<dev, R, R, R>(160, 9, 21); }) == 1);
    mtl5_vulkan_set_dispatch_budget(std::numeric_limits<double>::quiet_NaN());
    CHECK(submissions([] { check_gemm<dev, R, R, R>(160, 9, 21); }) == 27);   // 3 rows of tiles, 9 steps each
}

// Sets the split of the inner index (#1222) for a test, and restores it.
struct split_scope {
    std::size_t workgroups, steps;
    split_scope(std::size_t w, std::size_t s)
        : workgroups(mtl5_vulkan_set_split_k(w)), steps(mtl5_vulkan_set_split_min_steps(s)) {}
    ~split_scope() {
        mtl5_vulkan_set_split_k(workgroups);
        mtl5_vulkan_set_split_min_steps(steps);
    }
};

// The products that ran split during check_gemm<Space, OA, OB, OC>(m, k, n).
template <typename Space, typename OA, typename OB, typename OC>
std::size_t split_runs_of(std::size_t m, std::size_t k, std::size_t n) {
    const std::size_t before = mtl5_vulkan_sgemm_split_runs();
    check_gemm<Space, OA, OB, OC>(m, k, n);
    return mtl5_vulkan_sgemm_split_runs() - before;
}

// The slices check_gemm<dev, row_major x 3>(m, k, n) ran in; 0 when whole.
std::size_t slices_of(std::size_t m, std::size_t k, std::size_t n) {
    using R = tag::row_major;
    return split_runs_of<dev, R, R, R>(m, k, n) == 1 ? mtl5_vulkan_sgemm_split_last_slices() : 0;
}

TEST_CASE("vulkan: a product of few tiles splits its inner index, with the host's result (#1222)",
          "[vulkan][1222]") {
    // 128 x 128 is two 64 x 128 tiles. Aiming at 8 workgroups, it splits
    // into 4 slices when k has 4 of 64 steps, fewer when k is shorter, and
    // none below two. The entries are integers in [-3, 3] and k < 1000, so
    // every partial sum is exact in float: the slices' sums, added in any
    // order, give the host's result exactly (close() allows 1e-4).
    require_vulkan();
    using R = tag::row_major;
    using C = tag::col_major;
    split_scope scope(8, 64);
    CHECK(slices_of(128, 256, 128) == 4);    // 4 slices of 64
    CHECK(slices_of(128, 257, 128) == 3);    // 3 of 86, 86, 85: in 4 the last would have 62
    CHECK(slices_of(128, 130, 128) == 2);    // 2 slices of 65
    CHECK(slices_of(100, 999, 70) == 4);     // two partial tiles, 4 slices, the last 249
    CHECK(slices_of(64, 999, 100) == 8);     // one partial tile, 8 slices, the last 124
    CHECK(split_runs_of<shrd, R, R, R>(65, 300, 129) == 1);    // 4 partial tiles, 2 slices
    CHECK(split_runs_of<dev, C, R, R>(70, 300, 90) == 1);      // A transposed, direct
    CHECK(split_runs_of<dev, R, R, C>(90, 300, 70) == 1);      // C^T, swapped back to C = A B
    CHECK(split_runs_of<dev, R, R, R>(128, 127, 128) == 0);    // under two slices of 64
    CHECK(split_runs_of<dev, R, C, R>(70, 300, 90) == 0);      // staged: not split
    CHECK(split_runs_of<dev, R, R, R>(256, 300, 512) == 0);    // 16 tiles: enough already
    {
        split_scope off(0, 64);
        CHECK(split_runs_of<dev, R, R, R>(128, 256, 128) == 0);
    }
}

TEST_CASE("vulkan: a split product adds its slices in order, close to the host (#1222)", "[vulkan][1222]") {
    // Entries that are not integers, so the slices round as a split sum does.
    require_vulkan();
    split_scope scope(16, 32);
    const std::size_t m = 70, k = 500, n = 150;
    mat_in<memory_space::host, tag::row_major> A(m, k), B(k, n), ref(m, n);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t l = 0; l < k; ++l) A(i, l) = float(int((i * 3 + l * 5) % 11) - 5) / 7.0f;
    for (std::size_t l = 0; l < k; ++l)
        for (std::size_t j = 0; j < n; ++j) B(l, j) = float(int((l * 7 + j * 2) % 13) - 6) / 3.0f;
    mult(A, B, ref);
    const auto dA = copy_to<dev>(A);
    const auto dB = copy_to<dev>(B);
    mat_in<dev, tag::row_major> split(m, n), whole(m, n);
    const std::size_t before = mtl5_vulkan_sgemm_split_runs();
    mult(dA, dB, split);
    CHECK(mtl5_vulkan_sgemm_split_runs() - before == 1);
    {
        split_scope off(0, 32);
        mult(dA, dB, whole);
    }
    CHECK(mtl5_vulkan_sgemm_split_runs() - before == 1);
    CHECK(close(to_host(split), ref, 2e-3f));
    CHECK(close(to_host(split), to_host(whole), 2e-3f));
    // A larger scratch, then a smaller product again: the scratch is reused.
    check_gemm<dev, tag::row_major, tag::row_major, tag::row_major>(128, 900, 128);
    check_gemm<dev, tag::row_major, tag::row_major, tag::row_major>(64, 200, 64);
    CHECK(mtl5_vulkan_sgemm_split_runs() - before == 3);
}

TEST_CASE("vulkan: a split whose sum would exceed the workgroup counts runs whole (review of #1222)",
          "[vulkan][1222]") {
    // The sum takes a workgroup per 8 rows, so 8 L rows fit a device's L
    // workgroups in y and 8 L + 1 do not, though their gemm's tiles of 64
    // rows do. With a target one over their tiles, both would split in two.
    // On lavapipe and the Adreno 623, L = 65535: 524280 and 524281 rows.
    require_vulkan();
    using R = tag::row_major;
    const std::size_t L = mtl5_vulkan_max_workgroup_count(1), rows = 8 * L + 1, k = 9;
    if (rows * k * sizeof(float) > mtl5_vulkan_max_buffer_bytes())
        SKIP("a " << rows << " x " << k << " operand does not fit one binding");
    // One block of rows, whatever the dispatch budget: a split needs it, and
    // with a large L the default budget would cut these products into blocks.
    struct budget_guard {
        double previous = mtl5_vulkan_set_dispatch_budget(1e300);
        ~budget_guard() { mtl5_vulkan_set_dispatch_budget(previous); }
    } one_block;
    split_scope scope((rows + 63) / 64 + 1, 1);
    CHECK(split_runs_of<dev, R, R, R>(rows - 1, k, 2) == 1);
    CHECK(split_runs_of<dev, R, R, R>(rows, k, 2) == 0);
}

TEST_CASE("vulkan: the fence poll before a blocking wait is a setting (#1222)", "[vulkan][1222]") {
    // Polled, blocked at once, or polled for longer than the work: the same
    // results, and the setter returns the previous value.
    require_vulkan();
    const std::size_t previous = mtl5_vulkan_set_fence_poll(0);
    struct restore {
        std::size_t us;
        ~restore() { mtl5_vulkan_set_fence_poll(us); }
    } guard{previous};
    check_gemm<dev, tag::row_major, tag::row_major, tag::row_major>(128, 256, 128);
    CHECK(mtl5_vulkan_set_fence_poll(1) == 0);
    check_gemm<dev, tag::row_major, tag::row_major, tag::row_major>(128, 256, 128);
    CHECK(mtl5_vulkan_set_fence_poll(1000000) == 1);
    check_gemm<dev, tag::row_major, tag::row_major, tag::row_major>(128, 256, 128);
    check_gemv<tag::row_major, dev>(300, 200);
    CHECK(mtl5_vulkan_set_fence_poll(previous) == 1000000);
}

TEST_CASE("vulkan: a product split along k has the same bits as one submission", "[vulkan][1022]") {
    // Each part of the inner index after the first continues the sums the
    // earlier parts left in C, so the products are added in the same order
    // as in one submission. The entries here are not integers, so a sum in
    // another order would round differently.
    require_vulkan();
    struct budget_guard {
        double previous = mtl5_vulkan_set_dispatch_budget(1e300);
        ~budget_guard() { mtl5_vulkan_set_dispatch_budget(previous); }
    } guard;
    auto run = [](auto orientation_b) {
        using OB = decltype(orientation_b);
        const std::size_t m = 70, k = 37, n = 150;
        mat_in<memory_space::host, tag::row_major> A(m, k);
        mat_in<memory_space::host, OB> B(k, n);
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t l = 0; l < k; ++l) A(i, l) = float(int((i * 3 + l * 5) % 11) - 5) / 7.0f;
        for (std::size_t l = 0; l < k; ++l)
            for (std::size_t j = 0; j < n; ++j) B(l, j) = float(int((l * 7 + j * 2) % 13) - 6) / 3.0f;
        const auto dA = copy_to<dev>(A);
        const auto dB = copy_to<dev>(B);
        mat_in<dev, tag::row_major> whole(m, n), parts(m, n);
        mtl5_vulkan_set_dispatch_budget(1e300);
        mult(dA, dB, whole);
        mtl5_vulkan_set_dispatch_budget(std::numeric_limits<double>::quiet_NaN());   // one step of k per submission
        mult(dA, dB, parts);
        const auto hw = to_host(whole);
        const auto hp = to_host(parts);
        bool same = true;
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j) same = same && hw(i, j) == hp(i, j);
        CHECK(same);
        CHECK(close(hw, [&] {
            mat_in<memory_space::host, tag::row_major> ref(m, n);
            mult(A, B, ref);
            return ref;
        }(), 1e-3f));
    };
    run(tag::row_major{});   // sgemm.comp
    run(tag::col_major{});   // sgemm_staged.comp
}

// ---- Factorizations (issue 1022) ----------------------------------------

namespace {

// A nonsymmetric matrix whose pivots are well separated: the GPU's blocked LU
// and the host's must pick the same rows.
template <typename Orientation>
mat_in<memory_space::host, Orientation> nonsymmetric(std::size_t n) {
    mat_in<memory_space::host, Orientation> A(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            A(i, j) = float(int((i * 7 + j * 3) % 5) - 2) + (i == (j + 1) % n ? float(4 * n) : 0.0f);
    return A;
}

// A symmetric positive definite matrix: diagonally dominant, with a nonzero
// upper triangle that the factorization must leave alone.
template <typename Orientation>
mat_in<memory_space::host, Orientation> spd(std::size_t n) {
    mat_in<memory_space::host, Orientation> A(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            A(i, j) = i == j ? float(2 * n) : float(int((i + j) % 3) - 1);
    return A;
}

vec::dense_vector<float> rhs(std::size_t n) {
    vec::dense_vector<float> b(n);
    for (std::size_t i = 0; i < n; ++i) b(i) = float(int(i % 4) - 1);
    return b;
}

// Relative closeness: |x - y| <= tol * (1 + |y|), NaN failing.
template <typename M1, typename M2>
bool close_rel(const M1& X, const M2& Y, float tol) {
    if (X.num_rows() != Y.num_rows() || X.num_cols() != Y.num_cols()) return false;
    for (std::size_t i = 0; i < X.num_rows(); ++i)
        for (std::size_t j = 0; j < X.num_cols(); ++j)
            if (!(std::abs(X(i, j) - Y(i, j)) <= tol * (1.0f + std::abs(Y(i, j))))) return false;
    return true;
}

// For one scope: the factorizations' panel width, and the orders from which
// the GPU factors in a LAPACK build (0: every order), so that small matrices
// reach the blocked GPU path.
struct factor_setup {
    std::size_t block;
    std::size_t lu    = interface::vulkan::lu_gpu_min_order;
    std::size_t chol  = interface::vulkan::cholesky_gpu_min_order;
    explicit factor_setup(std::size_t nb, std::size_t min_order = 0) : block(mtl5_vulkan_set_factor_block(nb)) {
        interface::vulkan::lu_gpu_min_order       = min_order;
        interface::vulkan::cholesky_gpu_min_order = min_order;
    }
    ~factor_setup() {
        mtl5_vulkan_set_factor_block(block);
        interface::vulkan::lu_gpu_min_order       = lu;
        interface::vulkan::cholesky_gpu_min_order = chol;
    }
    factor_setup(const factor_setup&) = delete;
    factor_setup& operator=(const factor_setup&) = delete;
};

template <typename Space, typename Orientation>
void check_lu_of(const mat_in<memory_space::host, Orientation>& A) {
    const std::size_t n = A.num_rows();
    INFO("n = " << n);
    auto ref = A;
    std::vector<std::size_t> ref_piv;
    REQUIRE(lu_factor(ref, ref_piv) == 0);
    vec::dense_vector<float> ref_x(n);
    lu_solve(ref, ref_piv, ref_x, rhs(n));

    // The GPU path itself, before any host fallback: through lu_factor, a GPU
    // path that always failed would still pass, finished by the host.
    {
        auto dA = copy_to<Space>(A);
        std::vector<std::uint32_t> piv(n);
        std::vector<float> diag(n);
        int status = -1;
        const auto h = dA.data();
        REQUIRE(mtl5_vulkan_sgetrf(std::is_same_v<Orientation, tag::col_major> ? 1 : 0, n, h.object, h.offset,
                                   piv.data(), diag.data(), &status) == 0);
        CHECK(status == 0);
        bool same_pivots = true;
        for (std::size_t i = 0; i < n; ++i) same_pivots = same_pivots && piv[i] == ref_piv[i];
        CHECK(same_pivots);
        CHECK(close_rel(to_host(dA), ref, 1e-4f));
    }

    auto dA = copy_to<Space>(A);
    std::vector<std::size_t> piv;
    REQUIRE(lu_factor(dA, piv) == 0);
    CHECK(piv == ref_piv);
    CHECK(close_rel(to_host(dA), ref, 1e-4f));

    const auto db = copy_to<Space>(rhs(n));
    vec_in<Space> dx(n);
    lu_solve(dA, piv, dx, db);
    const auto x = to_host(dx);
    bool ok = true;
    for (std::size_t i = 0; i < n; ++i) ok = ok && std::abs(x(i) - ref_x(i)) <= 1e-4f * (1.0f + std::abs(ref_x(i)));
    CHECK(ok);
}

template <typename Space, typename Orientation>
void check_lu(std::size_t n) {
    check_lu_of<Space, Orientation>(nonsymmetric<Orientation>(n));
}

template <typename Space, typename Orientation>
void check_cholesky(std::size_t n) {
    INFO("n = " << n);
    const auto A = spd<Orientation>(n);
    auto ref = A;
    REQUIRE(cholesky_factor(ref) == 0);
    vec::dense_vector<float> ref_x(n);
    cholesky_solve(ref, ref_x, rhs(n));

    {
        auto dA = copy_to<Space>(A);
        const auto input = copy_to<Space>(A);   // the upper triangle is restored from it
        std::vector<float> diag(n);
        int status = -1;
        const auto h = dA.data();
        const auto u = input.data();
        REQUIRE(mtl5_vulkan_spotrf(std::is_same_v<Orientation, tag::col_major> ? 1 : 0, n, h.object, h.offset,
                                   u.object, u.offset, diag.data(), &status) == 0);
        CHECK(status == 0);
        const auto F = to_host(dA);
        bool lower = true, upper = true;
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) {
                if (j <= i) lower = lower && std::abs(F(i, j) - ref(i, j)) <= 1e-4f * (1.0f + std::abs(ref(i, j)));
                else upper = upper && F(i, j) == A(i, j);   // untouched
            }
        CHECK(lower);
        CHECK(upper);
    }

    auto dA = copy_to<Space>(A);
    REQUIRE(cholesky_factor(dA) == 0);
    CHECK(close_rel(to_host(dA), ref, 1e-4f));

    const auto db = copy_to<Space>(rhs(n));
    vec_in<Space> dx(n);
    cholesky_solve(dA, dx, db);
    const auto x = to_host(dx);
    bool ok = true;
    for (std::size_t i = 0; i < n; ++i) ok = ok && std::abs(x(i) - ref_x(i)) <= 1e-4f * (1.0f + std::abs(ref_x(i)));
    CHECK(ok);
}

// The GPU factorizations' own status on a copy of A, before any host
// fallback: through lu_factor and cholesky_factor, a case the GPU got wrong
// could pass, finished by the host.
template <typename M>
int gpu_lu_status(const M& A, std::vector<std::uint32_t>* piv_out = nullptr) {
    using O = typename M::orientation;
    const std::size_t n = A.num_rows();
    auto dA = copy_to<dev>(A);
    std::vector<std::uint32_t> piv(n);
    std::vector<float> diag(n);
    int status = -1;
    const auto h = dA.data();
    REQUIRE(mtl5_vulkan_sgetrf(std::is_same_v<O, tag::col_major> ? 1 : 0, n, h.object, h.offset, piv.data(),
                               diag.data(), &status) == 0);
    if (piv_out != nullptr) *piv_out = piv;
    return status;
}

template <typename M>
int gpu_cholesky_status(const M& A) {
    using O = typename M::orientation;
    const std::size_t n = A.num_rows();
    auto dA = copy_to<dev>(A);
    const auto input = copy_to<dev>(A);
    std::vector<float> diag(n);
    int status = -1;
    const auto h = dA.data();
    const auto u = input.data();
    REQUIRE(mtl5_vulkan_spotrf(std::is_same_v<O, tag::col_major> ? 1 : 0, n, h.object, h.offset, u.object, u.offset,
                               diag.data(), &status) == 0);
    return status;
}

template <typename Space>
void check_both(std::size_t n) {
    check_lu<Space, tag::row_major>(n);
    check_lu<Space, tag::col_major>(n);
    check_cholesky<Space, tag::row_major>(n);
    check_cholesky<Space, tag::col_major>(n);
}

} // namespace

TEST_CASE("vulkan: lu_factor and cholesky_factor run blocked on the GPU, across the panel edges", "[vulkan][1022]") {
    require_vulkan();
    namespace dt = detail::dispatch_trace;
    SECTION("panels 8 wide: one panel, a one-column panel, partial panels") {
        const factor_setup setup(8);
        for (std::size_t n : {1u, 7u, 8u, 9u, 17u, 40u}) {
            check_both<dev>(n);
            check_both<shrd>(n);
        }
    }
    SECTION("the default panels, with the trailing update split into blocks of rows") {
        const factor_setup setup(0);
        dt::reset();
        for (std::size_t n : {127u, 128u, 129u, 300u, 700u}) {
            check_both<dev>(n);
            check_both<shrd>(n);
        }
        CHECK(dt::count(dt::path::getrf_vulkan) == 20);
        CHECK(dt::count(dt::path::potrf_vulkan) == 20);
        CHECK(dt::count(dt::path::getrf_vulkan_host) == 0);
        CHECK(dt::count(dt::path::potrf_vulkan_host) == 0);
        // Device memory solves on the host through copies; shared memory in
        // place, through the host routines without the backend.
        CHECK(dt::count(dt::path::getrs_vulkan) == 10);
        CHECK(dt::count(dt::path::potrs_vulkan) == 10);
    }
    SECTION("panels whose width is not a multiple of strsm.comp's 8-element blocks of L (issue 1088)") {
        // The substitution reads L 8 elements at a time and alternates its
        // shared row between two buffers; with 5 or 13 columns a panel ends
        // inside a block, on either buffer.
        for (std::size_t nb : {5u, 13u}) {
            INFO("panel width " << nb);
            const factor_setup setup(nb);
            for (std::size_t n : {12u, 40u, 61u}) {
                check_both<dev>(n);
                check_both<shrd>(n);
            }
        }
    }
    SECTION("device memory the host cannot map: the GPU copies the panels to and from mapped scratch") {
        const unmapped_device_memory unmapped;
        const factor_setup setup(8);
        for (std::size_t n : {9u, 37u}) check_both<dev>(n);
    }
}

TEST_CASE("vulkan: LU solves the block row by substitution, not by L11's inverse (review)", "[vulkan][1022]") {
    // A panel of 3 columns whose L11 is [[1, 0, 0], [-1, 1, 0], [-1, -1, 1]],
    // which partial pivoting allows, and a block row [2^23, 1, -2^24]^T.
    // Substitution gives U(2, 3) = 1 exactly; a product with L11's inverse,
    // [[1, 0, 0], [1, 1, 0], [2, 1, 1]], sums 2^24 + 1 - 2^24 and gets 0.
    require_vulkan();
    const factor_setup setup(3);
    auto check = [](auto A) {
        const float big = 8388608.0f;   // 2^23
        const float rows[4][4] = {{1, 0, 0, big}, {-1, 1, 0, 1}, {-1, -1, 1, -2 * big}, {0, 0, 0, 1}};
        for (std::size_t i = 0; i < 4; ++i)
            for (std::size_t j = 0; j < 4; ++j) A(i, j) = rows[i][j];
        std::vector<std::uint32_t> gpu_piv;
        REQUIRE(gpu_lu_status(A, &gpu_piv) == 0);   // the GPU itself factors it
        CHECK(gpu_piv == std::vector<std::uint32_t>{0, 1, 2, 3});
        auto dA = copy_to<dev>(A);
        std::vector<std::size_t> piv;
        REQUIRE(lu_factor(dA, piv) == 0);
        const auto F = to_host(dA);
        CHECK(piv == std::vector<std::size_t>{0, 1, 2, 3});
        CHECK(F(2, 3) == 1.0f);
        CHECK(F(3, 3) == 1.0f);
#if !defined(MTL5_HAS_LAPACK)
        // MTL5's own LU substitutes too, so the factors agree exactly. (With
        // LAPACK linked, OpenBLAS's getrf also gets 0 for U(2, 3).)
        auto ref = A;
        std::vector<std::size_t> ref_piv;
        REQUIRE(lu_factor(ref, ref_piv) == 0);
        CHECK(close(F, ref, 0.0f));
#endif
    };
    check(mat_in<memory_space::host, tag::row_major>(4, 4));
    check(mat_in<memory_space::host, tag::col_major>(4, 4));
}

TEST_CASE("vulkan: a failed factorization returns the host's code and factor", "[vulkan][1022]") {
    require_vulkan();
    const factor_setup setup(8);
    SECTION("a singular matrix in LU, in a later panel") {
        // A zero column stays exactly zero through the elimination, so the
        // pivot of column 20 is exactly zero on the host and on the GPU.
        auto A = nonsymmetric<tag::row_major>(30);
        for (std::size_t i = 0; i < 30; ++i) A(i, 20) = 0.0f;
        auto ref = A;
        std::vector<std::size_t> ref_piv;
        const int ref_info = lu_factor(ref, ref_piv);
        REQUIRE(ref_info != 0);
        CHECK(gpu_lu_status(A) == 21);   // the GPU reaches the third panel and stops there
        auto dA = copy_to<dev>(A);
        std::vector<std::size_t> piv;
        CHECK(lu_factor(dA, piv) == ref_info);
        CHECK(piv == ref_piv);
        CHECK(close(to_host(dA), ref, 0.0f));
    }
    SECTION("a NaN pivot in LU") {
        auto A = nonsymmetric<tag::col_major>(12);
        for (std::size_t j = 0; j < 12; ++j) A(1, j) = std::nanf("");
        auto ref = A;
        std::vector<std::size_t> ref_piv;
        // MTL5's own LU stops at the NaN; a LAPACK build may not report it.
        const int ref_info = lu_factor(ref, ref_piv);
#if !defined(MTL5_HAS_LAPACK)
        REQUIRE(ref_info != 0);
#endif
        CHECK(gpu_lu_status(A) != 0);
        auto dA = copy_to<dev>(A);
        std::vector<std::size_t> piv;
        CHECK(lu_factor(dA, piv) == ref_info);
    }
    SECTION("an indefinite matrix in Cholesky, in a later panel") {
        for (bool col : {false, true}) {
            auto check = [](auto A) {
                A(25, 25) = -1.0e4f;
                auto ref = A;
                const int ref_info = cholesky_factor(ref);
                REQUIRE(ref_info == 26);
                CHECK(gpu_cholesky_status(A) == 26);   // the GPU reaches the fourth panel
                auto dA = copy_to<dev>(A);
                CHECK(cholesky_factor(dA) == ref_info);
                CHECK(close(to_host(dA), ref, 0.0f));
            };
            if (col) check(spd<tag::col_major>(40));
            else check(spd<tag::row_major>(40));
        }
    }
    SECTION("a NaN on the diagonal in Cholesky") {
        auto A = spd<tag::row_major>(10);
        A(4, 4) = std::nanf("");
        auto ref = A;
        // MTL5's own Cholesky stops there (5); OpenBLAS's spotrf, in a LAPACK
        // build, does not report a NaN. Either way the GPU stops at it and the
        // host routine factors the input, so the codes agree.
        const int ref_info = cholesky_factor(ref);
#if !defined(MTL5_HAS_LAPACK)
        REQUIRE(ref_info == 5);
#endif
        CHECK(gpu_cholesky_status(A) == 5);
        auto dA = copy_to<dev>(A);
        CHECK(cholesky_factor(dA) == ref_info);
    }
    SECTION("Cholesky's diagonal block in the host's order: the sum, then the subtraction (review)") {
        // Row 17 below an identity: sixteen entries 2^-13 and one 1 - 2^-24,
        // with 1 on the diagonal. The sum of the squares is 1 + 2^-23, so the
        // pivot is -2^-23 and the matrix is not positive definite.
        // Subtracting the squares one by one rounds each 2^-26 away and leaves
        // 2^-23, which passes.
        const factor_setup wide(0);   // one panel
        mat_in<memory_space::host, tag::row_major> A(18, 18);
        for (std::size_t i = 0; i < 17; ++i) A(i, i) = 1.0f;
        for (std::size_t j = 0; j < 16; ++j) A(17, j) = A(j, 17) = 1.0f / 8192.0f;
        A(17, 16) = A(16, 17) = 1.0f - 1.0f / 16777216.0f;
        A(17, 17) = 1.0f;
        CHECK(gpu_cholesky_status(A) == 18);
#if !defined(MTL5_HAS_LAPACK)
        auto ref = A;
        CHECK(cholesky_factor(ref) == 18);
#endif
    }
}

TEST_CASE("vulkan: factorization edges", "[vulkan][1022]") {
    require_vulkan();
    SECTION("an empty matrix is factored, and an empty system solved") {
        mat_in<dev> A(0, 0);
        std::vector<std::size_t> piv(3);
        CHECK(lu_factor(A, piv) == 0);
        CHECK(piv.empty());
        CHECK(cholesky_factor(A) == 0);
        vec_in<dev> x(0), b(0);
        lu_solve(A, piv, x, b);
        cholesky_solve(A, x, b);
    }
    SECTION("x the same vector as b") {
        const std::size_t n = 20;
        const factor_setup setup(8);
        const auto A = spd<tag::row_major>(n);
        auto ref = A;
        REQUIRE(cholesky_factor(ref) == 0);
        vec::dense_vector<float> ref_x(n);
        cholesky_solve(ref, ref_x, rhs(n));
        auto dA = copy_to<dev>(A);
        REQUIRE(cholesky_factor(dA) == 0);
        auto xb = copy_to<dev>(rhs(n));
        cholesky_solve(dA, xb, xb);
        const auto x = to_host(xb);
        for (std::size_t i = 0; i < n; ++i) CHECK(std::abs(x(i) - ref_x(i)) < 1e-4f);

        auto L = copy_to<dev>(A);
        std::vector<std::size_t> piv;
        REQUIRE(lu_factor(L, piv) == 0);
        auto yb = copy_to<dev>(rhs(n));
        lu_solve(L, piv, yb, yb);
        const auto y = to_host(yb);
        for (std::size_t i = 0; i < n; ++i) CHECK(std::abs(y(i) - ref_x(i)) < 1e-4f);
    }
    SECTION("a non-square matrix is rejected") {
        mat_in<dev> A(2, 3);
        std::vector<std::size_t> piv;
        CHECK_THROWS_AS(lu_factor(A, piv), std::invalid_argument);
        CHECK_THROWS_AS(cholesky_factor(A), std::invalid_argument);
    }
    SECTION("the solves reject a non-square factor and mismatched sizes") {
        mat_in<dev> F(3, 1);
        std::vector<std::size_t> piv = {0, 1, 2};
        vec_in<dev> x(3), b(3);
        CHECK_THROWS_AS(lu_solve(F, piv, x, b), std::invalid_argument);
        CHECK_THROWS_AS(cholesky_solve(F, x, b), std::invalid_argument);
        mat_in<dev> G(3, 3);
        std::vector<std::size_t> bad = {0, 7, 2};
        CHECK_THROWS_AS(lu_solve(G, bad, x, b), std::invalid_argument);
        // A square factor with valid pivots, and one vector of the wrong length.
        vec_in<dev> short_x(2), short_b(2);
        CHECK_THROWS_AS(lu_solve(G, piv, x, short_b), std::invalid_argument);
        CHECK_THROWS_AS(lu_solve(G, piv, short_x, b), std::invalid_argument);
        CHECK_THROWS_AS(cholesky_solve(G, x, short_b), std::invalid_argument);
        CHECK_THROWS_AS(cholesky_solve(G, short_x, b), std::invalid_argument);
    }
    SECTION("which operands reach the backend") {
        STATIC_REQUIRE(!interface::vulkan::factor_dispatches_v<double, mat_in<shrd>>);
        STATIC_REQUIRE(interface::vulkan::factor_dispatches_v<void, mat_in<shrd>>);
        STATIC_REQUIRE(interface::vulkan::factor_dispatches_v<void, mat_in<dev, tag::col_major>>);
        STATIC_REQUIRE(!interface::vulkan::factor_dispatches_v<void, mat_in<shrd, tag::row_major, double>>);
        // Solves: device memory anywhere, not shared memory alone.
        STATIC_REQUIRE(interface::vulkan::solve_dispatches_v<void, mat_in<dev>, vec_in<dev>, vec_in<dev>>);
        STATIC_REQUIRE(interface::vulkan::solve_dispatches_v<void, mat_in<shrd>, vec_in<shrd>, vec_in<dev>>);
        STATIC_REQUIRE(!interface::vulkan::solve_dispatches_v<void, mat_in<shrd>, vec_in<shrd>, vec_in<shrd>>);
    }
    SECTION("a panel wider than 128 is taken as 128, the widest srowperm.comp allows") {
        const factor_setup setup(1000);
        CHECK(mtl5_vulkan_set_factor_block(1000) == 128);
        check_lu<dev, tag::row_major>(300);
    }
#if defined(MTL5_HAS_LAPACK)
    SECTION("with LAPACK, orders below the minimum are factored on the host") {
        namespace dt = detail::dispatch_trace;
        const factor_setup setup(8, 50);
        dt::reset();
        check_lu<dev, tag::row_major>(20);
        check_cholesky<dev, tag::row_major>(20);
        CHECK(dt::count(dt::path::getrf_vulkan_host) == 1);
        CHECK(dt::count(dt::path::potrf_vulkan_host) == 1);
    }
#endif
}

TEST_CASE("vulkan: factorizations of borrowed and derived-bundle matrices (review)", "[vulkan][1022]") {
    // Dispatch admits a matrix borrowed from a space that does not allocate,
    // and parameter bundles derived from the library's: the saved input and
    // the host copies must be types that allocate (review of #1067).
    using B  = borrowed_vulkan_space;
    using DM = mat::dense2D<float, derived_mat_params>;
    using DV = vec::dense_vector<float, derived_vec_params>;
    STATIC_REQUIRE(interface::vulkan::factor_dispatches_v<void, mat_in<B>>);
    STATIC_REQUIRE(interface::vulkan::factor_dispatches_v<void, DM>);
    STATIC_REQUIRE(interface::vulkan::solve_dispatches_v<void, DM, DV, DV>);
    require_vulkan();
    const factor_setup setup(8);
    const std::size_t n = 20;
    SECTION("borrowed") {
        const auto A = nonsymmetric<tag::row_major>(n);
        auto ref = A;
        std::vector<std::size_t> ref_piv;
        REQUIRE(lu_factor(ref, ref_piv) == 0);
        vec_in<dev> pool(n * n);
        mat_in<B> bA(n, n, pool.data());
        copy(copy_to<dev>(A), bA);
        std::vector<std::size_t> piv;
        REQUIRE(lu_factor(bA, piv) == 0);
        CHECK(piv == ref_piv);
        CHECK(close_rel(to_host(bA), ref, 1e-4f));

        const auto S = spd<tag::row_major>(n);
        auto sref = S;
        REQUIRE(cholesky_factor(sref) == 0);
        copy(copy_to<dev>(S), bA);
        REQUIRE(cholesky_factor(bA) == 0);
        CHECK(close_rel(to_host(bA), sref, 1e-4f));
    }
    SECTION("derived parameter bundles, through the factorizations and the solves") {
        const auto A = spd<tag::col_major>(n);
        auto ref = A;
        REQUIRE(cholesky_factor(ref) == 0);
        vec::dense_vector<float> ref_x(n);
        cholesky_solve(ref, ref_x, rhs(n));
        DM dA(n, n);
        copy(copy_to<dev>(A), dA);
        REQUIRE(cholesky_factor(dA) == 0);
        DV b(n), x(n);
        copy(copy_to<dev>(rhs(n)), b);
        cholesky_solve(dA, x, b);
        vec_in<dev> x2(n);
        copy(x, x2);
        const auto hx = to_host(x2);
        for (std::size_t i = 0; i < n; ++i) CHECK(std::abs(hx(i) - ref_x(i)) <= 1e-4f);

        DM dL(n, n);
        copy(copy_to<dev>(A), dL);
        std::vector<std::size_t> piv;
        REQUIRE(lu_factor(dL, piv) == 0);
        lu_solve(dL, piv, x, b);
        copy(x, x2);
        const auto hy = to_host(x2);
        for (std::size_t i = 0; i < n; ++i) CHECK(std::abs(hy(i) - ref_x(i)) <= 1e-4f);
    }
    SECTION("x and b of different orientations") {
        using row_vec = vec::dense_vector<float, vec::parameters<tag::row_major, vec::non_fixed::dimension,
                                                                 tag::on_heap, std::size_t, dev>>;
        const auto A = spd<tag::row_major>(n);
        auto ref = A;
        REQUIRE(cholesky_factor(ref) == 0);
        vec::dense_vector<float> ref_x(n);
        cholesky_solve(ref, ref_x, rhs(n));
        auto dA = copy_to<dev>(A);
        REQUIRE(cholesky_factor(dA) == 0);
        const auto b = copy_to<dev>(rhs(n));   // column-oriented
        row_vec x(n);
        cholesky_solve(dA, x, b);
        const auto hx = interface::vulkan::detail::on_host(x);
        for (std::size_t i = 0; i < n; ++i) CHECK(std::abs(hx(i) - ref_x(i)) <= 1e-4f);
    }
}

TEST_CASE("vulkan: a matrix the shaders cannot bind is factored on the host, untouched first (review)", "[vulkan][1022]") {
    // A buffer larger than maxStorageBufferRange cannot be bound; the
    // factorization finds out before it changes A, and the host factors it.
    // Fault site 3 stands in for such a buffer.
    require_vulkan();
    const factor_setup setup(8);
    const std::size_t n = 20;
    const auto A = nonsymmetric<tag::row_major>(n);
    {
        auto dA = copy_to<dev>(A);
        std::vector<std::uint32_t> piv(n);
        std::vector<float> diag(n);
        int status = 0;
        const auto h = dA.data();
        mtl5_vulkan_inject_fault(3);
        REQUIRE(mtl5_vulkan_sgetrf(0, n, h.object, h.offset, piv.data(), diag.data(), &status) == 0);
        CHECK(status == -1);
        CHECK(close(to_host(dA), A, 0.0f));   // unchanged
    }
    auto ref = A;
    std::vector<std::size_t> ref_piv;
    REQUIRE(lu_factor(ref, ref_piv) == 0);
    auto dA = copy_to<dev>(A);
    std::vector<std::size_t> piv;
    mtl5_vulkan_inject_fault(3);
    REQUIRE(lu_factor(dA, piv) == 0);
    CHECK(piv == ref_piv);
    CHECK(close(to_host(dA), ref, 0.0f));   // the host's factor, exactly

    // An order whose n * n needs more than 32 bits takes the same path:
    // status -1, before anything is read, rather than an error the wrapper
    // would throw (review of #1067). The buffer passed is small; it is never
    // touched.
    {
        auto small = copy_to<dev>(A);
        const auto h = small.data();
        std::vector<std::uint32_t> piv(1);
        std::vector<float> diag(1);
        int status = 0;
        CHECK(mtl5_vulkan_sgetrf(0, 70000, h.object, h.offset, piv.data(), diag.data(), &status) == 0);
        CHECK(status == -1);
        status = 0;
        CHECK(mtl5_vulkan_spotrf(1, 70000, h.object, h.offset, h.object, h.offset, diag.data(), &status) == 0);
        CHECK(status == -1);
        CHECK(close(to_host(small), A, 0.0f));
    }

    const auto S = spd<tag::col_major>(n);
    auto sref = S;
    REQUIRE(cholesky_factor(sref) == 0);
    auto dS = copy_to<dev>(S);
    mtl5_vulkan_inject_fault(3);
    REQUIRE(cholesky_factor(dS) == 0);
    CHECK(close(to_host(dS), sref, 0.0f));
    CHECK(mtl5_vulkan_inject_fault(0) == 0);   // each fault was taken
}

namespace {

// mtl5_vulkan_sgetrf and mtl5_vulkan_spotrf on a device copy of A: the
// return code, with the factor and pivots in `F` and `piv`.
template <typename M>
int gpu_lu(const M& A, M& F, std::vector<std::uint32_t>& piv, int& status) {
    using O = typename M::orientation;
    const std::size_t n = A.num_rows();
    auto dA = copy_to<dev>(A);
    piv.assign(n, 0);
    std::vector<float> diag(n);
    const auto h = dA.data();
    const int rc = mtl5_vulkan_sgetrf(std::is_same_v<O, tag::col_major> ? 1 : 0, n, h.object, h.offset, piv.data(),
                                      diag.data(), &status);
    F = to_host(dA);
    return rc;
}

template <typename M>
int gpu_cholesky(const M& A, M& F, int& status) {
    using O = typename M::orientation;
    const std::size_t n = A.num_rows();
    auto dA = copy_to<dev>(A);
    const auto input = copy_to<dev>(A);
    std::vector<float> diag(n);
    const auto h = dA.data();
    const auto u = input.data();
    const int rc = mtl5_vulkan_spotrf(std::is_same_v<O, tag::col_major> ? 1 : 0, n, h.object, h.offset, u.object,
                                      u.offset, diag.data(), &status);
    F = to_host(dA);
    return rc;
}

struct budget_scope {
    double previous;
    explicit budget_scope(double flops) : previous(mtl5_vulkan_set_dispatch_budget(flops)) {}
    ~budget_scope() { mtl5_vulkan_set_dispatch_budget(previous); }
    budget_scope(const budget_scope&) = delete;
    budget_scope& operator=(const budget_scope&) = delete;
};

} // namespace

TEST_CASE("vulkan: the factorizations batch their dispatches into a few submissions", "[vulkan][1022]") {
    // Each panel is one submission the host waits for, and one more that runs
    // while the host factors the next panel. At n = 300 in panels of 128:
    // LU makes 1 (the first panel to the host) + 2 (panel 0; the rest of its
    // update and its interchanges in the other columns) + 2 (panel 1, whose
    // update is all the next panel's columns; its interchanges in the
    // columns to its left) + 1 (the last panel back into A); Cholesky
    // 1 + 1 + 1 + 1, since an
    // update of fewer than 512 rows is one block, which covers the next
    // diagonal block. Made one by one, they took dozens of submissions.
    require_vulkan();
    const factor_setup setup(0);
    const std::size_t n = 300;
    const auto A = nonsymmetric<tag::row_major>(n);
    const auto S = spd<tag::col_major>(n);
    auto ref = A;
    std::vector<std::size_t> ref_piv;
    REQUIRE(lu_factor(ref, ref_piv) == 0);
    auto sref = S;
    REQUIRE(cholesky_factor(sref) == 0);

    // The copies to and from the device are one submission each, or none
    // when the device memory is mapped: counted from inside the call. LU runs
    // both ways, so a device that maps its memory checks the bound a device
    // that does not would reach.
    const auto lu_submissions = [&] {
        auto F = A;
        std::vector<std::uint32_t> piv;
        int status = -1;
        const std::size_t before = mtl5_vulkan_submissions();
        REQUIRE(gpu_lu(A, F, piv, status) == 0);
        const std::size_t count = mtl5_vulkan_submissions() - before;
        CHECK(status == 0);
        CHECK(close_rel(F, ref, 1e-4f));
        return count;
    };
    const std::size_t lu_mapped = lu_submissions();
    CHECK(lu_mapped >= 6);
    CHECK(lu_mapped <= 6 + 3);   // + the copies, at most 3 (in, out, and the zero fill)
    std::size_t lu_unmapped = 0;
    {
        const unmapped_device_memory unmapped;
        lu_unmapped = lu_submissions();
    }
    CAPTURE(lu_mapped, lu_unmapped);
    CHECK(lu_unmapped >= 6);
    CHECK(lu_unmapped <= 6 + 3);

    auto G = S;
    int status = -1;
    std::size_t before = mtl5_vulkan_submissions();
    REQUIRE(gpu_cholesky(S, G, status) == 0);
    const std::size_t cholesky_submissions = mtl5_vulkan_submissions() - before;
    CHECK(status == 0);
    CHECK(close_rel(G, sref, 1e-4f));
    CHECK(cholesky_submissions >= 4);
    CHECK(cholesky_submissions <= 4 + 6);   // + two matrices' copies
}

TEST_CASE("vulkan: factorizations with many submissions in flight", "[vulkan][1022]") {
    // A dispatch budget of one FLOP makes every sgemm dispatch (one row of
    // tiles, one step of k) a submission of its own, so the update the GPU
    // runs while the host factors the next panel is many submissions, all in
    // flight at once.
    require_vulkan();
    const factor_setup setup(16);
    const budget_scope budget(1.0);
    const std::size_t n = 90;
    for (bool col : {false, true}) {
        auto run = [](auto A, auto S) {
            auto ref = A;
            std::vector<std::size_t> ref_piv;
            REQUIRE(lu_factor(ref, ref_piv) == 0);
            auto F = A;
            std::vector<std::uint32_t> piv;
            int status = -1;
            REQUIRE(gpu_lu(A, F, piv, status) == 0);
            CHECK(status == 0);
            bool same_pivots = true;
            for (std::size_t i = 0; i < piv.size(); ++i) same_pivots = same_pivots && piv[i] == ref_piv[i];
            CHECK(same_pivots);
            CHECK(close_rel(F, ref, 1e-4f));

            auto sref = S;
            REQUIRE(cholesky_factor(sref) == 0);
            auto G = S;
            status = -1;
            REQUIRE(gpu_cholesky(S, G, status) == 0);
            CHECK(status == 0);
            CHECK(close_rel(G, sref, 1e-4f));
        };
        if (col) run(nonsymmetric<tag::col_major>(n), spd<tag::col_major>(n));
        else run(nonsymmetric<tag::row_major>(n), spd<tag::row_major>(n));
    }
}

TEST_CASE("vulkan: a batched submission that fails, with others in flight", "[vulkan][1022]") {
    // Fault site 4 fails a factorization's submission (VK_ERROR_UNKNOWN),
    // after `skips` that succeed: the first, one the host waits for, or one
    // made while the work before it still runs (a budget of one FLOP makes
    // each sgemm dispatch a submission). The call reports a Vulkan error, not
    // memory exhaustion; it waits for what it submitted before it frees its
    // buffers; and the backend goes on working.
    require_vulkan();
    const factor_setup setup(16);
    const budget_scope budget(1.0);
    const std::size_t n = 60;
    const auto A = nonsymmetric<tag::row_major>(n);
    const auto S = spd<tag::row_major>(n);
    auto ref = A;
    std::vector<std::size_t> ref_piv;
    REQUIRE(lu_factor(ref, ref_piv) == 0);
    auto sref = S;
    REQUIRE(cholesky_factor(sref) == 0);
    for (int skips : {0, 1, 2, 5, 30}) {
        INFO("skips = " << skips);
        auto F = A;
        std::vector<std::uint32_t> piv;
        int status = -1;
        mtl5_vulkan_inject_fault_after(4, skips);
        CHECK(gpu_lu(A, F, piv, status) == 3);
        CHECK(mtl5_vulkan_last_error_code() == 3);
        CHECK(mtl5_vulkan_inject_fault(0) == 0);   // taken
        CHECK(vulkan::available());

        auto G = S;
        mtl5_vulkan_inject_fault_after(4, skips);
        CHECK(gpu_cholesky(S, G, status) == 3);
        CHECK(mtl5_vulkan_inject_fault(0) == 0);
        CHECK(vulkan::available());
    }
    // Through lu_factor the error is an exception; then the backend factors.
    auto dA = copy_to<dev>(A);
    std::vector<std::size_t> piv;
    mtl5_vulkan_inject_fault_after(4, 3);
    CHECK_THROWS_AS(lu_factor(dA, piv), std::runtime_error);
    mtl5_vulkan_inject_fault(0);
    dA = copy_to<dev>(A);
    REQUIRE(lu_factor(dA, piv) == 0);
    CHECK(piv == ref_piv);
    CHECK(close_rel(to_host(dA), ref, 1e-4f));
    auto dS = copy_to<dev>(S);
    REQUIRE(cholesky_factor(dS) == 0);
    CHECK(close_rel(to_host(dS), sref, 1e-4f));
}

namespace {
// Turns profiling on for its scope, and off after, even on a failure. A
// device whose compute queue writes no timestamps skips the section.
struct profile_scope {
    profile_scope() {
        if (!runtime::vulkan_profile::supported()) SKIP("the device's compute queue writes no timestamps");
        runtime::vulkan_profile::start();
    }
    ~profile_scope() { runtime::vulkan_profile::stop(); }
    profile_scope(const profile_scope&) = delete;
    profile_scope& operator=(const profile_scope&) = delete;
};

using vp = runtime::vulkan_profile;

bool all_times_valid(const vp& p) {
    for (int ph = 0; ph < vp::phases; ++ph)
        for (int k = 0; k < vp::kernels; ++k) {
            // Written so that a NaN fails. A kernel with no dispatches has no time.
            if (!(p.gpu_ms[ph][k] >= 0.0)) return false;
            if (p.dispatches[ph][k] == 0 && p.gpu_ms[ph][k] != 0.0) return false;
        }
    for (double t : p.host_ms)
        if (!(t >= 0.0)) return false;
    return true;
}
} // namespace

TEST_CASE("vulkan: profiling times each dispatch by kernel and phase", "[vulkan][1022]") {
    require_vulkan();
    const factor_setup setup(0);
    const std::size_t n = 300;

    SECTION("off by default: nothing is counted") {
        const vp before = vp::read();
        auto F = nonsymmetric<tag::row_major>(n);
        std::vector<std::uint32_t> piv;
        int status = -1;
        REQUIRE(gpu_lu(nonsymmetric<tag::row_major>(n), F, piv, status) == 0);
        const vp after = vp::read();
        bool unchanged = true;
        for (int ph = 0; ph < vp::phases; ++ph)
            for (int k = 0; k < vp::kernels; ++k)
                unchanged = unchanged && after.dispatches[ph][k] == before.dispatches[ph][k] &&
                            after.gpu_ms[ph][k] == before.gpu_ms[ph][k];
        for (int t = 0; t < vp::host_timers; ++t) unchanged = unchanged && after.host_ms[t] == before.host_ms[t];
        CHECK(unchanged);
    }

    SECTION("a product of its own is one sgemm dispatch in the call phase") {
        const profile_scope on;
        check_gemm<dev, tag::row_major, tag::row_major, tag::row_major>(70, 90, 130);
        const vp p = vp::read();
        CHECK(p.dispatches[vp::call][vp::sgemm] == 1);
        CHECK(p.gpu_ms[vp::call][vp::sgemm] > 0.0);
        CHECK(all_times_valid(p));
        CHECK(p.host_ms[vp::factorization] == 0.0);
    }

    SECTION("LU: the dispatches of each phase, at n = 300 in panels of 128") {
        // Panels at 0, 128 and 256. Each panel's first phase copies it back
        // (saxpy2d), interchanges the rows in the next panel's columns
        // (srowperm: the matrix pivots in every column; the last panel's in
        // the columns to its left), and, but for the last, solves (strsm),
        // writes -L21 (saxpy2d), updates (sgemm) and copies the next panel to
        // the host (saxpy2d). The second phase interchanges the rows in the
        // other columns: panel 0's right of the next panel, panel 1's left of
        // it. Only panel 0's update reaches past the next panel: one strsm and
        // one sgemm in the second phase.
        const profile_scope on;
        auto F = nonsymmetric<tag::row_major>(n);
        std::vector<std::uint32_t> piv;
        int status = -1;
        REQUIRE(gpu_lu(nonsymmetric<tag::row_major>(n), F, piv, status) == 0);
        CHECK(status == 0);
        const vp p = vp::read();
        CHECK(p.dispatches[vp::lead][vp::saxpy2d] == 1);
        CHECK(p.dispatches[vp::first][vp::saxpy2d] == 7);
        CHECK(p.dispatches[vp::first][vp::srowperm] == 3);
        CHECK(p.dispatches[vp::first][vp::strsm] == 2);
        CHECK(p.dispatches[vp::first][vp::sgemm] == 2);
        CHECK(p.dispatches[vp::second][vp::srowperm] == 2);
        CHECK(p.dispatches[vp::second][vp::strsm] == 1);
        CHECK(p.dispatches[vp::second][vp::sgemm] == 1);
        CHECK(p.dispatches[vp::second][vp::saxpy2d] == 0);
        CHECK(p.dispatches[vp::tail][vp::saxpy2d] == 0);
        CHECK(p.dispatches[vp::call][vp::sgemm] == 0);
        CHECK(p.gpu_total(vp::first) > 0.0);
        CHECK(p.gpu_total(vp::second) > 0.0);
        CHECK(all_times_valid(p));
        CHECK(p.host_ms[vp::panel] > 0.0);
        CHECK(p.host_ms[vp::factorization] >= p.host_ms[vp::panel] + p.host_ms[vp::wait_first]);
    }

    SECTION("Cholesky: the dispatches of each phase, at n = 300 in panels of 128") {
        // Each panel's first phase copies L11 back (saxpy2d), and, but for
        // the last, solves for L21 (strsm), writes -L21 and L21^T (saxpy2d
        // twice), updates in one block of rows (sgemm), and copies the next
        // diagonal block to the host (saxpy2d). The tail restores the upper
        // triangle (saxpy2d).
        const profile_scope on;
        const auto S = spd<tag::row_major>(n);
        auto G = S;
        int status = -1;
        REQUIRE(gpu_cholesky(S, G, status) == 0);
        CHECK(status == 0);
        const vp p = vp::read();
        CHECK(p.dispatches[vp::lead][vp::saxpy2d] == 1);
        CHECK(p.dispatches[vp::first][vp::saxpy2d] == 9);
        CHECK(p.dispatches[vp::first][vp::strsm] == 2);
        CHECK(p.dispatches[vp::first][vp::sgemm] == 2);
        CHECK(p.gpu_total(vp::second) == 0.0);
        CHECK(p.dispatches[vp::tail][vp::saxpy2d] == 1);
        CHECK(all_times_valid(p));
        CHECK(p.host_ms[vp::panel] > 0.0);
    }

    SECTION("turning it on again clears the totals; many dispatches between waits") {
        // A dispatch budget of one FLOP makes many sgemm dispatches, more than
        // one query pool holds, before the host waits.
        const budget_scope budget(1.0);
        {
            const profile_scope on;
            check_gemm<dev, tag::row_major, tag::row_major, tag::row_major>(70, 90, 130);
        }
        const profile_scope on;
        CHECK(vp::read().dispatches[vp::call][vp::sgemm] == 0);
        auto F = nonsymmetric<tag::row_major>(n);
        std::vector<std::uint32_t> piv;
        int status = -1;
        REQUIRE(gpu_lu(nonsymmetric<tag::row_major>(n), F, piv, status) == 0);
        const vp p = vp::read();
        CHECK(p.dispatches[vp::second][vp::sgemm] > 64);
        CHECK(p.dispatches[vp::first][vp::srowperm] == 3);
        CHECK(all_times_valid(p));
    }
}

TEST_CASE("vulkan: operands at an offset in a buffer larger than the shaders can bind (#1104)", "[vulkan][1104]") {
    // Each binding covers its operand's range, not the whole buffer. A small
    // matrix past the device's maxStorageBufferRange in a larger buffer was
    // refused: mult and gemv threw, and the factorizations went to the host
    // (status -1).
    require_vulkan();
    const std::size_t limit = vulkan::max_buffer_bytes();
    if (limit > (std::size_t{1} << 28))
        SKIP("maxStorageBufferRange is " << limit << " bytes: too large a buffer to allocate for this test");
    const std::size_t pool_n = limit / sizeof(float) + (std::size_t{1} << 20);   // 4 MiB past the limit
    vec_in<dev> pool(pool_n);
    const std::size_t at = pool_n - 8192;   // every operand lies past the limit

    const auto A = filled<tag::row_major>(6, 5, 1);
    const auto B = filled<tag::col_major>(5, 7, 2);
    mat::dense2D<float> ref(6, 7);
    mult(A, B, ref);
    mat_in<dev> dA(6, 5, vulkan::offset(pool.data(), at));
    mat_in<dev, tag::col_major> dB(5, 7, vulkan::offset(pool.data(), at + 40));
    mat_in<dev> dC(6, 7, vulkan::offset(pool.data(), at + 101));
    copy(A, dA);
    copy(B, dB);
    mult(dA, dB, dC);
    CHECK(close(to_host(dC), ref, 0.0f));
    vec_in<dev> dx(7, vulkan::offset(pool.data(), at + 150));
    vec_in<dev> dy(6, vulkan::offset(pool.data(), at + 160));
    const vec::dense_vector<float> x = {1.0f, -1.0f, 2.0f, 0.0f, 3.0f, -2.0f, 1.0f};
    copy(x, dx);
    vec::dense_vector<float> y6(6);
    mult(ref, x, y6);
    mult(dC, dx, dy);
    const auto y = to_host(dy);
    for (std::size_t i = 0; i < 6; ++i) CHECK(y(i) == y6(i));

    // The factorizations, on the GPU (status 0), at a nonzero a_off.
    const factor_setup setup(8);
    const std::size_t n = 20;
    const auto N = nonsymmetric<tag::row_major>(n);
    auto lu_ref = N;
    std::vector<std::size_t> ref_piv;
    REQUIRE(lu_factor(lu_ref, ref_piv) == 0);
    mat_in<dev> dN(n, n, vulkan::offset(pool.data(), at + 1001));
    copy(N, dN);
    std::vector<std::uint32_t> piv(n);
    std::vector<float> diag(n);
    int status = -1;
    const auto hn = dN.data();
    REQUIRE(mtl5_vulkan_sgetrf(0, n, hn.object, hn.offset, piv.data(), diag.data(), &status) == 0);
    CHECK(status == 0);
    bool same_pivots = true;
    for (std::size_t i = 0; i < n; ++i) same_pivots = same_pivots && piv[i] == ref_piv[i];
    CHECK(same_pivots);
    CHECK(close_rel(to_host(dN), lu_ref, 1e-4f));

    const auto S = spd<tag::col_major>(n);
    auto chol_ref = S;
    REQUIRE(cholesky_factor(chol_ref) == 0);
    mat_in<dev, tag::col_major> dS(n, n, vulkan::offset(pool.data(), at + 2003));
    mat_in<dev, tag::col_major> dU(n, n, vulkan::offset(pool.data(), at + 2500));   // the input, for the upper triangle
    copy(S, dS);
    copy(S, dU);
    status = -1;
    const auto hs = dS.data();
    const auto hu = dU.data();
    REQUIRE(mtl5_vulkan_spotrf(1, n, hs.object, hs.offset, hu.object, hu.offset, diag.data(), &status) == 0);
    CHECK(status == 0);
    CHECK(close_rel(to_host(dS), chol_ref, 1e-4f));
}

TEST_CASE("vulkan: an operand larger than the shaders can bind is refused (#1104)", "[vulkan][1104]") {
    // The limit applies to an operand's own range: gemv binds all of A in
    // one dispatch, so a matrix of more than maxStorageBufferRange bytes
    // cannot run. (mult can: each submission binds only its block of rows,
    // so a one-column product of it stays on the gemm, not sgemv, #1139.)
    require_vulkan();
    const std::size_t limit = vulkan::max_buffer_bytes();
    if (limit > (std::size_t{1} << 28))
        SKIP("maxStorageBufferRange is " << limit << " bytes: too large a matrix to allocate for this test");
    const std::size_t m = limit / (64 * sizeof(float)) + 1;   // m x 64 floats: just past the limit
    mat_in<dev> dA(m, 64);
    vec_in<dev> dx(64), dy(m);
    CHECK_THROWS_AS(mult(dA, dx, dy), std::runtime_error);
    mat_in<dev> dB(64, 1), dC(m, 1);
    const std::size_t gemvs = mtl5_vulkan_sgemv_submissions();
    CHECK_NOTHROW(mult(dA, dB, dC));
    CHECK(mtl5_vulkan_sgemv_submissions() == gemvs);
    // Nor sgemmfew.comp, which also binds all of A, for a few columns (#1160).
    mat_in<dev> dB2(64, 2), dC2(m, 2);
    const std::size_t few = mtl5_vulkan_sgemmfew_submissions();
    CHECK_NOTHROW(mult(dA, dB2, dC2));
    CHECK(mtl5_vulkan_sgemmfew_submissions() == few);
}

TEST_CASE("vulkan: a one-column product whose vector exceeds one binding stays on the gemm (#1139)",
          "[vulkan][1139]") {
    // A 1 x k matrix of exactly maxStorageBufferRange bytes at the start of
    // its buffer fits one binding; b, k elements one element into another
    // buffer, does not when the binding must start at an aligned offset
    // below it (minStorageBufferOffsetAlignment above 4). sgemv binds all of
    // b; the gemm binds a part of the inner index at a time.
    require_vulkan();
    const std::size_t limit = vulkan::max_buffer_bytes();
    if (limit > (std::size_t{1} << 28))
        SKIP("maxStorageBufferRange is " << limit << " bytes: too large a buffer to allocate for this test");
    const std::size_t k = limit / sizeof(float);
    mat_in<dev> dA(1, k);
    vec_in<dev> pool(k + 1);
    mat_in<dev> dB(k, 1, vulkan::offset(pool.data(), 1));
    mat_in<dev> dC(1, 1);
    CHECK_NOTHROW(mult(dA, dB, dC));
}

TEST_CASE("vulkan: a product taller than the device's workgroup grid runs in blocks of rows (#1104)", "[vulkan][1104]") {
    // 64-row tiles: 65537 rows of them, more than the 65535 workgroups in y
    // that Vulkan guarantees, in one product. Each submission's block fits;
    // the whole product was refused before.
    require_vulkan();
    struct budget_guard {
        double previous = mtl5_vulkan_set_dispatch_budget(1e300);   // one block would take every row of tiles
        ~budget_guard() { mtl5_vulkan_set_dispatch_budget(previous); }
    } guard;
    const std::size_t m = 65536 * 64 + 1, k = 4, n = 4;
    mat::dense2D<float> A(m, k), B(k, n);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < k; ++j) A(i, j) = float(int((i + 2 * j) % 5) - 2);
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t j = 0; j < n; ++j) B(i, j) = float(int(i * n + j) - 7);
    const auto dA = copy_to<dev>(A);
    const auto dB = copy_to<dev>(B);
    mat_in<dev> dC(m, n);
    // The gemm, in blocks of rows: two where the device allows the minimum
    // of workgroups in y, fewer blocks where it allows more. Four columns by
    // A's rows with k = 4 do not run sgemmfew.comp, which took the whole
    // product in one dispatch of about 1.5 s on the Adreno 623 and lost the
    // device (#1197).
    const std::size_t gemms = mtl5_vulkan_sgemm_submissions(), few = mtl5_vulkan_sgemmfew_submissions();
    mult(dA, dB, dC);
    CHECK(mtl5_vulkan_sgemm_submissions() - gemms >= 1);
    CHECK(mtl5_vulkan_sgemmfew_submissions() == few);
    const auto C = to_host(dC);
    std::size_t wrong = 0;   // small integers: every sum is exact
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            float s = 0.0f;
            for (std::size_t p = 0; p < k; ++p) s += A(i, p) * B(p, j);
            wrong += C(i, j) != s;
        }
    CHECK(wrong == 0);
}

TEST_CASE("vulkan: LU with a general row permutation, many rows moved per panel (#1104)", "[vulkan][1104]") {
    // The other LU tests pivot on the next row. Here the rows of a matrix
    // that needs no interchanges (diagonally dominant by columns, which
    // elimination keeps) are scattered by i -> (37 i + 11) mod 64, so partial
    // pivoting brings far rows up, and each panel of 8 moves up to 16 rows
    // through srowperm.comp.
    require_vulkan();
    const factor_setup setup(8);
    const std::size_t n = 64;
    auto build = [&](auto A) {
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
                A((i * 37 + 11) % n, j) = i == j ? float(200 + i) : float(int((i * 7 + j * 3) % 5) - 2);
        return A;
    };
    const auto R = build(mat_in<memory_space::host, tag::row_major>(n, n));
    auto ref = R;
    std::vector<std::size_t> ref_piv;
    REQUIRE(lu_factor(ref, ref_piv) == 0);
    std::size_t far = 0;
    for (std::size_t i = 0; i < n; ++i) far += ref_piv[i] > i + 1;
    CAPTURE(far);
    CHECK(far >= n / 2);   // mostly not the next row
    check_lu_of<dev, tag::row_major>(R);
    check_lu_of<dev, tag::col_major>(build(mat_in<memory_space::host, tag::col_major>(n, n)));
}

TEST_CASE("vulkan: Cholesky splits a wide trailing update into blocks of rows (#1104)", "[vulkan][1104]") {
    // cholesky_update_rows splits an update of w >= 1024 rows into up to 4
    // blocks; the largest other test is n = 700, one block. n = 1200 with
    // 128-wide panels starts at w = 1072: two blocks.
    require_vulkan();
    const factor_setup setup(128);
    check_cholesky<dev, tag::row_major>(1200);
    check_cholesky<dev, tag::col_major>(1200);
}
