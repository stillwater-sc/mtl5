// The Vulkan row norms, row softmax and row reductions with a row longer than
// one block (#1170): many workgroups share the row (src/vulkan/*_split.comp).
// Each case sets the block small, so that short rows take many blocks, and
// compares with the host's operation. Each test skips itself without a Vulkan
// device, unless MTL5_REQUIRE_VULKAN is set.
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>
#include <mtl/interface/vulkan.hpp>

namespace {
using namespace mtl;
using rt  = runtime::vulkan;
using dev = memory_space::device<rt>;
using host = memory_space::host;

template <typename Space, typename Orientation = tag::row_major>
using fmat = mat::dense2D<float, mat::parameters<Orientation, ::mtl::detail::c_index, mat::non_fixed::dimensions,
                                                 tag::on_heap, std::size_t, Space>>;
template <typename Space>
using fvec = vec::dense_vector<float, vec::parameters<tag::col_major, vec::non_fixed::dimension, tag::on_heap,
                                                      std::size_t, Space>>;

void require_device() {
    if (rt::available()) return;
    if (std::getenv("MTL5_REQUIRE_VULKAN") != nullptr)
        FAIL("MTL5_REQUIRE_VULKAN is set, but Vulkan is not available: " << rt::init_error());
    SKIP("no Vulkan device: " << rt::init_error());
}

/// The block for one scope, restored after it.
struct row_block_scope {
    std::size_t previous;
    explicit row_block_scope(std::size_t block) : previous(mtl5_vulkan_set_row_block(block)) { REQUIRE(previous != 0); }
    ~row_block_scope() { mtl5_vulkan_set_row_block(previous); }
    row_block_scope(const row_block_scope&) = delete;
    row_block_scope& operator=(const row_block_scope&) = delete;
};

/// The dispatch budget for one scope, restored after it, a throw included.
struct dispatch_budget_scope {
    double previous;
    explicit dispatch_budget_scope(double flops) : previous(mtl5_vulkan_set_dispatch_budget(flops)) {}
    ~dispatch_budget_scope() { mtl5_vulkan_set_dispatch_budget(previous); }
    dispatch_budget_scope(const dispatch_budget_scope&) = delete;
    dispatch_budget_scope& operator=(const dispatch_budget_scope&) = delete;
};

/// Entries in about [-4, 4], different in every row.
template <typename Orientation = tag::row_major>
fmat<host, Orientation> filled(std::size_t m, std::size_t n, unsigned seed) {
    fmat<host, Orientation> H(m, n);
    unsigned s = seed;
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            s = s * 1664525u + 1013904223u;
            H(i, j) = float(int(s >> 8) % 2001 - 1000) / 250.0f + float(i);
        }
    return H;
}

fvec<host> ramp(std::size_t n, float a, float b) {
    fvec<host> v(n);
    for (std::size_t j = 0; j < n; ++j) v(j) = a + b * float(j % 17);
    return v;
}

/// The largest |got - want| over the entries, NaN where only one is a NaN.
template <typename A, typename B>
double max_diff(const A& got, const B& want) {
    double d = 0.0;
    for (std::size_t i = 0; i < num_rows(want); ++i)
        for (std::size_t j = 0; j < num_cols(want); ++j) {
            const double g = got(i, j), w = want(i, j);
            if (std::isnan(g) != std::isnan(w)) return std::numeric_limits<double>::quiet_NaN();
            if (!std::isnan(w)) d = std::max(d, std::abs(g - w));
        }
    return d;
}
} // namespace

TEST_CASE("row norms on Vulkan: a long row shared by many workgroups matches the host (#1170)",
          "[row_norm][1170][vulkan]") {
    require_device();
    const row_block_scope scope(256);
    const auto check = [](auto H, const char* layout) {
        INFO(layout);
        const std::size_t m = num_rows(H), n = num_cols(H);
        const auto hg = ramp(n, 0.5f, 0.125f), hb = ramp(n, -1.0f, 0.25f);
        const auto g = copy_to<dev>(hg);
        const auto b = copy_to<dev>(hb);
        auto X = copy_to<dev>(H);
        fmat<host> want(m, n), got(m, n);
        for (const bool layer : {true, false}) {
            INFO("layer " << layer);
            if (layer) row_layer_norm(H, hg, hb, want, 1e-5f);
            else row_rms_norm(H, hg, want, 1e-5f);
            fmat<dev> Y(m, n);
            const std::size_t runs = mtl5_vulkan_row_split_runs();
            if (layer) row_layer_norm(X, g, b, Y, 1e-5f);
            else row_rms_norm(X, g, Y, 1e-5f);
            CHECK(mtl5_vulkan_row_split_runs() - runs == 1);
            CHECK(max_diff(to_host(Y), want) <= 2e-5);
            // In place.
            auto Z = copy_to<dev>(H);
            if (layer) row_layer_norm(Z, g, b, Z, 1e-5f);
            else row_rms_norm(Z, g, Z, 1e-5f);
            CHECK(mtl5_vulkan_row_split_runs() - runs == 2);
            CHECK(max_diff(to_host(Z), want) <= 2e-5);
        }
    };
    // Blocks of 256: 2 with one element in the second, 5 and a short one, 8 whole.
    for (const std::size_t n : {std::size_t(257), std::size_t(1317), std::size_t(2048)}) {
        INFO("n = " << n);
        check(filled(3, n, 11), "row-major");
        check(filled<tag::col_major>(3, n, 12), "column-major");
    }
}

TEST_CASE("row norms on Vulkan: a long row that overflows or underflows is summed again, scaled (#1170)",
          "[row_norm][1170][vulkan]") {
    require_device();
    const row_block_scope scope(256);
    const std::size_t n = 1000;
    fmat<host> H(4, n);
    for (std::size_t j = 0; j < n; ++j) {
        H(0, j) = (j % 2 == 0 ? 3.0e38f : -2.0e38f);   // its sum and mean overflow
        H(1, j) = (j % 3 == 0 ? 1.0e-25f : -2.0e-25f);  // its squares underflow
        H(2, j) = j == 500 ? std::numeric_limits<float>::infinity() : 1.0f;   // keeps the unscaled sums
        H(3, j) = 0.0f;                                  // all zeros
    }
    const auto hg = ramp(n, 1.0f, 0.0f), hb = ramp(n, 0.25f, 0.0f);
    const auto g = copy_to<dev>(hg);
    const auto b = copy_to<dev>(hb);
    const auto X = copy_to<dev>(H);
    // With eps = 1e-12, eps outweighs row 1's variance, rescanned or not:
    // eps = 0 leaves its normalized values near 1, which only the rescan of
    // its underflowing squares gives (review of #1172).
    for (const float eps : {1e-12f, 0.0f})
        for (const bool layer : {true, false}) {
            INFO("layer " << layer << ", eps " << eps);
            fmat<host> want(4, n);
            if (layer) row_layer_norm(H, hg, hb, want, eps);
            else row_rms_norm(H, hg, want, eps);
            fmat<dev> Y(4, n);
            if (layer) row_layer_norm(X, g, b, Y, eps);
            else row_rms_norm(X, g, Y, eps);
            const auto got = to_host(Y);
            INFO("row 0: " << got(0, 0) << " want " << want(0, 0) << "; row 1: " << got(1, 0) << " want "
                           << want(1, 0));
            CHECK(max_diff(got, want) <= 2e-5);
        }
}

TEST_CASE("row softmax on Vulkan: a long row shared by many workgroups matches the host (#1170)",
          "[row_softmax][1170][vulkan]") {
    require_device();
    const row_block_scope scope(256);
    const std::size_t m = 3, n = 1317;
    const auto check = [&](auto H, const char* layout) {
        INFO(layout);
        const auto X = copy_to<dev>(H);
        // No mask; a mask that ends inside the first block; one past it.
        for (const int mode : {0, 1, 2}) {
            INFO("mode " << mode);
            const std::size_t offset = mode == 1 ? 3 : 600;
            fmat<host> want(m, n);
            fmat<dev>  Y(m, n);
            auto       Z = copy_to<dev>(H);
            const std::size_t runs = mtl5_vulkan_row_split_runs();
            if (mode == 0) {
                row_softmax(H, want);
                row_softmax(X, Y);
                row_softmax(Z, Z);
            } else {
                row_softmax(H, want, causal{offset});
                row_softmax(X, Y, causal{offset});
                row_softmax(Z, Z, causal{offset});
            }
            CHECK(mtl5_vulkan_row_split_runs() - runs == 2);
            CHECK(max_diff(to_host(Y), want) <= 1e-6);
            CHECK(max_diff(to_host(Z), want) <= 1e-6);
        }
    };
    check(filled(m, n, 21), "row-major");
    check(filled<tag::col_major>(m, n, 22), "column-major");
}

TEST_CASE("row reductions on Vulkan: a long row shared by many workgroups matches the host (#1170)",
          "[row_reduce][1170][vulkan]") {
    require_device();
    const row_block_scope scope(256);
    const std::size_t m = 5, n = 1317;
    auto H = filled(m, n, 31);
    H(2, 700) = std::numeric_limits<float>::quiet_NaN();   // the maximum keeps a NaN
    H(3, 1316) = 1.0e6f;                                    // the last block holds row 3's maximum
    const auto X = copy_to<dev>(H);
    for (const int op : {0, 1, 2}) {
        INFO("op " << op);
        fvec<host> want(m);
        fvec<dev>  r(m);
        const std::size_t runs = mtl5_vulkan_row_split_runs();
        if (op == 0) {
            row_max(H, want);
            row_max(X, r);
        } else if (op == 1) {
            row_sum(H, want);
            row_sum(X, r);
        } else {
            row_sum_squares(H, want);
            row_sum_squares(X, r);
        }
        CHECK(mtl5_vulkan_row_split_runs() - runs == 1);
        const auto got = to_host(r);
        for (std::size_t i = 0; i < m; ++i) {
            INFO("row " << i << ": " << got(i) << " want " << want(i));
            if (std::isnan(want(i))) {
                CHECK(std::isnan(got(i)));
                continue;
            }
            double scale = 0.0;
            for (std::size_t j = 0; j < n; ++j) scale += op == 2 ? double(H(i, j)) * H(i, j) : std::abs(double(H(i, j)));
            CHECK(std::abs(double(got(i)) - want(i)) <= (op == 0 ? 0.0 : 1e-6 * scale));
        }
    }
}

TEST_CASE("row operations on Vulkan: a row of one block keeps the one-workgroup shaders (#1170)",
          "[row_norm][row_softmax][row_reduce][1170][vulkan]") {
    require_device();
    const row_block_scope scope(256);
    const auto H = filled(2, 256, 41);
    const auto hg = ramp(256, 1.0f, 0.0f), hb = ramp(256, 0.0f, 0.0f);
    const auto X = copy_to<dev>(H);
    const auto g = copy_to<dev>(hg);
    const auto b = copy_to<dev>(hb);
    fmat<dev> Y(2, 256);
    fvec<dev> r(2);
    const std::size_t runs = mtl5_vulkan_row_split_runs();
    row_layer_norm(X, g, b, Y, 1e-5f);
    row_rms_norm(X, g, Y, 1e-5f);
    row_softmax(X, Y);
    row_sum(X, r);
    CHECK(mtl5_vulkan_row_split_runs() == runs);
}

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

TEST_CASE("row norms on Vulkan: the default block splits a row longer than 64 * 1024 (#1170)",
          "[row_norm][1170][vulkan]") {
    require_device();
    const std::size_t n = 64 * 1024 + 3 * 64 + 5;
    const auto H = filled(1, n, 61);
    const auto hg = ramp(n, 1.0f, 0.0f), hb = ramp(n, 0.0f, 0.0f);
    const auto X = copy_to<dev>(H);
    const auto g = copy_to<dev>(hg);
    const auto b = copy_to<dev>(hb);
    fmat<host> want(1, n);
    row_layer_norm(H, hg, hb, want, 1e-5f);
    fmat<dev> Y(1, n);
    const std::size_t runs = mtl5_vulkan_row_split_runs();
    row_layer_norm(X, g, b, Y, 1e-5f);
    CHECK(mtl5_vulkan_row_split_runs() - runs == 1);
    CHECK(max_diff(to_host(Y), want) <= 2e-5);
}
