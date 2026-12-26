#pragma once
// The row norms, row softmax and row reductions with a row longer than one
// block, which many workgroups (threadgroups, blocks) share (#1170, #1174):
// one set of cases for every backend that splits a long row. Each case sets
// the block small, so that short rows take many blocks, and compares with the
// host's operation. The including test file defines, before it includes this
// header:
//   - namespace row_split_backend { using rt = runtime::<backend>; void require_device();
//     std::size_t set_row_block(std::size_t); std::size_t split_runs(); }
//   - ROW_SPLIT_NAME, the backend's name in the test names, such as "Vulkan";
//   - ROW_SPLIT_TAG, its Catch2 tag, such as "[vulkan]";
//   - ROW_SPLIT_DEFAULT_BLOCK, the backend's default block, such as 64 * 1024;
//   - optionally ROW_SPLIT_DOUBLE, for a backend that also splits double rows;
//   - optionally ROW_SPLIT_MAX_ROWS, for a backend that splits only a matrix
//     of fewer rows.
// set_row_block returns the previous block, or 0 for a block the backend
// refuses; split_runs counts the operations that ran split.
#include <cmath>
#include <cstddef>
#include <limits>

#include <catch2/catch_test_macros.hpp>

namespace row_split_cases {
using namespace mtl;
using row_split_backend::require_device;
using rt   = row_split_backend::rt;
using dev  = memory_space::device<rt>;
using host = memory_space::host;

template <typename Space, typename Orientation = tag::row_major>
using fmat = mat::dense2D<float, mat::parameters<Orientation, ::mtl::detail::c_index, mat::non_fixed::dimensions,
                                                 tag::on_heap, std::size_t, Space>>;
template <typename Space>
using fvec = vec::dense_vector<float, vec::parameters<tag::col_major, vec::non_fixed::dimension, tag::on_heap,
                                                      std::size_t, Space>>;

/// The block for one scope, restored after it.
struct row_block_scope {
    std::size_t previous;
    explicit row_block_scope(std::size_t block) : previous(row_split_backend::set_row_block(block)) {
        REQUIRE(previous != 0);
    }
    ~row_block_scope() { row_split_backend::set_row_block(previous); }
    row_block_scope(const row_block_scope&) = delete;
    row_block_scope& operator=(const row_block_scope&) = delete;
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

inline fvec<host> ramp(std::size_t n, float a, float b) {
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
#ifdef ROW_SPLIT_DOUBLE
template <typename Space, typename Orientation = tag::row_major>
using dmat = mat::dense2D<double, mat::parameters<Orientation, ::mtl::detail::c_index, mat::non_fixed::dimensions,
                                                  tag::on_heap, std::size_t, Space>>;
template <typename Space>
using dvec = vec::dense_vector<double, vec::parameters<tag::col_major, vec::non_fixed::dimension, tag::on_heap,
                                                       std::size_t, Space>>;
#endif
} // namespace row_split_cases

using namespace row_split_cases;

TEST_CASE("row norms on " ROW_SPLIT_NAME ": a long row shared by many workgroups matches the host",
          "[row_norm][row_split]" ROW_SPLIT_TAG) {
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
            const std::size_t runs = row_split_backend::split_runs();
            if (layer) row_layer_norm(X, g, b, Y, 1e-5f);
            else row_rms_norm(X, g, Y, 1e-5f);
            CHECK(row_split_backend::split_runs() - runs == 1);
            CHECK(max_diff(to_host(Y), want) <= 2e-5);
            // In place.
            auto Z = copy_to<dev>(H);
            if (layer) row_layer_norm(Z, g, b, Z, 1e-5f);
            else row_rms_norm(Z, g, Z, 1e-5f);
            CHECK(row_split_backend::split_runs() - runs == 2);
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

TEST_CASE("row norms on " ROW_SPLIT_NAME ": a long row that overflows or underflows is summed again, scaled",
          "[row_norm][row_split]" ROW_SPLIT_TAG) {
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

TEST_CASE("row softmax on " ROW_SPLIT_NAME ": a long row shared by many workgroups matches the host",
          "[row_softmax][row_split]" ROW_SPLIT_TAG) {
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
            const std::size_t runs = row_split_backend::split_runs();
            if (mode == 0) {
                row_softmax(H, want);
                row_softmax(X, Y);
                row_softmax(Z, Z);
            } else {
                row_softmax(H, want, causal{offset});
                row_softmax(X, Y, causal{offset});
                row_softmax(Z, Z, causal{offset});
            }
            CHECK(row_split_backend::split_runs() - runs == 2);
            CHECK(max_diff(to_host(Y), want) <= 1e-6);
            CHECK(max_diff(to_host(Z), want) <= 1e-6);
        }
    };
    check(filled(m, n, 21), "row-major");
    check(filled<tag::col_major>(m, n, 22), "column-major");
}

TEST_CASE("row reductions on " ROW_SPLIT_NAME ": a long row shared by many workgroups matches the host",
          "[row_reduce][row_split]" ROW_SPLIT_TAG) {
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
        const std::size_t runs = row_split_backend::split_runs();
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
        CHECK(row_split_backend::split_runs() - runs == 1);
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

TEST_CASE("row operations on " ROW_SPLIT_NAME ": a row of one block keeps the unsplit kernels",
          "[row_norm][row_softmax][row_reduce][row_split]" ROW_SPLIT_TAG) {
    require_device();
    const row_block_scope scope(256);
    const auto H = filled(2, 256, 41);
    const auto hg = ramp(256, 1.0f, 0.0f), hb = ramp(256, 0.0f, 0.0f);
    const auto X = copy_to<dev>(H);
    const auto g = copy_to<dev>(hg);
    const auto b = copy_to<dev>(hb);
    fmat<dev> Y(2, 256);
    fvec<dev> r(2);
    const std::size_t runs = row_split_backend::split_runs();
    row_layer_norm(X, g, b, Y, 1e-5f);
    row_rms_norm(X, g, Y, 1e-5f);
    row_softmax(X, Y);
    row_sum(X, r);
    CHECK(row_split_backend::split_runs() == runs);
}

TEST_CASE("row norms on " ROW_SPLIT_NAME ": the default block splits a row longer than it, and no shorter one",
          "[row_norm][row_split]" ROW_SPLIT_TAG) {
    require_device();
    {   // A row of exactly the default block runs unsplit.
        const std::size_t n = ROW_SPLIT_DEFAULT_BLOCK;
        const auto X = copy_to<dev>(filled(1, n, 59));
        const auto g = copy_to<dev>(ramp(n, 1.0f, 0.0f));
        fmat<dev> Y(1, n);
        const std::size_t runs = row_split_backend::split_runs();
        row_rms_norm(X, g, Y, 1e-5f);
        CHECK(row_split_backend::split_runs() == runs);
    }
    const std::size_t n = ROW_SPLIT_DEFAULT_BLOCK + 3 * 64 + 5;
    const auto H = filled(1, n, 61);
    const auto hg = ramp(n, 1.0f, 0.0f), hb = ramp(n, 0.0f, 0.0f);
    const auto X = copy_to<dev>(H);
    const auto g = copy_to<dev>(hg);
    const auto b = copy_to<dev>(hb);
    fmat<host> want(1, n);
    row_layer_norm(H, hg, hb, want, 1e-5f);
    fmat<dev> Y(1, n);
    const std::size_t runs = row_split_backend::split_runs();
    row_layer_norm(X, g, b, Y, 1e-5f);
    CHECK(row_split_backend::split_runs() - runs == 1);
    CHECK(max_diff(to_host(Y), want) <= 2e-5);
}

#ifdef ROW_SPLIT_DOUBLE
TEST_CASE("row operations on " ROW_SPLIT_NAME ": a long double row shared by many workgroups matches the host",
          "[row_norm][row_softmax][row_reduce][row_split]" ROW_SPLIT_TAG) {
    require_device();
    const row_block_scope scope(256);
    const std::size_t m = 4, n = 1317;
    const auto check = [&](auto H, const char* layout) {
        INFO(layout);
        // Row 0 overflows in its sums, row 1 underflows in its squares: double's
        // own limits, which the rescan's exponent bound (1022) must keep.
        for (std::size_t j = 0; j < n; ++j) {
            H(0, j) = j % 2 == 0 ? 1.5e308 : -1.0e308;
            H(1, j) = j % 3 == 0 ? 1.0e-170 : -2.0e-170;
            H(2, j) = double(int(j * 37 % 101) - 50) / 8.0;
            H(3, j) = double(int(j * 53 % 97) - 48) / 16.0 + 3.0;
        }
        dvec<host> hg(n), hb(n);
        for (std::size_t j = 0; j < n; ++j) {
            hg(j) = 0.5 + 0.125 * double(j % 17);
            hb(j) = -1.0 + 0.25 * double(j % 13);
        }
        const auto X = copy_to<dev>(H);
        const auto g = copy_to<dev>(hg);
        const auto b = copy_to<dev>(hb);
        // Infinite unless both are finite, or equal: std::max would drop a NaN.
        const auto rel = [](double got, double want) {
            if (!std::isfinite(got) || !std::isfinite(want))
                return got == want ? 0.0 : std::numeric_limits<double>::infinity();
            return std::abs(got - want) / std::max(1.0, std::abs(want));
        };
        const std::size_t runs = row_split_backend::split_runs();
        {
            dmat<host> want(m, n);
            dmat<dev>  Y(m, n);
            row_layer_norm(H, hg, hb, want, 0.0);
            row_layer_norm(X, g, b, Y, 0.0);
            const auto got = to_host(Y);
            double d = 0.0;
            for (std::size_t i = 0; i < m; ++i)
                for (std::size_t j = 0; j < n; ++j) d = std::max(d, rel(got(i, j), want(i, j)));
            CHECK(d <= 1e-12);
            row_rms_norm(H, hg, want, 0.0);
            row_rms_norm(X, g, Y, 0.0);
            const auto got2 = to_host(Y);
            d = 0.0;
            for (std::size_t i = 0; i < m; ++i)
                for (std::size_t j = 0; j < n; ++j) d = std::max(d, rel(got2(i, j), want(i, j)));
            CHECK(d <= 1e-12);
        }
        {   // The softmax of the ordinary rows, under a mask that ends inside the second block.
            dmat<host> Hs(2, n);
            for (std::size_t j = 0; j < n; ++j) {
                Hs(0, j) = H(2, j);
                Hs(1, j) = H(3, j);
            }
            const auto Xs = copy_to<dev>(Hs);
            dmat<host> want(2, n);
            dmat<dev>  Y(2, n);
            row_softmax(Hs, want, causal{300});
            row_softmax(Xs, Y, causal{300});
            CHECK(max_diff(to_host(Y), want) <= 1e-15);
        }
        {
            dvec<host> want(m);
            dvec<dev>  r(m);
            row_max(H, want);
            row_max(X, r);
            auto got = to_host(r);
            for (std::size_t i = 0; i < m; ++i) CHECK(got(i) == want(i));
            dmat<host> Hs(2, n);
            for (std::size_t j = 0; j < n; ++j) {
                Hs(0, j) = H(2, j);
                Hs(1, j) = H(3, j);
            }
            const auto Xs = copy_to<dev>(Hs);
            dvec<host> want2(2);
            dvec<dev>  r2(2);
            row_sum(Hs, want2);
            row_sum(Xs, r2);
            got = to_host(r2);
            for (std::size_t i = 0; i < 2; ++i) CHECK(std::abs(got(i) - want2(i)) <= 1e-12 * n);
        }
        CHECK(row_split_backend::split_runs() - runs == 5);
    };
    check(dmat<host>(m, n), "row-major");
    check(dmat<host, tag::col_major>(m, n), "column-major");
}
#endif

#ifdef ROW_SPLIT_MAX_ROWS
TEST_CASE("row operations on " ROW_SPLIT_NAME ": a matrix of many long rows keeps the unsplit kernels",
          "[row_norm][row_softmax][row_reduce][row_split]" ROW_SPLIT_TAG) {
    require_device();
    const row_block_scope scope(256);
    const std::size_t n = 257;   // two blocks
    for (const std::size_t m : {std::size_t(ROW_SPLIT_MAX_ROWS) - 1, std::size_t(ROW_SPLIT_MAX_ROWS)}) {
        INFO("m = " << m);
        const auto H = filled(m, n, 71);
        const auto hg = ramp(n, 0.5f, 0.125f), hb = ramp(n, -1.0f, 0.25f);
        const auto X = copy_to<dev>(H);
        const auto g = copy_to<dev>(hg);
        const auto b = copy_to<dev>(hb);
        fmat<host> want(m, n);
        fmat<dev>  Y(m, n);
        fvec<host> wr(m);
        fvec<dev>  r(m);
        const std::size_t runs = row_split_backend::split_runs();
        row_layer_norm(H, hg, hb, want, 1e-5f);
        row_layer_norm(X, g, b, Y, 1e-5f);
        CHECK(max_diff(to_host(Y), want) <= 2e-5);
        row_softmax(H, want);
        row_softmax(X, Y);
        CHECK(max_diff(to_host(Y), want) <= 1e-6);
        row_max(H, wr);
        row_max(X, r);
        const auto got = to_host(r);
        for (std::size_t i = 0; i < m; ++i) CHECK(got(i) == wr(i));
        CHECK(row_split_backend::split_runs() - runs == (m < ROW_SPLIT_MAX_ROWS ? 3u : 0u));
    }
}
#endif
