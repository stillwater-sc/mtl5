#pragma once
// add_rows(X, T, Y) on the device (#1148), checked against the host's: one
// set of cases for every backend. The including test file defines, before
// it includes this header:
//   - MTL5_DISPATCH_TRACE 1, then includes <mtl/mtl.hpp> and its backend;
//   - namespace add_rows_backend { using rt = runtime::<backend>; void require_device();
//     constexpr auto path = detail::dispatch_trace::path::add_rows_<backend>;
//     constexpr auto block_path = detail::dispatch_trace::path::block_add_rows_<backend>;
//     using value_types = ...; }
//   - ADD_ROWS_TAG, the Catch2 tag of its backend, such as "[vulkan]".
// require_device() skips a test where the backend has no device, or fails it
// where the backend's MTL5_REQUIRE_* variable is set.
//
// A dense table's sums are exact here, so the device equals the host bit for
// bit. A block table's weights are decoded with the host's arithmetic, but a
// GPU may contract q4_k's d sc q - dmin m into one fused multiply-add (see
// block_gather_cases.hpp), so a sum is checked to within a float rounding of
// its row's largest magnitude.
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <vector>

namespace add_rows_cases {

using namespace mtl;
using add_rows_backend::rt;
using dev  = memory_space::device<rt>;
using shrd = memory_space::shared<rt>;

template <typename V, typename Space, typename Orientation>
using mat_in = mat::dense2D<V, mat::parameters<Orientation, ::mtl::detail::c_index, mat::non_fixed::dimensions,
                                               tag::on_heap, std::size_t, Space>>;

// The handle of element i of a device buffer: the space's offset where it has
// one (Metal and Vulkan buffers), else pointer arithmetic (CUDA and HIP).
template <typename H>
H element(H h, std::size_t i) {
    if constexpr (requires { dev::offset(h, i); }) return dev::offset(h, i);
    else return h + i;
}

// The writable float handle over a byte handle's element (block_matrix's
// bytes() is const): a cast for CUDA and HIP pointers, the same buffer and
// offset for Metal and Vulkan buffers.
template <typename H>
auto as_floats(H h) {
    if constexpr (std::is_pointer_v<H>)
        return reinterpret_cast<float*>(const_cast<std::remove_const_t<std::remove_pointer_t<H>>*>(h));
    else return typename dev::template handle_type<float>{h.object, h.offset};
}

// Exact in float: x(i, j) = i + j / 8 + seed, a multiple of 1/8 below 2^12.
template <typename V, typename Orientation>
mat_in<V, memory_space::host, Orientation> filled(std::size_t m, std::size_t n, int seed) {
    mat_in<V, memory_space::host, Orientation> A(m, n);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) A(i, j) = V(double(i % 512) + double(j % 64) / 8.0 + double(seed));
    return A;
}

template <typename HA, typename HB>
std::size_t mismatches(const HA& a, const HB& b) {
    std::size_t bad = 0;
    for (std::size_t i = 0; i < std::size_t(a.num_rows()); ++i)
        for (std::size_t j = 0; j < std::size_t(a.num_cols()); ++j)
            if (!(a(i, j) == b(i, j))) ++bad;
    return bad;
}

template <typename V, typename Space, typename OX, typename OT, typename OY>
void check_dense(std::size_t m, std::size_t t_rows, std::size_t n) {
    namespace dt = ::mtl::detail::dispatch_trace;
    INFO("m " << m << ", table rows " << t_rows << ", n " << n);
    const auto HX = filled<V, OX>(m, n, 1);
    const auto HT = filled<V, OT>(t_rows, n, -300);
    mat_in<V, memory_space::host, tag::row_major> want(m, n);
    add_rows(HX, HT, want);
    const auto X = copy_to<Space>(HX);
    const auto T = copy_to<Space>(HT);
    mat_in<V, Space, OY> Y(m, n);
    dt::reset();
    add_rows(X, T, Y);
    CHECK(dt::count(add_rows_backend::path) == 1);
    CHECK(mismatches(to_host(Y), want) == 0);
}

using schemes = std::tuple<mx::mxint8, mx::mxfp4, ggml::q8_0, ggml::q4_k, ggml::q6_k, ggml::q4_0, ggml::q5_0, ggml::f16,
                           ggml::bf16>;

inline void put16(std::vector<std::byte>& b, std::size_t at, std::uint16_t v) {
    b[at]     = std::byte(v & 0xff);
    b[at + 1] = std::byte(v >> 8);
}

// Random blocks with finite, normal scales near 1, as block_gather_cases.hpp
// makes them: no weight is a NaN, an infinity or a subnormal.
template <typename S>
std::vector<std::byte> random_blocks(std::size_t blocks, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> byte(0, 255), mant(0, 1023), ex(13, 16);
    std::vector<std::byte> b(blocks * S::block_bytes);
    for (auto& v : b) v = std::byte(byte(gen));
    const auto scale = [&] { return static_cast<std::uint16_t>((ex(gen) << 10) | mant(gen)); };
    for (std::size_t k = 0; k < blocks; ++k) {
        const std::size_t o = k * S::block_bytes;
        if constexpr (std::is_same_v<S, ggml::q8_0>) put16(b, o, scale());
        if constexpr (std::is_same_v<S, ggml::q4_k>) { put16(b, o, scale()); put16(b, o + 2, scale()); }
        if constexpr (std::is_same_v<S, ggml::q6_k>) put16(b, o + 208, scale());
        if constexpr (std::is_same_v<S, ggml::q4_0> || std::is_same_v<S, ggml::q5_0> || std::is_same_v<S, ggml::f16>)
            put16(b, o, scale());
        if constexpr (std::is_same_v<S, ggml::bf16>)
            put16(b, o, static_cast<std::uint16_t>(((byte(gen) & 1) << 15) | ((125 + byte(gen) % 4) << 7) | (byte(gen) & 0x7f)));
        if constexpr (std::is_same_v<S, mx::mxint8> || std::is_same_v<S, mx::mxfp4>)
            b[o] = std::byte(120 + byte(gen) % 15);
    }
    return b;
}

// The rows of Y that are not X's plus the table's, decoded (see the header).
template <typename S, typename HX, typename HY>
std::size_t block_mismatches(const mat::block_matrix_view<S>& V, const HX& X, const HY& Y) {
    std::vector<float> row(V.num_cols());
    std::size_t bad = 0;
    for (std::size_t i = 0; i < std::size_t(X.num_rows()); ++i) {
        V.decode_row(i, row.data());
        float big = 1.0f;
        for (std::size_t j = 0; j < row.size(); ++j) big = std::max(big, std::fabs(row[j]) + std::fabs(X(i, j)));
        bool ok = true;
        for (std::size_t j = 0; j < row.size(); ++j)
            if (!(std::fabs(Y(i, j) - (X(i, j) + row[j])) <= 4e-7f * big)) ok = false;
        if (!ok) ++bad;
    }
    return bad;
}

} // namespace add_rows_cases

TEMPLATE_LIST_TEST_CASE("add_rows on the device equals the host's (#1148)", "[add_rows][1148]" ADD_ROWS_TAG,
                        add_rows_backend::value_types) {
    using namespace add_rows_cases;
    using V = TestType;
    add_rows_backend::require_device();
    // Gemma 3's 4096 patches of 1152 are the size of the last; a table of
    // more rows than X; every orientation.
    check_dense<V, dev, tag::row_major, tag::row_major, tag::row_major>(5, 5, 7);
    check_dense<V, dev, tag::row_major, tag::col_major, tag::row_major>(9, 12, 33);
    check_dense<V, dev, tag::col_major, tag::row_major, tag::col_major>(17, 20, 3);
    check_dense<V, shrd, tag::col_major, tag::col_major, tag::row_major>(6, 6, 129);
    check_dense<V, dev, tag::row_major, tag::row_major, tag::row_major>(4096, 4100, 1152);
}

TEMPLATE_LIST_TEST_CASE("add_rows on the device: Y = X, a Y over the table, and the refusals (#1148)",
                        "[add_rows][1148]" ADD_ROWS_TAG, add_rows_backend::value_types) {
    using namespace add_rows_cases;
    using V = TestType;
    add_rows_backend::require_device();
    namespace dt = ::mtl::detail::dispatch_trace;
    const std::size_t m = 8, n = 12;
    const auto HX = filled<V, tag::row_major>(m, n, 1);
    const auto HT = filled<V, tag::row_major>(m, n, -300);
    mat_in<V, memory_space::host, tag::row_major> want(m, n);
    add_rows(HX, HT, want);
    // In place, into X and into the table (Metal and Vulkan run kernels over
    // the one buffer: separate arguments may not alias), and into both.
    auto X = copy_to<dev>(HX);
    const auto T = copy_to<dev>(HT);
    dt::reset();
    add_rows(X, T, X);
    CHECK(dt::count(add_rows_backend::path) == 1);
    CHECK(mismatches(to_host(X), want) == 0);
    const auto X1 = copy_to<dev>(HX);
    auto T1 = copy_to<dev>(HT);
    add_rows(X1, T1, T1);
    CHECK(mismatches(to_host(T1), want) == 0);
    auto B = copy_to<dev>(HX);
    add_rows(B, B, B);
    mat_in<V, memory_space::host, tag::row_major> twice(m, n);
    add_rows(HX, HX, twice);
    CHECK(mismatches(to_host(B), twice) == 0);
    // A column-major Y over the row-major table's buffer: written in place,
    // Y(1, 0) would change T(0, 1) before it is read.
    auto X2 = copy_to<dev>(HX);
    auto T2 = copy_to<dev>(HT);
    mat_in<V, dev, tag::col_major> Y(m, n, T2.data());
    add_rows(X2, T2, Y);
    CHECK(mismatches(to_host(Y), want) == 0);
    // In place at an offset inside a larger buffer (see the block case).
    {
        const std::size_t skip = 64;
        const auto HB0 = filled<V, tag::row_major>(skip + m, n, 1);
        auto big = copy_to<dev>(HB0);
        mat_in<V, dev, tag::row_major> Z(m, n, element(big.data(), skip * n));
        add_rows(Z, T, Z);
        const auto HB = to_host(big);
        std::size_t bad = 0;
        for (std::size_t i = 0; i < skip + m; ++i)
            for (std::size_t j = 0; j < n; ++j)
                if (!(HB(i, j) == (i < skip ? HB0(i, j) : HB0(i, j) + HT(i - skip, j)))) ++bad;
        CHECK(bad == 0);
    }
    // Shapes are checked before the device is asked.
    mat_in<V, dev, tag::row_major> shorter(m - 1, n), wrong(m, n + 1);
    CHECK_THROWS_AS(add_rows(X2, shorter, wrong), std::invalid_argument);
    CHECK_THROWS_AS(add_rows(X2, T, wrong), std::invalid_argument);
    mat_in<V, dev, tag::row_major> E(0, n), EY(0, n);
    add_rows(E, T, EY);
    CHECK(EY.num_rows() == 0);
}

TEMPLATE_LIST_TEST_CASE("add_rows with a block table on the device equals the host's decode (#1148)",
                        "[add_rows][1148]" ADD_ROWS_TAG, add_rows_cases::schemes) {
    using namespace add_rows_cases;
    namespace dt = ::mtl::detail::dispatch_trace;
    add_rows_backend::require_device();
    using S = TestType;
    // A table of 37 rows for 29 patches; rows of 3 blocks, and of more
    // weights than a workgroup has threads.
    for (const std::size_t blocks : {std::size_t{3}, S::block_size == 256 ? std::size_t{5} : std::size_t{40}}) {
        const std::size_t rows = 37, m = 29, cols = blocks * S::block_size;
        INFO("cols = " << cols);
        const auto bytes = random_blocks<S>(rows * blocks, unsigned(blocks) + 7);
        const mat::block_matrix_view<S> V(rows, cols, bytes);
        const mat::block_matrix<S, dev> W(V);
        const auto HX = filled<float, tag::row_major>(m, cols, 0);
        const auto X = copy_to<dev>(HX);
        mat_in<float, dev, tag::row_major> Y(m, cols);
        dt::reset();
        add_rows(X, W, Y);
        CHECK(dt::count(add_rows_backend::block_path) == 1);
        CHECK(block_mismatches(V, HX, to_host(Y)) == 0);
        // Column-major, into X itself, in shared memory.
        const mat::block_matrix<S, shrd> WS(V);
        auto XS = copy_to<shrd>(filled<float, tag::col_major>(m, cols, 0));
        dt::reset();
        add_rows(XS, WS, XS);
        CHECK(dt::count(add_rows_backend::block_path) == 1);
        CHECK(block_mismatches(V, HX, to_host(XS)) == 0);
    }
}

TEST_CASE("add_rows with a block table on the device: a Y over the table's own bytes (#1148)",
          "[add_rows][1148]" ADD_ROWS_TAG) {
    using namespace add_rows_cases;
    add_rows_backend::require_device();
    using S = ggml::q8_0;
    // 4 x 256 floats (4 KiB) over a 256-column table of 32 rows (8.5 KiB):
    // written in place, Y's rows would overwrite table rows that other
    // workgroups are still decoding.
    const std::size_t rows = 32, m = 4, blocks = 8, cols = blocks * S::block_size;
    const auto bytes = random_blocks<S>(rows * blocks, 13);
    const mat::block_matrix_view<S> V(rows, cols, bytes);
    mat::block_matrix<S, dev> W(V);
    const auto HX = filled<float, tag::row_major>(m, cols, 1);
    const auto X = copy_to<dev>(HX);
    mat_in<float, dev, tag::row_major> Y(m, cols, as_floats(W.bytes().data()));
    add_rows(X, W, Y);
    CHECK(block_mismatches(V, HX, to_host(Y)) == 0);
}

TEMPLATE_LIST_TEST_CASE("add_rows with a block table on the device: a Y over X, and the refusals (#1148)",
                        "[add_rows][1148]" ADD_ROWS_TAG, add_rows_cases::schemes) {
    using namespace add_rows_cases;
    add_rows_backend::require_device();
    using S = TestType;
    // Rows of at least 32: a one-element scheme's 6 x 1 would lay out alike
    // in either orientation, and the overlap would not show.
    const std::size_t blocks = S::block_size == 1 ? 32 : 1;
    const std::size_t rows = 6, m = 6, cols = blocks * S::block_size;
    const auto bytes = random_blocks<S>(rows * blocks, 11);
    const mat::block_matrix_view<S> V(rows, cols, bytes);
    const mat::block_matrix<S, dev> W(V);
    // A column-major Y over the row-major X's buffer: in place, row 0 of Y
    // would change X's first row before rows 1 .. are read.
    const auto HX = filled<float, tag::row_major>(m, cols, 2);
    auto X = copy_to<dev>(HX);
    mat_in<float, dev, tag::col_major> Y(m, cols, X.data());
    add_rows(X, W, Y);
    CHECK(block_mismatches(V, HX, to_host(Y)) == 0);
    // In place at an offset inside a larger buffer: Vulkan binds from an
    // aligned base below the offset and rebases Y's offset to it, and the
    // in-place read must use that rebased offset too.
    {
        const std::size_t skip = 64;
        auto big = copy_to<dev>(filled<float, tag::row_major>(skip + m, cols, 2));
        mat_in<float, dev, tag::row_major> Z(m, cols, element(big.data(), skip * cols));
        add_rows(Z, W, Z);
        const auto HB = to_host(big);
        mat_in<float, memory_space::host, tag::row_major> got(m, cols), before(m, cols);
        const auto HB0 = filled<float, tag::row_major>(skip + m, cols, 2);
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < cols; ++j) {
                got(i, j)    = HB(skip + i, j);
                before(i, j) = HB0(skip + i, j);
            }
        CHECK(block_mismatches(V, before, got) == 0);
        bool untouched = true;   // the rows before Z
        for (std::size_t i = 0; i < skip; ++i)
            for (std::size_t j = 0; j < cols; ++j)
                if (HB(i, j) != HB0(i, j)) untouched = false;
        CHECK(untouched);
    }
    mat_in<float, dev, tag::row_major> X7(7, cols), Y7(7, cols), wrong(m, cols + 1);
    CHECK_THROWS_AS(add_rows(X7, W, Y7), std::invalid_argument);   // 6 table rows for 7
    CHECK_THROWS_AS(add_rows(X, W, wrong), std::invalid_argument);
}
