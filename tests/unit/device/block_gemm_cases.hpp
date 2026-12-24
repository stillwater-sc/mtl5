#pragma once
// Y = W X for block-quantized W on the device (#1124), checked against the
// host: one set of cases for every backend. The including test file defines,
// before it includes this header:
//   - MTL5_DISPATCH_TRACE 1, then includes <mtl/mtl.hpp> and its backend;
//   - namespace block_gemm_backend { using rt = runtime::<backend>; void require_device();
//     constexpr auto path = ...; }
//   - BLOCK_GEMM_TAG, the Catch2 tag of its backend, such as "[cuda]".
//
// The device decodes the weights as the host does but sums in its own order,
// so a result is checked against the host's decode summed in double, to
// within 1e-5 of the sum of the products' magnitudes.
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <vector>

namespace block_gemm_cases {

using namespace mtl;
using block_gemm_backend::rt;
using dev  = memory_space::device<rt>;
using shrd = memory_space::shared<rt>;

template <typename Space, typename Orientation = tag::row_major>
using fmat = mat::dense2D<float, mat::parameters<Orientation, ::mtl::detail::c_index, mat::non_fixed::dimensions,
                                                 tag::on_heap, std::size_t, Space>>;
using schemes = std::tuple<mx::mxint8, mx::mxfp4, ggml::q8_0, ggml::q4_k, ggml::q6_k, ggml::q4_0, ggml::q5_0, ggml::f16,
                           ggml::bf16>;

inline void put16(std::vector<std::byte>& b, std::size_t at, std::uint16_t v) {
    b[at]     = std::byte(v & 0xff);
    b[at + 1] = std::byte(v >> 8);
}

// Random blocks with finite, normal scales near 1 (see block_gemv_cases.hpp).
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
            put16(b, o, scale());   // d, or the f16 weight itself
        if constexpr (std::is_same_v<S, ggml::bf16>)   // a normal bfloat16 in [2^-2, 4), either sign
            put16(b, o, static_cast<std::uint16_t>(((byte(gen) & 1) << 15) | ((125 + byte(gen) % 4) << 7) | (byte(gen) & 0x7f)));
        if constexpr (std::is_same_v<S, mx::mxint8> || std::is_same_v<S, mx::mxfp4>)
            b[o] = std::byte(120 + byte(gen) % 15);
    }
    return b;
}

// A host matrix of uniform values in [-1, 1).
inline mat::dense2D<float> random_floats(std::size_t r, std::size_t c, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    mat::dense2D<float> M(r, c);
    for (std::size_t i = 0; i < r; ++i)
        for (std::size_t j = 0; j < c; ++j) M(i, j) = d(gen);
    return M;
}

template <typename Space, typename Orientation = tag::row_major>
fmat<Space, Orientation> on(const mat::dense2D<float>& h) {
    fmat<Space, Orientation> d(h.num_rows(), h.num_cols());
    mat::dense2D<float, mat::parameters<Orientation>> t(h.num_rows(), h.num_cols());
    for (std::size_t i = 0; i < h.num_rows(); ++i)
        for (std::size_t j = 0; j < h.num_cols(); ++j) t(i, j) = h(i, j);
    mtl::copy(t, d);
    return d;
}
template <typename M>
mat::dense2D<float> back(const M& d) {
    mat::dense2D<float, mat::parameters<typename M::orientation>> t(d.num_rows(), d.num_cols());
    mtl::copy(d, t);
    mat::dense2D<float> h(d.num_rows(), d.num_cols());
    for (std::size_t i = 0; i < h.num_rows(); ++i)
        for (std::size_t j = 0; j < h.num_cols(); ++j) h(i, j) = t(i, j);
    return h;
}

// The entries of Y that differ from W X as the host decodes W (see the header).
template <typename S>
std::size_t mismatches(const mat::block_matrix_view<S>& V, const mat::dense2D<float>& X,
                       const mat::dense2D<float>& Y) {
    std::vector<float> row(V.num_cols());
    std::size_t bad = 0;
    for (std::size_t i = 0; i < V.num_rows(); ++i) {
        V.decode_row(i, row.data());
        for (std::size_t j = 0; j < X.num_cols(); ++j) {
            double sum = 0, mag = 0;
            for (std::size_t l = 0; l < row.size(); ++l) {
                sum += double(row[l]) * double(X(l, j));
                mag += std::fabs(double(row[l]) * double(X(l, j)));
            }
            if (!(std::fabs(double(Y(i, j)) - sum) <= 1e-5 * mag + 1e-30)) ++bad;
        }
    }
    return bad;
}

} // namespace block_gemm_cases

TEMPLATE_LIST_TEST_CASE("block gemm on the device equals the host's decode", "[block_gemm][1124]" BLOCK_GEMM_TAG,
                        block_gemm_cases::schemes) {
    using namespace block_gemm_cases;
    namespace dt = mtl::detail::dispatch_trace;
    block_gemm_backend::require_device();
    using S = TestType;
    // 37 rows and 45 columns, past no tile; an inner index of 2 blocks, and
    // for the 32-wide schemes 24 blocks (768), many steps of the tile loop.
    for (const std::size_t blocks : {std::size_t{2}, S::block_size == 256 ? std::size_t{3} : std::size_t{24}}) {
        const std::size_t m = 37, k = blocks * S::block_size, n = 45;
        const auto bytes = random_blocks<S>(m * blocks, unsigned(blocks));
        const mat::block_matrix_view<S> V(m, k, bytes);
        const mat::block_matrix<S, dev> W(V);
        const auto hx = random_floats(k, n, 5);
        // A section is matched by its name, so each block count needs its own.
        DYNAMIC_SECTION("row-major X and Y, " << blocks << " blocks") {
            const auto X = on<dev>(hx);
            fmat<dev> Y(m, n);
            dt::reset();
            mtl::mult(W, X, Y);
            CHECK(dt::count(block_gemm_backend::path) == 1);
            CHECK(mismatches(V, hx, back(Y)) == 0);
        }
        DYNAMIC_SECTION("column-major X and Y, " << blocks << " blocks") {
            const auto X = on<dev, tag::col_major>(hx);
            fmat<dev, tag::col_major> Y(m, n);
            mtl::mult(W, X, Y);
            CHECK(mismatches(V, hx, back(Y)) == 0);
        }
        DYNAMIC_SECTION("column-major X, row-major Y, " << blocks << " blocks") {
            const auto X = on<dev, tag::col_major>(hx);
            fmat<dev> Y(m, n);
            mtl::mult(W, X, Y);
            CHECK(mismatches(V, hx, back(Y)) == 0);
        }
    }
}

TEMPLATE_LIST_TEST_CASE("block gemm on the device: shared memory, Y over X, and the refusals",
                        "[block_gemm][1124]" BLOCK_GEMM_TAG, block_gemm_cases::schemes) {
    using namespace block_gemm_cases;
    block_gemm_backend::require_device();
    using S = TestType;
    // A square W in shared memory with X and Y in device memory, then
    // Y = W X into X itself, in shared memory: through a temporary.
    const std::size_t k = S::block_size == 256 ? 256 : 64, blocks = k / S::block_size, n = 33;
    const auto bytes = random_blocks<S>(k * blocks, 9);
    const mat::block_matrix_view<S> V(k, k, bytes);
    const mat::block_matrix<S, shrd> W(V);
    const auto hx = random_floats(k, n, 3);
    const auto X = on<dev>(hx);
    fmat<dev> Y(k, n);
    mtl::mult(W, X, Y);
    CHECK(mismatches(V, hx, back(Y)) == 0);
    auto Z = on<shrd>(hx);
    mtl::mult(W, Z, Z);
    CHECK(mismatches(V, hx, back(Z)) == 0);
    fmat<shrd> wrong(k, n + 1);
    CHECK_THROWS_AS(mtl::mult(W, Z, wrong), std::invalid_argument);
    // No rows, or no columns: nothing to write.
    const std::vector<std::byte> none;
    const mat::block_matrix<S, dev> E(mat::block_matrix_view<S>(0, k, none));
    fmat<dev> e0(0, n);
    mtl::mult(E, X, e0);
    fmat<dev> X0(k, 0), Y0(k, 0);
    mtl::mult(W, X0, Y0);
    CHECK(e0.num_rows() == 0);
}
