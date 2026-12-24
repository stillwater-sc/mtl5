#pragma once
// y = W x for block-quantized W on the device (#1124), checked against the
// host: one set of cases for every backend. The including test file defines,
// before it includes this header:
//   - MTL5_DISPATCH_TRACE 1, then includes <mtl/mtl.hpp> and its backend;
//   - namespace block_gemv_backend { using rt = runtime::<backend>; void require_device();
//     constexpr auto path = ...; }
//   - BLOCK_GEMV_TAG, the Catch2 tag of its backend, such as "[cuda]".
// require_device() skips a test where the backend has no device, or fails it
// where the backend's MTL5_REQUIRE_* variable is set.
//
// The weights are decoded on the device as the host decodes them, but the
// products are summed in another order, so a result is checked against the
// host's decode, summed in double, to within a few float roundings of the
// sum of the products' magnitudes: a decode error is of the order of the
// weights themselves.
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <vector>

namespace block_gemv_cases {

using namespace mtl;
using block_gemv_backend::rt;
using dev  = memory_space::device<rt>;
using shrd = memory_space::shared<rt>;

template <typename Space>
using fvec = vec::dense_vector<float, vec::parameters<tag::col_major, vec::non_fixed::dimension, tag::on_heap,
                                                      std::size_t, Space>>;
using schemes = std::tuple<mx::mxint8, mx::mxfp4, ggml::q8_0, ggml::q4_k, ggml::q6_k, ggml::q4_0, ggml::q5_0, ggml::f16,
                           ggml::bf16>;

// Device memory the caller owns: the backend's runtime, with no allocator,
// as a vector over memory another library allocated has. The backend must
// take its scratch for y over x from its own device memory, not as y's type,
// which cannot be constructed with a size.
struct borrowed {
    using runtime = rt;
    static constexpr bool host_accessible   = false;
    static constexpr bool device_accessible = true;
    static constexpr const char* name = "borrowed";
    template <typename T>
    using handle_type = typename dev::template handle_type<T>;
    template <typename H>
        requires requires(H h, std::size_t i) { dev::offset(h, i); }
    [[nodiscard]] static H offset(H h, std::size_t i) { return dev::offset(h, i); }
};

inline void put16(std::vector<std::byte>& b, std::size_t at, std::uint16_t v) {
    b[at]     = std::byte(v & 0xff);
    b[at + 1] = std::byte(v >> 8);
}

// Random blocks whose scales are finite, normal binary16 values near 1 (or
// E8M0 exponents near 0), so no weight is a NaN, an infinity or a subnormal,
// which a GPU may flush.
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

inline std::vector<float> random_x(std::size_t n, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float> x(n);
    for (auto& v : x) v = d(gen);
    return x;
}

template <typename Space>
fvec<Space> on(const std::vector<float>& h) {
    vec::dense_vector<float> t(h.size());
    for (std::size_t i = 0; i < h.size(); ++i) t[i] = h[i];
    fvec<Space> d(h.size());
    mtl::copy(t, d);
    return d;
}
template <typename Space>
std::vector<float> back(const fvec<Space>& d) {
    vec::dense_vector<float> t(d.size());
    mtl::copy(d, t);
    return std::vector<float>(t.begin(), t.end());
}

// Whether y matches W x as the host decodes W (see the header); counts the
// rows that do not.
template <typename S>
std::size_t mismatches(const mat::block_matrix_view<S>& V, const std::vector<float>& x, const std::vector<float>& y) {
    std::vector<float> row(V.num_cols());
    std::size_t bad = 0;
    for (std::size_t i = 0; i < V.num_rows(); ++i) {
        V.decode_row(i, row.data());
        double sum = 0, mag = 0;
        for (std::size_t j = 0; j < row.size(); ++j) {
            sum += double(row[j]) * double(x[j]);
            mag += std::fabs(double(row[j]) * double(x[j]));
        }
        if (!(std::fabs(double(y[i]) - sum) <= 1e-5 * mag + 1e-30)) ++bad;
    }
    return bad;
}

} // namespace block_gemv_cases

TEMPLATE_LIST_TEST_CASE("block gemv on the device equals the host's decode", "[block_gemv][1124]" BLOCK_GEMV_TAG,
                        block_gemv_cases::schemes) {
    using namespace block_gemv_cases;
    namespace dt = mtl::detail::dispatch_trace;
    block_gemv_backend::require_device();
    using S = TestType;
    // 37 rows, past no workgroup size; a row of 3 blocks, and one of 16
    // blocks of 256 (4096 + weights) or 136 of 32, more units than a
    // workgroup has threads.
    for (const std::size_t blocks : {std::size_t{3}, S::block_size == 256 ? std::size_t{17} : std::size_t{136}}) {
        const std::size_t rows = 37, cols = blocks * S::block_size;
        const auto bytes = random_blocks<S>(rows * blocks, unsigned(blocks));
        const mat::block_matrix_view<S> V(rows, cols, bytes);
        const mat::block_matrix<S, dev> W(V);
        const auto hx = random_x(cols, 5);
        const auto x = on<dev>(hx);
        fvec<dev> y(rows);
        dt::reset();
        mtl::mult(W, x, y);
        CHECK(dt::count(block_gemv_backend::path) == 1);
        CHECK(mismatches(V, hx, back(y)) == 0);
    }
}

TEST_CASE("block gemv on the device compiles for vectors in memory the caller owns", "[block_gemv][1124]" BLOCK_GEMV_TAG) {
    using namespace block_gemv_cases;
    using W = mat::block_matrix<ggml::q4_k, dev>;
    using V = fvec<borrowed>;
    static_assert(!AllocatingMemorySpace<borrowed, float>);
    static_assert(interface::device::block_gemv_dispatches_v<W, V, V>);
    // Taking its address instantiates the backend's block_gemv for V.
    void (*f)(const W&, const V&, V&) = &interface::device::block_gemv<W, V, V>;
    CHECK(f != nullptr);
}

TEMPLATE_LIST_TEST_CASE("block gemv on the device: shared memory, y over x, and the refusals",
                        "[block_gemv][1124]" BLOCK_GEMV_TAG, block_gemv_cases::schemes) {
    using namespace block_gemv_cases;
    block_gemv_backend::require_device();
    using S = TestType;
    // A square W in shared memory, and y = W x into x itself: the product
    // goes through a temporary, and reads x as it was.
    const std::size_t n = S::block_size == 256 ? 256 : 64, blocks = n / S::block_size;
    const auto bytes = random_blocks<S>(n * blocks, 9);
    const mat::block_matrix_view<S> V(n, n, bytes);
    const mat::block_matrix<S, shrd> W(V);
    const auto hx = random_x(n, 3);
    auto x = on<shrd>(hx);
    mtl::mult(W, x, x);
    CHECK(mismatches(V, hx, back(x)) == 0);
    fvec<shrd> wrong(n + 1);
    CHECK_THROWS_AS(mtl::mult(W, x, wrong), std::invalid_argument);
    // W in shared memory, x and y in device memory: the GPU's product, and
    // no host product of device vectors to compile.
    const auto dx = on<dev>(hx);
    fvec<dev> dy(n);
    mtl::mult(W, dx, dy);
    CHECK(mismatches(V, hx, back(dy)) == 0);
    // An empty W: nothing to write.
    const std::vector<std::byte> none;
    const mat::block_matrix<S, dev> E(mat::block_matrix_view<S>(0, n, none));
    fvec<dev> ex = on<dev>(hx), ey(0);
    mtl::mult(E, ex, ey);
    CHECK(ey.size() == 0);
}
