#pragma once
// Inference nodes built from MTL5's own operations (#1226): a ViT-B/16
// encoder block, and a Llama 3.2 1B decoder layer as a prefill and as a
// decode step, with float and block-quantized (Q8_0, Q4_K) weights. One set
// of cases for the host and every device backend. The including test file
// defines, before it includes this header:
//   - namespace node_backend { using space = <the memory space the node runs in>;
//     void require_device(); }
//   - NODE_TAG, the Catch2 tag of its backend, such as "[vulkan]".
// require_device() skips a test where the backend has no device, or fails it
// where the backend's MTL5_REQUIRE_* variable is set (the host's does nothing).
//
// Each node runs in float in node_backend::space, and again on the host in
// double, from the same seeded weights and inputs: the reference. Both round
// the attention caches to binary16, as kv_append does, so the reference is
// the node as MTL5 defines it, not the model in exact arithmetic. The shapes
// are the models' structure at a size CI runs in seconds; the full shapes
// are the benchmark's (issue 1226).
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

namespace node_cases {

using namespace mtl;
using node_backend::space;

template <typename V, typename Space, typename Orientation = tag::row_major>
using mat_in = mat::dense2D<V, mat::parameters<Orientation, ::mtl::detail::c_index, mat::non_fixed::dimensions,
                                               tag::on_heap, std::size_t, Space>>;
template <typename V, typename Space>
using vec_in = vec::dense_vector<V, vec::parameters<tag::col_major, vec::non_fixed::dimension, tag::on_heap,
                                                    std::size_t, Space>>;
using hmat = mat::dense2D<float>;

// ---- Seeded values on the host ------------------------------------------

// Uniform in [-a, a).
inline hmat uniform(std::size_t r, std::size_t c, float a, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> d(-a, a);
    hmat M(r, c);
    for (std::size_t i = 0; i < r; ++i)
        for (std::size_t j = 0; j < c; ++j) M(i, j) = d(gen);
    return M;
}
// A norm's gain, or a bias: 1 + uniform(a) or uniform(a).
inline std::vector<float> uniform_vec(std::size_t n, float centre, float a, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> d(-a, a);
    std::vector<float> v(n);
    for (auto& x : v) x = centre + d(gen);
    return v;
}

inline void put16(std::vector<std::byte>& b, std::size_t at, std::uint16_t v) {
    b[at]     = std::byte(v & 0xff);
    b[at + 1] = std::byte(v >> 8);
}
// The binary16 bits of a positive normal value (truncated: only a scale).
inline std::uint16_t half_bits(float x) {
    int e = 0;
    const float m = std::frexp(x, &e);   // x = m 2^e, m in [0.5, 1)
    const int biased = std::clamp(e - 1 + 15, 1, 30);
    return static_cast<std::uint16_t>((biased << 10) | static_cast<int>((m * 2 - 1) * 1024) % 1024);
}

// Random blocks of scheme S whose decoded weights lie within about [-a, a]:
// random quants, with the scales set so the largest quant times its scale
// is about a (a binary16 scale is at least 2^-14, its least normal value).
template <typename S>
std::vector<std::byte> weight_blocks(std::size_t blocks, float a, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> byte(0, 255);
    std::vector<std::byte> b(blocks * S::block_bytes);
    for (auto& v : b) v = std::byte(byte(gen));
    for (std::size_t k = 0; k < blocks; ++k) {
        const std::size_t o = k * S::block_bytes;
        if constexpr (std::is_same_v<S, ggml::q8_0>) {
            put16(b, o, half_bits(std::max(a / 127.0f, 0x1p-14f)));   // d; quants in [-128, 127]
        } else {
            static_assert(std::is_same_v<S, ggml::q4_k>);
            // d and dmin; a weight is d sc q - dmin m, 6-bit sc and m, 4-bit q.
            const std::uint16_t s = half_bits(std::max(a / (63.0f * 15.0f), 0x1p-14f));
            put16(b, o, s);
            put16(b, o + 2, s);
        }
    }
    return b;
}

// ---- A linear layer: y = x W, W in x out --------------------------------

// Its weights as the host reference reads them, in x out: for block-quantized
// weights, their decode. `bytes` holds a quantized layer's blocks, W^T's
// (out x in, in a multiple of the block), empty for a float layer.
struct layer {
    hmat                   w;
    std::vector<std::byte> bytes;
};
template <typename S>
layer quantized(std::size_t in, std::size_t out, unsigned seed) {
    layer L{hmat(in, out), weight_blocks<S>(out * in / S::block_size, 1.0f / std::sqrt(float(in)), seed)};
    const mat::block_matrix_view<S> v(out, in, L.bytes);
    std::vector<float> row(in);
    for (std::size_t o = 0; o < out; ++o) {
        v.decode_row(o, row.data());
        for (std::size_t i = 0; i < in; ++i) L.w(i, o) = row[i];
    }
    return L;
}
inline layer dense(std::size_t in, std::size_t out, unsigned seed) {
    return {uniform(in, out, 1.0f / std::sqrt(float(in)), seed), {}};
}

// ---- The node's values in a space ----------------------------------------

template <typename V, typename Space>
mat_in<V, Space> on(const hmat& h) {
    mat_in<V, memory_space::host> t(h.num_rows(), h.num_cols());
    for (std::size_t i = 0; i < h.num_rows(); ++i)
        for (std::size_t j = 0; j < h.num_cols(); ++j) t(i, j) = V(h(i, j));
    mat_in<V, Space> d(h.num_rows(), h.num_cols());
    mtl::copy(t, d);
    return d;
}
template <typename V, typename Space>
vec_in<V, Space> on(const std::vector<float>& h) {
    vec_in<V, memory_space::host> t(h.size());
    for (std::size_t i = 0; i < h.size(); ++i) t(i) = V(h[i]);
    vec_in<V, Space> d(h.size());
    mtl::copy(t, d);
    return d;
}
template <typename M>
mat::dense2D<double> back(const M& d) {
    mat_in<typename M::value_type, memory_space::host> t(d.num_rows(), d.num_cols());
    mtl::copy(d, t);
    mat::dense2D<double> h(d.num_rows(), d.num_cols());
    for (std::size_t i = 0; i < h.num_rows(); ++i)
        for (std::size_t j = 0; j < h.num_cols(); ++j) h(i, j) = double(t(i, j));
    return h;
}

// A layer in a space: dense weights, or block_matrix<S> of W^T when the node
// runs in float with quantized weights (Q = S). The double reference always
// takes the dense decode.
template <typename V, typename Space, typename Q>
struct layer_in {
    static constexpr bool blocks = !std::is_void_v<Q> && std::is_same_v<V, float>;
    struct none {};
    using block_type = std::conditional_t<blocks, mat::block_matrix<std::conditional_t<blocks, Q, ggml::q8_0>, Space>,
                                          none>;
    mat_in<V, Space> w;
    block_type       b;
    explicit layer_in(const layer& L) : w(on<V, Space>(L.w)), b(make_blocks(L)) {}
    static block_type make_blocks(const layer& L) {
        if constexpr (blocks)
            return block_type(mat::block_matrix_view<Q>(L.w.num_cols(), L.w.num_rows(), L.bytes));
        else
            return {};
    }
};

// y = x W. With blocks, Y^T = W^T X^T: x and y, tokens x features row-major,
// are X^T and Y^T column-major over the same storage.
template <typename V, typename Space, typename Q>
void linear(const mat_in<V, Space>& x, const layer_in<V, Space, Q>& L, mat_in<V, Space>& y) {
    if constexpr (layer_in<V, Space, Q>::blocks) {
        const mat_in<V, Space, tag::col_major> xt(x.num_cols(), x.num_rows(),
                                                   const_cast<mat_in<V, Space>&>(x).data());
        mat_in<V, Space, tag::col_major> yt(y.num_cols(), y.num_rows(), y.data());
        mult(L.b, xt, yt);
    } else {
        mult(x, L.w, y);
    }
}

// ---- ViT-B/16 encoder block ----------------------------------------------

struct vit_shape {
    std::size_t tokens, d, heads, mlp;
};
struct vit_weights {
    vit_shape shape;
    hmat x;
    std::vector<float> g1, b1, g2, b2, bq, bk, bv, bo, bu, bd;
    layer wq, wk, wv, wo, wu, wd;
};
inline vit_weights vit(const vit_shape& s, unsigned seed) {
    const auto d = s.d, m = s.mlp;
    return {s, uniform(s.tokens, d, 1.0f, seed),
            uniform_vec(d, 1, 0.1f, seed + 1), uniform_vec(d, 0, 0.1f, seed + 2),
            uniform_vec(d, 1, 0.1f, seed + 3), uniform_vec(d, 0, 0.1f, seed + 4),
            uniform_vec(d, 0, 0.1f, seed + 5), uniform_vec(d, 0, 0.1f, seed + 6),
            uniform_vec(d, 0, 0.1f, seed + 7), uniform_vec(d, 0, 0.1f, seed + 8),
            uniform_vec(m, 0, 0.1f, seed + 9), uniform_vec(d, 0, 0.1f, seed + 10),
            dense(d, d, seed + 11), dense(d, d, seed + 12), dense(d, d, seed + 13), dense(d, d, seed + 14),
            dense(d, m, seed + 15), dense(m, d, seed + 16)};
}

// X1 = X + proj(attn(LN1 X)), out = X1 + W2 gelu(W1 LN2 X1 + b1) + b2, with
// the biases of the QKV projections: a pre-norm ViT block.
template <typename V, typename Space>
mat::dense2D<double> run_vit(const vit_weights& w) {
    const auto [T, d, heads, m] = w.shape;
    using L = layer_in<V, Space, void>;
    const auto X = on<V, Space>(w.x);
    const L wq(w.wq), wk(w.wk), wv(w.wv), wo(w.wo), wu(w.wu), wd(w.wd);
    const V eps = V(1e-6);
    mat_in<V, Space> h(T, d), q(T, d), k(T, d), v(T, d), a(T, d), x1(T, d), u(T, m), out(T, d);
    row_layer_norm(X, on<V, Space>(w.g1), on<V, Space>(w.b1), h, eps);
    linear(h, wq, q);
    epilogue(q, on<V, Space>(w.bq), activation::identity);
    linear(h, wk, k);
    epilogue(k, on<V, Space>(w.bk), activation::identity);
    linear(h, wv, v);
    epilogue(v, on<V, Space>(w.bv), activation::identity);
    self_attention(q, k, v, d / heads, 1.0 / std::sqrt(double(d / heads)), a);
    linear(a, wo, x1);
    epilogue(x1, on<V, Space>(w.bo), activation::identity, X);
    row_layer_norm(x1, on<V, Space>(w.g2), on<V, Space>(w.b2), h, eps);
    linear(h, wu, u);
    epilogue(u, on<V, Space>(w.bu), activation::gelu);
    linear(u, wd, out);
    epilogue(out, on<V, Space>(w.bd), activation::identity, x1);
    return back(out);
}

// ---- Llama 3.2 1B decoder layer ------------------------------------------

struct llm_shape {
    std::size_t d, heads, kv_heads, head_dim, ffn, prompt;
};
struct llm_weights {
    llm_shape shape;
    hmat x_prompt, x_token;
    std::vector<float> g1, g2;
    layer wq, wk, wv, wo, wg, wu, wd;
};
template <typename Q>
llm_weights llm(const llm_shape& s, unsigned seed) {
    const auto d = s.d, kv = s.kv_heads * s.head_dim, f = s.ffn;
    const auto lay = [&](std::size_t in, std::size_t out, unsigned sd) {
        if constexpr (std::is_void_v<Q>)
            return dense(in, out, sd);
        else
            return quantized<Q>(in, out, sd);
    };
    return {s, uniform(s.prompt, d, 1.0f, seed), uniform(1, d, 1.0f, seed + 1),
            uniform_vec(d, 1, 0.1f, seed + 2), uniform_vec(d, 1, 0.1f, seed + 3),
            lay(d, s.heads * s.head_dim, seed + 4), lay(d, kv, seed + 5), lay(d, kv, seed + 6),
            lay(s.heads * s.head_dim, d, seed + 7), lay(d, f, seed + 8), lay(d, f, seed + 9), lay(f, d, seed + 10)};
}

// One decoder layer over X, rows at positions pos0 ..: X1 = X + Wo attn(rope(Wq h),
// caches += rope(Wk h), Wv h), h = rms(X); out = X1 + Wd (silu(Wg h2) * Wu h2),
// h2 = rms(X1). Llama's rope base of 500000, without its long-context factors.
template <typename V, typename Space, typename Q, typename MC>
mat_in<V, Space> llm_layer(const llm_weights& w, const mat_in<V, Space>& X, std::size_t pos0, MC& kc, MC& vc) {
    const auto& s = w.shape;
    const std::size_t T = X.num_rows(), d = s.d, qd = s.heads * s.head_dim, kvd = s.kv_heads * s.head_dim;
    using L = layer_in<V, Space, Q>;
    const L wq(w.wq), wk(w.wk), wv(w.wv), wo(w.wo), wg(w.wg), wu(w.wu), wd(w.wd);
    const V eps = V(1e-5);
    const double theta = rope_theta_scale(500000.0, s.head_dim);
    mat_in<V, Space> h(T, d), q(T, qd), k(T, kvd), v(T, kvd), a(T, qd), x1(T, d), g(T, s.ffn), u(T, s.ffn),
        out(T, d);
    row_rms_norm(X, on<V, Space>(w.g1), h, eps);
    linear(h, wq, q);
    linear(h, wk, k);
    linear(h, wv, v);
    rope(q, s.head_dim, pos0, theta);
    rope(k, s.head_dim, pos0, theta);
    kv_append(k, v, kc, vc, pos0);
    causal_attention(q, kc, vc, s.head_dim, pos0, 1.0 / std::sqrt(double(s.head_dim)), a);
    linear(a, wo, x1);
    residual_add(x1, X);
    row_rms_norm(x1, on<V, Space>(w.g2), h, eps);
    linear(h, wg, g);
    linear(h, wu, u);
    glu(g, activation::silu, u);
    linear(g, wd, out);
    residual_add(out, x1);
    return out;
}

// The prefill of the prompt, then one decode step at position `prompt`:
// both outputs, the prefill's rows first.
template <typename V, typename Space, typename Q>
std::pair<mat::dense2D<double>, mat::dense2D<double>> run_llm(const llm_weights& w) {
    const auto& s = w.shape;
    const std::size_t kvd = s.kv_heads * s.head_dim;
    mat_in<std::uint16_t, Space> kc(s.prompt + 1, kvd), vc(s.prompt + 1, kvd);
    const auto prefill = llm_layer<V, Space, Q>(w, on<V, Space>(w.x_prompt), 0, kc, vc);
    const auto decode  = llm_layer<V, Space, Q>(w, on<V, Space>(w.x_token), s.prompt, kc, vc);
    return {back(prefill), back(decode)};
}

// ---- The comparison ------------------------------------------------------

// The largest difference from the reference, over its largest magnitude
// (at least 1): the outputs are O(1) to O(10), the sum of residual paths.
// The float nodes came within 1e-7 to 4.1e-5 of the double ones on the
// hosts (x86-64, the A78C, the M2) and the GPUs (lavapipe, the Adreno 623,
// the Orin's, the M2's), the largest where a cached K or V rounds to the
// neighbouring binary16. The bounds below leave room for a GPU's exp and erf, and are
// still far below the O(1) error of a wrong operation, operand or position.
inline double relative_error(const mat::dense2D<double>& got, const mat::dense2D<double>& want) {
    double diff = 0, mag = 1;
    for (std::size_t i = 0; i < want.num_rows(); ++i)
        for (std::size_t j = 0; j < want.num_cols(); ++j) {
            const double e = std::fabs(got(i, j) - want(i, j));
            diff = std::isnan(e) ? INFINITY : std::max(diff, e);
            mag  = std::max(mag, std::fabs(want(i, j)));
        }
    return diff / mag;
}

// CI shapes. ViT-B/16's block is 197 tokens, d 768, 12 heads of 64, MLP 3072;
// this keeps its heads of 64 and MLP ratio of 4. Llama 3.2 1B is d 2048, 32
// query heads and 8 KV heads of 64, FFN 8192: this keeps the heads of 64, the
// 4 query heads per KV head and the FFN ratio of 4, with d a multiple of
// Q4_K's 256-wide block.
inline constexpr vit_shape ci_vit{20, 128, 2, 512};
inline constexpr llm_shape ci_llm{256, 4, 1, 64, 1024, 24};

} // namespace node_cases

TEST_CASE("node: a ViT-B/16 encoder block matches the host's in double (#1226)", "[node][1226]" NODE_TAG) {
    using namespace node_cases;
    node_backend::require_device();
    const auto w   = vit(ci_vit, 11);
    const auto got = run_vit<float, space>(w);
    const auto ref = run_vit<double, mtl::memory_space::host>(w);
    const double err = relative_error(got, ref);
    INFO("relative error " << err);
    CHECK(err <= 1e-4);
}

TEST_CASE("node: a Llama 3.2 1B decoder layer, prefill then decode, matches the host's in double (#1226)",
          "[node][1226]" NODE_TAG) {
    using namespace node_cases;
    node_backend::require_device();
    const auto check = [](auto q, unsigned seed) {
        using Q = typename decltype(q)::type;
        const auto w          = llm<Q>(ci_llm, seed);
        const auto [gp, gd]   = run_llm<float, space, Q>(w);
        const auto [rp, rd]   = run_llm<double, mtl::memory_space::host, Q>(w);
        const double prefill = relative_error(gp, rp), decode = relative_error(gd, rd);
        INFO("prefill " << prefill << ", decode " << decode);
        CHECK(prefill <= 1e-3);
        CHECK(decode <= 1e-3);
    };
    SECTION("float weights") { check(std::type_identity<void>{}, 21); }
    SECTION("Q8_0 weights") { check(std::type_identity<mtl::ggml::q8_0>{}, 31); }
    SECTION("Q4_K weights") { check(std::type_identity<mtl::ggml::q4_k>{}, 41); }
}
