#pragma once
// MTL5 -- the activations of an epilogue (#1122), apart from
// operation/epilogue.hpp so that the device backends, which
// interface/device_dispatch.hpp includes first, can name them.

#include <cstddef>
#include <type_traits>

namespace mtl {

/// The activation of an epilogue, applied after the bias. The values are the
/// device kernels' codes.
enum class activation : int {
    identity  = 0,   ///< none
    gelu      = 1,   ///< x Phi(x), the erf form
    gelu_tanh = 2,   ///< GELU's tanh approximation
    silu      = 3    ///< x / (1 + e^-x)
};

/// How an epilogue combines its residual R with act(C + b) (#1137): added,
/// C = act(C + b) + R, or multiplied element by element, C = act(C + b) * R.
/// The values are the device kernels' codes (0 is "no residual").
enum class residual_op : int {
    add = 1,   ///< + R
    mul = 2    ///< * R, element by element: a gated unit such as SwiGLU
};

/// A per-row attention temperature (#1137): row i, at position pos0 + i, is
/// scaled by 1 + scale * ln(floor((pos0 + i) / floor_len) + 1), as Llama 4's
/// and Mistral 3's attention scale their queries (llama.cpp's
/// llm_graph_input_attn_temp). The epilogue applies it last.
struct row_temperature {
    std::size_t pos0      = 0;
    std::size_t floor_len = 1;
    double      scale     = 0;
};

/// Which elements of a head rope rotates together (#1137): ggml's rope types.
/// The values are the device kernels' codes.
enum class rope_mode : int {
    normal = 0,   ///< pair i is (x[2i], x[2i + 1]): Llama, as GGUF stores its Q and K
    neox   = 1    ///< pair i is (x[i], x[i + head_dim / 2]): GPT-NeoX, Qwen2
};

/// YaRN context scaling of rope (#1137): ggml's freq_scale, ext_factor,
/// attn_factor and correction dimensions. The default is no scaling, which is
/// then exactly plain RoPE.
struct rope_scaling {
    double freq_scale  = 1;   ///< 1 / the scaling factor: theta_interp = freq_scale * theta
    double ext_factor  = 0;   ///< weight of the extrapolation ramp (1 for YaRN, 0 off)
    double attn_factor = 1;   ///< magnitude scale of the rotation's cos and sin
    double corr_low    = 0;   ///< pairs below are extrapolated, ...
    double corr_high   = 0;   ///< ... above interpolated, ramped in between
};

/// One rope call's parameters, as the device backends take them: row i of X
/// is at position pos0 + i, and pair k of each head turns by
/// theta_k = (pos0 + i) theta_scale^k / freq_factor[k], YaRN-scaled.
struct rope_params {
    std::size_t  head_dim    = 0;
    std::size_t  pos0        = 0;
    double       theta_scale = 1;
    rope_mode    mode        = rope_mode::normal;
    rope_scaling scaling     = {};
};

namespace detail {

/// A count or a position as a value of T (#1137): an arithmetic T directly,
/// which rounds once and keeps every integer T holds (a long double holds
/// positions past 2^53); another T through double, since it need not be
/// constructible from std::size_t.
template <typename T>
T count_as(std::size_t v) {
    if constexpr (std::is_arithmetic_v<T>)
        return static_cast<T>(v);
    else
        return static_cast<T>(static_cast<double>(v));
}

} // namespace detail

/// GELU's form, as PyTorch's approximate argument names it.
enum class gelu_approximation { none, tanh };

} // namespace mtl
