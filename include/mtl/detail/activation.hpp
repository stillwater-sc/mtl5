#pragma once
// MTL5 -- the activations of an epilogue (#1122), apart from
// operation/epilogue.hpp so that the device backends, which
// interface/device_dispatch.hpp includes first, can name them.

#include <cstddef>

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

/// GELU's form, as PyTorch's approximate argument names it.
enum class gelu_approximation { none, tanh };

} // namespace mtl
