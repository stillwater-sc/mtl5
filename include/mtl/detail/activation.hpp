#pragma once
// MTL5 -- the activations of an epilogue (#1122), apart from
// operation/epilogue.hpp so that the device backends, which
// interface/device_dispatch.hpp includes first, can name them.

namespace mtl {

/// The activation of an epilogue, applied after the bias. The values are the
/// device kernels' codes.
enum class activation : int {
    identity  = 0,   ///< none
    gelu      = 1,   ///< x Phi(x), the erf form
    gelu_tanh = 2,   ///< GELU's tanh approximation
    silu      = 3    ///< x / (1 + e^-x)
};

/// GELU's form, as PyTorch's approximate argument names it.
enum class gelu_approximation { none, tanh };

} // namespace mtl
