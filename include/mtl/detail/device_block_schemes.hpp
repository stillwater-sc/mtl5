#pragma once
// MTL5 -- the block schemes the device kernels decode (#1124).
//
// A device kernel cannot call a scheme's host decode, so each backend's
// block_gemv kernel decodes the schemes it knows by number. This is that
// number, the same on every backend, or -1 for a scheme no kernel decodes,
// whose products stay on the host.

#include <mtl/mat/ggml_schemes.hpp>
#include <mtl/mat/mx_schemes.hpp>

namespace mtl::detail {

template <typename S>
inline constexpr int device_block_scheme_v = -1;
template <> inline constexpr int device_block_scheme_v<mx::mxint8>  = 0;
template <> inline constexpr int device_block_scheme_v<mx::mxfp4>   = 1;
template <> inline constexpr int device_block_scheme_v<ggml::q8_0>  = 2;
template <> inline constexpr int device_block_scheme_v<ggml::q4_k>  = 3;
template <> inline constexpr int device_block_scheme_v<ggml::q6_k>  = 4;
template <> inline constexpr int device_block_scheme_v<ggml::q4_0>  = 5;   // #1138
template <> inline constexpr int device_block_scheme_v<ggml::q5_0>  = 6;
template <> inline constexpr int device_block_scheme_v<ggml::f16>   = 7;
template <> inline constexpr int device_block_scheme_v<ggml::bf16>  = 8;

} // namespace mtl::detail
