#pragma once
// MTL5 -- y = W x for block-quantized weights in a memory space (#1124).
//
// mult(W, x, y) with W a mat::block_matrix<S, Space>:
//   - in a GPU backend's memory, with x and y float dense_vectors there and a
//     scheme the backend's kernel decodes (detail/device_block_schemes.hpp),
//     on the GPU: MTL5's own kernel decodes each weight inside the product;
//   - in a host-accessible space, through the host products of
//     block_matrix_view (#629) on W.view().
// Anything else does not compile. x and y must have W's columns and rows
// (std::invalid_argument). A y that shares storage with x is computed through
// a temporary on the GPU, as the host product does.

#include <stdexcept>
#include <string>

#include <mtl/concepts/block_scheme.hpp>
#include <mtl/concepts/vector.hpp>
#include <mtl/interface/device_dispatch.hpp>
#include <mtl/mat/block_matrix.hpp>
#include <mtl/mat/block_matrix_view.hpp>
#include <mtl/memory/memory_space.hpp>

#ifdef MTL5_HAS_DEVICE_BACKEND
#define MTL5_BLOCK_GEMV_DEVICE(...) || interface::device::block_gemv_dispatches_v<__VA_ARGS__>
#else
#define MTL5_BLOCK_GEMV_DEVICE(...)
#endif

namespace mtl {

/// y = W x, W block-quantized in a memory space (see the header).
template <BlockScheme S, typename Space, typename VX, typename VY>
    requires ((host_accessible_v<Space> && Vector<VX> && Vector<VY>)
              MTL5_BLOCK_GEMV_DEVICE(mat::block_matrix<S, Space>, VX, VY))
void mult(const mat::block_matrix<S, Space>& W, const VX& x, VY& y) {
    if (x.size() != W.num_cols() || y.size() != W.num_rows())
        throw std::invalid_argument("mult: a " + std::to_string(W.num_rows()) + " x " +
                                    std::to_string(W.num_cols()) + " block matrix times a vector of " +
                                    std::to_string(x.size()) + " into one of " + std::to_string(y.size()));
    // The host product is an else branch, so a call that runs on the GPU
    // never instantiates it: a shared W with device vectors has no host one.
#ifdef MTL5_HAS_DEVICE_BACKEND
    if constexpr (interface::device::block_gemv_dispatches_v<mat::block_matrix<S, Space>, VX, VY>)
        interface::device::block_gemv(W, x, y);
    else
#endif
        mult(W.view(), x, y);
}

} // namespace mtl
