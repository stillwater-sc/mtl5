#pragma once
// MTL5 -- y = W x and Y = W X for block-quantized weights (#1124).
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
//
// mult(W, X, Y) is the gemm, Y (m x n) = W (m x k) X (k x n), for W a
// block_matrix_view<S> or a block_matrix<S, Space>, and X and Y matrices of
// either orientation (a prefill's activations, tokens x features row-major,
// are X column-major). On the host W is decoded 64 rows at a time into a
// tile, which mult() multiplies by X, so the product runs at the dense gemm's
// rate (BLAS where linked). On a GPU, with X and Y dense2D<float> in the
// backend's memory, each workgroup decodes tiles of W into shared memory as
// the product reads them. A Y that shares storage with X, or on the host with
// a view's encoded bytes (memory the caller owns), is computed through a
// temporary. A block_matrix owns its bytes and exposes them only as const,
// so no Y is over them. X and Y may be one-based (issue 1133).

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <mtl/concepts/block_scheme.hpp>
#include <mtl/concepts/matrix.hpp>
#include <mtl/concepts/vector.hpp>
#include <mtl/detail/exceptions.hpp>
#include <mtl/detail/same_object.hpp>
#include <mtl/interface/device_dispatch.hpp>
#include <mtl/mat/block_matrix.hpp>
#include <mtl/mat/block_matrix_view.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/memory/memory_space.hpp>
#include <mtl/operation/mult.hpp>

#ifdef MTL5_HAS_DEVICE_BACKEND
#define MTL5_BLOCK_GEMV_DEVICE(...) || interface::device::block_gemv_dispatches_v<__VA_ARGS__>
#define MTL5_BLOCK_GEMM_DEVICE(...) || interface::device::block_gemm_dispatches_v<__VA_ARGS__>
#else
#define MTL5_BLOCK_GEMV_DEVICE(...)
#define MTL5_BLOCK_GEMM_DEVICE(...)
#endif

namespace mtl {

/// y = W x, W block-quantized in a memory space (see the header).
template <BlockScheme S, typename Space, typename VX, typename VY>
    requires ((host_accessible_v<Space> && Vector<VX> && Vector<VY>)
              MTL5_BLOCK_GEMV_DEVICE(mat::block_matrix<S, Space>, VX, VY))
void mult(const mat::block_matrix<S, Space>& W, const VX& x, VY& y) {
    if (x.size() != W.num_cols() || y.size() != W.num_rows())
        ::mtl::detail::throw_or_abort(std::invalid_argument("mult: a " + std::to_string(W.num_rows()) + " x " +
                                    std::to_string(W.num_cols()) + " block matrix times a vector of " +
                                    std::to_string(x.size()) + " into one of " + std::to_string(y.size())));
    // The host product is an else branch, so a call that runs on the GPU
    // never instantiates it: a shared W with device vectors has no host one.
#ifdef MTL5_HAS_DEVICE_BACKEND
    if constexpr (interface::device::block_gemv_dispatches_v<mat::block_matrix<S, Space>, VX, VY>)
        interface::device::block_gemv(W, x, y);
    else
#endif
        mult(W.view(), x, y);
}

namespace detail {
/// The index base of a matrix type, 0 for a type without an index_type.
template <typename M>
struct block_gemm_index_base : std::integral_constant<std::size_t, 0> {};
template <typename M>
    requires requires { M::index_type::base; }
struct block_gemm_index_base<M> : std::integral_constant<std::size_t, M::index_type::base> {};

/// Whether M is a dense2D, whose elements the tiles can read in place.
template <typename M>
struct block_gemm_dense : std::false_type {};
template <typename V, typename P>
struct block_gemm_dense<mat::dense2D<V, P>> : std::true_type {};

inline void check_block_gemm_sizes(std::size_t m, std::size_t k, std::size_t xr, std::size_t xc, std::size_t yr,
                                   std::size_t yc) {
    if (xr != k || yr != m || yc != xc)
        ::mtl::detail::throw_or_abort(std::invalid_argument("mult: a " + std::to_string(m) + " x " + std::to_string(k) +
                                    " block matrix times a " + std::to_string(xr) + " x " + std::to_string(xc) +
                                    " matrix into a " + std::to_string(yr) + " x " + std::to_string(yc) + " one"));
}
} // namespace detail

/// Y = W X on the host: W decoded 64 rows at a time, each tile multiplied by
/// X through mult(), in the common type of float and X's elements.
template <BlockScheme S, Matrix MX, Matrix MY>
void mult(const mat::block_matrix_view<S>& W, const MX& X, MY& Y) {
    const std::size_t m = W.num_rows(), k = W.num_cols();
    const auto n = static_cast<std::size_t>(X.num_cols());
    detail::check_block_gemm_sizes(m, k, static_cast<std::size_t>(X.num_rows()), n,
                                   static_cast<std::size_t>(Y.num_rows()), static_cast<std::size_t>(Y.num_cols()));
    using T  = std::common_type_t<float, typename MX::value_type>;
    using YS = typename MY::size_type;
    constexpr std::size_t b = detail::block_gemm_index_base<MY>::value;   // Y's first index
    // Any other X, an expression such as Y + Y above all, is evaluated once:
    // each tile would evaluate it again, after earlier tiles wrote Y, and
    // storage_overlaps cannot see the storage an expression reads.
    if constexpr (!detail::block_gemm_dense<MX>::value) {
        if (m == 0 || n == 0) return;
        constexpr std::size_t bx = ::mtl::detail::index_base_of<MX>();   // X's first index
        mat::dense2D<T> x(k, n);
        for (std::size_t i = 0; i < k; ++i)
            for (std::size_t j = 0; j < n; ++j)
                x(i, j) = static_cast<T>(X(static_cast<typename MX::size_type>(i + bx),
                                           static_cast<typename MX::size_type>(j + bx)));
        mult(W, x, Y);
        return;
    } else {
    // Each tile writes its rows of Y while later tiles still read X.
    if (detail::storage_overlaps(Y, X) || detail::storage_overlaps(Y, W)) {
        mat::dense2D<T> t(m, n);
        mult(W, X, t);
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j) Y(static_cast<YS>(b + i), static_cast<YS>(b + j)) = t(i, j);
        return;
    }
    if (m == 0 || n == 0) return;
    constexpr std::size_t tile_rows = 64;
    std::vector<float> row(k);
    mat::dense2D<T> tile(std::min(tile_rows, m), k), part(std::min(tile_rows, m), n);
    for (std::size_t i0 = 0; i0 < m; i0 += tile_rows) {
        const std::size_t rb = std::min(tile_rows, m - i0);
        if (rb != static_cast<std::size_t>(tile.num_rows())) {   // the last, shorter tile
            tile.change_dim(rb, k);
            part.change_dim(rb, n);
        }
        for (std::size_t r = 0; r < rb; ++r) {
            W.decode_row(i0 + r, row.data());
            for (std::size_t c = 0; c < k; ++c) tile(r, c) = static_cast<T>(row[c]);
        }
        mult(tile, X, part);
        for (std::size_t r = 0; r < rb; ++r)
            for (std::size_t j = 0; j < n; ++j)
                Y(static_cast<YS>(b + i0 + r), static_cast<YS>(b + j)) = part(r, j);
    }
    }
}

/// Y = W X, W block-quantized in a memory space (see the header).
template <BlockScheme S, typename Space, typename MX, typename MY>
    requires ((host_accessible_v<Space> && Matrix<MX> && Matrix<MY>)
              MTL5_BLOCK_GEMM_DEVICE(mat::block_matrix<S, Space>, MX, MY))
void mult(const mat::block_matrix<S, Space>& W, const MX& X, MY& Y) {
    detail::check_block_gemm_sizes(W.num_rows(), W.num_cols(), static_cast<std::size_t>(X.num_rows()),
                                   static_cast<std::size_t>(X.num_cols()), static_cast<std::size_t>(Y.num_rows()),
                                   static_cast<std::size_t>(Y.num_cols()));
#ifdef MTL5_HAS_DEVICE_BACKEND
    if constexpr (interface::device::block_gemm_dispatches_v<mat::block_matrix<S, Space>, MX, MY>)
        interface::device::block_gemm(W, X, Y);
    else
#endif
        mult(W.view(), X, Y);
}

} // namespace mtl
