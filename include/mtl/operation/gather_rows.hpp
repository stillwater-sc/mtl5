#pragma once
// MTL5 -- gather_rows(W, tokens, Y): an embedding lookup over block-quantized
// rows (#1137).
//
// Y(i, :) = row tokens[i] of W, decoded, for i < tokens.size(): a token
// embedding read from a quantized table, as GGUF models store it. W is a
// mat::block_matrix_view<S> or a mat::block_matrix<S, Space>:
//   - in a GPU backend's memory, with Y a dense2D<float> there and a scheme
//     the backend's kernels decode (detail/device_block_schemes.hpp), on the
//     GPU: MTL5's kernel decodes each weight as the block gemm does. The
//     token ids are host memory and are copied to the device;
//   - in a host-accessible space, through block_matrix_view::decode_row.
// Anything else does not compile.
//
// Y must have tokens.size() rows and W's columns (std::invalid_argument), and
// every token must be a row of W (std::out_of_range), checked on the host
// before anything is written. Y may be one-based, and of either orientation.
// A Y over a view's encoded bytes (memory the caller owns) is filled through
// a temporary.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <mtl/concepts/block_scheme.hpp>
#include <mtl/concepts/matrix.hpp>
#include <mtl/detail/exceptions.hpp>
#include <mtl/detail/index.hpp>
#include <mtl/detail/same_object.hpp>
#include <mtl/interface/device_dispatch.hpp>
#include <mtl/mat/block_matrix.hpp>
#include <mtl/mat/block_matrix_view.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/memory/memory_space.hpp>

#ifdef MTL5_HAS_DEVICE_BACKEND
#define MTL5_BLOCK_GATHER_DEVICE(...) || interface::device::block_gather_dispatches_v<__VA_ARGS__>
#else
#define MTL5_BLOCK_GATHER_DEVICE(...)
#endif

namespace mtl {

namespace detail {

inline void check_gather_rows(std::size_t rows, std::size_t cols, std::span<const std::uint32_t> tokens,
                              std::size_t y_rows, std::size_t y_cols) {
    if (y_rows != tokens.size() || y_cols != cols)
        throw_or_abort(std::invalid_argument("gather_rows: " + std::to_string(tokens.size()) + " tokens of a " +
                                             std::to_string(rows) + " x " + std::to_string(cols) +
                                             " table into a " + std::to_string(y_rows) + " x " +
                                             std::to_string(y_cols) + " matrix"));
    for (std::size_t i = 0; i < tokens.size(); ++i)
        if (tokens[i] >= rows)
            throw_or_abort(std::out_of_range("gather_rows: token " + std::to_string(tokens[i]) + " (at " +
                                             std::to_string(i) + ") is not a row of a table of " +
                                             std::to_string(rows)));
}

/// The rows decoded into Y, from its own index base; the sizes are checked.
/// Tokens over Y's storage (a Y of std::uint32_t over them) are copied first,
/// or a row written would change a token not yet read.
template <BlockScheme S, typename MY>
void gather_rows_host(const mat::block_matrix_view<S>& W, std::span<const std::uint32_t> tokens, MY& Y) {
    if constexpr (contiguous_storage<MY>) {
        const auto [lo, hi] = storage_bytes(Y);
        const auto* tlo = reinterpret_cast<const unsigned char*>(tokens.data());
        const auto* thi = tlo + tokens.size_bytes();
        const std::less<const unsigned char*> lt;   // a total order, unlike < across objects
        if (lt(lo, thi) && lt(tlo, hi)) {
            const std::vector<std::uint32_t> copy(tokens.begin(), tokens.end());
            gather_rows_host(W, std::span<const std::uint32_t>(copy), Y);
            return;
        }
    }
    using V  = typename MY::value_type;
    using SY = typename MY::size_type;
    constexpr std::size_t b = index_base_of<MY>();
    const std::size_t     n = W.num_cols();
    std::vector<float>    row(n);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        W.decode_row(tokens[i], row.data());
        for (std::size_t j = 0; j < n; ++j) Y(static_cast<SY>(i + b), static_cast<SY>(j + b)) = static_cast<V>(row[j]);
    }
}

} // namespace detail

/// Y(i, :) = row tokens[i] of W, decoded (see the header).
template <BlockScheme S, typename MY>
    requires Matrix<MY>
void gather_rows(const mat::block_matrix_view<S>& W, std::span<const std::uint32_t> tokens, MY& Y) {
    detail::check_gather_rows(W.num_rows(), W.num_cols(), tokens, static_cast<std::size_t>(Y.num_rows()),
                              static_cast<std::size_t>(Y.num_cols()));
    if (tokens.empty() || W.num_cols() == 0) return;
    // A later row's decode would read bytes an earlier row wrote.
    if constexpr (detail::contiguous_storage<MY>) {
        const auto [lo, hi] = detail::storage_bytes(Y);
        const auto* wlo = reinterpret_cast<const unsigned char*>(W.bytes().data());
        const auto* whi = wlo + W.bytes().size();
        const std::less<const unsigned char*> lt;
        if (lt(lo, whi) && lt(wlo, hi)) {
            mat::dense2D<typename MY::value_type> t(tokens.size(), W.num_cols());
            detail::gather_rows_host(W, tokens, t);
            constexpr std::size_t b = detail::index_base_of<MY>();
            using SY = typename MY::size_type;
            for (std::size_t i = 0; i < tokens.size(); ++i)
                for (std::size_t j = 0; j < W.num_cols(); ++j) Y(static_cast<SY>(i + b), static_cast<SY>(j + b)) = t(i, j);
            return;
        }
    }
    detail::gather_rows_host(W, tokens, Y);
}

/// Y(i, :) = row tokens[i] of W, decoded, W block-quantized in a memory space
/// (see the header).
template <BlockScheme S, typename Space, typename MY>
    requires ((host_accessible_v<Space> && Matrix<MY>) MTL5_BLOCK_GATHER_DEVICE(mat::block_matrix<S, Space>, MY))
void gather_rows(const mat::block_matrix<S, Space>& W, std::span<const std::uint32_t> tokens, MY& Y) {
    detail::check_gather_rows(W.num_rows(), W.num_cols(), tokens, static_cast<std::size_t>(Y.num_rows()),
                              static_cast<std::size_t>(Y.num_cols()));
    if (tokens.empty() || W.num_cols() == 0) return;
    // The host path is an else branch, so a call that runs on the GPU never
    // instantiates it: a device W has no host view.
#ifdef MTL5_HAS_DEVICE_BACKEND
    if constexpr (interface::device::block_gather_dispatches_v<mat::block_matrix<S, Space>, MY>)
        interface::device::block_gather(W, tokens, Y);
    else
#endif
        // A block_matrix owns its bytes, so no Y is over them; tokens may be.
        detail::gather_rows_host(W.view(), tokens, Y);
}

} // namespace mtl

#undef MTL5_BLOCK_GATHER_DEVICE
