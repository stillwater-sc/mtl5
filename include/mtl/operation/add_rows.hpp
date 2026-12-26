#pragma once
// MTL5 -- add_rows(X, T, Y): Y(i, :) = X(i, :) + T(i, :) for every row i of X
// (#1148): the learned position embeddings of a vision encoder, where row i
// of a table is added to patch i.
//
// T has at least X's rows and exactly its columns, and Y is X's shape
// (std::invalid_argument), checked before anything is written. T is:
//   - any matrix, read as it is;
//   - a mat::block_matrix_view<S> or a mat::block_matrix<S, Space>: rows of
//     encoded blocks, each row decoded as block_matrix_view::decode_row
//     decodes it, as GGUF models store their position embeddings.
// Each entry is X(i, j) + T(i, j), in the type that sum has, then converted
// to Y's value type.
//
// Y may be X itself, or a dense T itself, or both: each entry is read before
// it is written, and the sum runs in place (Metal and Vulkan run a Y that is
// both X and T through a temporary: their kernels bind one buffer in place,
// and that operand twice would alias). Any other Y that shares storage with
// X or T (a block table's encoded bytes included),
// a Y that shows no storage (a writable adapter, which may be over an
// operand's elements), or an X or T that shows none (an expression, which
// reads its operands each time an entry is asked for), is computed into a
// temporary first.
//
// On the GPU: X, T and Y dense2D of one value type in a backend's memory
// (float on every backend, double on CUDA and HIP), or a block_matrix T in a
// scheme the backend's kernels decode with X and Y dense2D<float>, each
// weight decoded as gather_rows decodes it. Anything else runs on the host,
// in any orientation and index base.

#include <cstddef>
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
#define MTL5_ADD_ROWS_DEVICE(MX, MT, MY) || interface::device::add_rows_dispatches_v<MX, MT, MY>
#define MTL5_BLOCK_ADD_ROWS_DEVICE(...) || interface::device::block_add_rows_dispatches_v<__VA_ARGS__>
#else
#define MTL5_ADD_ROWS_DEVICE(MX, MT, MY)
#define MTL5_BLOCK_ADD_ROWS_DEVICE(...)
#endif

namespace mtl {

namespace detail {

template <typename T>
struct is_block_table : std::false_type {};
template <typename S>
struct is_block_table<mat::block_matrix_view<S>> : std::true_type {};
template <typename S, typename Space>
struct is_block_table<mat::block_matrix<S, Space>> : std::true_type {};

inline void check_add_rows(std::size_t rows, std::size_t cols, std::size_t t_rows, std::size_t t_cols,
                           std::size_t y_rows, std::size_t y_cols) {
    const auto shape = [](std::size_t r, std::size_t c) { return std::to_string(r) + " x " + std::to_string(c); };
    if (t_rows < rows || t_cols != cols)
        throw_or_abort(std::invalid_argument("mtl::add_rows: a " + shape(t_rows, t_cols) + " table for a " +
                                             shape(rows, cols) + " X"));
    if (y_rows != rows || y_cols != cols)
        throw_or_abort(std::invalid_argument("mtl::add_rows: the result is " + shape(y_rows, y_cols) + ", not " +
                                             shape(rows, cols)));
}

/// Whether c shows any storage (an expression, or a view of one, shows none).
template <typename C>
bool shows_storage(const C& c) {
    bool visible = false;
    for_each_storage_range(c, [&](const unsigned char*, const unsigned char*) { visible = true; });
    return visible;
}

/// Whether A may change under Y's writes, other than entry for entry: A
/// is not Y itself, and its storage overlaps Y's, or either shows none (A an
/// expression, Y a writable adapter that may be over A's elements).
template <typename A, typename MY>
bool add_rows_may_alias(const A& a, const MY& Y) {
    if (same_object(a, Y)) return false;
    return !shows_storage(a) || !shows_storage(Y) || storage_overlaps(a, Y);
}

/// Y(i, j) = X(i, j) + row(i, j), each side from its own index base; row(i,
/// j) reads the table from base 0.
template <typename MX, typename MY, typename Row>
void add_rows_host(const MX& X, MY& Y, Row&& row) {
    using SX = typename MX::size_type;
    using SY = typename MY::size_type;
    using V  = typename MY::value_type;
    constexpr std::size_t bx = index_base_of<MX>(), by = index_base_of<MY>();
    const std::size_t m = static_cast<std::size_t>(X.num_rows()), n = static_cast<std::size_t>(X.num_cols());
    for (std::size_t i = 0; i < m; ++i) {
        const auto r = row(i);
        for (std::size_t j = 0; j < n; ++j)
            Y(static_cast<SY>(i + by), static_cast<SY>(j + by)) =
                static_cast<V>(X(static_cast<SX>(i + bx), static_cast<SX>(j + bx)) + r(j));
    }
}

/// Y = X + T's rows through a temporary when an operand may change under
/// Y's writes, else in Y.
template <typename MX, typename MY, typename Row>
void add_rows_into(const MX& X, MY& Y, bool through_temporary, Row&& row) {
    if (!through_temporary) {
        add_rows_host(X, Y, row);
        return;
    }
    mat::dense2D<typename MY::value_type> t(Y.num_rows(), Y.num_cols());
    add_rows_host(X, t, row);
    using SY = typename MY::size_type;
    constexpr std::size_t b = index_base_of<MY>();
    for (std::size_t i = 0; i < static_cast<std::size_t>(t.num_rows()); ++i)
        for (std::size_t j = 0; j < static_cast<std::size_t>(t.num_cols()); ++j)
            Y(static_cast<SY>(i + b), static_cast<SY>(j + b)) = t(i, j);
}

/// The host path for a block-quantized table: each row decoded once.
template <typename MX, BlockScheme S, typename MY>
void add_rows_block_host(const MX& X, const mat::block_matrix_view<S>& T, MY& Y, bool table_overlaps) {
    std::vector<float> decoded(T.num_cols());
    add_rows_into(X, Y, table_overlaps || add_rows_may_alias(X, Y), [&](std::size_t i) {
        T.decode_row(i, decoded.data());
        return [&](std::size_t j) { return decoded[j]; };
    });
}

} // namespace detail

/// Y(i, :) = X(i, :) + T(i, :) for every row i of X, T a matrix (see the
/// header).
template <typename MX, typename MT, typename MY>
    requires (!detail::is_block_table<MT>::value &&
              ((Matrix<MX> && Matrix<MT> && Matrix<MY>) MTL5_ADD_ROWS_DEVICE(MX, MT, MY)))
void add_rows(const MX& X, const MT& T, MY& Y) {
    detail::check_add_rows(static_cast<std::size_t>(X.num_rows()), static_cast<std::size_t>(X.num_cols()),
                           static_cast<std::size_t>(T.num_rows()), static_cast<std::size_t>(T.num_cols()),
                           static_cast<std::size_t>(Y.num_rows()), static_cast<std::size_t>(Y.num_cols()));
    if (X.num_rows() == 0 || X.num_cols() == 0) return;
#ifdef MTL5_HAS_DEVICE_BACKEND
    if constexpr (interface::device::add_rows_dispatches_v<MX, MT, MY>) {
        interface::device::add_rows(X, T, Y);
        return;
    } else
#endif
    {
        using ST = typename MT::size_type;
        constexpr std::size_t bt = detail::index_base_of<MT>();
        const bool temp = detail::add_rows_may_alias(X, Y) || detail::add_rows_may_alias(T, Y);
        detail::add_rows_into(X, Y, temp, [&](std::size_t i) {
            return [&T, i](std::size_t j) { return T(static_cast<ST>(i + bt), static_cast<ST>(j + bt)); };
        });
    }
}

/// Y(i, :) = X(i, :) + row i of the block-quantized table T, decoded (see the
/// header).
template <typename MX, BlockScheme S, typename MY>
    requires (Matrix<MX> && Matrix<MY>)
void add_rows(const MX& X, const mat::block_matrix_view<S>& T, MY& Y) {
    detail::check_add_rows(static_cast<std::size_t>(X.num_rows()), static_cast<std::size_t>(X.num_cols()),
                           T.num_rows(), T.num_cols(), static_cast<std::size_t>(Y.num_rows()),
                           static_cast<std::size_t>(Y.num_cols()));
    if (X.num_rows() == 0 || X.num_cols() == 0) return;
    // A later row's decode would read bytes an earlier row wrote; a Y that
    // shows no storage may be over them.
    detail::add_rows_block_host(X, T, Y, !detail::shows_storage(Y) || detail::storage_overlaps(T, Y));
}

/// Y(i, :) = X(i, :) + row i of T, decoded, T block-quantized in a memory
/// space (see the header).
template <typename MX, BlockScheme S, typename Space, typename MY>
    requires ((host_accessible_v<Space> && Matrix<MX> && Matrix<MY>)
              MTL5_BLOCK_ADD_ROWS_DEVICE(MX, mat::block_matrix<S, Space>, MY))
void add_rows(const MX& X, const mat::block_matrix<S, Space>& T, MY& Y) {
    detail::check_add_rows(static_cast<std::size_t>(X.num_rows()), static_cast<std::size_t>(X.num_cols()),
                           T.num_rows(), T.num_cols(), static_cast<std::size_t>(Y.num_rows()),
                           static_cast<std::size_t>(Y.num_cols()));
    if (X.num_rows() == 0 || X.num_cols() == 0) return;
    // The host path is an else branch, so a call that runs on the GPU never
    // instantiates it: a device T has no host view.
#ifdef MTL5_HAS_DEVICE_BACKEND
    if constexpr (interface::device::block_add_rows_dispatches_v<MX, mat::block_matrix<S, Space>, MY>)
        interface::device::block_add_rows(X, T, Y);
    else
#endif
        // Y may be over the table's bytes (a dense2D borrowing them), or show
        // no storage: a later row's decode would read bytes an earlier row wrote.
        detail::add_rows_block_host(X, T.view(), Y, !detail::shows_storage(Y) || detail::storage_overlaps(T.bytes(), Y));
}

} // namespace mtl

#undef MTL5_ADD_ROWS_DEVICE
#undef MTL5_BLOCK_ADD_ROWS_DEVICE
