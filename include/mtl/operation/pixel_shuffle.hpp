#pragma once
// MTL5 -- pixel_shuffle(X, grid_w, s, Y): merge each s x s block of a grid of
// patch rows into one row (#1148).
//
// X holds a grid_w x grid_h grid of patches, one row each: patch (x, y) is
// row x + grid_w * y, of n columns, and grid_h = X's rows / grid_w. Y gets
// one row per s x s block of patches, of s^2 * n columns: row
// bx + (grid_w / s) * by holds patch (bx * s + dx, by * s + dy) at columns
// (dy * s + dx) * n .. + n - 1. This is llama.cpp's patch merge for vision
// encoders (build_patch_merge_permute), as branes-ai/synapse computes it.
//
// grid_w and grid_h must be multiples of s >= 1, and Y must be
// (grid_w / s) (grid_h / s) x s^2 n (std::invalid_argument), checked before
// anything is written. A Y that shares storage with X is filled through a
// temporary, as is any Y when X is an expression, whose operands the
// overlap check cannot see, and a Y that shows no storage (a writable
// adapter, which may be over X's elements). The elements are copied, so the result is X's
// values exactly.
//
// Where X and Y are dense2D of one value type in a GPU backend's memory (float
// on every backend, double on CUDA and HIP), the copy runs on the GPU.
// Otherwise it runs on the host, in any orientation and index base.

#include <cstddef>
#include <stdexcept>
#include <string>

#include <mtl/concepts/matrix.hpp>
#include <mtl/detail/exceptions.hpp>
#include <mtl/detail/index.hpp>
#include <mtl/detail/same_object.hpp>
#include <mtl/interface/device_dispatch.hpp>
#include <mtl/mat/dense2D.hpp>

#ifdef MTL5_HAS_DEVICE_BACKEND
#define MTL5_PIXEL_SHUFFLE_DEVICE(MX, MY) || interface::device::pixel_shuffle_dispatches_v<MX, MY>
#else
#define MTL5_PIXEL_SHUFFLE_DEVICE(MX, MY)
#endif

namespace mtl {

namespace detail {

inline void check_pixel_shuffle(std::size_t rows, std::size_t cols, std::size_t grid_w, std::size_t s,
                                std::size_t y_rows, std::size_t y_cols) {
    const auto fail = [](const std::string& what) {
        throw_or_abort(std::invalid_argument("mtl::pixel_shuffle: " + what));
    };
    if (s == 0) fail("the block size s must be at least 1");
    if (s > static_cast<std::size_t>(-1) / s) fail("s^2 exceeds std::size_t");   // before s * s wraps
    if (grid_w == 0 || rows % grid_w != 0)
        fail("a grid width of " + std::to_string(grid_w) + " does not divide the " + std::to_string(rows) + " rows");
    const std::size_t grid_h = rows / grid_w;
    if (grid_w % s != 0 || grid_h % s != 0)
        fail("a " + std::to_string(grid_w) + " x " + std::to_string(grid_h) + " grid is not made of " +
             std::to_string(s) + " x " + std::to_string(s) + " blocks");
    const std::size_t ss = s * s;
    if (cols != 0 && ss > static_cast<std::size_t>(-1) / cols) fail("s^2 n exceeds std::size_t");
    if (y_rows != rows / ss || y_cols != cols * ss)
        fail("the result is " + std::to_string(y_rows) + " x " + std::to_string(y_cols) + ", not " +
             std::to_string(rows / ss) + " x " + std::to_string(cols * ss));
}

/// Whether X may read Y's storage while Y is written: their storage overlaps,
/// or X shows none (an expression, or a view of one), which reads its
/// operands each time an element is asked for, or Y shows none (a writable
/// adapter, which may be over X's elements) (#1190).
template <typename MX, typename MY>
bool pixel_shuffle_may_alias(const MX& X, const MY& Y) {
    return !shows_storage(X) || !shows_storage(Y) || storage_overlaps(X, Y);
}

/// The host copy (see the header), each side from its own index base.
template <typename MX, typename MY>
void pixel_shuffle_host(const MX& X, std::size_t grid_w, std::size_t s, MY& Y) {
    using SX = typename MX::size_type;
    using SY = typename MY::size_type;
    using V  = typename MY::value_type;
    constexpr std::size_t bx0 = index_base_of<MX>(), by0 = index_base_of<MY>();
    const std::size_t n = static_cast<std::size_t>(X.num_cols()), bw = grid_w / s;
    const std::size_t out_rows = static_cast<std::size_t>(Y.num_rows());
    for (std::size_t r = 0; r < out_rows; ++r) {
        const std::size_t bx = r % bw, by = r / bw;
        for (std::size_t dy = 0; dy < s; ++dy)
            for (std::size_t dx = 0; dx < s; ++dx) {
                const std::size_t src = (bx * s + dx) + grid_w * (by * s + dy), c0 = (dy * s + dx) * n;
                for (std::size_t j = 0; j < n; ++j)
                    Y(static_cast<SY>(r + by0), static_cast<SY>(c0 + j + by0)) =
                        static_cast<V>(X(static_cast<SX>(src + bx0), static_cast<SX>(j + bx0)));
            }
    }
}

} // namespace detail

/// Y = the s x s patch merge of the grid_w-wide grid of patch rows X (see the
/// header).
template <typename MX, typename MY>
    requires ((Matrix<MX> && Matrix<MY>) MTL5_PIXEL_SHUFFLE_DEVICE(MX, MY))
void pixel_shuffle(const MX& X, std::size_t grid_w, std::size_t s, MY& Y) {
    detail::check_pixel_shuffle(static_cast<std::size_t>(X.num_rows()), static_cast<std::size_t>(X.num_cols()),
                                grid_w, s, static_cast<std::size_t>(Y.num_rows()),
                                static_cast<std::size_t>(Y.num_cols()));
    if (X.num_rows() == 0 || X.num_cols() == 0) return;
#ifdef MTL5_HAS_DEVICE_BACKEND
    if constexpr (interface::device::pixel_shuffle_dispatches_v<MX, MY>) {
        interface::device::pixel_shuffle(X, grid_w, s, Y);
        return;
    } else
#endif
    {
        if (detail::pixel_shuffle_may_alias(X, Y)) {   // a row written would change one not yet read
            mat::dense2D<typename MY::value_type> t(Y.num_rows(), Y.num_cols());
            detail::pixel_shuffle_host(X, grid_w, s, t);
            using SY = typename MY::size_type;
            constexpr std::size_t b = detail::index_base_of<MY>();
            for (std::size_t i = 0; i < static_cast<std::size_t>(t.num_rows()); ++i)
                for (std::size_t j = 0; j < static_cast<std::size_t>(t.num_cols()); ++j)
                    Y(static_cast<SY>(i + b), static_cast<SY>(j + b)) = t(i, j);
            return;
        }
        detail::pixel_shuffle_host(X, grid_w, s, Y);
    }
}

} // namespace mtl

#undef MTL5_PIXEL_SHUFFLE_DEVICE
