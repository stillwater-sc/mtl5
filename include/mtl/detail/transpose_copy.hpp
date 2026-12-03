// MTL5 -- Cache-blocked out-of-place transpose of a dense array (issue 1040)
#pragma once

#include <algorithm>
#include <cstddef>

namespace mtl::detail {

/// Tile edge of transpose_copy, chosen by measurement on an Apple M2 and an
/// x86-64 host (issue 1040): 32 beat 8, 16 and 64 for float and double.
inline constexpr std::size_t transpose_tile = 32;

/// out[c * rows + r] = in[r * cols + c] for every r < rows, c < cols: copies
/// the row-major rows x cols array `in` into `out` as the column-major one,
/// which is the same as writing in^T row-major. `in` and `out` must not
/// overlap.
///
/// The LAPACK paths of lu_factor and qr_factor use it to move a row-major
/// matrix into the column-major scratch LAPACK works on, and back. A plain
/// double loop walks one of the two arrays with a stride of a full row or
/// column, a cache miss per element for large matrices. This walks tile by
/// tile, and inside a tile writes each of `out`'s columns contiguously while
/// reading `in` with the stride. The other order inside the tile (contiguous
/// reads, strided writes) is up to five times slower when the stride is a
/// power of two: at n = 2048, f32 took 12.7 ms on the M2 against 2.5 ms here,
/// as the strided writes all land in the same cache sets. Every element is
/// copied, never computed, so the result is identical to the plain loop's.
template <typename T>
void transpose_copy(const T* in, std::size_t rows, std::size_t cols, T* out) {
    constexpr std::size_t b = transpose_tile;
    for (std::size_t c0 = 0; c0 < cols; c0 += b) {
        const std::size_t c1 = std::min(c0 + b, cols);
        for (std::size_t r0 = 0; r0 < rows; r0 += b) {
            const std::size_t r1 = std::min(r0 + b, rows);
            for (std::size_t c = c0; c < c1; ++c) {
                T* dst = out + c * rows;
                for (std::size_t r = r0; r < r1; ++r)
                    dst[r] = in[r * cols + c];
            }
        }
    }
}

} // namespace mtl::detail
