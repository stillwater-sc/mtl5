#pragma once
// MTL5 -- a long row of the CUDA and HIP row reductions, softmax and norms,
// split across blocks (#1174)
//
// The *_split kernels of device_kernel_source.hpp give each block of a row
// its own block of threads, then combine the blocks' results per row, one
// launch a stage. This is their host side, shared by cuda.hpp and hip.hpp:
// each backend allocates the scratch and passes a launch function,
// launch(name, grid, args), that runs kernel name on a grid of grid blocks of
// row_reduce_threads threads.

#include <atomic>
#include <cstddef>

namespace mtl::interface::detail {

/// A row longer than block elements is split, a block of threads each, when
/// the matrix has fewer than row_split_max_rows rows; runs counts the
/// operations that ran split. One state per backend (Tag is its runtime), for
/// tests through set_row_block and row_split_runs.
///
/// Measured on the Jetson Orin Nano (8 SMs), against the unsplit kernel: a
/// layer norm of one row of 2^16 went from 0.69 to 0.36 ms, of 2^20 from
/// 13.4 to 1.0, of 2^25 from 386 to 13.6; 8 rows of 2^16 from 1.42 to 0.57.
/// The one loss seen was 32 rows of 2^16 in the RMS norm, 1.27 to 1.42 ms.
/// A block of 8 * 1024 was faster for one row of 2^16 (0.28 ms), but it
/// splits rows of 2^14, which ran slower split. From 64 rows on, the rows
/// alone fill the GPU, and splitting was slower: 256 rows of 2^18 took 13.0
/// ms for the RMS norm unsplit and 19.6 split. HIP takes the same values,
/// unmeasured.
template <typename Tag>
struct row_split_state {
    static inline std::atomic<std::size_t> block{16 * 1024};
    static inline std::atomic<std::size_t> runs{0};
};

/// The matrices with this many rows or more keep the unsplit kernels.
inline constexpr unsigned long long row_split_max_rows = 64;

/// The block to split the rows of an m x n matrix by, or 0 to keep the
/// unsplit kernels.
template <typename Tag>
std::size_t row_split_block(unsigned long long m, unsigned long long n) {
    const std::size_t block = row_split_state<Tag>::block.load();
    return n > block && m < row_split_max_rows ? block : 0;
}

/// Sets the block, a multiple of 64 in [64, 65536], and returns the one
/// before; returns 0, and changes nothing, for another value.
template <typename Tag>
std::size_t row_split_set_block(std::size_t block) {
    if (block < 64 || block > 64 * 1024 || block % 64 != 0) return 0;
    return row_split_state<Tag>::block.exchange(block);
}

/// The grid of a launch over total work items, which the kernels take
/// grid-stride: at most 65536 blocks, within CUDA's grid and HIP's 2^32 work
/// items.
inline unsigned row_split_grid(unsigned long long total) {
    constexpr unsigned long long cap = 65536;
    return static_cast<unsigned>(total < cap ? total : cap);
}

/// The blocks of a row of n elements.
inline unsigned long long row_split_blocks(unsigned long long n, unsigned long long block) {
    return (n + block - 1) / block;
}

/// The scratch elements of each kernel, for m rows of blocks blocks.
inline unsigned long long row_reduce_split_scratch(unsigned long long m, unsigned long long blocks) {
    return m * blocks;
}
inline unsigned long long row_softmax_split_scratch(unsigned long long m, unsigned long long blocks) {
    return 2 * m + m * blocks;
}
inline unsigned long long row_norm_split_scratch(unsigned long long m, unsigned long long blocks) {
    return 8 * m + 3 * m * blocks;
}

/// r = the reduction op of each row of the m x n matrix at a (entries at
/// a[i * rs + j * cs]), through scratch s of row_reduce_split_scratch
/// elements: stage 0 over the blocks, stage 1 over the rows.
template <typename T, typename Launch>
void row_reduce_split(Launch&& launch, const char* name, const T* a, T* r, T* s, unsigned long long m,
                      unsigned long long n, unsigned long long rs, unsigned long long cs, unsigned op,
                      unsigned long long block) {
    unsigned long long blocks = row_split_blocks(n, block);
    for (unsigned stage = 0; stage < 2; ++stage) {
        void* args[] = {&a, &r, &s, &m, &n, &rs, &cs, &op, &block, &blocks, &stage};
        launch(name, row_split_grid(stage == 1 ? m : m * blocks), args);
    }
}

/// y = the softmax of each row of x, as the unsplit kernel takes them,
/// through scratch s of row_softmax_split_scratch elements: stages 0, 2 and 4
/// over the blocks, 1 and 3 over the rows.
template <typename T, typename Launch>
void row_softmax_split(Launch&& launch, const char* name, const T* x, T* y, T* s, unsigned long long m,
                       unsigned long long n, unsigned long long xrs, unsigned long long xcs,
                       unsigned long long yrs, unsigned long long ycs, unsigned masked, unsigned long long offset,
                       unsigned long long block) {
    unsigned long long blocks = row_split_blocks(n, block);
    for (unsigned stage = 0; stage < 5; ++stage) {
        void* args[] = {&x, &y, &s, &m, &n, &xrs, &xcs, &yrs, &ycs, &masked, &offset, &block, &blocks, &stage};
        launch(name, row_split_grid(stage == 1 || stage == 3 ? m : m * blocks), args);
    }
}

/// y = the layer norm (op 0) or RMS norm (op 1) of each row of x, as the
/// unsplit kernel takes them, through scratch s of row_norm_split_scratch
/// elements: stages 0 to 3 in two rounds (round 1 rescans the rows round 0
/// marked), then stage 4.
template <typename T, typename Launch>
void row_norm_split(Launch&& launch, const char* name, const T* x, const T* g, const T* b, T* y, T* s,
                    unsigned long long m, unsigned long long n, unsigned long long xrs, unsigned long long xcs,
                    unsigned long long yrs, unsigned long long ycs, unsigned op, T eps, unsigned long long block) {
    unsigned long long blocks = row_split_blocks(n, block);
    const auto pass = [&](unsigned stage, unsigned round) {
        void* args[] = {&x, &g, &b, &y, &s, &m, &n, &xrs, &xcs, &yrs, &ycs, &op, &eps, &block, &blocks, &stage, &round};
        launch(name, row_split_grid(stage == 1 || stage == 3 ? m : m * blocks), args);
    };
    for (unsigned round = 0; round < 2; ++round)
        for (unsigned stage = 0; stage < 4; ++stage) pass(stage, round);
    pass(4, 0);
}

} // namespace mtl::interface::detail
