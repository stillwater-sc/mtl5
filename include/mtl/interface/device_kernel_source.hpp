#pragma once
// MTL5 -- the source of MTL5's own CUDA and HIP kernels (#1123)
//
// The CUDA and HIP backends stay header-only: their kernels are this text,
// compiled at first use, once per process and GPU architecture, by NVRTC
// (cuda_rtc.hpp) and hipRTC (hip_rtc.hpp). It is the common subset of CUDA
// and HIP C++, with no includes, so both compilers take it as it is.
//
// Fast math is not enabled: the row maximum tests for a NaN with x != x.

namespace mtl::interface::detail {

inline constexpr const char* device_kernel_source = R"KERNELS(
// r[i] = the maximum (op 0), the sum (1) or the sum of squares (2) of row i
// of the m x n matrix at a, whose (i, j) entry is a[i * rs + j * cs].
//
// One block of 128 threads reduces one row: each thread a strided share of
// it, then a tree in shared memory. A maximum keeps a NaN, wherever it is,
// as the host's row_max does, and starts from the row's first element, which
// a row has (the host checks n > 0 for the maximum), so a thread with no
// share of a short row leaves the result unchanged.
template <typename T>
__device__ T mtl5_combine(unsigned op, T x, T y) {
    if (op != 0u) return x + y;
    if (x != x) return x;
    if (y != y) return y;
    return x > y ? x : y;
}

#define MTL5_ROW_REDUCE(NAME, T)                                                                       \
    extern "C" __global__ void NAME(const T* a, T* r, unsigned long long m, unsigned long long n,      \
                                    unsigned long long rs, unsigned long long cs, unsigned op) {       \
        __shared__ T partial[128];                                                                     \
        const unsigned long long row = blockIdx.x;                                                     \
        const unsigned t = threadIdx.x;                                                                \
        T acc = T(0);                                                                                  \
        if (row < m) {                                                                                 \
            const T* base = a + row * rs;                                                              \
            if (op == 0u) {                                                                            \
                acc = base[0];                                                                         \
                for (unsigned long long j = t; j < n; j += 128) acc = mtl5_combine(0u, acc, base[j * cs]); \
            } else if (op == 1u) {                                                                     \
                for (unsigned long long j = t; j < n; j += 128) acc += base[j * cs];                   \
            } else {                                                                                   \
                for (unsigned long long j = t; j < n; j += 128) {                                      \
                    const T v = base[j * cs];                                                          \
                    acc += v * v;                                                                      \
                }                                                                                      \
            }                                                                                          \
        }                                                                                              \
        partial[t] = acc;                                                                              \
        __syncthreads();                                                                               \
        for (unsigned s = 64; s > 0; s >>= 1) {                                                        \
            if (t < s) partial[t] = mtl5_combine(op, partial[t], partial[t + s]);                      \
            __syncthreads();                                                                           \
        }                                                                                              \
        if (t == 0 && row < m) r[row] = partial[0];                                                    \
    }

MTL5_ROW_REDUCE(mtl5_srow_reduce, float)
MTL5_ROW_REDUCE(mtl5_drow_reduce, double)
)KERNELS";

/// The threads in one block of the row reductions.
inline constexpr unsigned row_reduce_threads = 128;

} // namespace mtl::interface::detail
