#pragma once
// MTL5 -- the source of MTL5's own CUDA and HIP kernels (#1123, #1120, #1121, #1122)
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

// The reduction (op as in mtl5_combine) of one value from each of a block's
// 128 threads, returned to every thread. partial is the block's 128 elements
// of shared memory, free again on return.
template <typename T>
__device__ T mtl5_block_reduce(T* partial, unsigned op, T v) {
    const unsigned t = threadIdx.x;
    partial[t] = v;
    __syncthreads();
    for (unsigned s = 64; s > 0; s >>= 1) {
        if (t < s) partial[t] = mtl5_combine(op, partial[t], partial[t + s]);
        __syncthreads();
    }
    const T r = partial[0];
    __syncthreads();
    return r;
}

// y = the softmax of each row of the m x n matrix x (#1120), whose (i, j)
// entry is x[i * xrs + j * xcs], into y's entry at y[i * yrs + j * ycs].
// Under a causal mask (masked != 0) row i spreads over its columns
// j <= i + offset, and the rest of the row is 0; every row keeps column 0.
//
// One block of 128 threads takes one row in three passes: its maximum, which
// keeps a NaN; the sum of exp(x - max); and y = exp(x - max) / sum. y may be
// x: each element is read and then written by the same thread, after the
// passes that read the row. Each thread sums its exponentials in blocks of
// 1024, which it then adds: one running float sum would stop growing at
// 2^24, and lose terms far smaller than it, on a long row.
#define MTL5_ROW_SOFTMAX(NAME, T, EXP)                                                                 \
    extern "C" __global__ void NAME(const T* x, T* y, unsigned long long m, unsigned long long n,      \
                                    unsigned long long xrs, unsigned long long xcs,                    \
                                    unsigned long long yrs, unsigned long long ycs, unsigned masked,   \
                                    unsigned long long offset) {                                       \
        __shared__ T partial[128];                                                                     \
        const unsigned long long row = blockIdx.x;                                                     \
        const unsigned t = threadIdx.x;                                                                \
        if (row >= m) return;                                                                          \
        const unsigned long long k =                                                                   \
            (masked == 0u || offset >= n || row >= n - 1 - offset) ? n : row + offset + 1;             \
        const T* xr = x + row * xrs;                                                                   \
        T*       yr = y + row * yrs;                                                                   \
        T mx = xr[0];                                                                                  \
        for (unsigned long long j = t; j < k; j += 128) mx = mtl5_combine(0u, mx, xr[j * xcs]);       \
        mx = mtl5_block_reduce(partial, 0u, mx);                                                       \
        T s = T(0);                                                                                    \
        for (unsigned long long j0 = t; j0 < k; j0 += 128ull * 1024ull) {                              \
            const unsigned long long j1 = k - j0 > 128ull * 1024ull ? j0 + 128ull * 1024ull : k;       \
            T part = T(0);                                                                             \
            for (unsigned long long j = j0; j < j1; j += 128) part += EXP(xr[j * xcs] - mx);           \
            s += part;                                                                                 \
        }                                                                                              \
        s = mtl5_block_reduce(partial, 1u, s);                                                         \
        for (unsigned long long j = t; j < n; j += 128)                                                \
            yr[j * ycs] = j < k ? EXP(xr[j * xcs] - mx) / s : T(0);                                    \
    }

MTL5_ROW_SOFTMAX(mtl5_srow_softmax, float, expf)
MTL5_ROW_SOFTMAX(mtl5_drow_softmax, double, exp)

// A row's moments, of the row scaled by sc, to every thread of the block
// (#1121): under the layer norm (op 0) shift, its first element, and mean,
// the mean of x - shift; under the RMS norm both 0. q is the sum of the
// squared deviations (x - shift) - mean, so a constant row's are exactly 0;
// the layer norm's mean and q are then corrected by the deviations' sum.
// Each thread sums its share in blocks of 1024 terms, which it then adds (see
// MTL5_ROW_SOFTMAX).
template <typename T>
__device__ void mtl5_norm_moments(const T* xr, unsigned long long n, unsigned long long xcs, unsigned op, T sc,
                                  T* partial, T& shift, T& mean, T& corr, T& q) {
    const unsigned long long t = threadIdx.x;
    const unsigned long long span = 128ull * 1024ull;
    shift = op == 0u ? xr[0] * sc : T(0);
    mean  = T(0);
    corr  = T(0);
    if (op == 0u) {
        T s = T(0);
        for (unsigned long long j0 = t; j0 < n; j0 += span) {
            const unsigned long long j1 = n - j0 > span ? j0 + span : n;
            T part = T(0);
            for (unsigned long long j = j0; j < j1; j += 128) part += xr[j * xcs] * sc - shift;
            s += part;
        }
        mean = mtl5_block_reduce(partial, 1u, s) / T(n);
    }
    T s = T(0), s1 = T(0);
    for (unsigned long long j0 = t; j0 < n; j0 += span) {
        const unsigned long long j1 = n - j0 > span ? j0 + span : n;
        T part = T(0), part1 = T(0);
        for (unsigned long long j = j0; j < j1; j += 128) {
            const T d = (xr[j * xcs] * sc - shift) - mean;
            part += d * d;
            part1 += d;
        }
        s += part;
        s1 += part1;
    }
    q = mtl5_block_reduce(partial, 1u, s);
    if (op == 0u) {   // the corrected two-pass algorithm (see mtl::row_layer_norm)
        s1 = mtl5_block_reduce(partial, 1u, s1);
        corr = s1 / T(n);   // apart from mean, whose rounding would lose it
        q -= s1 * (s1 / T(n));
        if (q < T(0)) q = T(0);
    }
}

// y = the layer norm (op 0) or the RMS norm (op 1) of each row of the m x n
// matrix x (#1121), addressed as in MTL5_ROW_SOFTMAX:
//   layer: y = (x - mean) / sqrt(var + eps) * g + b, var the population one;
//   RMS:   y = x / sqrt(mean(x^2) + eps) * g (b is not read).
// One block of 128 threads takes one row: the mean (layer norm only), the
// mean of the squared deviations, then y. y may be x: each element is read
// and then written by the same thread, after the passes that read the row.
//
// As mtl::row_layer_norm does on the host: a row whose mean, sum of squares
// or q/n + eps overflows, or whose squares underflow (q below TINY), is
// summed again scaled by sc, a power of two near its largest magnitude, with
// the exponent held in [-EMAX, EMAX] so that sc stays a normal number, and
// not where eps scaled would overflow. The decision is the block's: every
// thread has the reduced sums. A row not rescanned keeps sc = 1, an exact
// product. A zero denominator gives b.
#define MTL5_ROW_NORM(NAME, T, SQRT, FABS, FREXP, LDEXP, BIG, TINY, EMAX)                              \
    extern "C" __global__ void NAME(const T* x, const T* g, const T* b, T* y, unsigned long long m,    \
                                    unsigned long long n, unsigned long long xrs,                      \
                                    unsigned long long xcs, unsigned long long yrs,                    \
                                    unsigned long long ycs, unsigned op, T eps) {                      \
        __shared__ T partial[128];                                                                     \
        const unsigned long long row = blockIdx.x;                                                     \
        const unsigned t = threadIdx.x;                                                                \
        if (row >= m) return;                                                                          \
        const T* xr = x + row * xrs;                                                                   \
        T*       yr = y + row * yrs;                                                                   \
        T sc = T(1), eps_s = eps, shift, mean, corr, q;                                                      \
        mtl5_norm_moments(xr, n, xcs, op, sc, partial, shift, mean, corr, q);                          \
        if (!(FABS(mean) <= BIG) || !(q <= BIG) || !(q / T(n) + eps <= BIG) || q < TINY) {             \
            T a = T(0);                                                                                \
            for (unsigned long long j = t; j < n; j += 128) a = mtl5_combine(0u, a, FABS(xr[j * xcs])); \
            a = mtl5_block_reduce(partial, 0u, a);                                                     \
            if (a <= BIG && a > T(0)) {   /* a NaN, an infinity or a row of zeros: unscaled */         \
                int e = 0;                                                                             \
                FREXP(a, &e);                                                                          \
                e = e > EMAX ? EMAX : (e < -EMAX ? -EMAX : e);                                         \
                const T s1 = LDEXP(T(1), -e);                                                          \
                const T es = eps * s1 * s1;                                                            \
                if (es <= BIG) {                                                                       \
                    sc    = s1;                                                                        \
                    eps_s = es;                                                                        \
                    mtl5_norm_moments(xr, n, xcs, op, sc, partial, shift, mean, corr, q);              \
                }                                                                                      \
            }                                                                                          \
        }                                                                                              \
        const T r = SQRT(q / T(n) + eps_s);                                                            \
        const T inv = r == T(0) ? T(0) : T(1) / r;                                                     \
        for (unsigned long long j = t; j < n; j += 128) {                                              \
            const T v = (((xr[j * xcs] * sc - shift) - mean) - corr) * inv * g[j];                     \
            yr[j * ycs] = op == 0u ? v + b[j] : v;                                                     \
        }                                                                                              \
    }

// C = act(C + b) + R, element by element (#1122): C is m x n, its (i, j)
// entry at c[i * crs + j * ccs]; b has n elements; R is m x n, its entry at
// r[i * rrs + j * rcs]. has_b and has_r say whether b and R are read. act is
// mtl::activation's code: 0 none, 1 GELU (erf form), 2 GELU (tanh form),
// 3 SiLU. Each is x s(x), s computed without cancellation (see
// operation/epilogue.hpp), and 0 where s is 0. A grid-stride loop over C's
// elements in its storage order (c_col_major), so that writes coalesce.
#define MTL5_EPILOGUE(NAME, T, EXP, ERFC)                                                              \
    extern "C" __global__ void NAME(T* c, const T* b, const T* r, unsigned long long m,                \
                                    unsigned long long n, unsigned long long crs,                      \
                                    unsigned long long ccs, unsigned long long rrs,                    \
                                    unsigned long long rcs, unsigned c_col_major, unsigned act,        \
                                    unsigned has_b, unsigned has_r) {                                  \
        const unsigned long long total = m * n;                                                        \
        const unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;                    \
        for (unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;         \
             k < total; k += step) {                                                                   \
            const unsigned long long i = c_col_major ? k % m : k / n;                                  \
            const unsigned long long j = c_col_major ? k / m : k % n;                                  \
            T v = c[i * crs + j * ccs];                                                                \
            if (has_b) v += b[j];                                                                      \
            if (act != 0u) {                                                                           \
                T z = v;                                                                               \
                if (act == 2u) z = T(1.5957691216057307117) * (v + T(0.044715) * v * v * v);          \
                T s;                                                                                   \
                if (act == 1u) {                                                                       \
                    s = ERFC(-v * T(0.70710678118654752440)) * T(0.5);                                 \
                } else if (z < T(0)) {                                                                 \
                    const T e = EXP(z);                                                                \
                    s = e / (T(1) + e);                                                                \
                } else {                                                                               \
                    s = T(1) / (T(1) + EXP(-z));                                                       \
                }                                                                                      \
                v = s == T(0) ? T(0) : v * s;                                                          \
            }                                                                                          \
            if (has_r) v += r[i * rrs + j * rcs];                                                      \
            c[i * crs + j * ccs] = v;                                                                  \
        }                                                                                              \
    }

MTL5_EPILOGUE(mtl5_sepilogue, float, expf, erfcf)
MTL5_EPILOGUE(mtl5_depilogue, double, exp, erfc)

MTL5_ROW_NORM(mtl5_srow_norm, float, sqrtf, fabsf, frexpf, ldexpf, 3.402823466e+38f, 9.86076132e-32f, 126)
MTL5_ROW_NORM(mtl5_drow_norm, double, sqrt, fabs, frexp, ldexp, 1.7976931348623157e+308, 1.0020841800044864e-292,
              1022)
)KERNELS";

/// The threads in one block of the row reductions, the softmax and the norms.
inline constexpr unsigned row_reduce_threads = 128;

} // namespace mtl::interface::detail
