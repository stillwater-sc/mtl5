#pragma once
// MTL5 -- the source of MTL5's own CUDA and HIP kernels (#1123, #1120, #1121, #1122, #1124)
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
// r[i * rrs + j * rcs]. has_b says whether b is read; has_r is 0 for no R,
// 1 to add it and 2 to multiply by it, element by element (mtl::residual_op,
// #1137). With has_t, row i is then scaled by its attention temperature,
// 1 + t_scale ln(floor((t_pos0 + i) / t_len) + 1) (mtl::row_temperature,
// #1137). act is
// mtl::activation's code: 0 none, 1 GELU (erf form), 2 GELU (tanh form),
// 3 SiLU. Each is x s(x), s computed without cancellation (see
// operation/epilogue.hpp), and 0 where s is 0. A grid-stride loop over C's
// elements in its storage order (c_col_major), so that writes coalesce.
#define MTL5_EPILOGUE(NAME, T, EXP, ERFC, LOG)                                                         \
    extern "C" __global__ void NAME(T* c, const T* b, const T* r, unsigned long long m,                \
                                    unsigned long long n, unsigned long long crs,                      \
                                    unsigned long long ccs, unsigned long long rrs,                    \
                                    unsigned long long rcs, unsigned c_col_major, unsigned act,        \
                                    unsigned has_b, unsigned has_r, unsigned has_t,                    \
                                    unsigned long long t_pos0, unsigned long long t_len, T t_scale) {  \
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
            if (has_r == 1u) v += r[i * rrs + j * rcs];                                                \
            else if (has_r == 2u) v *= r[i * rrs + j * rcs];                                           \
            if (has_t) v *= T(1) + t_scale * LOG(T((t_pos0 + i) / t_len) + T(1));                     \
            c[i * crs + j * ccs] = v;                                                                  \
        }                                                                                              \
    }

MTL5_EPILOGUE(mtl5_sepilogue, float, expf, erfcf, logf)
MTL5_EPILOGUE(mtl5_depilogue, double, exp, erfc, log)

// Rotary position embedding over the rows of x (mtl::rope, #1137): row r, at
// position pos0 + r, holds n / head_dim heads; pair i of each head, (x[2i],
// x[2i + 1]) or with neox (x[i], x[i + head_dim / 2]), turns by theta_i =
// (pos0 + r) theta_scale^i / f[i] (f[i] = 1 without has_f). The power is
// built by repeated multiplication, as the host and ggml build it, so the
// angle is the host's; YaRN (ext_factor != 0) as operation/rope.hpp gives it.
// One thread a pair, in a grid-stride loop over the m * n / 2 pairs.
#define MTL5_ROPE(NAME, T, COS, SIN, LOG)                                                              \
    extern "C" __global__ void NAME(T* x, const T* f, unsigned long long m, unsigned long long n,      \
                                    unsigned long long xrs, unsigned long long xcs,                    \
                                    unsigned long long head_dim, unsigned long long pos0,              \
                                    T theta_scale, unsigned has_f, unsigned neox, T freq_scale,        \
                                    T ext_factor, T attn_factor, T corr_low, T corr_high) {            \
        const unsigned long long half = head_dim / 2, row_pairs = n / 2, total = m * row_pairs;        \
        const unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;                    \
        for (unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;         \
             k < total; k += step) {                                                                   \
            const unsigned long long r = k / row_pairs, q = k % row_pairs;                             \
            const unsigned long long h = q / half, i = q % half;                                       \
            T theta = T(pos0 + r);                                                                     \
            for (unsigned long long j = 0; j < i; ++j) theta *= theta_scale;                           \
            const T te = theta / (has_f ? f[i] : T(1));                                                \
            const T ti = freq_scale * te;                                                              \
            T t = ti, ms = attn_factor;                                                                \
            if (ext_factor != T(0)) {                                                                  \
                T span = corr_high - corr_low;                                                         \
                if (span < T(0.001)) span = T(0.001);                                                  \
                T y = (T(i) - corr_low) / span;                                                        \
                y = y < T(0) ? T(0) : (y > T(1) ? T(1) : y);                                           \
                const T ramp = (T(1) - y) * ext_factor;                                                \
                t = ti * (T(1) - ramp) + te * ramp;                                                    \
                ms *= T(1) + T(0.1) * LOG(T(1) / freq_scale);                                          \
            }                                                                                          \
            const T c = COS(t) * ms, s = SIN(t) * ms;                                                  \
            const unsigned long long a = h * head_dim + (neox ? i : 2 * i), o = a + (neox ? half : 1); \
            const T x0 = x[r * xrs + a * xcs], x1 = x[r * xrs + o * xcs];                              \
            x[r * xrs + a * xcs] = x0 * c - x1 * s;                                                    \
            x[r * xrs + o * xcs] = x0 * s + x1 * c;                                                    \
        }                                                                                              \
    }

MTL5_ROPE(mtl5_srope, float, cosf, sinf, logf)
MTL5_ROPE(mtl5_drope, double, cos, sin, log)

// y = the s x s patch merge of the grid of patch rows x (mtl::pixel_shuffle,
// #1148): x is (grid_w grid_h) x n, y (grid_w grid_h / s^2) x s^2 n, entries
// at x[i * xrs + j * xcs] and y[i * yrs + j * ycs]. Row r of y, block (bx,
// by) = (r % bw, r / bw) with bw = grid_w / s, holds patch (bx s + dx, by s +
// dy) at columns (dy s + dx) n. One thread an element of y, in a grid-stride
// loop in y's storage order (y_col_major), so that writes coalesce.
#define MTL5_PIXEL_SHUFFLE(NAME, T)                                                                    \
    extern "C" __global__ void NAME(const T* x, T* y, unsigned long long m, unsigned long long n,      \
                                    unsigned long long xrs, unsigned long long xcs,                    \
                                    unsigned long long yrs, unsigned long long ycs,                    \
                                    unsigned long long grid_w, unsigned long long s,                   \
                                    unsigned y_col_major) {                                            \
        const unsigned long long ym = m / (s * s), yn = n * s * s, bw = grid_w / s;                    \
        const unsigned long long total = ym * yn;                                                      \
        const unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;                    \
        for (unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;         \
             k < total; k += step) {                                                                   \
            const unsigned long long r = y_col_major ? k % ym : k / yn;                                \
            const unsigned long long c = y_col_major ? k / ym : k % yn;                                \
            const unsigned long long q = c / n, j = c % n, dy = q / s, dx = q % s;                     \
            const unsigned long long src = ((r % bw) * s + dx) + grid_w * ((r / bw) * s + dy);         \
            y[r * yrs + c * ycs] = x[src * xrs + j * xcs];                                             \
        }                                                                                              \
    }

MTL5_PIXEL_SHUFFLE(mtl5_spixel_shuffle, float)
MTL5_PIXEL_SHUFFLE(mtl5_dpixel_shuffle, double)

// y(i, j) = x(i, j) + t(i, j) for the m x n x and y (mtl::add_rows, #1148):
// t is the table, of at least m rows. Each is addressed by a row and a
// column stride. One thread an element of y, in a grid-stride loop in y's
// storage order (y_col_major). y may be x or t: each element is read
// before it is written, by its own thread.
#define MTL5_ADD_ROWS(NAME, T)                                                                         \
    extern "C" __global__ void NAME(const T* x, const T* t, T* y, unsigned long long m,               \
                                    unsigned long long n, unsigned long long xrs,                      \
                                    unsigned long long xcs, unsigned long long trs,                    \
                                    unsigned long long tcs, unsigned long long yrs,                    \
                                    unsigned long long ycs, unsigned y_col_major) {                    \
        const unsigned long long total = m * n;                                                        \
        const unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;                    \
        for (unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;         \
             k < total; k += step) {                                                                   \
            const unsigned long long i = y_col_major ? k % m : k / n;                                  \
            const unsigned long long j = y_col_major ? k / m : k % n;                                  \
            y[i * yrs + j * ycs] = x[i * xrs + j * xcs] + t[i * trs + j * tcs];                        \
        }                                                                                              \
    }

MTL5_ADD_ROWS(mtl5_sadd_rows, float)
MTL5_ADD_ROWS(mtl5_dadd_rows, double)

MTL5_ROW_NORM(mtl5_srow_norm, float, sqrtf, fabsf, frexpf, ldexpf, 3.402823466e+38f, 9.86076132e-32f, 126)
MTL5_ROW_NORM(mtl5_drow_norm, double, sqrt, fabs, frexp, ldexp, 1.7976931348623157e+308, 1.0020841800044864e-292,
              1022)

// The row reductions, softmax and norms above with a row longer than one
// block (#1174): many blocks of 128 threads share the row, as the Vulkan
// _split shaders of #1170 do. Partial results go to the scratch s, and each
// stage is its own launch, so a stage reads what the one before wrote. A
// launch takes its work items, blocks of a row or rows, grid-stride: the
// host caps the grid (see device_row_split.hpp). Each block of a row sums at
// most 64 * 1024 / 128 terms a thread, so a running sum suffices.
template <typename T>
struct mtl5_split_math;
template <>
struct mtl5_split_math<float> {
    static __device__ float ex(float v) { return expf(v); }
    static __device__ float ab(float v) { return fabsf(v); }
    static __device__ float sq(float v) { return sqrtf(v); }
    static __device__ float fr(float v, int* e) { return frexpf(v, e); }
    static __device__ float ld(float v, int e) { return ldexpf(v, e); }
    static __device__ float big() { return 3.402823466e+38f; }
    static __device__ float tiny() { return 9.86076132e-32f; }   // as MTL5_ROW_NORM's TINY
    static __device__ int   emax() { return 126; }
};
template <>
struct mtl5_split_math<double> {
    static __device__ double ex(double v) { return exp(v); }
    static __device__ double ab(double v) { return fabs(v); }
    static __device__ double sq(double v) { return sqrt(v); }
    static __device__ double fr(double v, int* e) { return frexp(v, e); }
    static __device__ double ld(double v, int e) { return ldexp(v, e); }
    static __device__ double big() { return 1.7976931348623157e+308; }
    static __device__ double tiny() { return 1.0020841800044864e-292; }
    static __device__ int    emax() { return 1022; }
};

// Stage 0, a work item a block of a row: its reduction into s[row * blocks +
// w]; stage 1, a work item a row: the reduction of its blocks' into r.
template <typename T>
__device__ void mtl5_row_reduce_split(const T* a, T* r, T* s, unsigned long long m, unsigned long long n,
                                      unsigned long long rs, unsigned long long cs, unsigned op,
                                      unsigned long long block, unsigned long long blocks, unsigned stage,
                                      T* partial) {
    const unsigned t = threadIdx.x;
    const unsigned long long total = stage == 1u ? m : m * blocks;
    for (unsigned long long idx = blockIdx.x; idx < total; idx += gridDim.x) {
        const unsigned long long row = stage == 1u ? idx : idx / blocks;
        const T* base = a + row * rs;
        // A maximum starts from the row's first element, a sum from 0.
        T acc = op == 0u ? base[0] : T(0);
        if (stage == 1u) {
            for (unsigned long long w = t; w < blocks; w += 128) acc = mtl5_combine(op, acc, s[row * blocks + w]);
        } else {
            const unsigned long long w = idx - row * blocks, j0 = w * block;
            const unsigned long long j1 = n - j0 > block ? j0 + block : n;
            for (unsigned long long j = j0 + t; j < j1; j += 128) {
                const T v = base[j * cs];
                acc = mtl5_combine(op, acc, op == 2u ? v * v : v);
            }
        }
        acc = mtl5_block_reduce(partial, op, acc);
        if (t == 0) {
            if (stage == 1u) r[row] = acc;
            else s[idx] = acc;
        }
    }
}

// The softmax of MTL5_ROW_SOFTMAX in five stages over s, which holds 2
// values a row (the maximum, the sum), then one a block of every row:
//   stage 0  each block: its maximum over the row's kept columns;
//   stage 1  each row: the maximum, from its blocks';
//   stage 2  each block: the sum of exp(x - max) over its kept columns;
//   stage 3  each row: the sum, from its blocks';
//   stage 4  each block: y = exp(x - max) / sum, and 0 past the mask.
// y may be x: stage 4 alone writes, each element after the same thread reads
// it.
template <typename T>
__device__ void mtl5_row_softmax_split(const T* x, T* y, T* s, unsigned long long m, unsigned long long n,
                                       unsigned long long xrs, unsigned long long xcs, unsigned long long yrs,
                                       unsigned long long ycs, unsigned masked, unsigned long long offset,
                                       unsigned long long block, unsigned long long blocks, unsigned stage,
                                       T* partial) {
    const unsigned t = threadIdx.x;
    const bool per_row = stage == 1u || stage == 3u;
    const unsigned long long total = per_row ? m : m * blocks;
    for (unsigned long long idx = blockIdx.x; idx < total; idx += gridDim.x) {
        const unsigned long long row = per_row ? idx : idx / blocks;
        const T* xr = x + row * xrs;
        const unsigned long long k =
            (masked == 0u || offset >= n || row >= n - 1 - offset) ? n : row + offset + 1;
        T* part = s + 2 * m + row * blocks;
        if (per_row) {
            const unsigned op = stage == 1u ? 0u : 1u;
            // A row's first element is always kept: the start of its maximum.
            T v = op == 0u ? xr[0] : T(0);
            for (unsigned long long w = t; w < blocks; w += 128) v = mtl5_combine(op, v, part[w]);
            v = mtl5_block_reduce(partial, op, v);
            if (t == 0) s[2 * row + op] = v;
            continue;
        }
        const unsigned long long w = idx - row * blocks, j0 = w * block;
        const unsigned long long j1 = n - j0 > block ? j0 + block : n;
        const unsigned long long kb = j1 < k ? j1 : k;   // the block's kept columns end here
        if (stage == 0u) {
            T mx = xr[0];
            for (unsigned long long j = j0 + t; j < kb; j += 128) mx = mtl5_combine(0u, mx, xr[j * xcs]);
            mx = mtl5_block_reduce(partial, 0u, mx);
            if (t == 0) part[w] = mx;
            continue;
        }
        const T mx = s[2 * row];
        if (stage == 2u) {
            T sum = T(0);
            for (unsigned long long j = j0 + t; j < kb; j += 128) sum += mtl5_split_math<T>::ex(xr[j * xcs] - mx);
            sum = mtl5_block_reduce(partial, 1u, sum);
            if (t == 0) part[w] = sum;
            continue;
        }
        const T sum = s[2 * row + 1];
        T* yr = y + row * yrs;
        for (unsigned long long j = j0 + t; j < j1; j += 128)
            yr[j * ycs] = j < k ? mtl5_split_math<T>::ex(xr[j * xcs] - mx) / sum : T(0);
    }
}

// The layer norm (op 0) and RMS norm (op 1) of MTL5_ROW_NORM, in stages over
// s, which holds 8 values a row (the statistics below), then 3 a block of
// every row:
//   stage 0  each block: the sum of x * sc - shift (layer norm), and in
//            round 0 its largest finite magnitude and whether it holds a NaN
//            or an infinity;
//   stage 1  each row: the mean, from its blocks' sums;
//   stage 2  each block: the sums of d and d^2, d = (x * sc - shift) - mean;
//   stage 3  each row: q and the correction, as mtl5_norm_moments does, and
//            in round 0 whether the row is summed again, scaled, as
//            MTL5_ROW_NORM decides;
//   stage 4  each block: y = (((x * sc - shift) - mean) - corr) * inv * g (+ b).
// The host launches stages 0 to 3 twice, round 0 and round 1, then stage 4.
// Round 1 does nothing for a row that round 0 did not mark. y may be x:
// stage 4 alone writes, each element after the same thread reads it.
template <typename T>
__device__ void mtl5_row_norm_split(const T* x, const T* g, const T* b, T* y, T* s, unsigned long long m,
                                    unsigned long long n, unsigned long long xrs, unsigned long long xcs,
                                    unsigned long long yrs, unsigned long long ycs, unsigned op, T eps,
                                    unsigned long long block, unsigned long long blocks, unsigned stage,
                                    unsigned round, T* partial) {
    typedef mtl5_split_math<T> M;
    const unsigned SC = 0, EPS_S = 1, SHIFT = 2, MEAN = 3, CORR = 4, INV = 5, AMAX = 6, REDO = 7;
    const unsigned t = threadIdx.x;
    const bool per_row = stage == 1u || stage == 3u;
    const unsigned long long total = per_row ? m : m * blocks;
    for (unsigned long long idx = blockIdx.x; idx < total; idx += gridDim.x) {
        const unsigned long long row = per_row ? idx : idx / blocks;
        T* st = s + row * 8;
        if (round == 1u && stage < 4u && st[REDO] == T(0)) continue;   // the whole block
        const T* xr = x + row * xrs;
        T* part = s + m * 8 + row * blocks * 3;

        if (stage == 1u) {
            T sum = T(0), a = T(0), bad = T(0);
            for (unsigned long long w = t; w < blocks; w += 128) {
                sum += part[w * 3];
                a = part[w * 3 + 1] > a ? part[w * 3 + 1] : a;
                bad += part[w * 3 + 2];
            }
            sum = mtl5_block_reduce(partial, 1u, sum);
            if (round == 0u) {
                a   = mtl5_block_reduce(partial, 0u, a);
                bad = mtl5_block_reduce(partial, 1u, bad);
            }
            if (t == 0) {
                if (round == 0u) {
                    st[SC]    = T(1);
                    st[EPS_S] = eps;
                    st[AMAX]  = bad == T(0) ? a : T(-1);   // -1: keep the unscaled sums
                    st[REDO]  = T(0);
                }
                st[SHIFT] = op == 0u ? xr[0] * st[SC] : T(0);
                st[MEAN]  = op == 0u ? sum / T(n) : T(0);
            }
            continue;
        }
        if (stage == 3u) {
            T q = T(0), s1 = T(0);
            for (unsigned long long w = t; w < blocks; w += 128) {
                q += part[w * 3];
                s1 += part[w * 3 + 1];
            }
            q  = mtl5_block_reduce(partial, 1u, q);
            s1 = mtl5_block_reduce(partial, 1u, s1);
            if (t == 0) {
                const T mean = st[MEAN];
                T corr = T(0);
                if (op == 0u) {   // the corrected two-pass algorithm (see mtl::row_layer_norm)
                    corr = s1 / T(n);
                    q -= s1 * (s1 / T(n));
                    if (q < T(0)) q = T(0);
                }
                const T eps_s = st[EPS_S];
                T redo = T(0);
                if (round == 0u &&
                    (!(M::ab(mean) <= M::big()) || !(q <= M::big()) || !(q / T(n) + eps <= M::big()) || q < M::tiny())) {
                    const T a = st[AMAX];
                    if (a > T(0)) {   // no NaN or infinity, and not all zeros
                        int e = 0;
                        M::fr(a, &e);
                        e = e > M::emax() ? M::emax() : (e < -M::emax() ? -M::emax() : e);
                        const T sc = M::ld(T(1), -e);
                        const T es = eps * sc * sc;
                        if (es <= M::big()) {
                            st[SC]    = sc;
                            st[EPS_S] = es;
                            redo      = T(1);
                        }
                    }
                }
                st[REDO] = redo;
                const T rr = M::sq(q / T(n) + eps_s);
                st[CORR] = corr;
                st[INV]  = rr == T(0) ? T(0) : T(1) / rr;
            }
            continue;
        }

        // Stages 0, 2 and 4: the block w of the row, columns [j0, j1).
        const unsigned long long w = idx - row * blocks, j0 = w * block;
        const unsigned long long j1 = n - j0 > block ? j0 + block : n;
        const T sc = round == 0u && stage == 0u ? T(1) : st[SC];
        if (stage == 0u) {
            const T shift = op == 0u ? xr[0] * sc : T(0);
            T sum = T(0), a = T(0), bad = T(0);
            for (unsigned long long j = j0 + t; j < j1; j += 128) {
                const T v = xr[j * xcs];
                if (op == 0u) sum += v * sc - shift;
                if (round == 0u) {
                    const T av = M::ab(v);
                    if (av <= M::big()) a = av > a ? av : a;
                    else bad = T(1);
                }
            }
            sum = mtl5_block_reduce(partial, 1u, sum);
            if (round == 0u) {
                a   = mtl5_block_reduce(partial, 0u, a);
                bad = mtl5_block_reduce(partial, 1u, bad);
            }
            if (t == 0) {
                part[w * 3]     = sum;
                part[w * 3 + 1] = a;
                part[w * 3 + 2] = bad;
            }
            continue;
        }
        const T shift = st[SHIFT], mean = st[MEAN];
        if (stage == 2u) {
            T q = T(0), s1 = T(0);
            for (unsigned long long j = j0 + t; j < j1; j += 128) {
                const T d = (xr[j * xcs] * sc - shift) - mean;
                q += d * d;
                s1 += d;
            }
            q  = mtl5_block_reduce(partial, 1u, q);
            s1 = mtl5_block_reduce(partial, 1u, s1);
            if (t == 0) {
                part[w * 3]     = q;
                part[w * 3 + 1] = s1;
            }
            continue;
        }
        // Stage 4.
        const T corr = st[CORR], inv = st[INV];
        T* yr = y + row * yrs;
        for (unsigned long long j = j0 + t; j < j1; j += 128) {
            const T v = (((xr[j * xcs] * sc - shift) - mean) - corr) * inv * g[j];
            yr[j * ycs] = op == 0u ? v + b[j] : v;
        }
    }
}

#define MTL5_ROW_SPLIT(PRE, T)                                                                         \
    extern "C" __global__ void mtl5_##PRE##row_reduce_split(                                          \
        const T* a, T* r, T* s, unsigned long long m, unsigned long long n, unsigned long long rs,     \
        unsigned long long cs, unsigned op, unsigned long long block, unsigned long long blocks,       \
        unsigned stage) {                                                                              \
        __shared__ T partial[128];                                                                     \
        mtl5_row_reduce_split(a, r, s, m, n, rs, cs, op, block, blocks, stage, partial);               \
    }                                                                                                  \
    extern "C" __global__ void mtl5_##PRE##row_softmax_split(                                         \
        const T* x, T* y, T* s, unsigned long long m, unsigned long long n, unsigned long long xrs,    \
        unsigned long long xcs, unsigned long long yrs, unsigned long long ycs, unsigned masked,       \
        unsigned long long offset, unsigned long long block, unsigned long long blocks, unsigned stage) { \
        __shared__ T partial[128];                                                                     \
        mtl5_row_softmax_split(x, y, s, m, n, xrs, xcs, yrs, ycs, masked, offset, block, blocks, stage,  \
                               partial);                                                               \
    }                                                                                                  \
    extern "C" __global__ void mtl5_##PRE##row_norm_split(                                            \
        const T* x, const T* g, const T* b, T* y, T* s, unsigned long long m, unsigned long long n,     \
        unsigned long long xrs, unsigned long long xcs, unsigned long long yrs, unsigned long long ycs, \
        unsigned op, T eps, unsigned long long block, unsigned long long blocks, unsigned stage,       \
        unsigned round) {                                                                              \
        __shared__ T partial[128];                                                                     \
        mtl5_row_norm_split(x, g, b, y, s, m, n, xrs, xcs, yrs, ycs, op, eps, block, blocks, stage, round, \
                            partial);                                                                  \
    }

MTL5_ROW_SPLIT(s, float)
MTL5_ROW_SPLIT(d, double)

// y = W x for block-quantized W (#1124), rows x cols, each row row_bytes
// bytes of encoded blocks at w, as block_matrix stores them. scheme is
// device_block_scheme_v (detail/device_block_schemes.hpp):
//   0 mxint8, 1 mxfp4 (mat/mx_schemes.hpp), 2 q8_0, 3 q4_k, 4 q6_k,
//   5 q4_0, 6 q5_0, 7 f16, 8 bf16 (mat/ggml_schemes.hpp).
// Each weight is decoded as the scheme's host decoder decodes it, inside the
// kernel; the weights are never expanded in memory. One block of 128
// threads takes one row, a unit of 32 consecutive weights at a time (every
// scheme's blocks split into such units, which keeps the threads busy on a
// row of few large blocks; a row of one-element blocks, f16 or bf16, may end
// in a shorter unit), and a tree in shared memory sums the threads'
// shares. The power-of-two scales of the MX schemes are built from their
// bits, as exact as the host's ldexp.
__device__ float mtl5_fp16(const unsigned char* p) {
    const unsigned h = (unsigned)p[0] | ((unsigned)p[1] << 8);
    const unsigned sign = (h & 0x8000u) << 16, e = (h >> 10) & 0x1fu;
    unsigned f = h & 0x3ffu;
    if (e == 0x1fu) return __int_as_float((int)(sign | 0x7f800000u | (f << 13)));
    if (e != 0u) return __int_as_float((int)(sign | ((e + 112u) << 23) | (f << 13)));
    if (f == 0u) return __int_as_float((int)sign);
    unsigned b = 113u;
    while ((f & 0x400u) == 0u) { f <<= 1; --b; }
    return __int_as_float((int)(sign | (b << 23) | ((f & 0x3ffu) << 13)));
}
// 2^(e - 127) for an E8M0 byte e < 255: 2^-127 is a float subnormal.
__device__ float mtl5_e8m0(unsigned e) {
    return e == 0u ? __int_as_float(0x00400000) : __int_as_float((int)(e << 23));
}
__device__ float mtl5_e2m1(unsigned code) {
    const float m[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = m[code & 7u];
    return (code & 8u) ? -v : v;
}
// bfloat16 bits at p, little-endian, to float: the top half of a binary32.
__device__ float mtl5_bf16(const unsigned char* p) {
    return __int_as_float((int)(((unsigned)p[0] | ((unsigned)p[1] << 8)) << 16));
}
// The 4-bit quant of weight t < 32 of a Q4_0 or Q5_0 block whose quants are
// at qs: the low nibbles are weights 0-15, the high ones 16-31.
__device__ unsigned mtl5_nibble(const unsigned char* qs, unsigned t) {
    return t < 16u ? (qs[t] & 15u) : (qs[t - 16u] >> 4);
}
// Q5_0's fifth bits, the little-endian word at p.
__device__ unsigned mtl5_word(const unsigned char* p) {
    return (unsigned)p[0] | ((unsigned)p[1] << 8) | ((unsigned)p[2] << 16) | ((unsigned)p[3] << 24);
}
// The dot of unit u of a row (its weights 32 u to 32 u + n - 1) with x[0, n):
// n is 32, but for a one-element scheme the row's last unit may be shorter.
__device__ float mtl5_unit_dot(unsigned scheme, const unsigned char* row, unsigned long long u, const float* x,
                               unsigned n) {
    const float nan = __int_as_float(0x7fc00000);
    float acc = 0.0f;
    if (scheme == 0u) {          // mxint8: 33-byte blocks of 32
        const unsigned char* b = row + u * 33u;
        if (b[0] == 255u) return nan;
        const float scale = mtl5_e8m0(b[0]);
        for (int t = 0; t < 32; ++t) acc += ((float)(signed char)b[1 + t] * 0.015625f * scale) * x[t];
    } else if (scheme == 1u) {   // mxfp4: 17-byte blocks of 32
        const unsigned char* b = row + u * 17u;
        if (b[0] == 255u) return nan;
        const float scale = mtl5_e8m0(b[0]);
        for (int t = 0; t < 32; ++t) {
            const unsigned byte = b[1 + (t & 15)];
            acc += (mtl5_e2m1(t < 16 ? (byte & 15u) : (byte >> 4)) * scale) * x[t];
        }
    } else if (scheme == 2u) {   // q8_0: 34-byte blocks of 32
        const unsigned char* b = row + u * 34u;
        const float d = mtl5_fp16(b);
        for (int t = 0; t < 32; ++t) acc += ((float)(signed char)b[2 + t] * d) * x[t];
    } else if (scheme == 3u) {   // q4_k: 144-byte blocks of 256, unit = sub-block s
        const unsigned char* b = row + (u / 8u) * 144u;
        const unsigned s = (unsigned)(u % 8u);
        const unsigned char* q = b + 4;
        unsigned sc, m;
        if (s < 4u) { sc = q[s] & 63u; m = q[s + 4] & 63u; }
        else { sc = (q[s + 4] & 15u) | ((q[s - 4] >> 6) << 4); m = (q[s + 4] >> 4) | ((q[s] >> 6) << 4); }
        const float d1 = mtl5_fp16(b) * (float)sc, m1 = mtl5_fp16(b + 2) * (float)m;
        const unsigned char* qs = b + 16 + (s / 2u) * 32u;
        for (int t = 0; t < 32; ++t) {
            const unsigned v = (s % 2u == 0u) ? (qs[t] & 15u) : (qs[t] >> 4);
            acc += (d1 * (float)v - m1) * x[t];
        }
    } else if (scheme == 5u) {   // q4_0: 18-byte blocks of 32
        const unsigned char* b = row + u * 18u;
        const float d = mtl5_fp16(b);
        for (unsigned t = 0; t < 32u; ++t) acc += ((float)((int)mtl5_nibble(b + 2, t) - 8) * d) * x[t];
    } else if (scheme == 6u) {   // q5_0: 22-byte blocks of 32
        const unsigned char* b = row + u * 22u;
        const float d = mtl5_fp16(b);
        const unsigned qh = mtl5_word(b + 2);
        for (unsigned t = 0; t < 32u; ++t)
            acc += ((float)((int)(mtl5_nibble(b + 6, t) | (((qh >> t) & 1u) << 4)) - 16) * d) * x[t];
    } else if (scheme == 7u) {   // f16: one weight in 2 bytes
        const unsigned char* b = row + u * 64u;
        for (unsigned t = 0; t < n; ++t) acc += mtl5_fp16(b + 2u * t) * x[t];
    } else if (scheme == 8u) {   // bf16: one weight in 2 bytes
        const unsigned char* b = row + u * 64u;
        for (unsigned t = 0; t < n; ++t) acc += mtl5_bf16(b + 2u * t) * x[t];
    } else {                     // q6_k: 210-byte blocks of 256, unit = (half h, k)
        const unsigned char* b = row + (u / 8u) * 210u;
        const unsigned r = (unsigned)(u % 8u), h = r / 4u, k = r % 4u;
        const float d = mtl5_fp16(b + 208);
        const signed char* sc = (const signed char*)(b + 192 + 8u * h + 2u * k);
        for (int t = 0; t < 32; ++t) {
            const unsigned lo = b[64u * h + t + 32u * (k % 2u)], hi = b[128u + 32u * h + t];
            const int q = (int)(((k < 2u) ? (lo & 15u) : (lo >> 4)) | (((hi >> (2u * k)) & 3u) << 4)) - 32;
            acc += (d * (float)sc[t / 16] * (float)q) * x[t];
        }
    }
    return acc;
}
extern "C" __global__ void mtl5_block_gemv(unsigned scheme, const unsigned char* w, const float* x, float* y,
                                           unsigned long long rows, unsigned long long cols,
                                           unsigned long long row_bytes) {
    __shared__ float partial[128];
    const unsigned long long i = blockIdx.x;
    const unsigned t = threadIdx.x;
    float acc = 0.0f;
    if (i < rows) {
        const unsigned char* row = w + i * row_bytes;
        for (unsigned long long u = t; u < (cols + 31u) / 32u; u += 128u)
            acc += mtl5_unit_dot(scheme, row, u, x + 32u * u, cols - 32u * u < 32u ? (unsigned)(cols - 32u * u) : 32u);
    }
    partial[t] = acc;
    __syncthreads();
    for (unsigned s = 64; s > 0; s >>= 1) {
        if (t < s) partial[t] += partial[t + s];
        __syncthreads();
    }
    if (t == 0 && i < rows) y[i] = partial[0];
}
// Weight j of a row of encoded blocks, decoded alone, with the arithmetic of
// mtl5_unit_dot, for the block gemm (#1124).
__device__ float mtl5_block_weight(unsigned scheme, const unsigned char* row, unsigned long long j) {
    const unsigned t = (unsigned)(j % 32u);
    if (scheme == 0u) {          // mxint8
        const unsigned char* b = row + (j / 32u) * 33u;
        if (b[0] == 255u) return __int_as_float(0x7fc00000);
        return (float)(signed char)b[1 + t] * 0.015625f * mtl5_e8m0(b[0]);
    }
    if (scheme == 1u) {          // mxfp4
        const unsigned char* b = row + (j / 32u) * 17u;
        if (b[0] == 255u) return __int_as_float(0x7fc00000);
        const unsigned byte = b[1 + (t & 15u)];
        return mtl5_e2m1(t < 16u ? (byte & 15u) : (byte >> 4)) * mtl5_e8m0(b[0]);
    }
    if (scheme == 2u) {          // q8_0
        const unsigned char* b = row + (j / 32u) * 34u;
        return (float)(signed char)b[2 + t] * mtl5_fp16(b);
    }
    if (scheme == 5u) {          // q4_0
        const unsigned char* b = row + (j / 32u) * 18u;
        return (float)((int)mtl5_nibble(b + 2, t) - 8) * mtl5_fp16(b);
    }
    if (scheme == 6u) {          // q5_0
        const unsigned char* b = row + (j / 32u) * 22u;
        return (float)((int)(mtl5_nibble(b + 6, t) | (((mtl5_word(b + 2) >> t) & 1u) << 4)) - 16) * mtl5_fp16(b);
    }
    if (scheme == 7u) return mtl5_fp16(row + 2u * j);   // f16
    if (scheme == 8u) return mtl5_bf16(row + 2u * j);   // bf16
    if (scheme == 3u) {          // q4_k
        const unsigned char* b = row + (j / 256u) * 144u;
        const unsigned s = (unsigned)((j % 256u) / 32u);
        const unsigned char* q = b + 4;
        unsigned sc, m;
        if (s < 4u) { sc = q[s] & 63u; m = q[s + 4] & 63u; }
        else { sc = (q[s + 4] & 15u) | ((q[s - 4] >> 6) << 4); m = (q[s + 4] >> 4) | ((q[s] >> 6) << 4); }
        const unsigned char v = b[16 + (s / 2u) * 32u + t];
        return mtl5_fp16(b) * (float)sc * (float)((s % 2u == 0u) ? (v & 15u) : (v >> 4)) - mtl5_fp16(b + 2) * (float)m;
    }
    const unsigned char* b = row + (j / 256u) * 210u;   // q6_k
    const unsigned r = (unsigned)((j % 256u) / 32u), h = r / 4u, k = r % 4u;
    const unsigned lo = b[64u * h + t + 32u * (k % 2u)], hi = b[128u + 32u * h + t];
    const int q = (int)(((k < 2u) ? (lo & 15u) : (lo >> 4)) | (((hi >> (2u * k)) & 3u) << 4)) - 32;
    return mtl5_fp16(b + 208) * (float)(signed char)b[192u + 8u * h + 2u * k + t / 16u] * (float)q;
}
// Y (m x n) = W (m x k) X (k x n) for block-quantized W (#1124): X and Y are
// addressed by a row and a column stride. k is a multiple of 32 but for a
// one-element scheme (f16, bf16), whose last step of k is guarded. A
// block of 256 threads computes a 32 x 32 tile of Y, four entries a thread.
// For each 32 steps of k it decodes the tile's 32 x 32 weights into shared
// memory, and loads the matching 32 x 32 tile of X, so each weight is
// decoded once per tile of Y's columns and never stored decoded in global
// memory. The grid is (tiles of n, tiles of m).
extern "C" __global__ void mtl5_block_gemm(unsigned scheme, const unsigned char* w, const float* x, float* y,
                                           unsigned long long m, unsigned long long n, unsigned long long k,
                                           unsigned long long row_bytes, unsigned long long x_rs,
                                           unsigned long long x_cs, unsigned long long y_rs,
                                           unsigned long long y_cs) {
    __shared__ float ws[32][33];
    __shared__ float xs[32][33];
    const unsigned t = threadIdx.x, tr = t / 32u, tc = t % 32u;
    const unsigned long long i0 = (unsigned long long)blockIdx.y * 32u, j0 = (unsigned long long)blockIdx.x * 32u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned long long k0 = 0; k0 < k; k0 += 32u) {
        for (unsigned e = t; e < 1024u; e += 256u) {
            const unsigned r = e / 32u, c = e % 32u;
            ws[r][c] = i0 + r < m && k0 + c < k ? mtl5_block_weight(scheme, w + (i0 + r) * row_bytes, k0 + c) : 0.0f;
            xs[r][c] = j0 + c < n && k0 + r < k ? x[(k0 + r) * x_rs + (j0 + c) * x_cs] : 0.0f;
        }
        __syncthreads();
        for (unsigned l = 0; l < 32u; ++l) {
            const float b = xs[l][tc];
            for (unsigned q = 0; q < 4u; ++q) acc[q] += ws[tr + 8u * q][l] * b;
        }
        __syncthreads();
    }
    for (unsigned q = 0; q < 4u; ++q) {
        const unsigned long long i = i0 + tr + 8u * q, j = j0 + tc;
        if (i < m && j < n) y[i * y_rs + j * y_cs] = acc[q];
    }
}
// Y(i, :) = row tokens[i] of block-quantized W, decoded (#1137): an
// embedding lookup. Y is count x cols, addressed by a row and a column
// stride; each weight is decoded by mtl5_block_weight, as the block gemm
// decodes it. One block of threads a row of Y. A token past W's rows is the
// caller's to refuse: the host checks every token before the launch.
extern "C" __global__ void mtl5_block_gather(unsigned scheme, const unsigned char* w, const unsigned* tokens,
                                             float* y, unsigned long long count, unsigned long long cols,
                                             unsigned long long row_bytes, unsigned long long y_rs,
                                             unsigned long long y_cs) {
    const unsigned long long i = blockIdx.x;
    if (i >= count) return;
    const unsigned char* row = w + (unsigned long long)tokens[i] * row_bytes;
    for (unsigned long long j = threadIdx.x; j < cols; j += blockDim.x) y[i * y_rs + j * y_cs] = mtl5_block_weight(scheme, row, j);
}

// y(i, :) = x(i, :) + row i of block-quantized w, decoded (mtl::add_rows,
// #1148): position embeddings stored as GGUF stores them. x and y are m x
// cols, addressed by a row and a column stride; each weight is decoded by
// mtl5_block_weight, as mtl5_block_gather decodes it. One block of threads a
// row at a time, stepping by the grid. y may be x: each element is read
// before it is written, by its own thread.
extern "C" __global__ void mtl5_block_add_rows(unsigned scheme, const unsigned char* w, const float* x, float* y,
                                               unsigned long long m, unsigned long long cols,
                                               unsigned long long row_bytes, unsigned long long x_rs,
                                               unsigned long long x_cs, unsigned long long y_rs,
                                               unsigned long long y_cs) {
    for (unsigned long long i = blockIdx.x; i < m; i += gridDim.x) {
        const unsigned char* row = w + i * row_bytes;
        for (unsigned long long j = threadIdx.x; j < cols; j += blockDim.x)
            y[i * y_rs + j * y_cs] = x[i * x_rs + j * x_cs] + mtl5_block_weight(scheme, row, j);
    }
}

// float to binary16 bits, nearest, ties to even: ggml::float_to_fp16 (#1137).
__device__ unsigned short mtl5_to_fp16(float f) {
    const unsigned x = (unsigned)__float_as_int(f);
    const unsigned sign = (x >> 16) & 0x8000u, mag = x & 0x7fffffffu;
    if (mag >= 0x7f800000u) return (unsigned short)(sign | 0x7c00u | (mag > 0x7f800000u ? 0x200u | ((mag >> 13) & 0x3ffu) : 0u));
    if (mag >= 0x477ff000u) return (unsigned short)(sign | 0x7c00u);
    if (mag < 0x38800000u) {
        if (mag <= 0x33000000u) return (unsigned short)sign;
        const unsigned e = mag >> 23, m = (mag & 0x7fffffu) | 0x800000u, shift = 126u - e;
        unsigned h = m >> shift;
        const unsigned rem = m & ((1u << shift) - 1u), halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (h & 1u) != 0u)) ++h;
        return (unsigned short)(sign | h);
    }
    const unsigned r = mag - 0x38000000u;
    unsigned h = r >> 13;
    const unsigned rem = r & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0u)) ++h;
    return (unsigned short)(sign | h);
}
__device__ float mtl5_half(unsigned short h) { return mtl5_fp16((const unsigned char*)&h); }

// Rows pos0 .. pos0 + m - 1 of the binary16 caches kc and vc (row-major, rows
// of c) = k and v (m x c, addressed by row and column strides), rounded
// (#1137). One thread an element, in a grid-stride loop.
extern "C" __global__ void mtl5_kv_append(const float* k, const float* v, unsigned short* kc, unsigned short* vc,
                                          unsigned long long m, unsigned long long c, unsigned long long k_rs,
                                          unsigned long long k_cs, unsigned long long v_rs, unsigned long long v_cs,
                                          unsigned long long pos0) {
    const unsigned long long total = m * c, step = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; e < total; e += step) {
        const unsigned long long i = e / c, j = e % c;
        kc[(pos0 + i) * c + j] = mtl5_to_fp16(k[i * k_rs + j * k_cs]);
        vc[(pos0 + i) * c + j] = mtl5_to_fp16(v[i * v_rs + j * v_cs]);
    }
}

// K and V's element at index e: a cache's binary16 bits, or a float. The
// query and the probabilities are rounded to binary16 alongside a binary16
// cache (#1137), and kept as they are alongside float K and V (#1148).
__device__ float mtl5_kv_load(const unsigned short* p, unsigned long long e) { return mtl5_half(p[e]); }
__device__ float mtl5_kv_load(const float* p, unsigned long long e) { return p[e]; }
__device__ float mtl5_kv_round(const unsigned short*, float x) { return mtl5_half(mtl5_to_fp16(x)); }
__device__ float mtl5_kv_round(const float*, float x) { return x; }

// s += x with Kahan's compensation c: a long sum near 1 keeps the terms below
// half its ulp that a plain float sum drops one at a time. The kernels are
// compiled without fast math, so the additions are not reassociated.
__device__ void mtl5_kahan_add(float& s, float& c, float x) {
    const float y = x - c;
    const float t = s + y;
    c = (t - s) - y;
    s = t;
}

// The score of position s: scale times the dot of the query head qs with K's
// head at kh, its elements kcs apart.
template <typename KV>
__device__ float mtl5_attention_score(const float* qs, const KV* kh, unsigned long long kcs, unsigned long long hd,
                                      float scale) {
    float dot = 0.0f;
    for (unsigned long long d = 0; d < hd; ++d) dot += qs[d] * mtl5_kv_load(kh, d * kcs);
    return dot * scale;
}

// O(i, head h) = softmax_s(scale q . K_s) V_s over positions s < n_pos(i),
// query head h on KV head h / (n_heads / n_kv). Q is m x n_heads * hd and O
// the same, K and V rows of n_kv * hd, each by row and column strides. With
// causal, row i's positions end at pos0 + i (#1137); without, every one of
// the n rows (#1148). One block of 128 threads a (row, head), in three
// passes over the positions, each thread a strided share: the maximum
// score; the sum of exp(score - max); then, 128 positions at a time, their
// probabilities into shared memory and each thread's output elements (hd <=
// 256: two each) accumulated over them, a partial sum each 128 added to the
// total. Each thread's share of the sum, and each total, is summed with
// Kahan's compensation, so that a long sum near 1 keeps terms below half its
// ulp.
template <typename KV>
__device__ void mtl5_attention_rows(const float* q, const KV* k, const KV* v, float* o, unsigned long long m,
                                    unsigned long long n_heads, unsigned long long n_kv, unsigned long long hd,
                                    bool causal, unsigned long long pos0_or_n, unsigned long long q_rs,
                                    unsigned long long q_cs, unsigned long long k_rs, unsigned long long k_cs,
                                    unsigned long long v_rs, unsigned long long v_cs, unsigned long long o_rs,
                                    unsigned long long o_cs, float scale, float* qs, float* partial, float* ps) {
    const unsigned t = threadIdx.x;
    const unsigned long long group = n_heads / n_kv;
    for (unsigned long long b = blockIdx.x; b < m * n_heads; b += gridDim.x) {
        const unsigned long long i = b / n_heads, h = b % n_heads, ko = h / group * hd;
        const unsigned long long n_pos = causal ? pos0_or_n + i + 1 : pos0_or_n;
        const KV* kb = k + ko * k_cs;
        const KV* vb = v + ko * v_cs;
        for (unsigned long long d = t; d < hd; d += 128)
            qs[d] = mtl5_kv_round(k, q[i * q_rs + (h * hd + d) * q_cs]);
        __syncthreads();
        float mx = __int_as_float((int)0xff800000u);
        for (unsigned long long p = t; p < n_pos; p += 128)
            mx = mtl5_combine(0u, mx, mtl5_attention_score(qs, kb + p * k_rs, k_cs, hd, scale));
        mx = mtl5_block_reduce(partial, 0u, mx);
        float sum = 0.0f, sum_c = 0.0f;
        for (unsigned long long p = t; p < n_pos; p += 128)
            mtl5_kahan_add(sum, sum_c, expf(mtl5_attention_score(qs, kb + p * k_rs, k_cs, hd, scale) - mx));
        sum = mtl5_block_reduce(partial, 1u, sum);
        const float inv = 1.0f / sum;
        float acc0 = 0.0f, acc1 = 0.0f, acc0_c = 0.0f, acc1_c = 0.0f;
        for (unsigned long long p0 = 0; p0 < n_pos; p0 += 128) {
            const unsigned long long p = p0 + t;
            ps[t] = p < n_pos ? mtl5_kv_round(k, expf(mtl5_attention_score(qs, kb + p * k_rs, k_cs, hd, scale) - mx) * inv)
                              : 0.0f;
            __syncthreads();
            const unsigned long long cnt = n_pos - p0 < 128ull ? n_pos - p0 : 128ull;
            float c0 = 0.0f, c1 = 0.0f;
            for (unsigned long long j = 0; j < cnt; ++j) {
                const KV* vh = vb + (p0 + j) * v_rs;
                if (t < hd) c0 += ps[j] * mtl5_kv_load(vh, t * v_cs);
                if (t + 128 < hd) c1 += ps[j] * mtl5_kv_load(vh, (t + 128) * v_cs);
            }
            mtl5_kahan_add(acc0, acc0_c, c0);
            mtl5_kahan_add(acc1, acc1_c, c1);
            __syncthreads();
        }
        if (t < hd) o[i * o_rs + (h * hd + t) * o_cs] = acc0;
        if (t + 128 < hd) o[i * o_rs + (h * hd + t + 128) * o_cs] = acc1;
        __syncthreads();   // qs is the next (row, head)'s
    }
}

// Causal attention over the binary16 caches (mtl::causal_attention, #1137),
// as operation/attention.hpp gives it: q rounded to binary16, the
// probabilities rounded to binary16 before they weight V. The caches are
// row-major, rows of n_kv * hd.
extern "C" __global__ void mtl5_attention(const float* q, const unsigned short* kc, const unsigned short* vc,
                                          float* o, unsigned long long m, unsigned long long n_heads,
                                          unsigned long long n_kv, unsigned long long hd, unsigned long long pos0,
                                          unsigned long long q_rs, unsigned long long q_cs,
                                          unsigned long long o_rs, unsigned long long o_cs, float scale) {
    __shared__ float qs[256];
    __shared__ float partial[128];
    __shared__ float ps[128];
    const unsigned long long row = n_kv * hd;
    mtl5_attention_rows(q, kc, vc, o, m, n_heads, n_kv, hd, true, pos0, q_rs, q_cs, row, 1ull, row, 1ull, o_rs, o_cs,
                        scale, qs, partial, ps);
}

// Bidirectional attention over float K and V of n rows (mtl::self_attention,
// #1148): every row attends to every position, nothing rounded.
extern "C" __global__ void mtl5_self_attention(const float* q, const float* k, const float* v, float* o,
                                               unsigned long long m, unsigned long long n, unsigned long long n_heads,
                                               unsigned long long n_kv, unsigned long long hd,
                                               unsigned long long q_rs, unsigned long long q_cs,
                                               unsigned long long k_rs, unsigned long long k_cs,
                                               unsigned long long v_rs, unsigned long long v_cs,
                                               unsigned long long o_rs, unsigned long long o_cs, float scale) {
    __shared__ float qs[256];
    __shared__ float partial[128];
    __shared__ float ps[128];
    mtl5_attention_rows(q, k, v, o, m, n_heads, n_kv, hd, false, n, q_rs, q_cs, k_rs, k_cs, v_rs, v_cs, o_rs, o_cs,
                        scale, qs, partial, ps);
}
)KERNELS";

/// The threads in one block of the row reductions, the softmax and the norms.
inline constexpr unsigned row_reduce_threads = 128;

} // namespace mtl::interface::detail
