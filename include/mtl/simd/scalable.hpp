#pragma once
// MTL5 -- vector-length-agnostic kernels for a SCALABLE Highway target (#427).
//
// On SVE without a fixed vector length (`-march=armv9-a`, `-mcpu=neoverse-n2`,
// or `MTL5_NATIVE_ARCH` with `MTL5_NATIVE_SCALABLE_SVE`), the lane count is a
// property of the machine the binary runs on, not of the build. `batch<T>` has
// a compile-time `size`, so it is the scalar fallback there (simd/batch.hpp).
// The kernels in this header do not use `batch`: they hold Highway's sizeless
// vectors in local variables, which ACLE allows, take the lane count from
// `Lanes(d)` at run time, and finish each loop with a predicated pass over the
// last partial vector instead of a scalar tail.
//
// Why not a fixed-length `batch` per vector length, chosen at run time: GCC and
// Clang accept `arm_sve_vector_bits(N)` only when the whole translation unit is
// compiled with `-msve-vector-bits=N`, so a header-only library can hold a
// fixed-length SVE register for at most one length (docs/performance/
// arm64-simd-neon-sve.md, #427).
//
// Only the kernels that REDUCE are here: reduce_dot, reduce_sum_squares and the
// row-major gemv. Measured on Neoverse N2 (CI's native-scalable lane, #427),
// they ran 1.4-4.2x faster than the scalar fallback, which GCC cannot vectorize
// without reassociating floating-point additions. The element-wise kernels
// (axpy, scal, the col-major gemv's strip update) have no reduction, GCC
// vectorizes the scalar fallback itself with SVE, and a VLA version measured
// 0.7-1.0x of that, so they keep the batch path.
//
// simd/algorithm.hpp and detail/gemv.hpp forward to these when
// MTL5_SIMD_SCALABLE is 1. They follow those files' conventions:
//   - floating reductions keep four independent accumulators, integer ones one
//     (the reason is in simd/algorithm.hpp's header note);
//   - every term goes through the same fused multiply-add, the predicated
//     tail included;
//   - integer lanes wrap mod 2^32, so their results are exact and equal to
//     every other backend's.
// The floating results differ from the scalar build's only in the order of the
// additions, as any SIMD width does.

#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(MTL5_HAS_HIGHWAY)
#  include <hwy/highway.h>
#endif

#if defined(MTL5_HAS_HIGHWAY) && HWY_HAVE_SCALABLE && !defined(MTL5_SIMD_NO_SCALABLE_KERNELS)
#  define MTL5_SIMD_SCALABLE 1
#else
#  define MTL5_SIMD_SCALABLE 0
#endif

#if MTL5_SIMD_SCALABLE

namespace mtl::simd::scalable {

namespace hn = hwy::HWY_NAMESPACE;

/// The lane types these kernels take: batch's (float, double, int32, uint32).
template <typename T>
inline constexpr bool is_lane_v =
    std::is_same_v<T, float> || std::is_same_v<T, double> ||
    std::is_same_v<T, std::int32_t> || std::is_same_v<T, std::uint32_t>;

/// Lanes of T on the machine this runs on (run time).
template <typename T>
inline std::size_t lanes() {
    const hn::ScalableTag<T> d;
    return hn::Lanes(d);
}

/// sum_i a[i]*b[i].
template <typename T>
T reduce_dot(const T* a, const T* b, std::size_t n) {
    const hn::ScalableTag<T> d;
    const std::size_t W = hn::Lanes(d);
    auto a0 = hn::Zero(d), a1 = hn::Zero(d), a2 = hn::Zero(d), a3 = hn::Zero(d);
    std::size_t i = 0;
    if constexpr (std::is_floating_point_v<T>) {
        for (; i + 4 * W <= n; i += 4 * W) {
            a0 = hn::MulAdd(hn::LoadU(d, a + i),         hn::LoadU(d, b + i),         a0);
            a1 = hn::MulAdd(hn::LoadU(d, a + i + W),     hn::LoadU(d, b + i + W),     a1);
            a2 = hn::MulAdd(hn::LoadU(d, a + i + 2 * W), hn::LoadU(d, b + i + 2 * W), a2);
            a3 = hn::MulAdd(hn::LoadU(d, a + i + 3 * W), hn::LoadU(d, b + i + 3 * W), a3);
        }
    }
    for (; i + W <= n; i += W)
        a0 = hn::MulAdd(hn::LoadU(d, a + i), hn::LoadU(d, b + i), a0);
    if (i < n) {                                  // predicated last partial vector
        const auto m = hn::FirstN(d, n - i);
        a1 = hn::MulAdd(hn::MaskedLoad(m, d, a + i), hn::MaskedLoad(m, d, b + i), a1);
    }
    return hn::ReduceSum(d, hn::Add(hn::Add(a0, a1), hn::Add(a2, a3)));
}

/// sum_i a[i]*a[i].
template <typename T>
T reduce_sum_squares(const T* a, std::size_t n) {
    const hn::ScalableTag<T> d;
    const std::size_t W = hn::Lanes(d);
    auto a0 = hn::Zero(d), a1 = hn::Zero(d), a2 = hn::Zero(d), a3 = hn::Zero(d);
    std::size_t i = 0;
    if constexpr (std::is_floating_point_v<T>) {
        for (; i + 4 * W <= n; i += 4 * W) {
            const auto v0 = hn::LoadU(d, a + i);         a0 = hn::MulAdd(v0, v0, a0);
            const auto v1 = hn::LoadU(d, a + i + W);     a1 = hn::MulAdd(v1, v1, a1);
            const auto v2 = hn::LoadU(d, a + i + 2 * W); a2 = hn::MulAdd(v2, v2, a2);
            const auto v3 = hn::LoadU(d, a + i + 3 * W); a3 = hn::MulAdd(v3, v3, a3);
        }
    }
    for (; i + W <= n; i += W) { const auto v = hn::LoadU(d, a + i); a0 = hn::MulAdd(v, v, a0); }
    if (i < n) {
        const auto v = hn::MaskedLoad(hn::FirstN(d, n - i), d, a + i);
        a1 = hn::MulAdd(v, v, a1);
    }
    return hn::ReduceSum(d, hn::Add(hn::Add(a0, a1), hn::Add(a2, a3)));
}

/// y[m] := A[m x n] * x[n], A row-major (lda >= n). Four rows per pass share
/// each load of x; each row ends with one horizontal sum.
template <typename T>
void gemv_rowmajor(std::size_t m, std::size_t n, const T* A, std::size_t lda,
                   const T* x, T* y) {
    const hn::ScalableTag<T> d;
    const std::size_t W = hn::Lanes(d);
    const std::size_t nv = n / W * W;
    const auto mt = hn::FirstN(d, n - nv);        // the last partial vector
    std::size_t i = 0;
    for (; i + 4 <= m; i += 4) {
        const T* r0 = A + (i + 0) * lda;
        const T* r1 = A + (i + 1) * lda;
        const T* r2 = A + (i + 2) * lda;
        const T* r3 = A + (i + 3) * lda;
        auto c0 = hn::Zero(d), c1 = hn::Zero(d), c2 = hn::Zero(d), c3 = hn::Zero(d);
        for (std::size_t j = 0; j < nv; j += W) {
            const auto xv = hn::LoadU(d, x + j);
            c0 = hn::MulAdd(hn::LoadU(d, r0 + j), xv, c0);
            c1 = hn::MulAdd(hn::LoadU(d, r1 + j), xv, c1);
            c2 = hn::MulAdd(hn::LoadU(d, r2 + j), xv, c2);
            c3 = hn::MulAdd(hn::LoadU(d, r3 + j), xv, c3);
        }
        if (nv < n) {
            const auto xv = hn::MaskedLoad(mt, d, x + nv);
            c0 = hn::MulAdd(hn::MaskedLoad(mt, d, r0 + nv), xv, c0);
            c1 = hn::MulAdd(hn::MaskedLoad(mt, d, r1 + nv), xv, c1);
            c2 = hn::MulAdd(hn::MaskedLoad(mt, d, r2 + nv), xv, c2);
            c3 = hn::MulAdd(hn::MaskedLoad(mt, d, r3 + nv), xv, c3);
        }
        y[i + 0] = hn::ReduceSum(d, c0);
        y[i + 1] = hn::ReduceSum(d, c1);
        y[i + 2] = hn::ReduceSum(d, c2);
        y[i + 3] = hn::ReduceSum(d, c3);
    }
    for (; i < m; ++i)                            // remaining rows (< 4)
        y[i] = reduce_dot<T>(A + i * lda, x, n);
}

/// The largest tile the scalable micro-kernel names: 16 rows (the tile16 sweep
/// arm of bench_blocking_ab, MTL5_GEMM_MR_OVERRIDE=16) by 3 vectors.
/// detail::gemm_blocked keeps batch's tile for anything larger.
inline constexpr std::size_t max_tile_rows = 16;
inline constexpr std::size_t max_tile_vectors = 3;

/// The GEMM micro-kernel on a scalable target (#427): detail::gemm_microkernel's
/// contract, for a tile of MR rows and NB vectors of the RUNNING machine's
/// width. C(i, j) += sum_{p < kc} Ap[p*MR + i] * Bp[p*NR + j] for i < MR and
/// j < NR = NB * Lanes(d); C is row-major with leading dimension ldc.
///
/// The C tile is MR x NB sizeless vectors, which cannot be an array, so it is
/// named locals c<i>_<j> (up to 16 x 3), each row guarded by `if constexpr (i < MR)`: a row
/// past MR is never touched, and the compiler drops it. detail::gemm_blocked
/// instantiates this per lane count (vla_tile<T, W>) and calls it only on a
/// thread whose Lanes(d) equals W, so NR here is the NR its packing used. The
/// vector length is per thread on Linux, so that is checked on the thread that
/// runs the tile, not the one that picked it.
template <typename T, std::size_t MR, std::size_t NB>
void gemm_microkernel(std::size_t kc, const T* Ap, const T* Bp, T* C, std::size_t ldc) {
    static_assert(MR >= 1 && MR <= max_tile_rows, "the scalable micro-kernel names up to 16 tile rows");
    static_assert(NB >= 1 && NB <= max_tile_vectors, "the scalable micro-kernel names up to 3 tile vectors per row");
    const hn::ScalableTag<T> d;
    const std::size_t W = hn::Lanes(d);
    const std::size_t NR = NB * W;

#define MTL5_SVE_ROW_DECL(i)                                                    \
    [[maybe_unused]] auto c##i##_0 = hn::Zero(d);                               \
    [[maybe_unused]] auto c##i##_1 = hn::Zero(d);                               \
    [[maybe_unused]] auto c##i##_2 = hn::Zero(d);
    MTL5_SVE_ROW_DECL(0) MTL5_SVE_ROW_DECL(1) MTL5_SVE_ROW_DECL(2) MTL5_SVE_ROW_DECL(3)
    MTL5_SVE_ROW_DECL(4) MTL5_SVE_ROW_DECL(5) MTL5_SVE_ROW_DECL(6) MTL5_SVE_ROW_DECL(7)
    MTL5_SVE_ROW_DECL(8) MTL5_SVE_ROW_DECL(9) MTL5_SVE_ROW_DECL(10) MTL5_SVE_ROW_DECL(11)
    MTL5_SVE_ROW_DECL(12) MTL5_SVE_ROW_DECL(13) MTL5_SVE_ROW_DECL(14) MTL5_SVE_ROW_DECL(15)
#undef MTL5_SVE_ROW_DECL

    for (std::size_t p = 0; p < kc; ++p) {
        const T* bp = Bp + p * NR;
        const auto b0 = hn::LoadU(d, bp);
        [[maybe_unused]] auto b1 = b0;
        [[maybe_unused]] auto b2 = b0;
        if constexpr (NB > 1) b1 = hn::LoadU(d, bp + W);
        if constexpr (NB > 2) b2 = hn::LoadU(d, bp + 2 * W);
        const T* ap = Ap + p * MR;
#define MTL5_SVE_ROW_FMA(i)                                                     \
        if constexpr ((i) < MR) {                                               \
            const auto a = hn::Set(d, ap[i]);                                   \
            c##i##_0 = hn::MulAdd(a, b0, c##i##_0);                             \
            if constexpr (NB > 1) c##i##_1 = hn::MulAdd(a, b1, c##i##_1);       \
            if constexpr (NB > 2) c##i##_2 = hn::MulAdd(a, b2, c##i##_2);       \
        }
        MTL5_SVE_ROW_FMA(0) MTL5_SVE_ROW_FMA(1) MTL5_SVE_ROW_FMA(2) MTL5_SVE_ROW_FMA(3)
        MTL5_SVE_ROW_FMA(4) MTL5_SVE_ROW_FMA(5) MTL5_SVE_ROW_FMA(6) MTL5_SVE_ROW_FMA(7)
        MTL5_SVE_ROW_FMA(8) MTL5_SVE_ROW_FMA(9) MTL5_SVE_ROW_FMA(10) MTL5_SVE_ROW_FMA(11)
        MTL5_SVE_ROW_FMA(12) MTL5_SVE_ROW_FMA(13) MTL5_SVE_ROW_FMA(14) MTL5_SVE_ROW_FMA(15)
#undef MTL5_SVE_ROW_FMA
    }

    // C += tile.
#define MTL5_SVE_ROW_FLUSH(i)                                                   \
    if constexpr ((i) < MR) {                                                   \
        T* cr = C + (i) * ldc;                                                  \
        hn::StoreU(hn::Add(hn::LoadU(d, cr), c##i##_0), d, cr);                 \
        if constexpr (NB > 1)                                                   \
            hn::StoreU(hn::Add(hn::LoadU(d, cr + W), c##i##_1), d, cr + W);     \
        if constexpr (NB > 2)                                                   \
            hn::StoreU(hn::Add(hn::LoadU(d, cr + 2 * W), c##i##_2), d, cr + 2 * W); \
    }
    MTL5_SVE_ROW_FLUSH(0) MTL5_SVE_ROW_FLUSH(1) MTL5_SVE_ROW_FLUSH(2) MTL5_SVE_ROW_FLUSH(3)
    MTL5_SVE_ROW_FLUSH(4) MTL5_SVE_ROW_FLUSH(5) MTL5_SVE_ROW_FLUSH(6) MTL5_SVE_ROW_FLUSH(7)
    MTL5_SVE_ROW_FLUSH(8) MTL5_SVE_ROW_FLUSH(9) MTL5_SVE_ROW_FLUSH(10) MTL5_SVE_ROW_FLUSH(11)
    MTL5_SVE_ROW_FLUSH(12) MTL5_SVE_ROW_FLUSH(13) MTL5_SVE_ROW_FLUSH(14) MTL5_SVE_ROW_FLUSH(15)
#undef MTL5_SVE_ROW_FLUSH
}

} // namespace mtl::simd::scalable

#endif // MTL5_SIMD_SCALABLE
