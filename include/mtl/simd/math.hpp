#pragma once
// MTL5 -- vector math functions on batch<T> lanes (#654)
//
// exp(batch<T>) for float and double lanes: the exponential without a scalar
// std::exp per element, for kernels such as softmax. The downstream consumer
// is branes-ai/synapse, whose attention softmax spent about a third of its
// kernel time in scalar std::exp.
//
// ONE ALGORITHM ON EVERY BACKEND. exp() is written once, on batch operations
// and the internal lane operations of detail::batch_access, so the Highway
// build and the portable scalar build run the same sequence of operations on
// each lane. They agree bit for bit wherever both fuse fma; where a target has
// no hardware FMA (x86 before Haswell), Highway's fma is a multiply and an add,
// and the results can differ in the last bit. This is the position fma()
// itself takes. Each lane is computed independently of the others, so a
// result does not depend on its lane, on the batch width, or on how a range is
// split across threads or tiles.
//
// THE ALGORITHM is Cephes' expf / exp (Moshier):
//   1. Clamp x to [lo, hi], the range whose exponential is neither 0 nor
//      infinite; out-of-range lanes are replaced at the end.
//   2. k = round(x log2(e)), ties to even, and r = x - k ln2 by Cody-Waite,
//      with ln2 split into c1 + c2 so that k c1 is exact. |r| <= ln2 / 2.
//   3. e^r: float, a degree-7 polynomial, 1 + r + r^2 P(r), with P of degree 5;
//      double, the rational 1 + 2 r P(r^2) / (Q(r^2) - r P(r^2)).
//   4. 2^k as 2^k1 2^k2 with k1 = round(k / 2), each built from the exponent
//      bits, so that both are normal numbers over the whole range: 2^128 is
//      not a float and 2^-149 not a normal one. The product rounds once, in
//      the last multiplication, which also gives correctly rounded subnormal
//      scaling.
//
// ACCURACY, asserted by tests/unit/simd/test_exp.cpp against a reference in a
// wider type (double for float lanes, long double for double lanes), as the
// error in ULPs of the result (the subnormal spacing for a subnormal result):
//   float:  below 1.5 ULP over the finite range (largest measured 1.003);
//   double: below 2 ULP over the finite range (largest measured 1.66).
// The results are not correctly rounded.
//
// SPECIAL VALUES:
//   exp(+inf) = +inf, exp(-inf) = +0, exp(NaN) = NaN (the input NaN);
//   exp(x) = +inf for x > hi (overflow): 88.7228317 for float,
//            709.782712893384 for double, the largest x whose exponential
//            rounds below infinity;
//   exp(x) = +0 for x < lo (underflow): -103.972076 for float,
//            -745.133219101941 for double, the smallest x whose exponential
//            rounds to a nonzero subnormal; between lo and the normal range the
//            result is subnormal, not flushed.
// These hold in IEEE arithmetic. Under -ffast-math (-ffinite-math-only) the
// compiler may assume that no NaN or infinity occurs, and the NaN and
// overflow selects are then not guaranteed.

#include <cstddef>
#include <limits>
#include <type_traits>

#include <mtl/simd/batch.hpp>

namespace mtl::simd {

namespace detail {

template <typename T> struct exp_constants;

template <> struct exp_constants<float> {
    static constexpr float hi = 0x1.62e42ep+6f;     // 88.7228317: largest x with exp(x) < inf
    static constexpr float lo = -0x1.9fe368p+6f;    // -103.972076: smallest x with exp(x) > 0
    static constexpr float log2e = 1.44269504088896341f;
    static constexpr float c1 = 0.693359375f;       // ln2 = c1 + c2, c1 with 9 significant bits
    static constexpr float c2 = -2.12194440e-4f;
    // Cephes expf: e^r = 1 + r + r^2 (p0 r^5 + p1 r^4 + ... + p5), |r| <= ln2 / 2.
    static constexpr float p0 = 1.9875691500e-4f;
    static constexpr float p1 = 1.3981999507e-3f;
    static constexpr float p2 = 8.3334519073e-3f;
    static constexpr float p3 = 4.1665795894e-2f;
    static constexpr float p4 = 1.6666665459e-1f;
    static constexpr float p5 = 5.0000001201e-1f;
};

template <> struct exp_constants<double> {
    static constexpr double hi = 0x1.62e42fefa39efp+9;    // 709.782712893384
    static constexpr double lo = -0x1.74910d52d3051p+9;   // -745.133219101941
    static constexpr double log2e = 1.4426950408889634073599;
    static constexpr double c1 = 6.93145751953125e-1;     // ln2 = c1 + c2, c1 with 20 significant bits
    static constexpr double c2 = 1.42860682030941723212e-6;
    // Cephes exp: e^r = 1 + 2 r P(r^2) / (Q(r^2) - r P(r^2)).
    static constexpr double p0 = 1.26177193074810590878e-4;
    static constexpr double p1 = 3.02994407707441961300e-2;
    static constexpr double p2 = 9.99999999999999999910e-1;
    static constexpr double q0 = 3.00198505138664455042e-6;
    static constexpr double q1 = 2.52448340349684104192e-3;
    static constexpr double q2 = 2.27265548208155028766e-1;
    static constexpr double q3 = 2.00000000000000000009e0;
};

} // namespace detail

/// e^x lane by lane, for float and double lanes. See the header comment for
/// the algorithm, the accuracy and the special values.
template <typename T>
    requires(std::is_same_v<T, float> || std::is_same_v<T, double>)
batch<T> exp(batch<T> x) {
    using A = detail::batch_access;
    using K = detail::exp_constants<T>;
    using B = batch<T>;
    const B hi(K::hi), lo(K::lo);

    // 1. In range. A NaN lane's clamped value is the target's choice; that lane
    //    is replaced at the end, so it never reaches the result.
    const B xc = A::clamp_unordered(x, lo, hi);

    // 2. k and the reduced argument.
    const B k = A::round_nearest(xc * B(K::log2e));
    B r = fma(k, B(-K::c1), xc);
    r = fma(k, B(-K::c2), r);

    // 3. e^r.
    B p;
    if constexpr (std::is_same_v<T, float>) {
        B q = fma(B(K::p0), r, B(K::p1));
        q = fma(q, r, B(K::p2));
        q = fma(q, r, B(K::p3));
        q = fma(q, r, B(K::p4));
        q = fma(q, r, B(K::p5));
        p = fma(q, r * r, r) + B(T(1));
    } else {
        const B rr = r * r;
        const B px = r * fma(fma(B(K::p0), rr, B(K::p1)), rr, B(K::p2));
        const B qx = fma(fma(fma(B(K::q0), rr, B(K::q1)), rr, B(K::q2)), rr, B(K::q3));
        const B e = px / (qx - px);
        p = fma(B(T(2)), e, B(T(1)));
    }

    // 4. Scale by 2^k = 2^k1 2^k2, both normal.
    const B k1 = A::round_nearest(k * B(T(0.5)));
    const B k2 = k - k1;
    B y = (p * A::pow2(k1)) * A::pow2(k2);

    // Out of range and NaN.
    y = A::select_greater(x, hi, B(std::numeric_limits<T>::infinity()), y);
    y = A::select_less(x, lo, B(T(0)), y);
    return A::select_nan(x, x, y);
}

/// out[i] = e^x[i] for i < n, by exp(batch<T>). The last n mod W elements go
/// through a batch padded with zeros, so every element is computed by the same
/// per-lane algorithm, whatever its index. x and out may be the same array.
template <typename T>
    requires(std::is_same_v<T, float> || std::is_same_v<T, double>)
void exp(const T* x, T* out, std::size_t n) {
    constexpr std::size_t W = batch<T>::size;
    std::size_t i = 0;
    for (; i + W <= n; i += W) exp(batch<T>::load_unaligned(x + i)).store_unaligned(out + i);
    if (i < n) {
        T buf[W] = {};
        for (std::size_t j = 0; i + j < n; ++j) buf[j] = x[i + j];
        exp(batch<T>::load_unaligned(buf)).store_unaligned(buf);
        for (std::size_t j = 0; i + j < n; ++j) out[i + j] = buf[j];
    }
}

} // namespace mtl::simd
