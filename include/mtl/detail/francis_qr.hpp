#pragma once
// MTL5 -- Francis implicit double-shift QR on an upper Hessenberg matrix, shared
// by eigenvalue() (eigenvalues only, EISPACK hqr) and schur() (the real Schur
// form T and its Schur vectors Z, EISPACK hqr2 with LAPACK's dlanv2 for the 2x2
// blocks). Generic in the element type: it uses + - * /, comparisons, and abs
// and sqrt found by ADL, so posits, cfloats, LNS and double-double run it as
// they are. Real element types only.
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <mtl/vec/dense_vector.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/detail/matrix_checks.hpp>
#include <mtl/math/pow2_scaling.hpp>
#include <mtl/detail/unit_roundoff.hpp>

namespace mtl::detail {

/// The k that brings max(|x|, |y|) to [1, 2) as x 2^k and y 2^k; 0 when both
/// are zero or one is not finite. A length formed from the scaled pair is near
/// 1, where a tapered type (posit, takum) has the most bits and a fixed-point
/// one has enough. A ratio of a tiny x or y to a tiny length carries the few
/// bits those types have there, and a rotation made from such ratios is not
/// orthogonal. In a binary floating-point type the scaling is exact, and only
/// prevents underflow and overflow.
template <typename T>
int unit_binade_shift(const T& x, const T& y) {
    using std::abs;
    const T xa = abs(x), ya = abs(y);
    const T m = xa < ya ? ya : xa;
    if (!(m > T(0)) || !(m - m == T(0))) return 0;
    return -math::pow2_scaling<T>::exponent(m);
}

/// sqrt(x^2 + y^2) without avoidable overflow or underflow. This is LAPACK's
/// dlapy2: "la" marks a LAPACK auxiliary routine, "py" Pythagoras, and "2" the
/// two arguments (dlapy3 takes three). std::hypot computes the same thing but
/// only for the built-in floating-point types, so this generic version is
/// used for user-defined types too.
template <typename T>
T lapy2(T x, T y) {
    using std::abs;
    using std::sqrt;
    const T xa = abs(x), ya = abs(y);
    const T w = xa < ya ? ya : xa;
    const T z = xa < ya ? xa : ya;
    if (z == T(0) || !(w == w)) return w;
    const T q = z / w;
    return w * sqrt(T(1) + q * q);
}

/// |a| with the sign of b, where b == 0 counts as positive. This is Fortran's
/// intrinsic SIGN(a, b), which the EISPACK and LAPACK code ported here uses.
/// It is not std::copysign. That function exists only for the built-in
/// floating-point types, and it gives -0.0 its negative sign: copysign(1, -0.0)
/// is -1, while with_sign_of(1, -0.0) is 1. eigenvalue() has always treated
/// zero as positive, and keeping that keeps its results bit-identical.
template <typename T>
T with_sign_of(T a, T b) {
    using std::abs;
    return (b >= T(0)) ? abs(a) : -abs(a);
}

/// The Schur factorization of a real 2x2 block in standard form,
///
///   [a b]   [cs -sn] [aa bb] [ cs sn]
///   [c d] = [sn  cs] [cc dd] [-sn cs]
///
/// where cs and sn are the cosine and sine of a plane rotation. On return
/// (a, b, c, d) holds (aa, bb, cc, dd), in one of two forms:
///
/// - cc == 0: the block is upper triangular, and its real eigenvalues are
///   aa and dd.
/// - aa == dd and bb*cc < 0: the eigenvalues are the complex pair
///   aa +- i sqrt(-bb*cc).
///
/// That is the form LAPACK's gees returns for each 2x2 block, and the form
/// Higham's real square root (sqrtm) relies on.
///
/// The eigenvalues are returned as roots of the block's characteristic
/// polynomial, under LAPACK's names: rt1r and rt1i are the real and imaginary
/// parts of root 1, and rt2r and rt2i those of root 2. For a complex pair,
/// rt1i > 0 and rt2i = -rt1i.
///
/// **Name and origin.** This is a port of LAPACK's dlanv2. In LAPACK's naming,
/// the first letter is the arithmetic: s for float, d for double, and c or z
/// for the complex types. "la" marks an auxiliary routine. LAPACK does not
/// expand the remaining letters; the routine handles the nonsymmetric 2x2
/// case. Here the arithmetic is the template parameter T instead of a letter,
/// so the routine is named lanv2: lanv2<float> is slanv2, lanv2<double> is
/// dlanv2, and lanv2<posit<32,2>> is the same algorithm in posit arithmetic.
/// The local names follow dlanv2 so the two can be compared line by line.
/// They are explained where they are defined.
///
/// Two changes from dlanv2. Fortran's SIGN is with_sign_of(). And each rotation
/// is normalized from a pair scaled by an exact power of two to max in [1, 2),
/// where dlanv2 rescales only near underflow and overflow. In a binary
/// floating-point type that changes no result, and in a tapered or
/// fixed-point one it keeps the rotation orthogonal (see unit_binade_shift()).
///
/// `eps` is the machine epsilon of T (dlanv2's EPS, from dlamch('P')).
template <typename T>
void lanv2(T& a, T& b, T& c, T& d, T& rt1r, T& rt1i, T& rt2r, T& rt2i,
           T& cs, T& sn, const T& eps) {
    using std::abs;
    using std::sqrt;
    using scaling = math::pow2_scaling<T>;
    // multpl: dlanv2's MULTPL, the multiple of eps below which the
    // discriminant is treated as zero.
    const T zero(0), one(1), half(0.5), multpl(4);
    if (c == zero) {
        cs = one; sn = zero;
    } else if (b == zero) {
        // Swap rows and columns.
        cs = zero; sn = one;
        const T temp = d;
        d = a; a = temp;
        b = -c; c = zero;
    } else if ((a - d) == zero && with_sign_of(one, b) != with_sign_of(one, c)) {
        cs = one; sn = zero;
    } else {
        T temp = a - d;
        T p = half * temp;
        // b*c enters only as (bcmax / scale) * bcmis, so it is never formed
        // unscaled and cannot overflow. bcmax = max(|b|, |c|), and bcmis
        // (read as "min with sign") is min(|b|, |c|) carrying the sign of b*c.
        const T bcmax = abs(b) < abs(c) ? abs(c) : abs(b);
        const T bcmis = (abs(b) < abs(c) ? abs(b) : abs(c)) * with_sign_of(one, b) * with_sign_of(one, c);
        T scale = abs(p) < bcmax ? bcmax : abs(p);
        T z = (p / scale) * p + (bcmax / scale) * bcmis;
        if (z >= multpl * eps) {
            // Real eigenvalues: compute a and d.
            z = p + with_sign_of(sqrt(scale) * sqrt(z), p);
            a = d + z;
            d = d - (bcmax / z) * bcmis;
            const int shift = unit_binade_shift(c, z);
            const T cu = scaling::scale(c, shift), zu = scaling::scale(z, shift);
            const T tau = lapy2(cu, zu);
            cs = zu / tau;
            sn = cu / tau;
            b = b - c;
            c = zero;
        } else {
            // Complex eigenvalues, or real (almost) equal ones: make the
            // diagonal elements equal.
            T sigma = b + c;
            const int shift = unit_binade_shift(sigma, temp);
            sigma = scaling::scale(sigma, shift);
            temp = scaling::scale(temp, shift);
            p = half * temp;
            const T tau = lapy2(sigma, temp);
            cs = sqrt(half * (one + abs(sigma) / tau));
            sn = -(p / (tau * cs)) * with_sign_of(one, sigma);

            // [aa bb; cc dd] = [a b; c d] [cs -sn; sn cs]
            const T aa =  a * cs + b * sn;
            const T bb = -a * sn + b * cs;
            const T cc =  c * cs + d * sn;
            const T dd = -c * sn + d * cs;
            // [a b; c d] = [cs sn; -sn cs] [aa bb; cc dd]
            a =  aa * cs + cc * sn;
            b =  bb * cs + dd * sn;
            c = -aa * sn + cc * cs;
            d = -bb * sn + dd * cs;

            temp = half * (a + d);
            a = temp;
            d = temp;
            if (c != zero) {
                if (b != zero) {
                    if (with_sign_of(one, b) == with_sign_of(one, c)) {
                        // Real eigenvalues: reduce to upper triangular form.
                        const T sab = sqrt(abs(b));   // sab = sqrt of absolute b
                        const T sac = sqrt(abs(c));   // sac = sqrt of absolute c
                        p = with_sign_of(sab * sac, c);
                        // The second rotation's pair, scaled by an even power
                        // of two, so that its square roots scale exactly too.
                        const int even = 2 * (unit_binade_shift(b, c) / 2);
                        const T bu = scaling::scale(b, even), cu = scaling::scale(c, even);
                        const T tau1 = one / sqrt(abs(bu + cu));
                        a = temp + p;
                        d = temp - p;
                        b = b - c;
                        c = zero;
                        // (cs1, sn1): cosine and sine of a second rotation,
                        // the one that makes this block upper triangular. It
                        // is folded into the first, (cs, sn), so the caller
                        // applies a single rotation.
                        const T cs1 = sqrt(abs(bu)) * tau1;
                        const T sn1 = sqrt(abs(cu)) * tau1;
                        temp = cs * cs1 - sn * sn1;
                        sn = cs * sn1 + sn * cs1;
                        cs = temp;
                    }
                } else {
                    b = -c;
                    c = zero;
                    temp = cs;
                    cs = -sn;
                    sn = temp;
                }
            }
        }
    }
    rt1r = a;
    rt2r = d;
    if (c == zero) {
        rt1i = zero;
        rt2i = zero;
    } else {
        rt1i = sqrt(abs(b)) * sqrt(abs(c));
        rt2i = -rt1i;
    }
}

/// What francis_qr() computes.
enum class francis_output {
    eigenvalues,    ///< eigenvalues only (EISPACK hqr); H is left as working storage
    schur_form      ///< the real Schur form T, and its Schur vectors when asked (EISPACK hqr2)
};

/// Options for francis_qr(). deflation_floor is used only for
/// francis_output::schur_form.
template <typename T>
struct francis_options {
    T tol{};                    ///< relative deflation tolerance
    int max_its = 100;          ///< sweeps per eigenvalue before giving up
    T deflation_floor{};        ///< absolute floor for a negligible subdiagonal
    T eps{};                    ///< machine epsilon: lanv2(), and the last deflation test
    std::string_view who = "mtl::eigenvalue";  ///< prefix of the error message
};

/// Francis implicit double-shift QR on the upper Hessenberg H (EISPACK hqr /
/// hqr2). Fills wr, wi (size n) with the eigenvalues.
///
/// francis_output::eigenvalues: eigenvalues only. Each sweep touches only the active block,
/// and H is left as working storage. This is the loop eigenvalue() has always
/// run, operation for operation.
///
/// francis_output::schur_form: H is reduced to the real Schur form T. Every transformation
/// is applied to the whole of T and, when Z != nullptr, accumulated into Z's
/// columns, so A = Z T Z^T holds for the Z and H that came in as A = Z H Z^T.
/// Each 2x2 block is put into standard form by lanv2(), the exceptional shift is
/// added back to the diagonal as each block converges, and an exceptional
/// shift is taken every ten sweeps. Entries below the subdiagonal are left for
/// the caller to clear.
///
/// Throws std::runtime_error when an eigenvalue takes more than max_its sweeps
/// and no subdiagonal entry of its block is negligible even against the largest
/// entry of H.
template <francis_output Output, typename T>
void francis_qr(mat::dense2D<T>& H, mat::dense2D<T>* Z,
                vec::dense_vector<T>& wr, vec::dense_vector<T>& wi,
                const francis_options<T>& opt) {
    constexpr bool want_schur = Output == francis_output::schur_form;
    using size_type = typename mat::dense2D<T>::size_type;
    using std::abs;
    using std::sqrt;
    using idx = long long;
    using value_type = T;
    const size_type n = H.num_rows();
    const idx last = static_cast<idx>(n) - 1;
    const value_type tol = opt.tol;
    const int max_its = opt.max_its;
    wr = vec::dense_vector<value_type>(n, value_type(0));
    wi = vec::dense_vector<value_type>(n, value_type(0));
    if (n == 0) return;

    // Rotation [cs sn; -sn cs] of rows/columns k, k+1 that lanv2 computed for
    // the block at k: the rest of T, then Z.
    auto rotate_block = [&](idx k, value_type cs, value_type sn) {
        for (idx j = k + 2; j <= last; ++j) {
            const value_type x = H(k, j), y = H(k + 1, j);
            H(k, j)     = cs * x + sn * y;
            H(k + 1, j) = cs * y - sn * x;
        }
        for (idx i = 0; i < k; ++i) {
            const value_type x = H(i, k), y = H(i, k + 1);
            H(i, k)     = cs * x + sn * y;
            H(i, k + 1) = cs * y - sn * x;
        }
        if (Z != nullptr)
            for (size_type i = 0; i < n; ++i) {
                const value_type x = (*Z)(i, k), y = (*Z)(i, k + 1);
                (*Z)(i, k)     = cs * x + sn * y;
                (*Z)(i, k + 1) = cs * y - sn * x;
            }
    };

    // Norm of the Hessenberg matrix (fallback scale for the deflation test),
    // and its largest entry (scale of the last deflation test, before giving up).
    value_type anorm = value_type(0), hmax = value_type(0);
    for (size_type i = 0; i < n; ++i)
        for (size_type j = (i >= 1 ? i - 1 : size_type(0)); j < n; ++j)
        {
            const value_type h = abs(H(i, j));
            anorm += h;
            if (hmax < h) hmax = h;
        }

    idx nn = last;                     // bottom index of the active block
    value_type t = value_type(0);      // accumulated exceptional shift

    while (nn >= 0) {
        int its = 0;
        idx l;
        do {
            // Look for a single small subdiagonal element: small against its
            // diagonal neighbours, which keeps the accuracy of a graded
            // matrix's small eigenvalues.
            for (l = nn; l >= 1; --l) {
                value_type s = abs(H(l - 1, l - 1)) + abs(H(l, l));
                if (s == value_type(0)) s = anorm;
                if constexpr (want_schur) {
                    const value_type h = abs(H(l, l - 1));
                    if (h <= tol * s || h <= opt.deflation_floor) { H(l, l - 1) = value_type(0); break; }
                } else {
                    if (abs(H(l, l - 1)) <= tol * s) { H(l, l - 1) = value_type(0); break; }
                }
            }
            if (l < 0) l = 0;

            // In a type whose range is not much wider than 1/eps, rounding can
            // keep an entry between tiny diagonal ones above that for ever. So
            // where the iteration would give up, an entry below
            // eps max |h_ij| is taken too, which leaves the backward error at
            // the level of one rounding, and the count starts again. eps, not
            // tol: a caller's tol can be much larger. A block that the test
            // above has isolated is solved as it is. An entry that is zero
            // already gets here only beside a NaN: taking it would restart the
            // count for ever.
            if (its == max_its && l < nn - 1) {
                const value_type floor = opt.eps * hmax;
                for (idx k = nn; k > l; --k)
                    if (H(k, k - 1) != value_type(0) && abs(H(k, k - 1)) <= floor) {
                        H(k, k - 1) = value_type(0);
                        l = k;
                        its = 0;
                        break;
                    }
            }

            value_type x = H(nn, nn);
            if (l == nn) {
                // One real root.
                wr[static_cast<size_type>(nn)] = x + t;
                wi[static_cast<size_type>(nn)] = value_type(0);
                if constexpr (want_schur) H(nn, nn) = x + t;
                nn -= 1;
            } else {
                value_type y = H(nn - 1, nn - 1);
                value_type w = H(nn, nn - 1) * H(nn - 1, nn);
                if (l == nn - 1) {
                    if constexpr (want_schur) {
                        // Two roots: restore the shift, then put the block in
                        // standard form and carry its rotation through T and Z.
                        const idx k = nn - 1;
                        H(nn, nn) = x + t;
                        H(k, k)   = y + t;
                        value_type cs, sn, rt1r, rt1i, rt2r, rt2i;
                        lanv2(H(k, k), H(k, nn), H(nn, k), H(nn, nn),
                              rt1r, rt1i, rt2r, rt2i, cs, sn, opt.eps);
                        rotate_block(k, cs, sn);
                        wr[static_cast<size_type>(k)]  = rt1r;
                        wi[static_cast<size_type>(k)]  = rt1i;
                        wr[static_cast<size_type>(nn)] = rt2r;
                        wi[static_cast<size_type>(nn)] = rt2i;
                    } else {
                        // Two roots: eigenvalues of the trailing 2x2 block.
                        value_type p = value_type(0.5) * (y - x);
                        value_type q = p * p + w;
                        value_type z = sqrt(abs(q));
                        x += t;
                        if (q >= value_type(0)) {
                            z = p + with_sign_of(z, p);
                            wr[static_cast<size_type>(nn - 1)] = wr[static_cast<size_type>(nn)] = x + z;
                            if (z != value_type(0)) wr[static_cast<size_type>(nn)] = x - w / z;
                            wi[static_cast<size_type>(nn - 1)] = wi[static_cast<size_type>(nn)] = value_type(0);
                        } else {
                            wr[static_cast<size_type>(nn - 1)] = wr[static_cast<size_type>(nn)] = x + p;
                            wi[static_cast<size_type>(nn)]     = z;
                            wi[static_cast<size_type>(nn - 1)] = -z;
                        }
                    }
                    nn -= 2;
                } else {
                    // No root yet: perform a Francis double-shift QR sweep.
                    if (its == max_its)
                        throw std::runtime_error(
                            std::string(opt.who) + ": QR iteration failed to converge");
                    value_type p = value_type(0), q = value_type(0), r = value_type(0);
                    value_type z = value_type(0);
                    bool exceptional;
                    if constexpr (want_schur) exceptional = its > 0 && its % 10 == 0;
                    else                 exceptional = its == 10 || its == 20;
                    if (exceptional) {
                        // Exceptional (ad-hoc Wilkinson) shift to break stagnation.
                        t += x;
                        for (idx i = 0; i <= nn; ++i) H(i, i) -= x;
                        value_type s = abs(H(nn, nn - 1)) + abs(H(nn - 1, nn - 2));
                        y = x = value_type(0.75) * s;
                        w = value_type(-0.4375) * s * s;
                    }
                    ++its;

                    // Look for two consecutive small subdiagonal elements.
                    idx m;
                    for (m = nn - 2; m >= l; --m) {
                        z = H(m, m);
                        r = x - z;
                        value_type s = y - z;
                        p = (r * s - w) / H(m + 1, m) + H(m, m + 1);
                        q = H(m + 1, m + 1) - z - r - s;
                        r = H(m + 2, m + 1);
                        s = abs(p) + abs(q) + abs(r);
                        p /= s; q /= s; r /= s;
                        if (m == l) break;
                        value_type u = abs(H(m, m - 1)) * (abs(q) + abs(r));
                        value_type v = abs(p) * (abs(H(m - 1, m - 1)) + abs(z) + abs(H(m + 1, m + 1)));
                        if (u <= tol * v) break;
                    }

                    for (idx i = m + 2; i <= nn; ++i) {
                        H(i, i - 2) = value_type(0);
                        if (i != m + 2) H(i, i - 3) = value_type(0);
                    }

                    // The Schur form updates the whole of T; eigenvalues alone
                    // need only the active block l..nn.
                    const idx jlast  = want_schur ? last : nn;
                    const idx ifirst = want_schur ? idx(0) : l;

                    // Chase the bulge with Householder(3)/(2) transforms.
                    for (idx k = m; k <= nn - 1; ++k) {
                        if (k != m) {
                            p = H(k, k - 1);
                            q = H(k + 1, k - 1);
                            r = value_type(0);
                            if (k != nn - 1) r = H(k + 2, k - 1);
                            x = abs(p) + abs(q) + abs(r);
                            if (x != value_type(0)) { p /= x; q /= x; r /= x; }
                        }
                        value_type s = with_sign_of(sqrt(p * p + q * q + r * r), p);
                        if (s != value_type(0)) {
                            if (k == m) {
                                if (l != m) H(k, k - 1) = -H(k, k - 1);
                            } else {
                                H(k, k - 1) = -s * x;
                            }
                            p += s;
                            x = p / s; y = q / s; z = r / s;
                            q /= p; r /= p;
                            // Row transformation.
                            for (idx j = k; j <= jlast; ++j) {
                                p = H(k, j) + q * H(k + 1, j);
                                if (k != nn - 1) {
                                    p += r * H(k + 2, j);
                                    H(k + 2, j) -= p * z;
                                }
                                H(k + 1, j) -= p * y;
                                H(k, j)     -= p * x;
                            }
                            idx mmin = (nn < k + 3) ? nn : k + 3;
                            // Column transformation.
                            for (idx i = ifirst; i <= mmin; ++i) {
                                p = x * H(i, k) + y * H(i, k + 1);
                                if (k != nn - 1) {
                                    p += z * H(i, k + 2);
                                    H(i, k + 2) -= p * r;
                                }
                                H(i, k + 1) -= p * q;
                                H(i, k)     -= p;
                            }
                            // Accumulate the transformation into Z.
                            if constexpr (want_schur) {
                                if (Z != nullptr)
                                    for (size_type i = 0; i < n; ++i) {
                                        p = x * (*Z)(i, k) + y * (*Z)(i, k + 1);
                                        if (k != nn - 1) {
                                            p += z * (*Z)(i, k + 2);
                                            (*Z)(i, k + 2) -= p * r;
                                        }
                                        (*Z)(i, k + 1) -= p * q;
                                        (*Z)(i, k)     -= p;
                                    }
                            }
                        }
                    }
                }
            }
        } while (l < nn - 1);
    }
}

/// Scales W by a power of two so max |w_ij| lies in [1/2, 1], and returns the
/// exponent k that undoes it: W_in = W_out * 2^k (0 if W is zero or already in
/// range). The Francis iteration forms products of two entries, which overflow
/// or underflow for an IEEE matrix with entries near 1e200 or 1e-200; scaled,
/// they cannot, and in a binary floating-point type the scaling is exact. For a
/// posit, whose precision is greatest near 1, it also keeps the deflation test
/// reachable. schur() has scaled this way since #650; eigenvalue() and eigen()
/// do too since #853.
///
/// The exponent, not the factor 2^k, is returned, and the entries are scaled by
/// math::pow2_scaling: for a 1x1 [max()] the factor 2^1024 overflows, and for
/// [denorm_min()] the factor 2^1075 does (#853 review). k is the power of two
/// the earlier halve-or-double loop reached, so results are unchanged.
template <typename T>
int scale_to_unit_binade(mat::dense2D<T>& W) {
    using std::abs;
    using size_type = typename mat::dense2D<T>::size_type;
    T amax = T(0);
    for (size_type i = 0; i < W.num_rows(); ++i)
        for (size_type j = 0; j < W.num_cols(); ++j)
            if (amax < abs(W(i, j))) amax = abs(W(i, j));
    if (!(amax > T(0))) return 0;
    const T half(0.5), one(1);
    if (!(amax < half) && !(amax > one)) return 0;
    const int e = math::pow2_scaling<T>::exponent(amax);   // 2^e <= amax < 2^(e+1)
    // Above 1: the smallest k with amax 2^-k <= 1. Below 1/2: the k with
    // amax 2^-k in [1/2, 1).
    const int k = (amax > one && math::pow2_scaling<T>::scale(amax, -e) == one) ? e : e + 1;
    for (size_type i = 0; i < W.num_rows(); ++i)
        for (size_type j = 0; j < W.num_cols(); ++j)
            W(i, j) = math::pow2_scaling<T>::scale(W(i, j), -k);
    return k;
}

} // namespace mtl::detail
