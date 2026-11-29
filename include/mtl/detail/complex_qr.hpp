#pragma once
// MTL5 -- the complex Schur form of a complex upper Hessenberg matrix (#650)
//
// complex_qr() is LAPACK zlahqr with wantt and wantz: the single-shift complex
// QR iteration on the whole of H, accumulating every transformation into Z.
// On return H is upper triangular, its diagonal holds the eigenvalues, and
// Z_in H_in Z_in^H = Z H Z^H. A complex matrix needs no 2x2 blocks: every
// eigenvalue is a 1x1 diagonal entry.
//
// The port keeps zlahqr's structure and constants:
//  * the Ahues & Kahan (1997) deflation test, with zlahqr's tst fallback;
//  * Wilkinson's shift, and exceptional shifts after 10 and 20 iterations
//    without a deflation (KEXSH = 10, DAT1 = 3/4);
//  * the search for two consecutive small subdiagonals, which starts the
//    bulge lower in the active block;
//  * the diagonal unitary scalings that keep every subdiagonal entry real, so
//    each 2-vector reflector has a real second component.
//
// Like francis_qr.hpp, it is generic in the real type R of std::complex<R>:
// it uses + - * /, comparisons, and abs and sqrt of R found by ADL. Complex
// division, modulus and square root are written here on the real and imaginary
// parts (ladiv, cmod, csqrt), because std::complex's own for a user-defined R
// are unspecified, and the naive division in some standard libraries
// overflows where Smith's algorithm does not.
//
// The Hessenberg reduction before it (householder_reflector) takes std::abs of
// a std::complex<R>. libc++ computes that with std::hypot, which has no
// overload for a user-defined R, so schur() of std::complex<R> compiles for
// such an R only with libstdc++, whose generic std::abs uses abs and sqrt of R.
#include <algorithm>
#include <complex>
#include <limits>
#include <stdexcept>
#include <string>
#include <mtl/mat/dense2D.hpp>
#include <mtl/detail/francis_qr.hpp>
#include <mtl/math/pow2_scaling.hpp>

namespace mtl::detail {

/// |re z| + |im z|: LAPACK's CABS1, the cheap norm zlahqr's tests use.
template <typename R>
R cabs1(const std::complex<R>& z) {
    using std::abs;
    return abs(z.real()) + abs(z.imag());
}

/// |z|, without overflow in the squares (dlapy2).
template <typename R>
R cmod(const std::complex<R>& z) {
    return lapy2(z.real(), z.imag());
}

/// sqrt(x^2 + y^2 + z^2) without overflow in the squares (dlapy3).
template <typename R>
R lapy3(R x, R y, R z) {
    using std::abs;
    using std::sqrt;
    const R xa = abs(x), ya = abs(y), za = abs(z);
    const R w = std::max(xa, std::max(ya, za));
    if (w == R(0)) return xa + ya + za;
    const R xs = xa / w, ys = ya / w, zs = za / w;
    return w * sqrt(xs * xs + ys * ys + zs * zs);
}

/// x / y by Smith's algorithm, which divides by the larger of y's parts and so
/// does not overflow in |y|^2 (zladiv). Its sums reach twice the larger part of
/// the numerator or the denominator: a + b e and c + d e with |e| <= 1. So x
/// and y are each scaled by 1/4 when a part is above max/4, and the quotient
/// by the net factor after; that last step overflows only when the quotient
/// does (review of #990).
template <typename R>
std::complex<R> ladiv(const std::complex<R>& x, const std::complex<R>& y) {
    using std::abs;
    R a = x.real(), b = x.imag(), c = y.real(), d = y.imag();
    const R big = std::numeric_limits<R>::max() / R(4);
    const R quarter(0.25), four(4);
    int net = 0;   // the quotient is scaled by 4^net
    if (abs(a) > big || abs(b) > big) { a = a * quarter; b = b * quarter; ++net; }
    if (abs(c) > big || abs(d) > big) { c = c * quarter; d = d * quarter; --net; }
    R re, im;
    if (!(abs(c) < abs(d))) {
        const R e = d / c, f = c + d * e;
        re = (a + b * e) / f;
        im = (b - a * e) / f;
    } else {
        const R e = c / d, f = d + c * e;
        re = (b + a * e) / f;
        im = (b * e - a) / f;
    }
    if (net > 0) { re = re * four; im = im * four; }
    else if (net < 0) { re = re * quarter; im = im * quarter; }
    return {re, im};
}

/// The principal square root of z: the root with a non-negative real part.
///
/// t = sqrt((|x| + |z|) / 2) is formed as sqrt(|x| + |z|) sqrt(1/2), so that
/// halving a subnormal |x| + |z| cannot round it to zero and leave t = 0 to
/// divide by (review of #990). Where |x| + |z| overflows, the halves are added
/// instead, which is safe there. A part above a quarter of the largest finite
/// value would overflow |z| itself, so z is then scaled by 1/4, exactly, and
/// the root by 2 (review of #992). That is one step, not a recursion: an
/// infinite part stays infinite under scaling, and gives a non-finite root.
template <typename R>
std::complex<R> csqrt(const std::complex<R>& z) {
    using std::abs;
    using std::sqrt;
    if (z.real() == R(0) && z.imag() == R(0)) return {R(0), z.imag()};
    const R half(0.5), quarter(0.25), two(2);
    const R big = std::numeric_limits<R>::max() * quarter;
    const bool large = abs(z.real()) > big || abs(z.imag()) > big;
    const R x = large ? R(z.real() * quarter) : z.real();
    const R y = large ? R(z.imag() * quarter) : z.imag();
    const R out = large ? two : R(1);
    const R r = lapy2(x, y), sum = abs(x) + r;
    const R t = (sum - sum == R(0)) ? R(sqrt(sum) * sqrt(half)) : R(sqrt(half * abs(x) + half * r));
    if (!(x < R(0))) return {t * out, (y / (R(2) * t)) * out};
    return {(abs(y) / (R(2) * t)) * out, (y < R(0) ? -t : t) * out};
}

/// zlarfg for n = 2: the reflector G = I - tau [1; v] [1; v]^H with
/// G^H [alpha; x] = [beta; 0], beta real. On return alpha is beta and x is v;
/// tau is returned. `safmin` > 0 enables LAPACK's rescaling of a beta below it
/// (zlarfg's safmin / eps); 0 disables it, for a type without such a minimum.
template <typename R>
std::complex<R> larfg2(std::complex<R>& alpha, std::complex<R>& x, const R& safmin) {
    using C = std::complex<R>;
    using std::abs;
    R xnorm = cmod(x);
    R alphr = alpha.real(), alphi = alpha.imag();
    if (xnorm == R(0) && alphi == R(0)) return C(R(0));
    R beta = -with_sign_of(lapy3(alphr, alphi, xnorm), alphr);
    int knt = 0;
    if (safmin > R(0) && abs(beta) < safmin) {
        // beta may be inaccurate: scale x and recompute (zlarfg).
        const R rsafmn = R(1) / safmin;
        do {
            ++knt;
            x = x * rsafmn;
            beta = beta * rsafmn;
            alphi = alphi * rsafmn;
            alphr = alphr * rsafmn;
        } while (abs(beta) < safmin && knt < 20);
        xnorm = cmod(x);
        beta = -with_sign_of(lapy3(alphr, alphi, xnorm), alphr);
    }
    const C tau((beta - alphr) / beta, -alphi / beta);
    x = x * ladiv(C(R(1)), C(alphr - beta, alphi));
    for (int j = 0; j < knt; ++j) beta = beta * safmin;
    alpha = C(beta);
    return tau;
}

template <typename R>
struct complex_qr_options {
    const char* who = "mtl::schur";
    R ulp{};           ///< machine epsilon of R (dlamch('P'))
    R smlnum{};        ///< safmin * (n / ulp), or 0 for a type without a safe minimum
    R larfg_safmin{};  ///< safmin / eps for larfg2's rescaling, or 0
};

/// zlahqr with wantt and wantz on the whole matrix: H upper Hessenberg on
/// entry, upper triangular on return, and every transformation applied to Z
/// from the right. Throws std::runtime_error if the iteration does not
/// converge in 30 max(10, n) iterations per eigenvalue, as zlahqr's info > 0.
template <typename R>
void complex_qr(mat::dense2D<std::complex<R>>& H, mat::dense2D<std::complex<R>>& Z,
                const complex_qr_options<R>& opt) {
    using C = std::complex<R>;
    using std::abs;
    using size_type = typename mat::dense2D<C>::size_type;
    const long n = static_cast<long>(H.num_rows());
    if (n <= 1) return;
    auto h = [&H](long i, long j) -> C& { return H(static_cast<size_type>(i), static_cast<size_type>(j)); };
    auto z = [&Z](long i, long j) -> C& { return Z(static_cast<size_type>(i), static_cast<size_type>(j)); };
    auto conj = [](const C& c) { return C(c.real(), -c.imag()); };
    auto is_real = [](const C& c) { return c.imag() == R(0); };
    const long ilo = 0, ihi = n - 1, i1 = 0, i2 = n - 1;   // wantt: the whole matrix
    const R ulp = opt.ulp, smlnum = opt.smlnum;
    const R half(0.5), dat1(0.75);
    constexpr long kexsh = 10;

    // Clear out the trash below the subdiagonal.
    for (long j = ilo; j <= ihi - 3; ++j) {
        h(j + 2, j) = C(R(0));
        h(j + 3, j) = C(R(0));
    }
    if (ilo <= ihi - 2) h(ihi, ihi - 2) = C(R(0));

    // Make every subdiagonal entry real by a diagonal unitary similarity.
    for (long i = ilo + 1; i <= ihi; ++i) {
        if (is_real(h(i, i - 1))) continue;
        // Divide by cabs1 first, against underflow in |h(i, i-1)| (zlahqr).
        C sc = h(i, i - 1) / cabs1(h(i, i - 1));
        sc = conj(sc) / cmod(sc);
        h(i, i - 1) = C(cmod(h(i, i - 1)));
        for (long j = i; j <= i2; ++j) h(i, j) = sc * h(i, j);
        for (long j = i1; j <= std::min(i2, i + 1); ++j) h(j, i) = conj(sc) * h(j, i);
        for (long j = 0; j < n; ++j) z(j, i) = conj(sc) * z(j, i);
    }

    const long itmax = 30 * std::max<long>(10, ihi - ilo + 1);
    long kdefl = 0;   // iterations since the last deflation
    long i = ihi;
    while (i >= ilo) {
        // Iterate on rows and columns l..i until a 1x1 block splits off at i.
        long l = ilo;
        bool converged = false;
        for (long its = 0; its <= itmax; ++its) {
            // Look for a single small subdiagonal entry.
            long k = i;
            for (; k > l; --k) {
                if (!(cabs1(h(k, k - 1)) > smlnum)) break;
                R tst = cabs1(h(k - 1, k - 1)) + cabs1(h(k, k));
                if (tst == R(0)) {
                    if (k - 2 >= ilo) tst = tst + abs(h(k - 1, k - 2).real());
                    if (k + 1 <= ihi) tst = tst + abs(h(k + 1, k).real());
                }
                // Ahues & Kahan's conservative criterion.
                if (!(abs(h(k, k - 1).real()) > ulp * tst)) {
                    const R s1 = cabs1(h(k, k - 1)), s2 = cabs1(h(k - 1, k));
                    const R ab = std::max(s1, s2), ba = std::min(s1, s2);
                    const R s3 = cabs1(h(k, k)), s4 = cabs1(C(h(k - 1, k - 1) - h(k, k)));
                    const R aa = std::max(s3, s4), bb = std::min(s3, s4);
                    const R s = aa + ab;
                    if (!(ba * (ab / s) > std::max(smlnum, ulp * (bb * (aa / s))))) break;
                }
            }
            l = k;
            if (l > ilo) h(l, l - 1) = C(R(0));   // negligible: the matrix splits
            if (l >= i) { converged = true; break; }
            ++kdefl;

            // The shift.
            C t;
            if (kdefl % (2 * kexsh) == 0) {
                t = C(dat1 * abs(h(i, i - 1).real())) + h(i, i);       // exceptional
            } else if (kdefl % kexsh == 0) {
                t = C(dat1 * abs(h(l + 1, l).real())) + h(l, l);       // exceptional
            } else {
                // Wilkinson's: the eigenvalue of the trailing 2x2 nearer h(i, i).
                t = h(i, i);
                const C u = csqrt(h(i - 1, i)) * csqrt(h(i, i - 1));
                R s = cabs1(u);
                if (!(s == R(0))) {
                    const C x = (h(i - 1, i - 1) - t) * half;
                    const R sx = cabs1(x);
                    s = std::max(s, sx);
                    const C xs = x / s, us = u / s;
                    C y = csqrt(C(xs * xs + us * us)) * s;
                    if (sx > R(0)) {
                        const C xn = x / sx;
                        if (xn.real() * y.real() + xn.imag() * y.imag() < R(0)) y = -y;
                    }
                    t = t - u * ladiv(u, C(x + y));
                }
            }

            // Look for two consecutive small subdiagonal entries: start the
            // step at row m where it would leave h(m, m-1) negligible.
            long m = i - 1;
            C v0, v1;
            for (; m > l; --m) {
                const C h11 = h(m, m), h22 = h(m + 1, m + 1);
                C h11s = h11 - t;
                R h21 = h(m + 1, m).real();
                const R s = cabs1(h11s) + abs(h21);
                h11s = h11s / s;
                h21 = h21 / s;
                v0 = h11s;
                v1 = C(h21);
                const R h10 = h(m, m - 1).real();
                if (!(abs(h10) * abs(h21) > ulp * (cabs1(h11s) * (cabs1(h11) + cabs1(h22))))) break;
            }
            if (m == l) {
                const C h11 = h(l, l);
                C h11s = h11 - t;
                R h21 = h(l + 1, l).real();
                const R s = cabs1(h11s) + abs(h21);
                v0 = h11s / s;
                v1 = C(h21 / s);
            }

            // The single-shift QR step: a bulge created at m and chased to i.
            for (long kk = m; kk <= i - 1; ++kk) {
                if (kk > m) {
                    v0 = h(kk, kk - 1);
                    v1 = h(kk + 1, kk - 1);
                }
                const C alpha0 = v0;   // the leading entry, before larfg2 replaces it by beta
                const C t1 = larfg2(v0, v1, opt.larfg_safmin);
                if (kk > m) {
                    h(kk, kk - 1) = v0;
                    h(kk + 1, kk - 1) = C(R(0));
                }
                const C v2 = v1;
                const R t2 = C(t1 * v2).real();   // real, since v1 was real before larfg2
                for (long j = kk; j <= i2; ++j) {
                    const C sum = conj(t1) * h(kk, j) + t2 * h(kk + 1, j);
                    h(kk, j) = h(kk, j) - sum;
                    h(kk + 1, j) = h(kk + 1, j) - sum * v2;
                }
                for (long j = i1; j <= std::min(kk + 2, i); ++j) {
                    const C sum = t1 * h(j, kk) + t2 * h(j, kk + 1);
                    h(j, kk) = h(j, kk) - sum;
                    h(j, kk + 1) = h(j, kk + 1) - sum * conj(v2);
                }
                for (long j = 0; j < n; ++j) {
                    const C sum = t1 * z(j, kk) + t2 * z(j, kk + 1);
                    z(j, kk) = z(j, kk) - sum;
                    z(j, kk + 1) = z(j, kk + 1) - sum * conj(v2);
                }
                if (kk == m && m > l) {
                    // Started below l: rescale so that h(m, m-1) stays real.
                    // zlahqr's phase is 1 - t1, which equals alpha / beta
                    // exactly; formed from t1 it can round to zero when alpha
                    // is tiny next to beta, and 0 / |0| is NaN (review of
                    // #990). alpha / beta keeps the phase, and a zero alpha
                    // has none to remove.
                    C temp(R(1));
                    if (!(v0.real() == R(0))) {
                        temp = alpha0 / v0.real();
                        const R mt = cmod(temp);
                        temp = (mt > R(0)) ? C(temp / mt) : C(R(1));
                    }
                    h(m + 1, m) = h(m + 1, m) * conj(temp);
                    if (m + 2 <= i) h(m + 2, m + 1) = h(m + 2, m + 1) * temp;
                    for (long j = m; j <= i; ++j) {
                        if (j == m + 1) continue;
                        for (long c = j + 1; c <= i2; ++c) h(j, c) = temp * h(j, c);
                        for (long r = i1; r < j; ++r) h(r, j) = conj(temp) * h(r, j);
                        for (long r = 0; r < n; ++r) z(r, j) = conj(temp) * z(r, j);
                    }
                }
            }

            // Make h(i, i-1) real again.
            C temp = h(i, i - 1);
            if (!is_real(temp)) {
                const R rtemp = cmod(temp);
                h(i, i - 1) = C(rtemp);
                temp = temp / rtemp;
                for (long c = i + 1; c <= i2; ++c) h(i, c) = conj(temp) * h(i, c);
                for (long r = i1; r < i; ++r) h(r, i) = temp * h(r, i);
                for (long r = 0; r < n; ++r) z(r, i) = temp * z(r, i);
            }
        }
        if (!converged)
            throw std::runtime_error(std::string(opt.who) + ": the QR iteration did not converge");
        kdefl = 0;
        i = l - 1;
    }
}

/// The options for R: the deflation floor and larfg2's rescaling use R's
/// numeric_limits minimum only when it is a safe minimum in LAPACK's sense,
/// below the epsilon, which excludes fixed point (as schur() does for reals).
template <typename R>
complex_qr_options<R> make_complex_qr_options(std::size_t n, const char* who) {
    complex_qr_options<R> opt;
    opt.who = who;
    opt.ulp = machine_epsilon<R>();
    opt.smlnum = R(0);
    opt.larfg_safmin = R(0);
    const R safmin = std::numeric_limits<R>::min();
    if (safmin > R(0) && safmin < opt.ulp) {
        const R floor = safmin * (R(double(n)) / opt.ulp);
        if (floor > R(0) && floor < opt.ulp) opt.smlnum = floor;
        const R ls = safmin / opt.ulp;
        if (ls > R(0) && ls < opt.ulp) opt.larfg_safmin = ls;
    }
    return opt;
}

/// Scale W by a power of two so that its largest real or imaginary part is in
/// [1/2, 1], as scale_to_unit_binade does for a real matrix; returns the
/// exponent k of the factor 2^-k applied. Exact in a binary floating-point R.
template <typename R>
int scale_to_unit_binade(mat::dense2D<std::complex<R>>& W) {
    using std::abs;
    using C = std::complex<R>;
    using size_type = typename mat::dense2D<C>::size_type;
    R amax(0);
    for (size_type i = 0; i < W.num_rows(); ++i)
        for (size_type j = 0; j < W.num_cols(); ++j) {
            const R a = std::max(abs(W(i, j).real()), abs(W(i, j).imag()));
            if (amax < a) amax = a;
        }
    if (!(amax > R(0))) return 0;
    const R half(0.5), one(1);
    if (!(amax < half) && !(amax > one)) return 0;
    const int e = math::pow2_scaling<R>::exponent(amax);
    const int k = (amax > one && math::pow2_scaling<R>::scale(amax, -e) == one) ? e : e + 1;
    for (size_type i = 0; i < W.num_rows(); ++i)
        for (size_type j = 0; j < W.num_cols(); ++j)
            W(i, j) = C(math::pow2_scaling<R>::scale(W(i, j).real(), -k),
                        math::pow2_scaling<R>::scale(W(i, j).imag(), -k));
    return k;
}

} // namespace mtl::detail
