#!/usr/bin/env python3
"""Generate the theta_m tables of include/mtl/operation/logm.hpp.

logm takes square roots of the triangular Schur factor T until X = T - I is
small, then evaluates the [m/m] Pade approximant r_m of log(1 + x) at X. Al-Mohy
& Higham (2012, Sec. 2) write its backward error as

    r_m(X) = log(I + X + dX),   dX = h_{2m+1}(X) = e^{r_m(X)} - I - X,

with h_{2m+1}(x) = sum_{k >= 2m+1} c_k x^k. For X with ||X|| (or alpha_p(X),
their refinement) at most theta,

    ||dX|| / ||X|| <= htilde(theta) / theta,   htilde(x) = sum_k |c_k| x^k,

and theta_m is the largest theta for which that bound is at most u. Their
Table 2.1 lists theta_m for m = 1..16 at u = 2^-53. This script solves the same
equation for any u = 2^-t, so logm can select the degree for float,
double-double, quad and the rest, as expm does (tools/expm_theta.py).

r_m is evaluated in partial fractions, r_m(x) = sum_j w_j x / (1 + x_j x) with
the m-point Gauss-Legendre nodes x_j and weights w_j on [0, 1] (Higham 2001).
The series of h is formed from that: x / (1 + a x) = sum_{k>=1} (-a)^{k-1} x^k,
then exp of a power series, to N terms. Every pole of r_m is at -1/x_j, of
modulus above 1, and exp is entire, so the series converges for |x| < 1 and the
truncation at N = 600 terms is far below u for theta <= 0.8.

The script checks itself on what is exact, and stops on a mismatch:
  * the Gauss-Legendre rule integrates x^k exactly on [0, 1] for k <= 2m - 1;
  * for m = 1, r_1(x) = 2x / (2 + x) and c_3 = -1/12 exactly, so
    theta_1 = (12 u)^(1/2).

Table 2.1 of the paper is printed alongside, for comparison only. Its values
are larger than this definition gives: theta_1 = 1.59e-5 there, where
c_3 = -1/12 gives (12 u)^(1/2) = 3.65e-8, and the summing variant with
theta^k gives 1.10e-5. The difference narrows with m (theta_16: 0.749 there,
0.735 here). logm uses the values of the stated definition. They are smaller,
so logm may take one more square root or a higher degree, and its backward
error stays within the bound the paper states.

Usage:
    python3 tools/logm_theta.py            # check, then print the C++ table
    python3 tools/logm_theta.py --check    # check only

Requires mpmath.
"""

import argparse
import sys

import mpmath as mp

MMAX = 16
# The cap, as a string: an mpf made here, before main() sets the working
# precision, would hold the binary64 value just above 0.9.
THETA_CAP = "0.9"
NTERMS = 600

TABLES = (
    (8, "bfloat16"),
    (11, "binary16"),
    (24, "binary32"),
    (53, "binary64"),
    (64, "x87 extended"),
    (106, "double-double"),
    (113, "binary128"),
    (212, "quad-double"),
    (237, "binary256"),
)

# Al-Mohy & Higham (2012), Table 2.1, u = 2^-53, as printed (three digits);
# printed for comparison, not checked against (see the module docstring).
PUBLISHED_DOUBLE = (
    1.59e-5, 2.31e-3, 1.94e-2, 6.21e-2, 1.28e-1, 2.06e-1, 2.88e-1, 3.67e-1,
    4.39e-1, 5.03e-1, 5.60e-1, 6.09e-1, 6.52e-1, 6.89e-1, 7.21e-1, 7.49e-1,
)


def gauss_legendre_01(m):
    """Nodes and weights of the m-point Gauss-Legendre rule on [0, 1]."""
    xs, ws = [], []
    for i in range(1, m + 1):
        x = mp.cos(mp.pi * (i - mp.mpf(1) / 4) / (m + mp.mpf(1) / 2))
        for _ in range(100):
            p0, p1 = mp.mpf(1), x
            for k in range(2, m + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = m * (x * p1 - p0) / (x * x - 1)
            dx = p1 / dp
            x -= dx
            if abs(dx) < mp.mpf(10) ** (-mp.mp.dps + 5):
                break
        p0, p1 = mp.mpf(1), x
        for k in range(2, m + 1):
            p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
        dp = m * (x * p1 - p0) / (x * x - 1)
        w = 2 / ((1 - x * x) * dp * dp)
        xs.append((x + 1) / 2)
        ws.append(w / 2)
    return xs, ws


def h_coefficients(m):
    """c_k of h_{2m+1}(x) = e^{r_m(x)} - 1 - x, k = 0..NTERMS-1."""
    xs, ws = gauss_legendre_01(m)
    r = [mp.mpf(0)] * NTERMS
    for x, w in zip(xs, ws):
        p = mp.mpf(1)
        for k in range(1, NTERMS):
            r[k] += w * p
            p *= -x
    # e = exp(r) by e' = r' e, r(0) = 0: k e_k = sum_{j=1}^{k} j r_j e_{k-j}.
    e = [mp.mpf(0)] * NTERMS
    e[0] = mp.mpf(1)
    for k in range(1, NTERMS):
        s = mp.mpf(0)
        for j in range(1, k + 1):
            s += j * r[j] * e[k - j]
        e[k] = s / k
    e[1] -= 1
    e[0] -= 1
    return e


def theta(coeffs, m, u):
    """Largest theta with sum_k |c_k| theta^(k-1) <= u."""
    ab = [abs(c) for c in coeffs]
    start = 2 * m + 1
    # Below 2m+1 the coefficients are zero up to rounding; guard it.
    for k in range(start):
        if ab[k] > mp.mpf(10) ** (-mp.mp.dps // 2):
            sys.exit(f"logm_theta: c_{k} of h_{2*m+1} is {ab[k]}, not zero")

    def f(t):
        return sum(ab[k] * t ** (k - 1) for k in range(start, NTERMS)) - u

    # Capped at THETA_CAP: Theorem 2.2 needs rho(r_m(X)) < pi, which the paper
    # shows holds for rho(X) < 0.91. For half and bfloat16 from m = 4 or 5,
    # and for float from m = 12, the equation would otherwise allow theta_m
    # beyond it.
    cap = mp.mpf(THETA_CAP)
    if f(cap) <= 0:
        return cap
    # Bisection to a RELATIVE width of 2^-120: an absolute one leaves the
    # smallest roots (theta_1 is 7e-36 at binary256) with only a few digits.
    lo, hi = mp.mpf(0), cap
    rel = mp.mpf(2) ** -120
    for _ in range(2000):
        if lo > 0 and hi - lo <= rel * lo:
            break
        mid = (lo + hi) / 2
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    return lo


def tables():
    out = {}
    coeffs = {m: h_coefficients(m) for m in range(1, MMAX + 1)}
    for t, _ in TABLES:
        u = mp.mpf(2) ** (-t)
        out[t] = [theta(coeffs[m], m, u) for m in range(1, MMAX + 1)]
    return out, coeffs[1]


def check(tabs, coeffs1):
    ok = True
    tol = mp.mpf(10) ** (-mp.mp.dps + 20)
    for m in range(1, MMAX + 1):
        xs, ws = gauss_legendre_01(m)
        for k in range(2 * m):
            q = sum(w * x ** k for x, w in zip(xs, ws))
            if abs(q - mp.mpf(1) / (k + 1)) > tol:
                print(f"Gauss-Legendre m = {m}: x^{k} integrates to {q}", file=sys.stderr)
                ok = False
    if abs(coeffs1[3] + mp.mpf(1) / 12) > tol:
        print(f"c_3 for m = 1 is {coeffs1[3]}, not -1/12", file=sys.stderr)
        ok = False
    # The higher terms of the series move theta_1 by a relative O(theta_1).
    want = mp.sqrt(12 * mp.mpf(2) ** -53)
    if abs(tabs[53][0] / want - 1) > mp.mpf(10) ** -6:
        print(f"theta_1 is {tabs[53][0]}, not (12 u)^(1/2) = {want}", file=sys.stderr)
        ok = False
    print("m   theta_m (u = 2^-53)   Table 2.1", file=sys.stderr)
    for m, pub in enumerate(PUBLISHED_DOUBLE, start=1):
        print(f"{m:2d}  {mp.nstr(tabs[53][m - 1], 6):>12}   {pub:g}", file=sys.stderr)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    mp.mp.dps = 100
    tabs, c1 = tables()
    if not check(tabs, c1):
        sys.exit("logm_theta: a self-check failed")
    print("logm_theta: self-checks passed", file=sys.stderr)
    if args.check:
        return
    for t, name in TABLES:
        # Rounded toward zero, so a theta never exceeds the true bound.
        vals = []
        for v in tabs[t]:
            d = float(v)
            if d > v:
                import math
                d = math.nextafter(d, 0.0)
            vals.append(f"{d:.16e}")
        print(f"    {{{t:3d}, {{{', '.join(vals)}}}}},  // {name}")


if __name__ == "__main__":
    main()
