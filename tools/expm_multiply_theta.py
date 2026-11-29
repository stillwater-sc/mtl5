#!/usr/bin/env python3
"""Generate the theta_m tables of include/mtl/operation/expm_multiply.hpp.

expm_multiply computes e^{tA} B as (T_m(t A / s))^s B, T_m the degree-m Taylor
polynomial of exp, without forming e^{tA} (Al-Mohy & Higham 2011). Its backward
error (their Sec. 3) is T_m(X)^s = e^{s X + s h_{m+1}(X)} with

    h_{m+1}(x) = log(e^{-x} T_m(x)) = sum_{k >= m+1} c_k x^k,

and for alpha_p(X) <= theta the relative backward error is at most
htilde(theta) / theta, htilde(x) = sum_k |c_k| x^k. theta_m is the largest
theta with that bound at most u; their Table A.3 is for u = 2^-53 and 2^-24.
This script solves it for every u = 2^-t in TABLES.

The series of g(x) = e^{-x} T_m(x) is exact: g_0 = 1, g_k = 0 for 1 <= k <= m,
and for k > m

    g_k = (-1)^k / k! * sum_{j=0}^{m} (-1)^j C(k, j) = (-1)^(k+m) C(k-1, m) / k!.

log g follows from (log g)' = g' / g: k l_k = k g_k - sum_{j=1}^{k-1} j l_j g_{k-j}.
T_m's zeros lie near the scaled Szego curve, far outside |x| <= theta_m, so
NTERMS terms are ample; the script checks that the last terms it sums are
negligible.

Self-checks, exact to leading order:
  * m = 1: h_2(x) = -x^2/2 + ..., so theta_1 = 2u (1 + O(u));
  * m = 2: h_3(x) = -x^3/6 + ..., so theta_2 = (6 u)^(1/2) (1 + O(theta)).

Usage:
    python3 tools/expm_multiply_theta.py            # check, then print the table
    python3 tools/expm_multiply_theta.py --check    # check only

Requires mpmath.
"""

import argparse
import math
import sys

import mpmath as mp

MMAX = 55
NTERMS = 700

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


def log_series(m):
    """|c_k| of h_{m+1}(x) = log(e^{-x} T_m(x)), k = 0..NTERMS-1."""
    g = [mp.mpf(0)] * NTERMS
    g[0] = mp.mpf(1)
    for k in range(m + 1, NTERMS):
        g[k] = (-1) ** (k + m) * mp.binomial(k - 1, m) / mp.factorial(k)
    l = [mp.mpf(0)] * NTERMS
    for k in range(1, NTERMS):
        s = k * g[k]
        # g_{k-j} is zero for 1 <= k-j <= m, so j runs over k-j = 0 or k-j > m.
        for j in range(1, k - m):
            s -= j * l[j] * g[k - j]
        l[k] = s / k
    return [abs(c) for c in l]


def theta(ab, m, u):
    start = m + 1
    for k in range(1, start):
        if ab[k] > mp.mpf(10) ** (-mp.mp.dps // 2):
            sys.exit(f"expm_multiply_theta: c_{k} of h_{m+1} is {ab[k]}, not zero")

    def f(t):
        return sum(ab[k] * t ** (k - 1) for k in range(start, NTERMS)) - u

    lo, hi = mp.mpf(0), mp.mpf(64)
    while f(hi) <= 0:
        hi *= 2
    # To a relative resolution: theta_1 is about 2u, far below hi.
    for _ in range(2000):
        if hi - lo <= hi * mp.mpf(10) ** -30:
            break
        mid = (lo + hi) / 2
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    # The tail: the last 20 terms at theta must be negligible against u.
    tail = sum(ab[k] * lo ** (k - 1) for k in range(NTERMS - 20, NTERMS))
    if tail > u * mp.mpf(10) ** -10:
        sys.exit(f"expm_multiply_theta: m = {m}: the series tail {tail} is not negligible")
    return lo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    mp.mp.dps = 60
    coeffs = {m: log_series(m) for m in range(1, MMAX + 1)}
    tabs = {}
    for t, _ in TABLES:
        u = mp.mpf(2) ** (-t)
        tabs[t] = [theta(coeffs[m], m, u) for m in range(1, MMAX + 1)]
    u53 = mp.mpf(2) ** -53
    ok = True
    if abs(tabs[53][0] / (2 * u53) - 1) > mp.mpf(10) ** -10:
        print(f"theta_1 = {tabs[53][0]}, not 2u", file=sys.stderr)
        ok = False
    if abs(tabs[53][1] / mp.sqrt(6 * u53) - 1) > mp.mpf(10) ** -5:
        print(f"theta_2 = {tabs[53][1]}, not (6u)^(1/2)", file=sys.stderr)
        ok = False
    if abs(coeffs[3][4] - mp.mpf(1) / 24) > mp.mpf(10) ** -40:
        print(f"|c_4| for m = 3 is {coeffs[3][4]}, not 1/24", file=sys.stderr)
        ok = False
    if not ok:
        sys.exit("expm_multiply_theta: a self-check failed")
    print("expm_multiply_theta: self-checks passed", file=sys.stderr)
    for m in (5, 10, 20, 30, 40, 55):
        print(f"  theta_{m} (u = 2^-53) = {mp.nstr(tabs[53][m - 1], 4)}", file=sys.stderr)
    if args.check:
        return
    for t, name in TABLES:
        vals = []
        for v in tabs[t]:
            d = float(v)
            if d > v:
                d = math.nextafter(d, 0.0)
            vals.append(f"{d:.16e}")
        print(f"    {{{t:3d}, {{{', '.join(vals)}}}}},  // {name}")


if __name__ == "__main__":
    main()
