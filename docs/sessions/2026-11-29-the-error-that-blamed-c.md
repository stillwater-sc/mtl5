# Session: issue 991, and the error that blamed C

**Date**: 2026-11-29 (midday, 11:00 to 13:15; the previous log is `2026-11-29-the-edges-of-the-double.md`)
**Duration**: One PR, #995
**Participants**: Theodore Omtzigt (Ravenwater), Claude Code

## Objective

Fix #991: `sylvester(A, B, C)` rejected some equations whose solution `X` fits in the element type. The user asked for one more thing: every error should name its real cause.

| PR | What | Merged |
|---|---|---|
| #995 | `sylvester` handles a large finite `C`, and each error names its cause | 1cbffda, closes #991 |

#991 was chosen before #654 (a vector `exp` for `simd::batch`). It was smaller, it was a bug, and the scaling work from #650 was fresh. #654 needs three design decisions from the user first.

## What was wrong

Bartels–Stewart changes basis twice: `F = Q_Aᴴ C Q_B` going in, and `X = Q_A Y Q_Bᴴ` coming out. Each change can grow an entry by up to `√(m n)`, and so can a partial sum of the products. That caused three different failures, each reported under the wrong cause:

- **A finite `C` whose `F` overflowed** was reported by `sylvester_triangular` as "C has a NaN or infinite entry". This was the issue's repro.
- **A representable `X` whose `Y` overflowed** was reported as "the solution is too large to represent".
- **A representable `X` with a partial sum of `Q_A Y` that overflowed** was reported the same way. A search over random 3×3 symmetric `A` found such a case on its 135th try, and it is now a test.

## The fix

- **Inputs are checked in the caller's basis,** with `sylvester`'s own message, naming `A`, `B` or `C`.
- **The Schur forms are checked:** `[0.9 max, 0.9 max; 0.9 max, 0.9 max]` is finite, but its eigenvalue `1.8 max` is not. That case now throws `std::overflow_error` with "the Schur form of A is too large to represent". Making it solvable would mean scaling `A`, `B` and `C` together, which this PR leaves out.
- **`C` and `Y` are scaled by powers of two** when a part exceeds `max / (m + n)`, and `X` is scaled back at the end. Since `2 √(m n) ≤ m + n`, this keeps a factor of 2 to spare.
- **A triangular solve that overflows is repeated** for `2^-k F`, with `2^-k ≤ 1 / (2 (m + n)² t)`, where `t` is the largest Schur entry. So an overflow in that second solve means `X` is out of range.
- **Ordinary input** gives the same `X`, bit for bit, as the plain steps, and a test checks it.

## How the reviews went

- **The local CodeRabbit review** (the first PR under the new global rule: local review before each push) found one defect before the first push. The new Schur check used `sylvester_representable`, which treats `max` itself as saturation, so it rejected `A = [max]`. Now a type with an infinity needs only finite entries, and a posit still treats `max` as overflow.
- **The GitHub review** found one more, with a concrete case. My first fallback was `sylvester_triangular_scaled`, but that solve scales only at a division by a pivot below 1. With `A = [-13 15; -17 19]`, whose Schur form has superdiagonal 32, the product `32 · Y` overflowed. The bounded re-solve replaced it.
- **A follow-up** pointed out that a direct call to `sylvester_triangular_scaled` keeps that gap. I measured it: main's in-house path and OpenBLAS `dtrsyl` both return `-inf` with `scale = 1` for `A = [2 32; 0 4]`. Reference trsyl does not guard its `ddot` sums; LAPACK's `trsyl3` is what fixes that. So it predates this PR, and I declined it here. CodeRabbit agreed.
- **The paid reviews** ($1.00) were declined. One included review came due after a 45-minute wait.

## Lessons

- **A function that is only "trsyl's contract" is not a safe fallback for range problems.** Check what a scaled solver actually scales before relying on it.
- **When an overflow can hide in a partial sum, search for a case instead of reasoning about one.** A random search found the cancelling 3×3 in seconds.
- **"max is saturation" holds only for types without an infinity.** For an IEEE type, an entry equal to `max` is ordinary input.
