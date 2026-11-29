# Session: issue 997, what trsyl does not guard

**Date**: 2026-11-29 (afternoon, 13:20 to 15:55; the previous log is `2026-11-29-the-error-that-blamed-c.md`)
**Duration**: One PR, #998
**Participants**: Theodore Omtzigt (Ravenwater), Claude Code

## Objective

Fix #997, which was filed at the user's request after CodeRabbit's review of #995. `sylvester_triangular_scaled` could return `scale = 1` with an infinite `X`, although the exact `X` fits in the element type.

| PR | What | Merged |
|---|---|---|
| #998 | `sylvester_triangular_scaled` bounds each block's right-hand side and its back substitution; saturating and narrow-range types; LAPACK results checked | cac33ef, closes #997 |

## What was wrong

The scaled solve followed reference LAPACK `trsyl`. It scaled at only one point: dividing by a pivot below 1. Four other places could leave the range, and each was found in turn:

| Where | Example | Found by |
|---|---|---|
| a block's right-hand side, `C_kl` minus sums of products with the `X` already solved | `A = [2 32; 0 4]`, `C = (−c, c)`, `c = 7·2^1019`: the first row needs `−9c` | CodeRabbit, review of #995 |
| the back substitution inside a 2×2 block | `A = [2^975 2^1000; −2^950 2^975]`: a second pivot of `−2^951` makes `y₁ ≈ −2^59`, and `2^975 · y₁` overflows while both pivots exceed 1 | local review |
| a saturating type, such as a posit | `32 (P/16)` saturates to `P`, and the division that follows returns a wrong finite `X` | local review |
| the scale factor itself | in a binary16 range, a chain of scalings passes `2^-24` and rounds to 0 | local review |
| LAPACK's own scale | an 800×800 bidiagonal: OpenBLAS `dtrsyl` returned `scale = 0` beside `X(0) = −7.8e143` | CodeRabbit, review of #998 |

## The fix

- **A block's right-hand side is bounded before it is formed.** The bound is `|scale C_kl| + n_a max|A| max|X| + n_b max|X| max|B|`, taken in binary exponents so the bound itself cannot overflow. Above `max / 32`, `X` and `scale` are scaled by a power of two. This is LAPACK `trsyl3`'s idea, applied block by block.
- **The back substitution inside a block is bounded the same way.** The block's state and `scaloc` are scaled before a product could reach `max`.
- **Saturating types:** a type without an infinity takes the guarded solve in `sylvester_triangular` from the start.
- **A scale that would underflow** throws `std::overflow_error`. Returning `scale = 0` beside a nonzero `X` would break the contract `0 < scale ≤ 1`. CodeRabbit called this a policy choice. The alternative would be to cap the scale and lose entries.
- **LAPACK results:** one with an infinite entry, or with `scale ≤ 0`, is solved again in-house.
- **`sylvester_triangular`** retries with the scaled solve when its unscaled solve overflows, and divides back when that fits.
- **Ordinary input** keeps `scale = 1` and the same `X`, bit for bit.

The tests needed types MTL5 does not depend on. A test-only `ranged<MaxExp, MinExp, Saturate>` type is a double with a clamped range, standing in for binary16 and for a posit.

## How the reviews went

- **Before the first push:** two local CodeRabbit reviews found three gaps, the back substitution, saturation and scale underflow. A third local review was skipped, since no included reviews were left.
- **The GitHub review** found the LAPACK scale underflow. CodeRabbit accepted the fix in its reply.
- **One push skipped its local review** although 5 included reviews were left, contrary to the global rule. The GitHub review of that head was still required before the merge.
- **The watcher missed the end of the rate limit twice** (#995, #998). Each time, `coderabbit usage` showed reviews available while `pr-watch.sh --limit-seen` kept waiting. Posting `@coderabbitai review` by hand worked.
- **Paid reviews** ($1.00 each) were declined.

## Lessons

- **"As LAPACK does" is not a range guarantee.** Reference trsyl guards only its divisions. Its sums of products and its scale product are unchecked, and `trsyl3` exists because of that.
- **Every place a scale factor is multiplied needs a check that it is still positive.** A narrow type reaches 0 after a few dozen halvings.
- **A test stand-in type can be a double with a clamped range.** That models binary16's range and a posit's saturation, but not their precision. In it, CodeRabbit's binary16 example gave `2^-24`, not `2^-25`, so the test needed a longer chain.
- **A saturating type hides overflow behind a later division.** Detect it before the division, or take the guarded path for that type.
