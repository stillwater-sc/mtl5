# Session: #650 closed, and the edges of the double

**Date**: 2026-11-29 (overnight, 01:00 to 10:00; the previous log is `2026-11-28-the-last-harness-and-a-phase-already-done.md`)
**Duration**: Three PRs, phases 2 to 4 of #650
**Participants**: Theodore Omtzigt (Ravenwater), Claude Code

## Objective

Close #650 overnight: merge phase 2 (#990), then take phases 3 and 4 through the full cycle. CodeRabbit's free reviews only. Every paid on-demand offer was declined; they ranged from $0.50 to $3.50.

| PR | Phase | What | Merged |
|---|---|---|---|
| #990 | 2 | `schur(A)` for complex `A` (a zlahqr port), cgees/zgees, complex `sylvester` | afd7e5d |
| #992 | 3 | `sqrtm` and `logm` | 3c0371b |
| #993 | 4 | `expm_frechet` / `logm_frechet` / `sqrtm_frechet`, the `*_cond` estimates, `normest1`, `expm_multiply` | f7db1a2, closes #650 |

#990's last open thread was the right-hand-side scaling it declined, which is tracked in #991.

## How the reviews went

Phases 3 and 4 each went through several review rounds, about one an hour, since that is the free allowance.

- **#992:**
  - Rounds: 10 findings in the first review, then 3, 1 and 2 in the next reviews, plus 5 follow-ups CodeRabbit posted as replies on threads it had already raised.
  - Declined: one finding, the pre-Padé recomputation of the first superdiagonal, with measurements. The square-root recurrence already gives that entry without cancellation, with at most 23u error after 29 roots. CodeRabbit withdrew it.
  - The last review was clean.
- **#993:**
  - CI and self-review: a Windows CI failure, and two defects I found myself before the first review.
  - Rounds: then 8 findings, 2, and 1 follow-up.
  - Merged at d32adc9 by the user, before CodeRabbit reviewed that head. CodeRabbit's only later comment, a reply on a thread, accepted the fix.

After the first round, nearly every finding was a value near the overflow or underflow threshold of `double`: a finite exact result that the code computed as infinity, NaN or 0.

## The classes of defect

- **A comparison that skips NaN treats an overflow as small.** This came up three times:
  - `logm`'s `one_norm` of an overflowed power;
  - `normest1`'s column maximum;
  - `nth_root` of a NaN.

  In each case NaN failed `best < s` and so counted as zero, which passed the θ tests. The fix each time was to test `!(s <= max)` explicitly. An accumulator in this code base needs that test whenever its inputs can overflow.
- **`long` is 32 bits on Windows.** In `expm_multiply`'s step count, `1L << 60` was undefined behaviour under MSVC (warning C4293). The search stopped at once, so every problem got one step. Linux builds could not show it; only the Windows benchmark smoke run failed. The count is now `int64_t`, bounded at 2^50.
- **An eps-relative pivot threshold is wrong for an operator that cannot be singular.** `sqrtm`'s block solves first took their threshold from all of R, then from the two coupled blocks. CodeRabbit found that both reject valid inputs: a nonnormal block has exact pivots far below eps times its entries. The equations' eigenvalues are sums of principal roots, so the threshold is now only the underflow floor.
- **Scaling fixes have neighbours.** Each scaling fix drew a follow-up:
  - Scaling a 2×2 block by its largest entry flushed a mixed-scale block's small entry.
  - Scaling `a` and μ then flushed μ in the `a < 0` branch.
  - Halving the eigenvalues in `superdiagonal_log` moved the overflow into the quotient.

  What finally held was to scale only the quantities the formula uses, to form quotients from the unscaled factors, and to order each multiply and divide by the magnitudes involved.
- **Recursion as a scaling step.** `csqrt` scaled a large argument by ¼ and called itself, which never ends for an infinite part. A Schur form that overflowed, with finite entries, produced such a part. The scaling is now one step, and `sqrtm` and `logm` check the Schur factor.

## Other findings worth keeping

- **The `sparse/expm_multiply` benchmark did not take the path its comment claimed.** `expm_multiply` shifts by the mean diagonal, 4 for the Laplacian, which left `‖τ(A − 4I)‖₁ = 40`, below the `normest1` bound of about 63. It now uses τ = 20.
- **`logm_theta.py`'s bisection stopped at an absolute width.** θ₁ for quad-double and binary256 had 11 and 7 correct digits, always low. It now stops at a relative width. The 0.9 cap was also built before the working precision was set, which put the emitted value just above 0.9.
- **The benchmark coverage check (#721 M7) requires a line for every new operation header.** #992 failed CI on that first. Phase 4 got its entries before its PR opened.

## Process notes

- **`pr-watch.sh` reports a review's findings, but not CodeRabbit's replies on earlier threads.** The follow-ups came as such replies, so each wake-up also read them by hand.
- **The fix for a review was held back while the next review was running.** Pushing would have needed one more review, and the free allowance is one an hour.

## Lessons

- **When overflow is possible, check accumulators against `max` explicitly,** not with a comparison that NaN fails silently.
- **Do not use `long` for a count that can exceed 2^31.** Use `std::int64_t`, and read MSVC's C4293 warnings in the Windows logs.
- **Before adding a singularity threshold, ask whether the operator can be singular at all.** If it cannot, a small pivot is exact.
- **For a value near the limits of the range, scale only what the formula needs.** Test the mixed-scale case, one entry huge and one tiny, as well as the uniform one.
