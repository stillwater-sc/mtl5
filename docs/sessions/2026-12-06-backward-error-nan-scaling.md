# Session: normwise_backward_error keeps NaN and scales extreme data (issue 1064)

**Date**: 2026-12-06
**Duration**: Issue 1064, from the issue's analysis to a merged PR, over two local CodeRabbit reviews and two on GitHub.
**Participants**: Theodore Omtzigt (Ravenwater), Claude Code

## Objective

- **The bug:** `mtl::normwise_backward_error` returned 0, the value for an exact solution, for a NaN in the input, for a denominator that overflows, and for a product that underflows. Its header calls it the termination metric for iterative refinement, so a 0 read as converged.
- **The same NaN problem** in `lu_iterative_refine`: a NaN in b gave an all-NaN x reported with `rel_residual` 0.
- **The order:** chosen ahead of the multi-core host panel for issue 1022. It is a wrong answer that looks like success, small, and needs no board and no design decisions.

| PR | What | Result |
|---|---|---|
| #1073 | NaN propagation, power-of-two scaling, `lu_iterative_refine`'s norms | 91ab4fb |

## What was done

- **`include/mtl/operation/backward_error.hpp`:**
  - **NaN:** a first pass finds the largest entries of A, x and b with `detail::max_keep_nan`, which keeps a NaN where `std::max(m, v)` drops it. A NaN or infinite entry returns NaN.
  - **A zero A or x:** A x is exactly zero, so eta is 1 for a nonzero b and 0 otherwise. This is settled before the scaling, which takes no exponent from a zero factor.
  - **Scaling:** A by 2^sa, x by 2^sx and b by 2^(sa+sx), which leaves the ratio unchanged.
    - The largest entries of A and x go into [2^250, 2^251), and b's below 2^502. The dominant term of the denominator is then at least 2^500 and the norms at most n 2^502.
    - Any residual that eta can resolve (eta >= 2^-1074) is then at least 2^-574, a normal number, so the final division rounds once.
    - A factor 2^s multiplies while it is a normal double. Beyond that each entry takes its own `std::ldexp`, since a combined factor would itself overflow or round to 0. x is scaled once into a vector.
- **`include/mtl/operation/lu_iterative_refine.hpp`:** the residual norms and ‖b‖ use `max_keep_nan`. When no residual is finite, the fallback measures `best_x`, the iterate returned, not the last x.
- **Tests,** in `tests/unit/operation/test_lu_iterative_refine.cpp`, tagged `[1064]`:
  - the issue's three cases;
  - NaN in b and A, and infinities;
  - b far above A x;
  - a zero A or x with an extreme b;
  - two subnormal etas (2^-1074);
  - eta unchanged, bit for bit, when A, x and b are scaled by powers of two that underflowed and overflowed the old code;
  - `lu_iterative_refine` with a NaN in b, and with every residual NaN.

  Each failed without the fix it guards: 11 of the first 16 assertions against main, and each later case against the commit before its fix.
- **Results:** 54 assertions in `op_test_lu_iterative_refine`, plus the three other test programs that use these headers, pass with gcc 13 and clang 18.
- **Cost:** on 20,000 random ordinary systems the result equals the original formula bit for bit. At n = 1000 a call takes 1.3 ms instead of 0.6 ms, for the extra pass that finds the largest entries.

## Decisions

- **Return NaN for any non-finite entry,** rather than a max that keeps NaN alone. An infinity gives inf/inf or a NaN residual anyway, and NaN says plainly that eta is undefined.
- **Always scale.** The first version scaled only beyond a binary exponent of ±400 and put the dominant term near 1. Each step toward subnormal etas found another double rounding. Scaling every call with the dominant term at 2^500 removes the case analysis, at one multiply per entry.
- **`max_keep_nan` is local to `backward_error.hpp`.** `norms.hpp` has `detail::max_propagating_nan`, but including it would pull in the thread pool and SIMD headers. `lu_iterative_refine.hpp` includes `backward_error.hpp` for it.
- **No closing keyword:** the PR said "Relates to issue 1064", so the issue is closed by hand.

## Findings worth keeping

- **Normalizing to [0.5, 1) is not enough headroom.** The dominant term can be 1/4, and a residual near the bottom of the subnormal range then rounds to 0. Put the dominant term far above 1 instead, so that what matters stays normal.
- **Double rounding at the subnormal edge:** a residual that rounds to 2^-1074 and is then divided by about 2 gives 0, where the one-step result is 2^-1074. The fix is to keep the residual out of the subnormal range, not to patch the division.
- **A check that passes on old code proves nothing.** The first power-of-two test scaled by 2^±1000 and still passed on the old code, because the products stayed normal. The scalings had to be chosen so the old code underflows (2^-520 on both A and x) and overflows (2^1000 and 2^23).
- **The watcher scripts moved:** `~/.claude/scripts/` is gone, and `pr-watch.sh` and `cr-ondemand.sh` are in the `pr-workflow` plugin's cache.

## How the reviews went

| Round | Findings | Outcome |
|---|---|---|
| local, fff7d17 | a zero A or x with a small b gave 0; the fallback measured the last x, not `best_x` | fixed in the next commit |
| local, after the fix | none | pushed |
| GitHub, 5f0f55f | a subnormal residual (2^-1074) shifted to 0 by scaling into [0.5, 1) | 004cd39 |
| local, on the [1, 2) fix | a double rounding one level lower | the always-scale design, 004cd39 |
| GitHub, 004cd39 | none (included review after the hourly limit; the on-demand offer had lapsed) | merged as 91ab4fb |

## Next

- **Close issue 1064** by hand.
- **mtl5-python:** `backward_error_from_rows` (stillwater-sc/mtl5-python#226) can call `normwise_backward_error` once that repo takes an MTL5 release with this fix.
- **Issue 1022:** the multi-core host panel needs a threading decision first: `std::thread`, OpenMP, or the CPU LAPACK's `sgetrf` on the panel.
