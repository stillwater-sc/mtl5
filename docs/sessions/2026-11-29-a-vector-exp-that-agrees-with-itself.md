# Session: issue 654, a vector exp that agrees with itself

**Date**: 2026-11-29 (evening, 16:00 to 17:50; the previous log is `2026-11-29-what-trsyl-does-not-guard.md`)
**Duration**: One PR, #1000
**Participants**: Theodore Omtzigt (Ravenwater), Claude Code

## Objective

#654 asked for an exponential on `mtl::simd::batch` lanes for branes-ai/synapse. Its attention softmax spent about a third of the kernel in scalar `std::exp`.

The user made four design choices up front:
- **MTL5's own algorithm on both backends,** not a wrapper around Highway's `contrib/math`.
- **Public `exp` plus lane-wise `min`/`max`,** with the bit-level helpers kept internal.
- **An array form** next to `reduce_dot`.
- **Both `float` and `double`.**

| PR | What | Merged |
|---|---|---|
| #1000 | `simd::exp` for `batch<float/double>` and arrays, lane-wise `min`/`max`, `docs/algorithms/simd-exp.md` | e8cef12, closes #654 |

## What was built

- **The algorithm is Cephes' `expf` / `exp`:**
  - clamp the argument;
  - `k = round(x log₂e)`;
  - Cody–Waite reduction;
  - a polynomial for `float` and a rational function for `double`;
  - `2^k` as two factors built from the exponent bits, so both stay normal and subnormal results round once.
- **It is written once,** on `batch` operations and an internal `detail::batch_access`: round, `2^k`, selects and a clamp.
- **The overflow and underflow thresholds are exact.** They were computed with mpmath at 300 bits: the largest `x` whose exponential rounds below infinity, and the smallest whose exponential rounds to a nonzero subnormal.

## Measured

- **Agreement:** on 1,074,578 inputs, the baseline x86-64 scalar build (software `fma`), the `-march=native` scalar build and Highway AVX2 agree bit for bit. Highway SSE4 has no FMA and differs in the last bit on 491.
- **Accuracy:** `float` 1.003 ULP at most, asserted below 1.5. `double` 1.66 ULP, asserted below 2.
- **Speed**, on an i7-12700K P-core with 16,384 floats in [−30, 10]:

| version | `simd::exp` ns/element | glibc `expf` ns/element |
|---|---|---|
| first AVX2 version | 0.74 | 1.44 |
| AVX2, ISA min/max in the clamp and `ConvertInRangeTo` | **0.50** | 1.44 |
| scalar, with `std::nearbyint` and `std::ldexp` | 7.4 | 1.41 |
| scalar, inlined bit operations | 2.8 | 1.43 |

## Findings worth keeping

- **A subnormal result costs a microcode assist on x86,** about 150 cycles each. The first timing used inputs uniform over the whole range, so 9% of the results were subnormal, and AVX2 looked slower than glibc (2.97 against 2.5 ns). The kernel was about 50 instructions for 8 lanes, which pointed to the inputs rather than the code.
- **`uniform_real_distribution` is contracted to FMA under `-march=native`.** So two builds of the same probe got different inputs, which at first looked like different `exp` results. Cross-build comparisons need inputs from integer bit patterns.
- **The clamp does not need the deterministic `min`/`max`.** A NaN lane is overwritten at the end, so the ISA's own min and max are enough there. The scalar clamp must still map NaN to a finite value: a NaN reaching `static_cast<int>` in `pow2` is undefined behaviour.
- **Hidden friends are found only by ADL,** so `(min)(a, b)` — the usual guard against the windows.h macro — finds nothing. The declarations keep the parentheses, and the calls are unqualified.
- **`-march=x86-64-v3` compiles Highway's SSE4 target, not AVX2,** because Highway's AVX2 target also needs AES and CLMUL. In that local build, main's `test_tail_body_agreement` (`axpy`) fails: Highway's `fma` is unfused while the compiler fuses the scalar tail. It predates this PR. `exp`'s tail uses a padded batch and does not have the problem.

## How the reviews went

- **Local:** the first CodeRabbit run found that a NaN result could pass the accuracy sweep, since `e > max` is false for NaN. Non-finite results are now counted and must be zero. That is the third time today the NaN-skipping comparison came up, after #992. The second run was clean.
- **GitHub:** one review of the head, with no actionable comments.
- **CI** passed on every lane, including Highway NEON, SVE2_128 and x64, where the NaN rule of `min`/`max` differs between ISAs.

## Lessons

- **Time a vector math function on the inputs its users have,** and check how many results are subnormal before reading a slowdown as a code problem.
- **Generate cross-build test inputs from integer bit patterns,** not from a floating-point distribution, which the compiler may contract.
- **A "same results on every backend" claim needs a test that compares builds,** not only a statement in the header. This one was checked by a probe, not by CI. CI runs each backend's own accuracy and special-value tests.
