# Session: a width the build does not know

**Date**: 2026-11-28 (evening; the previous log is `2026-11-28-the-most-tuned-build-had-no-simd.md`)
**Duration**: Two PRs for one issue
**Participants**: Theodore Omtzigt (Ravenwater), Claude Code

## Objective

#427: SIMD on a scalable SVE target, where `simd::batch` has one lane. CodeRabbit's free reviews only.

| PR | Issue | What |
|---|---|---|
| #985 | #427 | Vector-length-agnostic reductions: `reduce_dot`, `reduce_sum_squares`, row-major `gemv` |
| (this PR) | #427 | The GEMM: a tile parameter, per-width copies picked at run time, a scalable micro-kernel |

## The design the doc proposed did not compile

`arm64-simd-neon-sve.md` recommended per-vector-length copies of the kernels, each with a fixed-length `batch`.
- **Tried first:** a one-file check with GCC 15 and Clang 21. Both accept `arm_sve_vector_bits(N)` only when the whole translation unit is built with `-msve-vector-bits=N`.
- **The consequence:** one header-only translation unit can hold a fixed-length SVE register for one length at most.
- **The maintainer's choice:** header-only vector-length-agnostic kernels. Sizeless types are allowed as locals, and only members and arrays are not.

## What the N2 runner measured

No local machine has SVE. CI's runner is a Neoverse N2 with 128-bit SVE. The `native-scalable` lane built the benchmark three ways (VLA, scalar fallback, NEON) and ran them in rotating order.
- **The reductions are 1.5-3.7x the scalar fallback.** GCC can't vectorize a floating-point reduction without reassociating it, so the fallback really was scalar.
- **The element-wise kernels were dropped.** VLA versions of `axpy`, `scal` and the col-major `gemv` measured 0.7-1.0x: GCC already vectorizes the fallback with SVE, and measured faster. The kernel set was narrowed in #985 before it merged.
- **At 128 bits VLA equals NEON** (0.97-0.99x), as the same width should.
- **The single-lane GEMM was split.** For f64 it was 1.47x faster than NEON's 2-lane tile, from GCC's own vectorization. For f32 it was 2.2x slower.

The maintainer chose to build the GEMM anyway, since its payoff is on wider SVE (V1's 256 bits, A64FX's 512), which no machine here has.

## The GEMM

- **`gemm_blocked` takes a `Tile`:**
  - `batch_tile<T>` is the old `default_blocking` and `runtime_blocking`;
  - `vla_tile<T, W>` is `derive_blocking` at W lanes.
- **The run-time pick:** `with_gemm_tile` picks the tile from `Lanes(d)` for a same-type float or double GEMM on a scalable target. `gemm_blocked` and `gemm_plan_for` both go through it, so the plan reported is the plan run.
- **The micro-kernel** names its C tile `c<i>_<j>`, up to 12 rows by 3 vectors, guarded by `if constexpr`. On AArch64 the tile is 8 x 2W, NEON's at 128 bits.
- **Two tests had to change.** The plan tests compared `gemm_plan_for` with `default_blocking<double>`, and on a scalable build the GEMM no longer runs that tile. They now ask `gemm_blocking<T>()` / `gemm_runtime_blocking<T>()`.

## Testing without hardware

- **QEMU:** `aarch64-linux-gnu-g++` 15 and `qemu-aarch64 -cpu max,sve-default-vector-length=N`. The SIMD tests pass at 128, 256 and 512 bits from one binary.
- **The full suite at 128 and 256 bits:** all but two pass. The two are a thread-limit test and a timing-scaling test, which fail identically with the new kernels off: QEMU's.

## Process notes

- **CodeRabbit** found one thing on #985: the timing runs were always in the same order. They now rotate.
- **The maintainer merged #985 by hand.**
