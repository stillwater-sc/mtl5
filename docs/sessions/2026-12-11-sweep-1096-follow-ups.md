# Session: the follow-ups of QA sweep 1096 (issue 1105)

**Date:** 2026-12-10 to 2026-12-11

## Objective

Resolve tracking issue #1105, the follow-ups of QA sweep #1096, in one PR, with the user's decisions on its two decision items. The backends page keeps its rule for a size only one side ran, documented, and no longer mixes classes. The instruction-count gate retries main's baseline download and fails if it still fails.

## What was done

| PR | Merged | What |
|---|---|---|
| #1106 | 2026-12-11 21:57 UTC | the #1105 follow-ups: copy assignment, `logm` genericity, KLU `solve_transpose`, build probes, benchmark tooling, new CI checks |

- **Containers and matrix functions.**
  - **Use-after-free:** copy-assigning an owner a same-space view of its own buffer at another size.
  - **`logm`'s complex branch for class types:** a complex atanh built from the real `atanh` and `atan2`.
  - **Tests:** complex `expm_cond`, `logm_cond` and `sqrtm_cond` against the exact Kronecker norm; `normest1`'s `t`; the complex overflow branch of `expm_multiply`.
- **Sparse:** KLU `solve_transpose` takes the 1x1 path and one workspace, checked bit for bit against the per-block path. Nested dissection was measured, not changed: about 0.4 heap entries set aside per move at every size, and 0.43, 1.9 and 8.7 s on 256², 512² and 1024² grids.
- **Build:** `mtl5_check_config_compiles` is shared by the FMA and scalable-SVE probes. Under `add_subdirectory`, a parent's `CMAKE_CXX_FLAGS_RELEASE` reached 11 of 56 compile commands on main and reaches 56 of 56 now.
- **SIMD:**
  - **`simd::exp` is pinned bit for bit:** 34 values per type, identical on x86-64 (scalar, Highway, native, GCC and Clang) and on AArch64 under qemu (scalar, NEON, SVE_256, SVE2).
  - **A 384-bit vector length takes batch's tile.** Like the existing worker fallback test, it can run only under qemu: CI's 128-bit runners offer one length, so both skip there.
- **Benchmark tooling:**
  - **`track.sh`'s baseline:** it picks the earlier session of the same class, with a CPU run and a run in common (`track_sessions.py previous`). It copies the helper out before `--pr` switches branches, and fails when a comparison fails.
  - **The backends page:** one section per class, the rule for its notes listed in the intro, and a one-sided size named in its note ("n = 4096 not compared").
  - **`publish_platform.cmake`'s data-only mark:** `DATA_ONLY` writes `data-only.txt`, and the 11 existing data-only CPU sessions are marked. A data-only publish never marks a session already published as a card, and a card publish removes an earlier mark.
  - **`publish_platform.cmake`'s card sessions:** only card sessions count for a card. A session with only GPU runs is refused unless `DATA_ONLY`.
  - **The cards:** six were republished; only their "earlier sessions" line changed.
  - **`bench-regression.yml`:** the baseline download is retried three times, and fails the job if it still fails; a missing artifact still passes.
- **New CI checks:**
  - `tools/check_example_output.py`, with its own tests, on Linux GCC. It reruns the 14 traced examples against their committed traces, with a numeric tolerance. It checks the multigrid example's printed claims against its own table, and the UKF values the docs quote.
  - `benchmarks/test_check_sidecars.sh`, in `bench-data.yml`.

## Problems met

- **The UKF float32 digits depend on the compiler.** The bearing-only UKF's float32 filters magnify rounding about 10⁶ times. GCC 13 (CI) gives a gap of 1.5 and cond(P) 2.7e2 where GCC 15 gives 1.9 and 1.0e3, found by building the example in a `gcc:13` container. The check now tests the pattern the docs draw, and the docs say which compiler their float32 digits are from.
- **`sylvester()` and the BLIS job.**
  - **What failed:** `sqrtm_cond`'s speed-up moved `sylvester()`'s body into `detail::sylvester_schur_solve`. The BLIS job's `op_test_sylvester`, which compares `sylvester()` with the same steps bit for bit, then failed in three shapes on every run, though the body was identical text.
  - **What did not reproduce it locally:** CI's `amd64v3` BLIS build, every BLIS kernel this CPU runs, and other heap layouts.
  - **What settled it:** main's commit passed when its BLIS job was rerun. `sylvester.hpp` went back to main, and the job passed.
  - **Why it fails:** unknown. The suspect is an AVX-512 kernel, which this machine cannot run.
- **A copy-assignment regression of my own.** Reordering the use-after-free fix kept a guard that checks the target is non-empty, so copying into an empty container gave zeros. Clang CI caught it. I had run only the targeted tests after that change, not the full suite.
- **CodeRabbit:**
  - Two GitHub reviews left ten findings, all valid; four had already been fixed by later commits. Two later rounds tightened the multigrid check: a "not in 500" that touches its neighbour, MG-PCG growth, and every swept size.
  - Automatic reviews paused at the reviewed-commit limit; `@coderabbitai resume` restarted them.
  - Two paid on-demand reviews were used, at $2.00 and $0.50.

## Decisions

- **Backends page, one-sided sizes:** keep the rule (no "from n up" across a size only one side ran) and document it (the user's option b).
- **Classes:** one section per class on the backends page, never one table across classes (the user's choice).
- **Instruction-count gate:** retry the baseline download, fail if it still fails; no artifact still passes (the user's option a).
- **`sqrtm_cond`:** left on `sqrtm_frechet` per column. `sylvester()` stays as on main, since moving its body broke a bit-for-bit test on CI's BLIS runner for a reason not found.

## Still open

- **#1105, closed 2026-12-12 by #1111.** Its last item, `sqrtm_cond`'s Schur forms computed once, needed a way that does not move `sylvester()`'s body. See the addendum below.
- **`op_test_sylvester`'s bit-for-bit check on the BLIS runner** depends on something about the build that this machine cannot reproduce. It is worth its own issue.
- **#1096**, the sweep, stays open until its tracking issues close.

## Addendum, 2026-12-12: `sqrtm_cond` (#1111)

| PR | Merged | What |
|---|---|---|
| #1111 | 2026-12-12 04:46 UTC | `sqrtm_cond` factors `sqrtm(A)` once for every derivative; closes #1105 |

- **The way around `sylvester()`:** `detail::frechet_impl::sqrtm_derivative` takes one Schur form of `X = sqrtm(A)` and calls the public `sylvester_triangular` per column, with the basis changes around it. `sylvester()` is not touched, so the BLIS job's bit-for-bit test is unaffected.
- **The adjoint direction from the same factor:** `sqrtm(A^H) = X^H`, and `X^H L + L X^H = E` is the adjoint of `X L' + L' X = E^H`. So `L(A^H, E) = L(A, E^H)^H`.
- **The fallback:** a column whose basis change overflows, or whose triangular solve throws `overflow_error`, goes to `sylvester()`, which scales. The test's E near the largest double fails without it.
- **Speed:** 0.5, 2.7 and 9.9 ms on main against 0.1, 0.6 and 2.5 ms, at n = 10, 20 and 40, with the same estimates.
- **CodeRabbit's local review:** the test's relative error squared entries near the largest double; it now compares copies scaled by 2^-600. The GitHub review had no findings.
- **#1096,** the sweep: its three tracking issues (#1103, #1104, #1105) are now closed.
