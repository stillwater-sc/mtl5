# Session: LU and Cholesky on Vulkan (issue 1022, part 2)

**Date**: 2026-12-05 (continues `2026-12-05-faster-vulkan-sgemm.md`)
**Duration**: Issue 1022's second part, second piece: blocked LU and Cholesky on Vulkan memory, from a design choice through profiling on the Adreno board to four rounds of CodeRabbit review.
**Participants**: Theodore Omtzigt (Ravenwater), Claude Code

## Objective

- **The starting point:** `lu_factor` and `cholesky_factor` on Vulkan memory took the host path in shared memory and did not compile in device memory.
- **The design, chosen by the maintainer:**
  - hybrid blocked factorizations: the host factors each panel, the GPU does the rest;
  - with LAPACK linked, the host factors below a measured order;
  - solves with an operand in device memory run on the host through copies.

| PR | What | Result |
|---|---|---|
| #1067 | blocked LU and Cholesky on Vulkan memory | d8051bc |

## What was done

- **The algorithm,** right-looking, in panels of 128 columns:
  - **LU:**
    - the host factors the panel recursively;
    - `srowperm.comp` applies its interchanges as one permutation;
    - `strsm.comp` solves the block row by forward substitution;
    - sgemm's new `UPDATE` build updates the trailing matrix with −L21 uploaded from the host.
  - **Cholesky:**
    - the host factors the diagonal block, in the host routine's order (`tag::subtract_sum`);
    - `strsm.comp` solves the block column on a transposed view;
    - the update runs in up to 4 row blocks, each through its diagonal block;
    - the upper triangle is copied back at the end.
- **A failure is the host's:** `factor_or_fall_back` keeps a device copy of the input. A zero or NaN pivot, a non-positive diagonal entry, or a matrix the shaders cannot bind or index (status −1, with A untouched) has the host routine factor that copy.
- **Speed on the Adreno 623** (`mtl5_bench` `accel` area, device memory, GFLOP/s):

  | | n = 1024 | 2048 | 4096 |
  |---|---:|---:|---:|
  | LU on the GPU | 7.1 | 17.4 | 31.1 |
  | LU, MTL5's generic host routine | 5.2 | 4.3 | 3.9 |
  | LU, OpenBLAS | 25.1 | 33.8 | 41.1 |
  | Cholesky on the GPU | 4.1 | 12.3 | 20.6 |
  | Cholesky, MTL5's generic host routine | 2.3 | 2.3 | 2.2 |
  | Cholesky, OpenBLAS | 32.2 | 40.8 | 50.7 |

- **The crossover:** the GPU never catches up with OpenBLAS at any order the 128 MiB buffers allow. So `lu_gpu_min_order` and `cholesky_gpu_min_order` default to the largest `size_t`: with LAPACK linked, the host factors. `mtl5_bench` sets them to 0, so its device rows time the GPU. Without LAPACK the GPU always factors, 4 to 10 times faster than the generic routines at n = 2048 and 4096.
- **Tests:** 28 Vulkan cases, 1312 assertions (1324 with OpenBLAS). They pass on the Adreno and on lavapipe, with gcc 13.3, clang 18, and gcc with OpenBLAS LAPACK.

## How profiling doubled the speed

The first working version ran LU at 11 and Cholesky at 4 GFLOP/s at n = 2048. Timers in a scratch copy of the runtime, and small probes against the library on the board, found:

| Cause | Measured | Fix |
|---|---|---|
| sgemm's adding builds declared `C` read-write | 24 to 26 GFLOP/s against 57 | read `C` through a second, `readonly` binding of the same buffer (decorated `Aliased`) |
| a column-at-a-time host panel | 260 ms at n = 2048 | a recursive panel: about 100 ms |
| a sequential swap shader | 5 ms per panel | one parallel permutation |
| Cholesky's update in many row blocks | about 1 ms per submission | up to 4 blocks, the upper triangle restored once |
| `strsm.comp` with one invocation per column, re-reading through the read-write binding | halved both factorizations again | one invocation per row, 16 columns in registers |

**Ruled out along the way:**
- the short inner dimension: k = 128 ran sgemm at 59 GFLOP/s;
- a power-of-two leading dimension: about 15%;
- GPU clock-down between submissions: real for gaps of 20 ms, small at the panels' 6 ms;
- the panel width: 64 and 96 were slower than 128.

## Decisions

- **Forward substitution, not the diagonal block's inverse.** The inverse was as fast and simpler, but loses all accuracy on a factor partial pivoting allows. OpenBLAS's `getrf` loses it on the same matrix.
- **`UPDATE` (sum, then add to C) kept over `ACCUMULATE` (start from C).** It is BLAS's `beta = 1` and MTL5's `subtract_sum` order, and about 10% faster on the update.
- **Rounding at the edge of definiteness is documented, not corrected.** Across panels, any blocked Cholesky subtracts each panel's update in turn, as LAPACK's does.
- **With LAPACK, host by default:** measured on the board, as decided.

## Findings worth keeping

- **On Turnip, a read-write storage binding costs more than half of sgemm's speed,** even when the shader only reads it once and writes it once. A `readonly` alias of the same buffer avoids it at no cost.
- **GLSL cannot say `Aliased`.** The runtime adds the decoration to the SPIR-V words when it loads the builds that need it.
- **Profile inside the factorization, not only the kernel alone.** The same sgemm shape ran at 59 GFLOP/s alone and at 20 inside LU, because of the adding build.
- **CodeRabbit's GitHub allowance is not what `coderabbit usage` shows.** The app throttled to one review per hour (from the week's attempts) while the CLI reported 4 of 5 left. With `--requested`, `pr-watch.sh` kept re-reporting an old rate-limit refusal after the on-demand review had been ticked. The summary's `coveredCommitId` and its "No actionable comments" line confirmed the review.

## How the reviews went

| Round | Findings | Outcome |
|---|---|---|
| local, b0fcf76 | the inverse-based solve loses accuracy; subnormals in the restore; UPDATE's rounding order | 0829c52: `strsm.comp`, exact copy path; UPDATE kept, with the reason |
| local, 0829c52 | `C`'s bindings alias without `Aliased`; `srowperm` needs a buffer barrier; Cholesky block order; four test gaps | 58197c3 |
| GitHub, 58197c3 | borrowed matrices; derived parameter bundles; unbindable matrices; `x`/`b` orientations; the overview's solve contract; cross-panel rounding (unverified) | 3bba673, rounding documented |
| GitHub, 3bba673 | an order beyond 32-bit indices threw instead of falling back | 6d62956 |
| GitHub on demand ($0.50), 6d62956 | none | merged |

## Next

- **Issue 1022:** Windows on Snapdragon X and Android remain, deferred for want of devices.
- **Faster factorizations:** submissions that carry several dispatches, and a look-ahead that factors the next panel on the host while the GPU updates.
- **A new Vulkan session on the backends page,** with the faster sgemm and the factorizations.
- **Open elsewhere:** issue 1063's experiments; HIP for issue 1034.
