# Session: row-major sweeps, and the Vulkan backend on the benchmarks

**Date**: 2026-12-04 (continues `2026-12-03-releases-and-the-vulkan-backend.md`)
**Duration**: Issue 1026, then the Vulkan variant of the device benchmarks, with a fix to large `sgemm` that the first benchmark run forced, and the Arduino Ventuno Q's session on the docs site's backends page. The Sylvester flake (#1016) recurred twice.
**Participants**: Theodore Omtzigt (Ravenwater), Claude Code

## Objective

- **Issue 1026:** `bench_all` and `mtl5_bench` disagreed by an order of magnitude on `symm`, `trmm` and `trsm`.
- **The backend benchmark:** run the device benchmarks on Vulkan, and put the Adreno 623 on the backends page next to the Jetson Orin (CUDA) and the Mac mini M2 (Metal).

| PR | What | Result |
|---|---|---|
| #1048 | session log of 2026-12-03 | 4ab8a3c |
| #1049 | `bench_all` times Level 2 and 3 on row-major operands (issue 1026) | e86ad78 |
| #1050 | the device benchmarks on Vulkan, and large `sgemm` in row blocks (issue 1022) | 9b53c07 |
| #1051 | the Arduino Ventuno Q's Vulkan session on the backends page | 90fb09d |

## What was done

- **Issue 1026** (#1049), option 1, chosen by the maintainer: row-major sweeps.
  - **The cause:**
    - `benchmarks/harness/runner.hpp` built `ger`, `symv`, `trmm`, `trsm`, `symm`, `syrk` and `syr2k` column-major.
    - The native-fast SIMD kernels need these operands row-major, as `mtl5_bench` and the default `dense2D` have them.
  - **The fix:** the seven benches use row-major operands.
  - **Measured on the i7-12700K, 1 thread, n = 1025, GFLOP/s:**

    | op | native-fast before | native-fast after | plain native before | plain native after |
    |---|---:|---:|---:|---:|
    | `symm` | 5.00 | 67.0 | 5.13 | 1.30 |
    | `trmm` | 4.95 | 51.1 | 4.95 | 1.32 |
    | `trsm` | 4.74 | 48.5 | 4.74 | 1.30 |
    | `ger` | 1.48 | 8.66 | 1.25 | 7.88 |
    | `symv` | 4.93 | 15.7 | 5.12 | 13.2 |

  - **Native-fast now matches `mtl5_bench`:** 93%, 76% and 82% of OpenBLAS on `symm`, `trmm` and `trsm`.
  - **Plain `native` loses about 4× on those three.** MTL5's generic code for them is faster on column-major operands; the sweep now measures what a default `dense2D` gets.
  - **BLAS columns:** unchanged within noise.
  - **Issue 1026 stays open** for the maintainer.
- **The Vulkan device benchmark** (#1050):
  - **The variant:** `platform.sh --variants vulkan` builds with `MTL5_WITH_VULKAN`, BLAS and LAPACK.
  - **The benchmark code:** the `accel` area links `MTL5::vulkan`. LU and Cholesky are skipped in the device, shared and copy spaces, with the reason "vulkan has no device factorizations yet".
  - **The page:** `backends_page.py` knows the runtime.
- **The first board run lost the GPU.** At 8 threads, `sgemm` at n = 2048 failed with `VK_ERROR_DEVICE_LOST`, and the backend disabled itself.
  - **The cause:** the `msm` driver resets a GPU job that runs for about a second. A standalone `sgemm` at n = 1792 took 0.91 s and passed; at n = 2048 it took 1.4 s and failed.
  - **The fix:** `sgemm` splits C into row blocks of about 1 GFLOP each (about 80 ms on the Adreno), each its own submission.
  - **Block size:**
    - A product within the budget is one block.
    - Otherwise a block is a multiple of the 16-row tile, and at least one tile.
  - **Test hooks:** `mtl5_vulkan_set_dispatch_budget` sets the budget, and `mtl5_vulkan_sgemm_submissions` counts the blocks.
  - **Testing:** the tests check the result and the number of submissions, in both orientations of C.
  - **Final state:** 20 test cases, 240 assertions, passing on the Adreno 623 and on lavapipe with gcc, clang and Debug.
- **The session** (#1051):
  - **The run:** `NO_CLOCK_POLICY=1 benchmarks/machines/arduino-ventuno-q-platform.sh --variants vulkan --class medium`, at 9b53c07 with a clean tree.
  - **Checks:** 51 of 51 at 1 and 4 threads on the four A78C cores.
  - **Preliminary:** the board has no passwordless sudo, so the clocks were not pinned.
  - **Published** with `DATA_ONLY=ON`, and the backends page regenerated.
  - **Results at 4 threads, GFLOP/s:**

    | | n | GPU (device memory) | host OpenBLAS |
    |---|---|---:|---:|
    | `sgemm` | 2048 | 17.7 | 122 |
    | `sgemv` | 4096 | 5.55 | 12.8 |

  - **The GPU is slower than the host at every size measured.** The shaders are the first, plain tiled kernels.

## Decisions

- **Issue 1026, option 1:** the sweeps time row-major operands. The maintainer chose it.
- **The benchmark session runs from the merge commit, not the branch.** A provisional session recorded at an unpushed WIP commit was discarded, so the published data names a commit on `main`.
- **Paid reviews:** one at $0.50 was requested and failed on CodeRabbit's side. Later rounds waited for the included review rather than pay $0.75 to $1.00 again.
- **#1016 gets the third and fourth Sylvester occurrences** as one comment, at the maintainer's request.

## Findings worth keeping

- **A GPU job has a wall-clock limit on the `msm` driver.** About a second, after which the driver resets the GPU and Vulkan reports `VK_ERROR_DEVICE_LOST`. Any long kernel on the Adreno must be split into submissions.
- **A row-block size needs three cases:**
  - **Fits the budget:** one block of all the rows.
  - **Too large:** a multiple of the tile.
  - **Over budget even at one tile:** one tile, which can exceed the budget.

  The first version rounded the one-block case down to the tile and split it in two.
- **Converting a large double to `size_t` is undefined behaviour.** A huge budget divided by a row's FLOPs must be bounded by m before the cast. NaN must fall to the smallest block.
- **Count the submissions in the test.** A result check alone passes whether a product runs as one block or five; a counter shows the block rule.
- **The harness layout is part of the benchmark.** The same kernel ran 10–13× apart in two harnesses because one built its operands column-major.
- **lavapipe on the board needs `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`.** The arch-suffixed name does not exist there, and every case then skips.

## CI flake: issue 1016, third and fourth

- **Third:** on #1050 at 7ac8381, the scalable SVE2 lane (run 47268920765, job 144826511005).
- **Fourth:** at 1137c70, the NEON_BF16 lane (run 47287671502, job 144888194428).
- **Both** aborted in `op_test_sylvester` on an uncaught `std::overflow_error`, with 0 sccache hits, and passed on rerun.
- **The pattern:** four occurrences in four days, all on the two ARM64 Highway native lanes with g++-13. Recorded as a comment on #1016.
- **A rerun waits for the run.** `gh run rerun --failed` is refused while other jobs of the run are still going, with the message "its workflow file may be broken".

## How the reviews went

- **#1049:** no findings.
- **#1050:**

  | Round | Finding | Fixed |
  |---|---|---|
  | local review | the generated backends page was stale | regenerated |
  | GitHub, 477e820 | the row count's double-to-`size_t` conversion could be undefined | bounded before the cast |
  | GitHub, 7ac8381 | a product within the budget ran as two blocks | one block, with a submission count in the test |
  | GitHub, 1137c70 | the docs said "at most 1 GFLOP", but one tile can exceed it | the budget is a target, with the exception named |
  | GitHub, 66947e1 | none | merged |

- **CodeRabbit's allowance fell to one review per hour.** That came from 121 review attempts in the past 7 days.
  - **A failed on-demand review still marks the commit as reviewed.** `@coderabbitai review` was refused with "Already reviewed the last commit".
  - **`@coderabbitai full review` ran it.**

## Next

- **Issue 1022 part 2:** faster shaders, LU and Cholesky on Vulkan, and runs on Windows on Snapdragon X and Android.
- **Issue 1026:** open for the maintainer to close.
- **Issue 1019:** the AMD GPU run waits for a cloud GPU.
- **Issue 1016:** the Sylvester abort needs a root cause; it is now frequent on the ARM64 Highway lanes.
