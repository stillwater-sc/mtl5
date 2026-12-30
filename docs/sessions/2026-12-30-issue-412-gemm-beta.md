# Session: the threaded native-fast GEMM's serial beta pass (issue 412)

**Date:** 2026-12-30

## Objective

Issue 412: the native-fast GEMM's parallel speedup trailed the vendor libraries' at every thread count, by about 4% at T = 2 and 7-12% at T = 8, measured in August. The ic partition is balanced, so the issue asked for per-phase timings inside the parallel region before any tuning, and a second machine.

Issue 1087 was considered first. Its eigensolver and SVD item was already done by #1090 (2026-12-09). What is left needs a discrete NVIDIA card with two or more GPUs, so it was set aside.

## What was done

| PR | Merged | What |
|---|---|---|
| #1208 | 2026-12-30 as `a1bfcf67` | `gemm_blocked` scales C by `beta` per ic-block at its first `pc` step, inside the threads, instead of in one serial pass first; `test_gemm_mt.cpp` sets `MTL5_NUM_THREADS=4` |

- **The measurement.**
  - **Per-thread timers:** a scratch patch, not committed, timed the four phases of the parallel region: the cooperative B pack, barrier 1, A pack plus macro-kernel, barrier 2. A second patch timestamped the setup before the region.
  - **The driver:** times `mtl::mult` on `dense2D<double>`, pinned to one logical CPU per core.
  - **The 1×2 check:** two one-thread processes, each computing half the rows, run at the same time and are compared with one alone and with the threaded T = 2 call.
- **Jetson Orin Nano (6 cores):**
  - Scaling: 2.00×, 3.90× and 5.73× at T = 2, 4 and 6 for n = 1024; 2.01×, 4.01× and 5.77× for 2048.
  - The B pack and both barriers took about 1% of the call.
  - 1×2: the threaded call was slightly faster than two independent halves.
- **Ryzen 7 8845HS and Ryzen 9 8945HS (WSL 2, g++ 13.3):**
  - 1×2: two busy cores are each 5-8% slower than one alone, and the threaded T = 2 call is within 1% of that pair.
  - At T = 8 on the Ryzen 7 (n = 2048), threads finish their compute between 50.6 and 54.9 ms, and the barrier waits are about 7% of the call. The round-robin ic partition cannot follow uneven core speeds.
  - The Ryzen 9 is 22% faster on one core at n = 1024 (71.7 against 58.9 GFLOP/s) and 6-10% faster at T = 8. That is more than its spec explains (5.2 against 5.1 GHz boost). Both run the Balanced plan, with BIOS 0.61 against 0.48. The cause is untested.
- **i7-12700K (P-cores):**
  - The compute was balanced to 0.3%, and the barriers took under 0.5% of the call.
  - What did not shrink with more threads was the time before the region: 1.45 ms at n = 2048 and 0.19 ms at 1024, growing with n². That was the up-front `beta` pass over C on the calling thread: 0.6% of a one-thread call and about 4% of an eight-thread one.
  - Allocating the packed buffers took 0.1-0.2 ms, and waking the workers was negligible.
- **The change (#1208).**
  - `scale_C` scales a block of C, and `do_ic_block` calls it on its own block when `pc == 0`.
  - Every element belongs to one (ic, jc) block, so it is still scaled once with the same operation, and the result is the same for any grid.
  - With `k == 0` no block runs, so the single pass stays for that case.
- **i7 result, interleaved runs of main and the branch, with other processes under 30% CPU:**

  | n | threads | main | #1208 |
  |---:|---:|---:|---:|
  | 1024 | 1 | 30.40 ms | 30.26 ms |
  | 1024 | 8 | 4.463 ms | 4.306 ms (12 rounds of 30 calls) |
  | 2048 | 1 | 248.1 ms | 247.5 ms |
  | 2048 | 8 | 35.84 ms | 34.65 ms (5 rounds of 10 calls) |

  The eight-thread speedup went from 6.81× to 7.03× (n = 1024) and from 6.92× to 7.14× (2048). A first A/B at n = 1024 of 5 rounds of 10 calls showed no difference; the 12-round run settled it.

## Tests

- **A gap #1208 closes:** `test_gemm_mt.cpp` never set `MTL5_NUM_THREADS`. The pool is one thread when that is unset, and `gemm_blocked` clamps its threads to the pool. So every threaded-against-serial comparison in the file had compared the serial nest with itself. The other `_mt` tests already set the variable. The file now sets it to 4 before the pool's first use, and a new case requires a pool of 2 or more.
- **New cases:**
  - `beta == 0` overwrites a NaN or infinite C in every block, serial and threaded;
  - `beta` touches nothing past column `n` of a wider `ldc`, and matches `beta` folded in by hand.

  These pass on main as well: they guard the move, since the speed-up is not unit-testable.
- The GEMM tests (`op_test_gemm_mt`, `_spin_mt`, `_gemm_blocked`, `_gemmt`, `_fast_gemm_numeric`, `_gemm_integer`, `_gemm_quad`) pass with gcc and clang in the Debug builds. The Release native-fast build passes them with gcc, plus `op_test_mult_dispatch`, `op_test_blas_blocked_native_fast` and `op_test_gemm_widen_native`.

## Reviews and CI

- The local CodeRabbit review found nothing, and the GitHub review covered the head with no actionable comments.
- CI, the benchmark gate (instruction counts) and the regression tier passed.

## Decisions

- **Machines:** diagnose on the Jetson first, then confirm on the i7 with gated runs. The Ryzens were added for the 1×2 check, and to compare the two NUCs.
- **The phase timers stay out of the library:** they were a scratch patch only.

## Still open

- **Issue 412 stays open.** Its yardstick is the vendor libraries' scaling from the August session (7.18× and 7.39× at T = 8). Closing it needs a fresh four-backend `run_scaling.sh` session on the i7.
- **Two leads, both untested:**
  - handing ic-blocks out dynamically instead of round-robin, for cores of uneven speed (the Ryzen 7's T = 8 barrier wait);
  - a `beta == 0` micro-kernel path that stores C without reading it.
- **Issue 1087** waits for a machine with two or more discrete NVIDIA GPUs.
- **The Arduino VENTUNO Q's dead fan:** the board is to be reflashed. Saving its files first is tracked in stillwater-sc/ppe#44.
