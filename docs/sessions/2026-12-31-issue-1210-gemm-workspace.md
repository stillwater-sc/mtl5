# Session: the GEMM scaling session after issue 412, and the per-call packed panels (issue 1210)

**Date:** 2026-12-30 and 2026-12-31

## Objective

Decide whether issue 412 could close after #1208, with a fresh four-library scaling session on the i7-12700K. Then work on what that session left open, filed as issue 1210: native-fast at N = 1024 on 8 threads.

## What was done

| PR / issue | Merged | What |
|---|---|---|
| #1211 | 2026-12-30 as `995770dc` | The i7 GEMM scaling session re-taken after #1208: data, figure and page (docs-only) |
| #1212 | 2026-12-31 as `eee8252e` | The blocked GEMM keeps its packed panels from one call to the next |
| issue 412 | closed 2026-12-30 | By #1208; the remaining gap moved to issue 1210 |
| issue 1210 | filed 2026-12-30, open | native-fast at N = 1024 on 8 threads scales 5-8% below the vendors |

- **The scaling session (#1211).**
  - `benchmarks/run_scaling.sh` on main `c7a43e25`, three sessions back to back, other processes under 17% CPU while measuring. The middle session replaced the August `gemm_scaling_*.csv`, now with sidecars.
  - 8 threads, speedup over each library's own one thread, the range over the three sessions:

    | N | native-fast | BLIS | MKL | OpenBLAS |
    |---:|---:|---:|---:|---:|
    | 2048 | 7.16-7.20× | 7.31-7.35× | 7.28-7.33× | 7.07-7.11× |
    | 1024 | 6.63-6.87× | 7.17-7.27× | 7.18-7.22× | 7.19-7.21× |

  - The T = 2 gap is gone at both sizes. The i7 page retracts "native-fast is the worst scaler" at N = 2048 and keeps it at N = 1024.
- **What the N = 1024 gap was (issue 1210).**
  - Most of it is the start of a process. `bench_all` measures 1024 first, after 3 warm-up calls. Run after 2048, or repeated in one process, the same multiply reaches 497-501 GFLOP/s instead of 468-486. The vendor libraries, measured the same way, do not pay this.
  - Creating the pool before the matrices did not help; 30 warm-up calls did.
  - In steady state, each call allocated its packed-A and packed-B buffers as value-initialized vectors. The calling thread zeroed about 3 MB at this size before the workers started. The packers write every element the micro-kernel reads, so the zeros were never used.
- **The change (#1212).**
  - `detail::gemm_workspace`: per-thread, grow-only, aligned slots. Both nests take their panels from the calling thread's workspace; the threaded one hands the pointers to its workers.
  - Only when A, B and C are all built-in arithmetic types; other types keep per-call vectors.
  - A GEMM run after the thread's workspace is destroyed, from a static or thread_local destructor, also falls back to per-call vectors.
- **Result, i7, median of 8 interleaved rounds, GFLOP/s:**

  | | main | #1212 |
  |---|---:|---:|
  | 1024, 8 threads | 497.4 | 509.7 (+2.5%) |
  | 1024, 8 threads, 30 warm-up calls | 499.1 | 510.9 (+2.4%) |
  | 2048, 8 threads | 492.0 | 494.5 (+0.5%) |
  | 1024, 1 thread | 70.8 | 71.5 (+1.0%) |

  The gain is the same after 30 warm-up calls as after 3: it is the per-call zeroing. At steady state N = 1024 on 8 threads is 7.13× its own one-thread speed.

## Tests and reviews

- `tests/unit/detail/test_gemm_workspace.cpp`:
  - the workspace's contract, and that only built-in arithmetic types use it;
  - a second identical GEMM allocates nothing, and at 4 threads uses the threaded nest's slots;
  - poison tests on reused slots against fresh ones, bit for bit, serial and threaded, for float, double and the quad kernel;
  - a GEMM from a thread_local destructor after the workspace is gone.
- **Mutation checks, by hand:**
  - a quad packer that skips its k-tail zeros fails the quad poison case;
  - with the teardown flag ignored, ASan reports a heap-use-after-free in the teardown test;
  - skipping the column padding of B is harmless: those columns of the C tile are never stored. The k tail is the padding that multiplies real data.
- gcc Debug, gcc Release native-fast and clang Debug pass the GEMM test programs, and the new test is clean under ASan + UBSan.
- **Three local CodeRabbit reviews, seven findings, all fixed:**
  - a user number type re-entering the workspace through its operators;
  - object lifetimes when a slot is reused for another type, and then pointer arithmetic over separate scalars;
  - a slot that could shrink;
  - a reuse test that checked bytes and not allocations;
  - threaded checks that passed on one worker;
  - a GEMM after the workspace's destruction.
- The GitHub review of the head had no actionable comments. CI, the benchmark gate, Documentation and Regression all passed.

## Decisions

- Close issue 412 and file the N = 1024, 8-thread gap separately (the user, 2026-12-30).
- Publish the middle of the three sessions, with the range of all three on the page (the user asked for the August data to be replaced; the middle one was chosen by its N = 1024 cell).
- Keep the packed panels between calls (the user, 2026-12-31). The cost is a few MB per thread that has multiplied, until it exits or calls `gemm_workspace::local().release()`.

## Later the same day: the unmeasured warm-up size (PR 1214)

- **A fresh scaling session at main `d2cd6377`**, with PR 1212 in it, read native-fast at N = 1024 on 8 threads as 483.9 GFLOP/s (6.82×). The three sessions before PR 1212 read 6.63-6.87×. The steady-state gain of PR 1212 does not reach that cell, because it is the first size each `bench_all` process measures.
- **Three ways forward were offered:** more warm-up calls in `bench_all` for every library, an unmeasured warm-up size before the measured ones, or leaving the harness alone. The user chose the warm-up size.
- **PR 1214 (`13bfeaf9`):**
  - `bench_all --warmup-sizes <n,...>` runs the chosen suite at those sizes into a discarded reporter, then the measured sizes exactly as before.
  - `run_scaling.sh` (`SCALE_WARMUP`) and `run_scaling.ps1` (`-Warmup`) default to their first size; `none` turns it off.
  - The sidecar records `warmup_sizes`. The fixed-shape suites refuse the option.
  - The suite dispatch moved into `run_suite()`, so the warm-up and the measured run share it.
  - The README, the CHANGELOG, the run contract and the i7 page describe it.
- **The first session with the warm-up** read 491.4 GFLOP/s (6.86×) for native-fast, against BLIS 7.10×, MKL 7.34× and OpenBLAS 7.17×. It took nine tries on the shared i7. Four were refused by the preflight check (a compile running, or the CPU too hot). Four measured, but other processes peaked at 108-1773% CPU, so they were discarded. The retry loop checks other processes' CPU inside the measuring window.
- **Reviews:** CodeRabbit's GitHub review found three Minor issues in the scripts. Both scripts' default warm-up size was empty for a size list with a leading comma, and `run_scaling.ps1` split a warm-up list written with spaces. All three were fixed. The PowerShell change was not run, because PowerShell is not installed on the i7.
- **A mistake:** the PR body said the change "does not close" the issue, followed by its number, and GitHub's keyword match closed issue 1210 on the merge. It was reopened at once.

## Still open

- **Issue 1210.** With the warm-up, native-fast reads about 491 GFLOP/s at N = 1024 on 8 threads in `run_scaling.sh`. The separate cold-start driver read about 510 after the same number of calls, and the vendor libraries read 7.10-7.34×. So the remaining gap is not only the cold start. What differs between `bench_all` and that driver is not yet known. The sessions are in `~/scaling-1210` on the i7, not published.
- Untested directions from issue 1210: handing out ic-blocks as threads become free, a smaller `mc` or another grid at N = 1024, and a store-only micro-kernel path for `beta == 0`.
