# Session: why the Ryzen 9's OpenBLAS factorizations slow down on 8 threads (issue 1063)

**Date**: 2026-12-08
**Duration**: One PR, from the first measurement to the merge: #1083.
**Participants**: Theodore Omtzigt (Ravenwater), Claude Code

## Objective

- **The open item (issue 1063):** in issue 1034's CPU comparison, the Ryzen 9 8945HS's `blas` build
  ran LU, Cholesky, QR, the symmetric eigensolver and the SVD slower on 8 threads than on 1
  (LU at 512: 0.45×). Its BLAS-3 kernels scaled, and so did the i7-12700K on everything.
- **The issue's three candidates:** OpenBLAS's threaded LAPACK on Windows, the affinity mask and
  OpenBLAS's thread placement, and the `DYNAMIC_ARCH` kernel picked for Zen 4.

## What was built (PR #1083)

- **`benchmarks/bench_lapack_threads.cpp`** times `dgetrf`, `dpotrf`, `dgeqrf`, `dsyev` and
  `dgesdd`, with `dgemm` as the control. It calls them directly on column-major buffers, over a grid
  of orders and vendor thread counts set in the process. With `--csv` it writes the CSV's sidecar.
- **`benchmarks/run_lapack_threads.ps1`** builds it against OpenBLAS and MKL on Windows, and runs it
  in three arms: pinned (one CPU per core), all 16 logical CPUs, and unpinned. It applies the
  platform profiles' clock policy, enforces preflight per arm, and completes each sidecar.
- **`benchmarks/run_lapack_threads.sh`** is the Linux counterpart, for an existing build tree.
- **The data:** `benchmarks/data/ryzen-9-8945hs/lapack_threads/20261208T190602Z/` (seven runs) and
  `benchmarks/data/i7-12700k/lapack_threads/20261208T185635Z/`.
- **`docs/benchmarks/lapack-thread-scaling.md`** has the findings. `systems.md` points to it, and
  so do notes on the generated CPU page. `cpu_page.py` gained per-operation notes, each printed only
  when the session's data shows what it explains.

## What it found

- **The cause is the official OpenBLAS 0.3.34 Windows binary, not the hardware.**
  - At 8 threads, LU of order 512 takes 4.7 ms longer per call than at 1 thread, and the
    eigensolver 9.5 ms longer.
  - The gap fades with n: LU breaks even near 1024 and runs 2.8× faster at 2048.
  - MKL on the same machine, pinning and clock policy speeds up at every size (LU at 512: 4.8×).
    So does OpenBLAS on the i7 (2.5×).
- **Thread placement is ruled out.** The pinned, all-CPU and unpinned arms dip alike (LU at 512:
  0.36, 0.32, 0.32).
  - Placement does cost `dgemm` elsewhere: on all 16 logical CPUs it falls from 433 to 232 GFLOP/s
    at 1024. That is a reason to keep pinning the sessions.
- **The kernel choice contributes.** `OPENBLAS_CORETYPE=Haswell` roughly doubles 8-thread LU and
  Cholesky. They still lose to 1 thread at 256 and 512.
- **Not isolated:** which part of OpenBLAS's threading pays the cost. The per-panel hand-offs of a
  blocked factorization are the hypothesis on the page, not a measured fact.

## Decisions

- **The Ryzen 9 keeps OpenBLAS as its `blas` build, explained by the notes** (the maintainer,
  2026-12-08). Switching to MKL or to single-threaded LAPACK would change what that column measures
  on one machine only.
- **Issue 1063 stays open.** The PR relates to it and does not close it. One experiment from the
  issue was not run: OpenBLAS on Linux on the same machine (WSL gave no output over ssh).
- **The Ryzen 9 was cleaned up** after the runs: the working clone, the results folder (its data is
  in the repository) and the helper scripts were removed, and the Balanced power scheme is active.

## Review

- **CodeRabbit's first GitHub review** posted nine findings and a nitpick. All nine were fixed, each
  with a test where one applies:
  - an empty `--threads` list crashed the binary;
  - CSV appends could outlive their sidecar;
  - CSV and sidecar write failures went unreported;
  - a label with a comma broke the CSV row;
  - the CPU-page note was not tied to the data;
  - the runner ignored a failed power-scheme restore;
  - the docs mis-described the unpinned arm and overstated the i7's scaling.
- **The ninth finding exposed a bug in `preflight.ps1`.** It recorded `cpu_affinity` from
  `Environment.ProcessorCount`, which ignores the process's affinity on Windows PowerShell. It now
  counts the live mask. The three pinned sidecars were corrected from their recorded mask
  (`0x5555`), with a key that says so, and CodeRabbit accepted that without a re-run.
- **The thread-order nitpick was rejected.** The ordering effect it describes cannot turn MKL's 2.4×
  into OpenBLAS's 0.15× in the same session.
- **Local reviews before each push** found more:
  - both runners ran preflight as report-only and measured anyway; they now enforce it unless
    `NO_GATE=1` is set;
  - `--min-time inf` never finished;
  - `atoi` read `4junk` as 4;
  - the Windows runner hid preflight's reason for refusing an arm;
  - the page stated the hand-off mechanism as fact.
- **The second GitHub review** found that GNU `nproc` honours `OMP_NUM_THREADS`. `preflight.sh` could
  therefore record 8 CPUs for a run pinned to 1, and let an oversubscribed run through. Fixed in
  `preflight.sh`, for every harness, and covered by the preflight contract test. The committed i7
  record was pinned to 8 CPUs and is not affected.
- **The last review** was on demand, at $0.75, and found nothing. CI passed on every check.

## Findings worth keeping

- **Compare libraries on the same hardware before blaming the hardware.** MKL scaling on the same
  cores is what ruled the machine out.
- **A per-call overhead shows as a dip that fades with n.** Sweep n before reading one size's ratio.
- **`Environment.ProcessorCount` and `nproc` both lie about affinity.** The first ignores the mask
  on .NET Framework; the second honours OpenMP's variables. Count the mask itself.
- **Run long Windows jobs detached from ssh** (`Win32_Process.Create`). An ssh drop killed the
  first runner mid-configure.

## Next

- **Issue 1063:** close it with the notes, or run OpenBLAS on Linux on the Ryzen 9 (WSL or a Linux
  boot) to separate the Windows thread server from the Zen 4 cores.
- **The older Windows sidecars** recorded `cpu_affinity` from `ProcessorCount` as well. Those runs
  are pinned (their `bench_cpus` says so), but their counts read 16. They were left as they are.
