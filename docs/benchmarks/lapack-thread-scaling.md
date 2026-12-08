# LAPACK thread scaling on Windows

On the Ryzen 9 8945HS, the `blas` build of the CPU comparison
([Unified-memory CPUs](unified-memory-cpus.md)) gets **slower** on the LAPACK
factorizations when it goes from 1 thread to 8. Its BLAS-3 kernels scale. The
i7-12700K, with OpenBLAS and the same operations, scales on all of them at the
card's sizes, by 1.1× to 3.4× (issue 1063).

| operation (medium card) | Ryzen 9, 1 thread | Ryzen 9, 8 threads | 8 / 1 | i7, 8 / 1 |
|---|---:|---:|---:|---:|
| gemm f64 (512³) | 58.7 | 394 | 6.7× | 6.8× |
| LU f64 (512²) | 22.0 | 9.95 | **0.45×** | 2.0× |
| Cholesky f64 (512²) | 26.0 | 15.5 | **0.60×** | 3.4× |
| QR f64 (512²) | 17.1 | 15.4 | **0.90×** | 1.5× |
| symmetric eigenvalues f64 (256²) | 10.4 | 5.14 | **0.49×** | 1.1× |
| SVD f64 (256²) | 33.7 | 27.0 | **0.80×** | 1.1× |

GFLOP/s, from the `cba61d3` sessions. This page finds the cause:

- **It is OpenBLAS's threaded LAPACK on this machine, not the machine.** At
  8 threads each call costs milliseconds more than at 1 thread, at every
  thread placement tried. MKL, on the same machine with the same pinning,
  scales at every size.
- **The overhead is paid on every call, and grows more slowly than the work,
  so it fades with n.** LU breaks even near n = 1024 and runs 2.8× faster at
  2048. The medium card's 256 and 512 are
  below the break-even.
- **The core type that `DYNAMIC_ARCH` picks for Zen 4 is part of it.** Forcing
  OpenBLAS's Haswell kernels roughly doubles LU and Cholesky at 8 threads, but
  they still lose to 1 thread at 256 and 512.

## The measurement

`benchmarks/bench_lapack_threads` calls the routines MTL5 dispatches its dense
factorizations to: `dgetrf`, `dpotrf`, `dgeqrf`, `dsyev` (eigenvalues only) and
`dgesdd` (singular values only), with `dgemm` as the control. It calls them
directly on column-major buffers, so neither MTL5's row-major transposes nor its
thread pool is timed. One process sweeps the vendor's thread count (1, 2, 4, 8)
through the vendor's own call, over n = 256 to 2048. Each cell is the median of
3 samples of at least 0.2 s each.

`benchmarks/run_lapack_threads.ps1` built and ran it on the Ryzen 9 (Windows
11, MSVC 19.52) under the platform profile's clock policy (a copy of the
Balanced scheme at 100% processor state, EPP 0), against the two libraries the
machine has:

- **OpenBLAS 0.3.34**, the official Windows binary (`DYNAMIC_ARCH`, which
  picks its `Cooperlake` kernels on Zen 4);
- **MKL 2026.1** through `mkl_rt` (the pip `mkl-devel` wheel).

Each library ran in three arms:

- **pinned:** one logical CPU per core (0, 2, …, 14), as the platform sessions
  run.
- **all:** all 16 logical CPUs.
- **unpinned:** no affinity mask and no `OPENBLAS_NUM_THREADS` or
  `MKL_NUM_THREADS`, so the library sizes its thread pool itself. The binary
  still sets each cell's thread count (1, 2, 4, 8), as in the other arms: this
  arm removes the affinity restriction, not the sweep.

A fourth OpenBLAS run, pinned, set `OPENBLAS_CORETYPE=Haswell`. The i7-12700K
reference is `benchmarks/run_lapack_threads.sh` with the distribution's
OpenBLAS 0.3.32 (pthreads, `DYNAMIC_ARCH`, Haswell kernels), pinned to one
logical CPU per P-core. Its clocks were not pinned (no root: intel_pstate
`powersave`, recorded in the sidecar); its rates carry that uncertainty, which
was not measured.

Data: `benchmarks/data/ryzen-9-8945hs/lapack_threads/20261208T190602Z/` and
`benchmarks/data/i7-12700k/lapack_threads/20261208T185635Z/`, each CSV with
its sidecar. The commits are `0a9b264` (Ryzen 9) and `f1e0139` (i7).

## 8 threads against 1, by n

The rate at 8 threads divided by the rate at 1, pinned. Below 1.00 the
8-thread call is slower.

| operation | n | OpenBLAS, Ryzen 9 | OpenBLAS (Haswell kernels), Ryzen 9 | MKL, Ryzen 9 | OpenBLAS, i7 |
|---|---:|---:|---:|---:|---:|
| gemm | 256 | 3.80 | 3.48 | 5.35 | 5.79 |
| | 512 | 5.17 | 4.72 | 4.97 | 6.78 |
| | 1024 | 7.42 | 7.39 | 5.61 | 7.21 |
| | 2048 | 7.29 | 7.29 | 6.72 | 7.10 |
| LU | 256 | **0.15** | **0.26** | 2.37 | 1.45 |
| | 512 | **0.36** | **0.69** | 4.84 | 2.52 |
| | 1024 | 1.37 | 2.30 | 6.30 | 4.65 |
| | 2048 | 2.82 | 5.13 | 6.41 | 6.00 |
| Cholesky | 256 | **0.29** | **0.45** | 1.75 | 1.20 |
| | 512 | **0.44** | **0.86** | 4.01 | 2.68 |
| | 1024 | 1.05 | 1.90 | 7.08 | 3.97 |
| | 2048 | 2.24 | 3.50 | 8.87 | 5.21 |
| QR | 256 | **0.56** | **0.53** | 3.93 | 0.90 |
| | 512 | **0.89** | **0.83** | 7.20 | 1.50 |
| | 1024 | 1.35 | 1.29 | 6.96 | 2.14 |
| | 2048 | 2.25 | 2.27 | 7.65 | 3.04 |
| symmetric eigenvalues | 256 | **0.49** | **0.46** | 1.33 | 1.04 |
| | 512 | **0.53** | **0.52** | 2.15 | 1.37 |
| | 1024 | **0.91** | **0.93** | 2.85 | 2.04 |
| | 2048 | 1.96 | 2.09 | 4.45 | 2.93 |
| SVD | 256 | **0.79** | **0.77** | 1.14 | 0.88 |
| | 512 | **0.94** | **0.94** | 2.13 | 0.99 |
| | 1024 | 1.13 | 1.15 | 2.87 | 1.55 |
| | 2048 | 1.82 | 1.93 | 3.62 | 2.74 |

The direct calls reproduce the platform session: LU at 512 is 0.36 here and
0.45 on the card, whose MTL5 call also times the serial row-major copies, the
same at both thread counts.

The i7 does not scale everywhere either: its QR and SVD at 256 (0.90 and 0.88)
and its SVD at 512 (0.99) stay just below 1. Its worst case is 0.88, against
the Ryzen 9 OpenBLAS's 0.15.

## The cost is per call

Pinned OpenBLAS: the time an 8-thread call takes beyond the 1-thread call of
the same problem. A negative entry means the 8-thread call is faster.

| operation | Ryzen 9, n = 256 | Ryzen 9, n = 512 | i7, n = 256 | i7, n = 512 |
|---|---:|---:|---:|---:|
| LU | +2.2 ms | +4.7 ms | −0.1 ms | −1.2 ms |
| Cholesky | +0.6 ms | +1.9 ms | −0.0 ms | −0.5 ms |
| QR | +1.0 ms | +1.2 ms | +0.1 ms | −1.5 ms |
| symmetric eigenvalues | +2.0 ms | +9.5 ms | −0.1 ms | −2.2 ms |
| SVD | +1.3 ms | +2.4 ms | +0.4 ms | +0.2 ms |

An LU of order 512 takes 2.7 ms on one Zen 4 core, so 4.7 ms of extra time per
call is more than the work it divides. The extra time grows with n at 256 and
512, so it is not a single fixed wake-up per call. A likely explanation, not
isolated here (no trace or profile attributes the time): a factorization hands
the team one panel and one update per block column, and each of those
hand-offs pays a cost on this build that a BLAS-3 call of the same order, one
hand-off, pays once. That would explain why `dgemm` and `dtrsm` scale where the
factorizations do not. The i7 runs the same
blocked algorithms, through OpenBLAS's pthreads thread server, and every
8-thread call at 512 except the SVD's is faster than its 1-thread call.

## Which candidate it is

Issue 1063 named three candidate causes:

1. **OpenBLAS's threaded LAPACK on Windows: confirmed as the source.** Every
   arm loses at 256 and 512 and recovers with n, as a per-call overhead that
   grows more slowly than the work does. MKL on the same cores and under the
   same clock policy scales from n = 256. Which part of OpenBLAS's threading
   pays the cost (the hand-offs above are the hypothesis) is not isolated.
2. **The affinity mask: ruled out.** The pinned, all-CPU and unpinned arms
   dip alike: LU at 512 is 0.36, 0.32 and 0.32. Placement matters elsewhere:
   with every logical CPU available, `dgemm` at 8 threads falls from 433 to
   232 GFLOP/s at 1024 in OpenBLAS, and from 291 to 200 in MKL, which suggests threads landing on
   SMT siblings. That is a reason to keep pinning the sessions, but it does not
   explain the dip.
3. **The `DYNAMIC_ARCH` kernel: a contributor.** On Zen 4 the binary picks
   its `Cooperlake` (AVX-512) kernels. With `OPENBLAS_CORETYPE=Haswell` (AVX2),
   LU and Cholesky are about twice as fast at 8 threads at every n, and
   Cholesky at 1 thread is up to 54% faster (at 256, less as n grows). The 8-thread calls still lose to
   1 thread at 256 and 512, and QR, the eigensolver and the SVD do not change.
   The kernel choice makes the 8-thread factorizations slower, perhaps through
   its blocking (not isolated), but it does not cause the dip.

The Windows thread server and the Zen 4 cores are not separated here: no Linux
runs on this machine (WSL was not available over the session's ssh). MKL
scaling on the same hardware is what rules the hardware out.

## What it means for the sessions

The Ryzen 9's `blas` column measures the OpenBLAS Windows binary. At the
medium card's sizes it is fastest on one thread. The page notes this under its
factorization tables and links here. The sessions are not changed. A 1-thread
LAPACK, or MKL as the machine's `blas` build, would change what that column
measures on one machine only.

## Reproducing

On the Ryzen 9, with OpenBLAS under `~\opt\OpenBLAS-<ver>` and MKL under
`~\dev\mkl-venv\Library`:

```powershell
$env:BENCH_MACHINE = 'ryzen-9-8945hs'
powershell -ExecutionPolicy Bypass -File benchmarks\run_lapack_threads.ps1 `
    --sizes 256,512,1024,2048 --threads 1,2,4,8 --reps 3 --min-time 0.2
# the kernel arm
$env:VENDORS = 'openblas'; $env:ARMS = 'pinned'; $env:OPENBLAS_CORETYPE = 'Haswell'
powershell -ExecutionPolicy Bypass -File benchmarks\run_lapack_threads.ps1 `
    --sizes 256,512,1024,2048 --threads 1,2,4,8 --reps 3 --min-time 0.2
```

On Linux, from a build tree configured with `-DMTL5_WITH_BLAS=ON
-DMTL5_WITH_LAPACK=ON -DMTL5_BUILD_BENCHMARKS=ON`:

```bash
cmake --build build-openblas --target bench_lapack_threads
BUILD=build-openblas CPUS=0,2,4,6,8,10,12,14 BENCH_MACHINE=i7-12700k \
    benchmarks/run_lapack_threads.sh --sizes 256,512,1024,2048 --threads 1,2,4,8 --reps 3 --min-time 0.2
```
