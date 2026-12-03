# Session: device benchmarks, and faster factorizations on Apple silicon

**Date**: 2026-12-02 to 2026-12-03 (continues `2026-12-02-factorizations-cuda-and-hip.md`)
**Duration**: Device-backend benchmarks and their page (issue 1034), the first real-GPU sessions (Jetson Orin, Mac mini M2), then the slow factorizations those sessions exposed (issues 1036 and 1040). Eight MTL5 PRs, #1035 to #1044.
**Participants**: Theodore Omtzigt (Ravenwater), Claude Code

## Objective

- **Measure the device backends against the host** on real GPUs: the Jetson Orin (CUDA) and an Apple M2 Mac mini (Metal).
- **Publish the comparison** as a page, with charts.
- **Fix what the numbers showed:** Cholesky on Metal ran at 5.9 GFLOP/s at n = 2048, and the LAPACK paths copied row-major matrices element by element.

| PR | What | Result |
|---|---|---|
| #1035 | `mtl5_bench` `accel` area and `backends_page.py` (issue 1034, part 1) | 3ebe7cd |
| #1037 | first CUDA (jetson-orin) and Metal (mac-mini-m2) device sessions | 885e0c9 |
| #1039 | row-major LAPACK Cholesky in place, no copy (issue 1036) | 0d6b5d9 |
| #1038 | Metal Cholesky on the host when LAPACK is linked (issue 1036, part 1) | cde2d87 |
| #1041 | charts on the device backends page (issue 1034) | 29bf267 |
| #1042 | Metal Cholesky in blocks on the GPU, host below n = 6144 (issue 1036, part 2) | 2fe450c |
| #1043 | Metal session rerun with the faster Cholesky | 0f5d26d |
| #1044 | row-major LU and QR transposed to and from LAPACK in tiles (issue 1040) | 900dc71 |

## What was built

- **#1035, device benchmarks.** `mtl5_bench` gains an `accel` area when a device backend is linked: gemm, gemv, LU and Cholesky in f32 and f64, each in four spaces.
  - **The four spaces:** host, device, shared, and copy (copy in, compute, copy back).
  - **Checks and skips:** results are checked against long-double references. A type the runtime lacks (f64 on Metal) is listed as skipped.
  - **`platform.sh --variants cuda|metal|hip`** builds with the system BLAS and LAPACK and runs only the `accel` area.
  - **`backends_page.py`** generates `docs/benchmarks/backends.md` from each machine's newest device session. `bench-data.yml` fails when the page is stale.
- **#1037, first sessions.** Both are medium class.
  - **jetson-orin:** CUDA 12.6, OpenBLAS host, 120 of 120 checks.
  - **mac-mini-m2:** Metal, Accelerate host, 75 of 75 checks, 45 f64 entries skipped.
  - The Mac was renamed `SW-MAC-MINI-M2` and rerun, so the published sidecars carry a lab hostname.
- **#1041, charts.** A log-log SVG chart above each table: GFLOP/s against n.
  - **Encoding:** one colour per machine; solid for the CPU, dashed for device memory, dotted for the copy space. Shared memory stays in the tables only.
  - **Labels:** direct labels at the line ends, plus a two-row legend.
  - **Output:** standard library only and deterministic, so `--check` covers the SVGs too.
- **#1039, row-major Cholesky without the copy.** Read as a column-major buffer, a row-major `A` is `A^T`, whose upper triangle holds `A`'s lower triangle. So `potrf('U')` on `A`'s own storage gives `L` in place. M2, Accelerate, f32, n = 2048: 97 to 583 GFLOP/s.
- **#1038 and #1042, Metal Cholesky.** `MPSMatrixDecompositionCholesky` on a whole matrix is slow: 5.9 GFLOP/s at n = 2048, against 2700 for MPS gemm.
  - **The blocked version:** MPS's Cholesky now handles only the diagonal blocks (nb = 64, or 128 from n = 4096). MPS's triangular solve does the panels and MPS gemm the trailing update.
  - **Speed without LAPACK:** 112 GFLOP/s at n = 2048 and 282 at 4096.
  - **The LAPACK hand-off:** with LAPACK linked, a matrix below `interface::metal::cholesky_gpu_min_order` (6144) is factored on the host. 6144 is where the GPU overtook Accelerate on the M2.
  - **Trace:** the dispatch trace counts the hand-off as `potrf_metal_host`.
- **#1043, rerun.** The Mac session from 2fe450c. Cholesky f32 at n = 2048, 1 thread: host 95.7 to 576 GFLOP/s, device 5.94 to 301.
- **#1044, LU and QR.** The row-major LAPACK paths now copy with `detail::transpose_copy`, in 32 × 32 tiles over the raw arrays. M2, f32, n = 2048: LU 38.0 to 16.8 ms, QR 79.3 to 57.8 ms.

## Decisions

- **Issue 1036, option 3:** take the host LAPACK route now and also build the blocked GPU Cholesky. The threshold is a public variable, so another machine can move it.
- **Issue 1040, option 1:** a cache-blocked transpose. Factoring `A^T` (LU with column pivoting, or `gelqf` for QR) would change what the factorizations return.
- **Not every element-wise copy changed.** `schur.hpp` and `eigenvalue.hpp` copy through the accessor too, but their factorizations cost far more than the copy. `gemmt` and `symm` pass strides and make no copies.
- **#1021 and #1040 closed** by the maintainer.
- **#1019's GPU run goes to a rented cloud AMD GPU.** The two Ryzen NUCs run Windows 11, and their Radeon 780M (gfx1103) is not an official ROCm target.
- **Mac lab name:** `SW-MAC-MINI-M2`, published as machine `mac-mini-m2`.

## Findings worth keeping

- **Accelerate is Apple's BLAS and LAPACK.** It runs on the CPU's vector units and the AMX coprocessor, and beat MPS's Cholesky at every size up to n = 5120 on the M2. It dips at n = 4096, probably from the power-of-two leading dimension.
- **The order inside a transpose tile matters at power-of-two sizes.** Reading the source contiguously and writing with the stride took 12.7 ms for f32 at n = 2048 on the M2, against 2.0 ms at n = 2047. The strided writes all land in the same cache sets. Writing the destination contiguously and reading with the stride takes 2.5 ms. x86-64 behaved the same, and 32 beat 8, 16 and 64.
- **Accelerate's `geqrf` depends on the buffer, not only its contents.** The same matrix in a `std::vector` scratch and in a `dense2D`'s own storage gave a `tau` differing in the last bit. A row-major result therefore equals the column-major one only to rounding. It is still bit for bit what it was before #1044, because the scratch is the same kind of buffer.
- **MPS has no status-buffer offset.** The blocked Cholesky uses one status buffer per diagonal block and reports the first nonzero.
- **On the Mac, zsh does not split `$FLAGS`.** One unquoted variable kept LAPACK off a whole build. Pass flags separately and confirm `MTL5_HAS_LAPACK` in `flags.make`.

## How the reviews went

- **#1038:** two doc findings, on where the Metal page says operands decide placement. Both valid.
- **#1041:**
  - Sizes were spaced by index, not log n.
  - A machine with two runtimes got two colours.
  - A claim that shared memory tracks device memory was contradicted by the Jetson's own Cholesky.
  - A lone label could be pushed off the plot.
  - All were valid and fixed with tests.
- **#1042:** a test gap. Nothing checked that the GPU's own status was zero, since a failure falls back to the host and passes anyway. Fixed by calling `mtl5_metal_spotrf` directly in the test.
- **#1044:** no findings locally or on GitHub. The one CI failure was the test's own claim of exact equality on Accelerate; see above.
- **Paid reviews this session included** $0.50 on #1041, $0.25 on #1042 and $0.50 on #1044.
- **#1043** was data only, with `@coderabbitai ignore`.

## Lessons

- **Benchmark before optimizing a backend.** The device page found both slow paths: an MPS routine 25 times slower than its LU, and copies as costly as the factorization.
- **Time the pieces separately when a fix doesn't help.** The first transpose more than doubled LU's speed at n = 1024 and changed nothing at 2048. Timing the transpose alone at n = 2047, 2048 and 2049 found the aliasing in one run.
- **Check exactness claims on every LAPACK in CI.** Exact equality held with OpenBLAS locally and failed with Accelerate on macOS.
- **`pr-watch.sh` reads an old "rate limited" reply as current.** It exited at once with `refused=1` while CodeRabbit's summary said "review in progress". Check the summary, then wait on a review of the head commit directly.
- **Another session's build blocks yours.** A `-j16` build in `build_clang` from another session was running. Waiting on `pgrep` for `cc1plus` and `cmake --build`, and measuring on the Mac meanwhile, kept to one build at a time.
