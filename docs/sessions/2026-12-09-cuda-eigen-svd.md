# Session: the symmetric eigensolver and the SVD on CUDA (issue 1087)

**Date**: 2026-12-09 (continues `2026-12-08-lapack-thread-scaling.md`)
**Duration**: One PR, from the issue to the merge: #1090.
**Participants**: Theodore Omtzigt (Ravenwater), Claude Code

## Before it: closing out 5.29.0 and the GPU issues (2026-12-08)

- **Issue 1063** was closed with its notes. The Linux-on-the-Ryzen run was not possible: the Ryzen machines are Windows-only. The session log was corrected (#1085).
- **MTL5 5.29.0** was released: #1086, tagged `v5.29.0` on `0cab8b7` after main's CI passed.
- **Issues 1018 and 1022 were closed**, with their remaining work in two new issues:
  - **#1087, CUDA part 2:** eigenvalues and the SVD, a discrete card, and two GPUs;
  - **#1088, Vulkan part 3:** faster GPU-side factorizations, and the other Adreno targets.

  The CUDA page now records the Jetson run of 2026-12-02 (#1089).

## Objective

The eigensolver and SVD part of issue 1087: `eigenvalue_symmetric`, `eigen_symmetric` and `svd` on CUDA memory. The discrete-card and two-GPU runs need hardware that isn't available here, so the issue stays open.

## What was built (PR #1090)

- **`interface::cuda::syevd`** gives the eigenvalues, and optionally the eigenvectors, of the symmetric matrix in `A`'s lower triangle. For a row-major `A`, that is the upper triangle of its stored transpose.
- **`interface::cuda::gesvd`** computes the SVD through `cusolverDn<t>gesvd`.
  - `gesvd` takes only `m >= n`, so the matrix it factors is `A` or `A^T`, whichever is tall. For `A^T = U' S V'^T`, U and V are exchanged.
  - A wide row-major `A` and a tall column-major one need no transpose.
  - Only the vectors a form returns are computed.
- **The finiteness check:** `cublas<t>asum` runs over `A` on the GPU, in int-sized pieces. Only a non-finite sum, which a large finite matrix can also give, makes the host read `A` and check entry by entry.
- **Dispatch,** as for LU:
  - Shared memory reaches the backend from inside the host overloads.
  - Device memory gets overloads constrained `requires (dispatches && !FieldMatrix<M>)`.
  - The trace counts `syevd_cuda` and `gesvd_cuda`.
- **`eigen_symmetric`'s result** became a named aggregate, so the device overload returns the same type.

## Testing

- **On the Jetson Orin Nano** (CUDA 12.6, gcc 11.4), the whole CUDA suite passed, 4730 assertions. The new tests check:
  - eigenvalues against the host, eigenpair residuals and orthonormality;
  - the SVD forms on tall, wide and square matrices, against the host's singular values, by reconstruction and orthonormality;
  - NaN and infinity, a finite matrix whose `asum` overflows, a non-square matrix, and empty matrices.
- **Three mutants** each failed the new tests: the wrong triangle (166 failed assertions), U and V not exchanged (5), and no finiteness check (8).
- **On the host,** the eigen and SVD tests passed with gcc (18, with LAPACK) and clang (9).
- **CI's CUDA lane** compiled and loaded the tests on x64.

## Review

- **CodeRabbit's local review** found that the tests' error measures used `std::max(e, |r|)`, which drops a NaN. They now return infinity for one, and a test checks that.
- **The GitHub review** of the head found nothing. CI passed on every check.

## Decisions

- **PR housekeeping** (the maintainer, 2026-12-09): every PR is assigned to Ravenwater and added to the MTL5 project as "In progress" when it opens, then set to "Done" when it merges.
- **evk-iq8275** is a new Qualcomm target: an IQ-8275 EVK with an Adreno 623 running Qualcomm's own stack (KGSL, Adreno Vulkan 1.2 and OpenCL, QNN with GPU and HTP backends). It belongs to #1088. It has no compilers, and `vulkaninfo` fails against its driver's older loader interface.

## Next

- **Issue 1087:** the discrete-card and two-GPU runs, on a cloud instance with two NVIDIA GPUs.
- **Issue 1088:** evk-iq8275:
  - cross-build the Vulkan tests and benchmarks for it;
  - see whether MTL5's Vulkan instance comes up on Qualcomm's driver;
  - try QNN's GPU backend on the board.
