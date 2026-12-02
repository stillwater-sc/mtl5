# Session: GPU factorizations, and the CUDA and HIP backends

**Date**: 2026-12-01 to 2026-12-02 (continues `2026-12-01-handles-and-metal.md`)
**Duration**: Metal LU and Cholesky (issue 1021, part 2), then full cycles on the CUDA backend (issue 1018) and the HIP backend (issue 1019). Three MTL5 PRs: #1030, #1031 and #1032.
**Participants**: Theodore Omtzigt (Ravenwater), Claude Code

## Objective

- **Finish Metal:** LU and Cholesky on MPS, the rest of issue 1021's acceptance list.
- **Full cycle on CUDA (#1018), then HIP (#1019).** No NVIDIA or AMD GPU was available; the maintainer plans cloud servers with representative GPUs, and possibly self-hosted runners depending on cost.

| PR | What | Result |
|---|---|---|
| #1030 | LU and Cholesky on Apple GPUs through MPS (issue 1021, part 2) | 2fb2cfd |
| #1031 | the CUDA backend, cuBLAS and cuSOLVER (issue 1018, part 1) | 57490ab |
| #1032 | the HIP backend, rocBLAS and rocSOLVER (issue 1019, part 1) | 0ac6ce5 |

## What was built

- **#1030, Metal factorizations.** `lu_factor`, `lu_solve`, `cholesky_factor` and `cholesky_solve` on MPS for `dense2D<float>` in Metal memory, in either orientation.
  - A column-major LU goes through row-major scratch (`MPSMatrixCopy` transposes); a column-major Cholesky is the upper factor of its stored transpose and needs none.
  - Passed on the GPU in the `macOS ARM64 Metal` lane on the first run, which confirmed the transposing copy and MPS's pivot convention.
- **#1031, CUDA.** `runtime::cuda` (`cudaMalloc`, `cudaMallocManaged`, `cudaMallocHost`) and the same five operations plus `mult` on cuBLAS and cuSOLVER, for `float` and `double`.
  - Header-only over C APIs: the host compiler builds it, no nvcc. `MTL5::cuda` is an interface target over `CUDA::cudart`, `CUDA::cublas` and `CUDA::cusolver`.
  - **The operations stopped naming backends.** `include/mtl/interface/device_dispatch.hpp` ORs the backends' predicates and picks the one that owns the operands; `mult`, `lu_*` and `cholesky_*` call only it. The factorization fallback moved to `interface/device_fallback.hpp`.
- **#1032, HIP.** `runtime::hip` and the same operations on rocBLAS and rocSOLVER, mirroring CUDA. It plugged into the dispatch layer with one clause per operation.
- **Both new backends have a CI lane** that installs the vendor toolkit (NVIDIA's and AMD's apt repositories), builds the tests with the host compiler and runs them to the skip, since hosted runners have no NVIDIA or AMD GPU.
- **Docs:** `docs/architecture/cuda-backend.md` and `hip-backend.md`; a Factorizations section on the Metal page; design doc phasing for all three.

## Decisions

- **CUDA directly, not through HIP.** Both issues left it open. The design doc already makes `runtime::cuda` and `runtime::hip` separate whatever HIP compiles for, so CUDA was written against CUDA and HIP targets AMD (`__HIP_PLATFORM_AMD__`).
- **rocBLAS and rocSOLVER, not hipBLAS and hipSOLVER,** for the HIP backend: one layer fewer, and the issue named rocBLAS.
- **A failed factorization is finished by the host.** Vendors report a failure without the pivot (MPS), or a different partial factor (blocked kernels), or miss a NaN pivot (cuSOLVER and rocSOLVER report only exact zeros). Every backend factors from a saved device copy, tests the diagonal as the host does, and on a failure lets the host routine factor the copy: codes and factors then match the host exactly.
- **Issues stay open for the GPU runs.** #1021's acceptance list is covered (left for the maintainer to close); #1018 and #1019 need a run on an NVIDIA and an AMD GPU.
- **Catch2 stays at 3.5.2** for now; an upgrade moves all 340 test targets and belongs in its own PR.

## Findings worth keeping

- **Vendor headers without the toolkit.** The CUDA 12.9 headers come from NVIDIA's pip wheels (`nvidia-cuda-runtime-cu12`, `-cublas-`, `-cusolver-`, plus `crt/` from `-nvcc-` and `nv/target` from `-cccl-`); ROCm 7.2.4's from AMD's apt `.deb`s unpacked with `dpkg-deb -x`. Both compile with plain gcc and clang. ROCm's `hip` package configuration additionally checks for `bin/hipcc`, `bin/hipconfig` (which must answer `--platform` with `amd`), `AMDDeviceLibs` and `amd_comgr`, though a host-compiler build runs none of them; in apt terms, `rocm-device-libs` is not in the closure of `hip-dev`, `rocblas-dev` and `rocsolver-dev`.
- **Catch2 3.5 exits with the number of failed assertions,** so its all-skipped code 4 is also four failures. An all-skipped backend test is recognized by its summary line (`SKIP_REGULAR_EXPRESSION`), in which `skipped` follows `passed` directly only when nothing failed.
- **Zero bytes are not always `T{}`.** Device memory cannot run a constructor, so the device runtimes accept only types whose value is all-zero bytes (`mtl::zero_fill_is_value_init`, with opt-in). Triviality is not the test: a pointer to member is trivial, yet its null is -1 under the Itanium ABI.
- **`assert` is not a bounds check in front of a GPU library.** The solves and then the products took sizes from one operand while the entry points checked the others only with `assert`; a release-build mismatch reached the library and read past an allocation. All device paths now throw `std::invalid_argument`.
- **cuBLAS and rocBLAS handles belong to a device,** so the caches are per thread and per device. `rocblas_status_perf_degraded` is success on a slower kernel.

## How the reviews went

- **#1030:** three doc findings on GitHub (shared vs device for a non-default accumulator, the shared path's assertion, fallback scope), all valid.
- **#1031:** nine local findings (non-square factors in the solves, per-device handles, managed-memory limits, a BLAS-build test assumption, docs), then on GitHub the zero-fill finding and the Catch2 exit-code finding, and locally the member-pointer case. One local finding was refuted: it claimed Catch2 3.5 omits `0 passed` from its summary, which a real run disproved.
- **#1032:** three local findings (`perf_degraded`, handle ownership, the missing `rocm-device-libs`), then on GitHub the product size checks, fixed in all three backends.
- **Paid reviews:** $0.25 on #1031 and $1.50 on #1032, where the included review was more than half an hour away; a $4.50 offer on #1032 was refused as over budget, and $0.50 offers were skipped when the included review was minutes away.
- **One CI failure was infrastructure:** Ubuntu's arm64 mirror was mid-sync; the job was rerun once its workflow finished.

## Lessons

- **Mutation-test a backend you cannot run.** Each stand-in (Metal, CUDA, HIP) implements the vendor API to its documented semantics; planting a bug per guarantee (uplo, pivot base, transpose flag, zero fill, NaN pivot, per-device handles, `perf_degraded`) showed which tests guard what, and found one guarantee no test covered (a NaN pivot in LU).
- **Stack a dependent PR as a draft.** #1031 was built on #1030's unmerged branch and opened as a draft, so CI ran without a review of #1030's diff; after #1030 merged, main's squash was byte-identical to the old tip, so every conflict resolved to the branch's side.
- **`pkill -f` matches its own shell.** A `pkill` and a new watcher in one command killed both; start the watcher in a separate call.
- **`--limit-seen` misses expiry and green CI.** Waiting on CI with a loop and then calling `cr-ondemand.sh` was reliable.
