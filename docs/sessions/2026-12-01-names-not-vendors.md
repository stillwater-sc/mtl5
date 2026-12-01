# Session: accelerator backends by name, not by vendor

**Date**: 2026-12-01 (the previous log is `2026-11-30-five-twenty-seven-and-the-space-between.md`)
**Duration**: Restructuring the GPU work into an umbrella and six issues, a design doc for the accelerator core, its naming, and the core's first PR. Two MTL5 PRs: #1023 and #1024. Issues #1016–#1022 opened; #225, #251, #1017 and #1019 rewritten.
**Participants**: Theodore Omtzigt (Ravenwater), Claude Code

## Objective

- **Explain a CI failure** (run #2423) and track it.
- **Split the GPU backend.** #225 was CUDA-only, while the lab has one Jetson but several AMD and Qualcomm GPUs. Make #225 the umbrella, with an issue per programming model, Intel (OpenVINO or not) and Apple included, and prepare for the KPU.
- **Ground the design in prior art:** what Eigen, Blaze and Armadillo do, and the two references to track, Kokkos and `std::linalg`.
- **Write the architecture doc**, with names that carry no vendor.
- **Implement the core** (issue 1017), full cycle.

| PR / issue | What | Result |
|---|---|---|
| #1016 | intermittent terminate in `op_test_sylvester` on the scalable-SVE2 g++-13 lane | opened |
| #1017–#1022 | vendor-neutral core; CUDA; AMD (HIP); Intel (oneMKL SYCL); Apple (Metal/MPS); Qualcomm (OpenCL/Vulkan) | opened; #225 is the umbrella |
| #1023 | `docs/design/accelerator-backend-architecture.md` | ffaae10 |
| #1024 | device memory kinds over a runtime, and explicit transfers (issue 1017, part 1) | 4f5b36a |

## What was built

- **The issue structure.** #225 tracks every backend: shared rules, a checklist, an FP64-per-device table, and an order (#1017 first, then the Jetson or Metal).
  - **OpenVINO is not the Intel route.** It runs inference graphs and has no BLAS/LAPACK API; #1020 targets oneMKL's SYCL interface.
  - **#1019 records the Ryzen NUCs.** The 8845HS and 8945HS share the Radeon 780M (`gfx1103`), which ROCm does not officially support. rocBLAS ships no tuned kernels for it, and the usual workaround is `HSA_OVERRIDE_GFX_VERSION=11.0.0`. They suit development, not a reference platform.
- **#1023, the design doc.** Memory kinds over a runtime, mdspan-style handles, `copy(src, dst)`, placement from the operands' spaces, compile-time dispatch keys, domain flow on the KPU, testing with emulated runtimes, and a comparison with Kokkos and `std::linalg`/`mdspan`. Every Kokkos, `std::linalg` and `mdspan` claim in it was checked against its documentation first.
- **#1024, the core's first part:**
  - `memory_space::device<R>`, `shared<R>` and `pinned<R>`, where `R` is the runtime that allocates the memory;
  - the `DeviceRuntime` concept, `runtime::none` and `runtime::preferred`;
  - `copy`, `copy_to` and `to_host` for `dense_vector` and `dense2D`;
  - the dispatch predicates `runtime_of_t`, `same_runtime_v` and `runtime_supports_v`;
  - host-backed emulated runtimes in the tests, and three new compile-fail tests.
  It is breaking: `device` and `unified` became templates, and `unified` was renamed `shared`. No peer repo named either.

## Decisions

The maintainer settled every name the design proposed:

- **Memory spaces name a kind, never a vendor.** The programming model appears once, as the runtime tag, and `runtime::preferred` lets application code name none.
- **`shared`, not `unified`.** `unified` confuses the hardware (one physical memory) with the programming model: a private Metal buffer on Apple's unified memory is still device-only.
- **`stream`, not `queue`.** The ordering object is in order; a SYCL queue is out of order by default, and Vulkan queue submissions may overlap.
- **`runtime::domain_flow`, not `kpu`.** The KPU is the execution engine and domain flow its programming model, both inside the fabric and across the tile sequences a larger problem runs as. #251 was reframed as "domain flow on the KPU", with `precision_policy<Input, Arithmetic, Accumulate, Output>`.
- **No `host_view`.** Shared and pinned memory are already host-accessible. Running on the host on purpose is a standard execution policy as the first argument, `mult(std::execution::par, A, x, y)`.
- **The core is split.** #1024 is the core; `handle_type` and the execution-policy argument come in later PRs, so issue 1017 stays open.

## Findings worth keeping

- **Neither Eigen, Blaze nor Armadillo moved its main matrices to the GPU.**
  - **Eigen:** runs inside your kernels (`EIGEN_DEVICE_FUNC`); only its Tensor module has GPU devices.
  - **Blaze:** has no GPU path.
  - **Armadillo:** offloads through NVBLAS or the separate Bandicoot library.
  - **Kokkos** is the real reference. Its spaces are per vendor; MTL5's take the vendor as an argument.
- **A Kokkos mirror can be the original.** `create_mirror_view` aliases when the host can reach the data, so code that wanted a copy mutates the original. MTL5 has only `to_host`, which always copies.
- **An `mdspan` handle need not be a pointer.** The standard requires `data_handle_type` only to be copyable and nothrow movable, which answers the Metal/OpenCL buffer question.
- **NVIDIA's HPC SDK 26.3 took `<linalg>` out of experimental,** with cuBLAS behind `-stdpar`. That is a second GPU route for MTL5 to benchmark against.
- **Addresses mean something only within one address space.** Equal numbers in host and device memory, or in two kinds of one runtime, can name different storage. `mtl::copy` compares addresses only when both sides are host-accessible or in the same memory space, and `DeviceRuntime` now states that rule.

## How the reviews went

- **#1023:** docs only. The merge waited for the maintainer's explicit go-ahead after the permission check blocked one inferred from the naming answers.
- **#1024, local reviews: three rounds, one valid finding each,** each fixed with a regression test that failed without the fix:
  1. overlapping views reached the runtime's `copy_bytes`, whose contract forbids overlap;
  2. the same-pointer shortcut compared a host and a device address;
  3. the shortcut and the overlap check also compared two kinds of one runtime.
  The emulated runtime now copies forward on overlap, so a contract break shows up as a wrong result.
- **#1024, GitHub review:** two findings, both fixed:
  - an outside-diff `memory_space::device` left in the `dense_vector` doc;
  - missing 1×1 and empty-matrix `copy` tests.
  The maintainer requested the re-review by hand so it ran alongside CI, instead of waiting for CI and paying for an on-demand review. It had no actionable comments.

## Lessons

- **Name the abstraction after what the user reasons about.** The first draft named the KPU's runtime after the chip. The maintainer's correction (programming model, not engine) made every row of the runtime table consistent.
- **Check claims about other libraries before they go into an issue.** Three details in #1017's first draft were wrong: `scaled` and `conjugated` are functions, Kokkos's asynchronous `deep_copy` is ordered per instance, and the authorship of the reference implementations was unverified.
- **An address comparison needs an address-space argument.** All three local findings on #1024 were the same mistake at growing scope; the contract now says which addresses can be compared.
- **Request the review alongside CI.** Waiting for CI before asking CodeRabbit serializes two independent steps.
