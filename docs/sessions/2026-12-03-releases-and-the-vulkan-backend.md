# Session: 5.28.0, mtl5-python 5.28.0, and the Vulkan backend

**Date**: 2026-12-03 (continues `2026-12-02-device-benchmarks-and-faster-factorizations.md`)
**Duration**: Release 5.28.0 and its downstream check, the matching mtl5-python release, then issue 1022 part 1: a Vulkan compute backend for Qualcomm Adreno, tested on an Arduino Ventuno Q. One CI flake (issue 1016) recurred on the way.
**Participants**: Theodore Omtzigt (Ravenwater), Claude Code

## Objective

- **Cut 5.28.0** once every peer repository builds and passes against the candidate.
- **Release mtl5-python 5.28.0** against it.
- **Start issue 1022:** choose the compute API for Adreno GPUs, with a target device, and run `mult` on the GPU. Issue 1019's AMD run waits: no cloud GPUs were available.

| PR | Repository | What | Result |
|---|---|---|---|
| #1045 | mtl5 | session log of 2026-12-02 | a10a731 |
| #1046 | mtl5 | `chore(release): 5.28.0` | 89bcb97, tag `v5.28.0` |
| #218 | mtl5-python | MTL5 pinned to v5.28.0 | 7ea1181, tag `v5.28.0`, on PyPI |
| #1047 | mtl5 | the Vulkan backend (issue 1022, part 1) | 1e86859 |

## What was done

- **5.28.0.** MINOR, for the `feat` and `feat!` commits in the range.
  - **Downstream sweep first.** All nine peers built and passed against the installed candidate:

    | Peer | Result |
    |---|---|
    | mp-blas | 18/18 |
    | mp-dsp | 65/65 |
    | mp-ir | 4/4 |
    | mp-iterative | 17/17 |
    | mp-numerics | 10/10 |
    | mp-ode | 1/1 |
    | mp-spice | 1/1 |
    | mtl5-python | 2768 passed |
    | mp-dsp-python | 1714 passed |

  - **The release run:** the release workflow's version check matched (CMake fallback 5.28.0, tag 5.28.0), and the GitHub release is published.
- **mtl5-python 5.28.0** (#218).
  - **The pin:** `GIT_TAG` moved to v5.28.0 and the package version to 5.28.0. The `find_package` floor stays at 5.27.0, since no binding needs 5.28, as in the v5.20.0 bump.
  - **Links:** the MTL5 links in the examples index and 21 notebooks move to the new tag.
  - **Tests:** built against the tag through FetchContent, the suite gave 2863 passed and 5 skipped.
  - **One CodeRabbit finding:** the index said every build uses v5.28.0, but an installed 5.27+ satisfies `find_package` first. The wording was fixed.
  - **The release:** tagged by hand on 7ea1181, as minor releases are, and the `release: published` event built the wheels and published 13 files to PyPI. The docs deploy failed once at GitHub Pages and passed on rerun.
- **The Vulkan backend** (#1047, issue 1022 part 1).
  - **The board.** An Arduino Ventuno Q: Qualcomm QCS8300 ("Monaco") with an **Adreno 623**, Ubuntu 24.04, kernel 6.8 qcom. Its GPU runs on the upstream `msm` driver with Mesa 25.2.8's Turnip, at Vulkan 1.3. It has no FP64, has fp16 and int64, and its 11.2 GiB heap is device-local and host-visible.
  - **The decision: Vulkan.** Qualcomm's OpenCL needs the `kgsl` driver, which the board doesn't run, and rusticl is younger on Adreno. Vulkan also carries to Windows on Snapdragon X and Android. The decision and the device are recorded in `docs/architecture/vulkan-backend.md`.
  - **The probe first.** A tiled `sgemm` compiled by `glslc` and dispatched through unified memory matched a double-precision reference at n = 64 to 2048, at 12.6 GFLOP/s at n = 2048.
  - **What landed:**
    - `MTL5_WITH_VULKAN` builds `MTL5::vulkan` from `src/mtl5_vulkan.cpp`. The shaders in `src/vulkan/` are compiled by `glslc` and embedded by `cmake/EmbedSpirv.cmake`.
    - `runtime::vulkan` provides `device` and `shared` memory, named by a buffer and an offset as Metal's are.
    - `mult` runs on the GPU for `dense2D<float>` and `dense_vector<float>`, with strided shaders, so no orientation needs a transposed copy.
    - Failure handling, fault injection for the tests, and a docs page with the on-board procedure.
  - **CI on lavapipe.** The issue expected no hosted CI. Mesa's lavapipe implements Vulkan on the CPU, so the new `Linux x64 Vulkan (lavapipe)` lane runs the tests in full on every PR.
  - **Final state:** 19 test cases, 226 assertions, passing on the Adreno 623 and on the board's lavapipe with gcc 13.3 and clang 18, in Release and Debug.

## Decisions

- **Issue 1022: Vulkan compute,** for the Adreno 623 on Turnip. The option is named for the API, not the vendor, since nothing in the backend is Adreno-specific.
- **Issue 1019's AMD GPU run is on hold.** No cloud GPUs were available.
- **The flaky Sylvester test goes on #1016,** not a new issue. The maintainer asked for the new occurrence to be added there as a comment.
- **Merge rule held throughout:** "merge it when clean" meant CI green, CodeRabbit's review of the head commit with no findings, and no open threads.

## Findings worth keeping

- **lavapipe makes a GPU backend testable on hosted Linux.** CI installs `mesa-vulkan-drivers`, `libvulkan-dev` and `glslc`, and the same tests run as on the board, with `MTL5_REQUIRE_VULKAN=1`. Timing and driver behaviour still need the board.
- **An integrated GPU hides the discrete-GPU paths.** On the Adreno and on lavapipe every memory type is host-visible, so device buffers were always mapped and the staging and transfer-command paths never ran. A switch (`mtl5_vulkan_set_device_mapping(0)`) turns the mapping off so the tests take those paths.
- **Fault injection covers what a working device never does.** `mtl5_vulkan_inject_fault` makes the next allocation run out, or the next fence reset fail, so the tests can tell `std::bad_alloc` from `std::runtime_error` and confirm the backend keeps working after each.
- **Vulkan's guaranteed minimums matter on real devices.** 128 invocations per workgroup, so `sgemm` uses 16 × 8 threads for a 16 × 16 tile. A 64-byte mapping alignment, so shared memory holds types aligned to 64 or less. A failed create leaves its output undefined, so handles are stored only on success.
- **Ubuntu 24.04's clang has no `clang-scan-deps`.** CMake's Ninja generator wants it for any C++20 target. MTL5 uses no modules, so the board's clang build sets `-DCMAKE_CXX_SCAN_FOR_MODULES=OFF`.
- **Catch2 3.5.2 prints `0 passed | N skipped` when every case skips,** so ctest's skip regex matches. A compile-time-only test case should still end with `require_vulkan()`, or a run without a device reports Passed instead of Skipped.

## CI flake: issue 1016 again

- **What happened.** On #1047 at 26b2d8b, `op_test_sylvester` aborted on the `Linux ARM64 Highway native, NEON_BF16 (g++-13)` lane. The case "a scale factor that would underflow is reported" threw the expected `std::overflow_error`, but the exception never reached `REQUIRE_THROWS_AS`, and the process called `std::terminate`.
- **Not the PR.** That lane doesn't build the Vulkan backend, the previous commit passed, and the rerun passed.
- **What it adds to #1016,** first seen 2026-12-01 on the scalable-SVE2 lane:
  - It isn't specific to scalable SVE, since this lane doesn't keep it.
  - It isn't sccache: 0 cache hits in this job.
  - The two runs had the same runner image and hardware.
  - The lane had passed in all 39 earlier runs scanned.
  - 0 aborts in 50 runs on the board's Cortex-A78C with GCC 13.3, which has no SVE.
- **Where it's recorded:** a comment on #1016.

## How the reviews went

- **#1046 and #218:** the release PR had no findings. #218 had one finding, valid.
- **#1047 took many rounds.** Each round found smaller edge cases in the failure paths, and none found a bug in the shaders or in the success path.

  | Round | Findings | Fixed |
  |---|---|---|
  | 10 local reviews (`coderabbit review --committed`) | 30 | all |
  | GitHub review at 7a85e11 | 10 inline, 1 outside the diff | the 10 inline; the outside-diff one was invalid (see below) |
  | follow-up on one thread | 1 | yes |
  | GitHub review at 9e7f17d | 7 new | all |
  | GitHub review at c978a5d | 2 | both |
  | GitHub review at 47871f6 | 1 | yes |
  | GitHub review at 523ebd6 | 0 | merged |

- **The invalid finding** claimed Catch2 omits `0 passed` when every case skips. The board's output showed otherwise, and the reply quoted it.
- **Recurring themes:**
  - Checking every Vulkan result.
  - What a failed or lost submission may still be using.
  - Exhaustion versus other failures.
  - Borrowed and derived-bundle result types.
  - Older headers.
- **Paid reviews:** $0.25 on mtl5-python #218 and $0.75 on #1047 at 47871f6.

## Lessons

- **Probe the device before planning.** Ten minutes of `vkprobe` and a hand-written `sgemm` settled the API, the memory model, the FP64 question and the CI option before any MTL5 code was written.
- **A long review tail on a new backend is mostly failure paths.** Writing the error, loss and cleanup rules down first would have saved rounds: what each failure raises, what a lost device frees, and what stays owned when an exception escapes.
- **Check the watcher's head before acting.** `pr-watch.sh` once reported a review of the previous head because it read the PR before the push registered. Comparing its `head=` with `gh pr view` caught it.
- **Search for an existing issue before filing.** The "new" Sylvester flake was already #1016, so the occurrence went there as a comment.

## Next

- **The backend benchmark** gets a Vulkan variant (`platform.sh --variants vulkan`, the `accel` area), and the docs site's backends page gets the Adreno session.
- **`/full-cycle 1026`.**
- **Issue 1022 part 2:** faster shaders, LU and Cholesky as MTL5 shaders, and runs on Windows on Snapdragon X and Android.
