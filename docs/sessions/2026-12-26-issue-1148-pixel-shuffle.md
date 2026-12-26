# Session: pixel_shuffle, the patch merge of vision encoders (issue 1148, part 1)

**Date:** 2026-12-25 to 2026-12-26

## Objective

Issue 1148 asks for the operations of a vision encoder that MTL5 does not have, for the vision encoder of branes-ai/synapse:
- `pixel_shuffle`, the patch merge;
- `add_rows`, the learned position embeddings;
- bidirectional `self_attention`.

The plan, decided at the start, is one PR per operation. Each PR carries the host op, the CUDA, HIP, Metal and Vulkan kernels and their tests. The order is `pixel_shuffle`, `add_rows`, `self_attention`, and the last one resolves the issue. This session did the first.

## What was done

| PR | Merged | What |
|---|---|---|
| #1179 | 2026-12-26 as `f4410f80` | `pixel_shuffle(X, grid_w, s, Y)` on the host and on all four GPU backends, with host and shared device tests |

- **What it computes.** `X` holds a `grid_w` × `grid_h` grid of patches, one row each: patch `(x, y)` is row `x + grid_w * y`. `Y` gets one row of `s² n` columns per `s` × `s` block. Row `bx + (grid_w / s) * by` holds patch `(bx s + dx, by s + dy)` at columns `(dy s + dx) n`. This is llama.cpp's `build_patch_merge_permute`, and it matches synapse's `pixel_shuffle` in `kernels/elementwise.hpp`.
- **The host op** is in `include/mtl/operation/pixel_shuffle.hpp`, included from `mtl.hpp`.
  - The shapes are checked before anything is written. It throws `std::invalid_argument` when the grid is not made of `s` × `s` blocks, when `Y` is the wrong shape, or when `s²` or `s² n` would overflow.
  - The copy works in any orientation and index base.
  - A `Y` that may share storage with `X` is filled through a temporary.
- **The device route** follows the pattern of `gather_rows` and `rope` (#1149, #1151):
  - `pixel_shuffle_dispatches_v` and the dispatch in `device_dispatch.hpp`, plus four trace paths;
  - `mtl5_{s,d}pixel_shuffle` in `device_kernel_source.hpp`, for CUDA and HIP (NVRTC and hipRTC);
  - `spixelshuffle` in `src/mtl5_metal.mm`;
  - `src/vulkan/spixelshuffle.comp`.

  Each kernel runs one thread per element of `Y`, in `Y`'s storage order, so that the writes coalesce. It copies the values bit for bit. CUDA and HIP take float and double; Metal and Vulkan take float. The Vulkan profile counts the shader as an 18th kernel.
- **Tests:**
  - `tests/unit/operation/test_pixel_shuffle.cpp`, on the host;
  - `tests/unit/device/pixel_shuffle_cases.hpp`, shared by `test_{cuda,hip,metal,vulkan}_pixel_shuffle.cpp`. They compare the device result with the host's, exactly, in every orientation, on grids up to 64 × 48, with a `Y` over `X`'s own buffer;
  - the no-device checks that the kernels compile, in `test_{cuda,hip}_row_reduce.cpp`;
  - the CI target lists in `ci.yml`.

## Tests

- **gcc and clang (x86):** `op_test_pixel_shuffle`, 31 assertions in 6 cases.
- **Lavapipe:** `vulkan_test_vulkan_pixel_shuffle`, 17 assertions in 2 cases. `vulkan_test_vulkan` still passes with the 18th profile kernel, 2128 assertions.
- **Adreno 623** (arduino-ventuno, Turnip): `vulkan_test_vulkan_pixel_shuffle` passes.
- **Apple M2:** `metal_test_metal_pixel_shuffle` passes.
- **Jetson Orin Nano**, CUDA 12.6: `cuda_test_cuda_pixel_shuffle` passes, 34 assertions in 4 cases (float and double), and so does `cuda_test_cuda_row_reduce`.
- **HIP:** compiled and loaded in CI only; no AMD GPU ran it.
- **Mutations:** the tests of a `Y` over `X`'s storage fail without the temporary, on the host and on Vulkan.

## Reviews and CI

- **Local CodeRabbit:** with `grid_w` = `s` = 2^32 and no rows, every grid check passed, `s * s` wrapped to 0, and the shape check divided by it. Such an `s` is now refused before `s * s` is formed. The test failed (a division by zero) before the fix.
- **CI: a benchmark coverage check.** Both Linux x64 benchmark builds failed in `benchmarks/check_coverage.sh`, because every new public header needs a line in `benchmarks/platform/coverage.txt`.
  - `pixel_shuffle.hpp` is listed as `exempt`, as `operation/reorder.hpp` is: a permuted copy, measured as data movement by the STREAM probes.
  - The next two PRs add headers too, and need the same line, or a `bench` entry.
- **GitHub CodeRabbit:** `pixel_shuffle(A + A, 4, 2, Y)`, with `Y` over `A`'s buffer, read entries of `A` that row 0 had already overwritten. `storage_overlaps` sees an expression only as itself, and the host copy evaluates `X(i, j)` when each element is asked for.
  - An `X` that shows no storage (an expression, or a view of one) now takes the temporary.
  - The regression test is CodeRabbit's example, row 1 = `[6, 8, 14, 16]`. It failed before the fix.
  - The device route takes `dense2D` operands only, so expressions never reach it.
- **The final review** was an included one, requested by hand once the rate limit had passed. Its summary covers the head, with no actionable comments. CI was green on all four workflows.

## Still open

- **Issue 1148, parts 2 and 3:** `add_rows`, with a `dense2D<float>` table and a `block_matrix` table decoded in the kernel as `gather_rows` decodes it; then bidirectional `self_attention`, which resolves the issue.
- **HIP on a GPU**, as for every HIP kernel.
