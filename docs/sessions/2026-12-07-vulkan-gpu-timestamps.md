# Session: GPU timestamp profiling for the Vulkan backend (issue 1022)

**Date**: 2026-12-07 (continues `2026-12-06-vulkan-host-panel-threads.md`)
**Duration**: The first item of the GPU-side plan, from design to merge: PR #1076.
**Participants**: Theodore Omtzigt (Ravenwater), Claude Code

## Objective

- **The item:** the last session dropped the multi-core host panel, because LU is GPU-bound from n = 2048 up, and put per-dispatch timestamp queries first in the GPU-side plan. Without them the plan's order was a guess.
- **The decisions, made by the maintainer** before any code:
  - **a C API with host timers,** not only GPU timestamps: the last session's lesson was to time the waits as well as the work;
  - **an example program** that prints the profile, rather than a benchmark harness.

## What was built

- **`runtime::vulkan_profile`** in `include/mtl/interface/vulkan_runtime.hpp`: `start()`, `stop()`, `read()`, `supported()`, and `gpu_total(phase)`. Under it are three C functions in `src/mtl5_vulkan.cpp`: `mtl5_vulkan_profile`, `mtl5_vulkan_profile_supported` and `mtl5_vulkan_profile_read`.
- **GPU time per dispatch:**
  - a timestamp at `BOTTOM_OF_PIPE` before and after each dispatch, totalled by kernel (`sgemm`, `sgemm_staged`, `sgemv`, `saxpy2d`, `srowperm`, `strsm`) and by phase (`call`, `lead`, `first`, `second`, `tail`);
  - the recorder takes query pools of 128 slots, resets each in the command buffer that first uses it, and reads the results after its wait;
  - ticks are masked by the queue's `timestampValidBits` and scaled by `timestampPeriod`.
- **Host time in a factorization:** the panels, the waits after each first phase and after each panel, other waits, and the whole factorization.
- **Off by default.** No timestamps are written and no clocks are read until `start()`. A device whose compute queue writes no timestamps reports `supported()` false, and `start()` throws.
- **`examples/vulkan/vulkan_profile.cpp`** (`example_vulkan_profile`): a warm-up run, three runs without profiling and three with it, then the tables.
- **A test case** checks that profiling is off by default, the dispatch counts per kernel and phase for a product, an LU and a Cholesky, that a restart clears the totals, and that a long call does not run out of query slots. It skips on a device without timestamps.

## What it measured

LU on the Adreno 623, ms per factorization. The full table is on the backend page (`docs/architecture/vulkan-backend.md`, "Profiling").

| | n = 2048 | n = 4096 |
|---|---:|---:|
| first phases, GPU | 35 | 138 |
| of which `srowperm.comp` | 16 | 68 |
| the host's wait after a first phase | 59 | 191 |
| second phases, GPU | 100 | 828 |
| of which `sgemm` | 85 | 762 |
| the host's panels | 72 | 221 |
| the host's wait after a panel | 52 | 665 |
| the call | 219 | 1183 |

- **The second phase's `sgemm` is the bound,** which confirms the last session's host-side timers.
- **The interchanges are half of the first phase.** `srowperm.comp` moves the panel's rows in all n columns, but the host needs only the next panel's columns before it can go on.
- **The host waits about 1.5 ms per panel longer** than the first phase's dispatches take. Where that time goes is not yet known.
- **Cholesky at n = 4096:** 85 of its 179 ms of first phases are in `strsm.comp`, and its second phases are 446 ms of `sgemm`.
- **The cost of profiling** was within the run-to-run spread.

## Review

- **CodeRabbit's six findings on the first commit** were all valid and fixed in one follow-up commit:
  - reading the nested arrays through a flat pointer was undefined behaviour; the C++ side now copies from flat temporaries;
  - the start timestamp was not ordered before the dispatch, so a barrier now follows it;
  - a device lost while reading the queries now marks the context lost;
  - the whole-factorization timer now starts first;
  - `mtl5_vulkan_profile` rechecks for a lost device under the mutex;
  - the test skips on a device without timestamps.
- **Its review of the fix** had no findings. CI passed on all platforms. On the board, all 32 Vulkan test cases passed with gcc and clang, on the Adreno and on lavapipe.

## Decisions

- **The plan's new order,** from the profile, on the backend page:
  1. **A shorter first phase:** LU's interchanges in the next panel's columns only; finding the 1.5 ms per panel; a faster `strsm.comp`; a kernel for the narrow update; barriers only where needed.
  2. **A faster second phase:** `sgemm`'s register blocking.
  3. **No copy of the input** where the host fallback can do without one.

## Findings worth keeping

- **A timestamp at `BOTTOM_OF_PIPE` before a dispatch does not make the dispatch wait for it.** Without an execution barrier after it, the next dispatch can start first and its time is undercounted.
- **Measuring changed the plan.** The earlier plan would have fused the interchanges with the copy back. The profile shows the interchanges are half of LU's first phase, and that most of their work is in columns the host does not need yet.
- **Keep profiling switchable at run time and off by default,** so a profile comes from the same binary as the timings it explains.

## Next

- **The shorter first phase,** starting with LU's interchanges in the next panel's columns only.
- **Issue 1022:** Windows on Snapdragon X and Android remain, deferred until devices are available.
- **Open elsewhere:** issue 1063's experiments; HIP for issue 1034.
