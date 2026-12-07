# Session: a multi-core host panel for the Vulkan LU, measured and dropped (issue 1022)

**Date**: 2026-12-06 (continues `2026-12-05-vulkan-faster-factorizations.md`)
**Duration**: Issue 1022's next item, from the design questions to measurements on the Adreno board, which ended it before any code was written.
**Participants**: Theodore Omtzigt (Ravenwater), Claude Code

## Objective

- **The item:** the last session's log named the host's LU panel (`panel_lu` in `src/mtl5_vulkan.cpp`) LU's critical path at n = 2048, and planned to run it on several cores.
- **The decisions, made by the maintainer** before any code:
  - **threads from MTL5's own pool,** `mtl::parallel::pool()`, not the CPU LAPACK's `sgetrf` and not a private thread team;
  - **sized by `MTL5_NUM_THREADS`,** default 1, like every MTL5 kernel.
- **The outcome:** dropped, by the maintainer, after the measurements below. A docs PR corrects the claim and plans the GPU side instead.

## What was measured

All on the board (`arduino-ventuno`, QCS8300: four Cortex-A78C at up to 2.36 GHz, four Cortex-A55 at 1.96 GHz, the `schedutil` governor).

### The panel alone

A probe ran `panel_lu`'s algorithm on a rows × 128 panel in ordinary memory: the recursive panel with leaves of 8 columns, and the rows below each leaf's block updated in parallel through `parallel_for`. Results were bit-identical to the serial panel.

- **Serial, on an A78C, 2048 rows:** 4.5 ms, of which the leaves take 1.6 and the trailing rows 2.9.
- **2 to 8 threads, unpinned:** 0.2 to 0.5 times the serial speed.
- **4 threads pinned to the A78Cs:** 1.04 times at 2048 rows, 1.22 times at 4096.

- **Unpinned, the work lands on the A55s,** which run this code about 7 times slower than the A78Cs. An even split of the rows leaves the fast cores waiting.
- **Pinned, there is little to split.** The leaves' column-by-column work, about 40% of the panel, stays serial, and the cores clock down between the short parallel steps.
- **The pool is not the cost.** A probe of `pool().run()` measured the handoff at 1 to 4 µs with 2 to 4 threads, and about 33 µs with 8.

### The real factorization

Timers around the host's work and waits in a scratch copy of the runtime, per factorization, a random matrix:

| n | LU | the host's panels | the host waits for a second phase | the host waits for a first phase |
|---|---:|---:|---:|---:|
| 1024 | 45 ms | 15 ms | 3 ms | 14 ms |
| 2048 | 205 ms | 67 ms | 58 ms | 53 ms |
| 4096 | 1180 ms | 253 ms | 645 ms | 191 ms |

- **From n = 2048 up the GPU is the bound.** After each panel the host waits for the GPU's second phase, the trailing update, so a faster panel gains nothing there.
- **At n = 1024** the panels add at most about 11 ms of 45.
- **The panels run about 1.9 times slower** here than in the probe, likely because the CPU and the GPU share memory bandwidth. Factoring a copy in ordinary memory instead of the mapped staging buffer changed nothing.
- **The earlier claim** came from timing the panels but not the waits after them.

## Decisions

- **No multi-core host panel.** It slows the panel unpinned, gains 4 to 22% pinned, and the panel is not the bound. Worth measuring again if the GPU side gets about twice as fast.
- **The GPU side is next,** in the order now on the backend page (`docs/architecture/vulkan-backend.md`, "Not done yet"):
  1. timestamp queries per dispatch;
  2. a shorter first phase: a kernel for the narrow update, barriers only where needed, the copy back and the interchanges in one dispatch;
  3. a faster `strsm.comp` and `sgemm`'s register blocking;
  4. no copy of the input where the host fallback can do without one.

## Findings worth keeping

- **Time the waits, not only the work.** The panel's own time said "critical path"; the waits after it said the GPU was still busy.
- **On a big.LITTLE CPU an even split runs at the little cores' pace.** MTL5's pool does not pin threads or weigh cores. That matters for any MTL5 kernel run with `MTL5_NUM_THREADS` above the number of big cores.
- **Measure before building.** A probe of the panel and a profile of the real run settled the item before any code was written.

## Next

- **The GPU-side plan above,** starting with timestamp queries.
- **Issue 1022:** Windows on Snapdragon X and Android remain, deferred for want of devices.
- **Open elsewhere:** issue 1063's experiments; HIP for issue 1034.
