# Session: faster LU and Cholesky on Vulkan (issue 1022, part 2)

**Date**: 2026-12-05 (continues `2026-12-05-vulkan-lu-and-cholesky.md`)
**Duration**: Issue 1022's second part, third piece: from profiling the blocked factorizations on the Adreno board to a merged PR with batched submissions, look-ahead and panels through cached memory, over one CodeRabbit review round.
**Participants**: Theodore Omtzigt (Ravenwater), Claude Code

## Objective

- **The starting point:** LU and Cholesky on Vulkan memory (#1067) made one submission and wait per dispatch, read each panel from A's device memory, and ran the host's panel and the GPU's update one after the other.
- **The decisions, made by the maintainer** after the profile below:
  - fix the panel reads for the factorizations only, without changing how device memory is allocated;
  - one PR with cached panel transfers, batched submissions and look-ahead.

| PR | What | Result |
|---|---|---|
| #1069 | batched submissions, look-ahead, panels through cached memory | 9b1fa30 |

## The profile that set the plan

Timers in a scratch copy of the runtime, LU at n = 2048, 330 ms in all:

| Step | ms |
|---|---:|
| sgemm's trailing updates (GPU) | 121 |
| the host's panels | 107 |
| `strsm.comp` | 51 |
| reading the panels to the host | 37 |

- **Uncached device memory.** On the Adreno every memory type is host-visible. Device buffers avoid host-visible memory, so they fall back to type 0, which is uncached, and the CPU read the panels at about 230 MB/s. With device buffers in the cached type 1, the GPU ran no slower: LU went from 17.4 to 20.7 GFLOP/s and Cholesky from 13.8 to 15.7.
- **Submissions:** about 0.35 ms each and about 50 per factorization, so about 15 ms. Small, but look-ahead needs asynchronous submissions anyway.
- **Look-ahead:** the host's panel took about as long as the GPU's update, so overlapping them was the largest gain on offer.

## What was done

- **A recorder** in `src/mtl5_vulkan.cpp`:
  - While it records, `dispatch_locked` puts each dispatch into its command buffer, followed by a full barrier, instead of submitting it.
  - A submission ends where its sgemm work would pass the dispatch budget, or at `submit()`. `wait()` waits for everything submitted.
  - The destructor waits for all submitted work before the command buffers, fences, descriptor pools and the factorization's buffers are freed, on every path.
- **Panels through cached scratch:**
  - The GPU copies each panel with `saxpy2d.comp` (an exact copy) into a mapped buffer, where the host factors it, and copies it back.
  - The buffer takes a staging buffer's memory and allocation slot.
  - The same path serves a discrete GPU and either order of A, so `block_locked` is gone.
- **Look-ahead, in two phases per panel:**
  - **First phase,** which the host waits for: the panel goes back into A, its interchanges are applied, and the next panel's columns are solved and updated and copied to the host.
  - **Second phase:** the rest of the update runs while the host factors the next panel.
  - Cholesky's first block of rows always covers the next diagonal block.
- **Speed on the Adreno 623** (`mtl5_bench` `accel`, device memory, GFLOP/s):

  | | n = 1024 | 2048 | 4096 |
  |---|---:|---:|---:|
  | LU, before | 7.1 | 17.4 | 31.1 |
  | LU, now | 12.5 | 23.5 | 36.0 |
  | LU, OpenBLAS (same run) | 25.3 | 33.3 | 41.0 |
  | Cholesky, before | 4.1 | 12.3 | 20.6 |
  | Cholesky, now | 8.9 | 15.5 | 26.3 |
  | Cholesky, OpenBLAS (same run) | 20.7 | 29.9 | 40.5 |

- **Still behind OpenBLAS,** LU by 12% at n = 4096, so with LAPACK linked the host still factors by default.
- **Tests:** 31 Vulkan cases, 1385 assertions (1397 with OpenBLAS), on the Adreno and lavapipe, with gcc 13.3, clang 18, and gcc with OpenBLAS LAPACK. The three new cases cover:
  - the submissions per factorization (`mtl5_vulkan_submissions`);
  - factorizations with many submissions in flight (a dispatch budget of one FLOP);
  - a submission that fails after 0 to 30 that succeed (`mtl5_vulkan_inject_fault_after`, fault site 4).

## Where the time goes now

LU at n = 2048, about 220 ms:
- **The host's panels:** 91 ms, now the critical path. The GPU's second phases finish within them.
  - **Corrected on 2026-12-06:** the panels are not the critical path. Timers around the host's waits show the GPU's second phase still running after each panel, 58 ms in all at n = 2048. See `2026-12-06-vulkan-host-panel-threads.md`.
- **The first phases:** 47 ms.
- **Most of the rest:** the first panel, and the input's copy that the host fallback keeps.

At n = 4096 the GPU's update is the critical path. Cholesky's host work is small, so its time is the GPU's.

## Decisions

- **Factorization-only scratch, not a device-memory policy change.** Cached memory measured no slower for the GPU on the Adreno, but the policy covers every integrated GPU and every operation.
- **The budget counts sgemm work only.** Copies, interchanges and triangular solves join a submission without counting, so a submission can run somewhat longer than one standalone sgemm submission. Documented after CodeRabbit's review.
- **U12's solve split across the phases:** only the next panel's columns are solved in the first phase. It gained little, because the GPU was by then the bound, but it keeps the first phase short when the host is the bound.

## Findings worth keeping

- **Check which memory type an integrated GPU's device buffers land in.** "Avoid host-visible" falls through to whatever type comes first when all types are host-visible, and on Turnip that is the uncached one.
- **Profile again after each step.** Batching alone was worth about 15 ms. The panel reads and the serial host panel were the real costs, and once they were overlapped, the triangular solve's split stopped mattering.
- **A recorder needs a fault site that can be delayed.** `mtl5_vulkan_inject_fault_after(site, skips)` reaches a failure with earlier submissions still in flight, which no first-call fault can.

## How the reviews went

| Round | Findings | Outcome |
|---|---|---|
| local | skipped: 1 of 5 hourly reviews left, kept for GitHub | none |
| GitHub, 0517288 | descriptor pool asked when full (Vulkan 1.0); a throw from the recorder's destructor on device loss; one allocation slot fewer than before; docs overstated the submission bound; vectors grew one at a time | 2c64ae8 |
| GitHub on demand, 2c64ae8 | none (a reply asked for "phase" over "submission" in the algorithm steps) | merged; the wording fixed with this log |

## Next

- **Faster factorizations, still:**
  - a host panel on several cores, LU's critical path at n = 2048 (measured and dropped on 2026-12-06: not the critical path, see `2026-12-06-vulkan-host-panel-threads.md`);
  - a faster `strsm.comp`;
  - no copy of the input where the host fallback can do without one.
- **Issue 1022:** Windows on Snapdragon X and Android remain, deferred for want of devices.
- **A new Vulkan session on the backends page,** with the faster sgemm and factorizations.
- **Open elsewhere:** issue 1063's experiments; HIP for issue 1034.
