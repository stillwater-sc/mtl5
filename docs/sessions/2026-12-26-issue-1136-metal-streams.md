# Session: device streams on Metal (issue 1136, part 2)

**Date:** 2026-12-26

## Objective

Issue 1136's device streams, by backend:
- CUDA and HIP, done in #1185 (see `2026-12-26-issue-1136-cuda-hip-streams.md`);
- Metal, this session, run on the Apple M2;
- Vulkan, next, on lavapipe and the Adreno 623.

The stream overloads of `include/mtl/device/stream.hpp` stay as they are; this PR adds the Metal stream they need.

## What was done

| PR | Merged | What |
|---|---|---|
| #1188 | 2026-12-26 as `0c025810` | `mtl::device::stream<runtime::metal>`, the Metal layer's streams, the shared test hooks, and docs. Relates to #1136, which stays open for Vulkan |

- **A stream is an `MTLCommandQueue` of its own.** Inside a stream's scope, the Metal layer (`src/mtl5_metal.mm`):
  - makes every command buffer from the stream's queue: `queue()` replaced the shared queue at all 25 sites;
  - commits each command buffer and returns without waiting.

  Command buffers on one queue run in commit order. `wait()` waits for the last one and reports any that failed. `native_handle()` gives the queue.
- **Temporaries** need no deferring: a command buffer retains the buffers it uses. `pending_frees()` is 0, and no wait depends on another stream.
- **Copies:**
  - an upload from host memory into device memory is staged into a new buffer at the call, then blitted on the stream, so the host memory is free when the call returns;
  - a copy between a device-memory buffer and another buffer, and a zero fill, are blits on the stream;
  - a copy between two host-accessible spaces (host or shared memory, two shared buffers included) takes the host path;
  - a copy to the host, and an unaligned transfer, wait for the stream first (`host_section`).
- **Factorizations** read their pivots, diagonal and status on the host, so inside a scope they wait for the stream first. No stream overload factors.
- **The shared test cases** (`tests/unit/device/stream_cases.hpp`) changed in three ways:
  - their hooks take the stream itself;
  - each backend names the memory space that takes the host path (pinned on CUDA and HIP; host memory on Metal, which allocates no pinned memory) and whether its uploads enqueue;
  - `isolated_frees(s)` replaced a direct `stream_ordered_pool()` call.

## Tests

| Where | Result |
|---|---|
| Apple M2 | `metal_test_metal_stream`: 49 assertions in 9 cases. All 16 `metal_*` tests pass |
| Jetson Orin, CUDA 12.6 | `cuda_test_cuda_stream` with the changed hooks: 38 assertions in 8 cases |

- **Capture.** Metal has no stream capture. The test counts the command buffers committed to the stream and to the shared queue, counted by the queue each command buffer went to, and one on the shared queue throws.
- **The gate** is a command buffer that waits on an `MTLSharedEvent`, which a thread signals when the test opens it.
- **No error test.** Metal has no device fault to provoke.

**Mutants on the M2,** each failing a test:
- waiting in the scope;
- work on the shared queue;
- no wait before a host read;
- uploads waited for rather than staged;
- `mtl5_metal_sgetrf` without its wait (2 runs of 2).

**Two first runs that proved nothing:**
- **The shared-queue mutant survived at first**, because `run()` counted commits by the current stream rather than by the command buffer's queue. It now counts by the queue.
- **A mutant script showed nothing on its first run.** macOS has no `timeout`, so no test ran. Later the build skipped edits made within a second of the previous build, so the script now pauses before each edit.

## Reviews and CI

The local CodeRabbit review was skipped before the first push: one review was left that hour.

**GitHub CodeRabbit,** four reviews, all findings fixed:
- the docs on which copies stage, blit or take the host path, in two rounds;
- factorizations inside a scope that read unwritten metadata;
- the Metal gate leaking its event when its thread cannot start;
- the factorization test terminating, rather than reporting, when the call throws.

The first factorization test passed with the fix removed: the zero diagonal read too early made `factor_or_fall_back` refactor on the host. CodeRabbit suggested calling `mtl5_metal_sgetrf` directly, which fails without the fix.

Two on-demand reviews were bought once CI was green: $1.00 and $0.75. CI was green on all four workflows at the merged head.

## Still open

- **#1136 part 3,** Vulkan streams, on lavapipe and the Adreno.
- **`pixel_shuffle`'s alias rule** (#1179): still unfiled, awaiting a decision.
- **#1113,** AOCL, after #1136.
