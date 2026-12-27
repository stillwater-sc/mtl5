# Session: device streams on Vulkan (issue 1136, part 3)

**Date:** 2026-12-26 to 2026-12-27

## Objective

Issue 1136's device streams, by backend:
- CUDA and HIP, done in #1185 (see `2026-12-26-issue-1136-cuda-hip-streams.md`);
- Metal, done in #1188 (see `2026-12-26-issue-1136-metal-streams.md`);
- Vulkan, this session, run on lavapipe and the Adreno 623.

## What was done

| PR | Merged | What |
|---|---|---|
| #1191 | 2026-12-27 as `8f3027bc` | `mtl::device::stream<runtime::vulkan>`, the Vulkan layer's streams, tests and docs. Relates to #1136 |
| #1190 (issue) | filed | `pixel_shuffle`'s alias gap, found during #1179 |

- **A stream is a recorder that outlives the calls made on it** (`src/mtl5_vulkan.cpp`). Inside a stream's scope, dispatches and copies record into the stream's command buffer, leaving the scope submits it without waiting, and `wait()` waits for every submission and reports any failure.
- **One queue.** The backend has a single queue, which every stream and every call without one share. A stream's work runs after the work submitted before it on any stream, so waiting for one stream can wait for another's. The shared case for isolated frees skips.
- **Frees are deferred** to the stream's `wait()`, since a recorded command may still use the buffer. A free that cannot be deferred (no host memory to record it) waits for the stream; if that wait cannot be established either, the buffer is leaked and the stream reports the failure.
- **Copies:** an upload is staged at the call and copied on the stream. Zero fills and buffer copies are recorded, even for mapped memory. A copy to the host and the factorizations (`sgetrf`, `spotrf`) wait for the stream first (`host_section`).
- **Errors** in a submission are kept by the stream and thrown from `wait()`, not from the call. After a device loss, `ready()` is true: nothing open is ever submitted.
- **C API:** `mtl5_vulkan_stream_{create,destroy,wait,ready,enter,leave,queue,commands,pending_frees,hold,release}`, `mtl5_vulkan_off_stream_submissions`, `mtl5_vulkan_live_allocations`.

## The test gate

The shared cases need work that holds the stream until the test opens it.

- **First a host-set `VkEvent`.** CodeRabbit flagged it twice; I rejected it twice, citing VUID-vkCmdWaitEvents-pEvents-01163 (which only restricts render passes). That was wrong: the current spec forbids `vkSetEvent` on an event that a pending command buffer waits on (VUID-vkSetEvent-event-09543), and the VUID I quoted is no longer on the page.
- **Now a timeline semaphore.** The backend enables `VK_KHR_timeline_semaphore` (with `VK_KHR_get_physical_device_properties2` on the instance) where the device offers it. `mtl5_vulkan_stream_hold` submits a batch that waits on the semaphore for value 1, with a barrier chaining that wait to the stream's later work; `mtl5_vulkan_stream_release` signals it. Without the extension the gated cases skip. A failed signal aborts rather than hang the stream.
- **A case checks the gate holds:** a product behind it writes zero-filled shared memory, read through its mapping 200 ms on, which must still be zero. `ready()` alone did not do: it also counts the gate's own submission.

## Tests

| Where | Result |
|---|---|
| lavapipe, gcc and clang | all 17 `vulkan_*` tests; `test_vulkan_stream` 13 cases, 1 skipped (isolated frees) |
| Adreno 623 (Turnip), `arduino-ventuno` | all 17 `vulkan_*` tests at the final code |

**Mutants on lavapipe,** each failing a test: waiting at the end of each call; copies that ignore the stream; dispatches that ignore the stream; no wait before a host read; frees not deferred; `sgetrf` without its wait; uploads waited for rather than staged; a drain that defers its own frees; failed submissions that keep their timings; `ready()` not true after a device loss; a gate whose submission does not wait.

**Survived:** the gate without its barrier, on lavapipe and on the Adreno. Neither driver starts a later submission before an earlier one's semaphore wait, so no test on them tells it apart. The spec requires it.

**Two tests that proved nothing at first:**
- `sgetrf` without its wait survived, because with one queue the factorization's own submissions already wait. The test now records an unsubmitted copy in the scope first.
- The profiling-failure test passed with its fix removed, because lavapipe returns `VK_NOT_READY` rather than hanging. It now checks the error is VkResult -13.

## Reviews and CI

- **Local CodeRabbit reviews** ran before most pushes and found the failure paths below. One push (`c1a317aa`) went out without one, by mistake, with 5 of 5 left.
- **The findings fixed** were almost all failure paths: a failed submission still waits for the earlier ones; its diagnostics and timings are kept or dropped correctly; a drain frees on every path; leaving a scope and the free fallback never throw; a command buffer that fails to begin is not kept; `ready()` needs signaled fences; a gate's event is not destroyed while its thread is in `vkSetEvent`; a gate never handed out is released.
- **No regression test** for several of them: they need a host allocation to fail while an error is reported, which no fault site injects.
- **CodeRabbit paused auto reviews** on the branch and hit its hourly limit several times; three on-demand reviews were bought ($0.25, $0.50, $0.50) on top of two earlier ($0.75, $0.25).
- CI was green on all four workflows at the merged head.

## Still open

- **#1136:** all three backends are done; the issue can be closed.
- **The design doc** (`docs/design/accelerator-backend-architecture.md:187-213`) still describes the stream API before it shipped (`mult(s, A, x, y)`, a free `wait(s)`); the shipped form is `mult(A, x, y, s)` and `s.wait()`.
- **The Adreno's "product taller than the device's workgroup grid" test** (#1104) lost the device deterministically mid-session, at the PR's first commit too, and passed again at the end. Not yet filed.
- **#1113,** AOCL, next.
