# Session: device streams on CUDA and HIP (issue 1136, part 1)

**Date:** 2026-12-26

## Objective

Issue 1136 asks for device operations that enqueue their work and return, so that a sequence of them waits once: branes-ai/synapse#100 wants one synchronization per decode step. The design, decided earlier, is an explicit stream object passed to operations (`mult(W, X, Y, stream)`, then `stream.wait()`), as Kokkos does. The overloads without a stream stay synchronous. The work is three PRs by backend:
- CUDA and HIP, this session, run on the Jetson Orin;
- Metal, on the Apple M2;
- Vulkan, on lavapipe and the Adreno 623.

## What was done

| PR | Merged | What |
|---|---|---|
| #1185 | 2026-12-26 as `fa307ec4` | `mtl::device::stream<runtime::cuda>` and `<runtime::hip>`, the stream overloads, per-stream library handles and memory pools, tests and docs. Relates to #1136, which stays open for Metal and Vulkan |

- **The overloads** (`include/mtl/device/stream.hpp`) take the stream as their last argument:
  - `mult`: gemm and gemv, dense or block-quantized;
  - `row_softmax`, `row_layer_norm` and `row_rms_norm`;
  - `epilogue`, `glu`, `bias_add`, `residual_add` and `residual_mul`;
  - `copy`.

  The stream also has `wait()`, `ready()`, `pending_frees()`, `stream_ordered_pool()` and `native_handle()`.
- **How a call enqueues.** Each overload opens a per-thread scope (`stream<R>::scope`) for the call. Inside it the backend:
  - launches its kernels on the stream;
  - uses the stream's own cuBLAS/cuSOLVER or rocBLAS handle, so no two streams share a workspace;
  - enqueues zero fills and copies;
  - skips its device synchronization, `finish()` only peeking at the last error;
  - frees temporaries on the stream.
- **Temporaries.** Device temporaries and scratch come from a stream-ordered memory pool of the stream's own (`cudaMemPoolCreate`, `cudaMallocFromPoolAsync`), and are freed on the stream. The pool is per stream because the device's default pool may hand one stream a block another stream frees and make it wait for that stream. Shared memory, a device without pools, and a failed async free go to a list that `wait()` frees.
- **The host path.** A call whose operands take the host path, such as a product with a pinned operand, waits for the stream first and then runs outside the scope, so none of its work, such as a temporary's zero fill, goes on the stream behind the host's back. The operands' types fix the path, through the backends' dispatch traits.
- **Runtimes.** An operand in another runtime's memory than the stream's fails to compile (`detail::fits_stream_v`).
- **Errors.** An error in enqueueing throws at the call. An error in the work throws from `wait()`, or from a later call, since CUDA and HIP report an earlier asynchronous error at the next call that checks. On HIP a kernel's memory fault aborts the process before 7.0, and from 7.0 on while core dumps are enabled.

## Tests

| Where | Result |
|---|---|
| Jetson Orin, CUDA 12.6 | `cuda_test_cuda_stream`: 38 assertions in 8 cases. `cuda_test_cuda_stream_error`: 3 |
| Jetson Orin | `cuda_test_cuda` (22 cases, 1 skipped), `_mult_batched` 126, `_row_softmax` 424, `_row_norm` 195, `_block_gemm` 108, `_attention` 40 pass |
| gcc and clang (x86) | `mtl.hpp` compiles; the stream content is behind `MTL5_HAS_DEVICE_BACKEND` |
| HIP | compiled in CI only; no AMD GPU ran it |

**No test depends on timing:**
- **A gate,** a host function holding the stream, which a watchdog opens after 10 s, shows that a call returned before its work: a call that waited shows as late.
- **Capturing the stream into a graph** shows that MTL5's kernels, the cuBLAS gemm and copies go on it, since a launch on the default stream fails the capture.
- **The error test** enqueues a faulting `row_softmax` behind a gate and expects the throw from `wait()`. It runs as its own executable, since a fault leaves the context unusable.

**Mutants on the Jetson,** each failing a test:
- `finish()` waiting in the scope;
- kernels, cuBLAS or copies on the default stream;
- frees not deferred;
- no wait before a host path;
- a host path inside the scope (3 runs of 3);
- no pools, which makes a wait wait for a second stream held behind a gate.

**Not pinned by a test:**
- the per-stream library handles, whose workspace race fails only now and then;
- the per-stream pool, since on the Jetson the default pool gave a second stream fresh memory rather than the first's freed block.

## Reviews and CI

**Local CodeRabbit,** seven rounds before and between pushes. The bugs it found, all fixed:
- the host-path waits;
- per-stream library handles;
- host operands in use until `wait()`;
- uploads from pageable memory that wait inside a scope;
- the host path running inside the scope, so that `C = C * P` with `C` shared and `P` pinned had its temporary's zero fill erase the product;
- watchdogs that opened their gate before recording it;
- per-stream pools.

It also caught three test or documentation problems, all fixed:
- tests that relied on timing;
- the wording of when errors surface;
- the HIP error test, which now skips before HIP 7.0.

**Not fixed:**
- **A copy back from a shared temporary racing the stream.** It does not: a copy between two of a runtime's spaces goes through `copy_bytes`, enqueued on the stream. A mutant without the proposed wait passed the new test, so the change was reverted and the test kept.
- **Uploads that wait inside a scope.** Skipped: no stream overload reaches `gemm_batched` or `block_gather`.

**GitHub CodeRabbit,** four reviews.

Fixed:
- a deferred `cudaFree`/`hipFree` synchronizing the whole device: now freed on the stream from its own pool;
- a stream of another runtime than the operands': now a compile error;
- the HIP error test, which now turns off core dumps on Linux;
- doc qualifications on host-path and pageable-copy waits, HIP's fault abort, and the limits of stream isolation.

**Rejected, by the maintainer's choice:** isolating the remaining frees. Shared memory, devices without pools and a failed async free still free with `cudaFree`/`hipFree` at `wait()`, which waits for the whole device. CUDA and HIP have no stream-ordered free for shared memory. The docs now name this as a limitation, including the deadlock with a stream held by a host function released only after the `wait()`. CodeRabbit accepted it.

**The allowance.** The GitHub app ran out of included reviews twice. Two on-demand reviews were bought once CI was green: $0.75 and $0.50. CI was green on all four workflows at the merged head.

## Still open

- **#1136 part 2,** Metal streams on the M2, then **part 3,** Vulkan.
- **HIP on a GPU,** as for every HIP kernel.
- **`pixel_shuffle`'s alias rule** (#1179): still no issue filed, awaiting a decision.
- **#1113,** AOCL, the MTL5 parts, after #1136.
