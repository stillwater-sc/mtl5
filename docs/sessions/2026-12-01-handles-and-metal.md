# Session: handles that are not pointers, and the first GPU backend

**Date**: 2026-12-01 (continues `2026-12-01-names-not-vendors.md`)
**Duration**: The second part of the accelerator core (issue 1017) and the first backend, Metal (issue 1021, part 1). Two MTL5 PRs: #1027 and #1028.
**Participants**: Theodore Omtzigt (Ravenwater), Claude Code

## Objective

- **Full cycle on `handle_type`** (issue 1017, part 2): let a memory space name its storage by something other than a pointer.
- **Start the first real backend:** Metal (#1021) if GitHub's macOS runners can test it, otherwise CUDA on the Jetson (#1018).

| PR | What | Result |
|---|---|---|
| #1027 | handles that are not pointers (issue 1017, part 2) | d225040 |
| #1028 | the Metal backend, Apple GPUs through MPS (issue 1021, part 1) | dd7c5d2 |

## What was built

- **#1027, handles.** A space names its storage by `handle_type<T>`: `T*` unless its runtime declares `device_handle<T>` or `shared_handle<T>`, following `std::mdspan`'s `data_handle_type` contract.
  - `detail::handle_traits<Space, T>` gives pointers and handles one interface (`offset`, `address`, `same`, `is_null`).
  - `contiguous_memory_block`, `dense_vector`, `dense2D`, `mtl::copy`, the alias checks and `storage_overlaps` work through it. Every pointer space keeps its types and layout.
  - Tested against `buffer_emulated` (a buffer object and a byte offset) and a runtime whose handle is a pointer to an opaque token.
- **#1028, Metal.** `-DMTL5_WITH_METAL=ON` (Apple only) builds `MTL5::metal` from `src/mtl5_metal.mm`, MTL5's one Objective-C++ file, behind a C API.
  - `runtime::metal`: `device<metal>` is private storage, `shared<metal>` shared storage; `device<>` names Metal in a Metal build.
  - `mult` on MPS for `float` matrices and vectors in Metal memory, in any orientation. `double` never reaches MPS (no FP64).
  - A `macOS ARM64 Metal` CI lane on `macos-15` and `macos-26`, where a missing device fails instead of skipping.
  - `docs/architecture/metal-backend.md`, and a "Lessons from Metal" section in the design doc.

## Decisions

- **Metal first.** A throwaway probe workflow showed GitHub's hosted `macos-15` and `macos-26` runners expose an "Apple Paravirtual device" that MPS supports, and ran a 64×64 MPS sgemm exactly. It reports neither the Apple7 nor the Metal3 family. `macos-14` is no longer offered.
- **A compiled shim for Metal, not metal-cpp.** MPS has no C++ binding, so Objective-C++ is unavoidable; it lives in one file behind a C API, on the `mtl5_pool` precedent, and header-only MTL5 is unchanged without it.
- **The core is split further.** `handle_type` shipped as part 2; issue 1017 stays open for the execution-policy argument. Issue 1021 stays open for LU and Cholesky.
- **The lessons section waited for a green lane.** The maintainer asked for it only once the Metal tests had passed on a real GPU.

## Findings worth keeping

- **A pointer is an element address only if it is `T*`.** A runtime may name memory by a pointer to an opaque token. Three places took any C++ pointer for an element address: the read-only view helpers, the memory kinds' `offset`/`address` wrappers, and `same_object`'s overlap ranges.
- **Device operands never reached `mult`.** Its overloads require `Matrix`/`Vector`, which need host element access, so a hook inside them sees only host-accessible operands. Device operands needed their own overloads. A host stand-in for the Metal C API found this before any CI run.
- **Metal's API has sharp edges a review can find before hardware does:** blit offsets and sizes must be multiples of four bytes on macOS; work sent to a nil command buffer or encoder is silently dropped; a C++ caller has no autorelease pool; unaligned read-modify-write needs a lock. All four were caught in local review, and the backend passed on the first GPU run.
- **pr-watch's SETTLED is not a merge gate.** On #1028 it reported SETTLED while the head review's body held one actionable comment. Reading the review body before merging caught it.

## How the reviews went

- **#1027:** one local finding (an empty block passed a null handle to `address()`), then two GitHub rounds:
  - **First round:** read-only views, the alias check, `deallocate` deduction, and opaque-pointer erasure in `copy`.
  - **Second round:** token-pointer handles in views, the kinds' wrappers and `same_object`.

  Every fix came with a test that failed without it. One such test first passed by accident, because two stack tokens sat close enough for their ranges to overlap; they were moved apart.
- **#1028:** three local rounds (alignment, nil MPS objects, autorelease pools, NaN in `close`; nil command buffers and encoders; the unaligned-write race), then GitHub (`device<>` and preferred runtime, pinned operands off MPS, and the default-runtime test under an override).
  - **Paid reviews:** on-demand reviews were bought where the included one was more than half an hour away: $1.50 and $0.25 on #1027 and #1028, and $1.25 on #1028. A $3.50 offer was refused as over budget.

## Lessons

- **Test the C++ side of a backend without its hardware.** A host stand-in that implements the shim's C API to the vendor's documented semantics, and rejects shapes that break them, exercised dispatch, orientation mapping and aliasing on Linux. The only code left untested was the Objective-C++ file itself.
- **A regression test must fail for the right reason.** One overlap test failed without its fix only after its stack tokens were moved apart.
- **`git stash` does not take untracked files.** Restoring a stash by deleting files can delete new work; a new header had to be regenerated from the committed version.
