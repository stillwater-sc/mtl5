# Session: issue 223, where the data lives

**Date**: 2026-11-29 evening to 2026-11-30 morning (the previous log is `2026-11-29-a-vector-exp-that-agrees-with-itself.md`)
**Duration**: Three PRs, #1002, #1003 and #1004
**Participants**: Theodore Omtzigt (Ravenwater), Claude Code

## Objective

- **#1002:** came out of the previous session's finding that `-march=x86-64-v3` compiles Highway's SSE4 target and not its AVX2 target. A user who asks for FMA should be told why they did not get AVX2.
- **#223:** the memory-space abstraction in the storage layer, the shared prerequisite for the distributed (#224) and GPU (#225) backends.

The user made four design choices for #223 up front:
- **The space is a `parameters<>` member,** defaulting to host.
- **A space is a tag plus an allocation policy.** `host` ships; `device` and `unified` are declared without allocators until #225.
- **Element access without host access is a compile error,** through `requires host_access`.
- **Two PRs:** dense storage and the dispatch key first, then `compressed2D`.

| PR | What | Merged |
|---|---|---|
| #1002 | CMake warning when x86 flags enable FMA but not Highway's AVX2 target (AES and CLMUL missing) | 3ca2b72 |
| #1003 | memory spaces in `contiguous_memory_block`, `dense2D`, `dense_vector` and the dispatch traits | 7d0e7e0 |
| #1004 | `compressed2D`'s three arrays in the memory space of its parameters | 2ec187b, closes #223 |

## What was built

- **#1002:**
  - A per-configuration `try_compile` probe after the Highway block. It tests whether the flags of each configuration reach Highway's AVX2 target.
  - Its advice distinguishes "only AES and CLMUL are missing" from "more is missing".
  - Documented in `docs/getting-started/build-options.md`, "Highway on x86-64-v3".
- **#1003:**
  - `include/mtl/memory/memory_space.hpp` defines the spaces and the `MemorySpace` and `AllocatingMemorySpace` concepts.
  - `mat::parameters` and `vec::parameters` take the space as their last argument. `parameters<>`, `dense2D<double>` and `dense_vector<float>` are unchanged types.
  - `contiguous_memory_block` allocates through the space.
  - Element access, and every member that writes elements on the host, requires a host-accessible space.
  - The dispatch traits gained `memory_space_t`, `host_resident_v` and `in_memory_space_v`. The BLAS, SuiteSparse, SIMD and threading concepts require host residency.
- **#1004:**
  - Host `compressed2D` arrays are `std::vector<T>` exactly as before, so `ref_major()` and friends keep their return types across 545 uses.
  - Any other space gets `std::vector<T, detail::space_allocator<T, Space>>`.
  - A `compressed2D` in device memory, or in a space without an allocator, is a compile error.
  - UMFPACK's `crs_to_ccs` takes any array type.

## Findings worth keeping

- **An allocator's `construct` must construct.** The first `space_allocator` passed every test on gcc and clang, and was clean under ASan and UBSan.
  - **What it did:** a space's `allocate<T>` returns live elements, so `construct` assigned to the element `allocate` had already made, and `destroy` reset it.
  - **Why MSVC broke:** a container may construct through its allocator into storage it got elsewhere. MSVC's `vector::insert` builds its temporary in raw union storage that way, so a `std::string` was assigned into uninitialized memory: heap corruption (0xc0000374) in Release.
  - **The fix:** the allocator takes `allocate<std::byte>(n * sizeof(T))` from the space, checks alignment, and leaves `construct` and `destroy` to `allocator_traits`.
  - **The regression test** constructs through the allocator into a local buffer. It fails on the first version.
- **A parameter bundle written before #223 has no `memory_space`.** CodeRabbit proposed labelling that a breaking change. Instead, `detail::memory_space_of_t` defaults to host for such a bundle, and the change stayed non-breaking.
- **Device-space moves that copy nothing must still compile and work:** the same buffer, an empty view into an empty owner, an empty source, a self-view. Each review round of #1003 found another case of move or copy assignment in a space that cannot allocate or cannot be touched from the host.
- **A `requires` expression on non-dependent types is a hard error outside a template.** The tests ask what compiles through helper concepts such as `has_subscript<T>`.

## How the reviews went

- **#1003:** five GitHub review rounds, every finding fixed with a test that fails without the fix. Two paid on-demand reviews, $0.50 and $1.75, both within the $2 budget.
- **#1004:**
  - **Local review:** one trivial finding, the missing empty, 1×1 and rectangular shapes, which was fixed.
  - **Windows MSVC CI:** found the allocator bug above.
  - **GitHub review:** the head was reviewed with no actionable comments.
  - **Mirror outages:** the Ubuntu security mirror returned 503s on both pushes and broke the two Linux LAPACK jobs. They passed on re-run.
- **The PR sat in draft longer than it needed to.** CodeRabbit does not review drafts, and the watcher promotes only when all of CI is green. A job that failed on infrastructure held the review back until the user asked about it.

## Lessons

- **Test a custom allocator through `allocator_traits` on storage it did not allocate.** No standard container is required to construct only into storage from `allocate`.
- **gcc, clang and a sanitizer do not cover MSVC's STL.** Its code paths differ, and Windows CI is the only place this repository runs them.
- **Promote a draft once the remaining failures are infrastructure,** rather than waiting for a re-run to finish.
