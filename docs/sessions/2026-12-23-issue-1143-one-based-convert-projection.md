# Session: convert, project_onto and embed_into with one-based matrices (issue 1143)

**Date:** 2026-12-23

## Objective

Resolve #1143, filed while resolving issue 1142 (#1144).
- **`convert(src, dst)`** read `src`, and wrote `dst`, from index 0. For a one-based (`f_index`) matrix on either side that is `to_internal(0) = SIZE_MAX`: `std::out_of_range` with bounds checking on, undefined behaviour without.
- **`project_onto` and `embed_into`:** the matrix overloads took only `dense2D<Source>` with the default parameters, so a one-based or column-major source found no overload.

## Decisions

- **Option (a)** (the user, 2026-12-23): widen `project_onto` to any `dense2D<Source, P>`, with a result that keeps the source's index base. The alternatives were (b) any `Matrix` with a zero-based result, and (c) the default parameters only, documented.
- **`embed_into`** is widened the same way (the user, the same day).

## What was done

| PR | Merged | What |
|---|---|---|
| #1146 | 2026-12-23 as `f7b5f83d` | `convert` across index bases; `project_onto` and `embed_into` over any host `dense2D` |

- **`convert`** (`operation/convert.hpp`) addresses each side from its own `index_base_of`, by position, as #1144 does for expression assignment. A view of a one-based matrix (`trans(A)`) works too. The out-of-place `convert<T>(src)` still returns a zero-based `dense2D<T>`.
- **`project_onto` and `embed_into`** (`operation/projection.hpp`):
  - The four matrix overloads, scaled and unscaled, take `dense2D<Source, P>` with host access.
  - They return `dense2D<Target, detail::projected_parameters<P>>`: `P`'s orientation and index base, owning heap storage on the host. A view or fixed-size source gives an ordinary owning result.
  - A default `dense2D<Source>` still gives `dense2D<Target>`.

## Reviews

- **Local CodeRabbit:** no findings.
- **GitHub CodeRabbit:** "No actionable comments" on the head `ffa32c01`, its first review. CI passed on all four workflows.

## Tests

- `tests/unit/operation/test_convert_projection_one_based.cpp` (new): 6 cases, 41 assertions. It covers:
  - `convert` across bases, in both orientations, the out-of-place `convert<float>`, and a `trans(A)` source;
  - the four projection overloads over one-based row- and column-major sources and a zero-based column-major one, checking the result's type, base, orientation and values. The scaled `int8` projection saturates at 127.
- **Without the fix:** the projection cases do not compile. The `convert` cases throw, shown with a convert-only build against the old headers.
- **Local runs:**
  - gcc Debug: the full suite, 355 tests, passed.
  - clang: the new test, and the convert, projection, projection-edge, shim-genericity and elementwise tests, passed.

## Next

The user's queue for the rest of the session:
- **#1137** (GPU operations for a decoder layer), split by the user into three PRs, each on all four backends:
  1. element-wise mul, the per-row attention temperature, and the row gather from a block_matrix;
  2. RoPE;
  3. the KV append and causal grouped-query attention.

  The vision operations go to a new issue. 16-bit data (the binary16 KV cache, and #1138's F16 and BF16 weights) is held as raw `std::uint16_t` bit patterns.
- **#1138** (Q4_0, Q5_0, F16 and BF16 weights in the GPU block gemm and gemv).
- **#1139** (Vulkan one-column products through `sgemv`).
