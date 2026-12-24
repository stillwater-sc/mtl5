# Session: one-based (f_index) operands in mult (issue 1133)

**Date:** 2026-12-23

## Objective

Resolve #1133: `mult` threw `std::out_of_range` for any one-based (`f_index`) dense operand, and was undefined behaviour without bounds checking. The issue left one decision open: take one-based operands, or refuse them at compile time. `mult` now takes them. `row_reduce`, `epilogue`, `mult_strided_batched` and the quantized gemm's `Y` already did.

## What was done

| PR | Merged | What |
|---|---|---|
| #1140 | 2026-12-23 19:37 UTC as `2e9162f9` | `mult`, `A * x` and the quantized gemm take one-based operands, views of them and expressions over them |

- **The approach.** At the top of `mult(A, B, C)` and `mult(A, x, y)`, before any dispatch, each one-based input is re-seen from index 0:
  - **A one-based dense2D** becomes a zero-based, non-owning dense2D over the same storage. The BLAS, SIMD, threaded and device paths take it unchanged. It shares the storage, so the overlap checks still see it.
  - **Any other one-based input** (`trans`, `upper`, `lower`, `strict_*`, `hermitian`, `banded` of one) is read through `detail::zero_based_indices`, which shifts the indices.
  - **An expression** is copied dense first; `dense_copy` reads it from its base.
- **`detail::index_base_of`** moved from `row_reduce.hpp` to `detail/index.hpp`. It now also gives a base to:
  - a type that declares its own `index_base`. `map_view` declares 0, since its indices are positions in its maps.
  - an expression: its operands' base. Mixed bases don't compile (`compile_fail/mult_mixed_index_base_expression.cpp`).
- **Found along the way, all fixed in #1140:**
  - **`mapped`** checked map entries as if the matrix were zero-based: for a one-based one it rejected n and accepted 0.
  - **`mat_mat_times_expr`** counted its inner index from 0.
  - **The gemv aliasing (zero-based too).** `mult(A + A, x, y)` with a `y` over `A`'s storage gave `[6, 20]` for `[6, 14]`. The gemv now copies an expression operand dense first, as the gemm has since issue 886.
  - **The gemv's BLAS gate (zero-based too).** It didn't require one element type, so with BLAS linked a `float` matrix with `double` vectors didn't compile.

## Reviews

- **Local CodeRabbit, round 1:** `map_view`'s base, and views other than `trans`. Both fixed.
- **Local CodeRabbit, round 2:** no findings.
- **GitHub CodeRabbit, round 1:** a non-dense one-based `X` in the quantized gemm, and expressions over one-based matrices. Both fixed.
- **Local CodeRabbit, round 3:** the gemv aliasing. Fixed.
- **GitHub CodeRabbit, round 2:** the gemv's BLAS gate. Fixed.
- **GitHub CodeRabbit, round 3** (on-demand, $0.75): no actionable comments on the head `4ed5bbad`.
- **The review limit.** The GitHub app allowed 1 review an hour on this PR, so a manual `@coderabbitai review` within the hour was ignored, and the last review was bought.

## Tests

- `tests/unit/operation/test_mult_one_based.cpp` (new, 16 cases) covers:
  - the issue's table, in float, double and int32;
  - both orientations, and sizes past the small-matrix paths;
  - the views, the expressions, `mapped`, and `mat_mat_times_expr`;
  - `A * B`, `A * x` and `mult(A, A, A)`;
  - the gemv aliasing, and a float matrix with double vectors.
- `tests/unit/mat/test_block_gemm.cpp` adds a one-based `X` and a transposed one.
- Every new case fails without its fix.
- Local runs: the gcc Debug suite (353 tests) passed; the changed tests passed with clang, OpenBLAS and native-fast.

## Still open

- **Elementwise expressions over mixed bases** (`A + B`, one one-based) are refused, not supported. Supporting them would need per-operand index translation.
- **Assigning an expression over a one-based matrix** is still broken. dense2D's expression constructor and its expression `operator=` read `expr(r, c)` and write `(*this)(r, c)` from index 0. So `dense2D C = 2.0 * A` with a one-based `A`, and any expression assigned into a one-based dense2D, hit `to_internal(0)`. `mult` and `A * x` now handle such expressions. Filed as #1142, and fixed later the same day by #1144 (see `2026-12-23-issue-1142-one-based-expr-assign.md`).
