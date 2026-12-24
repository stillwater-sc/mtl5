# Session: assigning expressions across index bases (issue 1142)

**Date:** 2026-12-23

## Objective

Resolve #1142, found while resolving issue 1133 (#1140). Assigning a matrix expression read the expression, and wrote the target, from index 0. For a one-based (`f_index`) matrix on either side, that is `to_internal(0) = SIZE_MAX`. So `dense2D<double> C = 2.0 * A` with a one-based `A`, and `D = 2.0 * Z` with a one-based `D`, threw `std::out_of_range` with bounds checking on, and were undefined behaviour without it.

## What was done

| PR | Merged | What |
|---|---|---|
| #1144 | 2026-12-23 as `d7ac2da6` | dense2D's expression assignment, `fused_assign`, `fused_plus_assign` and `evaluate` take both index bases |

- **The approach.** Each side is addressed from its own index base, by position. The (r, c)-th element, counted from 0, is read at `expr(r + eb, c + eb)` and written at `(r + tb, c + tb)`:
  - `eb` is `detail::index_base_of<Expr>()`, the base of the expression's operands, from #1140;
  - `tb` is the target's own base.

  So an expression can go into a matrix of the other base, which a copy by index could not do.
- **dense2D** (`mat/dense2D.hpp`): the expression constructor, `operator=`, `+=` and `-=`, and `assign_elements`.
  - The aliased path (`reads_this_elsewhere`, issue 824) evaluates into a temporary of the same type and copies it back by position.
  - The alias test compares storage addresses, not indices, so a base offset cannot hide an alias.
- **`fused_assign`, `fused_plus_assign`, `fused_evaluate`** (`operation/fuse.hpp`) and **`evaluate`** (`operation/lazy.hpp`) had the same loops from 0. `evaluate` still returns a zero-based `dense2D`.
- **Checked and not affected:** vector expressions. `dense_vector` has no index base.

## Filed

- **#1143:** `convert`, `project_onto` and `embed_into` with one-based matrices.
  - `convert` loops from 0 over any matrix. It throws `out_of_range` with a one-based matrix on either side.
  - The matrix overloads of `project_onto` and `embed_into` accept only `dense2D<Source>` with the default parameters, so a one-based source does not compile.

## Decisions

- **#1143, option (a):** widen `project_onto` to any `dense2D<Source, P>`. The result keeps the source's index base and orientation, and is filled by position. The user picked this over (b) any `Matrix` with a zero-based result, and (c) leaving the default parameters only.
  - `embed_into` is treated the same way, as `project_onto`'s mirror. The user confirmed this later the same day.

## Reviews

- **Local CodeRabbit:** no findings.
- **GitHub CodeRabbit:** "No actionable comments" on the head `f6ea8a1f`, its first review. CI passed on all four workflows.

## Tests

- `tests/unit/mat/test_expr_assign_one_based.cpp` (new): 10 cases, 42 assertions, in both orientations. It covers:
  - the constructor, `=`, `+=` and `-=`, across bases;
  - `2.0 * trans(A)`;
  - the aliased `A = A + trans(A)`, `+=` and `-=`;
  - `fused_assign` and `fused_plus_assign`, in place and through the temporary, and `evaluate`.
- All 10 cases fail against the old headers.
- **Local runs:**
  - gcc Debug: the full suite, 354 tests, passed.
  - clang: the new test and the alias, elementwise, expression-template and one-based mult tests passed.

## Still open

- **#1143**, with option (a) decided. Fixed later the same day by #1146 (see `2026-12-23-issue-1143-one-based-convert-projection.md`).
- **Elementwise expressions over mixed bases** are still refused at compile time, as recorded for issue 1133.
