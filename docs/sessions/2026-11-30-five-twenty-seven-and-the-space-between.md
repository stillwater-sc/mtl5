# Session: 5.27.0, its downstream check, and assignment between memory spaces

**Date**: 2026-11-30 afternoon to 2026-12-01 early morning (the previous log is `2026-11-30-where-the-data-lives.md`)
**Duration**: The 5.27.0 release, with mtl5-python's, and four MTL5 PRs: #1009, #1010, #1013, #1014. Plus mp-iterative#50 and mtl5-python#215.
**Participants**: Theodore Omtzigt (Ravenwater), Claude Code

## Objective

- **Cut 5.27.0** after every peer repo builds and passes against the candidate: the `mp-*` repos and both Python packages.
- **Move mtl5-python's pin** to v5.27.0 and release it.
- **Answer a question about the `dense_vector` docs.** They didn't show the memory space. How are matrices meant to work with vectors in another space? That became a docs fix (#1013) and issue 1012, solved with option (a) in #1014.

| PR | What | Merged |
|---|---|---|
| #1009 | `cg` and `minres` compile with an exact accumulator such as Universal's `quire` | 18e6c0a |
| mp-iterative#50 | posit32 CG converges badly scaled since #959; MTL5 floor 5.27 | fc12c77 |
| #1010 | `chore(release): 5.27.0`, tagged `v5.27.0` | a180016 |
| mtl5-python#215 | pin MTL5 v5.27.0, `csc_to_csr`, example links; tagged and released v5.27.0 | 3246c0a |
| #1013 | docs: the memory space in `dense_vector`'s parameters, and "Mixing spaces" | 974d20d |
| #1014 | `dense_vector` and `dense2D` convert between host-accessible memory spaces | b1b5004, closes #1012 |

## What was built

- **The downstream check.** I built fresh clones of nine peers' `main` against an install of the candidate:
  - mp-blas 18/18, mp-dsp 65/65, mp-ir 4/4, mp-numerics 10/10, mp-ode 1/1 and mp-spice 1/1;
  - mp-iterative 17/17, after #1009 and mp-iterative#50;
  - mtl5-python 2,755 passed, built against the actual tag;
  - mp-dsp-python 1,714 passed.
- **#1009.** `detail::dot_rounding_unit` skips an accumulator whose `numeric_limits` say `is_exact`, as its comment already said it should. It also skips one whose `epsilon()` doesn't convert to the magnitude type.
- **5.27.0 and mtl5-python 5.27.0.** MTL5 tagged at a180016, and the release workflow's version check agreed. mtl5-python tagged at 3246c0a and published to PyPI with 6 files, from a hand-cut GitHub release.
- **#1013.** The `dense_vector` page shows the memory space in its diagram, its bundle section (five axes) and its table. `memory-spaces.md` gained a "Mixing spaces" section, every row of which I compiled first.
- **#1014.** An explicit converting constructor and an `operator=` on `dense_vector` and `dense2D`, from a container whose bundle differs only in the memory space.
  - **Constraints:** both spaces must be host-accessible, and the constructor also needs a space that allocates.
  - **Assignment follows expression assignment:** an external target writes through and throws on a size mismatch.
  - **Aliasing:** an overlapping source is copied out first.
  - **Index base:** `dense2D` copies its storage as it lies, so 1-based bundles work.

## Findings worth keeping

- **mp-iterative had not compiled against 5.26.0.** Universal's quire got `numeric_limits` on 2026-11-14 (#2064), and `epsilon()` returns a quire. #952's not-positive-definite test then built a posit from it, so every `cg<quire<posit>>` failed in `spd_check.hpp`. MTL5's own suite couldn't see it: no Universal types.
- **A stale expectation hid behind that compile error.** mp-iterative's `[586:krylov]` rows asserted that plain and fma posit32 CG *fail* at spread 3e4 and up (NaR, 2.2e36), and only the quire converges. Since #959 (5.26.0) every accumulator converges below 1e-6. Rescaling `p` keeps `pᵀAp` in range, which for a posit is also where the precision is.
- **`y = A * x` didn't compile for `y` in unified memory.** `A * x` is a host vector, and a container assigned only from its own type or from an expression. The rule predates #223, but memory spaces made it easy to hit. The constructor stays explicit, as #855's view copy does.
- **`contiguous_memory_block::realloc` freed before it allocated.** After a failed allocation, an owning container kept its old dimensions over no storage. This predates the session; CodeRabbit found it on #1014's new entry point.

## How the reviews went

- **#1009:** the local review found nothing. CodeRabbit's GitHub review had no actionable comments.
- **#1010:** the local review asked to qualify "no code breaks" for `-Werror=deprecated-declarations` builds, and the CHANGELOG now does. The GitHub review never came: my `@coderabbitai review` arrived two minutes before the limit expired and was refused. The user merged without it.
- **mp-iterative#50:** the local review pointed out that the posit32 rows need #959, while the repo accepted MTL5 5.24. The floor went to 5.27.
- **#1014:**
  - **Local review: four findings, all valid.** A source view of the target's own buffer was read after the resize freed it. Partly overlapping views broke `std::copy`'s precondition. A test space that overwrites freed memory makes the first one fail deterministically.
  - **GitHub review:** one Major finding, the `realloc` order.
  - **The watcher:** it reported SETTLED with that thread open, because the summary said "no actionable comments". The unresolved-thread check before merging caught it.

## Lessons

- **Read the result of a peer's suite, not its exit code.** mtl5-python's first run reported "12 skipped, 2 errors", which was a collection failure, not a pass. Its tests import sibling modules (`PYTHONPATH=tests`). The notebooks need duckdb, and mp-dsp-python's scripts need matplotlib and seaborn.
- **The scratchpad is a 16 GB tmpfs.** Nine peers, each fetching Universal, ran out of space mid-sweep. The clone failures looked like configuration errors. Delete each peer's build directory after its tests.
- **Search every file type a test checks.** The pin bump missed the notebooks' MTL5 links because the search excluded `.ipynb`, and `test_examples_index` failed 21 times in CI.
- **A test that pins the old failure of something MTL5 has since fixed** should be updated in the same task as the release, with the old numbers kept in its comment.
