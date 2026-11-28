# Session: the last harness, and a phase already done

**Date**: 2026-11-28 (late evening; the previous log is `2026-11-28-a-width-the-build-does-not-know.md`)
**Duration**: Three PRs after #986, the rest of the "427, then 477 and 650" batch
**Participants**: Theodore Omtzigt (Ravenwater), Claude Code

## Objective

Finish the batch: #427's GEMM numbers, #477's leftovers and #650 phase 1. CodeRabbit's free reviews only.

| PR | Issue | What |
|---|---|---|
| #986 | #427 | The scalable GEMM tile (previous log); merged after its last free review |
| #987 | #427 | The N2 GEMM numbers in `arm64-simd-neon-sve.md` and the CHANGELOG |
| #988 | #477 | `run_scaling_297.sh` / `.ps1` follow the run contract; `systems.md` reads a CSV with no sidecar |

## The N2 GEMM numbers

CI's `native-scalable` lane at #986's head, the 192^3 GEMM on 128-bit SVE, the median of six rotated rounds:

| GEMM | scalar | VLA | NEON | VLA vs scalar | VLA vs NEON |
|---|---|---|---|---|---|
| f32 | 2.01 ms | 0.60 ms | 0.89 ms | 3.38x | 1.50x |
| f64 | 1.21 ms | 1.19 ms | 1.79 ms | 1.02x | 1.51x |

- **f32** gains from the scalable tile: 3.4x the single-lane tile, 1.5x NEON's.
- **f64** equals the single-lane tile, which GCC already vectorizes with SVE. Both beat NEON's 2-lane tile.
- **At 128 bits the registers are NEON's width,** so the gain over NEON comes from SVE code generation.

#427 stays open: RVV is not covered, and every PR says "Relates to #427".

## #477: the last harness outside the contract

`run_scaling_297.sh` wrote to the shared `benchmarks/data`, which it cleared first, and ran preflight with `--report-only`. Now:
- **It requires a per-machine `OUTDIR`.**
- **Preflight gates the session** before the build and again before measuring.
- **Every sidecar records the after-run temperature** and the harness keys.
- **The `.ps1` port** also gained the sidecar completion it never had.
- **Tested locally:** the `.sh`'s early exits, among them a dirty tree stopping it before any cmake step.
- **Not tested:** the `.ps1` (no PowerShell here) and a full measurement session (the i7 was shared).

CodeRabbit's one finding was right. I had written that the exemption list "only shrinks". The checker fails on an unexempted CSV and on stale entries, but a new entry added along with a new CSV passes, so review has to catch that.

## #650 phase 1 had already shipped

`expm` landed in #651 on 2026-10-26: Al-Mohy & Higham (2009), θ tables per unit roundoff, an `Accumulator` parameter, and 11 test cases. Nothing was left for this batch. Phases 2 and 3 (`schur`, `sqrtm`, `logm`) are outside the scope chosen.

## Lessons

- **Check what exists before planning an issue's phase.** The plan for #650 was made from the issue text, which still describes phase 1 as proposed.
- **A claim about a checker should say what it rejects, not what it causes.** A ratchet that blocks additions only through review is not the same as one that blocks them in CI.
