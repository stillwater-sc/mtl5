# Session: the intermittent Sylvester abort, root-caused (issue 1016)

**Date**: 2026-12-05 (continues `2026-12-04-unified-memory-comparison.md`)
**Duration**: Issue 1016, from an unexplained CI flake to a fix: diagnostic workflows on the ARM64 runners, then the native lanes moved to a working compiler configuration.
**Participants**: Theodore Omtzigt (Ravenwater), Claude Code

## Objective

- **The symptom:** `op_test_sylvester` aborted on the `std::overflow_error` it expects, `terminate called after throwing`. It happened four times in four days, only on the two `-march=native` ARM64 lanes (g++-13), and each rerun passed.
- **The goal:** find why, and stop it.

| PR | What | Result |
|---|---|---|
| #1059 | diagnostic 1 (draft) | closed, not merged |
| #1061 | diagnostic 2 (draft) | closed, not merged |
| #1060 | the native ARM64 lanes on g++-14 without alias versioning; a CMake warning for GCC 13 with scalable SVE | 86513d8 |

## What was done

- **Reading the code ruled out MTL5.** The throw leaves a plain lambda on the caller's thread, with no `noexcept` frame and no thread pool on the path. So the unwinding itself failed.
- **Diagnostic 1:** a temporary workflow ran the test binary hundreds of times per job.
  - **Per-process state ruled out:** five builds × 1000 runs, plus 1000 with ASLR off, gave 0 aborts. With pointer-authentication keys or the address layout as the cause, that many runs would have shown it.
  - **Runner CPUs:** the same runs showed the pool mixes Neoverse N2 (CPU part 0xd49) with a second CPU, 0xd84.
- **Eight identical jobs, by CPU part:**

  | runner CPU | jobs | aborts |
  |---|---:|---|
  | 0xd84 | 2 | 500 of 500 runs, on each |
  | Neoverse N2 (0xd49) | 6 | 0 |

  The "flake" was which CPU a job landed on.
- **Narrowing on 0xd84,** with each variant built in the same job and run 20 times:
  - **Abort every run:** g++-13 with scalable SVE (`-march=native`, its expanded list, without `+pauth`, `-mbranch-protection=none`, `-O1`, `-march=armv9-a`).
  - **Never abort:** the same list without SVE, g++-14, and clang-18.
  - **The backtrace:** the unwinder reaches `sylvester_triangular`, then reads a return address of 0.
- **g++-14 had a fault of its own.**
  - **Where:** #1060's first CI run showed g++-14.2 `-march=native` on 0xd84 emitting `whilewr p15.d,wzr,wzr` for `test_ell_matrix.cpp`, which binutils 2.42 rejects.
  - **The way round:** `whilewr` comes from the vectorizer's runtime alias checks, which `--param=vect-max-version-for-alias-checks=0` turns off.
  - **Result:** with it, the whole suite passed (341 tests) on 0xd84 in both lane configurations.
- **The fix** (#1060):
  - **The lanes:** both native ARM64 lanes build with g++-14 and the `--param`, including the scalable lane's direct benchmark compile.
  - **The warning:** `MTL5_NATIVE_ARCH` warns, with or without Highway, when GCC below 14 builds for scalable SVE. It names Clang, GCC 14 or later (with the `--param` for 14.2), or `-msve-vector-bits` as the ways out.

## Decisions

- **g++-14 with the `--param`, not clang-18.** clang-18 avoids both faults, but Highway treats SVE2 as broken before Clang 22, so it cannot cover the scalable lane. Under clang-18, the NEON_BF16 lane's `simd_test_batch` did not build either.
- **Not a fixed vector length.** `-msve-vector-bits=128` avoids the abort, but the scalable lane exists to test scalable SVE.
- **The diagnostics ran on throwaway draft PRs:** a workflow triggered only on its own path, `@coderabbitai ignore` in the body, and closed unmerged.

## Findings worth keeping

- **A deterministic fault can look like a flake** when CI hands each job a random machine type. Log the CPU part, and sample with a matrix of identical jobs.
- **Rule out per-process causes by volume.** Thousands of runs on one machine with 0 aborts put the cause in the build or the machine, not in ASLR or PAC keys.
- **The diagnostic must build what CI builds.** Diagnostic 1 built only `op_test_sylvester`, so it missed g++-14's `whilewr` fault in another file. The whole-suite run caught everything.
- **The inference, marked as one:** a fixed vector length (`-msve-vector-bits`) avoids the abort. That fits g++-13's unwind information for vector-length-dependent frames going wrong on 0xd84. The diagnostics establish the conditions, not the bug inside GCC.
- **`pr-watch.sh --limit-seen` missed CodeRabbit's limit expiring once more.** `coderabbit usage` showed reviews available; a hand-posted `@coderabbitai review` got the review.
- **`gh pr edit` fails on a Projects (classic) deprecation error.** `gh api -X PATCH repos/<repo>/pulls/<n>` updates the title and body.

## How the reviews went

| Round | Finding | Fixed |
|---|---|---|
| local, first commit | none | — |
| GitHub, ab88cba | the warning sat inside the Highway guard, so most GCC 13 builds never saw it | the probe and warning run for every AArch64 native build |
| local, after the g++-14 change | the warning's advice to use GCC 14 alone fails on 0xd84 | names the `--param` for GCC 14.2 |
| local | the scalable lane's timing step compiled without the `--param` | added, GCC only |
| GitHub, b2c049e | none | merged |

## Next

- **Issue 1016** can be closed by the maintainer.
- **Watch the native ARM64 lanes** over the next runs on both runner types. Remove the `--param` once Ubuntu's g++-14 no longer emits the `whilewr`.
