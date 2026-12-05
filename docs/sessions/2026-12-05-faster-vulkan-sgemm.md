# Session: a faster Vulkan sgemm on the Adreno 623 (issue 1022, part 2)

**Date**: 2026-12-05 (continues `2026-12-05-sylvester-abort-root-cause.md`)
**Duration**: Issue 1022's second part, first piece: shader variants timed on the board, the fastest two made the backend's `sgemm`, and the submission budget rebuilt after CodeRabbit found a narrow product could run as one over-long GPU job.
**Participants**: Theodore Omtzigt (Ravenwater), Claude Code

## Objective

- **The starting point:** the Vulkan backend's first `sgemm` ran at about 17 GFLOP/s on the Adreno 623 (Arduino Ventuno Q, Mesa Turnip), against 120 to 123 GFLOP/s for the board's four Cortex-A78C cores with OpenBLAS.
- **The scope, chosen by the maintainer:** a faster `sgemm` first, in one PR; LU and Cholesky on Vulkan in the next. Windows on Snapdragon X and Android are deferred: there is no device for them.
- **Also this session:** issue 1063 was filed to track the Ryzen 9's threaded kernels getting slower as threads are added.

| PR | What | Result |
|---|---|---|
| #1065 | register-blocked `sgemm.comp`, new `sgemm_staged.comp`, a budget over whole tiles with k split into parts | adf1782 |

## What was done

- **A standalone harness on the board**, outside the repository, timed shader variants at n = 1024, all operands row-major:

  | variant | GFLOP/s |
  |---|---:|
  | the first shader (16 × 16 tile, 2 elements per invocation) | 18.5 |
  | shared-memory tiles, 8 × 4 per invocation | 40 |
  | no shared memory, 8 × 4 per invocation | 54 |
  | no shared memory, 8 × 8 per invocation | 69 |
  | 8 × 16 per invocation | 4, presumably register spills |
  | `vec4` loads | 52 |

  A shader of independent multiply-adds measured the GPU's peak at about 300 GFLOP/s.
- **`sgemm.comp`:** a 64 × 128 tile of C per workgroup of 16 × 8 invocations, each holding an 8 × 8 block of C in registers, reading A and B straight from their buffers. It needs B's columns adjacent (b_cs = 1): with B column-major it fell to 17 GFLOP/s.
- **Orientation:**
  - When A's rows are adjacent instead, the host computes Cᵀ = Bᵀ Aᵀ, which has the fast form.
  - The remaining orientations run the new `sgemm_staged.comp`, which stages 8 steps of B (4 KiB) in shared memory along B's adjacent dimension: 44 to 51 GFLOP/s in every orientation.
- **The budget per submission** rose from 1 to 4 GFLOP, about 70 ms on the Adreno; at the old budget the waits between submissions cost about 3 ms each. Blocks of rows are shared out evenly in whole tiles.
- **The budget counts the work the shader does** (from the local CodeRabbit review, below): 2 · 64 · (w rounded up to 128) FLOPs per row of tiles per step of k. When one row of tiles is over the budget, k is split into the fewest equal parts that fit, and every part after the first runs a second build of the shader with `ACCUMULATE`, which starts each sum from C. The products are added in the same order, so the result has the same bits as one submission. The plain build keeps C `writeonly`, about 5% faster than reading a flag from a push constant.
- **Result through `mult`** (`mtl5_bench`, `accel` area, device memory): 17.6 → 64 GFLOP/s at n = 1024 and 17.4 → 66 at 2048, about 3.7×. Shared memory measures the same.
- **Tests:** 22 cases, 276 assertions, pass on the Adreno and on lavapipe with gcc 13.3 and clang 18. New tests check which shader each of the eight orientations takes and that a product split along k has the same bits as one submission, for both shaders.

## Decisions

- **No shared memory where the loads are already adjacent.** On the Adreno, reading A and B directly beat staging them (54 against 40 GFLOP/s at 8 × 4), so staging is used only where direct loads of B would scatter.
- **Two builds of each shader, not a runtime flag,** for the parts of a split k: the flag cost about 5% on every product.
- **Bitwise reproducibility across the split.** The parts continue the same sums in the same order, so the submission budget never changes the result.

## Findings worth keeping

- **A FLOP count is not a GPU job's length.** A 1 × k times k × 1 product is one workgroup running k steps, about 0.6 µs each: k = 2²² (4,194,304) would have been one dispatch of about 2.5 s, past the `msm` driver's reset at about a second. The first shader had the same flaw from k of about 6 million. It now runs as 18 submissions of about 150 ms each.
- **Turnip punishes scattered loads more than it rewards shared memory.** The orientation of B decided a factor of 4 for the direct shader.
- **Register blocks have a cliff:** 8 × 8 per invocation was the fastest, and 8 × 16 dropped to 4 GFLOP/s.
- **The CPU is still faster for `sgemm` on this board,** 120 to 123 GFLOP/s against 64 to 66; the shader reaches about a quarter of the GPU's peak.
- **No glslc on the development machine:** the Vulkan builds and tests ran on the board, from a tar of the tree.

## How the reviews went

| Round | Finding | Fixed |
|---|---|---|
| local, c077557 | the budget counted the product's FLOPs, not the padded tile work, so a narrow product ran as one job of seconds | b03573b: the budget over whole tiles, k split into parts, the `ACCUMULATE` builds, a bit-exactness test |
| GitHub, b03573b | the narrow product's submission count, 17 or 18 | not a bug: replied with the arithmetic, CodeRabbit withdrew it; ba17784 states k exactly as 2²² |
| GitHub, b03573b | the 4 GFLOP limit has an exception for the smallest submission | ca80d21 names it |
| GitHub, b03573b | the cost formula's width and the operations table | 42f65b3: the width is the dispatched one (C's columns, or its rows when the shader writes Cᵀ); the table names both shaders |
| GitHub, 42f65b3 (a paid review) | none | merged |

## Next

- **Issue 1022, the next PR:** LU and Cholesky on Vulkan as MTL5's own shaders.
- **A new Vulkan session on the backends page:** the page still shows the first shaders' numbers.
- **Deferred:** Windows on Snapdragon X and Android.
- **Open elsewhere:** the experiments in issue 1063, and HIP for issue 1034.
