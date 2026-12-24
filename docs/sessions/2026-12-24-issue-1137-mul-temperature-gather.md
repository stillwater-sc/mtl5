# Session: element-wise multiply, attention temperature and the quantized row gather (issue 1137, PR 1 of 3)

**Date:** 2026-12-23 to 2026-12-24

## Objective

The first of #1137's three PRs: GPU operations for a decoder layer, for branes-ai/synapse#100. This PR covers:
- an element-wise multiply in the epilogue (SwiGLU's gate);
- the per-row attention temperature of Llama 4;
- an embedding lookup from a block-quantized table.

Each runs on the host and on all four GPU backends: Metal, CUDA, HIP and Vulkan.

## Decisions

- **Three decoder PRs, vision filed separately** (the user, 2026-12-23):
  1. mul, temperature and gather (this PR);
  2. RoPE;
  3. the KV append and causal grouped-query attention.

  The vision-encoder operations went to #1148.
- **16-bit data is raw `std::uint16_t` bits** (the user, 2026-12-23). This PR stores none. It applies to PR 3's KV cache and to #1138's F16 and BF16 weights.
- **`gather_rows` goes in the benchmark coverage manifest as `class blas2/block_gemv/`.** It decodes rows as the block gemv does, with no products, so it gets no entry of its own.

## What was done

| PR | Merged | What |
|---|---|---|
| #1149 | 2026-12-24 as `748a6a56` | `residual_mul`, `glu`, `attention_temperature`, `gather_rows` on the host and on every GPU backend |

- **The epilogue** (`operation/epilogue.hpp`) takes a `residual_op` (`add`, the default, or `mul`) and an optional `row_temperature`:
  - `residual_mul(C, R)` computes `C .* R`, and `glu(C, act, R)` computes `act(C) .* R`.
  - `attention_temperature(X, pos0, scale, floor_len)` multiplies row `i` by `1 + scale * log(floor((pos0 + i) / floor_len) + 1)`.
  - A compile-time `Tempers` flag gates the temperature. So the activations need no `log`, and the temperature needs no `exp` or `erfc`.
- **`gather_rows(W, tokens, Y)`** (`operation/gather_rows.hpp`, new):
  - It reads from a `block_matrix` or `block_matrix_view` in any of the five schemes.
  - Sizes and tokens are checked on the host first.
  - A `Y` over the view's bytes is filled through a temporary. Tokens over `Y`'s storage are copied first.
- **On the GPU:**
  - Every backend's epilogue kernel takes the residual mode and the temperature.
  - The gather has a new kernel per backend:
    - Vulkan: `sblockgather.comp`, which is also the profiler's 13th kernel;
    - Metal: the MSL `sblockgather`;
    - CUDA and HIP: `mtl5_block_gather`, through NVRTC and hipRTC.
  - The dispatch trace counts `block_gather_{metal,cuda,hip,vulkan}`.

## Reviews

- **Local CodeRabbit** (before the first push), three findings, all fixed with tests:
  - The Metal gather's size check could underflow (`u32 - count * cols`). It now rejects `count > u32 / cols` first.
  - Tokens under `Y` could be overwritten before they were read.
  - Every activated epilogue instantiated `log`.
- **GitHub CodeRabbit**, two findings on `7cec84bc`, both fixed:
  - `pos0 + i` could wrap past `std::size_t`.
  - A `Field` whose `+` and `*` return different proxy types could not compile the `?:` residual step.
- **A follow-up on the first:** a `rows x 0` matrix at `SIZE_MAX` threw. Fixed in `a3de4e1b`.
- **CI:** one failure. The benchmarks lane's coverage check wanted a line for the new header (fixed in `7cec84bc`).
- **Review costs:** one on-demand review at $0.75 while the hourly limit was reached. The final review, "No actionable comments", covered the head `a3de4e1b`.

## Tests

- `tests/unit/operation/test_epilogue.cpp` covers:
  - the multiplied residual and `glu`, one-based and over a custom number type;
  - the temperature against synapse's formula;
  - the per-path math functions;
  - the position bound, including `0 x n` and `n x 0`;
  - the proxy-operator type.
- `tests/unit/operation/test_gather_rows.cpp` (new) covers a `Y` over the table's bytes and a `Y` over the tokens.
- The shared device cases `tests/unit/device/block_gather_cases.hpp` (new) and `epilogue_cases.hpp` run from `test_<backend>_block_gather.cpp` on each backend. The new targets are in the CI lanes.
- **Every regression test fails without its fix:** the overlap tests with their copies switched off, the math-function and proxy tests by not compiling, and the bounds tests by not throwing.
- **Local and device runs:**
  - gcc: the full suite, 356 tests.
  - clang: the new and related tests.
  - Vulkan: lavapipe 10/10 and the Adreno 623 (Ventuno) 10/10.
  - CUDA on the Jetson Orin: 9/9, with the NVRTC kernel-name check.
  - Metal on the Apple M2: 9/9.
  - HIP: compiled in CI only.
- **Local Vulkan tools:** the scratchpad copy of `glslc` and the Vulkan headers had been wiped. They are now in `~/vk-tools`, from `apt-get download`, with a `glslc` wrapper.

## Next

- **#1137 PR 2:** RoPE (the NORM and NEOX forms, frequency factors, YaRN) on all four backends.
- **#1137 PR 3:** the KV append and causal grouped-query attention over a binary16 cache. Resolves #1137.
- **Then #1138** (Q4_0, Q5_0, F16 and BF16 block weights) **and #1139** (Vulkan one-column products through `sgemv`).
