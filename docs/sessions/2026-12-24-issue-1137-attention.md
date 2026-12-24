# Session: binary16 KV cache and causal grouped-query attention on the host and every GPU backend (issue 1137, PR 3 of 3)

**Date:** 2026-12-24

## Objective

The last of #1137's three PRs, for the decoder of branes-ai/synapse#100: appending K and V to a binary16 cache, and causal grouped-query attention over it. Both run on the host and on all four GPU backends: Metal, CUDA, HIP and Vulkan. With it, #1137 is closed. Its vision items (`add_rows`, bidirectional self-attention, `pixel_shuffle`) are tracked in #1148, as decided on 2026-12-23.

## Decisions

- **The caches are `dense2D<std::uint16_t>`,** holding the raw binary16 bits, as llama.cpp's default F16 cache does and as decided for 16-bit data on 2026-12-23. One row per position, of `n_kv_heads * head_dim` halves.
- **The numbers follow ggml's CPU path as synapse ports it:** `q` and the probabilities are rounded to binary16, and the softmax sum is in `double` for `float`. `ggml::float_to_fp16` is new, the inverse of `fp16_to_float`, checked against `_Float16` on all 2^32 floats.
- **One call serves a decode step or a prefill:** row `i` of Q is at position `pos0 + i` and attends to the cache rows `0 .. pos0 + i`.
- **Every kernel converts to and from binary16 in integer arithmetic,** so Vulkan needs no 16-bit storage feature and subnormal halves are kept whatever the GPU's half support. Vulkan binds the caches as 32-bit words and sets each half with `atomicAnd` and `atomicOr`.
- **The device kernels take one workgroup of 128 a (row, head),** in three passes over the positions: the maximum score, the sum of exponentials, then 128 positions at a time weighting V. `head_dim` is at most 256 on the device. The outputs differ from the host's by up to about 2^-11 of `sum_t p_t |V_t|`, when a probability rounds to the neighbouring binary16.
- **Vulkan splits a long call into submissions within the dispatch budget,** over (row, head) pairs, so a long prefill cannot outrun the driver's job limit.
- **The benchmark entry is a decode step in Llama 3 8B's shape,** `elementwise/attention`: 32 query heads of 128 over 8 KV heads, over a cache of `n` positions. It is checked against the same computation in `long double`.

## What was done

| PR | Merged | What |
|---|---|---|
| #1153 | 2026-12-24 as `076f0007` | `kv_append(K, V, Kc, Vc, pos0)` and `causal_attention(Q, Kc, Vc, head_dim, pos0, scale, O)` (`operation/attention.hpp`), on the host and on every GPU backend |

- **The kernels:**
  - CUDA and HIP: `mtl5_kv_append` and `mtl5_attention`, through NVRTC and hipRTC;
  - Metal: the MSL `skvappend` and `sattention`;
  - Vulkan: `skvappend.comp` and `sattention.comp`, the profiler's 15th and 16th kernels.
- **The dispatch trace** counts `kv_append_<backend>` and `attention_<backend>`.

## Reviews

- **Local CodeRabbit, first review,** four findings, all fixed with tests:
  - caches over one buffer were rejected only when they were the same object;
  - the scale was narrowed to `float` even for a `double` O, so 1e40 gave NaN;
  - one Vulkan dispatch carried a whole prefill, which could lose the device;
  - the host tests had no empty or 1 x 1 cases.
- **Local CodeRabbit, second review,** two findings:
  - fixed: Metal's and Vulkan's `shares_storage` counted every range in floats, so two binary16 caches back to back looked overlapping;
  - not applied: a read-only gate on the backend traits, which `device_dispatch.hpp` already applies (`epilogue_writable`), as for the epilogue and rope.
- **GitHub CodeRabbit, first review,** three findings, all fixed in `f2d588de`:
  - an input that is an expression (such as `1 * trans(A)`) could read O's storage lazily, which `storage_overlaps` cannot see. O now goes through a temporary for such inputs;
  - positions within 128 of 2^32 could make the Metal and Vulkan loops wrap and hang;
  - the Vulkan KV-append pipeline now decorates its cache bindings `Aliased`, since caches back to back share a word.
- **GitHub CodeRabbit, second review:** no code findings. Its linked-issues check asked for the vision items; answered with a `**Rejected**` reply pointing to #1148.
- **CI:** green on the first push and on the fix commit.
- **Review costs:** one on-demand review at $1.00.

## Tests

- `tests/unit/operation/test_attention.cpp` (new) checks against a copy of synapse's cache and attention. It covers:
  - decode, a prefill from 0, and a prefill after earlier tokens, with grouped-query heads;
  - causality, both orientations, one-based indexing, O over Q, and `double` against `float`;
  - empty and 1 x 1 operands, a `double` scale past float's range, and an O under an expression of Q;
  - the argument checks, including caches that overlap.
- **Shared device cases,** `tests/unit/device/attention_cases.hpp` (new), run from `test_<backend>_attention.cpp` on each backend (new CI targets):
  - caches equal to the host's bit for bit, outputs within 2e-3;
  - head sizes up to 256, more positions than a workgroup, a decode step deep in the cache, shared memory, and a column-major Q and O;
  - two caches back to back in one borrowed buffer, the second starting at an odd half;
  - on Vulkan, a call split over many submissions equal to one submission's result.
- **Each regression test fails without its fix.**
- **Local and device runs:**
  - gcc: the full suite, 358 tests. clang: the full suite, 354 tests.
  - Vulkan: lavapipe (12 Vulkan targets), and the Adreno 623 (Ventuno).
  - CUDA on the Jetson Orin; Metal on the Apple M2.
  - `op_test_attention` under qemu SVE2_128.
  - HIP: compiled in CI only.

## Next

- **#1138:** Q4_0, Q5_0, F16 and BF16 block weights on the GPU (block gemm and gemv).
- **Then #1139:** Vulkan one-column products through `sgemv`.
- **#1148:** the vision encoder operations, not yet scheduled.
